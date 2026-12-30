#[cfg(feature = "async")]
use std::future::Future;
use std::num::NonZeroU64;

use ambisync::ambisync;
use zarrs_codec::{
    ArrayBytesTarget, ArrayToBytesCodecDecodeIntoExt as _, CodecError, CodecOptions, CowBytes,
    copy_fill_value_into, decode_into_array_bytes_target,
};
use zarrs_storage::{Bytes, MaybeSync};

use super::super::array_bytes_internal::{
    FixedDecodeBuffers, optional_innermost_with_depth, validate_target_num_elements,
};
use super::super::concurrency::concurrency_chunks_and_codec;
#[ambisync]
use super::AsyncReadableStorageTraits;
use super::{FromArrayBytes, RetrievedBytes, recommended_codec_concurrency};
use crate::array::{
    Array, ArrayError, ArrayIndices, ArrayOps, ArraySubset, ArraySubsetTraits, DataType,
    ElementOrder, Indexer, Resources,
};

/// Chunk level `_into` retrieval, as used by [`async_retrieve_array_subset_into`].
///
/// A trait is used rather than closures because asynchronous futures must be `Send` where
/// `MaybeSend` requires it, which the `AsyncFn` traits cannot express.
#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
pub(super) trait AsyncRetrieveInto {
    async fn retrieve_chunk_into(
        &self,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    async fn retrieve_partial_chunk_into(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>;
}

#[ambisync]
#[expect(clippy::too_many_arguments)]
async fn async_retrieve_multi_chunk_overlap_into<A, R>(
    array: &A,
    retrieve: &R,
    array_subset: &dyn ArraySubsetTraits,
    chunks: &ArraySubset,
    chunk_concurrent_limit: usize,
    target: &ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ArrayError>
where
    A: ArrayOps + MaybeSync,
    R: AsyncRetrieveInto + MaybeSync + ?Sized,
{
    async_retrieve_multi_chunk_fixed_into(
        array,
        array_subset,
        chunks,
        chunk_concurrent_limit,
        target,
        |chunk_indices, chunk_subset, overlap, mut target| async move {
            let overlap_in_chunk = overlap.relative_to(chunk_subset.start())?;
            retrieve
                .retrieve_partial_chunk_into(
                    &chunk_indices,
                    &overlap_in_chunk,
                    &mut target,
                    options,
                    resources,
                )
                .await
                .map_err(|err| err.with_chunk_indices(chunk_indices))
        },
    )
    .await
}

/// Shared implementation of `AsyncArrayReadOps::async_retrieve_array_subset`.
///
/// `retrieve_c_order` retrieves `array_subset`, which spans the chunks passed to it, with elements in C order.
/// It is used unless fixed length data can be retrieved directly into an F-ordered output.
#[ambisync]
pub(super) async fn async_retrieve_array_subset<T, B, TStorage, R>(
    array: &Array<TStorage>,
    retrieve: &R,
    array_subset: &dyn ArraySubsetTraits,
    resources: &Resources,
    retrieve_c_order: impl AsyncFnOnce(&ArraySubset) -> Result<B, ArrayError>,
) -> Result<T, ArrayError>
where
    T: FromArrayBytes,
    B: RetrievedBytes,
    TStorage: ?Sized + AsyncReadableStorageTraits + 'static,
    R: AsyncRetrieveInto + MaybeSync + ?Sized,
{
    // This validates the shape of `array_subset` before it sizes the output
    let chunks = super::array_subset_chunks(array, array_subset)?;
    let shape = array_subset.shape();
    let (data_type, order) = (array.data_type(), array.element_order());
    if order.is_reordered(&shape)
        && let Some(mut buffers) = FixedDecodeBuffers::new(data_type, &shape)
    {
        async_retrieve_array_subset_into(
            array,
            retrieve,
            array_subset,
            &mut buffers.target_in_order(ElementOrder::F)?,
            resources,
        )
        .await?;
        // SAFETY: the retrieval covers the target, and checked decoder dispatch or a complete copy initialises it, with mask bytes of 0 or 1
        return unsafe { super::from_f_order_buffers(buffers, &shape, data_type) };
    }
    let bytes = retrieve_c_order(&chunks).await?;
    bytes.into_elements(&shape, data_type, ElementOrder::C, order)
}

/// Retrieve `array_subset` of `array` into `output_target`, using `retrieve` for each chunk.
#[ambisync]
pub(super) async fn async_retrieve_array_subset_into<TStorage, R>(
    array: &Array<TStorage>,
    retrieve: &R,
    array_subset: &dyn ArraySubsetTraits,
    output_target: &mut ArrayBytesTarget<'_>,
    resources: &Resources,
) -> Result<(), ArrayError>
where
    TStorage: ?Sized + AsyncReadableStorageTraits + 'static,
    R: AsyncRetrieveInto + MaybeSync + ?Sized,
{
    let options = array.codec_options();
    let chunks = super::array_subset_chunks(array, array_subset)?;

    let (DataType::Fixed(fixed), depth) = optional_innermost_with_depth(array.data_type()) else {
        return Err(ArrayError::CodecError(CodecError::Other(
            "retrieve_array_subset_into does not support variable-length data types".to_string(),
        )));
    };

    validate_target_num_elements(output_target, array_subset.num_elements())?;

    let num_chunks = chunks.num_elements_usize();
    match num_chunks {
        0 => copy_fill_value_into(array.data_type(), array.fill_value(), output_target)
            .map_err(ArrayError::CodecError),
        1 => {
            let chunk_indices = chunks.start();
            let chunk_subset = array.chunk_subset(chunk_indices)?;
            if chunk_subset == array_subset {
                retrieve
                    .retrieve_chunk_into(chunk_indices, output_target, options, resources)
                    .await
            } else {
                retrieve
                    .retrieve_partial_chunk_into(
                        chunk_indices,
                        &array_subset.relative_to(chunk_subset.start())?,
                        output_target,
                        options,
                        resources,
                    )
                    .await
            }
        }
        _ => {
            let chunk_shape = array.chunk_shape(chunks.start())?;
            let codec_concurrency = recommended_codec_concurrency(array, &chunk_shape)?;
            let (chunk_concurrent_limit, resources) = concurrency_chunks_and_codec(
                num_chunks,
                array.chunk_concurrent_minimum,
                resources,
                &codec_concurrency,
            );
            let subset_shape = array_subset.shape();
            if output_target.shape() == subset_shape.as_ref() {
                async_retrieve_multi_chunk_overlap_into(
                    array,
                    retrieve,
                    array_subset,
                    &chunks,
                    chunk_concurrent_limit,
                    output_target,
                    options,
                    &resources,
                )
                .await
            } else if let Some(target) = output_target.reshaped(&subset_shape) {
                async_retrieve_multi_chunk_overlap_into(
                    array,
                    retrieve,
                    array_subset,
                    &chunks,
                    chunk_concurrent_limit,
                    &target,
                    options,
                    &resources,
                )
                .await
            } else {
                // Chunks are placed by their position in the array subset, which needs a target with the array subset shape
                let mut buffers =
                    FixedDecodeBuffers::with_size_and_depth(fixed.size(), depth, &subset_shape);
                let buffers_target = buffers.target()?;
                async_retrieve_multi_chunk_overlap_into(
                    array,
                    retrieve,
                    array_subset,
                    &chunks,
                    chunk_concurrent_limit,
                    &buffers_target,
                    options,
                    &resources,
                )
                .await?;
                drop(buffers_target);
                // SAFETY: the chunk overlaps cover the subset, and checked decoder dispatch or a complete copy initialises each target.
                let bytes = unsafe { buffers.into_array_bytes() };
                decode_into_array_bytes_target(array.data_type(), &bytes, output_target)?;
                Ok(())
            }
        }
    }
}

/// Retrieve `array_subset`, which spans `chunks`, into `output_target`.
///
/// The arguments of `retrieve_chunk_overlap_into` are owned so that its future needs no boxing.
#[ambisync(sync(types(Fut => Result<(), ArrayError>)))]
pub(super) async fn async_retrieve_multi_chunk_fixed_into<'a, A, F, #[async_only] Fut>(
    array: &A,
    array_subset: &dyn ArraySubsetTraits,
    chunks: &dyn ArraySubsetTraits,
    chunk_concurrent_limit: usize,
    output_target: &ArrayBytesTarget<'a>,
    retrieve_chunk_overlap_into: F,
) -> Result<(), ArrayError>
where
    A: ArrayOps + MaybeSync,
    F: Fn(ArrayIndices, ArraySubset, ArraySubset, ArrayBytesTarget<'a>) -> Fut + MaybeSync,
    Fut: Future<Output = Result<(), ArrayError>>,
{
    let array_subset_start = array_subset.start();

    let chunk_overlap = |chunk_indices: &[u64]| -> Result<_, ArrayError> {
        let chunk_subset = array.chunk_subset(chunk_indices)?;
        let overlap = chunk_subset.overlap(array_subset)?;
        let overlap_in_view = overlap.relative_to(&array_subset_start)?;

        // SAFETY: chunks represent disjoint array subsets
        let target = unsafe { output_target.subdivide(overlap_in_view) }?;
        Ok((chunk_subset, overlap, target))
    };
    let (chunk_overlap, retrieve_chunk_overlap_into) =
        (&chunk_overlap, &retrieve_chunk_overlap_into);
    let retrieve_chunk = |chunk_indices: ArrayIndices| async move {
        let (chunk_subset, overlap, target) = chunk_overlap(&chunk_indices)?;
        retrieve_chunk_overlap_into(chunk_indices, chunk_subset, overlap, target).await
    };

    super::async_concurrent_try_for_each(chunks, chunk_concurrent_limit, retrieve_chunk).await
}

impl<TStorage: ?Sized> Array<TStorage> {
    /// Decode the encoded chunk `chunk_encoded` with `chunk_shape` into `output_target`.
    pub(super) fn decode_chunk_into(
        &self,
        chunk_encoded: Bytes,
        chunk_shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.codecs_bound()
            .decode_into(
                CowBytes::Shared(chunk_encoded).into(),
                chunk_shape,
                output_target,
                options,
                resources.compute(),
            )
            .map_err(ArrayError::CodecError)
    }
}
