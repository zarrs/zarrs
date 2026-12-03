#[cfg(feature = "async")]
use std::future::Future;
use std::num::NonZeroU64;

use ambisync::ambisync;
#[cfg(feature = "async")]
use futures::{StreamExt, TryStreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::{
    ArrayBytesTarget, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes,
    InvalidNumberOfElementsError, copy_fill_value_into, decode_into_array_bytes_target,
};
use zarrs_storage::{Bytes, MaybeSync};

use super::super::array_bytes_internal::{FixedDecodeBuffers, optional_innermost_with_depth};
use super::super::concurrency::concurrency_chunks_and_codec;
use super::recommended_codec_concurrency;
use crate::IntoConcurrentLimitIterator;
use crate::array::iterators::Indices;
use crate::array::{
    Array, ArrayBytes, ArrayError, ArrayIndices, ArrayOps, ArraySubset, ArraySubsetTraits,
    DataType, Indexer, Resources,
};

/// Chunk level `_into` retrieval, as used by [`retrieve_array_subset_into`].
///
/// A trait is used rather than closures because asynchronous futures must be `Send` where
/// `MaybeSend` requires it, which the `AsyncFn` traits cannot express.
#[ambisync(
    sync(types(AsyncRetrieveInto => RetrieveInto)),
    async(feature = "async", attr = #[maybe_send_sync::async_trait])
)]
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

#[ambisync(
    sync(fns("async_{}"), types(AsyncRetrieveInto => RetrieveInto)),
    async(feature = "async")
)]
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
        &chunks.indices(),
        chunk_concurrent_limit,
        target,
        |chunk_indices, chunk_subset, overlap, mut target| async move {
            retrieve
                .retrieve_partial_chunk_into(
                    &chunk_indices,
                    &overlap.relative_to(chunk_subset.start())?,
                    &mut target,
                    options,
                    resources,
                )
                .await
        },
    )
    .await
}

/// Shared implementation of `SyncArrayReadOps::retrieve_array_subset_into` and
/// `AsyncArrayReadOps::async_retrieve_array_subset_into`.
#[ambisync(
    sync(fns("async_{}"), types(AsyncRetrieveInto => RetrieveInto)),
    async(feature = "async")
)]
pub(super) async fn async_retrieve_array_subset_into<A, R>(
    array: &A,
    retrieve: &R,
    array_subset: &dyn ArraySubsetTraits,
    output_target: &mut ArrayBytesTarget<'_>,
    chunk_concurrent_minimum: usize,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ArrayError>
where
    A: ArrayOps + MaybeSync,
    R: AsyncRetrieveInto + MaybeSync + ?Sized,
{
    let chunks = super::array_subset_chunks(array, array_subset)?;

    let (DataType::Fixed(fixed), depth) = optional_innermost_with_depth(array.data_type()) else {
        return Err(ArrayError::CodecError(CodecError::Other(
            "retrieve_array_subset_into does not support variable-length data types".to_string(),
        )));
    };

    if output_target.num_elements() != array_subset.num_elements() {
        return Err(ArrayError::CodecError(
            InvalidNumberOfElementsError::new(
                output_target.num_elements(),
                array_subset.num_elements(),
            )
            .into(),
        ));
    }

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
                chunk_concurrent_minimum,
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
                // SAFETY: decoding covers the array subset and satisfies the target's output requirements
                let bytes = unsafe { buffers.into_array_bytes() };
                decode_into_array_bytes_target(&bytes, output_target)?;
                Ok(())
            }
        }
    }
}

/// Retrieve `array_subset`, which spans `chunks`, into `output_target`.
///
/// The arguments of `retrieve_chunk_overlap_into` are owned so that its future needs no boxing.
#[ambisync(
    sync(fns("async_{}"), types(Fut => Result<(), ArrayError>)),
    async(feature = "async")
)]
pub(super) async fn async_retrieve_multi_chunk_fixed_into<'a, A, F, #[async_only] Fut>(
    array: &A,
    array_subset: &dyn ArraySubsetTraits,
    chunk_indices: &Indices,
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

    let retrieve_chunk = |chunk_indices: ArrayIndices| {
        let array_subset_start = &array_subset_start;
        let retrieve_chunk_overlap_into = &retrieve_chunk_overlap_into;
        async move {
            let chunk_subset = array.chunk_subset(&chunk_indices)?;
            let chunk_subset_overlap = chunk_subset.overlap(array_subset)?;
            let chunk_subset_in_view = chunk_subset_overlap.relative_to(array_subset_start)?;

            // SAFETY: chunks represent disjoint array subsets
            let target = unsafe { output_target.subdivide(chunk_subset_in_view) }?;

            retrieve_chunk_overlap_into(chunk_indices, chunk_subset, chunk_subset_overlap, target)
                .await
        }
    };

    ambisync::sync_only! {
        chunk_indices
            .concurrent_limit(chunk_concurrent_limit)
            .try_for_each(retrieve_chunk)?;
    }
    ambisync::async_only! {
        futures::stream::iter(chunk_indices)
            .map(Ok)
            .try_for_each_concurrent(Some(chunk_concurrent_limit), retrieve_chunk)
            .await?;
    }

    Ok(())
}

impl<TStorage: ?Sized> Array<TStorage> {
    /// Decode the encoded chunk `chunk_encoded` with `chunk_shape`.
    ///
    /// The codec chain validates the decoded bytes against `chunk_shape`.
    pub(super) fn decode_chunk(
        &self,
        chunk_encoded: Bytes,
        chunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        Ok(self
            .codecs_bound()
            .decode(
                CowBytes::Shared(chunk_encoded),
                chunk_shape,
                options,
                resources.compute(),
            )
            .map_err(ArrayError::CodecError)?
            .into_owned())
    }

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

    /// Decode the encoded chunk `chunk_encoded` with `chunk_shape` asynchronously, offloading to
    /// Rayon when eligible.
    #[cfg(feature = "async")]
    pub(super) async fn async_decode_chunk(
        &self,
        chunk_encoded: Bytes,
        chunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let work_bytes =
                zarrs_codec::plan::whole_chunk_hint(self.codecs_bound().as_ref(), chunk_shape)
                    .compute_bytes
                    .max(chunk_encoded.len() as u64);
            if crate::array::codec::driver::should_offload(work_bytes, resources) {
                let codecs = self.codecs_bound().clone();
                let shape: smallvec::SmallVec<[NonZeroU64; 4]> = chunk_shape.into();
                let options = *options;
                let compute = resources.compute().clone();
                return crate::array::codec::driver::spawn_on_rayon(move || {
                    Ok(codecs
                        .decode(CowBytes::Shared(chunk_encoded), &shape, &options, &compute)?
                        .into_owned())
                })
                .await
                .map_err(ArrayError::CodecError);
            }
        }
        self.decode_chunk(chunk_encoded, chunk_shape, options, resources)
    }

    /// Decode the encoded chunk `chunk_encoded` with `chunk_shape` directly into a `'static`
    /// [`OwnedFixedTarget`](zarrs_codec::plan::OwnedFixedTarget), offloading to Rayon when
    /// eligible.
    #[cfg(feature = "async")]
    pub(super) async fn async_decode_chunk_owned(
        &self,
        chunk_encoded: Bytes,
        chunk_shape: &[NonZeroU64],
        mut output_target: zarrs_codec::plan::OwnedFixedTarget,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let work_bytes =
                zarrs_codec::plan::whole_chunk_hint(self.codecs_bound().as_ref(), chunk_shape)
                    .compute_bytes
                    .max(chunk_encoded.len() as u64);
            if crate::array::codec::driver::should_offload(work_bytes, resources) {
                let codecs = self.codecs_bound().clone();
                let shape: smallvec::SmallVec<[NonZeroU64; 4]> = chunk_shape.into();
                let options = *options;
                let compute = resources.compute().clone();
                return crate::array::codec::driver::spawn_on_rayon(move || {
                    codecs.decode_into(
                        CowBytes::Shared(chunk_encoded).into(),
                        &shape,
                        output_target.target_mut(),
                        &options,
                        &compute,
                    )
                })
                .await
                .map_err(ArrayError::CodecError);
            }
        }
        self.decode_chunk_into(
            chunk_encoded,
            chunk_shape,
            output_target.target_mut(),
            options,
            resources,
        )
    }
}
