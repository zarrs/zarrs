use std::num::NonZeroU64;
use std::sync::Arc;

use ambisync::ambisync;
#[cfg(feature = "async")]
use futures::{StreamExt, TryStreamExt};
use inherent::inherent;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::plan::{ByteSource, TaskValue, plan_retrieve_encoded_subchunk};
use zarrs_codec::{
    ArrayBytesTarget, CodecError, EncodedSubchunk, InvalidNumberOfElementsError,
    copy_fill_value_into,
};
use zarrs_storage::Bytes;

use super::super::ArrayIndices;
use super::super::array_bytes_internal::{FixedDecodeBuffers, merge_chunks};
use super::super::concurrency::concurrency_chunks_and_codec;
#[cfg(feature = "async")]
use super::array_read_ops_common::{AsyncRetrieveInto, async_retrieve_multi_chunk_fixed_into};
use super::array_read_ops_common::{RetrieveInto, retrieve_multi_chunk_fixed_into};
use super::{
    Array, ArrayError, ArraySubsetTraits, ChunkGrid, CodecOptions, FromArrayBytes, Indexer,
    SyncArrayReadOps, SyncReadableStorageTraits, recommended_codec_concurrency,
};
#[cfg(feature = "async")]
use super::{AsyncArrayReadOps, AsyncReadableStorageTraits};
use crate::IntoConcurrentLimitIterator;
#[cfg(feature = "async")]
use crate::array::codec::AsyncArrayPartialDecoderTraits;
use crate::array::codec::SyncArrayPartialDecoderTraits;
use crate::array::codec::planned_partial_decoder::{
    PlannedArrayPartialDecoder, plan_and_drive_decode_into_sync, plan_and_drive_decode_sync,
};
#[cfg(feature = "async")]
use crate::array::codec::planned_partial_decoder::{
    plan_and_drive_decode_async, plan_and_drive_decode_into_async,
};
use crate::array::{ArrayBytes, ArraySubset, ChunkShapeTraits, Resources};

#[ambisync(
    sync(fns("async_{}", "{}_async => {}_sync"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
#[inherent]
impl<TStorage: ?Sized + AsyncReadableStorageTraits + 'static> AsyncArrayReadOps
    for Array<TStorage>
{
    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_chunk<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let options = self.codec_options();
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        super::async_retrieve_in_order(
            self.data_type(),
            self.element_order(),
            bytemuck::must_cast_slice(&chunk_shape),
            async |target| {
                self.async_retrieve_chunk_into_with_options(
                    chunk_indices,
                    target,
                    options,
                    resources,
                )
                .await
            },
            async || {
                self.async_retrieve_chunk_with_shape(
                    chunk_indices,
                    &chunk_shape,
                    options,
                    resources,
                )
                .await
            },
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_chunk_into(
        &self,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_retrieve_chunk_into_with_options(
            chunk_indices,
            output_target,
            self.codec_options(),
            resources,
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_chunks<T: FromArrayBytes>(
        &self,
        chunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_partial_chunk<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let options = self.codec_options();
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        super::validate_partial_chunk_subset(indexer, bytemuck::must_cast_slice(&chunk_shape))?;
        super::async_retrieve_in_order(
            self.data_type(),
            super::indexer_element_order(indexer, self.element_order()),
            &indexer.output_shape(),
            async |target| {
                self.async_retrieve_partial_chunk_into_with_shape(
                    chunk_indices,
                    &chunk_shape,
                    indexer,
                    target,
                    options,
                    resources,
                )
                .await
            },
            async || {
                self.async_retrieve_partial_chunk_with_shape(
                    chunk_indices,
                    &chunk_shape,
                    indexer,
                    options,
                    resources,
                )
                .await
            },
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_partial_chunk_into(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_retrieve_partial_chunk_into_with_options(
            chunk_indices,
            indexer,
            output_target,
            self.codec_options(),
            resources,
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_array_subset<T: FromArrayBytes>(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let chunks = super::array_subset_chunks(self, array_subset)?;
        let array_subset_shape = array_subset.shape();
        super::async_retrieve_in_order(
            self.data_type(),
            self.element_order(),
            &array_subset_shape,
            async |target| {
                self.async_retrieve_array_subset_into(array_subset, target, resources)
                    .await
            },
            async || {
                self.async_retrieve_array_subset_c_order(
                    array_subset,
                    &array_subset_shape,
                    &chunks,
                    resources,
                )
                .await
            },
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_encoded_chunk(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<Bytes>, ArrayError> {
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;

        Ok(storage_transformer.get(&chunk_key).await?)
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_encoded_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<Vec<Option<Bytes>>, ArrayError> {
        chunks
            .validate(self.chunk_grid_shape())
            .map_err(CodecError::from)?;
        let storage_transformer = self.async_readable_storage().await?;

        ambisync::alt!(
            sync => {
                let concurrent_limit = match (resources.compute_target(), resources.io_target()) {
                    (0, io) => io,
                    (compute, 0) => compute,
                    (compute, io) => compute.min(io),
                };
                let retrieve_encoded_chunk = |chunk_indices: ArrayIndices| {
                    Ok::<_, ArrayError>(storage_transformer.get(&self.chunk_key(&chunk_indices)?)?)
                };
                // `Indexer::iter_indices` is a sequential iterator, so collect it for parallel iteration.
                chunks
                    .iter_indices()
                    .collect::<Vec<_>>()
                    .concurrent_limit(concurrent_limit)
                    .map(retrieve_encoded_chunk)
                    .collect()
            },
            async => {
                let retrieve_encoded_chunk = |chunk_indices: ArrayIndices| {
                    let storage_transformer = storage_transformer.clone();
                    async move {
                        Ok::<_, ArrayError>(
                            storage_transformer
                                .get(&self.chunk_key(&chunk_indices)?)
                                .await?,
                        )
                    }
                };

                let futures = chunks.iter_indices().map(retrieve_encoded_chunk);
                let mut values = Vec::with_capacity(futures.size_hint().0);
                let mut results = futures::stream::iter(futures)
                    // A zero target is unconstrained, but buffered(0) never makes progress.
                    .buffered(match resources.io_target() {
                        0 => usize::MAX,
                        target => target,
                    });

                while let Some(value) = results.try_next().await? {
                    values.push(value);
                }
                Ok(values)
            },
        )
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<EncodedSubchunk>, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<EncodedSubchunk>, ArrayError> {
        let (chunk_indices, element_indices) =
            super::encoded_subchunk_address(self, level, subchunk_indices)?;
        let chunk_shape = self.chunk_shape(&chunk_indices)?;
        let chunk_key = self.chunk_key(&chunk_indices)?;
        let storage = self.async_readable_storage().await?;
        let handle = (storage, chunk_key);
        let options = self.codec_options();
        let task = plan_retrieve_encoded_subchunk(
            self.codecs_bound.clone(),
            ByteSource::external(),
            &chunk_shape,
            level,
            &element_indices,
            options,
        )?;
        let value =
            crate::array::codec::driver::async_drive(task, &handle, options, resources).await?;
        if let TaskValue::EncodedSubchunk(subchunk) = value {
            Ok(subchunk)
        } else {
            Err(CodecError::Other(format!(
                "plan_retrieve_encoded_subchunk returned unexpected value: {value:?}"
            ))
            .into())
        }
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_subchunk<T: FromArrayBytes>(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_subchunk_at_level<T: FromArrayBytes>(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_subchunks<T: FromArrayBytes>(
        &self,
        subchunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_subchunks_at_level<T: FromArrayBytes>(
        &self,
        level: usize,
        subchunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_local_subchunk_grid(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, ArrayError>;

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_local_subchunk_grid_at_level(
        &self,
        level: usize,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, ArrayError>;

    /////////////////////////////////////////////////////////////////////////////
    // Advanced methods
    /////////////////////////////////////////////////////////////////////////////

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_chunk_if_exists<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<T>, ArrayError> {
        let Some(chunk_encoded) = self.async_retrieve_encoded_chunk(chunk_indices).await? else {
            return Ok(None);
        };
        let options = self.codec_options();
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        // One retrieval decodes the chunk, and takes it so that its bytes can be decoded in place if they are unique
        let chunk_encoded = std::cell::Cell::new(Some(chunk_encoded));
        let take_encoded = || chunk_encoded.take().expect("one retrieval");
        super::retrieve_in_order(
            self.data_type(),
            self.element_order(),
            bytemuck::must_cast_slice(&chunk_shape),
            |target| {
                self.decode_chunk_into(take_encoded(), &chunk_shape, target, options, resources)
            },
            || self.decode_chunk(take_encoded(), &chunk_shape, options, resources),
        )
        .map(Some)
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_retrieve_array_subset_into(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        super::array_read_ops_common::async_retrieve_array_subset_into(
            self,
            self,
            array_subset,
            output_target,
            self.chunk_concurrent_minimum,
            self.codec_options(),
            resources,
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_partial_decoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, ArrayError> {
        self.async_partial_decoder_with_options(chunk_indices, self.codec_options(), resources)
            .await
    }
}

#[ambisync(
    sync(fns("async_{}", "{}_async => {}_sync"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
impl<TStorage: ?Sized + AsyncReadableStorageTraits + 'static> Array<TStorage> {
    /// Retrieve `array_subset`, which spans `chunks`, with elements in C order.
    ///
    /// `chunks` are the chunks intersecting `array_subset` (see [`array_subset_chunks`](super::array_subset_chunks)).
    async fn async_retrieve_array_subset_c_order(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        array_subset_shape: &[u64],
        chunks: &ArraySubset,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        let options = self.codec_options();
        let num_chunks = chunks.num_elements_usize();
        match num_chunks {
            0 => super::fill_value_bytes(
                self.data_type(),
                self.fill_value(),
                array_subset.num_elements(),
            ),
            1 => {
                let chunk_indices = chunks.start();
                let chunk_subset = self.chunk_subset(chunk_indices)?;
                if chunk_subset == array_subset {
                    // Single chunk fast path if the array subset domain matches the chunk domain
                    self.async_retrieve_chunk_with_options(chunk_indices, options, resources)
                        .await
                } else {
                    let array_subset_in_chunk_subset =
                        array_subset.relative_to(chunk_subset.start())?;
                    self.async_retrieve_partial_chunk_with_options(
                        chunk_indices,
                        &array_subset_in_chunk_subset,
                        options,
                        resources,
                    )
                    .await
                }
            }
            _ => {
                let chunk_shape = self.chunk_shape(chunks.start())?;

                // Calculate chunk/codec concurrency
                let codec_concurrency = recommended_codec_concurrency(self, &chunk_shape)?;
                let (chunk_concurrent_limit, resources) = concurrency_chunks_and_codec(
                    num_chunks,
                    self.chunk_concurrent_minimum,
                    resources,
                    &codec_concurrency,
                );

                // Delegate to appropriate helper based on data type size
                let bytes = if let Some(buffers) =
                    FixedDecodeBuffers::new(self.data_type(), array_subset_shape)
                {
                    self.async_retrieve_multi_chunk_fixed(
                        array_subset,
                        chunks,
                        buffers,
                        chunk_concurrent_limit,
                        options,
                        &resources,
                    )
                    .await?
                } else {
                    self.async_retrieve_multi_chunk_variable(
                        array_subset,
                        chunks,
                        array_subset_shape,
                        chunk_concurrent_limit,
                        options,
                        &resources,
                    )
                    .await?
                };
                bytes.validate(array_subset.num_elements(), self.data_type())?;
                Ok(bytes.into_owned())
            }
        }
    }

    /// Retrieve the chunk at `chunk_indices` in C order, or its fill value if it does not exist.
    pub(in crate::array) async fn async_retrieve_chunk_with_options(
        &self,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        self.async_retrieve_chunk_with_shape(
            chunk_indices,
            &self.chunk_shape(chunk_indices)?,
            options,
            resources,
        )
        .await
    }

    /// Retrieve the chunk at `chunk_indices` with `chunk_shape` in C order, or its fill value if it does not exist.
    async fn async_retrieve_chunk_with_shape(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        if let Some(chunk_encoded) = self.async_retrieve_encoded_chunk(chunk_indices).await? {
            self.decode_chunk(chunk_encoded, chunk_shape, options, resources)
        } else {
            super::fill_value_bytes(
                self.data_type(),
                self.fill_value(),
                chunk_shape.num_elements_u64(),
            )
        }
    }

    pub(in crate::array) async fn async_retrieve_chunk_into_with_options(
        &self,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        if output_target.num_elements() != chunk_shape.num_elements_u64() {
            return Err(ArrayError::CodecError(
                InvalidNumberOfElementsError::new(
                    output_target.num_elements(),
                    chunk_shape.num_elements_u64(),
                )
                .into(),
            ));
        }
        if let Some(chunk_encoded) = self.async_retrieve_encoded_chunk(chunk_indices).await? {
            self.decode_chunk_into(
                chunk_encoded,
                &chunk_shape,
                output_target,
                options,
                resources,
            )
        } else {
            copy_fill_value_into(self.data_type(), self.fill_value(), output_target)
                .map_err(ArrayError::CodecError)
        }
    }

    /// Retrieve the elements of `indexer` in the chunk at `chunk_indices` in C order.
    pub(in crate::array) async fn async_retrieve_partial_chunk_with_options(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        super::validate_partial_chunk_subset(indexer, bytemuck::must_cast_slice(&chunk_shape))?;
        self.async_retrieve_partial_chunk_with_shape(
            chunk_indices,
            &chunk_shape,
            indexer,
            options,
            resources,
        )
        .await
    }

    /// Retrieve the elements of `indexer` in the chunk at `chunk_indices` with `chunk_shape` in C order.
    ///
    /// `indexer` must have been validated against `chunk_shape` (see [`validate_partial_chunk_subset`](super::validate_partial_chunk_subset)).
    async fn async_retrieve_partial_chunk_with_shape(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        if indexer.covers_array(bytemuck::must_cast_slice(chunk_shape)) {
            return self
                .async_retrieve_chunk_with_shape(chunk_indices, chunk_shape, options, resources)
                .await;
        }

        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        let input_handle = (storage_transformer, chunk_key);
        let bytes = plan_and_drive_decode_async(
            self.codecs_bound().clone(),
            ByteSource::external(),
            &input_handle,
            chunk_shape,
            indexer,
            options,
            resources,
        )
        .await?;
        bytes.validate(indexer.len(), self.data_type())?;
        Ok(bytes)
    }

    pub(in crate::array) async fn async_retrieve_partial_chunk_into_with_options(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        super::validate_partial_chunk_subset(indexer, bytemuck::must_cast_slice(&chunk_shape))?;
        self.async_retrieve_partial_chunk_into_with_shape(
            chunk_indices,
            &chunk_shape,
            indexer,
            output_target,
            options,
            resources,
        )
        .await
    }

    /// Retrieve the elements of `indexer` in the chunk at `chunk_indices` with `chunk_shape` into `output_target`.
    ///
    /// `indexer` must have been validated against `chunk_shape` (see [`validate_partial_chunk_subset`](super::validate_partial_chunk_subset)).
    async fn async_retrieve_partial_chunk_into_with_shape(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if indexer.covers_array(bytemuck::must_cast_slice(chunk_shape)) {
            return self
                .async_retrieve_chunk_into_with_options(
                    chunk_indices,
                    output_target,
                    options,
                    resources,
                )
                .await;
        }

        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        let input_handle = (storage_transformer, chunk_key);
        plan_and_drive_decode_into_async(
            self.codecs_bound().clone(),
            ByteSource::external(),
            &input_handle,
            chunk_shape,
            indexer,
            output_target,
            options,
            resources,
        )
        .await?;
        Ok(())
    }

    /// Retrieve the chunk at `chunk_indices` in C order if it exists.
    pub(in crate::array) async fn async_retrieve_chunk_if_exists_with_options(
        &self,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<ArrayBytes<'static>>, ArrayError> {
        let Some(chunk_encoded) = self.async_retrieve_encoded_chunk(chunk_indices).await? else {
            return Ok(None);
        };
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        self.decode_chunk(chunk_encoded, &chunk_shape, options, resources)
            .map(Some)
    }

    pub(in crate::array) async fn async_partial_decoder_with_options(
        &self,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, ArrayError> {
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        let input_handle = Arc::new((storage_transformer, chunk_key));
        Ok(Arc::new(
            PlannedArrayPartialDecoder::prepare_async(
                self.codecs_bound().clone(),
                input_handle,
                &self.chunk_shape(chunk_indices)?,
                options,
                resources,
            )
            .await?,
        ))
    }

    /// Helper method to retrieve multiple chunks with variable-length data types.
    /// Also handles optional data types with variable-length inner types (including nested optionals).
    pub(crate) async fn async_retrieve_multi_chunk_variable(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunks: &dyn ArraySubsetTraits,
        array_subset_shape: &[u64],
        chunk_concurrent_limit: usize,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, ArrayError> {
        let array_subset_start = array_subset.start();
        let retrieve_chunk = |chunk_indices: ArrayIndices| {
            let array_subset_start = &array_subset_start;
            async move {
                let chunk_subset = self.chunk_subset(&chunk_indices)?;
                let chunk_subset_overlap = chunk_subset.overlap(array_subset)?;
                Ok::<_, ArrayError>((
                    self.async_retrieve_partial_chunk_with_options(
                        &chunk_indices,
                        &chunk_subset_overlap.relative_to(chunk_subset.start())?,
                        options,
                        resources,
                    )
                    .await?,
                    chunk_subset_overlap.relative_to(array_subset_start)?,
                ))
            }
        };
        let chunk_bytes_and_subsets = ambisync::alt!(
            sync => {
                chunks
                    .indices()
                    .concurrent_limit(chunk_concurrent_limit)
                    .map(retrieve_chunk)
                    .collect::<Result<Vec<_>, _>>()?
            },
            async => {
                let indices = chunks.indices();
                let indices = indices.iter();
                let mut values = Vec::with_capacity(indices.size_hint().0);
                let mut results = futures::stream::iter(indices)
                    .map(retrieve_chunk)
                    .buffered(chunk_concurrent_limit);

                while let Some(value) = results.try_next().await? {
                    values.push(value);
                }
                values
            },
        );
        Ok(merge_chunks(
            chunk_bytes_and_subsets,
            array_subset_shape,
            self.data_type(),
        )?)
    }

    /// Helper method to retrieve multiple chunks with fixed-length data types.
    /// Also handles optional data types with fixed-length inner types (including nested optionals).
    pub(crate) async fn async_retrieve_multi_chunk_fixed(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunks: &dyn ArraySubsetTraits,
        mut buffers: FixedDecodeBuffers,
        chunk_concurrent_limit: usize,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, ArrayError> {
        async_retrieve_multi_chunk_fixed_into(
            self,
            array_subset,
            chunks,
            chunk_concurrent_limit,
            &buffers.target()?,
            |chunk_indices, chunk_subset, overlap, mut target| async move {
                self.async_retrieve_partial_chunk_into_with_options(
                    &chunk_indices,
                    &overlap.relative_to(chunk_subset.start())?,
                    &mut target,
                    options,
                    resources,
                )
                .await
            },
        )
        .await?;
        // SAFETY: decoding covers the array subset and satisfies the target's output requirements
        Ok(unsafe { buffers.into_array_bytes() })
    }
}

#[ambisync(
    sync(
        fns("async_{}"),
        types("Async{} => Sync{}", AsyncRetrieveInto => RetrieveInto)
    ),
    async(feature = "async", attr = #[maybe_send_sync::async_trait])
)]
impl<TStorage: ?Sized + AsyncReadableStorageTraits + 'static> AsyncRetrieveInto
    for Array<TStorage>
{
    async fn retrieve_chunk_into(
        &self,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_retrieve_chunk_into_with_options(
            chunk_indices,
            output_target,
            options,
            resources,
        )
        .await
    }

    async fn retrieve_partial_chunk_into(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_retrieve_partial_chunk_into_with_options(
            chunk_indices,
            indexer,
            output_target,
            options,
            resources,
        )
        .await
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    #![expect(clippy::single_range_in_vec_init)]
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use super::*;
    use crate::array::{ArrayBuilder, ArraySubset, ChunkGridDecodedRef, data_type};
    use zarrs_storage::store::MemoryStore;

    /// Reads in F order return F-ordered elements, including the fill value of missing chunks.
    #[test]
    fn retrieve_labels_f_order() -> Result<(), Box<dyn std::error::Error>> {
        use crate::array::{ElementOrder, Tensor};
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![2, 9], vec![2, 3], data_type::uint8(), 0u8)
            .build(store, "/array")?;
        let c_order: Vec<u8> = (1..13).collect();
        array.store_array_subset(&[0..2, 0..6], &c_order, &Resources::default())?;
        let array = array.with_element_order(ElementOrder::F);
        let resources = Resources::default();

        let tensor: Tensor<'static> = array.retrieve_chunk(&[0, 1], &resources)?;
        assert_eq!(tensor.order(), ElementOrder::F);
        assert_eq!(tensor.as_parts().0, [4, 10, 5, 11, 6, 12]);
        let tensor: Tensor<'static> = array.retrieve_chunk(&[0, 2], &resources)?;
        assert_eq!(tensor.order(), ElementOrder::F);
        assert_eq!(tensor.as_parts().0, [0; 6]);
        let tensor: Tensor<'static> = array.retrieve_array_subset(&[0..2, 1..5], &resources)?;
        assert_eq!(tensor.order(), ElementOrder::F);
        assert_eq!(tensor.as_parts().0, [2, 8, 3, 9, 4, 10, 5, 11]);
        let tensor: Tensor<'static> = array.retrieve_partial_chunk(
            &[0, 0],
            &ArraySubset::new_with_ranges(&[0..2, 1..3]),
            &resources,
        )?;
        assert_eq!(tensor.order(), ElementOrder::F);
        assert_eq!(tensor.as_parts().0, [2, 8, 3, 9]);

        // The C and F orders of a single row coincide
        let tensor: Tensor<'static> = array.retrieve_array_subset(&[1..2, 1..5], &resources)?;
        assert_eq!(tensor.order(), ElementOrder::F);
        assert_eq!(tensor.as_parts().0, [8, 9, 10, 11]);
        Ok(())
    }

    fn array_read_ops_subchunks_impl(sharded: bool) -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint16(), 0u16);
        if sharded {
            builder.subchunk_shape(vec![2, 2]);
        }
        let array = builder.build(store, "/array")?;

        let data: Vec<u16> = (0..array.shape().iter().product())
            .map(|i| i as u16)
            .collect();
        array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;

        if sharded {
            let subchunk_grid = array.subchunk_grid().as_chunk_grid().unwrap();
            assert_eq!(
                subchunk_grid.chunk_shape(&vec![0; array.dimensionality()])?,
                Some(vec![NonZeroU64::new(2).unwrap(); 2])
            );
            assert_eq!(subchunk_grid.grid_shape(), &[4, 4]);

            let compare =
                array.retrieve_array_subset::<Vec<u16>>(&[4..6, 6..8], &Resources::default())?;
            let test = array.retrieve_subchunk::<Vec<u16>>(&[2, 3], &Resources::default())?;
            assert_eq!(compare, test);

            let local_subchunk_grid = array.local_subchunk_grid(&[0, 0], &Resources::default())?;
            assert_eq!(
                local_subchunk_grid.unwrap().chunk_shape(&[0, 0])?.unwrap(),
                vec![NonZeroU64::new(2).unwrap(); 2]
            );

            #[cfg(feature = "ndarray")]
            {
                let compare = array.retrieve_array_subset::<ndarray::ArrayD<u16>>(
                    &[4..6, 6..8],
                    &Resources::default(),
                )?;
                let test = array
                    .retrieve_subchunk::<ndarray::ArrayD<u16>>(&[2, 3], &Resources::default())?;
                assert_eq!(compare, test);
            }

            let subset = ArraySubset::new_with_ranges(&[2..6, 2..6]);
            let subchunks = ArraySubset::new_with_ranges(&[1..3, 1..3]);
            let compare =
                array.retrieve_array_subset::<Vec<u16>>(&subset, &Resources::default())?;
            let test = array.retrieve_subchunks::<Vec<u16>>(&subchunks, &Resources::default())?;
            assert_eq!(compare, test);

            #[cfg(feature = "ndarray")]
            {
                let compare = array.retrieve_array_subset::<ndarray::ArrayD<u16>>(
                    &subset,
                    &Resources::default(),
                )?;
                let test = array.retrieve_subchunks::<ndarray::ArrayD<u16>>(
                    &subchunks,
                    &Resources::default(),
                )?;
                assert_eq!(compare, test);
            }
        } else {
            assert!(matches!(array.subchunk_grid(), ChunkGridDecodedRef::None));
            assert!(
                array
                    .local_subchunk_grid(&[0, 0], &Resources::default())?
                    .is_none()
            );

            let chunks = ArraySubset::new_with_ranges(&[0..2, 0..2]);
            assert!(matches!(
                array.retrieve_subchunk::<Vec<u16>>(&[1, 1], &Resources::default()),
                Err(ArrayError::MissingSubchunkGrid)
            ));
            assert!(matches!(
                array.retrieve_subchunks::<Vec<u16>>(&chunks, &Resources::default()),
                Err(ArrayError::MissingSubchunkGrid)
            ));
        }

        assert!(
            array
                .retrieve_subchunk::<Vec<u16>>(&[0], &Resources::default())
                .is_err()
        );
        assert!(
            array
                .retrieve_subchunks::<Vec<u16>>(&[0..1], &Resources::default())
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn array_read_ops_subchunks_sharded() -> Result<(), Box<dyn std::error::Error>> {
        array_read_ops_subchunks_impl(true)
    }

    #[test]
    fn array_read_ops_subchunks_unsharded() -> Result<(), Box<dyn std::error::Error>> {
        array_read_ops_subchunks_impl(false)
    }
}
