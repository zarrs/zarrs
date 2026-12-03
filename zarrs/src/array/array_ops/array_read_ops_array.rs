use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ambisync::ambisync;
#[cfg(feature = "async")]
use futures::{StreamExt, TryStreamExt};
use inherent::inherent;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::plan::{ByteSource, TaskValue, plan_retrieve_encoded_subchunk};
#[cfg(feature = "async")]
use zarrs_codec::plan::{OwnedFixedTarget, OwnedOutput, PlanIndexer};
use zarrs_codec::{
    ArrayBytesTarget, ArrayToBytesCodecTraits, CodecError, CowBytes, EncodedSubchunk,
    InvalidNumberOfElementsError, copy_fill_value_into,
};
use zarrs_storage::{Bytes, MaybeSend, MaybeSync, ReadHints, StorageError, StoreKey};

use super::super::ArrayIndices;
use super::super::array_bytes_internal::{FixedDecodeBuffers, merge_chunks};
use super::super::concurrency::ChunkConcurrency;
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
use crate::array::ElementOrder;
#[cfg(feature = "async")]
use crate::array::codec::AsyncArrayPartialDecoderTraits;
use crate::array::codec::driver::{ChunkIoProbe, ChunkIoSample, ChunkWork, drive_chunks_on_pool};
use crate::array::codec::planned_partial_decoder::{
    NoExternalHandle, PlannedArrayPartialDecoder, RangedWholeIfExists,
    plan_and_drive_decode_into_sync, plan_and_drive_decode_sync,
    plan_and_drive_ranged_whole_decode_if_exists_into_sync,
    plan_and_drive_ranged_whole_decode_if_exists_sync,
    plan_and_drive_ranged_whole_decode_into_sync, plan_and_drive_ranged_whole_decode_sync,
};
#[cfg(feature = "async")]
use crate::array::codec::planned_partial_decoder::{
    plan_and_drive_decode_async, plan_and_drive_decode_into_async,
    plan_and_drive_decode_owned_async, plan_and_drive_ranged_whole_decode_async,
    plan_and_drive_ranged_whole_decode_if_exists_async,
    plan_and_drive_ranged_whole_decode_if_exists_into_async,
    plan_and_drive_ranged_whole_decode_if_exists_owned_async,
    plan_and_drive_ranged_whole_decode_into_async, plan_and_drive_ranged_whole_decode_owned_async,
};
use crate::array::codec::{CodecIoError, SyncArrayPartialDecoderTraits};
use crate::array::{ArrayBytes, ArraySubset, ChunkShape, ChunkShapeTraits, Resources};

fn is_precondition_failed_codec_io(err: &CodecIoError) -> bool {
    matches!(
        err,
        CodecIoError::Storage(StorageError::PreconditionFailed(_))
    )
}

#[cfg(feature = "async")]
fn is_precondition_failed_array(err: &ArrayError) -> bool {
    matches!(
        err,
        ArrayError::StorageError(StorageError::PreconditionFailed(_))
    )
}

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
        let shape_u64 = bytemuck::must_cast_slice(&chunk_shape);
        ambisync::async_only! {
            if self.element_order().is_reordered(shape_u64)
                && self.should_offload_fixed_work(
                    chunk_shape.num_elements_u64(),
                    &chunk_shape,
                    resources,
                )
                // SAFETY: compact F-order strides map distinct indices to distinct elements.
                && let Some((owned, target)) = unsafe {
                    OwnedOutput::new_strided(
                        self.data_type(),
                        shape_u64,
                        &ElementOrder::F.strides(shape_u64),
                    )
                }?
            {
                match self
                    .async_retrieve_chunk_owned_with_shape(
                        chunk_indices,
                        &chunk_shape,
                        target,
                        options,
                        resources,
                    )
                    .await
                {
                    Ok(()) => {
                        // SAFETY: retrieval wrote every element and valid 0/1 mask bytes, and
                        // `target` was dropped inside `async_retrieve_chunk_owned_with_shape`.
                        let bytes = unsafe { owned.into_array_bytes() }?;
                        return T::from_array_bytes(
                            bytes,
                            shape_u64,
                            self.data_type(),
                            ElementOrder::F,
                        );
                    }
                    Err(err) if is_precondition_failed_array(&err) => {
                        drop(owned);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        super::async_retrieve_in_order(
            self.data_type(),
            self.element_order(),
            shape_u64,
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
        let order = super::indexer_element_order(indexer, self.element_order());
        let output_shape = indexer.output_shape();
        ambisync::async_only! {
            if order.is_reordered(&output_shape)
                && let Some(subset) = indexer.as_array_subset()
                && self.should_offload_fixed_work(
                    subset.num_elements(),
                    &chunk_shape,
                    resources,
                )
                // SAFETY: compact F-order strides map distinct indices to distinct elements.
                && let Some((owned, target)) = unsafe {
                    OwnedOutput::new_strided(
                        self.data_type(),
                        &output_shape,
                        &ElementOrder::F.strides(&output_shape),
                    )
                }?
            {
                match self
                    .async_retrieve_partial_chunk_owned_with_shape(
                        chunk_indices,
                        &chunk_shape,
                        subset.to_array_subset(),
                        target,
                        options,
                        resources,
                    )
                    .await
                {
                    Ok(()) => {
                        // SAFETY: retrieval wrote every element and valid 0/1 mask bytes, and
                        // `target` was dropped inside `async_retrieve_partial_chunk_owned_with_shape`.
                        let bytes = unsafe { owned.into_array_bytes() }?;
                        return T::from_array_bytes(
                            bytes,
                            &output_shape,
                            self.data_type(),
                            ElementOrder::F,
                        );
                    }
                    Err(err) if is_precondition_failed_array(&err) => {
                        drop(owned);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        super::async_retrieve_in_order(
            self.data_type(),
            order,
            &output_shape,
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
        ambisync::async_only! {
            if self.element_order().is_reordered(&array_subset_shape)
                && !chunks.is_empty()
                && self.should_offload_fixed_work(
                    array_subset.num_elements(),
                    &self.chunk_shape(chunks.start())?,
                    resources,
                )
                // SAFETY: compact F-order strides map distinct indices to distinct elements.
                && let Some((owned, target)) = unsafe {
                    OwnedOutput::new_strided(
                        self.data_type(),
                        &array_subset_shape,
                        &ElementOrder::F.strides(&array_subset_shape),
                    )
                }?
            {
                match self
                    .async_retrieve_array_subset_into_owned(
                        array_subset,
                        &chunks,
                        target,
                        self.codec_options(),
                        resources,
                    )
                    .await
                {
                    Ok(()) => {
                        // SAFETY: retrieval wrote every element and valid 0/1 mask bytes, and
                        // `target` was dropped inside `async_retrieve_array_subset_into_owned`.
                        let bytes = unsafe { owned.into_array_bytes() }?;
                        return T::from_array_bytes(
                            bytes,
                            &array_subset_shape,
                            self.data_type(),
                            ElementOrder::F,
                        );
                    }
                    Err(err) if is_precondition_failed_array(&err) => {
                        drop(owned);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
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
        let drive_res = ambisync::alt!(
            sync => crate::array::codec::driver::drive(task, &handle, options, resources),
            async => crate::array::codec::driver::async_drive_offload(task, &handle, options, resources).await,
        );
        let value = match drive_res {
            Ok(value) => value,
            Err(err) if is_precondition_failed_codec_io(&err) => {
                // Concurrent overwrite invalidated the conditional range read; fall back to a
                // single atomic full read and locate in memory.
                let source = match handle.0.get(&handle.1).await? {
                    Some(encoded) => ByteSource::memory(CowBytes::Shared(encoded)),
                    None => ByteSource::missing(),
                };
                let task = plan_retrieve_encoded_subchunk(
                    self.codecs_bound.clone(),
                    source,
                    &chunk_shape,
                    level,
                    &element_indices,
                    options,
                )?;
                ambisync::alt!(
                    sync => crate::array::codec::driver::drive(task, &NoExternalHandle, options, resources)?,
                    async => crate::array::codec::driver::async_drive_offload(task, &NoExternalHandle, options, resources).await?,
                )
            }
            Err(err) => return Err(err.into()),
        };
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
        let options = self.codec_options();
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let shape_u64 = bytemuck::must_cast_slice(&chunk_shape);
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        if self.should_ranged_whole_decode(storage_transformer.read_hints(), &chunk_shape) {
            let input_handle = (storage_transformer.clone(), chunk_key.clone());
            if !self.element_order().is_reordered(shape_u64) {
                match plan_and_drive_ranged_whole_decode_if_exists_async(
                    self.codecs_bound().clone(),
                    &input_handle,
                    &chunk_shape,
                    options,
                    resources,
                )
                .await
                {
                    Ok(RangedWholeIfExists::Missing) => return Ok(None),
                    Ok(RangedWholeIfExists::Present(bytes)) => {
                        return T::from_array_bytes(
                            bytes,
                            shape_u64,
                            self.data_type(),
                            self.element_order(),
                        )
                        .map(Some);
                    }
                    Ok(RangedWholeIfExists::Unknown) => {}
                    Err(err) if is_precondition_failed_codec_io(&err) => {}
                    Err(err) => return Err(err.into()),
                }
            } else {
                let fall_back_to_get = ambisync::alt!(
                    sync => false,
                    async => {
                        if self.should_offload_fixed_work(
                            chunk_shape.num_elements_u64(),
                            &chunk_shape,
                            resources,
                        )
                            // SAFETY: compact F-order strides map distinct indices to distinct elements.
                            && let Some((owned, target)) = unsafe {
                                OwnedOutput::new_strided(
                                    self.data_type(),
                                    shape_u64,
                                    &ElementOrder::F.strides(shape_u64),
                                )
                            }?
                        {
                            match plan_and_drive_ranged_whole_decode_if_exists_owned_async(
                                self.codecs_bound().clone(),
                                &input_handle,
                                &chunk_shape,
                                target,
                                options,
                                resources,
                            )
                            .await
                            {
                                Ok(RangedWholeIfExists::Missing) => return Ok(None),
                                Ok(RangedWholeIfExists::Present(())) => {
                                    // SAFETY: retrieval wrote every element and valid 0/1 mask bytes,
                                    // and `target` was dropped before returning.
                                    let bytes = unsafe { owned.into_array_bytes() }?;
                                    return T::from_array_bytes(
                                        bytes,
                                        shape_u64,
                                        self.data_type(),
                                        ElementOrder::F,
                                    )
                                    .map(Some);
                                }
                                Ok(RangedWholeIfExists::Unknown) => {
                                    drop(owned);
                                    true
                                }
                                Err(err) if is_precondition_failed_codec_io(&err) => {
                                    drop(owned);
                                    true
                                }
                                Err(err) => return Err(err.into()),
                            }
                        } else {
                            false
                        }
                    },
                );
                if !fall_back_to_get {
                    if let Some(mut buffers) = FixedDecodeBuffers::new(self.data_type(), shape_u64)
                    {
                        match plan_and_drive_ranged_whole_decode_if_exists_into_async(
                            self.codecs_bound().clone(),
                            &input_handle,
                            &chunk_shape,
                            &mut buffers.target_in_order(crate::array::ElementOrder::F)?,
                            options,
                            resources,
                        )
                        .await
                        {
                            Ok(RangedWholeIfExists::Missing) => return Ok(None),
                            Ok(RangedWholeIfExists::Present(())) => {
                                // SAFETY: ranged whole decode wrote every element and valid 0/1 mask bytes.
                                return unsafe {
                                    super::from_f_order_buffers(
                                        buffers,
                                        shape_u64,
                                        self.data_type(),
                                    )
                                }
                                .map(Some);
                            }
                            Ok(RangedWholeIfExists::Unknown) => {}
                            Err(err) if is_precondition_failed_codec_io(&err) => {}
                            Err(err) => return Err(err.into()),
                        }
                    } else {
                        match plan_and_drive_ranged_whole_decode_if_exists_async(
                            self.codecs_bound().clone(),
                            &input_handle,
                            &chunk_shape,
                            options,
                            resources,
                        )
                        .await
                        {
                            Ok(RangedWholeIfExists::Missing) => return Ok(None),
                            Ok(RangedWholeIfExists::Present(bytes)) => {
                                return super::from_c_order_in_f_order(
                                    &bytes,
                                    shape_u64,
                                    self.data_type(),
                                )
                                .map(Some);
                            }
                            Ok(RangedWholeIfExists::Unknown) => {}
                            Err(err) if is_precondition_failed_codec_io(&err) => {}
                            Err(err) => return Err(err.into()),
                        }
                    }
                }
            }
        }
        let Some(chunk_encoded) = storage_transformer.get(&chunk_key).await? else {
            return Ok(None);
        };
        ambisync::alt!(
            sync => {
                // One retrieval decodes the chunk, and takes it so that its bytes can be decoded in place if they are unique
                let chunk_encoded = std::cell::Cell::new(Some(chunk_encoded));
                let take_encoded = || chunk_encoded.take().expect("one retrieval");
                super::retrieve_in_order(
                    self.data_type(),
                    self.element_order(),
                    shape_u64,
                    |target| {
                        self.decode_chunk_into(take_encoded(), &chunk_shape, target, options, resources)
                    },
                    || self.decode_chunk(take_encoded(), &chunk_shape, options, resources),
                )
                .map(Some)
            },
            async => {
                self.async_decode_chunk_in_order(chunk_encoded, &chunk_shape, options, resources)
                    .await
                    .map(Some)
            },
        )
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
                let concurrency = ChunkConcurrency::new(
                    num_chunks,
                    self.chunk_concurrent_minimum,
                    resources,
                    &codec_concurrency,
                );

                // Delegate to appropriate helper based on data type size
                let bytes = ambisync::alt!(
                    sync => {
                        if let Some(buffers) =
                            FixedDecodeBuffers::new(self.data_type(), array_subset_shape)
                        {
                            self.retrieve_multi_chunk_fixed(
                                array_subset,
                                chunks,
                                buffers,
                                &concurrency,
                                options,
                            )?
                        } else {
                            self.retrieve_multi_chunk_variable(
                                array_subset,
                                chunks,
                                array_subset_shape,
                                &concurrency,
                                options,
                            )?
                        }
                    },
                    async => {
                        let owned_result = if self.should_offload_fixed_work(
                            array_subset.num_elements(),
                            &chunk_shape,
                            &concurrency.io_resources,
                        ) && let Some((owned, owned_target)) =
                            OwnedOutput::new(self.data_type(), array_subset_shape)?
                        {
                            match self
                                .async_retrieve_multi_chunk_fixed_owned(
                                    array_subset,
                                    chunks,
                                    owned_target,
                                    concurrency.io_outer,
                                    options,
                                    &concurrency.io_resources,
                                )
                                .await
                            {
                                Ok(()) => {
                                    // SAFETY: chunks cover `array_subset`, every chunk wrote its
                                    // disjoint slice, and `owned_target` was dropped inside
                                    // `async_retrieve_multi_chunk_fixed_owned`.
                                    Some(unsafe { owned.into_array_bytes() }?)
                                }
                                Err(err) if is_precondition_failed_array(&err) => {
                                    drop(owned);
                                    None
                                }
                                Err(err) => return Err(err),
                            }
                        } else {
                            None
                        };
                        if let Some(bytes) = owned_result {
                            bytes
                        } else if let Some(buffers) =
                            FixedDecodeBuffers::new(self.data_type(), array_subset_shape)
                        {
                            self.async_retrieve_multi_chunk_fixed(
                                array_subset,
                                chunks,
                                buffers,
                                &concurrency,
                                options,
                            )
                            .await?
                        } else {
                            self.async_retrieve_multi_chunk_variable(
                                array_subset,
                                chunks,
                                array_subset_shape,
                                &concurrency,
                                options,
                            )
                            .await?
                        }
                    },
                );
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
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        if self.should_ranged_whole_decode(storage_transformer.read_hints(), chunk_shape) {
            let input_handle = (storage_transformer.clone(), chunk_key.clone());
            match plan_and_drive_ranged_whole_decode_async(
                self.codecs_bound().clone(),
                &input_handle,
                chunk_shape,
                options,
                resources,
            )
            .await
            {
                Ok(bytes) => return Ok(bytes),
                Err(err) if is_precondition_failed_codec_io(&err) => {
                    // Concurrent overwrite invalidated the conditional range read; fall back to a
                    // single atomic full read.
                }
                Err(err) => return Err(err.into()),
            }
        }
        if let Some(chunk_encoded) = storage_transformer.get(&chunk_key).await? {
            ambisync::alt!(
                sync => self.decode_chunk(chunk_encoded, chunk_shape, options, resources),
                async => self.async_decode_chunk(chunk_encoded, chunk_shape, options, resources).await,
            )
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
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        if self.should_ranged_whole_decode(storage_transformer.read_hints(), &chunk_shape) {
            let input_handle = (storage_transformer.clone(), chunk_key.clone());
            match plan_and_drive_ranged_whole_decode_into_async(
                self.codecs_bound().clone(),
                &input_handle,
                &chunk_shape,
                output_target,
                options,
                resources,
            )
            .await
            {
                Ok(()) => return Ok(()),
                Err(err) if is_precondition_failed_codec_io(&err) => {
                    // Fall back to a single atomic full read.
                }
                Err(err) => return Err(err.into()),
            }
        }
        if let Some(chunk_encoded) = storage_transformer.get(&chunk_key).await? {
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
        let bytes = match plan_and_drive_decode_async(
            self.codecs_bound().clone(),
            ByteSource::external(),
            &input_handle,
            chunk_shape,
            indexer,
            options,
            resources,
        )
        .await
        {
            Ok(bytes) => bytes,
            Err(err) if is_precondition_failed_codec_io(&err) => {
                self.async_retrieve_partial_chunk_full_fallback(
                    &input_handle,
                    chunk_shape,
                    indexer,
                    options,
                    resources,
                )
                .await?
            }
            Err(err) => return Err(err.into()),
        };
        bytes.validate(indexer.len(), self.data_type())?;
        Ok(bytes)
    }

    #[cold]
    #[inline(never)]
    async fn async_retrieve_partial_chunk_full_fallback(
        &self,
        input_handle: &(Arc<dyn AsyncReadableStorageTraits>, zarrs_storage::StoreKey),
        chunk_shape: &[NonZeroU64],
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        let source = match input_handle.0.get(&input_handle.1).await? {
            Some(encoded) => ByteSource::memory(CowBytes::Shared(encoded)),
            None => ByteSource::missing(),
        };
        Ok(plan_and_drive_decode_async(
            self.codecs_bound().clone(),
            source,
            &NoExternalHandle,
            chunk_shape,
            indexer,
            options,
            resources,
        )
        .await?)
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
        match plan_and_drive_decode_into_async(
            self.codecs_bound().clone(),
            ByteSource::external(),
            &input_handle,
            chunk_shape,
            indexer,
            output_target,
            options,
            resources,
        )
        .await
        {
            Ok(()) => Ok(()),
            Err(err) if is_precondition_failed_codec_io(&err) => {
                self.async_retrieve_partial_chunk_into_full_fallback(
                    &input_handle,
                    chunk_shape,
                    indexer,
                    output_target,
                    options,
                    resources,
                )
                .await
            }
            Err(err) => Err(err.into()),
        }
    }

    #[cold]
    #[inline(never)]
    async fn async_retrieve_partial_chunk_into_full_fallback(
        &self,
        input_handle: &(Arc<dyn AsyncReadableStorageTraits>, zarrs_storage::StoreKey),
        chunk_shape: &[NonZeroU64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let source = match input_handle.0.get(&input_handle.1).await? {
            Some(encoded) => ByteSource::memory(CowBytes::Shared(encoded)),
            None => ByteSource::missing(),
        };
        plan_and_drive_decode_into_async(
            self.codecs_bound().clone(),
            source,
            &NoExternalHandle,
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
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        if self.should_ranged_whole_decode(storage_transformer.read_hints(), &chunk_shape) {
            let input_handle = (storage_transformer.clone(), chunk_key.clone());
            match plan_and_drive_ranged_whole_decode_if_exists_async(
                self.codecs_bound().clone(),
                &input_handle,
                &chunk_shape,
                options,
                resources,
            )
            .await
            {
                Ok(RangedWholeIfExists::Missing) => return Ok(None),
                Ok(RangedWholeIfExists::Present(bytes)) => return Ok(Some(bytes)),
                Ok(RangedWholeIfExists::Unknown) => {}
                Err(err) if is_precondition_failed_codec_io(&err) => {}
                Err(err) => return Err(err.into()),
            }
        }
        let Some(chunk_encoded) = storage_transformer.get(&chunk_key).await? else {
            return Ok(None);
        };
        ambisync::alt!(
            sync => self.decode_chunk(chunk_encoded, &chunk_shape, options, resources).map(Some),
            async => self.async_decode_chunk(chunk_encoded, &chunk_shape, options, resources).await.map(Some),
        )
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
        concurrency: &ChunkConcurrency,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'_>, ArrayError> {
        let array_subset_start = array_subset.start();
        let resources = ambisync::alt!(
            sync => &concurrency.compute_resources,
            async => &concurrency.io_resources,
        );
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
                let probe = ChunkIoProbe::new(
                    chunks.num_elements_usize(),
                    concurrency.io_outer,
                    concurrency.compute_outer,
                    &concurrency.io_resources,
                );
                let deferred = Mutex::new(Vec::new());
                let values = chunks
                    .indices()
                    .concurrent_limit(concurrency.compute_outer)
                    .map(|chunk_indices| {
                        let sample = match probe.as_ref().map(ChunkIoProbe::begin) {
                            None => None,
                            Some(Some(sample)) => Some(sample),
                            Some(None) => {
                                lock_deferred(&deferred).push(chunk_indices);
                                return Ok(None);
                            }
                        };
                        if let (Some(probe), Some(sample)) = (&probe, sample)
                            && sample.is_timed()
                        {
                            return self
                                .retrieve_sampled_chunk(
                                    probe,
                                    sample,
                                    chunk_indices,
                                    array_subset,
                                    &array_subset_start,
                                    options,
                                    resources,
                                )
                                .map(Some);
                        }
                        retrieve_chunk(chunk_indices).map(Some)
                    })
                    .collect::<Result<Vec<_>, ArrayError>>()?;
                let mut values: Vec<_> = values.into_iter().flatten().collect();
                let deferred = deferred.into_inner().unwrap_or_else(PoisonError::into_inner);
                if !deferred.is_empty() {
                    self.retrieve_multi_chunk_variable_on_io_pool(
                        array_subset,
                        deferred,
                        concurrency,
                        options,
                        &mut values,
                    )?;
                }
                values
            },
            async => {
                let indices = chunks.indices();
                let indices = indices.iter();
                let mut values = Vec::with_capacity(indices.size_hint().0);
                let mut results = futures::stream::iter(indices)
                    .map(retrieve_chunk)
                    .buffered(concurrency.io_outer);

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
        concurrency: &ChunkConcurrency,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'_>, ArrayError> {
        let target = buffers.target()?;
        ambisync::alt!(
            sync => self.retrieve_multi_chunk_fixed_into_target(
                array_subset,
                chunks,
                &target,
                concurrency,
                options,
            )?,
            async => async_retrieve_multi_chunk_fixed_into(
                self,
                array_subset,
                &chunks.indices(),
                concurrency.io_outer,
                &target,
                |chunk_indices, chunk_subset, overlap, mut target| async move {
                    self.async_retrieve_partial_chunk_into_with_options(
                        &chunk_indices,
                        &overlap.relative_to(chunk_subset.start())?,
                        &mut target,
                        options,
                        &concurrency.io_resources,
                    )
                    .await
                },
            )
            .await?,
        );
        drop(target);
        // SAFETY: decoding covers the array subset and satisfies the target's output requirements
        Ok(unsafe { buffers.into_array_bytes() })
    }
}

/// A whole chunk of a multi-chunk read, fetched on the I/O pool and decoded on the caller.
struct WholeChunkFetch {
    key: StoreKey,
    chunk_shape: ChunkShape,
    /// The chunk subset relative to the array subset.
    in_view: ArraySubset,
}

/// A partial chunk of a multi-chunk read, retrieved on the I/O pool.
struct PartialChunkRun {
    chunk_indices: ArrayIndices,
    /// The overlap of the chunk and the array subset, relative to the chunk.
    in_chunk: ArraySubset,
    /// The overlap of the chunk and the array subset, relative to the array subset.
    in_view: ArraySubset,
}

fn lock_deferred(deferred: &Mutex<Vec<ArrayIndices>>) -> MutexGuard<'_, Vec<ArrayIndices>> {
    deferred.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<TStorage: ?Sized + SyncReadableStorageTraits + 'static> Array<TStorage> {
    /// Retrieve `array_subset`, which spans `chunks`, into `output_target` with fixed-length data.
    ///
    /// Chunks run inline under a [`ChunkIoProbe`], and any it defers because a chunk fetch was slow
    /// run on the I/O pool.
    fn retrieve_multi_chunk_fixed_into_target(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunks: &dyn ArraySubsetTraits,
        output_target: &ArrayBytesTarget<'_>,
        concurrency: &ChunkConcurrency,
        options: &CodecOptions,
    ) -> Result<(), ArrayError> {
        let probe = ChunkIoProbe::new(
            chunks.num_elements_usize(),
            concurrency.io_outer,
            concurrency.compute_outer,
            &concurrency.io_resources,
        );
        let deferred = Mutex::new(Vec::new());
        retrieve_multi_chunk_fixed_into(
            self,
            array_subset,
            &chunks.indices(),
            concurrency.compute_outer,
            output_target,
            |chunk_indices, chunk_subset, overlap, mut target| {
                let sample = match probe.as_ref().map(ChunkIoProbe::begin) {
                    None => None,
                    Some(Some(sample)) => Some(sample),
                    Some(None) => {
                        lock_deferred(&deferred).push(chunk_indices);
                        return Ok(());
                    }
                };
                if let (Some(probe), Some(sample)) = (&probe, sample)
                    && sample.is_timed()
                {
                    return self.retrieve_sampled_chunk_into(
                        probe,
                        sample,
                        &chunk_indices,
                        &chunk_subset,
                        &overlap,
                        &mut target,
                        options,
                        &concurrency.compute_resources,
                    );
                }
                self.retrieve_partial_chunk_into_with_options(
                    &chunk_indices,
                    &overlap.relative_to(chunk_subset.start())?,
                    &mut target,
                    options,
                    &concurrency.compute_resources,
                )
            },
        )?;
        let deferred = deferred
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if deferred.is_empty() {
            return Ok(());
        }

        let storage = self.readable_storage()?;
        self.drive_multi_chunk_on_io_pool(
            array_subset,
            deferred,
            storage.read_hints(),
            concurrency,
            &|job: WholeChunkFetch| Ok((storage.get(&job.key)?, job)),
            &|(bytes, job): (Option<Bytes>, WholeChunkFetch)| {
                // SAFETY: chunks represent disjoint array subsets
                let mut target = unsafe { output_target.subdivide(job.in_view) }?;
                if let Some(bytes) = bytes {
                    self.decode_chunk_into(
                        bytes,
                        &job.chunk_shape,
                        &mut target,
                        options,
                        &concurrency.compute_resources,
                    )
                } else {
                    copy_fill_value_into(self.data_type(), self.fill_value(), &mut target)
                        .map_err(ArrayError::CodecError)
                }
            },
            &|job: PartialChunkRun| {
                // SAFETY: chunks represent disjoint array subsets
                let mut target = unsafe { output_target.subdivide(job.in_view) }?;
                self.retrieve_partial_chunk_into_with_options(
                    &job.chunk_indices,
                    &job.in_chunk,
                    &mut target,
                    options,
                    &concurrency.io_resources,
                )
            },
            |()| {},
        )
    }

    /// Fetch the chunk at `chunk_indices` for a timed probe `sample`, timing only its storage
    /// request, if `overlap` covers the chunk and it is read with a single request.
    ///
    /// Otherwise returns `None` without fetching, and the caller retrieves the chunk and finishes
    /// `sample` with [`ChunkIoProbe::end_run`].
    fn sampled_whole_chunk_fetch(
        &self,
        probe: &ChunkIoProbe,
        sample: ChunkIoSample,
        chunk_indices: &[u64],
        chunk_subset: &ArraySubset,
        overlap: &ArraySubset,
    ) -> Result<Option<(Option<Bytes>, ChunkShape)>, ArrayError> {
        if overlap != chunk_subset {
            return Ok(None);
        }
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let storage = self.readable_storage()?;
        if self.should_ranged_whole_decode(storage.read_hints(), &chunk_shape) {
            return Ok(None);
        }
        let key = self.chunk_key(chunk_indices)?;
        let sample = sample.restart();
        let bytes = storage.get(&key);
        probe.end_fetch(sample);
        Ok(Some((bytes?, chunk_shape)))
    }

    /// Retrieve the `overlap` of the chunk at `chunk_indices` into `output_target` for a timed
    /// probe `sample`.
    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn retrieve_sampled_chunk_into(
        &self,
        probe: &ChunkIoProbe,
        sample: ChunkIoSample,
        chunk_indices: &[u64],
        chunk_subset: &ArraySubset,
        overlap: &ArraySubset,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if let Some((bytes, chunk_shape)) =
            self.sampled_whole_chunk_fetch(probe, sample, chunk_indices, chunk_subset, overlap)?
        {
            return if let Some(bytes) = bytes {
                self.decode_chunk_into(bytes, &chunk_shape, output_target, options, resources)
            } else {
                copy_fill_value_into(self.data_type(), self.fill_value(), output_target)
                    .map_err(ArrayError::CodecError)
            };
        }
        let result = self.retrieve_partial_chunk_into_with_options(
            chunk_indices,
            &overlap.relative_to(chunk_subset.start())?,
            output_target,
            options,
            resources,
        );
        probe.end_run(sample);
        result
    }

    /// Retrieve the overlap of `array_subset` and the chunk at `chunk_indices` for a timed probe
    /// `sample`, with the overlap relative to `array_subset_start`.
    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn retrieve_sampled_chunk(
        &self,
        probe: &ChunkIoProbe,
        sample: ChunkIoSample,
        chunk_indices: ArrayIndices,
        array_subset: &dyn ArraySubsetTraits,
        array_subset_start: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(ArrayBytes<'static>, ArraySubset), ArrayError> {
        let chunk_subset = self.chunk_subset(&chunk_indices)?;
        let overlap = chunk_subset.overlap(array_subset)?;
        let in_view = overlap.relative_to(array_subset_start)?;
        if let Some((bytes, chunk_shape)) =
            self.sampled_whole_chunk_fetch(probe, sample, &chunk_indices, &chunk_subset, &overlap)?
        {
            let bytes = if let Some(bytes) = bytes {
                self.decode_chunk(bytes, &chunk_shape, options, resources)?
            } else {
                super::fill_value_bytes(
                    self.data_type(),
                    self.fill_value(),
                    chunk_shape.num_elements_u64(),
                )?
            };
            return Ok((bytes, in_view));
        }
        let bytes = self.retrieve_partial_chunk_with_options(
            &chunk_indices,
            &overlap.relative_to(chunk_subset.start())?,
            options,
            resources,
        );
        probe.end_run(sample);
        Ok((bytes?, in_view))
    }

    /// Retrieve the overlap of `array_subset` and the chunks `deferred` from a [`ChunkIoProbe`] on
    /// the I/O pool, appending variable-length bytes and their subsets to `values`.
    fn retrieve_multi_chunk_variable_on_io_pool(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        deferred: Vec<ArrayIndices>,
        concurrency: &ChunkConcurrency,
        options: &CodecOptions,
        values: &mut Vec<(ArrayBytes<'static>, ArraySubset)>,
    ) -> Result<(), ArrayError> {
        let storage = self.readable_storage()?;
        self.drive_multi_chunk_on_io_pool(
            array_subset,
            deferred,
            storage.read_hints(),
            concurrency,
            &|job: WholeChunkFetch| Ok((storage.get(&job.key)?, job)),
            &|(bytes, job): (Option<Bytes>, WholeChunkFetch)| {
                let bytes = if let Some(bytes) = bytes {
                    self.decode_chunk(
                        bytes,
                        &job.chunk_shape,
                        options,
                        &concurrency.compute_resources,
                    )?
                } else {
                    super::fill_value_bytes(
                        self.data_type(),
                        self.fill_value(),
                        job.chunk_shape.num_elements_u64(),
                    )?
                };
                Ok((bytes, job.in_view))
            },
            &|job: PartialChunkRun| {
                let bytes = self.retrieve_partial_chunk_with_options(
                    &job.chunk_indices,
                    &job.in_chunk,
                    options,
                    &concurrency.io_resources,
                )?;
                Ok((bytes, job.in_view))
            },
            |value| values.push(value),
        )
    }

    /// Retrieve the overlap of `array_subset` and the chunks at `chunk_indices` with
    /// [`drive_chunks_on_pool`].
    ///
    /// Whole chunks are fetched with `fetch` on the I/O pool and decoded with `compute`, and other
    /// chunks (partial, or read with ranged whole decode) are retrieved with `run` on the I/O pool.
    #[expect(clippy::too_many_arguments)]
    fn drive_multi_chunk_on_io_pool<Fetched: MaybeSend, Out: MaybeSend>(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunk_indices: Vec<ArrayIndices>,
        read_hints: ReadHints,
        concurrency: &ChunkConcurrency,
        fetch: &(impl Fn(WholeChunkFetch) -> Result<Fetched, ArrayError> + MaybeSync),
        compute: &(impl Fn(Fetched) -> Result<Out, ArrayError> + MaybeSync),
        run: &(impl Fn(PartialChunkRun) -> Result<Out, ArrayError> + MaybeSync),
        on_output: impl FnMut(Out),
    ) -> Result<(), ArrayError> {
        let array_subset_start = array_subset.start();
        let elem_size =
            crate::array::codec::planned_partial_decoder::fixed_decoded_elem_size(self.data_type())
                .unwrap_or(1);
        let prepare = |chunk_indices: ArrayIndices| {
            let chunk_subset = self.chunk_subset(&chunk_indices)?;
            let overlap = chunk_subset.overlap(array_subset)?;
            let in_view = overlap.relative_to(&array_subset_start)?;
            // Estimate the bytes held by a chunk as its decoded size
            let budget_bytes =
                usize::try_from(chunk_subset.num_elements().saturating_mul(elem_size))
                    .unwrap_or(usize::MAX);
            if overlap == chunk_subset {
                let chunk_shape = self.chunk_shape(&chunk_indices)?;
                if !self.should_ranged_whole_decode(read_hints, &chunk_shape) {
                    return Ok(ChunkWork::Fetch {
                        job: WholeChunkFetch {
                            key: self.chunk_key(&chunk_indices)?,
                            chunk_shape,
                            in_view,
                        },
                        budget_bytes,
                    });
                }
            }
            Ok(ChunkWork::Pool {
                job: PartialChunkRun {
                    in_chunk: overlap.relative_to(chunk_subset.start())?,
                    chunk_indices,
                    in_view,
                },
                budget_bytes,
            })
        };
        drive_chunks_on_pool(
            chunk_indices,
            concurrency.io_outer,
            concurrency.compute_outer,
            &concurrency.io_resources,
            prepare,
            fetch,
            compute,
            run,
            on_output,
        )
    }
}

impl<TStorage: ?Sized> Array<TStorage> {
    /// Returns `true` if a whole chunk of `chunk_shape` should be read via ranged planned decode
    /// rather than a single full-object read, given the store's `read_hints`.
    fn should_ranged_whole_decode(
        &self,
        read_hints: ReadHints,
        chunk_shape: &[NonZeroU64],
    ) -> bool {
        let Some(min_bytes) = read_hints.ranged_read_min_bytes else {
            return false;
        };
        if !self.codecs_bound().supports_ranged_whole_decode() {
            return false;
        }
        zarrs_codec::plan::whole_chunk_hint(self.codecs_bound().as_ref(), chunk_shape).compute_bytes
            >= min_bytes
    }
}

#[cfg(feature = "async")]
impl<TStorage: ?Sized + AsyncReadableStorageTraits + 'static> Array<TStorage> {
    /// Returns `true` if a fixed-length decode of `num_elements` across chunks of `chunk_shape`
    /// can meet `resources.compute_offload_threshold()`.
    fn should_offload_fixed_work(
        &self,
        num_elements: u64,
        chunk_shape: &[NonZeroU64],
        resources: &Resources,
    ) -> bool {
        let Some(elem_size) =
            crate::array::codec::planned_partial_decoder::fixed_decoded_elem_size(self.data_type())
        else {
            return false;
        };
        let chunk_work = chunk_shape.num_elements_u64().saturating_mul(elem_size);
        let work_bytes = if self.codecs_bound().as_subchunking().is_some() {
            num_elements.saturating_mul(elem_size).min(chunk_work)
        } else {
            chunk_work
        };
        crate::array::codec::driver::should_offload(work_bytes, resources)
    }

    /// Fill a `'static` [`OwnedFixedTarget`] with this array's fill value, offloading large fills
    /// to Rayon when eligible.
    async fn async_fill_value_owned(
        &self,
        mut output_target: OwnedFixedTarget,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let elem_size = self.data_type().as_fixed().map_or(1, |f| f.size()) as u64;
            let work_bytes = output_target.num_elements().saturating_mul(elem_size);
            if crate::array::codec::driver::should_offload(work_bytes, resources) {
                let data_type = self.data_type().clone();
                let fill_value = self.fill_value().clone();
                return crate::array::codec::driver::spawn_on_rayon(move || {
                    copy_fill_value_into(&data_type, &fill_value, output_target.target_mut())
                })
                .await
                .map_err(ArrayError::CodecError);
            }
        }
        let _ = resources;
        copy_fill_value_into(
            self.data_type(),
            self.fill_value(),
            output_target.target_mut(),
        )
        .map_err(ArrayError::CodecError)
    }

    /// Decode `chunk_encoded` in `self.element_order()`, offloading eligible decode work to Rayon.
    async fn async_decode_chunk_in_order<T: FromArrayBytes>(
        &self,
        chunk_encoded: Bytes,
        chunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let shape_u64 = bytemuck::must_cast_slice(chunk_shape);
        let order = self.element_order();
        if !order.is_reordered(shape_u64) {
            let bytes = self
                .async_decode_chunk(chunk_encoded, chunk_shape, options, resources)
                .await?;
            return T::from_array_bytes(bytes, shape_u64, self.data_type(), order);
        }
        if self.should_offload_fixed_work(chunk_shape.num_elements_u64(), chunk_shape, resources)
            // SAFETY: compact F-order strides map distinct indices to distinct elements.
            && let Some((owned, target)) = unsafe {
                OwnedOutput::new_strided(
                    self.data_type(),
                    shape_u64,
                    &ElementOrder::F.strides(shape_u64),
                )
            }?
        {
            self.async_decode_chunk_owned(chunk_encoded, chunk_shape, target, options, resources)
                .await?;
            // SAFETY: `decode_into` writes every element and valid 0/1 mask bytes, and `target`
            // was dropped inside `async_decode_chunk_owned`.
            let bytes = unsafe { owned.into_array_bytes() }?;
            return T::from_array_bytes(bytes, shape_u64, self.data_type(), ElementOrder::F);
        }
        if let Some(mut buffers) = FixedDecodeBuffers::new(self.data_type(), shape_u64) {
            self.decode_chunk_into(
                chunk_encoded,
                chunk_shape,
                &mut buffers.target_in_order(ElementOrder::F)?,
                options,
                resources,
            )?;
            // SAFETY: `decode_chunk_into` writes every element and valid 0/1 mask bytes.
            return unsafe { super::from_f_order_buffers(buffers, shape_u64, self.data_type()) };
        }
        let bytes = self
            .async_decode_chunk(chunk_encoded, chunk_shape, options, resources)
            .await?;
        super::from_c_order_in_f_order(&bytes, shape_u64, self.data_type())
    }

    /// Retrieve the chunk at `chunk_indices` directly into a `'static` [`OwnedFixedTarget`],
    /// offloading eligible decode work to Rayon.
    async fn async_retrieve_chunk_owned_with_shape(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        output_target: OwnedFixedTarget,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if output_target.num_elements() != chunk_shape.num_elements_u64() {
            return Err(ArrayError::CodecError(
                InvalidNumberOfElementsError::new(
                    output_target.num_elements(),
                    chunk_shape.num_elements_u64(),
                )
                .into(),
            ));
        }
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        if self.should_ranged_whole_decode(storage_transformer.read_hints(), chunk_shape) {
            let input_handle = (storage_transformer, chunk_key);
            return Ok(plan_and_drive_ranged_whole_decode_owned_async(
                self.codecs_bound().clone(),
                &input_handle,
                chunk_shape,
                output_target,
                options,
                resources,
            )
            .await?);
        }
        if let Some(chunk_encoded) = storage_transformer.get(&chunk_key).await? {
            self.async_decode_chunk_owned(
                chunk_encoded,
                chunk_shape,
                output_target,
                options,
                resources,
            )
            .await
        } else {
            self.async_fill_value_owned(output_target, resources).await
        }
    }

    /// Retrieve `subset` of the chunk at `chunk_indices` directly into a `'static`
    /// [`OwnedFixedTarget`], offloading eligible decode work to Rayon.
    async fn async_retrieve_partial_chunk_owned_with_shape(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        subset: ArraySubset,
        output_target: OwnedFixedTarget,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if subset.covers_array(bytemuck::must_cast_slice(chunk_shape)) {
            return self
                .async_retrieve_chunk_owned_with_shape(
                    chunk_indices,
                    chunk_shape,
                    output_target,
                    options,
                    resources,
                )
                .await;
        }
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_readable_storage().await?;
        let input_handle = (storage_transformer, chunk_key);
        plan_and_drive_decode_owned_async(
            self.codecs_bound().clone(),
            ByteSource::external(),
            &input_handle,
            chunk_shape,
            PlanIndexer::Subset(subset),
            output_target,
            options,
            resources,
        )
        .await?;
        Ok(())
    }

    /// Retrieve `array_subset` spanning `chunks` directly into a `'static` [`OwnedFixedTarget`].
    async fn async_retrieve_array_subset_into_owned(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunks: &ArraySubset,
        output_target: OwnedFixedTarget,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let num_chunks = chunks.num_elements_usize();
        match num_chunks {
            0 => self.async_fill_value_owned(output_target, resources).await,
            1 => {
                let chunk_indices = chunks.start();
                let chunk_shape = self.chunk_shape(chunk_indices)?;
                let chunk_subset = self.chunk_subset(chunk_indices)?;
                if chunk_subset == array_subset {
                    self.async_retrieve_chunk_owned_with_shape(
                        chunk_indices,
                        &chunk_shape,
                        output_target,
                        options,
                        resources,
                    )
                    .await
                } else {
                    self.async_retrieve_partial_chunk_owned_with_shape(
                        chunk_indices,
                        &chunk_shape,
                        array_subset.relative_to(chunk_subset.start())?,
                        output_target,
                        options,
                        resources,
                    )
                    .await
                }
            }
            _ => {
                let chunk_shape = self.chunk_shape(chunks.start())?;
                let codec_concurrency = recommended_codec_concurrency(self, &chunk_shape)?;
                let concurrency = ChunkConcurrency::new(
                    num_chunks,
                    self.chunk_concurrent_minimum,
                    resources,
                    &codec_concurrency,
                );
                self.async_retrieve_multi_chunk_fixed_owned(
                    array_subset,
                    chunks,
                    output_target,
                    concurrency.io_outer,
                    options,
                    &concurrency.io_resources,
                )
                .await
            }
        }
    }

    /// Retrieve multiple fixed-length chunks into disjoint subdivisions of a `'static`
    /// [`OwnedFixedTarget`], offloading eligible chunk and subchunk decodes to Rayon.
    async fn async_retrieve_multi_chunk_fixed_owned(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        chunks: &dyn ArraySubsetTraits,
        owned_target: OwnedFixedTarget,
        chunk_concurrent_limit: usize,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let array_subset_start = array_subset.start();
        let owned_target = &owned_target;
        let retrieve_chunk = |chunk_indices: ArrayIndices| {
            let array_subset_start = &array_subset_start;
            async move {
                let chunk_subset = self.chunk_subset(&chunk_indices)?;
                let chunk_subset_overlap = chunk_subset.overlap(array_subset)?;
                let chunk_subset_in_view = chunk_subset_overlap.relative_to(array_subset_start)?;
                // SAFETY: chunks partition the array into pairwise disjoint subsets, so their
                // overlaps with `array_subset` are pairwise disjoint within `owned_target`.
                let chunk_target = unsafe { owned_target.subdivide(chunk_subset_in_view) }?;
                let chunk_shape = self.chunk_shape(&chunk_indices)?;
                self.async_retrieve_partial_chunk_owned_with_shape(
                    &chunk_indices,
                    &chunk_shape,
                    chunk_subset_overlap.relative_to(chunk_subset.start())?,
                    chunk_target,
                    options,
                    resources,
                )
                .await
            }
        };
        futures::stream::iter(&chunks.indices())
            .map(Ok)
            .try_for_each_concurrent(Some(chunk_concurrent_limit), retrieve_chunk)
            .await?;
        Ok(())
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
