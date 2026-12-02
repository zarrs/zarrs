use crate::array::array_bytes_internal::extract_array_subset_in_order;
use crate::array::{ElementOrder, Resources};
use inherent::inherent;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;

use super::super::concurrency::concurrency_chunks_and_codec;
use super::{
    Array, ArrayError, CodecOptions, Indexer, IntoArrayBytes, SyncArrayUpdateOps,
    SyncReadableStorageTraits, SyncReadableWritableStorageTraits, SyncWritableStorageTraits,
    recommended_codec_concurrency,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::codec::SyncArrayPartialEncoderTraits;
use crate::array::codec::planned_partial_encoder::{
    SyncPlannedArrayPartialEncoder, plan_and_drive_partial_encode_sync,
};
use crate::array::{ArrayBytes, ArrayIndices, ArraySubsetTraits, update_array_bytes};
use zarrs_codec::plan::{ByteSource, PartialWriteMode};
use zarrs_codec::{ArrayToBytesCodecTraits, CodecError, CowBytes};

#[inherent]
impl<TStorage: ?Sized + SyncReadableWritableStorageTraits + 'static> SyncArrayUpdateOps
    for Array<TStorage>
{
    #[allow(clippy::missing_errors_doc)]
    pub fn store_partial_chunk<'a, T: IntoArrayBytes<'a>>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.store_partial_chunk_with_options(
            chunk_indices,
            indexer,
            indexer_data,
            self.element_order(),
            self.codec_options(),
            resources,
        )
    }

    #[allow(clippy::missing_errors_doc)]
    #[allow(clippy::too_many_lines)]
    pub fn store_array_subset<'a, T: IntoArrayBytes<'a>>(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        subset_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let options = self.codec_options();
        let order = self.element_order();
        // Validation
        if array_subset.dimensionality() != self.shape().len() {
            return Err(ArrayError::InvalidArraySubset(
                Box::new(array_subset.to_array_subset()),
                self.shape().to_vec(),
            ));
        }

        // Find the chunks intersecting this array subset
        let chunks = self.chunks_in_array_subset(array_subset)?;
        let Some(chunks) = chunks else {
            return Err(ArrayError::InvalidArraySubset(
                Box::new(array_subset.to_array_subset()),
                self.shape().to_vec(),
            ));
        };
        let num_chunks = chunks.num_elements_usize();
        if num_chunks == 1 {
            let chunk_indices = chunks.start();
            let chunk_subset = self.chunk_subset(chunk_indices)?;
            if array_subset == chunk_subset {
                // A fast path if the array subset matches the chunk subset
                // This skips the internal decoding occurring in store_partial_chunk
                self.store_chunk_with_options(
                    chunk_indices,
                    subset_data,
                    order,
                    options,
                    resources,
                )?;
            } else {
                // Store the chunk subset
                self.store_partial_chunk_with_options(
                    chunk_indices,
                    &array_subset.relative_to(chunk_subset.start())?,
                    subset_data,
                    order,
                    options,
                    resources,
                )?;
            }
        } else {
            let array_subset_shape = array_subset.shape();
            let (subset_bytes, order) = super::into_ordered_array_bytes(
                subset_data,
                self.data_type(),
                &array_subset_shape,
                array_subset.num_elements(),
                order,
            )?;
            // Calculate chunk/codec concurrency
            let chunk_shape = self.chunk_shape(&vec![0; self.dimensionality()])?;
            let codec_concurrency = recommended_codec_concurrency(self, &chunk_shape)?;
            let (chunk_concurrent_limit, resources) = concurrency_chunks_and_codec(
                num_chunks,
                self.chunk_concurrent_minimum,
                resources,
                &codec_concurrency,
            );

            let store_chunk = |chunk_indices: ArrayIndices| -> Result<(), ArrayError> {
                let chunk_subset_in_array = self.chunk_subset(&chunk_indices)?;
                let overlap = array_subset.overlap(&chunk_subset_in_array)?;
                let chunk_subset_in_array_subset = overlap.relative_to(&array_subset.start())?;
                let chunk_subset_bytes = extract_array_subset_in_order(
                    &subset_bytes,
                    self.data_type(),
                    &chunk_subset_in_array_subset,
                    &array_subset_shape,
                    order,
                )?;
                let chunk_subset_in_chunk = overlap.relative_to(chunk_subset_in_array.start())?;
                self.store_partial_chunk_with_options(
                    &chunk_indices,
                    &chunk_subset_in_chunk,
                    chunk_subset_bytes,
                    ElementOrder::C,
                    options,
                    &resources,
                )
            };

            let indices = chunks.indices();
            indices
                .concurrent_limit(chunk_concurrent_limit)
                .try_for_each(store_chunk)?;
        }

        Ok(())
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn compact_chunk(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<bool, ArrayError> {
        let options = self.codec_options();
        let chunk_bytes = self.retrieve_encoded_chunk(chunk_indices)?;
        if let Some(chunk_bytes) = chunk_bytes {
            if let Some(compacted_bytes) = self.codecs_bound.compact(
                chunk_bytes.into(),
                &self.chunk_shape(chunk_indices)?,
                options,
                resources.compute(),
            )? {
                // SAFETY: The compacted bytes are already encoded
                unsafe {
                    self.store_encoded_chunk(chunk_indices, compacted_bytes)?;
                }
                Ok(true)
            } else {
                Ok(false)
            }
        } else {
            Ok(false)
        }
    }

    #[allow(clippy::must_use_candidate)]
    pub fn readable(&self) -> Array<dyn SyncReadableStorageTraits> {
        self.with_storage(self.storage.clone().readable())
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn partial_encoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, ArrayError> {
        self.partial_encoder_with_options(chunk_indices, self.codec_options(), resources)
    }

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub unsafe fn store_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.store_encoded_subchunk_planned(
            0,
            subchunk_indices,
            Some(encoded_subchunk_bytes),
            resources,
        )
    }

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub unsafe fn store_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.store_encoded_subchunk_planned(
            level,
            subchunk_indices,
            Some(encoded_subchunk_bytes),
            resources,
        )
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn erase_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.store_encoded_subchunk_planned(0, subchunk_indices, None, resources)
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn erase_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.store_encoded_subchunk_planned(level, subchunk_indices, None, resources)
    }
}

impl<TStorage: ?Sized + SyncReadableWritableStorageTraits + 'static> Array<TStorage> {
    fn store_encoded_subchunk_planned(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        encoded: Option<CowBytes<'_>>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let (chunk_indices, element_indices) =
            super::encoded_subchunk_address(self, level, subchunk_indices)?;
        let chunk_shape = self.chunk_shape(&chunk_indices)?;
        let chunk_key = self.chunk_key(&chunk_indices)?;
        let storage = self.readable_writable_storage()?;
        let mode = if storage.supports_set_partial() {
            PartialWriteMode::PartialAllowed
        } else {
            PartialWriteMode::FullOnly
        };
        let handle = (storage, chunk_key);
        let options = self.codec_options();
        let task = self.codecs_bound.clone().plan_store_encoded_subchunk(
            ByteSource::external(),
            &chunk_shape,
            level,
            &element_indices,
            encoded,
            mode,
            options,
        )?;
        crate::array::codec::driver::drive_write(task, &handle, options, resources)?;
        Ok(())
    }
    pub(in crate::array) fn store_partial_chunk_with_options<'a, T: IntoArrayBytes<'a>>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        order: ElementOrder,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let chunk_shape = self
            .chunk_grid()
            .chunk_shape(chunk_indices)?
            .ok_or_else(|| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))?;
        let chunk_shape_u64: &[u64] = bytemuck::must_cast_slice(&chunk_shape);
        if let Some(chunk_subset) = indexer.as_array_subset() {
            if !chunk_subset.inbounds_shape(chunk_shape_u64) {
                return Err(ArrayError::InvalidChunkSubset(
                    Box::new(chunk_subset.to_array_subset()),
                    chunk_indices.to_vec(),
                    chunk_shape_u64.to_vec(),
                ));
            }
        } else {
            indexer
                .validate(chunk_shape_u64)
                .map_err(CodecError::from)?;
        }
        let order = super::indexer_element_order(indexer, order);
        // The data of an array subset covering the chunk has the shape of the chunk
        if indexer.as_array_subset().is_some() && indexer.covers_array(chunk_shape_u64) {
            return self.store_chunk_with_options(
                chunk_indices,
                indexer_data,
                order,
                options,
                resources,
            );
        }

        // An `ArraySubset` holds its shape, which is its output shape, so this does not allocate per chunk
        let output_shape = indexer.as_array_subset().map_or_else(
            || std::borrow::Cow::Owned(indexer.output_shape()),
            |subset| subset.shape(),
        );
        let indexer_bytes = super::into_c_order_array_bytes(
            indexer_data,
            self.data_type(),
            &output_shape,
            indexer.len(),
            order,
        )?;
        if indexer.is_empty() {
            return Ok(());
        }

        // Lock the chunk
        // let key = self.chunk_key(chunk_indices);
        // let mutex = self.storage.mutex(&key)?;
        // let _lock = mutex.lock();

        let partial_encoding_storage = if options.experimental_partial_encoding()
            && self.codecs_bound.supports_partial_encode()
        {
            let storage = self.readable_writable_storage()?;
            storage.supports_set_partial().then_some(storage)
        } else {
            None
        };

        if let Some(storage) = partial_encoding_storage {
            let chunk_key = self.chunk_key(chunk_indices)?;
            // A write of only the fill value to a missing chunk leaves it missing.
            // The read-modify-write path does this (and erases a chunk that becomes all fill) in `store_chunk_with_options`.
            if !options.store_empty_chunks()
                && indexer_bytes.is_fill_value(self.fill_value())
                && storage.size_key(&chunk_key)?.is_none()
            {
                return Ok(());
            }

            let input_output_handle = (storage, chunk_key);
            Ok(plan_and_drive_partial_encode_sync(
                self.codecs_bound.clone(),
                &input_output_handle,
                &chunk_shape,
                indexer,
                indexer_bytes,
                options,
                resources,
            )?)
        } else {
            let chunk_bytes_old: ArrayBytes<'static> =
                self.retrieve_chunk_with_options(chunk_indices, options, resources)?;
            chunk_bytes_old.validate(chunk_shape_u64.iter().product(), self.data_type())?;

            let chunk_bytes_new = update_array_bytes(
                chunk_bytes_old,
                chunk_shape_u64,
                indexer,
                &indexer_bytes,
                self.data_type(),
            )?;

            self.store_chunk_with_options(
                chunk_indices,
                chunk_bytes_new,
                ElementOrder::C,
                options,
                resources,
            )
        }
    }

    pub(in crate::array) fn partial_encoder_with_options(
        &self,
        chunk_indices: &[u64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, ArrayError> {
        // Input/output
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.readable_writable_storage()?;
        let input_handle = Arc::new((storage_transformer, chunk_key));
        Ok(Arc::new(SyncPlannedArrayPartialEncoder::new(
            self.codecs_bound.clone(),
            input_handle,
            &self.chunk_shape(chunk_indices)?,
        )))
    }
}
