use std::num::NonZeroU64;

use ambisync::ambisync;
#[cfg(feature = "async")]
use futures::{StreamExt, TryStreamExt};
use inherent::inherent;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::stream::{BytePayload, StreamCapabilities};
use zarrs_codec::{
    ArrayBytes, ArrayToBytesCodecTraits, CodecError, CowBytes, RecommendedConcurrency,
};
#[cfg(feature = "async")]
use zarrs_storage::{AsyncMultipartWriter, AsyncWritableStorage};
use zarrs_storage::{SyncMultipartWriter, SyncWritableStorage, WriteHints};

use super::super::chunk_writer::{
    alignment_padding, assemble_buffered_finish, multipart_patch_to_codec, parts_to_write_payload,
    push_byte_payload, zero_padding,
};
use super::super::concurrency::{concurrency_chunks_and_codec, split_compute_resources};
use super::{
    Array, ArrayError, ArrayMetadata, ArraySubsetTraits, CodecOptions, Indexer, IntoArrayBytes,
    MetadataEraseVersion, StorageError, SyncArrayWriteOps, SyncWritableStorageTraits,
    recommended_codec_concurrency,
};
#[cfg(feature = "async")]
use super::{AsyncArrayWriteOps, AsyncWritableStorageTraits, MaybeSend};
use crate::IntoConcurrentLimitIterator;
use crate::array::array_bytes_internal::extract_array_subset_in_order;
use crate::array::{ArrayIndices, ChunkShapeTraits, ElementOrder, Resources};
use crate::node::{meta_key_v2_array, meta_key_v2_attributes, meta_key_v3};

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
#[inherent]
impl<TStorage: ?Sized + AsyncWritableStorageTraits + 'static> AsyncArrayWriteOps
    for Array<TStorage>
{
    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_metadata(&self) -> Result<(), StorageError> {
        let storage_transformer = self.async_writable_storage().await?;

        // Get the metadata with options applied and store
        let metadata = self.metadata_opt();

        // Store the metadata
        let path = self.path();
        match metadata {
            ArrayMetadata::V3(metadata) => {
                let key = meta_key_v3(path);
                let json = serde_json::to_vec_pretty(&metadata)
                    .map_err(|err| StorageError::InvalidMetadata(key.clone(), err.to_string()))?;
                storage_transformer.set(&key, json.into()).await
            }
            ArrayMetadata::V2(metadata) => {
                let mut metadata = metadata;

                if !metadata.attributes.is_empty() {
                    // Store .zattrs
                    let key = meta_key_v2_attributes(path);
                    let json = serde_json::to_vec_pretty(&metadata.attributes).map_err(|err| {
                        StorageError::InvalidMetadata(key.clone(), err.to_string())
                    })?;
                    storage_transformer
                        .set(&meta_key_v2_attributes(path), json.into())
                        .await?;

                    metadata.attributes = serde_json::Map::default();
                }

                // Store .zarray
                let key = meta_key_v2_array(path);
                let json = serde_json::to_vec_pretty(&metadata)
                    .map_err(|err| StorageError::InvalidMetadata(key.clone(), err.to_string()))?;
                storage_transformer.set(&key, json.into()).await
            }
        }
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_metadata(&self) -> Result<(), StorageError> {
        let options = self.metadata_erase_version();
        let storage_transformer = self.async_writable_storage().await?;
        match options {
            MetadataEraseVersion::Default => match &*self.metadata {
                ArrayMetadata::V3(_) => storage_transformer.erase(&meta_key_v3(self.path())).await,
                ArrayMetadata::V2(_) => {
                    storage_transformer
                        .erase(&meta_key_v2_array(self.path()))
                        .await?;
                    storage_transformer
                        .erase(&meta_key_v2_attributes(self.path()))
                        .await
                }
            },
            MetadataEraseVersion::All => {
                storage_transformer.erase(&meta_key_v3(self.path())).await?;
                storage_transformer
                    .erase(&meta_key_v2_array(self.path()))
                    .await?;
                storage_transformer
                    .erase(&meta_key_v2_attributes(self.path()))
                    .await
            }
            MetadataEraseVersion::V3 => storage_transformer.erase(&meta_key_v3(self.path())).await,
            MetadataEraseVersion::V2 => {
                storage_transformer
                    .erase(&meta_key_v2_array(self.path()))
                    .await?;
                storage_transformer
                    .erase(&meta_key_v2_attributes(self.path()))
                    .await
            }
        }
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_chunk<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunk_indices: &[u64],
        chunk_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_store_chunk_with_options(
            chunk_indices,
            chunk_data,
            self.element_order(),
            self.codec_options(),
            resources,
        )
        .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_chunks<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunks: &dyn ArraySubsetTraits,
        chunks_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let options = self.codec_options();
        let order = self.element_order();
        let num_chunks = chunks.num_elements_usize();
        match num_chunks {
            0 => {
                let array_subset = self.chunks_subset(chunks)?;
                super::into_ordered_array_bytes(
                    chunks_data,
                    self.data_type(),
                    array_subset.shape(),
                    0,
                    order,
                )?;
            }
            1 => {
                let chunk_indices = chunks.start();
                self.async_store_chunk_with_options(
                    &chunk_indices,
                    chunks_data,
                    order,
                    options,
                    resources,
                )
                .await?;
            }
            _ => {
                let array_subset = self.chunks_subset(chunks)?;
                let (subset_bytes, order) = super::into_ordered_array_bytes(
                    chunks_data,
                    self.data_type(),
                    array_subset.shape(),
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

                let store_chunk = |chunk_indices: ArrayIndices| {
                    let array_subset = &array_subset;
                    let subset_bytes = &subset_bytes;
                    let resources = &resources;
                    async move {
                        let chunk_bytes = {
                            let chunk_subset = self.chunk_subset(&chunk_indices)?;
                            extract_array_subset_in_order(
                                subset_bytes,
                                self.data_type(),
                                &chunk_subset.relative_to(array_subset.start())?,
                                array_subset.shape(),
                                order,
                            )?
                        };
                        self.async_store_chunk_with_options(
                            &chunk_indices,
                            chunk_bytes,
                            ElementOrder::C,
                            options,
                            resources,
                        )
                        .await
                    }
                };

                ambisync::alt!(
                    sync => {
                        let indices = chunks.indices();
                        indices
                            .concurrent_limit(chunk_concurrent_limit)
                            .try_for_each(store_chunk)?;
                    },
                    async => {
                        futures::stream::iter(&chunks.indices())
                            .map(Ok)
                            .try_for_each_concurrent(Some(chunk_concurrent_limit), store_chunk)
                            .await?;
                    },
                );
            }
        }

        Ok(())
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_chunk(&self, chunk_indices: &[u64]) -> Result<(), ArrayError> {
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_writable_storage().await?;
        Ok(storage_transformer.erase(&chunk_key).await?)
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        chunks
            .validate(self.chunk_grid_shape())
            .map_err(CodecError::from)?;
        let storage_transformer = self.async_writable_storage().await?;

        ambisync::alt!(
            sync => {
                let erase_chunk = |chunk_indices: ArrayIndices| -> Result<(), ArrayError> {
                    Ok(storage_transformer.erase(&self.chunk_key(&chunk_indices)?)?)
                };

                let concurrent_limit = match (resources.compute_target(), resources.io_target()) {
                    (0, io) => io,
                    (compute, 0) => compute,
                    (compute, io) => compute.min(io),
                };
                if let Some(chunks) = chunks.as_array_subset() {
                    chunks
                        .indices()
                        .concurrent_limit(concurrent_limit)
                        .try_for_each(erase_chunk)
                } else {
                    // `Indexer::iter_indices` is a sequential iterator, so collect it for parallel iteration.
                    chunks
                        .iter_indices()
                        .collect::<Vec<_>>()
                        .concurrent_limit(concurrent_limit)
                        .try_for_each(erase_chunk)
                }
            },
            async => {
                let erase_chunk = |chunk_indices: ArrayIndices| {
                    let storage_transformer = storage_transformer.clone();
                    async move {
                        Ok::<_, ArrayError>(
                            storage_transformer
                                .erase(&self.chunk_key(&chunk_indices)?)
                                .await?,
                        )
                    }
                };
                futures::stream::iter(chunks.iter_indices())
                    .map(Ok)
                    .try_for_each_concurrent(Some(resources.io_target()), erase_chunk)
                    .await
            },
        )
    }

    /////////////////////////////////////////////////////////////////////////////
    // Advanced methods
    /////////////////////////////////////////////////////////////////////////////

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub async unsafe fn async_store_encoded_chunk(
        &self,
        chunk_indices: &[u64],
        encoded_chunk_bytes: CowBytes<'_>,
    ) -> Result<(), ArrayError> {
        let chunk_key = self.chunk_key(chunk_indices)?;
        let storage_transformer = self.async_writable_storage().await?;
        storage_transformer
            .set(&chunk_key, encoded_chunk_bytes)
            .await?;

        Ok(())
    }
}

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
impl<TStorage: ?Sized + AsyncWritableStorageTraits + 'static> Array<TStorage> {
    /// Store `chunk_data`, with elements in `order`.
    pub(in crate::array) async fn async_store_chunk_with_options<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunk_indices: &[u64],
        chunk_data: T,
        order: ElementOrder,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let chunk_shape_u64 = bytemuck::must_cast_slice(&chunk_shape);
        let chunk_bytes = super::into_c_order_array_bytes(
            chunk_data,
            self.data_type(),
            chunk_shape_u64,
            chunk_shape.num_elements_u64(),
            order,
        )?;

        if let Some(stream_min_bytes) = resources.stream_encode_min_bytes()
            && self.codecs_bound().bytes_to_bytes_codecs().is_empty()
            && (chunk_bytes.size() as u64) >= stream_min_bytes
        {
            let storage_transformer = self.async_writable_storage().await?;
            let write_hints = storage_transformer.write_hints();
            if write_hints.multipart.supported {
                if let Some(chunk_bytes) = self
                    .async_try_store_chunk_streamed(
                        chunk_indices,
                        &chunk_shape,
                        chunk_bytes,
                        &storage_transformer,
                        write_hints,
                        options,
                        resources,
                    )
                    .await?
                {
                    return self
                        .async_store_chunk_buffered(
                            chunk_indices,
                            &chunk_shape,
                            chunk_bytes,
                            &storage_transformer,
                            options,
                            resources,
                        )
                        .await;
                }
                return Ok(());
            }
            return self
                .async_store_chunk_buffered(
                    chunk_indices,
                    &chunk_shape,
                    chunk_bytes,
                    &storage_transformer,
                    options,
                    resources,
                )
                .await;
        }

        let is_fill_value =
            !options.store_empty_chunks() && chunk_bytes.is_fill_value(self.fill_value());
        if is_fill_value {
            self.async_erase_chunk(chunk_indices).await?;
        } else {
            let chunk_encoded = self
                .codecs_bound()
                .encode_payload(chunk_bytes, &chunk_shape, options, resources.compute())
                .map_err(ArrayError::CodecError)?;
            let chunk_key = self.chunk_key(chunk_indices)?;
            let storage_transformer = self.async_writable_storage().await?;
            storage_transformer
                .set_payload(
                    &chunk_key,
                    crate::array::codec::driver::byte_payload_to_write_payload(chunk_encoded),
                )
                .await?;
        }
        Ok(())
    }

    async fn async_store_chunk_buffered(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        chunk_bytes: ArrayBytes<'_>,
        storage_transformer: &AsyncWritableStorage,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let chunk_key = self.chunk_key(chunk_indices)?;
        let is_fill_value =
            !options.store_empty_chunks() && chunk_bytes.is_fill_value(self.fill_value());
        if is_fill_value {
            storage_transformer.erase(&chunk_key).await?;
        } else {
            let chunk_encoded = self
                .codecs_bound()
                .encode_payload(chunk_bytes, chunk_shape, options, resources.compute())
                .map_err(ArrayError::CodecError)?;
            storage_transformer
                .set_payload(
                    &chunk_key,
                    crate::array::codec::driver::byte_payload_to_write_payload(chunk_encoded),
                )
                .await?;
        }
        Ok(())
    }

    /// Attempt a bounded-memory streamed whole-chunk write via [`IncrementalEncoder`].
    ///
    /// Returns `Ok(None)` if the chunk was written or erased, or `Ok(Some(chunk_bytes))` if the
    /// codec chain cannot stream under `write_hints` and the caller should fall back to buffered
    /// encoding.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn async_try_store_chunk_streamed<'a>(
        &self,
        chunk_indices: &[u64],
        chunk_shape: &[NonZeroU64],
        chunk_bytes: ArrayBytes<'a>,
        storage_transformer: &AsyncWritableStorage,
        write_hints: WriteHints,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<ArrayBytes<'a>>, ArrayError> {
        const DEFAULT_PART_SIZE: usize = 1024 * 1024;

        let codecs = self.codecs_bound();
        let a2a = codecs.array_to_array_codecs();
        let mut encoded_shape = chunk_shape.to_vec();
        let mut a2a_shapes = if a2a.is_empty() {
            Vec::new()
        } else {
            let mut shapes = Vec::with_capacity(a2a.len());
            for codec in a2a {
                shapes.push(encoded_shape.clone());
                encoded_shape = codec.encoded_shape(&encoded_shape)?;
            }
            shapes
        };

        let caps = StreamCapabilities::default()
            .with_patch(multipart_patch_to_codec(write_hints.multipart.patch));
        let Some(mut encoder) = codecs
            .array_to_bytes_codec()
            .clone()
            .create_incremental_encoder(&encoded_shape, caps, options)?
        else {
            return Ok(Some(chunk_bytes));
        };
        let Some(plan) = encoder.subchunk_plan() else {
            return Ok(Some(chunk_bytes));
        };

        let chunk_key = self.chunk_key(chunk_indices)?;
        let encoded_bytes = if a2a.is_empty() {
            chunk_bytes
        } else {
            if !options.store_empty_chunks() && chunk_bytes.is_fill_value(self.fill_value()) {
                storage_transformer.erase(&chunk_key).await?;
                return Ok(None);
            }
            let mut bytes = chunk_bytes;
            for (codec, shape) in a2a.iter().zip(a2a_shapes.drain(..)) {
                bytes = codec.encode(bytes, &shape, options, resources.compute())?;
            }
            bytes
        };
        let encoded_data_type = codecs.array_to_bytes_codec().data_type();
        let encoded_shape_u64 = bytemuck::must_cast_slice(&encoded_shape);

        let advertised_part_size = write_hints
            .multipart
            .preferred_part_size
            .max(write_hints.multipart.min_part_size);
        let part_size = if advertised_part_size == 0 {
            DEFAULT_PART_SIZE
        } else {
            usize::try_from(advertised_part_size).unwrap_or(usize::MAX)
        };

        let inner_concurrency = encoder.recommended_subchunk_concurrency()?;
        let (outer_limit, inner_compute) = split_compute_resources(
            resources.compute(),
            &RecommendedConcurrency::new_maximum(plan.subchunks.len()),
            &inner_concurrency,
        );

        let align = encoder.part_alignment().max(1);
        let mut pending_prefix = encoder.prefix();
        let mut offset = pending_prefix.as_ref().map_or(0, |p| p.len() as u64);
        let mut pending_parts: Vec<CowBytes<'static>> = Vec::new();
        let mut pending_bytes = 0usize;
        let mut writer: Option<Box<dyn AsyncMultipartWriter>> = None;
        let mut multipart_unsupported = false;

        macro_rules! abort_and_return {
            ($err:expr) => {{
                let err = $err;
                if let Some(w) = writer.take() {
                    let _ = w.abort().await;
                }
                return Err(err.into());
            }};
        }

        macro_rules! record_and_maybe_flush {
            ($indices:expr, $payload:expr) => {{
                if let Some(payload) = $payload {
                    if let Some(prefix) = pending_prefix.take() {
                        pending_bytes = pending_bytes.saturating_add(prefix.len());
                        push_byte_payload(&mut pending_parts, prefix);
                    }
                    let pad = alignment_padding(offset, align);
                    let pad_len = match usize::try_from(pad) {
                        Ok(len) => len,
                        Err(_) => abort_and_return!(CodecError::Other(
                            "alignment padding exceeds platform addressable memory".to_string(),
                        )),
                    };
                    let Some(subchunk_offset) = offset.checked_add(pad) else {
                        abort_and_return!(CodecError::Other(
                            "chunk byte offset overflow".to_string()
                        ));
                    };
                    let byte_len = payload.len() as u64;
                    let Some(new_offset) = subchunk_offset.checked_add(byte_len) else {
                        abort_and_return!(CodecError::Other(
                            "chunk byte offset overflow".to_string()
                        ));
                    };
                    if let Err(err) =
                        encoder.record_subchunk($indices, Some((subchunk_offset, byte_len)))
                    {
                        abort_and_return!(err);
                    }
                    if pad_len > 0 {
                        pending_bytes = pending_bytes.saturating_add(pad_len);
                        pending_parts.push(zero_padding(pad_len));
                    }
                    pending_bytes = pending_bytes.saturating_add(payload.len());
                    push_byte_payload(&mut pending_parts, payload);
                    offset = new_offset;

                    if !multipart_unsupported && pending_bytes >= part_size {
                        if writer.is_none() {
                            match storage_transformer.set_multipart(&chunk_key).await {
                                Ok(w) => writer = Some(w),
                                Err(StorageError::Unsupported(_)) => {
                                    multipart_unsupported = true;
                                }
                                Err(err) => return Err(err.into()),
                            }
                        }
                        if let Some(w) = writer.as_mut() {
                            let to_write =
                                parts_to_write_payload(std::mem::take(&mut pending_parts));
                            pending_bytes = 0;
                            if let Err(err) = w.write_payload(to_write).await {
                                abort_and_return!(err);
                            }
                        }
                    }
                } else if let Err(err) = encoder.record_subchunk($indices, None) {
                    abort_and_return!(err);
                }
            }};
        }

        if outer_limit <= 1 || cfg!(target_arch = "wasm32") {
            for sub in &plan.subchunks {
                let sub_bytes = match encoded_bytes.extract_array_subset(
                    &sub.subset,
                    encoded_shape_u64,
                    encoded_data_type,
                ) {
                    Ok(bytes) => bytes,
                    Err(err) => abort_and_return!(err),
                };
                let encoded = match encoder.encode_subchunk(&sub.indices, sub_bytes, &inner_compute)
                {
                    Ok(encoded) => encoded,
                    Err(err) => abort_and_return!(err),
                };
                record_and_maybe_flush!(&sub.indices, encoded);
            }
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            let effective_threads = outer_limit.min(rayon::current_num_threads()).max(1);
            #[cfg(target_arch = "wasm32")]
            let effective_threads = 1usize;

            let num_subchunks = plan.subchunks.len();
            let avg_subchunk_bytes = encoded_bytes
                .size()
                .checked_div(num_subchunks)
                .unwrap_or(1)
                .max(1);
            let batch_subchunks = (part_size / avg_subchunk_bytes)
                .max(effective_threads)
                .min(num_subchunks.max(1));

            for batch in plan.subchunks.chunks(batch_subchunks) {
                let encoded_batch: Vec<Option<BytePayload<'static>>> = {
                    let encoder_ref = &*encoder;
                    match batch
                        .concurrent_limit(outer_limit)
                        .map(|sub| {
                            let sub_bytes = encoded_bytes.extract_array_subset(
                                &sub.subset,
                                encoded_shape_u64,
                                encoded_data_type,
                            )?;
                            encoder_ref.encode_subchunk(&sub.indices, sub_bytes, &inner_compute)
                        })
                        .collect::<Result<Vec<_>, _>>()
                    {
                        Ok(batch) => batch,
                        Err(err) => abort_and_return!(err),
                    }
                };
                for (sub, encoded) in batch.iter().zip(encoded_batch) {
                    record_and_maybe_flush!(&sub.indices, encoded);
                }
            }
        }

        let end = match encoder.finish(resources.compute()) {
            Ok(end) => end,
            Err(err) => abort_and_return!(err),
        };
        if end.erase_instead {
            if let Some(w) = writer.take() {
                w.abort().await?;
            }
            storage_transformer.erase(&chunk_key).await?;
            return Ok(None);
        }

        match writer.take() {
            None => {
                let payload = assemble_buffered_finish(pending_prefix.take(), pending_parts, end)?;
                storage_transformer.set_payload(&chunk_key, payload).await?;
            }
            Some(mut w) => {
                if let Some(suffix) = end.suffix {
                    push_byte_payload(&mut pending_parts, suffix);
                }
                if !pending_parts.is_empty()
                    && let Err(err) = w.write_payload(parts_to_write_payload(pending_parts)).await
                {
                    let _ = w.abort().await;
                    return Err(err.into());
                }
                for (patch_offset, patch_bytes) in end.patches {
                    if let Err(err) = w.patch(patch_offset, patch_bytes).await {
                        let _ = w.abort().await;
                        return Err(err.into());
                    }
                }
                w.finish().await?;
            }
        }
        Ok(None)
    }
}
