use ambisync::ambisync;
#[cfg(feature = "async")]
use futures::{StreamExt, TryStreamExt};
use inherent::inherent;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::{ArrayToBytesCodecTraits, CodecError, CowBytes};

use super::super::concurrency::concurrency_chunks_and_codec;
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
}
