use std::sync::Arc;

use ambisync::ambisync;
use inherent::inherent;
use zarrs_codec::{ArrayBytesTarget, CowBytes};
use zarrs_storage::StorageError;

use super::{
    Array, ArrayCached, ArrayError, ArrayIndices, ArraySubsetTraits, ChunkGrid, CodecOptions,
    DataType, IntoArrayBytes, SyncArrayUpdateOps, SyncReadableStorageTraits,
    SyncReadableWritableStorageTraits,
};
#[cfg(feature = "async")]
use super::{
    AsyncArrayUpdateOps, AsyncReadableStorageTraits, AsyncReadableWritableStorageTraits, MaybeSend,
};
#[cfg(feature = "async")]
use crate::array::cache::AsyncArrayCache;
use crate::array::cache::SyncArrayCache;
#[cfg(feature = "async")]
use crate::array::codec::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoderTraits,
};
use crate::array::codec::{
    CodecIoError, SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits,
};
use crate::array::{ArrayBytes, Indexer, Resources};

pub(super) struct CachedArrayPartialEncoder<TStorage: ?Sized, C: ?Sized, E: ?Sized> {
    pub(super) cached: ArrayCached<TStorage, C>,
    pub(super) encoder: Arc<E>,
    pub(super) chunk_indices: ArrayIndices,
}

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async", attr = #[maybe_send_sync::async_trait])
)]
impl<TStorage, C, E> AsyncArrayPartialDecoderSubchunkingTraits
    for CachedArrayPartialEncoder<TStorage, C, E>
where
    TStorage: ?Sized + AsyncReadableWritableStorageTraits + 'static,
    C: AsyncArrayCache + ?Sized + 'static,
    E: AsyncArrayPartialEncoderTraits + ?Sized + 'static,
{
    async fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        self.encoder.local_subchunk_grids(options, resources).await
    }
}

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async", attr = #[maybe_send_sync::async_trait])
)]
impl<TStorage, C, E> AsyncArrayPartialDecoderTraits for CachedArrayPartialEncoder<TStorage, C, E>
where
    TStorage: ?Sized + AsyncReadableWritableStorageTraits + 'static,
    C: AsyncArrayCache + ?Sized + 'static,
    E: AsyncArrayPartialEncoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        self.encoder.data_type()
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        self.encoder.exists().await
    }

    fn size_held(&self) -> usize {
        self.encoder.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecIoError> {
        self.encoder
            .partial_decode(indexer, options, resources)
            .await
    }

    async fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        self.encoder
            .partial_decode_into(indexer, output_target, options, resources)
            .await
    }

    fn supports_partial_decode(&self) -> bool {
        self.encoder.supports_partial_decode()
    }
}

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async", attr = #[maybe_send_sync::async_trait])
)]
impl<TStorage, C, E> AsyncArrayPartialEncoderTraits for CachedArrayPartialEncoder<TStorage, C, E>
where
    TStorage: ?Sized + AsyncReadableWritableStorageTraits + 'static,
    C: AsyncArrayCache + ?Sized + 'static,
    E: AsyncArrayPartialEncoderTraits + ?Sized + 'static,
{
    async fn erase(&self) -> Result<(), CodecIoError> {
        let result = self.encoder.erase().await;
        self.cached
            .cache()
            .async_invalidate_cached_chunk(self.cached.array().as_ref(), &self.chunk_indices)
            .await;
        result
    }

    async fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let result = self
            .encoder
            .partial_encode(indexer, bytes, options, resources)
            .await;
        self.cached
            .cache()
            .async_invalidate_cached_chunk(self.cached.array().as_ref(), &self.chunk_indices)
            .await;
        result
    }

    fn supports_partial_encode(&self) -> bool {
        self.encoder.supports_partial_encode()
    }
}

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
#[inherent]
impl<TStorage, C> AsyncArrayUpdateOps for ArrayCached<TStorage, C>
where
    TStorage: ?Sized + AsyncReadableWritableStorageTraits + 'static,
    C: AsyncArrayCache + ?Sized + 'static,
{
    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_partial_chunk<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let result = self
            .array()
            .async_store_partial_chunk(chunk_indices, indexer, indexer_data, resources)
            .await;
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), chunk_indices)
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_array_subset<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        subset_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let result = self
            .array()
            .async_store_array_subset(array_subset, subset_data, resources)
            .await;
        let invalidated = match self.array().chunks_in_array_subset(array_subset) {
            Ok(Some(chunks)) => {
                self.cache()
                    .async_invalidate_cached_chunks(self.array().as_ref(), &chunks)
                    .await;
                Ok(())
            }
            Ok(None) => {
                self.cache()
                    .async_invalidate_cached_all(self.array().as_ref())
                    .await;
                Ok(())
            }
            Err(err) => Err(err.into()),
        };
        result.and(invalidated)
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_compact_chunk(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<bool, ArrayError> {
        let compacted = self
            .array()
            .async_compact_chunk(chunk_indices, resources)
            .await;
        if !matches!(compacted, Ok(false)) {
            self.cache()
                .async_invalidate_cached_chunk(self.array().as_ref(), chunk_indices)
                .await;
        }
        compacted
    }

    #[allow(clippy::must_use_candidate)]
    #[sync_name(readable)]
    pub fn async_readable(&self) -> Array<dyn AsyncReadableStorageTraits> {
        self.array().async_readable()
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_partial_encoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, ArrayError> {
        let encoder = self
            .array()
            .async_partial_encoder(chunk_indices, resources)
            .await?;
        Ok(Arc::new(CachedArrayPartialEncoder {
            cached: self.clone(),
            encoder,
            chunk_indices: chunk_indices.into(),
        }))
    }

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub async unsafe fn async_store_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        // SAFETY: The caller upholds the contract of `async_store_encoded_subchunk_at_level`.
        unsafe {
            self.async_store_encoded_subchunk_at_level(
                0,
                subchunk_indices,
                encoded_subchunk_bytes,
                resources,
            )
            .await
        }
    }

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub async unsafe fn async_store_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let (chunk_indices, _) =
            super::encoded_subchunk_address(self.array().as_ref(), level, subchunk_indices)?;
        // SAFETY: The caller upholds the contract of `async_store_encoded_subchunk_at_level`.
        let result = unsafe {
            self.array()
                .async_store_encoded_subchunk_at_level(
                    level,
                    subchunk_indices,
                    encoded_subchunk_bytes,
                    resources,
                )
                .await
        };
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), &chunk_indices)
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_erase_subchunk_at_level(0, subchunk_indices, resources)
            .await
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let (chunk_indices, _) =
            super::encoded_subchunk_address(self.array().as_ref(), level, subchunk_indices)?;
        let result = self
            .array()
            .async_erase_subchunk_at_level(level, subchunk_indices, resources)
            .await;
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), &chunk_indices)
            .await;
        result
    }
}

#[cfg(test)]
#[ambisync::scope(
    sync(fns("async_{}", "{}_async"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
mod tests {
    #![expect(clippy::single_range_in_vec_init)]
    use super::*;
    #[cfg(feature = "async")]
    use crate::array::cache::{
        AsyncChunkCacheDecoded, AsyncChunkCacheEncoded, AsyncChunkCachePartialDecoder,
        AsyncChunkCacheTraits,
    };
    use crate::array::cache::{
        SyncChunkCacheDecoded, SyncChunkCacheEncoded, SyncChunkCachePartialDecoder,
        SyncChunkCacheTraits,
    };
    use crate::array::{ArrayBuilder, ArraySubset, data_type};
    use zarrs_storage::store::MemoryStore;

    #[ambisync]
    async fn test_partial_encoder_invalidates_async<C>(cache: C)
    where
        C: AsyncChunkCacheTraits + 'static,
    {
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8)
            .build_arc(store, "/")
            .unwrap();
        array
            .async_store_chunk(&[0], &[1u8, 2], &Resources::default())
            .await
            .unwrap();

        let cached = ArrayCached::new(array, cache);
        assert_eq!(
            cached
                .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .await
                .unwrap(),
            vec![1, 2]
        );
        assert_eq!(cached.cache().len().await, 1);

        let encoder = cached
            .async_partial_encoder(&[0], &Resources::default())
            .await
            .unwrap();
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[1..2]),
                &vec![3u8].into(),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap();
        assert!(cached.cache().is_empty().await);
        assert_eq!(
            cached
                .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .await
                .unwrap(),
            vec![1, 3]
        );

        encoder.erase().await.unwrap();
        assert!(cached.cache().is_empty().await);
        assert_eq!(
            cached
                .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .await
                .unwrap(),
            vec![0, 0]
        );

        assert!(!encoder.exists().await.unwrap());
    }

    #[ambisync]
    async fn test_failed_partial_encode_invalidates_async<C>(cache: C)
    where
        C: AsyncChunkCacheTraits + 'static,
    {
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8)
            .build_arc(store, "/")
            .unwrap();
        array
            .async_store_chunk(&[0], &[1u8, 2], &Resources::default())
            .await
            .unwrap();

        let cached = ArrayCached::new(array, cache);
        assert_eq!(
            cached
                .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .await
                .unwrap(),
            vec![1, 2]
        );
        assert_eq!(cached.cache().len().await, 1);

        let encoder = cached
            .async_partial_encoder(&[0], &Resources::default())
            .await
            .unwrap();
        assert!(
            encoder
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[2..3]),
                    &vec![3u8].into(),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .is_err()
        );
        assert!(cached.cache().is_empty().await);
    }

    #[ambisync::test]
    async fn async_partial_encoder_invalidates_all_cache_value_types() {
        test_partial_encoder_invalidates_async(AsyncChunkCacheEncoded::new_chunk_limit(1)).await;
        test_partial_encoder_invalidates_async(AsyncChunkCacheDecoded::new_chunk_limit(1)).await;
        test_partial_encoder_invalidates_async(AsyncChunkCachePartialDecoder::new_chunk_limit(1))
            .await;
    }

    #[ambisync::test]
    async fn async_failed_partial_encode_invalidates_all_cache_value_types() {
        test_failed_partial_encode_invalidates_async(AsyncChunkCacheEncoded::new_chunk_limit(1))
            .await;
        test_failed_partial_encode_invalidates_async(AsyncChunkCacheDecoded::new_chunk_limit(1))
            .await;
        test_failed_partial_encode_invalidates_async(
            AsyncChunkCachePartialDecoder::new_chunk_limit(1),
        )
        .await;
    }
}
