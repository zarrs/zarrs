use ambisync::ambisync;
use inherent::inherent;
use zarrs_codec::CowBytes;

use super::{
    ArrayCached, ArrayError, ArraySubsetTraits, Indexer, IntoArrayBytes, StorageError,
    SyncArrayWriteOps, SyncWritableStorageTraits,
};
#[cfg(feature = "async")]
use super::{AsyncArrayWriteOps, AsyncWritableStorageTraits, MaybeSend};
use crate::array::Resources;
#[cfg(feature = "async")]
use crate::array::cache::AsyncArrayCache;
use crate::array::cache::SyncArrayCache;

#[ambisync(
    sync(fns("async_{}"), types("Async{} => Sync{}")),
    async(feature = "async")
)]
#[inherent]
impl<TStorage, C> AsyncArrayWriteOps for ArrayCached<TStorage, C>
where
    TStorage: ?Sized + AsyncWritableStorageTraits + 'static,
    C: AsyncArrayCache + ?Sized,
{
    #[allow(clippy::missing_errors_doc)]
    pub async fn async_store_metadata(&self) -> Result<(), StorageError> {
        let result = self.array().async_store_metadata().await;
        self.cache()
            .async_invalidate_cached_all(self.array().as_ref())
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_metadata(&self) -> Result<(), StorageError> {
        let result = self.array().async_erase_metadata().await;
        self.cache()
            .async_invalidate_cached_all(self.array().as_ref())
            .await;
        result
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
        let result = self
            .array()
            .async_store_chunk(chunk_indices, chunk_data, resources)
            .await;
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), chunk_indices)
            .await;
        result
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
        let result = self
            .array()
            .async_store_chunks(chunks, chunks_data, resources)
            .await;
        self.cache()
            .async_invalidate_cached_chunks(self.array().as_ref(), chunks)
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_chunk(&self, chunk_indices: &[u64]) -> Result<(), ArrayError> {
        let result = self.array().async_erase_chunk(chunk_indices).await;
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), chunk_indices)
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc)]
    pub async fn async_erase_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        let result = self.array().async_erase_chunks(chunks, resources).await;
        self.cache()
            .async_invalidate_cached_chunks(self.array().as_ref(), chunks)
            .await;
        result
    }

    #[allow(clippy::missing_errors_doc, clippy::missing_safety_doc)]
    pub async unsafe fn async_store_encoded_chunk(
        &self,
        chunk_indices: &[u64],
        encoded_chunk_bytes: CowBytes<'_>,
    ) -> Result<(), ArrayError> {
        let result = unsafe {
            self.array()
                .async_store_encoded_chunk(chunk_indices, encoded_chunk_bytes)
                .await
        };
        self.cache()
            .async_invalidate_cached_chunk(self.array().as_ref(), chunk_indices)
            .await;
        result
    }
}
