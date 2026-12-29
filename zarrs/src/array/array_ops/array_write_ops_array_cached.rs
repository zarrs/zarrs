use ambisync::ambisync;
use inherent::inherent;
use zarrs_codec::CowBytes;

#[cfg(feature = "async")]
use super::MaybeSend;
use super::{
    ArrayCached, ArrayError, ArraySubsetTraits, Indexer, IntoArrayBytes, ResolveArraySubset,
    ResolveIndexer, StorageError,
};
#[ambisync]
use super::{AsyncArrayWriteOps, AsyncWritableStorageTraits};
use crate::array::Resources;
#[ambisync]
use crate::array::cache::AsyncArrayCache;

#[ambisync(sync(drop_bounds(MaybeSend)))]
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
    pub async fn async_store_chunk<'a, T: IntoArrayBytes<'a> + MaybeSend>(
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
    pub async fn async_store_chunks<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &self,
        chunks: &dyn ResolveArraySubset,
        chunks_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        // Nothing is stored if the chunks cannot be resolved, so there is nothing to invalidate
        let chunks: &dyn ArraySubsetTraits =
            &*chunks.resolve_array_subset(self.chunk_grid_shape())?;
        let result = self
            .array()
            .async_store_chunks(chunks, chunks_data, resources)
            .await;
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
        chunks: &dyn ResolveIndexer,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        // Nothing is erased if the chunks cannot be resolved, so there is nothing to invalidate
        let chunks: &dyn Indexer = &*chunks.resolve_indexer(self.chunk_grid_shape())?;
        let result = self.array().async_erase_chunks(chunks, resources).await;
        self.cache()
            .async_invalidate_cached_chunks(self.array().as_ref(), chunks)
            .await;
        result
    }
}
