#[cfg(doc)]
use super::SyncArrayWriteOps;
use super::{
    ArrayError, ArrayOps, ArraySubsetTraits, Indexer, IntoArrayBytes, MaybeSend, StorageError,
};
use crate::array::Resources;
use zarrs_codec::CowBytes;

/// Asynchronous array write operations.
///
/// These operations encode with the array's [`codec_options`](ArrayOps::codec_options) and write
/// metadata according to its [`metadata_options`](ArrayOps::metadata_options) and
/// [`metadata_erase_version`](ArrayOps::metadata_erase_version).
#[cfg(feature = "async")]
#[allow(async_fn_in_trait)]
pub trait AsyncArrayWriteOps: ArrayOps {
    /// Async variant of [`SyncArrayWriteOps::store_metadata`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_store_metadata(&self) -> Result<(), StorageError>;

    /// Async variant of [`SyncArrayWriteOps::erase_metadata`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_erase_metadata(&self) -> Result<(), StorageError>;

    /// Async variant of [`SyncArrayWriteOps::store_chunk`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_store_chunk<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &self,
        chunk_indices: &[u64],
        chunk_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayWriteOps::store_chunks`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_store_chunks<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &self,
        chunks: &dyn ArraySubsetTraits,
        chunks_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayWriteOps::erase_chunk`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_erase_chunk(&self, chunk_indices: &[u64]) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayWriteOps::erase_chunks`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_erase_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayWriteOps::store_encoded_chunk`].
    ///
    /// # Safety
    /// The responsibility is on the caller to ensure the chunk is encoded correctly
    #[allow(clippy::missing_errors_doc)]
    async unsafe fn async_store_encoded_chunk(
        &self,
        chunk_indices: &[u64],
        encoded_chunk_bytes: CowBytes<'_>,
    ) -> Result<(), ArrayError>;
}
