use super::{
    Array, ArrayError, ArraySubsetTraits, AsyncArrayReadOps, AsyncArrayWriteOps,
    AsyncReadableStorageTraits, Indexer, IntoArrayBytes, MaybeSend,
};
#[cfg(doc)]
use super::{ArrayOps, SyncArrayUpdateOps};
use crate::array::Resources;
use crate::array::codec::AsyncArrayPartialEncoderTraits;
use std::sync::Arc;
use zarrs_codec::CowBytes;

/// Asynchronous array read/write update operations.
///
/// These operations encode and decode with the array's
/// [`codec_options`](ArrayOps::codec_options).
#[cfg(feature = "async")]
#[allow(async_fn_in_trait)]
pub trait AsyncArrayUpdateOps: AsyncArrayReadOps + AsyncArrayWriteOps {
    /// Async variant of [`SyncArrayUpdateOps::store_partial_chunk`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_store_partial_chunk<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayUpdateOps::store_array_subset`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_store_array_subset<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        subset_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayUpdateOps::compact_chunk`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_compact_chunk(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<bool, ArrayError>;

    /// Return a read-only instantiation of the array.
    fn async_readable(&self) -> Array<dyn AsyncReadableStorageTraits>;

    /// Async variant of [`SyncArrayUpdateOps::partial_encoder`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_partial_encoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, ArrayError>;

    /// Async variant of [`SyncArrayUpdateOps::store_encoded_subchunk`].
    ///
    /// # Safety
    /// The caller must ensure that `encoded_subchunk_bytes` are validly encoded by
    /// [`ArrayOps::subchunk_codec`] for the subchunk's encoded shape.
    #[allow(clippy::missing_errors_doc)]
    async unsafe fn async_store_encoded_subchunk(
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

    /// Async variant of [`SyncArrayUpdateOps::store_encoded_subchunk_at_level`].
    ///
    /// # Safety
    /// The caller must ensure that `encoded_subchunk_bytes` are validly encoded by
    /// [`ArrayOps::subchunk_codec_at_level`] for the subchunk's encoded shape.
    #[allow(clippy::missing_errors_doc)]
    async unsafe fn async_store_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Async variant of [`SyncArrayUpdateOps::erase_subchunk`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_erase_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_erase_subchunk_at_level(0, subchunk_indices, resources)
            .await
    }

    /// Async variant of [`SyncArrayUpdateOps::erase_subchunk_at_level`].
    #[allow(clippy::missing_errors_doc)]
    async fn async_erase_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError>;
}
