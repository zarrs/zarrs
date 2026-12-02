use ambisync::ambisync;
use zarrs_codec::CowBytes;

#[cfg(feature = "async")]
use super::MaybeSend;
use super::{ArrayError, ArrayOps, ArraySubsetTraits, Indexer, IntoArrayBytes, StorageError};
use crate::array::Resources;

#[ambisync(
    sync(
        declaration {
            /// Synchronous array write operations.
            ///
            /// These operations encode with the array's [`codec_options`](ArrayOps::codec_options) and write
            /// metadata according to its [`metadata_options`](ArrayOps::metadata_options) and
            /// [`metadata_erase_version`](ArrayOps::metadata_erase_version).
            pub trait SyncArrayWriteOps: ArrayOps {}
        },
        fns("async_{}"),
        types("Async{} => Sync{}")
    ),
    async(feature = "async")
)]
/// Asynchronous array write operations.
///
/// These operations encode with the array's [`codec_options`](ArrayOps::codec_options) and write
/// metadata according to its [`metadata_options`](ArrayOps::metadata_options) and
/// [`metadata_erase_version`](ArrayOps::metadata_erase_version).
pub trait AsyncArrayWriteOps: ArrayOps {
    /// Store the array metadata.
    ///
    /// The metadata is created with [`ArrayOps::metadata_opt`] and stored through the storage
    /// transformers of the array.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn async_store_metadata(&self) -> Result<(), StorageError>;

    /// Erase the array metadata.
    ///
    /// The metadata is erased through the storage transformers of the array.
    /// Succeeds if the metadata does not exist.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying store error.
    async fn async_erase_metadata(&self) -> Result<(), StorageError>;

    /// Encode `chunk_data` and store at `chunk_indices`.
    ///
    /// A chunk composed entirely of the fill value will not be written to the store.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - `chunk_indices` are invalid,
    ///  - the length of `chunk_data` is not equal to the expected length (the product of the number of elements in the chunk and the data type size in bytes),
    ///  - there is a codec encoding error, or
    ///  - an underlying store error.
    async fn async_store_chunk<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunk_indices: &[u64],
        chunk_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Encode `chunks_data` and store at the chunks with indices represented by the `chunks` array subset.
    ///
    /// A chunk composed entirely of the fill value will not be written to the store.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - `chunks` are invalid,
    ///  - the length of `chunks_data` is not equal to the expected length (the product of the number of elements in the chunks and the data type size in bytes),
    ///  - there is a codec encoding error, or
    ///  - an underlying store error.
    async fn async_store_chunks<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunks: &dyn ArraySubsetTraits,
        chunks_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Erase the chunk at `chunk_indices`.
    ///
    /// Succeeds if the chunk does not exist.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the chunk key cannot be encoded or there is an underlying store error.
    async fn async_erase_chunk(&self, chunk_indices: &[u64]) -> Result<(), ArrayError>;

    /// Erase the chunks in `chunks`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `chunks` is out-of-bounds of the chunk grid or has an incompatible dimensionality, the chunk key cannot be encoded, or there is an underlying store error.
    async fn async_erase_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Store `encoded_chunk_bytes` at `chunk_indices`.
    ///
    /// # Safety
    /// The responsibility is on the caller to ensure the chunk is encoded correctly.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async unsafe fn async_store_encoded_chunk(
        &self,
        chunk_indices: &[u64],
        encoded_chunk_bytes: CowBytes<'_>,
    ) -> Result<(), ArrayError>;
}
