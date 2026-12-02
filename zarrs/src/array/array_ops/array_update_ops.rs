use ambisync::ambisync;
use zarrs_codec::CowBytes;

use super::{
    Arc, Array, ArrayError, ArraySubsetTraits, Indexer, IntoArrayBytes, SyncArrayReadOps,
    SyncArrayWriteOps, SyncReadableStorageTraits,
};
#[cfg(doc)]
use super::{ArrayOps, ArraySubset};
#[cfg(feature = "async")]
use super::{AsyncArrayReadOps, AsyncArrayWriteOps, AsyncReadableStorageTraits, MaybeSend};
use crate::array::Resources;
#[cfg(feature = "async")]
use crate::array::codec::AsyncArrayPartialEncoderTraits;
use crate::array::codec::SyncArrayPartialEncoderTraits;

#[ambisync(
    sync(
        declaration {
            /// Synchronous array read/write update operations.
            ///
            /// These operations encode and decode with the array's
            /// [`codec_options`](ArrayOps::codec_options).
            pub trait SyncArrayUpdateOps: SyncArrayReadOps + SyncArrayWriteOps {}
        },
        fns("async_{}"),
        types("Async{} => Sync{}")
    ),
    async(feature = "async")
)]
/// Asynchronous array read/write update operations.
///
/// These operations encode and decode with the array's
/// [`codec_options`](ArrayOps::codec_options).
pub trait AsyncArrayUpdateOps: AsyncArrayReadOps + AsyncArrayWriteOps {
    /// Encode `indexer_data` and store it in the elements selected by `indexer` in the chunk at `chunk_indices`.
    ///
    /// `indexer` is relative to the chunk. It may be an [`ArraySubset`] or any other
    /// [`Indexer`], such as a list of chunk-relative indices.
    ///
    #[sync_attr(
        doc = "Prefer to use [`SyncArrayWriteOps::store_chunk`] where possible, since this function may decode the chunk before updating it and reencoding it."
    )]
    #[async_attr(
        doc = "Prefer to use [`AsyncArrayWriteOps::async_store_chunk`] where possible, since this function may decode the chunk before updating it and reencoding it."
    )]
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - `indexer` is out-of-bounds of the chunk or has an incompatible dimensionality,
    ///  - `indexer` is not an [`ArraySubset`] and the chunk is encoded with the `sharding_indexed`
    ///    codec while experimental partial encoding is enabled (not yet supported),
    ///  - there is a codec encoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if attempting to reference a byte beyond `usize::MAX`.
    async fn async_store_partial_chunk<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Encode `subset_data` and store in `array_subset`.
    ///
    #[sync_attr(
        doc = "Prefer to use [`SyncArrayWriteOps::store_chunk`] or [`SyncArrayWriteOps::store_chunks`] where possible, since this will decode and encode each chunk intersecting `array_subset`."
    )]
    #[async_attr(
        doc = "Prefer to use [`AsyncArrayWriteOps::async_store_chunk`] or [`AsyncArrayWriteOps::async_store_chunks`] where possible, since this will decode and encode each chunk intersecting `array_subset`."
    )]
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - the dimensionality of `array_subset` does not match the chunk grid dimensionality
    ///  - the length of `subset_data` does not match the expected length governed by the shape of the array subset and the data type size,
    ///  - there is a codec encoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if the number of chunks intersecting `array_subset` exceeds `usize::MAX`, or if
    /// attempting to reference a byte beyond `usize::MAX`.
    async fn async_store_array_subset<
        'a,
        #[sync_bounds(IntoArrayBytes<'a>)] T: IntoArrayBytes<'a> + MaybeSend,
    >(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        subset_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Retrieve the chunk at `chunk_indices`, compact it if possible, and store the compacted chunk back.
    ///
    /// Compaction removes any extraneous data from the encoded chunk representation.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - there is a codec error, or
    ///  - an underlying store error.
    async fn async_compact_chunk(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<bool, ArrayError>;

    /// Return a read-only instantiation of the array.
    #[sync_name(readable)]
    fn async_readable(&self) -> Array<dyn AsyncReadableStorageTraits>;

    /// Initialises a partial encoder for the chunk at `chunk_indices`.
    ///
    /// Only one partial encoder should be created for a chunk at a time because:
    /// - partial encoders can hold internal state that may become out of sync,
    #[sync_attr(
        doc = "- partial encoders may cache chunk state (e.g. the `sharding_indexed` shard index), so the chunk must not be modified by other means (e.g. [`SyncArrayWriteOps::store_chunk`], [`Self::store_partial_chunk`], or [`SyncArrayWriteOps::erase_chunk`]) while a partial encoder for it is in use, and"
    )]
    #[async_attr(
        doc = "- partial encoders may cache chunk state (e.g. the `sharding_indexed` shard index), so the chunk must not be modified by other means (e.g. [`AsyncArrayWriteOps::async_store_chunk`], [`Self::async_store_partial_chunk`], or [`AsyncArrayWriteOps::async_erase_chunk`]) while a partial encoder for it is in use, and"
    )]
    /// - parallel writing to the same chunk [may result in data loss](#parallel-writing).
    ///
    /// Partial encoding with [`AsyncArrayPartialEncoderTraits::partial_encode`] will use parallelism internally where possible.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if initialisation of the partial encoder fails.
    async fn async_partial_encoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, ArrayError>;

    /// Store pre-encoded bytes verbatim at the level-zero subchunk at `subchunk_indices`.
    ///
    /// # Safety
    /// The caller must ensure that `encoded_subchunk_bytes` are validly encoded by
    /// [`ArrayOps::subchunk_codec`] for the subchunk's encoded shape (see
    /// [`EncodedSubchunk`](crate::array::EncodedSubchunk)).
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the array does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, storing encoded subchunks is unsupported, or there is an
    /// underlying store error.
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

    /// Store pre-encoded bytes verbatim at the subchunk at `subchunk_indices` on `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    ///
    /// # Safety
    /// The caller must ensure that `encoded_subchunk_bytes` are validly encoded by
    /// [`ArrayOps::subchunk_codec_at_level`] for the subchunk's encoded shape (see
    /// [`EncodedSubchunk`](crate::array::EncodedSubchunk)).
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `level` does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, storing encoded subchunks is unsupported, or there is an
    /// underlying store error.
    async unsafe fn async_store_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        encoded_subchunk_bytes: CowBytes<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Erase the level-zero subchunk at `subchunk_indices`.
    ///
    /// Succeeds if the subchunk or its enclosing chunk does not exist. If erasing this subchunk
    /// leaves its enclosing chunk empty and `store_empty_chunks` is `false`, the chunk is erased.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the array does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, erasing subchunks is unsupported, or there is an underlying
    /// store error.
    async fn async_erase_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        self.async_erase_subchunk_at_level(0, subchunk_indices, resources)
            .await
    }

    /// Erase the subchunk at `subchunk_indices` on `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    /// Succeeds if the subchunk or any enclosing chunk/subchunk does not exist.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `level` does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, erasing subchunks is unsupported, or there is an underlying
    /// store error.
    async fn async_erase_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<(), ArrayError>;
}
