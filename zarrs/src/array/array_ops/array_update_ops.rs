use super::{
    Arc, Array, ArrayError, ArraySubsetTraits, Indexer, IntoArrayBytes, SyncArrayReadOps,
    SyncArrayWriteOps, SyncReadableStorageTraits,
};
#[cfg(doc)]
use super::{ArrayOps, ArraySubset};
use crate::array::Resources;
use crate::array::codec::SyncArrayPartialEncoderTraits;

/// Synchronous array read/write update operations.
///
/// These operations encode and decode with the array's
/// [`codec_options`](ArrayOps::codec_options).
pub trait SyncArrayUpdateOps: SyncArrayReadOps + SyncArrayWriteOps {
    /// Encode `indexer_data` and store it in the elements selected by `indexer` in the chunk at `chunk_indices`.
    ///
    /// `indexer` is relative to the chunk. It may be an [`ArraySubset`] or any other
    /// [`Indexer`], such as a list of chunk-relative indices.
    ///
    /// Prefer to use [`store_chunk`](crate::array::SyncArrayWriteOps::store_chunk) where possible, since this function may decode the chunk before updating it and reencoding it.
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
    fn store_partial_chunk<'a, T: IntoArrayBytes<'a>>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        indexer_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Encode `subset_data` and store in `array_subset`.
    ///
    /// Prefer to use [`store_chunk`](crate::array::SyncArrayWriteOps::store_chunk) or [`store_chunks`](crate::array::SyncArrayWriteOps::store_chunks) where possible, since this will decode and encode each chunk intersecting `array_subset`.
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
    fn store_array_subset<'a, T: IntoArrayBytes<'a>>(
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
    fn compact_chunk(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<bool, ArrayError>;

    /// Return a read-only instantiation of the array.
    fn readable(&self) -> Array<dyn SyncReadableStorageTraits>;

    /// Initialises a partial encoder for the chunk at `chunk_indices`.
    ///
    /// Only one partial encoder should be created for a chunk at a time because:
    /// - partial encoders can hold internal state that may become out of sync,
    /// - partial encoders may cache chunk state (e.g. the `sharding_indexed` shard index), so the chunk must not be modified by other means (e.g. [`store_chunk`](crate::array::SyncArrayWriteOps::store_chunk), [`store_partial_chunk`](Self::store_partial_chunk), or [`erase_chunk`](crate::array::SyncArrayWriteOps::erase_chunk)) while a partial encoder for it is in use, and
    /// - parallel writing to the same chunk [may result in data loss](#parallel-writing).
    ///
    /// Partial encoding with [`SyncArrayPartialEncoderTraits::partial_encode`] will use parallelism internally where possible.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if initialisation of the partial encoder fails.
    fn partial_encoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, ArrayError>;
}
