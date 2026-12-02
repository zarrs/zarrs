use std::any::Any;

use zarrs_chunk_grid::{ArraySubset, ChunkGrid, Indexer};
use zarrs_data_type::DataType;
use zarrs_plugin::{MaybeSend, MaybeSync};
use zarrs_storage::StorageError;

use crate::array::Resources;
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, CodecError, CodecOptions, InvalidNumberOfElementsError,
    decode_into_array_bytes_target,
};

use super::{ArrayPartialDecoderNoSubchunkingTraits, CodecIoError};

/// Subchunking traits for an asynchronous partial array decoder.
///
/// This is the asynchronous equivalent of
/// [`SyncArrayPartialDecoderSubchunkingTraits`](super::SyncArrayPartialDecoderSubchunkingTraits).
///
/// Implement [`ArrayPartialDecoderNoSubchunkingTraits`] instead of this trait for a partial decoder
/// without subchunks.
#[maybe_send_sync::async_trait]
pub trait AsyncArrayPartialDecoderSubchunkingTraits: MaybeSend + MaybeSync {
    /// Return the chunk-local subchunk grid hierarchy for this decoder.
    ///
    /// Grids are ordered from outermost to innermost and are relative to the decoded
    /// chunk handled by this partial decoder, not to the full array. A `None` entry
    /// preserves a level that cannot be resolved in this decoder's local context.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if the local grid cannot be resolved.
    async fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError>;

    /// Return the outermost chunk-local subchunk grid for this decoder, if available.
    ///
    /// This is a compatibility wrapper around [`local_subchunk_grids`](Self::local_subchunk_grids).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if the local grid hierarchy cannot be resolved.
    async fn local_subchunk_grid(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, CodecIoError> {
        Ok(self
            .local_subchunk_grids(options, resources)
            .await?
            .into_iter()
            .next()
            .flatten())
    }
}

#[maybe_send_sync::async_trait]
impl<T> AsyncArrayPartialDecoderSubchunkingTraits for T
where
    T: ArrayPartialDecoderNoSubchunkingTraits + MaybeSend + MaybeSync + ?Sized,
{
    async fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        Ok(Vec::new())
    }
}

/// Asynchronous partial array decoder traits.
#[maybe_send_sync::async_trait]
pub trait AsyncArrayPartialDecoderTraits:
    AsyncArrayPartialDecoderSubchunkingTraits + Any + MaybeSend + MaybeSync
{
    /// Return the data type of the partial decoder.
    fn data_type(&self) -> &DataType;

    /// Returns whether the chunk exists.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    async fn exists(&self) -> Result<bool, StorageError>;

    /// Returns the size of chunk bytes held by the partial decoder.
    ///
    /// Intended for use by size-constrained partial decoder caches.
    fn size_held(&self) -> usize;

    /// Partially decode a chunk.
    ///
    /// # Implementation Requirements
    /// Implementations **must** reject an `indexer` that is out-of-bounds of the shape the partial
    /// codec was created with, or that has an incompatible dimensionality, by returning
    /// [`IndexerError`](zarrs_chunk_grid::IndexerError).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, an array subset is invalid, or the array subset shape does not match array view subset shape.
    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecIoError>;

    /// Partially decode into a preallocated output.
    ///
    /// This method is intended for internal use by Array.
    /// It currently only works for fixed length data types.
    ///
    /// The `indexer` shape and dimensionality does not need to match `output_target`, but the number of elements must match.
    /// Extracted elements from the `indexer` are written as ordered by the indexer.
    /// For an [`ArraySubset`](zarrs_chunk_grid::ArraySubset), that is C order.
    ///
    /// Implementations must satisfy the target's [output requirements](ArrayBytesTarget#output-requirements).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, or the number of elements in `indexer` does not match the number of elements in `output_target`.
    async fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if indexer.len() != output_target.num_elements() {
            return Err(CodecError::from(InvalidNumberOfElementsError::new(
                indexer.len(),
                output_target.num_elements(),
            ))
            .into());
        }

        let decoded_value = self.partial_decode(indexer, options, resources).await?;
        Ok(decode_into_array_bytes_target(
            &decoded_value,
            output_target,
        )?)
    }

    /// Partially decode multiple subsets of the chunk in a single batch.
    ///
    /// Implementations backed by a planned [`PreparedDecoder`](zarrs_codec::plan::PreparedDecoder)
    /// combine all subsets into a single fork task so the driver can coalesce storage reads across
    /// subsets, share its in-flight byte budget, offload compute to Rayon, and decode in parallel.
    ///
    /// The default implementation decodes each subset via [`partial_decode`](Self::partial_decode).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if any subset is invalid or a codec or storage operation fails.
    async fn partial_decode_many(
        &self,
        subsets: &[ArraySubset],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<ArrayBytes<'static>>, CodecIoError> {
        let mut results = Vec::with_capacity(subsets.len());
        for subset in subsets {
            results.push(
                self.partial_decode(subset, options, resources)
                    .await?
                    .into_owned(),
            );
        }
        Ok(results)
    }

    /// Returns whether this decoder supports partial decoding.
    ///
    /// If this returns `true`, the decoder can efficiently handle partial decoding operations.
    /// If this returns `false`, partial decoding will fall back to a full decode operation.
    fn supports_partial_decode(&self) -> bool;
}

/// Asynchronous partial array encoder traits.
#[maybe_send_sync::async_trait]
pub trait AsyncArrayPartialEncoderTraits:
    AsyncArrayPartialDecoderTraits + Any + MaybeSend + MaybeSync
{
    /// Erase the chunk.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if there is an underlying store error.
    async fn erase(&self) -> Result<(), CodecIoError>;

    /// Partially encode a chunk.
    ///
    /// # Implementation Requirements
    /// Implementations **must** reject an `indexer` that is out-of-bounds of the shape the partial
    /// codec was created with, or that has an incompatible dimensionality, by returning
    /// [`IndexerError`](zarrs_chunk_grid::IndexerError).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, or an array subset is invalid.
    async fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError>;

    /// Returns whether this encoder supports partial encoding.
    ///
    /// If this returns `true`, the encoder can efficiently handle partial encoding operations.
    /// If this returns `false`, partial encoding will fall back to a full decode and encode operation.
    fn supports_partial_encode(&self) -> bool;
}
