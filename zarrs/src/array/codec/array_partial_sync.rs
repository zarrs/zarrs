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

use super::CodecIoError;

/// Subchunking traits for a partial array decoder.
///
/// A partial decoder exposes subchunks if the codec that created it encodes a chunk as
/// independently encoded subchunks (e.g. the `sharding_indexed` codec), or if it forwards the
/// subchunks of an inner partial decoder.
///
/// Implement [`ArrayPartialDecoderNoSubchunkingTraits`] instead of this trait for a partial decoder
/// without subchunks.
pub trait SyncArrayPartialDecoderSubchunkingTraits: MaybeSend + MaybeSync {
    /// Return the chunk-local subchunk grid hierarchy for this decoder.
    ///
    /// Grids are ordered from outermost to innermost and are relative to the decoded
    /// chunk handled by this partial decoder, not to the full array. A `None` entry
    /// preserves a level that cannot be resolved in this decoder's local context.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if the local grid cannot be resolved.
    fn local_subchunk_grids(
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
    fn local_subchunk_grid(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, CodecIoError> {
        Ok(self
            .local_subchunk_grids(options, resources)?
            .into_iter()
            .next()
            .flatten())
    }
}

/// Marker trait for partial array decoders that do not expose subchunks.
pub trait ArrayPartialDecoderNoSubchunkingTraits {}

impl<T> SyncArrayPartialDecoderSubchunkingTraits for T
where
    T: ArrayPartialDecoderNoSubchunkingTraits + MaybeSend + MaybeSync + ?Sized,
{
    fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        Ok(Vec::new())
    }
}

/// Partial array decoder traits.
pub trait SyncArrayPartialDecoderTraits:
    SyncArrayPartialDecoderSubchunkingTraits + Any + MaybeSend + MaybeSync
{
    /// Return the data type of the partial decoder.
    fn data_type(&self) -> &DataType;

    /// Returns whether the chunk exists.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    fn exists(&self) -> Result<bool, StorageError>;

    /// Returns the size of chunk bytes held by the partial decoder.
    ///
    /// Intended for use by size-constrained partial decoder caches.
    fn size_held(&self) -> usize;

    /// Partially decode a chunk.
    ///
    /// If the inner `input_handle` is a bytes decoder and partial decoding returns [`None`], then the array subsets have the fill value.
    ///
    /// # Implementation Requirements
    /// Implementations **must** reject an `indexer` that is out-of-bounds of the shape the partial
    /// codec was created with, or that has an incompatible dimensionality, by returning
    /// [`IndexerError`](zarrs_chunk_grid::IndexerError).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, or an array subset is invalid.
    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecIoError>;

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
    fn partial_decode_into(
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

        let decoded_value = self.partial_decode(indexer, options, resources)?;
        Ok(decode_into_array_bytes_target(
            &decoded_value,
            output_target,
        )?)
    }

    /// Partially decode multiple subsets of the chunk in a single batch.
    ///
    /// Implementations backed by a planned [`PreparedDecoder`](zarrs_codec::plan::PreparedDecoder)
    /// combine all subsets into a single fork task so the driver can coalesce storage reads across
    /// subsets, share its in-flight byte budget, and decode in parallel.
    ///
    /// The default implementation decodes each subset via [`partial_decode`](Self::partial_decode).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if any subset is invalid or a codec or storage operation fails.
    fn partial_decode_many(
        &self,
        subsets: &[ArraySubset],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<ArrayBytes<'static>>, CodecIoError> {
        subsets
            .iter()
            .map(|subset| {
                self.partial_decode(subset, options, resources)
                    .map(ArrayBytes::into_owned)
            })
            .collect()
    }

    /// Returns whether this decoder supports partial decoding.
    ///
    /// If this returns `true`, the decoder can efficiently handle partial decoding operations.
    /// If this returns `false`, partial decoding will fall back to a full decode operation.
    fn supports_partial_decode(&self) -> bool;
}

/// Partial array encoder traits.
pub trait SyncArrayPartialEncoderTraits:
    SyncArrayPartialDecoderTraits + Any + MaybeSend + MaybeSync
{
    /// Erase the chunk.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if there is an underlying store error.
    fn erase(&self) -> Result<(), CodecIoError>;

    /// Partially encode a chunk.
    ///
    /// # Implementation Requirements
    /// Implementations **must** reject an `indexer` that is out-of-bounds of the shape the partial
    /// codec was created with, or that has an incompatible dimensionality, by returning
    /// [`IndexerError`](zarrs_chunk_grid::IndexerError).
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, or an array subset is invalid.
    fn partial_encode(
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
