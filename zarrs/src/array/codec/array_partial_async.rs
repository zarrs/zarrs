use std::any::Any;
use std::sync::Arc;

use zarrs_chunk_grid::{ChunkGrid, Indexer};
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

/// A shared asynchronous partial array decoder.
pub type AsyncArrayPartialDecoder = Arc<dyn AsyncArrayPartialDecoderTraits>;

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

    /// Return this decoder as a [`AsyncArrayPartialDecoderDirectDecodeTraits`] if it decodes directly into targets.
    ///
    /// Defaults to [`None`], so [`AsyncArrayPartialDecoderDecodeIntoExt::partial_decode_into`] decodes with [`partial_decode`](Self::partial_decode) and copies into the target.
    fn as_direct_decoder(&self) -> Option<&dyn AsyncArrayPartialDecoderDirectDecodeTraits> {
        None
    }

    /// Returns whether this decoder supports partial decoding.
    ///
    /// If this returns `true`, the decoder can efficiently handle partial decoding operations.
    /// If this returns `false`, partial decoding will fall back to a full decode operation.
    fn supports_partial_decode(&self) -> bool;
}

/// Direct partial decoding into a preallocated target.
///
/// Return a decoder from [`AsyncArrayPartialDecoderTraits::as_direct_decoder`] to use it.
/// Decode with [`AsyncArrayPartialDecoderDecodeIntoExt::partial_decode_into`], which falls back to [`partial_decode`](AsyncArrayPartialDecoderTraits::partial_decode) and a copy for decoders without a direct decoder.
///
/// # Safety
/// Callers may assume that a target is initialised when [`partial_decode_into_direct`](Self::partial_decode_into_direct) succeeds, so an implementation must:
/// - never write uninitialised values to `output_target`, and write only mask bytes with the representation defined by [`ArrayBytesMask`](zarrs_codec::ArrayBytesMask);
/// - initialise every element of `output_target` (the data and every optional mask) before returning `Ok`.
#[maybe_send_sync::async_trait]
pub unsafe trait AsyncArrayPartialDecoderDirectDecodeTraits:
    AsyncArrayPartialDecoderTraits
{
    /// Partially decode into a preallocated output, which may be uninitialised.
    ///
    /// It currently only works for fixed length data types.
    ///
    /// The `indexer` shape and dimensionality does not need to match `output_target`, but the number of elements must match.
    /// Extracted elements from the `indexer` are written as ordered by the indexer.
    /// For an [`ArraySubset`](zarrs_chunk_grid::ArraySubset), that is C order.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if a codec or storage operation fails, or the number of elements in `indexer` does not match the number of elements in `output_target`.
    /// `output_target` may have been partially written.
    async fn partial_decode_into_direct(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError>;
}

/// Partial decoding into a preallocated target for asynchronous partial decoders.
///
/// This is implemented for every [`AsyncArrayPartialDecoderTraits`] and cannot be overridden, so unsafe code can rely on it.
pub trait AsyncArrayPartialDecoderDecodeIntoExt: AsyncArrayPartialDecoderTraits {
    /// Partially decode `indexer` into `output_target` with [`AsyncArrayPartialDecoderDirectDecodeTraits::partial_decode_into_direct`], or with [`partial_decode`](AsyncArrayPartialDecoderTraits::partial_decode) and a copy if the decoder has no direct decoder.
    ///
    /// Every element of `output_target` is initialised on success.
    ///
    /// # Errors
    /// Returns [`CodecIoError`] if decoding fails (see [`AsyncArrayPartialDecoderDirectDecodeTraits::partial_decode_into_direct`]).
    fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> impl Future<Output = Result<(), CodecIoError>> + MaybeSend;
}

impl<T: AsyncArrayPartialDecoderTraits + ?Sized> AsyncArrayPartialDecoderDecodeIntoExt for T {
    async fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if let Some(decoder) = self.as_direct_decoder() {
            return decoder
                .partial_decode_into_direct(indexer, output_target, options, resources)
                .await;
        }
        async_partial_decode_into_by_value(self, indexer, output_target, options, resources).await
    }
}

/// Partially decode `indexer` with `decoder` into a value, then copy it into `output_target`.
pub(crate) async fn async_partial_decode_into_by_value<
    T: AsyncArrayPartialDecoderTraits + ?Sized,
>(
    decoder: &T,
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
    let decoded_value = decoder.partial_decode(indexer, options, resources).await?;
    Ok(decode_into_array_bytes_target(
        decoder.data_type(),
        &decoded_value,
        output_target,
    )?)
}

/// A shared asynchronous partial array encoder.
pub type AsyncArrayPartialEncoder = Arc<dyn AsyncArrayPartialEncoderTraits>;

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
