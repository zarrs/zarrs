//! A partial decoder that decodes a read of a whole chunk through its codec chain.

use std::sync::Arc;

use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::ChunkShape;
use zarrs_storage::StorageError;

use ambisync::ambisync;

use super::CodecChainBound;
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecDecodeIntoExt,
    ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes, InvalidNumberOfElementsError,
    Resources, copy_fill_value_into,
};
#[ambisync]
use crate::{
    AsyncArrayPartialDecoderDecodeIntoExt, AsyncArrayPartialDecoderDirectDecodeTraits,
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncBytesPartialDecoderTraits,
};

/// Decode a read of a whole chunk through the codec chain, so that [`ValidateChecksums::WholeChunks`](crate::ValidateChecksums::WholeChunks) validates it.
///
/// Under `WholeChunks`, the partial decoder of a checksum codec only validates a single read of all of its decoded bytes.
/// A partial decoder may read a whole chunk otherwise, e.g. `packbits` skips its header and `sharding_indexed` reads its index separately.
/// Other reads use the partial decoder of the codec chain.
pub(super) struct WholeChunkPartialDecoder<I: ?Sized, D: ?Sized> {
    input_handle: Arc<I>,
    partial_decoder: Arc<D>,
    codec_chain: Arc<CodecChainBound>,
    shape: ChunkShape,
}

impl<I: ?Sized, D: ?Sized> WholeChunkPartialDecoder<I, D> {
    /// Create a decoder of whole chunks from `input_handle`, and of other reads with `partial_decoder`.
    pub(super) fn new(
        input_handle: Arc<I>,
        partial_decoder: Arc<D>,
        codec_chain: Arc<CodecChainBound>,
        shape: ChunkShape,
    ) -> Self {
        Self {
            input_handle,
            partial_decoder,
            codec_chain,
            shape,
        }
    }

    /// Return whether a read of `indexer` with `options` is a whole chunk decode which validates checksums.
    fn decodes_whole_chunk(&self, indexer: &dyn Indexer, options: &CodecOptions) -> bool {
        options.validate_checksums().validate_whole_chunk()
            && indexer.covers_array(bytemuck::must_cast_slice(&self.shape))
    }

    fn fill_value(&self) -> Result<&FillValue, CodecError> {
        self.codec_chain
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)
    }

    /// Decode the whole chunk from its encoded `bytes`, or the fill value if it is missing.
    fn decode_whole<'a>(
        &self,
        bytes: Option<CowBytes<'a>>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        if let Some(bytes) = bytes {
            self.codec_chain
                .decode(bytes, &self.shape, options, resources.compute())
        } else {
            let num_elements = super::checked_shape_num_elements(&self.shape)?;
            Ok(ArrayBytes::new_fill_value(
                self.codec_chain.data_type(),
                num_elements,
                self.fill_value()?,
            )?)
        }
    }

    /// Decode the whole chunk from its encoded `bytes` into `output_target`, or the fill value if it is missing.
    fn decode_whole_into(
        &self,
        bytes: Option<CowBytes<'_>>,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        if indexer.len() != output_target.num_elements() {
            return Err(InvalidNumberOfElementsError::new(
                indexer.len(),
                output_target.num_elements(),
            )
            .into());
        }
        if let Some(bytes) = bytes {
            self.codec_chain.decode_into(
                bytes.into(),
                &self.shape,
                output_target,
                options,
                resources.compute(),
            )
        } else {
            copy_fill_value_into(
                self.codec_chain.data_type(),
                self.fill_value()?,
                output_target,
            )
        }
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<I, D> AsyncArrayPartialDecoderSubchunkingTraits for WholeChunkPartialDecoder<I, D>
where
    I: AsyncBytesPartialDecoderTraits + ?Sized,
    D: AsyncArrayPartialDecoderTraits + ?Sized,
{
    async fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        self.partial_decoder
            .local_subchunk_grids(options, resources)
            .await
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<I, D> AsyncArrayPartialDecoderTraits for WholeChunkPartialDecoder<I, D>
where
    I: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
    D: AsyncArrayPartialDecoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        self.partial_decoder.data_type()
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        self.partial_decoder.exists().await
    }

    fn size_held(&self) -> usize {
        self.partial_decoder.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        if !self.decodes_whole_chunk(indexer, options) {
            return self
                .partial_decoder
                .partial_decode(indexer, options, resources)
                .await;
        }
        let bytes = self.input_handle.decode(options, resources).await?;
        self.decode_whole(bytes, options, resources)
    }

    fn as_direct_decoder(&self) -> Option<&dyn AsyncArrayPartialDecoderDirectDecodeTraits> {
        Some(self)
    }

    fn supports_partial_decode(&self) -> bool {
        self.partial_decoder.supports_partial_decode()
    }
}

// SAFETY: A whole chunk is decoded into the target, or the fill value is copied into every element, through checked functions.
// Other reads use the checked `partial_decode_into` of the partial decoder.
#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
unsafe impl<I, D> AsyncArrayPartialDecoderDirectDecodeTraits for WholeChunkPartialDecoder<I, D>
where
    I: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
    D: AsyncArrayPartialDecoderTraits + ?Sized + 'static,
{
    async fn partial_decode_into_direct(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        if !self.decodes_whole_chunk(indexer, options) {
            return self
                .partial_decoder
                .partial_decode_into(indexer, output_target, options, resources)
                .await;
        }
        let bytes = self.input_handle.decode(options, resources).await?;
        self.decode_whole_into(bytes, indexer, output_target, options, resources)
    }
}
