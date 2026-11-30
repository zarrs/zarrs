use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_data_type::{DataType, FillValue};

use crate::codec_partial_default::ArrayToBytesCodecPartialDefault;
use crate::stream::{IncrementalEncoder, StreamCapabilities};
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, BytesDecodeInput, BytesRepresentation,
    ChunkGridDecoded, ChunkGridDecodedRef, CodecCreateError, CodecError, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, CowBytes, Resources,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits, SyncBytesPartialDecoderTraits,
    SyncBytesPartialEncoderTraits, decode_into_array_bytes_target,
};

/// Subchunking traits for an array-to-bytes codec bound to a data type and fill value.
///
/// A subchunking codec (such as `sharding_indexed`) splits chunks into independently encoded
/// subchunks, which may themselves be encoded by nested subchunking codecs. Both
/// [`decoded_subchunk_grids`](Self::decoded_subchunk_grids) and
/// [`subchunk_codecs`](Self::subchunk_codecs) return one entry per nesting level, ordered from
/// outermost (level 0) to innermost, or an empty vector when the codec exposes no subchunks.
///
/// Return this capability from [`ArrayToBytesCodecTraits::as_subchunking`] to expose subchunks.
///
/// # Subchunk Domains
///
/// A subchunking codec splits its input array into subchunks *after* any preceding array-to-array
/// codecs in an ancestor codec chain have been applied, and encodes each subchunk with its inner
/// codec chain:
/// - [`subchunk_codecs`](Self::subchunk_codecs) returns the inner codec chain for each level.
///   Each codec decodes into the input domain of the subchunking codec that created its subchunks;
///   any preceding array-to-array transforms in ancestor codec chains remain encoded.
/// - [`decoded_subchunk_grids`](Self::decoded_subchunk_grids) maps subchunk grids back through
///   those ancestor array-to-array transforms into the outer codec's decoded domain. A subchunk's
///   decoded bytes can therefore differ in data type, shape, dimensionality, or element order from
///   its grid representation.
///
/// For example, suppose an outer sharding codec's inner chain transposes each `[4, 6]` subchunk
/// before encoding it with an inner sharding codec into `[3, 2]` subchunks:
///
/// ```text
/// outer sharding
///   |
///   +-- level 0 subchunk [4, 6]
///         |
///         | transpose [1, 0]
///         v
///       [6, 4] -- inner sharding --> level 0 encoded bytes
///                       |
///                       +-- level 1 subchunk [3, 2]
///                             |
///                             | bytes codec
///                             v
///                           level 1 encoded bytes
/// ```
///
/// With `codecs = self.subchunk_codecs()`:
/// - `codecs[0]` (transpose + inner sharding) decodes level 0 bytes of shape `[4, 6]` into the
///   outer shard's array domain.
/// - `codecs[1]` (`bytes` codec) decodes level 1 bytes of shape `[3, 2]` into the transposed inner
///   shard's domain. In the outer shard's [`decoded_subchunk_grids`](Self::decoded_subchunk_grids),
///   that subchunk has shape `[2, 3]` because the transpose is mapped back to the outer domain.
pub trait ArrayToBytesCodecSubchunkingTraits: ArrayToBytesCodecTraits {
    /// Return the decoded subchunk grids created by this codec, outermost first.
    ///
    /// An empty vector indicates that the codec does not expose subchunks. A
    /// [`ChunkGridDecoded::None`] or [`ChunkGridDecoded::ChunkLocal`] entry preserves the level in
    /// the hierarchy when it cannot be resolved globally.
    ///
    /// # Errors
    /// Returns a [`ChunkGridCreateError`] if the chunk grid is not supported by this codec.
    fn decoded_subchunk_grids(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<Vec<ChunkGridDecoded>, ChunkGridCreateError>;

    /// Return the codecs that encode the subchunks at each level, outermost first.
    ///
    /// There is one codec per level in [`decoded_subchunk_grids`](Self::decoded_subchunk_grids),
    /// or an empty vector if the codec does not expose subchunks.
    ///
    /// Each returned codec is bound to its data type and fill value, but not to a fixed subchunk
    /// shape; callers pass the concrete shape (which may vary across edge or rectilinear subchunks)
    /// when encoding or decoding. See [Subchunk Domains](Self#subchunk-domains) for the domain each
    /// codec operates in.
    fn subchunk_codecs(&self) -> Vec<Arc<dyn ArrayToBytesCodecTraits>>;

    /// Return the outermost decoded subchunk grid created by this codec.
    ///
    /// This is a compatibility wrapper around [`decoded_subchunk_grids`](Self::decoded_subchunk_grids).
    /// An empty hierarchy is returned as [`ChunkGridDecoded::None`].
    ///
    /// # Errors
    /// Returns a [`ChunkGridCreateError`] if the chunk grid is not supported by this codec.
    fn decoded_subchunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        Ok(self
            .decoded_subchunk_grids(decoded_chunk_grid)?
            .into_iter()
            .next()
            .unwrap_or(ChunkGridDecoded::None))
    }
}

#[cfg(feature = "async")]
use crate::{
    AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoderTraits,
    AsyncBytesPartialEncoderTraits,
};

/// Traits for array to bytes codecs.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait UnboundArrayToBytesCodecTraits: CodecTraits + core::fmt::Debug {
    /// Return a dynamic version of the codec.
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits>;

    /// Bind this codec to a decoded data type, fill value, and codec-specific options.
    ///
    /// A codec may read its own options type from `codec_specific_options`, and must bind any codecs it contains with the same `codec_specific_options`.
    ///
    /// A `fill_value` of [`None`] means the fill value is undefined (e.g. within the `data_codecs` of an `optional` codec with a `null` fill value).
    /// Partial decoders of a codec bound with an undefined fill value must return an error for missing input, and partial encoders must not omit chunks.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the `data_type` or `fill_value` is not supported by this codec.
    /// Codecs whose encoded representation depends on the fill value (e.g. `sharding_indexed`) must return an error if it is undefined.
    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError>;
}

/// Runtime traits for an array-to-bytes codec bound to a data type and fill value.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait ArrayToBytesCodecTraits: ArrayCodecTraits + core::fmt::Debug {
    /// Return a dynamic version of the bound codec.
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits>;

    /// Return this codec as a subchunking codec, if supported.
    ///
    /// Implement [`ArrayToBytesCodecSubchunkingTraits`] and return `Some(self)` to expose subchunks.
    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        None
    }

    /// Returns the size of the encoded representation given a size of the decoded representation.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the decoded representation is not supported by this codec.
    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError>;

    /// Encode a chunk with the supplied compute resources.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or `bytes` is incompatible with the decoded representation.
    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError>;

    /// Decode a chunk with the supplied compute resources.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or the decoded output is incompatible with the decoded representation.
    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError>;

    /// Compact a chunk to remove any extraneous data.
    ///
    /// The default implementation returns the input `bytes` unchanged.
    ///
    /// Returns `Ok(None)` if no compaction was performed.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or `bytes` is incompatible with the decoded representation.
    #[allow(unused_variables)]
    fn compact<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        Ok(None)
    }

    /// Decode into a subset of a preallocated output.
    ///
    /// This method is intended for internal use by Array.
    /// It works for fixed length data types and optional data types.
    ///
    /// The input may contain immediate bytes or a deferred bytes-to-bytes decode. The default
    /// implementation resolves it without cloning its bytes, then decodes and copies into the target.
    /// On error, the target may have been partially written.
    ///
    /// The decoded representation shape and dimensionality does not need to match the output target, but the number of elements must match.
    /// Chunk elements are written to the subset of the output in C order.
    ///
    /// For optional data types, wrap the data target in one [`ArrayBytesTarget::Optional`] layer per optional nesting level (see [`ArrayBytesTarget::with_optional_mask`]).
    /// For non-optional data types, convert a fixed view into a target using `.into()`.
    ///
    /// Implementations must satisfy the target's [output requirements](ArrayBytesTarget#output-requirements).
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or the number of elements in the decoded representation does not match the number of elements in the output target.
    fn decode_into(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        let bytes = input.into_bytes(options, resources)?;
        let bytes = self.decode(bytes, shape, options, resources)?;
        decode_into_array_bytes_target(&bytes, output_target)
    }

    /// Returns whether decoding valid encoded bytes produces identical fixed bytes in native
    /// in-memory order.
    ///
    /// The result may depend on the decoded representation. The default implementation is
    /// conservative and returns `false`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the decoded representation is not supported by this codec.
    #[expect(unused_variables)]
    fn is_decode_passthrough(&self, shape: &[NonZeroU64]) -> Result<bool, CodecError> {
        Ok(false)
    }

    /// Create a stateful sans-I/O [`IncrementalEncoder`] for streaming or incremental chunk writes.
    ///
    /// Returns `Ok(None)` if this codec does not support incremental encoding for `capabilities`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `shape` is invalid or encoder setup fails.
    #[expect(unused_variables)]
    fn create_incremental_encoder(
        self: Arc<Self>,
        shape: &[NonZeroU64],
        capabilities: StreamCapabilities,
        options: &CodecOptions,
    ) -> Result<Option<Box<dyn IncrementalEncoder>>, CodecError> {
        Ok(None)
    }

    /// Plan a one-shot partial (or whole-chunk) decode from `source`.
    ///
    /// The default implementation reads and decodes the entire chunk via
    /// [`plan_decode_whole`](crate::plan::plan_decode_whole).
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `request` is incompatible with `shape` or planning fails.
    fn plan_decode<'a>(
        self: Arc<Self>,
        source: crate::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: crate::plan::DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<crate::plan::Task<'a>, CodecError> {
        crate::plan::plan_decode_whole(self.into_dyn(), source, shape, request, options)
    }

    /// Prepare reusable state for repeated partial decodes of a single chunk.
    ///
    /// The default implementation reads and decodes the whole chunk once into a
    /// [`DecodedDecoder`](crate::plan::DecodedDecoder) (or [`MissingDecoder`](crate::plan::MissingDecoder)
    /// when absent).
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `shape` is invalid or preparation fails.
    fn prepare_decode(
        self: Arc<Self>,
        source: crate::plan::ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<crate::plan::PrepareDecode, CodecError> {
        crate::plan::prepare_decode_default(self.into_dyn(), source, shape, options)
    }

    #[doc(hidden)]
    fn plans_partial_decode(&self) -> bool {
        false
    }

    /// Initialise a partial decoder.
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToBytesCodecPartialDefault::new(
            input_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    /// Initialise a partial encoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn SyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToBytesCodecPartialDefault::new(
            input_output_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    #[cfg(feature = "async")]
    /// Initialise an asynchronous partial decoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToBytesCodecPartialDefault::new(
            input_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    #[cfg(feature = "async")]
    /// Initialise an asynchronous partial encoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn AsyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToBytesCodecPartialDefault::new(
            input_output_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }
}
