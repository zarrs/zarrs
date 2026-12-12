use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_data_type::{DataType, FillValue};

use crate::codec_partial_default::ArrayToBytesCodecPartialDefault;
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, BytesDecodeInput, BytesRepresentation,
    ChunkGridDecoded, ChunkGridDecodedRef, CodecCreateError, CodecError, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, CowBytes, Resources,
    SyncArrayPartialDecoder, SyncArrayPartialEncoder, SyncBytesPartialDecoder,
    SyncBytesPartialEncoder, decode_into_array_bytes_target,
};

/// A shared array-to-bytes codec awaiting its data type and fill value.
pub type UnboundArrayToBytesCodec = Arc<dyn UnboundArrayToBytesCodecTraits>;

/// A shared array-to-bytes codec bound to a data type and fill value.
pub type ArrayToBytesCodec = Arc<dyn ArrayToBytesCodecTraits>;

/// A shared array-to-bytes codec that can decode directly into a target.
pub type ArrayToBytesCodecDirectDecoder = Arc<dyn ArrayToBytesCodecDirectDecodeTraits>;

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

    /// Return the codecs that encode the subchunks at each level, outermost first.
    ///
    /// There is one codec per level in [`decoded_subchunk_grids`](Self::decoded_subchunk_grids),
    /// or an empty vector if the codec does not expose subchunks.
    ///
    /// Each returned codec is bound to its data type and fill value, but not to a fixed subchunk
    /// shape; callers pass the concrete shape (which may vary across edge or rectilinear subchunks)
    /// when encoding or decoding. See [Subchunk Domains](Self#subchunk-domains) for the domain each
    /// codec operates in.
    fn subchunk_codecs(&self) -> Vec<ArrayToBytesCodec>;
}

#[cfg(feature = "async")]
use crate::{
    AsyncArrayPartialDecoder, AsyncArrayPartialEncoder, AsyncBytesPartialDecoder,
    AsyncBytesPartialEncoder,
};

/// Traits for array to bytes codecs.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait UnboundArrayToBytesCodecTraits: CodecTraits + core::fmt::Debug {
    /// Return a dynamic version of the codec.
    fn into_dyn(self: Arc<Self>) -> UnboundArrayToBytesCodec;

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
    ) -> Result<ArrayToBytesCodec, CodecCreateError>;
}

/// Runtime traits for an array-to-bytes codec bound to a data type and fill value.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait ArrayToBytesCodecTraits: ArrayCodecTraits + core::fmt::Debug {
    /// Return a dynamic version of the bound codec.
    fn into_dyn(self: Arc<Self>) -> ArrayToBytesCodec;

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

    /// Return the direct decoder of this codec if it initialises decode targets itself.
    ///
    /// The default implementation returns [`None`], and callers then decode targets with a copy (see [`ArrayToBytesCodecDecodeIntoExt::decode_into`]).
    /// Implement [`ArrayToBytesCodecDirectDecodeTraits`] and return `Some(self)` to decode directly into targets.
    fn as_direct_decoder(&self) -> Option<&dyn ArrayToBytesCodecDirectDecodeTraits> {
        None
    }

    /// Return the implementation trusted to plan writes into decode targets.
    /// Call its planning methods through the returned handle.
    ///
    /// # Errors
    /// Returns the codec for fallback decoding when it has no owned direct decoder.
    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<ArrayToBytesCodecDirectDecoder, ArrayToBytesCodec> {
        Err(self.into_dyn())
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

    /// Return this codec as a subchunking codec, if supported.
    ///
    /// Implement [`ArrayToBytesCodecSubchunkingTraits`] and return `Some(self)` to expose subchunks.
    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        None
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

    /// Plan a partial encode of `request` against `source` for a chunk of `shape`.
    ///
    /// The default implementation performs a whole-chunk read-modify-write via
    /// [`plan_partial_encode_whole`](crate::plan::plan_partial_encode_whole), skipping the read
    /// when `request.indexer` covers the entire chunk.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `request` is incompatible with `shape` or planning fails.
    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        source: crate::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: crate::plan::PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<crate::plan::Task<'a>, CodecError> {
        crate::plan::plan_partial_encode_whole(self.into_dyn(), source, shape, request, options)
    }

    /// Returns whether this codec can partially decode a chunk without reading and decoding the
    /// entire chunk.
    ///
    /// Defaults to `false`.
    fn supports_partial_decode(&self) -> bool {
        false
    }

    /// Returns whether this codec can partially encode a chunk without reading and rewriting the
    /// entire chunk.
    ///
    /// Defaults to `false`.
    fn supports_partial_encode(&self) -> bool {
        false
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
        input_handle: SyncBytesPartialDecoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<SyncArrayPartialDecoder, CodecError> {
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
    /// Initialise an asynchronous partial decoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: AsyncBytesPartialDecoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialDecoder, CodecError> {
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
        input_output_handle: SyncBytesPartialEncoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<SyncArrayPartialEncoder, CodecError> {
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
    /// Initialise an asynchronous partial encoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: AsyncBytesPartialEncoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialEncoder, CodecError> {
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

/// Direct decoding of an array-to-bytes codec into a preallocated target.
///
/// Return a borrowed implementation from [`ArrayToBytesCodecTraits::as_direct_decoder`] for immediate decoding.
/// Return an owned implementation from [`ArrayToBytesCodecTraits::try_into_direct_decoder`] for planned decoding, preparation and partial encode states.
/// Decode with [`ArrayToBytesCodecDecodeIntoExt::decode_into`], which falls back to [`ArrayToBytesCodecTraits::decode`] and a copy for codecs without a direct decoder.
///
/// # Safety
/// Callers may assume that a target is initialised when any of the following succeed, so an implementation must:
/// - never write uninitialised values to a target, and write only mask bytes with the representation defined by [`ArrayBytesMask`](crate::ArrayBytesMask);
/// - initialise every element of `output_target` (the data and every optional mask) before [`decode_into_direct`](Self::decode_into_direct) returns `Ok`;
/// - for a [`Task`](crate::plan::Task) from [`ArrayToBytesCodecTraits::plan_decode`], or from [`PreparedDecoder::plan_decode`](crate::plan::PreparedDecoder::plan_decode) of a decoder prepared by [`ArrayToBytesCodecTraits::prepare_decode`] or returned by [`PartialEncodeState::prepared_decoder`](crate::plan::PartialEncodeState::prepared_decoder) of a state yielded by [`ArrayToBytesCodecTraits::plan_partial_encode`], with a [`TaskTarget::Into`](crate::plan::TaskTarget::Into) or [`TaskTarget::Owned`](crate::plan::TaskTarget::Owned) target:
///   initialise every element of that target before the task completes with `Ok`.
pub unsafe trait ArrayToBytesCodecDirectDecodeTraits: ArrayToBytesCodecTraits {
    /// Decode into a preallocated target, which may be uninitialised.
    ///
    /// The input may contain immediate bytes or a deferred bytes-to-bytes decode.
    /// On error, the target may have been partially written.
    ///
    /// The decoded representation shape and dimensionality does not need to match the output target, but the number of elements must match.
    /// Chunk elements are written to the target in C order.
    ///
    /// For optional data types, wrap the data target in one [`ArrayBytesTarget::Optional`] layer per optional nesting level (see [`ArrayBytesTarget::with_optional_mask`]).
    /// For non-optional data types, convert a fixed view into a target using `.into()`.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or the number of elements in the decoded representation does not match the number of elements in the output target.
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError>;
}

/// Decoding of an array-to-bytes codec into a preallocated target.
///
/// This is implemented for every [`ArrayToBytesCodecTraits`] and cannot be overridden, so unsafe code can rely on it.
pub trait ArrayToBytesCodecDecodeIntoExt: ArrayToBytesCodecTraits {
    /// Decode `input` into a preallocated target with [`ArrayToBytesCodecDirectDecodeTraits::decode_into_direct`], or with [`ArrayToBytesCodecTraits::decode`] and a copy if the codec has no direct decoder.
    ///
    /// Every element of `output_target` is initialised on success.
    ///
    /// # Errors
    /// Returns [`CodecError`] if decoding fails (see [`ArrayToBytesCodecDirectDecodeTraits::decode_into_direct`]).
    fn decode_into(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError>;
}

impl<T: ArrayToBytesCodecTraits + ?Sized> ArrayToBytesCodecDecodeIntoExt for T {
    fn decode_into(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        if let Some(codec) = self.as_direct_decoder() {
            codec.decode_into_direct(input, shape, output_target, options, resources)
        } else {
            let bytes = input.into_bytes(options, resources)?;
            let bytes = self.decode(bytes, shape, options, resources)?;
            decode_into_array_bytes_target(self.data_type(), &bytes, output_target)
        }
    }
}
