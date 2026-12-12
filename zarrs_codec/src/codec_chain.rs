//! An array to bytes codec formed by joining an array to array sequence, array to bytes, and bytes to bytes sequence of codecs.

use crate::ArrayToBytesCodecDecodeIntoExt as _;
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_plugin::ZarrVersion;

mod array_partial_decoder_cache;
mod bytes_partial_decoder_cache;
mod whole_chunk_partial_decoder;
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodec, ArrayToBytesCodec,
    ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    BytesDecodeSource, BytesRepresentation, BytesToBytesCodec, ChunkGridDecoded,
    ChunkGridDecodedRef, ChunkGridEncoded, Codec, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    CowBytes, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
    Resources, SyncArrayPartialDecoder, SyncArrayPartialEncoder, SyncBytesPartialDecoder,
    SyncBytesPartialEncoder, UnboundArrayToArrayCodec, UnboundArrayToBytesCodec,
    UnboundArrayToBytesCodecTraits, ValidateChecksums, decode_into_array_bytes_target,
};
#[cfg(feature = "async")]
use crate::{
    AsyncArrayPartialDecoder, AsyncArrayPartialEncoder, AsyncBytesPartialDecoder,
    AsyncBytesPartialEncoder,
};
use array_partial_decoder_cache::ArrayPartialDecoderCache;
use bytes_partial_decoder_cache::BytesPartialDecoderCache;
use whole_chunk_partial_decoder::WholeChunkPartialDecoder;
use zarrs_chunk_grid::ChunkGrid;
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::v3::MetadataV3;
use zarrs_metadata::{ChunkShape, Configuration};

use crate::plan::{
    ByteSource, DecodeRequest, PrepareDecode, PreparedDecoder, Task, TaskValue, place_decoded,
};

/// Plan `request` with `plan`, a planner that is not trusted to initialise targets.
///
/// A target of `request` is withheld from `plan`, which decodes to a value that is then copied
/// into the target.
fn plan_decode_untrusted<'a>(
    request: DecodeRequest<'a>,
    plan: impl FnOnce(DecodeRequest<'a>) -> Result<Task<'a>, CodecError>,
) -> Result<Task<'a>, CodecError> {
    let DecodeRequest { indexer, target } = request;
    if target.as_target().is_none() {
        return plan(DecodeRequest { indexer, target });
    }
    let task = plan(DecodeRequest {
        indexer,
        target: crate::plan::TaskTarget::Value,
    })?;
    Ok(task.and_then_outcome(move |value, _ctx| match value {
        TaskValue::Array(bytes) => place_decoded(bytes, target),
        value => Err(CodecError::Other(format!(
            "expected an array task value to place into a decode target, got {value:?}"
        ))),
    }))
}

/// A [`PreparedDecoder`] of an array-to-bytes codec that is not trusted to initialise targets.
///
/// Partial decodes into a target are planned with [`plan_decode_untrusted`].
#[derive(Debug)]
struct UntrustedPreparedDecoder(Arc<dyn PreparedDecoder>);

impl PreparedDecoder for UntrustedPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        plan_decode_untrusted(request, |request| {
            Arc::clone(&self.0).plan_decode(request, options)
        })
    }

    fn exists(&self) -> Option<bool> {
        self.0.exists()
    }

    fn size_held(&self) -> usize {
        self.0.size_held()
    }

    fn needs_external_io(&self) -> bool {
        self.0.needs_external_io()
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        self.0.local_subchunk_grids()
    }
}

type ArrayRepresentations = Vec<(ChunkShape, DataType)>;
type BytesRepresentations = Vec<BytesRepresentation>;

fn cumulative_boundaries(edge_lengths: &[NonZeroU64]) -> Vec<u64> {
    let mut offset = 0;
    let mut boundaries = Vec::with_capacity(edge_lengths.len() + 1);
    boundaries.push(offset);
    for edge_length in edge_lengths {
        offset += edge_length.get();
        boundaries.push(offset);
    }
    boundaries
}

fn validate_subchunk_grid_refines_chunk_grid(
    chunk_grid: &ChunkGrid,
    subchunk_grid: &ChunkGrid,
) -> Result<(), ChunkGridCreateError> {
    if chunk_grid.dimensionality() != subchunk_grid.dimensionality() {
        return Err(ChunkGridCreateError::new(format!(
            "subchunk grid dimensionality {} does not match chunk grid dimensionality {}",
            subchunk_grid.dimensionality(),
            chunk_grid.dimensionality()
        )));
    }

    for dim in 0..chunk_grid.dimensionality() {
        let chunk_boundaries = cumulative_boundaries(&chunk_grid.chunk_edge_lengths(dim)?);
        let subchunk_boundaries = cumulative_boundaries(&subchunk_grid.chunk_edge_lengths(dim)?);
        if chunk_boundaries.last() != subchunk_boundaries.last() {
            return Err(ChunkGridCreateError::Other(format!(
                "subchunk grid edge lengths in dimension {dim} do not sum to chunk grid edge lengths"
            )));
        }
        if !chunk_boundaries
            .iter()
            .all(|boundary| subchunk_boundaries.binary_search(boundary).is_ok())
        {
            return Err(ChunkGridCreateError::Other(format!(
                "subchunk grid boundaries in dimension {dim} do not align with chunk grid boundaries"
            )));
        }
    }

    Ok(())
}

/// A codec chain is a sequence of array to array, a bytes to bytes, and a sequence of array to bytes codecs.
///
/// A codec chain partial decoder may insert a cache.
/// For example, the output of the `blosc`/`gzip` codecs should be cached since they read and decode an entire chunk.
/// If decoding (i.e. going backwards through a codec chain), then a cache may be inserted
///    - following the last codec with `partial_decode` false, otherwise
///    - preceding the first codec with `partial_decode` true and `partial_read` false.
#[derive(Debug, Clone)]
pub struct CodecChain {
    array_to_array: Vec<UnboundArrayToArrayCodec>,
    array_to_bytes: UnboundArrayToBytesCodec,
    bytes_to_bytes: Vec<BytesToBytesCodec>,
}

/// A codec chain bound to an array data type and fill value.
#[derive(Debug, Clone)]
pub struct CodecChainBound {
    array_to_array: Vec<ArrayToArrayCodec>,
    array_to_bytes: ArrayToBytesCodec,
    bytes_to_bytes: Vec<BytesToBytesCodec>,
    // The unbound array codecs report the partial decoder capability.
    array_to_array_unbound: Vec<UnboundArrayToArrayCodec>,
    array_to_bytes_unbound: UnboundArrayToBytesCodec,
}

impl CodecChain {
    /// Bind this codec chain to a decoded data type, fill value, and codec-specific options.
    ///
    /// Each codec in the chain may read its own options type from `codec_specific_options`.
    /// A `fill_value` of [`None`] means the fill value is undefined (see [`UnboundArrayToBytesCodecTraits::with_context`]).
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if any codec cannot be bound to the derived context.
    pub fn with_context(
        &self,
        mut data_type: DataType,
        mut fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<CodecChainBound>, CodecCreateError> {
        let mut array_to_array = Vec::with_capacity(self.array_to_array.len());
        for codec in &self.array_to_array {
            let bound = codec.with_context(
                data_type.clone(),
                fill_value.clone(),
                codec_specific_options,
            )?;
            data_type = bound.encoded_data_type().clone();
            fill_value = bound.encoded_fill_value().cloned();
            array_to_array.push(bound);
        }
        let array_to_bytes =
            self.array_to_bytes
                .with_context(data_type, fill_value, codec_specific_options)?;
        let mut bytes_to_bytes = Vec::with_capacity(self.bytes_to_bytes.len());
        for codec in &self.bytes_to_bytes {
            bytes_to_bytes.push(
                codec
                    .clone()
                    .with_codec_specific_options(codec_specific_options)?,
            );
        }

        Ok(Arc::new(CodecChainBound {
            array_to_array,
            array_to_bytes,
            bytes_to_bytes,
            array_to_array_unbound: self.array_to_array.clone(),
            array_to_bytes_unbound: self.array_to_bytes.clone(),
        }))
    }

    /// Create a new codec chain.
    #[must_use]
    pub fn new(
        array_to_array: Vec<UnboundArrayToArrayCodec>,
        array_to_bytes: UnboundArrayToBytesCodec,
        bytes_to_bytes: Vec<BytesToBytesCodec>,
    ) -> Self {
        Self {
            array_to_array,
            array_to_bytes,
            bytes_to_bytes,
        }
    }

    /// Create a new codec chain from a list of metadata.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if:
    ///  - a codec could not be created,
    ///  - no array to bytes codec is supplied, or
    ///  - more than one array to bytes codec is supplied.
    pub fn from_metadata(metadatas: &[MetadataV3]) -> Result<Self, CodecCreateError> {
        let mut array_to_array: Vec<UnboundArrayToArrayCodec> = vec![];
        let mut array_to_bytes: Option<UnboundArrayToBytesCodec> = None;
        let mut bytes_to_bytes: Vec<BytesToBytesCodec> = vec![];
        for metadata in metadatas {
            let codec = match Codec::from_metadata(metadata) {
                Ok(codec) => Ok(codec),
                Err(err) => {
                    if metadata.must_understand() {
                        Err(err)
                    } else {
                        continue;
                    }
                }
            }?;

            match codec {
                Codec::ArrayToArray(codec) => {
                    array_to_array.push(codec);
                }
                Codec::ArrayToBytes(codec) => {
                    if array_to_bytes.is_none() {
                        array_to_bytes = Some(codec);
                    } else {
                        return Err(CodecCreateError::from("multiple array to bytes codecs"));
                    }
                }
                Codec::BytesToBytes(codec) => {
                    bytes_to_bytes.push(codec);
                }
            }
        }

        array_to_bytes.map_or_else(
            || Err(CodecCreateError::from("missing array to bytes codec")),
            |array_to_bytes| Ok(Self::new(array_to_array, array_to_bytes, bytes_to_bytes)),
        )
    }

    /// Create Zarr V3 metadata for the codec chain.
    ///
    /// Omits codecs that return `Ok(None)` for their configuration.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if a configuration cannot be created or has no corresponding Zarr V3 codec name.
    pub fn try_metadata(
        &self,
        options: &CodecMetadataOptions,
    ) -> Result<Vec<MetadataV3>, CodecCreateError> {
        let mut metadatas =
            Vec::with_capacity(self.array_to_array.len() + 1 + self.bytes_to_bytes.len());
        let codecs = itertools::chain!(
            self.array_to_array
                .iter()
                .map(|codec| codec.as_ref() as &dyn CodecTraits),
            std::iter::once(self.array_to_bytes.as_ref() as &dyn CodecTraits),
            self.bytes_to_bytes
                .iter()
                .map(|codec| codec.as_ref() as &dyn CodecTraits),
        );
        for codec in codecs {
            if let Some(configuration) = codec.configuration_v3(options)? {
                let name = codec
                    .name(ZarrVersion::V3)
                    .ok_or_else(|| CodecCreateError::other("codec has no Zarr V3 name"))?
                    .into_owned();
                metadatas.push(MetadataV3::new_with_configuration(name, configuration));
            }
        }
        Ok(metadatas)
    }

    /// Get the array to array codecs
    #[must_use]
    pub fn array_to_array_codecs(&self) -> &[UnboundArrayToArrayCodec] {
        &self.array_to_array
    }

    /// Get the array to bytes codec
    #[must_use]
    pub fn array_to_bytes_codec(&self) -> &UnboundArrayToBytesCodec {
        &self.array_to_bytes
    }

    /// Get the bytes to bytes codecs
    #[must_use]
    pub fn bytes_to_bytes_codecs(&self) -> &[BytesToBytesCodec] {
        &self.bytes_to_bytes
    }
}

struct PartialDecoderCachePlan {
    cache_index: Option<usize>,
    /// Populate a temporary validating bytes cache before `array_to_bytes` when an array cache sits above an unvalidated bytes-to-bytes codec.
    validate_bytes_before_array_cache: bool,
    decodes_whole_chunk_reads: bool,
    /// The options that populate bytes caches.
    bytes_cache_options: CodecOptions,
}

impl CodecChainBound {
    /// Return the index of the codec whose input a partial decoder caches, counting from the last bytes to bytes codec.
    fn cache_index(&self, options: &CodecOptions) -> Option<usize> {
        let capabilities = itertools::chain!(
            self.bytes_to_bytes
                .iter()
                .rev()
                .map(|codec| codec.partial_decoder_capability(options)),
            std::iter::once(
                self.array_to_bytes_unbound
                    .partial_decoder_capability(options)
            ),
            self.array_to_array_unbound
                .iter()
                .rev()
                .map(|codec| codec.partial_decoder_capability(options)),
        );
        let mut cache_index_must = None;
        let mut cache_index_should = None;
        for (codec_index, capability) in capabilities.enumerate() {
            if !capability.partial_read {
                cache_index_should = Some(codec_index);
            }
            if !capability.partial_decode {
                cache_index_must = Some(codec_index + 1);
            }
        }
        // `None` orders before `Some`
        cache_index_must.max(cache_index_should)
    }

    /// Return whether any bytes-to-bytes codec changes partial decoder capability under the `always` options, which validate checksums.
    fn has_unvalidated_bytes_to_bytes_codec(
        &self,
        options: &CodecOptions,
        always: &CodecOptions,
    ) -> bool {
        self.bytes_to_bytes.iter().any(|codec| {
            codec.partial_decoder_capability(options) != codec.partial_decoder_capability(always)
        })
    }

    /// Return the cache plan of a partial decoder, and whether it decodes whole chunk reads with [`WholeChunkPartialDecoder`].
    ///
    /// With [`ValidateChecksums::WholeChunks`], a checksum codec partially decodes unless another codec forces a cache.
    /// If one does, the cache reads the whole chunk anyway, so it is placed as with [`ValidateChecksums::Always`] to validate it.
    /// When an array cache is placed above an unvalidated bytes-to-bytes codec, a temporary validating bytes cache runs before `array_to_bytes` so partial-range array codecs still trigger checksum validation.
    /// Otherwise, whole chunk reads are decoded without partial decoders to validate them.
    /// With [`ValidateChecksums::Never`], a decoder with an unvalidated checksum codec is also wrapped in [`WholeChunkPartialDecoder`] so later whole-chunk reads with stricter options still validate.
    fn partial_decoder_cache(&self, options: &CodecOptions) -> PartialDecoderCachePlan {
        let cache_index = self.cache_index(options);
        let mut plan = PartialDecoderCachePlan {
            cache_index,
            validate_bytes_before_array_cache: false,
            decodes_whole_chunk_reads: false,
            bytes_cache_options: *options,
        };
        let validate_checksums = options.validate_checksums();
        if validate_checksums == ValidateChecksums::Always {
            return plan;
        }
        let always = options.with_validate_checksums(ValidateChecksums::Always);
        let validated_cache_index = self.cache_index(&always);
        let wraps = validated_cache_index != cache_index
            || self.has_unvalidated_bytes_to_bytes_codec(options, &always);
        if validate_checksums == ValidateChecksums::Never {
            plan.decodes_whole_chunk_reads = wraps;
            return plan;
        }
        // `WholeChunks`: a bytes cache reads the whole chunk, so it validates it.
        plan.bytes_cache_options = always;
        if cache_index.is_some() {
            plan.cache_index = validated_cache_index;
            plan.validate_bytes_before_array_cache = validated_cache_index
                .is_some_and(|index| index > self.bytes_to_bytes.len())
                && self.has_unvalidated_bytes_to_bytes_codec(options, &always);
        } else {
            plan.decodes_whole_chunk_reads = wraps;
        }
        plan
    }

    /// Plan decoding `request` with the array-to-bytes codec, withholding a target from it if it is
    /// not trusted to initialise targets.
    fn plan_array_to_bytes<'a>(
        &self,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        match self.array_to_bytes.clone().try_into_direct_decoder() {
            Ok(decoder) => decoder.plan_decode(source, shape, request, options),
            Err(codec) => plan_decode_untrusted(request, |request| {
                codec.plan_decode(source, shape, request, options)
            }),
        }
    }

    /// Prepare the array-to-bytes codec, wrapping its prepared decoder if it is not trusted to
    /// initialise targets.
    fn prepare_array_to_bytes(
        &self,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        match self.array_to_bytes.clone().try_into_direct_decoder() {
            Ok(decoder) => decoder.prepare_decode(source, shape, options),
            Err(codec) => {
                let prepare = codec.prepare_decode(source, shape, options)?;
                Ok(prepare.map_prepared(|prepared| Arc::new(UntrustedPreparedDecoder(prepared))))
            }
        }
    }

    fn get_array_representations(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<ArrayRepresentations, CodecError> {
        let mut array_representations = Vec::with_capacity(self.array_to_array.len() + 1);
        array_representations.push((shape.to_vec(), self.data_type().clone()));
        for codec in &self.array_to_array {
            let (shape, _data_type) = array_representations.last().unwrap();
            array_representations.push((
                codec.encoded_shape(shape)?,
                codec.encoded_data_type().clone(),
            ));
        }
        Ok(array_representations)
    }

    fn get_bytes_representations(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentations, CodecError> {
        let mut bytes_representations = Vec::with_capacity(self.bytes_to_bytes.len() + 1);
        bytes_representations.push(self.array_to_bytes.encoded_representation(shape)?);
        for codec in &self.bytes_to_bytes {
            bytes_representations
                .push(codec.encoded_representation(bytes_representations.last().unwrap()));
        }
        Ok(bytes_representations)
    }

    /// Decode `bytes` through the bytes-to-bytes `codecs` (indices, innermost last) given their
    /// decoded byte representations.
    fn decode_bytes_to_bytes<'a>(
        &self,
        mut bytes: CowBytes<'a>,
        representations: &[BytesRepresentation],
        codecs: std::ops::Range<usize>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        for (codec, representation) in std::iter::zip(
            self.bytes_to_bytes[codecs.clone()].iter().rev(),
            representations[codecs].iter().rev(),
        ) {
            bytes = codec.decode(bytes, representation, options, resources)?;
        }
        Ok(bytes)
    }

    /// Decode through the byte codecs and the array-to-bytes codec.
    fn decode_to_array<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let bytes = if self.bytes_to_bytes.is_empty() {
            // The array-to-bytes codec can reject the shape even with no following byte codecs.
            self.array_to_bytes.encoded_representation(shape)?;
            bytes
        } else {
            let bytes_representations = self.get_bytes_representations(shape)?;
            self.decode_bytes_to_bytes(
                bytes,
                &bytes_representations,
                0..self.bytes_to_bytes.len(),
                options,
                resources,
            )?
        };
        self.array_to_bytes.decode(bytes, shape, options, resources)
    }

    /// Decode `bytes` from the encoded representation of the chain to the decoded representation of array-to-array codec `index` (or of the array-to-bytes codec, if `index` is the number of array-to-array codecs).
    fn decode_from<'a>(
        &self,
        index: usize,
        array_representations: &ArrayRepresentations,
        bytes: CowBytes<'a>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let decoded_representation = array_representations.get(index).ok_or_else(|| {
            CodecError::Other("codec chain is missing a decoded representation".to_string())
        })?;
        let (a2b_shape, _) = array_representations
            .last()
            .unwrap_or(decoded_representation);
        let mut bytes = self.decode_to_array(bytes, a2b_shape, options, resources)?;

        // array->array
        for (codec, (shape, _data_type)) in std::iter::zip(
            self.array_to_array.iter().skip(index).rev(),
            array_representations.iter().skip(index).rev().skip(1),
        ) {
            bytes = codec.decode(bytes, shape, options, resources)?;
        }

        let (shape, data_type) = decoded_representation;
        bytes.validate(checked_shape_num_elements(shape)?, data_type)?;

        Ok(bytes)
    }

    /// Decode into `target`, which has the decoded shape of array-to-array codec `index`.
    ///
    /// Each codec that can express its decode as a transform of the target remaps it to its encoded shape, so the inner codecs place elements directly.
    /// The first codec that cannot decodes into the target itself, from the output of the codecs inside it.
    fn decode_into_array_to_array(
        &self,
        index: usize,
        array_representations: &ArrayRepresentations,
        input: BytesDecodeInput<'_>,
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        let (decoded_shape, _data_type) = &array_representations[index];
        let Some(codec) = self.array_to_array.get(index) else {
            return self.decode_into_array_to_bytes(
                input,
                decoded_shape,
                target,
                options,
                resources,
            );
        };
        let decoder = codec.as_direct_decoder();
        if let Some(decoder) = decoder
            && let Some(mut encoded_target) = decoder.encoded_target(decoded_shape, target)
        {
            return self.decode_into_array_to_array(
                index + 1,
                array_representations,
                input,
                &mut encoded_target,
                options,
                resources,
            );
        }
        let bytes = self.decode_from(
            index + 1,
            array_representations,
            input.into_bytes(options, resources)?,
            options,
            resources,
        )?;
        if let Some(decoder) = decoder {
            decoder.decode_into_direct(bytes, decoded_shape, target, options, resources)
        } else {
            crate::codec_traits::array_to_array::decode_and_copy(
                codec.as_ref(),
                bytes,
                decoded_shape,
                target,
                options,
                resources,
            )
        }
    }

    /// Decode into `target` through the bytes-to-bytes and array-to-bytes codecs, where `shape` is the decoded shape of the array-to-bytes codec.
    fn decode_into_array_to_bytes(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        // Receivers resolve a deferred input with the ordinary decode if they cannot place it directly
        // (e.g. into a strided or optional target), so always defer and let them place their own output.
        let input = if let Some(last) = self.bytes_to_bytes.first() {
            let representations = self.get_bytes_representations(shape)?;
            let bytes = self.decode_bytes_to_bytes(
                input.into_bytes(options, resources)?,
                &representations,
                1..self.bytes_to_bytes.len(),
                options,
                resources,
            )?;
            // Leave placement of the final decode to the array-to-bytes receiver.
            BytesDecodeInput::Deferred(BytesDecodeSource::new(
                last.as_ref(),
                bytes,
                representations[0],
            ))
        } else {
            // Transparent nested chains must not materialise a deferred input.
            input
        };
        self.array_to_bytes
            .decode_into(input, shape, target, options, resources)
    }

    fn get_representations(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<(ArrayRepresentations, BytesRepresentations), CodecError> {
        let array_representations = self.get_array_representations(shape)?;
        let bytes_representations =
            self.get_bytes_representations(&array_representations.last().unwrap().0)?;
        Ok((array_representations, bytes_representations))
    }

    /// Get the array to array codecs
    #[must_use]
    pub fn array_to_array_codecs(&self) -> &[ArrayToArrayCodec] {
        &self.array_to_array
    }

    /// Get the array to bytes codec
    #[must_use]
    pub fn array_to_bytes_codec(&self) -> &ArrayToBytesCodec {
        &self.array_to_bytes
    }

    /// Get the bytes to bytes codecs
    #[must_use]
    pub fn bytes_to_bytes_codecs(&self) -> &[BytesToBytesCodec] {
        &self.bytes_to_bytes
    }
}

impl zarrs_plugin::ExtensionName for CodecChain {
    fn name(&self, _version: zarrs_plugin::ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        // CodecChain is an internal type and does not have a serialization name
        None
    }
}

impl CodecTraits for CodecChain {
    /// Returns `Ok(None)` since a codec chain does not have standard codec metadata.
    ///
    /// [`CodecChain::try_metadata`] serializes the codecs in the chain individually.
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(None)
    }

    fn partial_decoder_capability(&self, options: &CodecOptions) -> PartialDecoderCapability {
        // All codecs in the chain must support partial decoding capabilities
        itertools::chain!(
            self.array_to_array
                .iter()
                .map(|codec| codec.partial_decoder_capability(options)),
            std::iter::once(&self.array_to_bytes)
                .map(|codec| codec.partial_decoder_capability(options)),
            self.bytes_to_bytes
                .iter()
                .map(|codec| codec.partial_decoder_capability(options))
        )
        .fold(
            PartialDecoderCapability {
                partial_read: true,
                partial_decode: true,
            },
            |acc, capability| PartialDecoderCapability {
                partial_read: acc.partial_read && capability.partial_read,
                partial_decode: acc.partial_decode && capability.partial_decode,
            },
        )
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        // All codecs in the chain must support partial encoding capabilities
        itertools::chain!(
            self.array_to_array
                .iter()
                .map(|codec| codec.partial_encoder_capability()),
            std::iter::once(&self.array_to_bytes).map(|codec| codec.partial_encoder_capability()),
            self.bytes_to_bytes
                .iter()
                .map(|codec| codec.partial_encoder_capability())
        )
        .fold(
            PartialEncoderCapability {
                partial_encode: true,
            },
            |acc, capability| PartialEncoderCapability {
                partial_encode: acc.partial_encode && capability.partial_encode,
            },
        )
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl UnboundArrayToBytesCodecTraits for CodecChain {
    fn into_dyn(self: Arc<Self>) -> UnboundArrayToBytesCodec {
        self as UnboundArrayToBytesCodec
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<ArrayToBytesCodec, CodecCreateError> {
        Ok(CodecChain::with_context(
            self,
            data_type,
            fill_value,
            codec_specific_options,
        )?)
    }
}

impl ArrayToBytesCodecSubchunkingTraits for CodecChainBound {
    fn decoded_subchunk_grids(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<Vec<ChunkGridDecoded>, ChunkGridCreateError> {
        let Some(subchunking) = self.array_to_bytes.as_subchunking() else {
            return Ok(Vec::new());
        };
        let mut chunk_grids = Vec::with_capacity(self.array_to_array.len() + 1);
        let mut mapped_chunk_grid: ChunkGridDecoded = decoded_chunk_grid.into();
        chunk_grids.push(mapped_chunk_grid.clone());
        for codec in &self.array_to_array {
            let decoded_grid_is_global = matches!(mapped_chunk_grid, ChunkGridDecoded::Array(_));
            let encoded_chunk_grid = codec.encoded_chunk_grid((&mapped_chunk_grid).into())?;
            if matches!(encoded_chunk_grid, ChunkGridEncoded::Array(_)) && !decoded_grid_is_global {
                return Err(ChunkGridCreateError::new(
                    "a codec mapped a chunk-local grid to a global chunk grid",
                ));
            }
            mapped_chunk_grid = encoded_chunk_grid;
            chunk_grids.push(mapped_chunk_grid.clone());
        }

        let encoded_subchunk_grids =
            subchunking.decoded_subchunk_grids((&mapped_chunk_grid).into())?;
        let mut decoded_subchunk_grids = Vec::with_capacity(encoded_subchunk_grids.len());

        for mut subchunk_grid in encoded_subchunk_grids {
            if matches!(subchunk_grid, ChunkGridDecoded::Array(_))
                && !matches!(mapped_chunk_grid, ChunkGridDecoded::Array(_))
            {
                return Err(ChunkGridCreateError::new(
                    "a codec returned a global subchunk grid for a non-global chunk grid",
                ));
            }

            for (codec, decoded_chunk_grid) in self
                .array_to_array
                .iter()
                .rev()
                .zip(chunk_grids.iter().rev().skip(1))
            {
                subchunk_grid = codec
                    .decoded_subchunk_grid(decoded_chunk_grid.into(), (&subchunk_grid).into())?;
            }
            decoded_subchunk_grids.push(subchunk_grid);
        }

        if let ChunkGridDecodedRef::Array(decoded_chunk_grid) = decoded_chunk_grid {
            let mut parent_grid = decoded_chunk_grid;
            for subchunk_grid in &decoded_subchunk_grids {
                if let ChunkGridDecoded::Array(subchunk_grid) = subchunk_grid {
                    validate_subchunk_grid_refines_chunk_grid(parent_grid, subchunk_grid)?;
                    parent_grid = subchunk_grid;
                }
            }
        }

        Ok(decoded_subchunk_grids)
    }

    fn subchunk_codecs(&self) -> Vec<ArrayToBytesCodec> {
        self.array_to_bytes
            .as_subchunking()
            .map_or_else(Vec::new, |codec| codec.subchunk_codecs())
    }
}

#[ambisync::paired(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl ArrayToBytesCodecTraits for CodecChainBound {
    fn into_dyn(self: Arc<Self>) -> ArrayToBytesCodec {
        self
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let mut bytes_representation = if self.array_to_array.is_empty() {
            self.array_to_bytes.encoded_representation(shape)?
        } else {
            let array_representations = self.get_array_representations(shape)?;
            self.array_to_bytes
                .encoded_representation(&array_representations.last().unwrap().0)?
        };
        for codec in &self.bytes_to_bytes {
            bytes_representation = codec.encoded_representation(&bytes_representation);
        }
        Ok(bytes_representation)
    }

    fn encode<'a>(
        &self,
        mut bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        bytes.validate(checked_shape_num_elements(shape)?, self.data_type())?;

        let shape = if self.array_to_array.is_empty() {
            std::borrow::Cow::Borrowed(shape)
        } else {
            let mut encoded_shape = shape.to_vec();
            for codec in &self.array_to_array {
                bytes = codec.encode(bytes, &encoded_shape, options, resources)?;
                encoded_shape = codec.encoded_shape(&encoded_shape)?;
            }
            std::borrow::Cow::Owned(encoded_shape)
        };

        // array->bytes
        let mut bytes = self
            .array_to_bytes
            .encode(bytes, &shape, options, resources)?;

        // bytes->bytes
        for codec in &self.bytes_to_bytes {
            bytes = codec.encode(bytes, options, resources)?;
        }

        Ok(bytes)
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        if self.array_to_array.is_empty() {
            let bytes = self.decode_to_array(bytes, shape, options, resources)?;
            bytes.validate(checked_shape_num_elements(shape)?, self.data_type())?;
            return Ok(bytes);
        }
        let array_representations = self.get_array_representations(shape)?;
        self.decode_from(0, &array_representations, bytes, options, resources)
    }

    fn compact<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        let (array_representations, bytes_representations) = self.get_representations(shape)?;

        // Decode through bytes_to_bytes codecs (in reverse) to get to array_to_bytes level
        let bytes = self.decode_bytes_to_bytes(
            bytes,
            &bytes_representations,
            0..self.bytes_to_bytes.len(),
            options,
            resources,
        )?;

        // Compact at the array_to_bytes level (e.g., ShardingCodec compact)
        let compacted = self.array_to_bytes.compact(
            bytes,
            &array_representations.last().unwrap().0,
            options,
            resources,
        )?;

        // If compaction occurred, re-encode through bytes_to_bytes codecs
        if let Some(mut compacted_bytes) = compacted {
            let mut bytes_representation = *bytes_representations.first().unwrap();
            for codec in &self.bytes_to_bytes {
                compacted_bytes = codec.encode(compacted_bytes, options, resources)?;
                bytes_representation = codec.encoded_representation(&bytes_representation);
            }
            Ok(Some(compacted_bytes))
        } else {
            Ok(None)
        }
    }

    fn as_direct_decoder(&self) -> Option<&dyn crate::ArrayToBytesCodecDirectDecodeTraits> {
        Some(self)
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        self.array_to_bytes.as_subchunking().map(|_| self as _)
    }

    fn plan_decode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            self.plan_array_to_bytes(source, shape, request, options)
        } else {
            crate::plan::plan_decode_whole(self, source, shape, request, options)
        }
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            self.prepare_array_to_bytes(source, shape, options)
        } else {
            crate::plan::prepare_decode_default(self, source, shape, options)
        }
    }

    async fn async_partial_decoder(
        self: Arc<Self>,
        mut input_handle: AsyncBytesPartialDecoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialDecoder, CodecError> {
        let (array_representations, bytes_representations) = self.get_representations(shape)?;
        let PartialDecoderCachePlan {
            cache_index,
            validate_bytes_before_array_cache,
            decodes_whole_chunk_reads,
            bytes_cache_options,
        } = self.partial_decoder_cache(options);
        let whole_chunk_input_handle = decodes_whole_chunk_reads.then(|| input_handle.clone());
        let mut codec_index = 0;
        for (codec, bytes_representation) in std::iter::zip(
            self.bytes_to_bytes.iter().rev(),
            bytes_representations.iter().rev().skip(1),
        ) {
            if Some(codec_index) == cache_index {
                input_handle = Arc::new(
                    BytesPartialDecoderCache::async_new(
                        &*input_handle,
                        &bytes_cache_options,
                        resources,
                    )
                    .await?,
                );
            }
            codec_index += 1;
            input_handle = codec
                .clone()
                .async_partial_decoder(input_handle, bytes_representation, options, resources)
                .await?;
        }

        if Some(codec_index) == cache_index || validate_bytes_before_array_cache {
            input_handle = Arc::new(
                BytesPartialDecoderCache::async_new(
                    &*input_handle,
                    &bytes_cache_options,
                    resources,
                )
                .await?,
            );
        }

        let mut input_handle = {
            let (shape, _data_type) = array_representations.last().unwrap();
            codec_index += 1;
            self.array_to_bytes
                .clone()
                .async_partial_decoder(input_handle, shape, options, resources)
                .await?
        };

        for (codec, representations) in std::iter::zip(
            self.array_to_array.iter().rev(),
            array_representations.windows(2).rev(),
        ) {
            let [(shape, _), (encoded_shape, encoded_data_type)] = representations else {
                unreachable!()
            };
            if Some(codec_index) == cache_index {
                // The cache wraps the input handle, which decodes to this codec's encoded representation
                input_handle = Arc::new(
                    ArrayPartialDecoderCache::async_new(
                        &*input_handle,
                        encoded_shape.clone(),
                        encoded_data_type.clone(),
                        options,
                        resources,
                    )
                    .await?,
                );
            }
            codec_index += 1;
            input_handle = codec
                .clone()
                .async_partial_decoder(input_handle, shape, options, resources)
                .await?;
        }

        if Some(codec_index) == cache_index {
            let (shape, data_type) = array_representations.first().unwrap();
            input_handle = Arc::new(
                ArrayPartialDecoderCache::async_new(
                    &*input_handle,
                    shape.clone(),
                    data_type.clone(),
                    options,
                    resources,
                )
                .await?,
            );
        }

        if let Some(whole_chunk_input_handle) = whole_chunk_input_handle {
            input_handle = Arc::new(WholeChunkPartialDecoder::new(
                whole_chunk_input_handle,
                input_handle,
                self,
                shape.to_vec(),
            ));
        }

        Ok(input_handle)
    }

    async fn async_partial_encoder(
        self: Arc<Self>,
        mut input_output_handle: AsyncBytesPartialEncoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialEncoder, CodecError> {
        let (array_representations, bytes_representations) = self.get_representations(shape)?;

        for (codec, bytes_representation) in std::iter::zip(
            self.bytes_to_bytes.iter().rev(),
            bytes_representations.iter().rev().skip(1),
        ) {
            input_output_handle = codec
                .clone()
                .async_partial_encoder(
                    input_output_handle,
                    bytes_representation,
                    options,
                    resources,
                )
                .await?;
        }

        let mut input_output_handle = self
            .array_to_bytes
            .clone()
            .async_partial_encoder(
                input_output_handle,
                &array_representations.last().unwrap().0,
                options,
                resources,
            )
            .await?;

        for (codec, (shape, _data_type)) in std::iter::zip(
            self.array_to_array.iter().rev(),
            array_representations.iter().rev().skip(1),
        ) {
            input_output_handle = codec
                .clone()
                .async_partial_encoder(input_output_handle, shape, options, resources)
                .await?;
        }

        Ok(input_output_handle)
    }
}

// SAFETY: the chain uses the returned direct decoder for each target transform and write, or copies the complete decoded value.
unsafe impl crate::ArrayToBytesCodecDirectDecodeTraits for CodecChainBound {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        if self.array_to_array.is_empty() {
            let shape_u64 = bytemuck::must_cast_slice(shape);
            if output_target.shape() != shape_u64
                && let Some(mut target) = output_target.reshaped(shape_u64)
            {
                return self.decode_into_array_to_bytes(
                    input,
                    shape,
                    &mut target,
                    options,
                    resources,
                );
            }
            return self.decode_into_array_to_bytes(
                input,
                shape,
                output_target,
                options,
                resources,
            );
        }
        let array_representations = self.get_array_representations(shape)?;
        let shape_u64 = bytemuck::must_cast_slice(shape);
        if output_target.shape() == shape_u64 {
            return self.decode_into_array_to_array(
                0,
                &array_representations,
                input,
                output_target,
                options,
                resources,
            );
        }
        // The target has a different shape with the same elements, so express it in the decoded shape
        let Some(mut target) = output_target.reshaped(shape_u64) else {
            let bytes = self.decode_from(
                0,
                &array_representations,
                input.into_bytes(options, resources)?,
                options,
                resources,
            )?;
            return decode_into_array_bytes_target(self.data_type(), &bytes, output_target);
        };
        self.decode_into_array_to_array(
            0,
            &array_representations,
            input,
            &mut target,
            options,
            resources,
        )
    }
}

impl ArrayCodecTraits for CodecChainBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        self.array_to_array.first().map_or_else(
            || self.array_to_bytes.data_type(),
            |codec| codec.data_type(),
        )
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.array_to_array.first().map_or_else(
            || self.array_to_bytes.fill_value(),
            |codec| codec.fill_value(),
        )
    }

    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        let mut concurrency_min = usize::MAX;
        let mut concurrency_max = 0;

        let array_representations = if self.array_to_array.is_empty() {
            Vec::new()
        } else {
            self.get_array_representations(shape)?
        };
        let a2b_shape = array_representations
            .last()
            .map_or(shape, |(shape, _)| shape.as_slice());

        // bytes->bytes
        if self.bytes_to_bytes.is_empty() {
            self.array_to_bytes.encoded_representation(a2b_shape)?;
        } else {
            let bytes_representations = self.get_bytes_representations(a2b_shape)?;
            for (codec, bytes_representation) in std::iter::zip(
                self.bytes_to_bytes.iter().rev(),
                bytes_representations.iter().rev().skip(1),
            ) {
                let recommended_concurrency =
                    codec.recommended_concurrency(bytes_representation)?;
                concurrency_min = std::cmp::min(concurrency_min, recommended_concurrency.min());
                concurrency_max = std::cmp::max(concurrency_max, recommended_concurrency.max());
            }
        }

        let recommended_concurrency = self.array_to_bytes.recommended_concurrency(a2b_shape)?;
        concurrency_min = std::cmp::min(concurrency_min, recommended_concurrency.min());
        concurrency_max = std::cmp::max(concurrency_max, recommended_concurrency.max());

        // array->array
        for (codec, (shape, _data_type)) in std::iter::zip(
            self.array_to_array.iter().rev(),
            array_representations.iter().rev().skip(1),
        ) {
            let recommended_concurrency = codec.recommended_concurrency(shape)?;
            concurrency_min = std::cmp::min(concurrency_min, recommended_concurrency.min());
            concurrency_max = std::cmp::max(concurrency_max, recommended_concurrency.max());
        }

        let recommended_concurrency = RecommendedConcurrency::new(
            std::cmp::min(concurrency_min, concurrency_max)..concurrency_max,
        );

        Ok(recommended_concurrency)
    }
}

fn checked_shape_num_elements(shape: &[NonZeroU64]) -> Result<u64, CodecError> {
    shape
        .iter()
        .try_fold(1u64, |acc, v| acc.checked_mul(v.get()))
        .ok_or_else(|| CodecError::Other("chunk element count overflows u64".to_string()))
}
