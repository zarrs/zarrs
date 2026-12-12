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

/// How a read traverses each bytes-to-bytes codec of a [`CodecChainBound`], innermost first.
type SourceSteps = smallvec::SmallVec<[SourceStep; 2]>;

/// Result of folding the outer bytes-to-bytes codecs of a [`CodecChainBound`].
enum FoldedB2B<'a> {
    /// All bytes-to-bytes codecs folded directly into the returned source without reading it.
    Direct(ByteSource<'a>),
    /// Must read `source` whole and fold codecs `0..=from_idx` with their `steps`.
    ReadAndFold {
        source: ByteSource<'a>,
        bytes_representations: BytesRepresentations,
        steps: SourceSteps,
        from_idx: usize,
    },
}

/// Deferred post-decode step collected while mapping a [`DecodeRequest`] inward through
/// array-to-array codecs.
enum A2APostStep<'a> {
    Subarray {
        codec: ArrayToArrayCodec,
        decoded_shape: ChunkShape,
        target: TaskTarget<'a>,
    },
    Mapped {
        decode: MappedDecodeFn<'a>,
    },
    Whole {
        from_idx: usize,
        array_to_array: Vec<ArrayToArrayCodec>,
        array_representations: ArrayRepresentations,
        request: DecodeRequest<'a>,
    },
    /// Place the decoded value into a target withheld from a codec that is not trusted to
    /// initialise it.
    Place {
        target: TaskTarget<'a>,
    },
}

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

use crate::plan::decode::place_from_decoded;
use crate::plan::{
    ArrayToArrayDecodePlan, ArrayToArrayEncodePlan, ByteSourceKind, ComputeCtx, MappedDecodeFn,
    Outcome, PartialEncodeRequest, PartialEncodeState, PartialEncodeStateTraits, PartialWriteMode,
    PlanIndexer, Reads, TaskTarget, place_fill_value, plan_decode_whole, plan_partial_encode_whole,
};
use crate::stream::BytePayload;
use crate::{
    ArrayToArrayCodecDecodeIntoExt as _, ArrayToBytesCodecDirectDecoder, SourceStep,
    update_array_bytes,
};
use std::borrow::Cow;
use zarrs_byte_range::ByteRange;
use zarrs_chunk_grid::ArraySubset;
type ArrayRepresentations = Vec<(ChunkShape, DataType)>;
type BytesRepresentations = Vec<BytesRepresentation>;

/// A [`PartialEncodeState`] of an array-to-bytes codec that is not trusted to initialise targets.
///
/// Its [`prepared_decoder`](PartialEncodeStateTraits::prepared_decoder) is wrapped in an
/// [`UntrustedPreparedDecoder`].
/// A prepared decoder of a codec chain that strips checksums without validating them.
///
/// Reads that validate checksums are planned from the chunk source with the codec chain instead.
#[derive(Debug)]
struct UnvalidatedPreparedDecoder {
    chain: Arc<CodecChainBound>,
    source: ByteSource<'static>,
    shape: ChunkShape,
    inner: Arc<dyn PreparedDecoder>,
}

impl PreparedDecoder for UnvalidatedPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self
            .chain
            .validates_checksums(options, request.indexer.is_whole(&self.shape))
        {
            Arc::clone(&self.chain).plan_decode(self.source.clone(), &self.shape, request, options)
        } else {
            Arc::clone(&self.inner).plan_decode(request, options)
        }
    }

    fn exists(&self) -> Option<bool> {
        self.inner.exists()
    }

    fn size_held(&self) -> usize {
        self.inner.size_held()
    }

    fn needs_external_io(&self) -> bool {
        self.inner.needs_external_io() || self.source.is_external()
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        self.inner.local_subchunk_grids()
    }
}

#[derive(Debug)]
struct UntrustedEncodeState(PartialEncodeState);

impl PartialEncodeStateTraits for UntrustedEncodeState {
    fn size_held(&self) -> usize {
        self.0.size_held()
    }

    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        Some(Arc::new(UntrustedPreparedDecoder(
            self.0.prepared_decoder()?,
        )))
    }
}

/// Apply collected array-to-array post-decode steps from innermost to outermost.
///
/// If a mapped step defers with [`Outcome::Next`] or [`Outcome::Fork`], the remaining steps run
/// on its eventual value.
fn run_a2a_post_steps<'a>(
    mut post_steps: smallvec::SmallVec<[A2APostStep<'a>; 2]>,
    value: TaskValue<'a>,
    options: &CodecOptions,
    ctx: &ComputeCtx,
) -> Result<Outcome<'a>, CodecError> {
    let mut current: Option<ArrayBytes<'a>> = match value {
        TaskValue::Array(bytes) => Some(bytes),
        TaskValue::None => None,
        value => {
            return Err(CodecError::Other(format!(
                "expected array task value for array-to-array post-decode, got {value:?}"
            )));
        }
    };
    while let Some(step) = post_steps.pop() {
        let Some(mut bytes) = current.take() else {
            return Err(CodecError::Other(
                "an inner array-to-array post-decode step consumed the output target".to_string(),
            ));
        };
        match step {
            A2APostStep::Subarray {
                codec,
                decoded_shape,
                mut target,
            } => {
                if target.as_target().is_some() {
                    target
                        .with_target_mut(|target| {
                            codec.decode_into(
                                bytes,
                                &decoded_shape,
                                target,
                                options,
                                ctx.resources(),
                            )
                        })
                        .transpose()?;
                } else {
                    current =
                        Some(codec.decode(bytes, &decoded_shape, options, ctx.resources())?);
                }
            }
            A2APostStep::Mapped { decode } => match decode.call(bytes, options, ctx)? {
                Outcome::Value(TaskValue::Array(decoded)) => current = Some(decoded),
                Outcome::Value(TaskValue::None) => {}
                outcome @ (Outcome::Next(_) | Outcome::Fork { .. }) => {
                    let options = *options;
                    return outcome.and_then_outcome(
                        move |value, ctx| run_a2a_post_steps(post_steps, value, &options, ctx),
                        ctx,
                    );
                }
                outcome @ (Outcome::Value(_) | Outcome::Write { .. }) => {
                    return Err(CodecError::Other(format!(
                        "mapped array-to-array post-decode returned unexpected outcome: {outcome:?}"
                    )));
                }
            },
            A2APostStep::Place { mut target } => {
                if let Some(res) = target.with_target_mut(|target| {
                    crate::array_bytes::decode_into_array_bytes_target_layout(&bytes, target)
                }) {
                    res?;
                } else {
                    current = Some(bytes);
                }
            }
            A2APostStep::Whole {
                from_idx,
                array_to_array,
                array_representations,
                request,
            } => {
                for idx in (from_idx..array_to_array.len()).rev() {
                    bytes = array_to_array[idx].decode(
                        bytes,
                        &array_representations[idx].0,
                        options,
                        ctx.resources(),
                    )?;
                }
                let (shape_i, data_type_i) = &array_representations[from_idx];
                match place_from_decoded(Cow::Owned(bytes), shape_i, data_type_i, request)? {
                    Outcome::Value(TaskValue::Array(decoded)) => current = Some(decoded),
                    Outcome::Value(TaskValue::None) => {}
                    outcome @ (Outcome::Value(_)
                    | Outcome::Next(_)
                    | Outcome::Fork { .. }
                    | Outcome::Write { .. }) => {
                        return Err(CodecError::Other(format!(
                            "whole-chunk placement returned unexpected outcome: {outcome:?}"
                        )));
                    }
                }
            }
        }
    }
    Ok(Outcome::Value(
        current.map_or(TaskValue::None, TaskValue::Array),
    ))
}

/// Map `request` inward through `array_to_array`, invoke `plan_inner` on the mapped inner request,
/// and fold all post-decode steps into a single [`Task::and_then`].
fn plan_decode_through_a2a<'a>(
    array_to_array: &[ArrayToArrayCodec],
    array_representations: &ArrayRepresentations,
    request: DecodeRequest<'a>,
    options: &CodecOptions,
    plan_inner: impl FnOnce(DecodeRequest<'a>) -> Result<Task<'a>, CodecError>,
) -> Result<Task<'a>, CodecError> {
    let mut cur_request = request;
    let mut post_steps: smallvec::SmallVec<[A2APostStep<'a>; 2]> = smallvec::SmallVec::new();
    for (idx, codec) in array_to_array.iter().enumerate() {
        let shape_i = &array_representations[idx].0;
        // Withhold the target from a codec that is not trusted to initialise it, and place the
        // decoded value into it instead.
        let direct = codec.as_direct_decoder();
        let withheld = direct.is_none() && cur_request.target.as_target().is_some();
        if withheld {
            let target = std::mem::replace(&mut cur_request.target, TaskTarget::Value);
            post_steps.push(A2APostStep::Place { target });
        }
        let planner = if cur_request.target.as_target().is_some() {
            direct.map_or(codec.as_ref(), |decoder| {
                decoder as &dyn crate::ArrayToArrayCodecTraits
            })
        } else {
            codec.as_ref()
        };
        match planner.plan_decode_request(shape_i, cur_request)? {
            ArrayToArrayDecodePlan::PassThrough(next_req) => {
                cur_request = next_req;
            }
            ArrayToArrayDecodePlan::Subarray {
                encoded_indexer,
                decoded_shape,
                target,
            } => {
                post_steps.push(A2APostStep::Subarray {
                    codec: codec.clone(),
                    decoded_shape,
                    target,
                });
                cur_request = DecodeRequest {
                    indexer: encoded_indexer,
                    target: TaskTarget::Value,
                };
            }
            ArrayToArrayDecodePlan::Mapped {
                encoded_indexer,
                decode,
            } => {
                post_steps.push(A2APostStep::Mapped { decode });
                cur_request = DecodeRequest {
                    indexer: encoded_indexer,
                    target: TaskTarget::Value,
                };
            }
            ArrayToArrayDecodePlan::Whole(mut orig_req) => {
                orig_req.indexer.validate(shape_i)?;
                // The whole-chunk step initialises its target itself, so it can take a withheld
                // target without a copy.
                if withheld
                    && orig_req.target.as_target().is_none()
                    && matches!(post_steps.last(), Some(A2APostStep::Place { .. }))
                    && let Some(A2APostStep::Place { target }) = post_steps.pop()
                {
                    orig_req.target = target;
                }
                let inner_shape = &array_representations[array_to_array.len()].0;
                let whole_subset =
                    ArraySubset::new_with_shape(bytemuck::must_cast_slice(inner_shape));
                post_steps.push(A2APostStep::Whole {
                    from_idx: idx,
                    array_to_array: array_to_array.to_vec(),
                    array_representations: array_representations.clone(),
                    request: orig_req,
                });
                cur_request = DecodeRequest {
                    indexer: PlanIndexer::Subset(whole_subset),
                    target: TaskTarget::Value,
                };
                break;
            }
        }
    }
    let inner_task = plan_inner(cur_request)?;
    if post_steps.is_empty() {
        return Ok(inner_task);
    }
    let options = *options;
    Ok(inner_task
        .and_then_outcome(move |value, ctx| run_a2a_post_steps(post_steps, value, &options, ctx)))
}

/// Whether decoding the encoded fill reproduces the outer fill at each stage.
fn a2a_preserves_fill_value(array_to_array: &[ArrayToArrayCodec]) -> bool {
    array_to_array
        .iter()
        .all(|codec| codec.fill_value().is_none() || codec.preserves_fill_value())
}

/// Reusable [`PreparedDecoder`] wrapping an inner prepared decoder with array-to-array codecs.
///
/// The inner decoder is retained for a chunk known to be missing, so that it can still supply
/// chunk-local subchunk grids derived from the chunk shape.
#[derive(Debug)]
struct ArrayToArrayPreparedDecoder {
    array_to_array: Vec<ArrayToArrayCodec>,
    array_representations: ArrayRepresentations,
    inner: Arc<dyn PreparedDecoder>,
    missing: bool,
}

impl ArrayToArrayPreparedDecoder {
    /// Wrap `inner` with `array_to_array`, or return `inner` if there are no array-to-array codecs.
    fn wrap(
        array_to_array: &[ArrayToArrayCodec],
        array_representations: ArrayRepresentations,
        inner: Arc<dyn PreparedDecoder>,
    ) -> Arc<dyn PreparedDecoder> {
        Self::wrap_with_missing(array_to_array, array_representations, inner, false)
    }

    /// Wrap `inner` with `array_to_array`, recording whether the outer chunk is known to be missing.
    /// Wrap `inner` with `array_to_array`, recording whether the outer chunk is known to be missing.
    fn wrap_with_missing(
        array_to_array: &[ArrayToArrayCodec],
        array_representations: ArrayRepresentations,
        inner: Arc<dyn PreparedDecoder>,
        missing: bool,
    ) -> Arc<dyn PreparedDecoder> {
        if array_to_array.is_empty() {
            return inner;
        }
        Arc::new(Self {
            array_to_array: array_to_array.to_vec(),
            array_representations,
            inner,
            missing,
        })
    }
}

impl PreparedDecoder for ArrayToArrayPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self.missing || self.inner.exists() == Some(false) {
            // Place the outer fill value without mapping the request through the codecs.
            let (shape, data_type) = self.array_representations.first().ok_or_else(|| {
                CodecError::Other("array-to-array prepared decoder has no representations".into())
            })?;
            request.indexer.validate(shape)?;
            let fill_value = self
                .array_to_array
                .first()
                .and_then(|codec| codec.fill_value())
                .ok_or(CodecError::UndefinedFillValue)?;
            return Ok(Task::ready(place_fill_value(
                data_type, fill_value, request,
            )?));
        }
        plan_decode_through_a2a(
            &self.array_to_array,
            &self.array_representations,
            request,
            options,
            |inner_req| self.inner.clone().plan_decode(inner_req, options),
        )
    }

    fn exists(&self) -> Option<bool> {
        if self.missing {
            Some(false)
        } else {
            self.inner.exists()
        }
    }

    fn size_held(&self) -> usize {
        self.inner.size_held()
    }

    fn needs_external_io(&self) -> bool {
        !self.missing && self.inner.needs_external_io()
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        let mut grids = self.inner.local_subchunk_grids()?;
        for (codec, (shape, _)) in std::iter::zip(
            self.array_to_array.iter().rev(),
            self.array_representations.iter().rev().skip(1),
        ) {
            grids = codec.decoded_local_subchunk_grids(shape, grids)?;
        }
        Ok(grids)
    }
}

/// Reusable [`PartialEncodeState`] wrapping an inner state with array-to-array codecs so that
/// [`PartialEncodeStateTraits::prepared_decoder`] decodes in the outer array domain.
#[derive(Debug)]
struct ArrayToArrayEncodeState {
    array_to_array: Vec<ArrayToArrayCodec>,
    array_representations: ArrayRepresentations,
    inner: PartialEncodeState,
    /// The prepared decoder over `inner`, built on first use.
    prepared: std::sync::OnceLock<Option<Arc<dyn PreparedDecoder>>>,
}

impl PartialEncodeStateTraits for ArrayToArrayEncodeState {
    fn size_held(&self) -> usize {
        self.inner.size_held()
    }

    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        self.prepared
            .get_or_init(|| {
                Some(ArrayToArrayPreparedDecoder::wrap(
                    &self.array_to_array,
                    self.array_representations.clone(),
                    self.inner.prepared_decoder()?,
                ))
            })
            .clone()
    }
}

fn wrap_a2a_encode_state<'a>(
    task: Task<'a>,
    array_to_array: Vec<ArrayToArrayCodec>,
    array_representations: ArrayRepresentations,
) -> Task<'a> {
    task.map(move |val| {
        if let TaskValue::EncodeState(inner) = val {
            TaskValue::EncodeState(PartialEncodeState::new(ArrayToArrayEncodeState {
                array_to_array,
                array_representations,
                inner,
                prepared: std::sync::OnceLock::new(),
            }))
        } else {
            val
        }
    })
}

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

    /// Returns `true` if a whole-chunk decode with `options` may bypass partial decoding of the bytes-to-bytes codecs.
    ///
    /// This is `false` if a bytes-to-bytes codec strips framing bytes that a whole-chunk read with `options` does not validate.
    #[must_use]
    pub fn can_decode_whole_directly(&self, options: &CodecOptions) -> bool {
        options.validate_checksums().validate_whole_chunk() || !self.strips_framing()
    }

    /// Returns `true` if a bytes-to-bytes codec strips framing bytes (e.g. checksums) on a partial read.
    fn strips_framing(&self) -> bool {
        self.bytes_to_bytes
            .iter()
            .any(|codec| matches!(codec.source_step(), SourceStep::Strip { .. }))
    }

    /// Returns `true` if a partial read of the chunk reads all of its encoded bytes anyway.
    fn reads_whole_input(&self) -> bool {
        self.bytes_to_bytes
            .iter()
            .any(|codec| !matches!(codec.source_step(), SourceStep::Strip { .. }))
            || !self.array_to_bytes.supports_partial_decode()
            || self
                .array_to_array
                .iter()
                .any(|codec| !codec.supports_partial_decode())
    }

    /// Returns `true` if a read with `options` validates checksums, where `whole` is whether it reads the whole chunk.
    ///
    /// [`ValidateChecksums::WholeChunks`] also validates a partial read that reads all of the encoded bytes of the chunk.
    fn validates_checksums(&self, options: &CodecOptions, whole: bool) -> bool {
        match options.validate_checksums() {
            ValidateChecksums::Always => true,
            ValidateChecksums::WholeChunks => whole || self.reads_whole_input(),
            ValidateChecksums::Never => false,
        }
    }

    /// Return how a read with `options` traverses each bytes-to-bytes codec, where `whole` is whether it reads the whole chunk.
    ///
    /// A codec that strips framing bytes is materialized instead if the read validates checksums, so that its decode validates them.
    fn source_steps(&self, options: &CodecOptions, whole: bool) -> SourceSteps {
        let validate = !self.bytes_to_bytes.is_empty() && self.validates_checksums(options, whole);
        self.bytes_to_bytes
            .iter()
            .map(|codec| match codec.source_step() {
                SourceStep::Strip { .. } if validate => SourceStep::Materialize,
                step => step,
            })
            .collect()
    }

    /// Fold outer bytes-to-bytes codecs that need no read from `source`, stopping at the outermost
    /// codec that requires materializing or decoding the full input.
    fn fold_b2b_source<'a>(
        &self,
        mut source: ByteSource<'a>,
        inner_shape: &[NonZeroU64],
        steps: SourceSteps,
    ) -> Result<FoldedB2B<'a>, CodecError> {
        for idx in (0..steps.len()).rev() {
            if let SourceStep::Strip { prefix, suffix } = steps[idx] {
                source = source.strip(prefix, suffix)?;
            } else {
                return Ok(FoldedB2B::ReadAndFold {
                    source,
                    bytes_representations: self.get_bytes_representations(inner_shape)?,
                    steps,
                    from_idx: idx,
                });
            }
        }
        Ok(FoldedB2B::Direct(source))
    }

    /// Decode `raw` through `bytes_to_bytes[0..=from_idx]` from outermost to innermost into an
    /// in-memory or range-decoded [`ByteSource`].
    fn finish_b2b_fold<'a>(
        &self,
        mut bytes: CowBytes<'a>,
        bytes_representations: &[BytesRepresentation],
        steps: &[SourceStep],
        from_idx: usize,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ByteSource<'a>, CodecError> {
        let steps = steps.get(..=from_idx).ok_or_else(|| {
            CodecError::Other("bytes-to-bytes fold index out of bounds".to_string())
        })?;
        let inner_materialize = steps.iter().position(|step| {
            !matches!(step, SourceStep::Strip { .. } | SourceStep::RangeDecode(_))
        });

        let rem_end = if let Some(inner_mat) = inner_materialize {
            for idx in (inner_mat..=from_idx).rev() {
                if let SourceStep::Strip { prefix, suffix } = &steps[idx] {
                    bytes = ByteSource::memory(bytes)
                        .strip(*prefix, *suffix)?
                        .into_memory()
                        .ok_or_else(|| {
                            CodecError::Other("stripped in-memory bytes left memory".to_string())
                        })?;
                } else {
                    bytes = self.bytes_to_bytes[idx].decode(
                        bytes,
                        &bytes_representations[idx],
                        options,
                        resources,
                    )?;
                }
            }
            inner_mat
        } else {
            from_idx + 1
        };

        let mut source = ByteSource::memory(bytes);
        for (idx, step) in steps.iter().enumerate().take(rem_end).rev() {
            if let SourceStep::Strip { prefix, suffix } = *step {
                source = source.strip(prefix, suffix)?;
            } else if let SourceStep::RangeDecode(decoder) = step {
                let Some(encoded) = source
                    .read_inline(&[ByteRange::FromStart(0, None)], false)?
                    .into_single()?
                else {
                    return Err(CodecError::Other(
                        "expected in-memory bytes for range decoder".to_string(),
                    ));
                };
                source = ByteSource::range_decoded(
                    encoded,
                    Arc::clone(decoder),
                    bytes_representations[idx],
                )?;
            }
        }
        Ok(source)
    }

    /// Plan decoding `request` through the bytes-to-bytes and array-to-bytes stages of the chain,
    /// where `inner_shape` is the decoded shape of `self.array_to_bytes`.
    fn plan_decode_inner<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        inner_shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let steps = self.source_steps(options, request.indexer.is_whole(inner_shape));
        match self.fold_b2b_source(source, inner_shape, steps)? {
            FoldedB2B::Direct(inner_source) => {
                self.plan_array_to_bytes(inner_source, inner_shape, request, options)
            }
            FoldedB2B::ReadAndFold {
                source,
                bytes_representations,
                steps,
                from_idx,
            } => {
                request.indexer.validate(inner_shape)?;
                let shape_owned: smallvec::SmallVec<[NonZeroU64; 4]> =
                    smallvec::SmallVec::from_slice(inner_shape);
                let options = *options;
                Ok(Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, ctx| {
                        let Some(raw) = reads.into_single()? else {
                            let fill_value = self
                                .array_to_bytes
                                .fill_value()
                                .ok_or(CodecError::UndefinedFillValue)?;
                            return place_fill_value(
                                self.array_to_bytes.data_type(),
                                fill_value,
                                request,
                            );
                        };
                        let inner_source = self.finish_b2b_fold(
                            raw,
                            &bytes_representations,
                            &steps,
                            from_idx,
                            &options,
                            ctx.resources(),
                        )?;
                        let next = self.plan_array_to_bytes(
                            inner_source,
                            &shape_owned,
                            request,
                            &options,
                        )?;
                        Ok(next.into_outcome())
                    },
                ))
            }
        }
    }

    /// Wrap the array-to-bytes codec's ready or planned prepared decoder for the array-to-array codecs.
    fn wrap_prepare_a2a(
        self: Arc<Self>,
        prepare: PrepareDecode,
        array_representations: ArrayRepresentations,
        missing: bool,
    ) -> PrepareDecode {
        if self.array_to_array.is_empty() {
            return prepare;
        }
        prepare.map_prepared(move |prepared| {
            ArrayToArrayPreparedDecoder::wrap_with_missing(
                &self.array_to_array,
                array_representations,
                prepared,
                missing,
            )
        })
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
    /// Encode `bytes` from the decoded representation of array-to-array codec `index` (or of the
    /// array-to-bytes codec if `index == self.array_to_array.len()`) through the remainder of the
    /// chain.
    fn encode_from<'a>(
        &self,
        index: usize,
        array_representations: &ArrayRepresentations,
        mut bytes: ArrayBytes<'a>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let (shape, data_type) = array_representations
            .get(index)
            .ok_or_else(|| CodecError::Other("codec chain index out of bounds".to_string()))?;
        bytes.validate(checked_shape_num_elements(shape)?, data_type)?;

        // array->array
        let a2a_tail = self
            .array_to_array
            .get(index..)
            .ok_or_else(|| CodecError::Other("codec chain index out of bounds".to_string()))?;
        let repr_tail = array_representations
            .get(index..)
            .ok_or_else(|| CodecError::Other("codec chain index out of bounds".to_string()))?;
        for (codec, (shape, _data_type)) in std::iter::zip(a2a_tail, repr_tail) {
            bytes = codec.encode(bytes, shape, options, resources)?;
        }

        // array->bytes
        let inner_shape = &array_representations
            .get(self.array_to_array.len())
            .ok_or_else(|| CodecError::Other("codec chain index out of bounds".to_string()))?
            .0;
        let mut bytes = self
            .array_to_bytes
            .encode(bytes, inner_shape, options, resources)?;

        // bytes->bytes
        for codec in &self.bytes_to_bytes {
            bytes = codec.encode(bytes, options, resources)?;
        }

        Ok(bytes)
    }

    /// Emit [`WriteOp::Erase`] (or [`Outcome::done`] in [`PartialWriteMode::ReturnBytes`]) if
    /// `encoded_chunk` consists solely of the fill value at `from_idx` and empty chunks are
    /// omitted; otherwise encode from `from_idx` and emit [`WriteOp::Set`] (or
    /// [`TaskValue::Payload`]).
    #[expect(clippy::too_many_arguments)]
    fn finish_encode_from<'a>(
        &self,
        from_idx: usize,
        array_representations: &ArrayRepresentations,
        encoded_chunk: ArrayBytes<'a>,
        mode: PartialWriteMode,
        allow_omit_empty: bool,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Outcome<'a>, CodecError> {
        let fill_value = self
            .array_to_array
            .get(from_idx)
            .ok_or_else(|| CodecError::Other("codec chain index out of bounds".to_string()))?
            .fill_value();
        if allow_omit_empty
            && mode.omit_empty(options)
            && fill_value.is_some_and(|fv| encoded_chunk.is_fill_value(fv))
        {
            return Ok(mode.erased(|| TaskValue::None));
        }
        let encoded = self.encode_from(
            from_idx,
            array_representations,
            encoded_chunk,
            options,
            resources,
        )?;
        Ok(mode.encoded(BytePayload::Single(encoded), || TaskValue::None))
    }

    /// Plan the partial encode of the array-to-bytes codec, wrapping its state for the array-to-array codecs.
    fn plan_partial_encode_inner<'a>(
        &self,
        source: ByteSource<'a>,
        array_representations: ArrayRepresentations,
        request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let mode = request.mode;
        let inner_shape = &array_representations[self.array_to_array.len()].0;
        let inner_task =
            self.plan_partial_encode_array_to_bytes(source, inner_shape, request, options)?;
        if mode == PartialWriteMode::ReturnBytes {
            return Ok(inner_task);
        }
        Ok(wrap_a2a_encode_state(
            inner_task,
            self.array_to_array.clone(),
            array_representations,
        ))
    }

    /// Return whether every array-to-array codec maps partial encodes onto its encoded array.
    fn array_to_array_encode_partially(&self) -> bool {
        self.array_to_array
            .iter()
            .all(|codec| codec.as_partial_encoder().is_some())
    }

    /// Encode `bytes` through the given array-to-array `pre_steps`.
    fn encode_pre_steps<'a>(
        mut bytes: ArrayBytes<'a>,
        pre_steps: smallvec::SmallVec<[(ArrayToArrayCodec, ChunkShape); 2]>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        for (codec, fragment_shape) in pre_steps {
            bytes = codec.encode(bytes, &fragment_shape, options, resources)?;
        }
        Ok(bytes)
    }

    /// Fallback whole-chunk read-modify-write starting at array-to-array codec `from_idx` when
    /// that codec returned [`ArrayToArrayEncodePlan::Unmapped`].
    #[expect(clippy::too_many_arguments)]
    fn plan_partial_encode_from_a2a<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        from_idx: usize,
        array_representations: ArrayRepresentations,
        pre_steps: smallvec::SmallVec<[(ArrayToArrayCodec, ChunkShape); 2]>,
        request: PartialEncodeRequest<'a>,
        outer_is_fill: bool,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let whole_mode = request.mode.whole();
        if from_idx == 0 {
            let shape = array_representations[0].0.clone();
            return plan_partial_encode_whole(
                self,
                source,
                &shape,
                PartialEncodeRequest {
                    mode: whole_mode,
                    state: None,
                    ..request
                },
                options,
            );
        }
        let PartialEncodeRequest { indexer, bytes, .. } = request;
        let shape_from = &array_representations[from_idx].0;
        indexer.validate(shape_from)?;
        let whole = indexer.is_whole(shape_from);
        let options = *options;
        if whole {
            return Ok(Task::compute(move |ctx| {
                let cur = Self::encode_pre_steps(bytes, pre_steps, &options, ctx.resources())?;
                self.finish_encode_from(
                    from_idx,
                    &array_representations,
                    cur,
                    whole_mode,
                    outer_is_fill,
                    &options,
                    ctx.resources(),
                )
            }));
        }
        let prefix_preserves_fill = a2a_preserves_fill_value(&self.array_to_array[..from_idx]);
        Ok(Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, ctx| {
                let cur = Self::encode_pre_steps(bytes, pre_steps, &options, ctx.resources())?;
                let (shape_from, data_type_from) = &array_representations[from_idx];
                let num_elements = shape_from
                    .iter()
                    .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
                    .ok_or("chunk element count overflows u64")?;
                let (existing, was_missing) = match reads.into_single()? {
                    None => {
                        let fill_value = self.array_to_array[from_idx]
                            .fill_value()
                            .ok_or(CodecError::UndefinedFillValue)?;
                        (
                            ArrayBytes::new_fill_value(data_type_from, num_elements, fill_value)?,
                            true,
                        )
                    }
                    Some(raw) => (
                        self.decode_from(
                            from_idx,
                            &array_representations,
                            raw,
                            &options,
                            ctx.resources(),
                        )?,
                        false,
                    ),
                };
                let updated = update_array_bytes(
                    existing,
                    bytemuck::must_cast_slice(shape_from),
                    indexer.as_indexer(),
                    &cur,
                    data_type_from,
                )?
                .into_owned();
                let allow_omit_empty = outer_is_fill && (was_missing || prefix_preserves_fill);
                self.finish_encode_from(
                    from_idx,
                    &array_representations,
                    updated,
                    whole_mode,
                    allow_omit_empty,
                    &options,
                    ctx.resources(),
                )
            },
        ))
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

    /// trusted to initialise targets.
    fn plan_partial_encode_array_to_bytes<'a>(
        &self,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        mut request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let codec = match self.array_to_bytes.clone().try_into_direct_decoder() {
            Ok(decoder) => return decoder.plan_partial_encode(source, shape, request, options),
            Err(codec) => codec,
        };
        request.state = request
            .state
            .and_then(|state| state.downcast::<UntrustedEncodeState>())
            .map(|state| state.0);
        Ok(codec
            .plan_partial_encode(source, shape, request, options)?
            .map(|value| match value {
                TaskValue::EncodeState(state) => {
                    TaskValue::EncodeState(PartialEncodeState::new(UntrustedEncodeState(state)))
                }
                value => value,
            }))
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

impl CodecChainBound {
    /// Prepare a decoder, folding the bytes-to-bytes codecs with the source steps of a partial read with `options`.
    fn prepare_decode_folded(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            return self.prepare_array_to_bytes(source, shape, options);
        }
        if !self
            .array_to_array
            .iter()
            .all(|codec| codec.supports_partial_decode())
        {
            let array_representations = self.get_array_representations(shape)?;
            let inner_shape = array_representations[self.array_to_array.len()].0.clone();
            let shape_owned: ChunkShape = shape.to_vec();
            let options = *options;
            let task = Task::read(
                source,
                [ByteRange::FromStart(0, None)],
                move |reads, ctx| {
                    let Some(raw) = reads.into_single()? else {
                        let prepare = self.prepare_array_to_bytes(
                            ByteSource::missing(),
                            &inner_shape,
                            &options,
                        )?;
                        return Ok(self
                            .wrap_prepare_a2a(prepare, array_representations, true)
                            .into_outcome());
                    };
                    let decoded = self
                        .decode(raw, &shape_owned, &options, ctx.resources())?
                        .into_owned();
                    let mut decoder = crate::plan::DecodedDecoder::new(
                        decoded,
                        &shape_owned,
                        self.data_type().clone(),
                    );
                    if self.array_to_bytes.as_subchunking().is_none() {
                        let prepared: Arc<dyn PreparedDecoder> = Arc::new(decoder);
                        return Ok(Outcome::Value(TaskValue::Prepared(prepared)));
                    }
                    let prepare =
                        self.prepare_array_to_bytes(ByteSource::missing(), &inner_shape, &options)?;
                    let mapped = prepare.map_prepared(move |inner| {
                        let grids = inner.local_subchunk_grids().unwrap_or_default();
                        let mut grids = grids;
                        for (codec, (shape, _)) in std::iter::zip(
                            self.array_to_array.iter().rev(),
                            array_representations.iter().rev().skip(1),
                        ) {
                            match codec.decoded_local_subchunk_grids(shape, grids) {
                                Ok(mapped) => grids = mapped,
                                Err(_) => {
                                    grids = Vec::new();
                                    break;
                                }
                            }
                        }
                        decoder = decoder.with_local_subchunk_grids(grids);
                        Arc::new(decoder)
                    });
                    Ok(mapped.into_outcome())
                },
            );
            return Ok(PrepareDecode::Plan(task));
        }
        let array_representations = if self.array_to_array.is_empty() {
            Vec::new()
        } else {
            self.get_array_representations(shape)?
        };
        let inner_shape: ChunkShape = if array_representations.is_empty() {
            shape.to_vec()
        } else {
            array_representations[self.array_to_array.len()].0.clone()
        };
        match self.fold_b2b_source(source, &inner_shape, self.source_steps(options, false))? {
            FoldedB2B::Direct(inner_source) => {
                if !self.array_to_array.is_empty()
                    && inner_source.is_external()
                    && !a2a_preserves_fill_value(&self.array_to_array)
                {
                    let options = *options;
                    let task = Task::exists(inner_source.clone(), move |reads, _ctx| {
                        let missing = matches!(reads, Reads::Missing);
                        let source_for_inner = if missing {
                            ByteSource::missing()
                        } else {
                            inner_source
                        };
                        let prepare =
                            self.prepare_array_to_bytes(source_for_inner, &inner_shape, &options)?;
                        Ok(self
                            .wrap_prepare_a2a(prepare, array_representations, missing)
                            .into_outcome())
                    });
                    return Ok(PrepareDecode::Plan(task));
                }
                let missing = inner_source.kind() == ByteSourceKind::Missing;
                let prepare = self.prepare_array_to_bytes(inner_source, &inner_shape, options)?;
                Ok(self.wrap_prepare_a2a(prepare, array_representations, missing))
            }
            FoldedB2B::ReadAndFold {
                source,
                bytes_representations,
                steps,
                from_idx,
            } => {
                let options = *options;
                let task = Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, ctx| {
                        // Prepare the inner codec over a missing source for a missing chunk, so
                        // that it can still supply subchunk grids derived from the chunk shape.
                        let (inner_source, missing) = match reads.into_single()? {
                            None => (ByteSource::missing(), true),
                            Some(raw) => (
                                self.finish_b2b_fold(
                                    raw,
                                    &bytes_representations,
                                    &steps,
                                    from_idx,
                                    &options,
                                    ctx.resources(),
                                )?,
                                false,
                            ),
                        };
                        let prepare =
                            self.prepare_array_to_bytes(inner_source, &inner_shape, &options)?;
                        Ok(self
                            .wrap_prepare_a2a(prepare, array_representations, missing)
                            .into_outcome())
                    },
                );
                Ok(PrepareDecode::Plan(task))
            }
        }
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

    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<ArrayToBytesCodecDirectDecoder, ArrayToBytesCodec> {
        Ok(self)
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
        // Preserve zero-copy deferred whole-chunk `decode_into` when there are wrapping codecs
        // and no outer checksum strip would be bypassed.
        if (!self.array_to_array.is_empty() || !self.bytes_to_bytes.is_empty())
            && request.indexer.is_whole(shape)
            && self.can_decode_whole_directly(options)
        {
            return plan_decode_whole(self, source, shape, request, options);
        }
        if self.array_to_array.is_empty() {
            return self.plan_decode_inner(source, shape, request, options);
        }
        if source.kind() == ByteSourceKind::Missing {
            request.indexer.validate(shape)?;
            let fill_value = self.fill_value().ok_or(CodecError::UndefinedFillValue)?;
            return Ok(Task::ready(place_fill_value(
                self.data_type(),
                fill_value,
                request,
            )?));
        }
        let array_representations = self.get_array_representations(shape)?;
        let inner_shape = &array_representations[self.array_to_array.len()].0;
        if !a2a_preserves_fill_value(&self.array_to_array) {
            request.indexer.validate(shape)?;
            let outer_fill_value = self
                .fill_value()
                .ok_or(CodecError::UndefinedFillValue)?
                .clone();
            let options_val = *options;
            let steps = self.source_steps(options, request.indexer.is_whole(shape));
            match self.fold_b2b_source(source, inner_shape, steps)? {
                FoldedB2B::ReadAndFold {
                    source,
                    bytes_representations,
                    steps,
                    from_idx,
                } => {
                    return Ok(Task::read(
                        source,
                        [ByteRange::FromStart(0, None)],
                        move |reads, ctx| {
                            let Some(raw) = reads.into_single()? else {
                                return place_fill_value(
                                    self.data_type(),
                                    &outer_fill_value,
                                    request,
                                );
                            };
                            let inner_source = self.finish_b2b_fold(
                                raw,
                                &bytes_representations,
                                &steps,
                                from_idx,
                                &options_val,
                                ctx.resources(),
                            )?;
                            let inner_shape = &array_representations[self.array_to_array.len()].0;
                            let chain = Arc::clone(&self);
                            let task = plan_decode_through_a2a(
                                &self.array_to_array,
                                &array_representations,
                                request,
                                &options_val,
                                |inner_req| {
                                    chain.plan_array_to_bytes(
                                        inner_source,
                                        inner_shape,
                                        inner_req,
                                        &options_val,
                                    )
                                },
                            )?;
                            Ok(task.into_outcome())
                        },
                    ));
                }
                FoldedB2B::Direct(inner_source) => {
                    if inner_source.kind() == ByteSourceKind::Missing {
                        return Ok(Task::ready(place_fill_value(
                            self.data_type(),
                            &outer_fill_value,
                            request,
                        )?));
                    }
                    if inner_source.is_external() {
                        return Ok(Task::exists(inner_source.clone(), move |reads, _ctx| {
                            if matches!(reads, Reads::Missing) {
                                return place_fill_value(
                                    self.data_type(),
                                    &outer_fill_value,
                                    request,
                                );
                            }
                            let inner_shape = &array_representations[self.array_to_array.len()].0;
                            let chain = Arc::clone(&self);
                            let task = plan_decode_through_a2a(
                                &self.array_to_array,
                                &array_representations,
                                request,
                                &options_val,
                                |inner_req| {
                                    chain.plan_array_to_bytes(
                                        inner_source,
                                        inner_shape,
                                        inner_req,
                                        &options_val,
                                    )
                                },
                            )?;
                            Ok(task.into_outcome())
                        }));
                    }
                    let chain = Arc::clone(&self);
                    return plan_decode_through_a2a(
                        &self.array_to_array,
                        &array_representations,
                        request,
                        options,
                        |inner_req| {
                            chain.plan_array_to_bytes(inner_source, inner_shape, inner_req, options)
                        },
                    );
                }
            }
        }
        let chain = Arc::clone(&self);
        plan_decode_through_a2a(
            &self.array_to_array,
            &array_representations,
            request,
            options,
            |inner_req| chain.plan_decode_inner(source, inner_shape, inner_req, options),
        )
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        if !self.strips_framing() || self.validates_checksums(options, false) {
            return self.prepare_decode_folded(source, shape, options);
        }
        // The prepared decoder strips checksums without validating them, so later reads that
        // validate checksums are planned from the chunk source instead.
        let chain = Arc::clone(&self);
        let validating_source = source.clone();
        let shape_owned: ChunkShape = shape.to_vec();
        Ok(self
            .prepare_decode_folded(source, shape, options)?
            .map_prepared(move |inner| {
                Arc::new(UnvalidatedPreparedDecoder {
                    chain,
                    source: validating_source,
                    shape: shape_owned,
                    inner,
                })
            }))
    }

    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            return self.plan_partial_encode_array_to_bytes(source, shape, request, options);
        }
        if !self.bytes_to_bytes.is_empty() || !self.array_to_array_encode_partially() {
            return plan_partial_encode_whole(self, source, shape, request, options);
        }

        request.indexer.validate(shape)?;
        request
            .bytes
            .validate(request.indexer.as_indexer().len(), self.data_type())?;

        let outer_is_fill = self
            .fill_value()
            .is_some_and(|fv| request.bytes.is_fill_value(fv));
        if request.mode.omit_empty(options) && outer_is_fill && request.indexer.is_whole(shape) {
            return Ok(Task::ready(request.mode.erased(|| TaskValue::None)));
        }

        let array_representations = self.get_array_representations(shape)?;
        let PartialEncodeRequest {
            indexer,
            bytes,
            state,
            mode,
        } = request;

        let mut cur_indexer = indexer;
        let mut pre_steps: smallvec::SmallVec<[(ArrayToArrayCodec, ChunkShape); 2]> =
            smallvec::SmallVec::new();
        for (idx, codec) in self.array_to_array.iter().enumerate() {
            let shape_i = &array_representations[idx].0;
            let plan = match codec.as_partial_encoder() {
                Some(codec) => codec.plan_partial_encode_request(shape_i, cur_indexer)?,
                None => ArrayToArrayEncodePlan::Unmapped(cur_indexer),
            };
            match plan {
                ArrayToArrayEncodePlan::PassThrough(next_indexer) => {
                    cur_indexer = next_indexer;
                }
                ArrayToArrayEncodePlan::Transform {
                    encoded_indexer,
                    fragment_shape,
                } => {
                    pre_steps.push((codec.clone(), fragment_shape));
                    cur_indexer = encoded_indexer;
                }
                ArrayToArrayEncodePlan::Unmapped(unmapped_indexer) => {
                    return self.plan_partial_encode_from_a2a(
                        source,
                        idx,
                        array_representations,
                        pre_steps,
                        PartialEncodeRequest {
                            indexer: unmapped_indexer,
                            bytes,
                            state: None,
                            mode,
                        },
                        outer_is_fill,
                        options,
                    );
                }
            }
        }

        let inner_state = state
            .and_then(|s| s.downcast::<ArrayToArrayEncodeState>())
            .map(|s| s.inner);
        if pre_steps.is_empty() {
            let inner_req = PartialEncodeRequest {
                indexer: cur_indexer,
                bytes,
                state: inner_state,
                mode,
            };
            return self.plan_partial_encode_inner(
                source,
                array_representations,
                inner_req,
                options,
            );
        }

        let options = *options;
        Ok(Task::compute(move |ctx| {
            let encoded_bytes =
                Self::encode_pre_steps(bytes, pre_steps, &options, ctx.resources())?;
            let inner_options = if !outer_is_fill
                && mode.omit_empty(&options)
                && self
                    .array_to_bytes
                    .fill_value()
                    .is_some_and(|fv| encoded_bytes.is_fill_value(fv))
            {
                options.with_store_empty_chunks(true)
            } else {
                options
            };
            let inner_req = PartialEncodeRequest {
                indexer: cur_indexer,
                bytes: encoded_bytes,
                state: inner_state,
                mode,
            };
            Ok(self
                .plan_partial_encode_inner(
                    source,
                    array_representations,
                    inner_req,
                    &inner_options,
                )?
                .into_outcome())
        }))
    }

    fn supports_partial_decode(&self) -> bool {
        self.bytes_to_bytes
            .iter()
            .all(|codec| !matches!(codec.source_step(), SourceStep::Materialize))
            && self.array_to_bytes.supports_partial_decode()
            && self
                .array_to_array
                .iter()
                .all(|codec| codec.supports_partial_decode())
    }

    fn supports_partial_encode(&self) -> bool {
        self.bytes_to_bytes.is_empty()
            && self.array_to_bytes.supports_partial_encode()
            && self.array_to_array_encode_partially()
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
