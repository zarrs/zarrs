//! An array to bytes codec formed by joining an array to array sequence, array to bytes, and bytes to bytes sequence of codecs.

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_byte_range::{ByteRange, InvalidByteRangeError};
use zarrs_chunk_grid::{
    ArrayIndices, ArraySubset, ChunkGrid, ChunkGridCreateError, ChunkGridTraits,
    IncompatibleDimensionError, IncompatibleDimensionalityError, ravel_indices, unravel_index,
};
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::v3::MetadataV3;
use zarrs_metadata::{ArrayShape, ChunkShape, Configuration};
use zarrs_plugin::{ExtensionName, ZarrVersion};

use crate::plan::{
    ArrayToArrayDecodePlan, ArrayToArrayEncodePlan, ByteSource, ComputeCtx, DecodeRequest,
    EncodedSubchunk, MappedDecodeFn, MissingDecoder, Outcome, PartialEncodeRequest,
    PartialEncodeState, PartialEncodeStateTraits, PartialWriteMode, PlanIndexer, PrepareDecode,
    PreparedDecoder, Reads, StepHint, Task, TaskTarget, TaskValue, WriteOp, place_fill_value,
    plan_decode_whole, plan_partial_encode_whole, whole_chunk_hint,
};
use crate::stream::{
    BytePayload, IncrementalEncoder, PlannedSubchunk, StreamCapabilities, StreamEnd, SubchunkPlan,
};
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodecTraits,
    ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    BytesDecodeSource, BytesRepresentation, BytesToBytesCodecTraits, ChunkGridDecoded,
    ChunkGridDecodedRef, ChunkGridEncoded, Codec, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    CowBytes, InvalidNumberOfElementsError, RecommendedConcurrency, SourceStep,
    UnboundArrayToArrayCodecTraits, UnboundArrayToBytesCodecTraits, decode_into_array_bytes_target,
    update_array_bytes, validate_chunk_element_indices, validate_chunk_subset,
};

type ArrayRepresentations = Vec<(ChunkShape, DataType)>;
type BytesRepresentations = Vec<BytesRepresentation>;

/// Result of folding the outer bytes-to-bytes codecs of a [`CodecChainBound`].
enum FoldedB2B<'a> {
    /// All bytes-to-bytes codecs folded directly into the returned source without reading it.
    Direct(ByteSource<'a>),
    /// Must read `source` whole and fold codecs `0..=from_idx`.
    ReadAndFold {
        source: ByteSource<'a>,
        bytes_representations: BytesRepresentations,
        from_idx: usize,
    },
}

/// Deferred post-decode step collected while mapping a [`DecodeRequest`] inward through
/// array-to-array codecs.
enum A2APostStep<'a> {
    Subarray {
        codec: Arc<dyn ArrayToArrayCodecTraits>,
        decoded_shape: ChunkShape,
        target: TaskTarget<'a>,
    },
    Mapped {
        decode: MappedDecodeFn<'a>,
    },
    Whole {
        from_idx: usize,
        array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
        array_representations: ArrayRepresentations,
        request: DecodeRequest<'a>,
    },
}

/// Apply collected array-to-array post-decode steps from innermost to outermost.
fn run_a2a_post_steps<'a>(
    post_steps: smallvec::SmallVec<[A2APostStep<'a>; 2]>,
    initial: TaskValue<'a>,
    options: &CodecOptions,
    ctx: &ComputeCtx,
) -> Result<TaskValue<'a>, CodecError> {
    let TaskValue::Array(initial_bytes) = initial else {
        return Err(CodecError::Other(format!(
            "expected array task value for array-to-array post-decode, got {initial:?}"
        )));
    };
    let mut current: Option<ArrayBytes<'a>> = Some(initial_bytes);
    for step in post_steps.into_iter().rev() {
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
            A2APostStep::Mapped { decode } => {
                let outcome = decode.call(bytes, options, ctx)?;
                if let Outcome::Value(TaskValue::Array(decoded)) = outcome {
                    current = Some(decoded);
                } else if !matches!(outcome, Outcome::Value(TaskValue::None)) {
                    return Err(CodecError::Other(format!(
                        "mapped array-to-array post-decode returned unexpected outcome: {outcome:?}"
                    )));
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
                let shape_u64 = bytemuck::must_cast_slice(shape_i);
                let whole = request.indexer.is_whole(shape_i);
                let DecodeRequest {
                    indexer,
                    mut target,
                } = request;
                let indexer = indexer.as_indexer();
                if let Some(res) = target.with_target_mut(|target| -> Result<(), CodecError> {
                    if target.num_elements() != indexer.len() {
                        return Err(InvalidNumberOfElementsError::new(
                            target.num_elements(),
                            indexer.len(),
                        )
                        .into());
                    }
                    if whole {
                        decode_into_array_bytes_target(&bytes, target)?;
                    } else if let Some(subset) = indexer.as_array_subset() {
                        let runs = subset.contiguous_linearised_indices(shape_u64)?;
                        bytes.extract_runs_into(&runs, target)?;
                    } else {
                        let extracted =
                            bytes.extract_array_subset(indexer, shape_u64, data_type_i)?;
                        decode_into_array_bytes_target(&extracted, target)?;
                    }
                    Ok(())
                }) {
                    res?;
                } else {
                    current = Some(if whole {
                        bytes
                    } else {
                        bytes
                            .extract_array_subset(indexer, shape_u64, data_type_i)?
                            .into_owned()
                    });
                }
            }
        }
    }
    Ok(current.map_or(TaskValue::None, TaskValue::Array))
}

/// Map `request` inward through `array_to_array`, invoke `plan_inner` on the mapped inner request,
/// and fold all post-decode steps into a single [`Task::and_then`].
fn plan_decode_through_a2a<'a>(
    array_to_array: &[Arc<dyn ArrayToArrayCodecTraits>],
    array_representations: &ArrayRepresentations,
    request: DecodeRequest<'a>,
    options: &CodecOptions,
    plan_inner: impl FnOnce(DecodeRequest<'a>) -> Result<Task<'a>, CodecError>,
) -> Result<Task<'a>, CodecError> {
    let mut cur_request = request;
    let mut post_steps: smallvec::SmallVec<[A2APostStep<'a>; 2]> = smallvec::SmallVec::new();
    for (idx, codec) in array_to_array.iter().enumerate() {
        let shape_i = &array_representations[idx].0;
        match codec.plan_decode_request(shape_i, cur_request)? {
            ArrayToArrayDecodePlan::PassThrough(next_req) => {
                cur_request = next_req;
            }
            ArrayToArrayDecodePlan::Subarray {
                encoded_indexer,
                decoded_shape,
                target,
            } => {
                post_steps.push(A2APostStep::Subarray {
                    codec: Arc::clone(codec),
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
            ArrayToArrayDecodePlan::Whole(orig_req) => {
                orig_req.indexer.validate(shape_i)?;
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
    Ok(inner_task.and_then(move |val, ctx| run_a2a_post_steps(post_steps, val, &options, ctx)))
}

/// Reusable [`PreparedDecoder`] wrapping an inner prepared decoder with array-to-array codecs.
#[derive(Debug)]
struct ArrayToArrayPreparedDecoder {
    array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
    array_representations: ArrayRepresentations,
    inner: Arc<dyn PreparedDecoder>,
}

impl PreparedDecoder for ArrayToArrayPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        plan_decode_through_a2a(
            &self.array_to_array,
            &self.array_representations,
            request,
            options,
            |inner_req| self.inner.clone().plan_decode(inner_req, options),
        )
    }

    fn exists(&self) -> Option<bool> {
        self.inner.exists()
    }

    fn size_held(&self) -> usize {
        self.inner.size_held()
    }

    fn needs_external_io(&self) -> bool {
        self.inner.needs_external_io()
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
    array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
    array_representations: ArrayRepresentations,
    inner: PartialEncodeState,
}

impl PartialEncodeStateTraits for ArrayToArrayEncodeState {
    fn size_held(&self) -> usize {
        self.inner.size_held()
    }

    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        let inner = self.inner.prepared_decoder()?;
        Some(if inner.exists() == Some(false) {
            Arc::new(MissingDecoder::new(
                self.array_representations[0].1.clone(),
                self.array_to_array[0].fill_value().cloned(),
                &self.array_representations[0].0,
            ))
        } else {
            Arc::new(ArrayToArrayPreparedDecoder {
                array_to_array: self.array_to_array.clone(),
                array_representations: self.array_representations.clone(),
                inner,
            })
        })
    }
}

fn wrap_a2a_encode_state<'a>(
    task: Task<'a>,
    array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
    array_representations: ArrayRepresentations,
) -> Task<'a> {
    task.map(move |val| {
        if let TaskValue::EncodeState(inner) = val {
            TaskValue::EncodeState(PartialEncodeState::new(ArrayToArrayEncodeState {
                array_to_array,
                array_representations,
                inner,
            }))
        } else {
            val
        }
    })
}

/// Single-chunk [`ChunkGridTraits`] adapter over a concrete chunk shape, used to validate
/// chunk-local subchunk grid mappings through array-to-array codecs.
#[derive(Clone, Debug)]
struct SingleChunkGrid {
    shape: ChunkShape,
    array_shape: ArrayShape,
    grid_shape: ArrayShape,
}

impl SingleChunkGrid {
    fn new(shape: &[NonZeroU64]) -> Self {
        Self {
            shape: shape.to_vec(),
            array_shape: shape.iter().map(|d| d.get()).collect(),
            grid_shape: vec![1; shape.len()],
        }
    }

    fn check_dim(&self, len: usize) -> Result<(), IncompatibleDimensionalityError> {
        if len == self.shape.len() {
            Ok(())
        } else {
            Err(IncompatibleDimensionalityError::new(len, self.shape.len()))
        }
    }
}

impl ExtensionName for SingleChunkGrid {
    fn name(&self, _version: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        None
    }
}

unsafe impl ChunkGridTraits for SingleChunkGrid {
    fn create(
        _metadata: &MetadataV3,
        _array_shape: &ArrayShape,
    ) -> Result<ChunkGrid, ChunkGridCreateError> {
        Err(ChunkGridCreateError::Other(
            "single-chunk grid cannot be created from metadata".to_string(),
        ))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn dimensionality(&self) -> usize {
        self.shape.len()
    }

    fn array_shape(&self) -> &[u64] {
        &self.array_shape
    }

    fn grid_shape(&self) -> &[u64] {
        &self.grid_shape
    }

    fn chunk_edge_lengths(
        &self,
        dimension: usize,
    ) -> Result<Vec<NonZeroU64>, IncompatibleDimensionError> {
        if dimension >= self.shape.len() {
            return Err(IncompatibleDimensionError::new(dimension, self.shape.len()));
        }
        Ok(vec![self.shape[dimension]])
    }

    fn chunk_shape(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ChunkShape>, IncompatibleDimensionalityError> {
        self.check_dim(chunk_indices.len())?;
        Ok(chunk_indices
            .iter()
            .all(|&i| i == 0)
            .then(|| self.shape.clone()))
    }

    fn chunk_shape_u64(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ArrayShape>, IncompatibleDimensionalityError> {
        self.check_dim(chunk_indices.len())?;
        Ok(chunk_indices
            .iter()
            .all(|&i| i == 0)
            .then(|| self.array_shape.clone()))
    }

    fn chunk_origin(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.check_dim(chunk_indices.len())?;
        Ok(chunk_indices
            .iter()
            .all(|&i| i == 0)
            .then(|| std::iter::repeat_n(0, self.shape.len()).collect()))
    }

    fn chunk_indices(
        &self,
        array_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.check_dim(array_indices.len())?;
        Ok(std::iter::zip(array_indices, &self.array_shape)
            .all(|(&i, &s)| i < s)
            .then(|| std::iter::repeat_n(0, self.shape.len()).collect()))
    }

    fn chunk_element_indices(
        &self,
        array_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.check_dim(array_indices.len())?;
        Ok(std::iter::zip(array_indices, &self.array_shape)
            .all(|(&i, &s)| i < s)
            .then(|| ArrayIndices::from(array_indices)))
    }

    fn exact_chunk_indices(
        &self,
        subset: &ArraySubset,
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.check_dim(subset.dimensionality())?;
        Ok((subset.start().iter().all(|&s| s == 0)
            && subset.shape() == self.array_shape.as_slice())
        .then(|| std::iter::repeat_n(0, self.shape.len()).collect()))
    }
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

/// A codec chain is a sequence of array-to-array codecs, a single array-to-bytes codec, and a sequence of bytes-to-bytes codecs.
#[derive(Debug, Clone)]
pub struct CodecChain {
    array_to_array: Vec<Arc<dyn UnboundArrayToArrayCodecTraits>>,
    array_to_bytes: Arc<dyn UnboundArrayToBytesCodecTraits>,
    bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
}

/// A codec chain bound to an array data type and fill value.
#[derive(Debug, Clone)]
pub struct CodecChainBound {
    array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
    array_to_bytes: Arc<dyn ArrayToBytesCodecTraits>,
    bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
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
        }))
    }

    /// Create a new codec chain.
    #[must_use]
    pub fn new(
        array_to_array: Vec<Arc<dyn UnboundArrayToArrayCodecTraits>>,
        array_to_bytes: Arc<dyn UnboundArrayToBytesCodecTraits>,
        bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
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
        let mut array_to_array: Vec<Arc<dyn UnboundArrayToArrayCodecTraits>> = vec![];
        let mut array_to_bytes: Option<Arc<dyn UnboundArrayToBytesCodecTraits>> = None;
        let mut bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>> = vec![];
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

    /// Create codec chain metadata.
    ///
    /// # Panics
    /// Panics if any codec does not have a V3 name.
    #[must_use]
    pub fn create_metadatas(&self, options: &CodecMetadataOptions) -> Vec<MetadataV3> {
        let mut metadatas =
            Vec::with_capacity(self.array_to_array.len() + 1 + self.bytes_to_bytes.len());
        for codec in &self.array_to_array {
            if let Some(configuration) = codec.configuration_v3(options) {
                let name = codec
                    .name_v3()
                    .expect("codec must have a V3 name")
                    .into_owned();
                metadatas.push(MetadataV3::new_with_configuration(name, configuration));
            }
        }
        {
            let codec = &self.array_to_bytes;
            if let Some(configuration) = codec.configuration_v3(options) {
                let name = codec
                    .name_v3()
                    .expect("codec must have a V3 name")
                    .into_owned();
                metadatas.push(MetadataV3::new_with_configuration(name, configuration));
            }
        }
        for codec in &self.bytes_to_bytes {
            if let Some(configuration) = codec.configuration_v3(options) {
                let name = codec
                    .name_v3()
                    .expect("codec must have a V3 name")
                    .into_owned();
                metadatas.push(MetadataV3::new_with_configuration(name, configuration));
            }
        }
        metadatas
    }

    /// Get the array to array codecs
    #[must_use]
    pub fn array_to_array_codecs(&self) -> &[Arc<dyn UnboundArrayToArrayCodecTraits>] {
        &self.array_to_array
    }

    /// Get the array to bytes codec
    #[must_use]
    pub fn array_to_bytes_codec(&self) -> &Arc<dyn UnboundArrayToBytesCodecTraits> {
        &self.array_to_bytes
    }

    /// Get the bytes to bytes codecs
    #[must_use]
    pub fn bytes_to_bytes_codecs(&self) -> &[Arc<dyn BytesToBytesCodecTraits>] {
        &self.bytes_to_bytes
    }
}

impl CodecChainBound {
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

    /// Encode `bytes` from the decoded representation of array-to-array codec `index` (or of the
    /// array-to-bytes codec if `index == self.array_to_array.len()`) through the remainder of the
    /// chain as a [`BytePayload`].
    fn encode_payload_from<'a>(
        &self,
        index: usize,
        array_representations: &ArrayRepresentations,
        mut bytes: ArrayBytes<'a>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<BytePayload<'a>, CodecError> {
        let (shape, data_type) = &array_representations[index];
        bytes.validate(shape.iter().map(|v| v.get()).product(), data_type)?;

        for (codec, (shape, _data_type)) in std::iter::zip(
            &self.array_to_array[index..],
            &array_representations[index..],
        ) {
            bytes = codec.encode(bytes, shape, options, resources)?;
        }

        let inner_shape = &array_representations[self.array_to_array.len()].0;
        if self.bytes_to_bytes.is_empty() {
            return self
                .array_to_bytes
                .encode_payload(bytes, inner_shape, options, resources);
        }

        let mut bytes = self
            .array_to_bytes
            .encode(bytes, inner_shape, options, resources)?;
        for codec in &self.bytes_to_bytes {
            bytes = codec.encode(bytes, options, resources)?;
        }
        Ok(BytePayload::Single(bytes))
    }

    /// Emit [`WriteOp::Erase`] (or [`Outcome::done`] in [`PartialWriteMode::ReturnBytes`]) if
    /// `encoded_chunk` consists solely of the fill value at `from_idx` and empty chunks are
    /// omitted; otherwise encode from `from_idx` and emit [`WriteOp::Set`] (or
    /// [`TaskValue::Payload`]).
    fn finish_encode_from<'a>(
        &self,
        from_idx: usize,
        array_representations: &ArrayRepresentations,
        encoded_chunk: ArrayBytes<'a>,
        mode: PartialWriteMode,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Outcome<'a>, CodecError> {
        let fill_value = self.array_to_array[from_idx].fill_value();
        let omit_empty = mode == PartialWriteMode::ReturnBytes || !options.store_empty_chunks();
        if omit_empty && fill_value.is_some_and(|fv| encoded_chunk.is_fill_value(fv)) {
            return Ok(if mode == PartialWriteMode::ReturnBytes {
                Outcome::done()
            } else {
                Outcome::write_op(WriteOp::Erase)
            });
        }
        let payload = self.encode_payload_from(
            from_idx,
            array_representations,
            encoded_chunk,
            options,
            resources,
        )?;
        Ok(if mode == PartialWriteMode::ReturnBytes {
            Outcome::Value(TaskValue::Payload(payload))
        } else {
            Outcome::write_op(WriteOp::Set(payload))
        })
    }

    /// Fallback whole-chunk read-modify-write starting at array-to-array codec `from_idx` when
    /// that codec returned [`ArrayToArrayEncodePlan::Unmapped`].
    #[allow(clippy::too_many_arguments)]
    fn plan_partial_encode_from_a2a<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        from_idx: usize,
        array_representations: ArrayRepresentations,
        pre_steps: smallvec::SmallVec<[(Arc<dyn ArrayToArrayCodecTraits>, ChunkShape); 2]>,
        indexer: PlanIndexer<'a>,
        bytes: ArrayBytes<'a>,
        mode: PartialWriteMode,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let whole_mode = if mode == PartialWriteMode::ReturnBytes {
            PartialWriteMode::ReturnBytes
        } else {
            PartialWriteMode::FullOnly
        };
        if from_idx == 0 {
            let shape = array_representations[0].0.clone();
            return plan_partial_encode_whole(
                self,
                source,
                &shape,
                PartialEncodeRequest {
                    indexer,
                    bytes,
                    state: None,
                    mode: whole_mode,
                },
                options,
            );
        }
        let shape_from = &array_representations[from_idx].0;
        indexer.validate(shape_from)?;
        let whole = indexer.is_whole(shape_from);
        let options = *options;
        if whole {
            let hint = StepHint {
                compute_bytes: bytes.size() as u64,
            };
            return Ok(Task::compute(move |ctx| {
                let mut cur = bytes;
                for (codec, fragment_shape) in pre_steps {
                    cur = codec.encode(cur, &fragment_shape, &options, ctx.resources())?;
                }
                self.finish_encode_from(
                    from_idx,
                    &array_representations,
                    cur,
                    whole_mode,
                    &options,
                    ctx.resources(),
                )
            })
            .with_hint(hint));
        }
        let hint = whole_chunk_hint(&*self, &array_representations[0].0);
        Ok(Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, ctx| {
                let mut cur = bytes;
                for (codec, fragment_shape) in pre_steps {
                    cur = codec.encode(cur, &fragment_shape, &options, ctx.resources())?;
                }
                let (shape_from, data_type_from) = &array_representations[from_idx];
                let num_elements = shape_from
                    .iter()
                    .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
                    .ok_or("chunk element count overflows u64")?;
                let existing = match reads {
                    Reads::Missing => {
                        let fill_value = self.array_to_array[from_idx]
                            .fill_value()
                            .ok_or(CodecError::UndefinedFillValue)?;
                        ArrayBytes::new_fill_value(data_type_from, num_elements, fill_value)?
                    }
                    Reads::Present { mut slices, .. } => {
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "driver supplied empty reads for whole-chunk partial encode"
                                    .to_string(),
                            )
                        })?;
                        self.decode_from(
                            from_idx,
                            &array_representations,
                            raw,
                            &options,
                            ctx.resources(),
                        )?
                    }
                };
                let updated = update_array_bytes(
                    existing,
                    bytemuck::must_cast_slice(shape_from),
                    indexer.as_indexer(),
                    &cur,
                    data_type_from,
                )?
                .into_owned();
                self.finish_encode_from(
                    from_idx,
                    &array_representations,
                    updated,
                    whole_mode,
                    &options,
                    ctx.resources(),
                )
            },
        )
        .with_hint(hint))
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
        let bytes_representations =
            self.get_bytes_representations(&array_representations.last().unwrap().0)?;

        // bytes->bytes
        let bytes = self.decode_bytes_to_bytes(
            bytes,
            &bytes_representations,
            0..self.bytes_to_bytes.len(),
            options,
            resources,
        )?;

        // bytes->array
        let mut bytes = self.array_to_bytes.decode(
            bytes,
            &array_representations.last().unwrap().0,
            options,
            resources,
        )?;

        // array->array
        for (codec, (shape, _data_type)) in std::iter::zip(
            self.array_to_array[index..].iter().rev(),
            array_representations[index..].iter().rev().skip(1),
        ) {
            bytes = codec.decode(bytes, shape, options, resources)?;
        }

        let (shape, data_type) = &array_representations[index];
        bytes.validate(shape.iter().map(|v| v.get()).product(), data_type)?;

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
        if let Some(mut encoded_target) = codec.encoded_target(decoded_shape, target) {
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
        codec.decode_into(bytes, decoded_shape, target, options, resources)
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
    pub fn array_to_array_codecs(&self) -> &[Arc<dyn ArrayToArrayCodecTraits>] {
        &self.array_to_array
    }

    /// Get the array to bytes codec
    #[must_use]
    pub fn array_to_bytes_codec(&self) -> &Arc<dyn ArrayToBytesCodecTraits> {
        &self.array_to_bytes
    }

    /// Get the bytes to bytes codecs
    #[must_use]
    pub fn bytes_to_bytes_codecs(&self) -> &[Arc<dyn BytesToBytesCodecTraits>] {
        &self.bytes_to_bytes
    }

    /// Fold outer bytes-to-bytes codecs that need no read from `source`, stopping at the outermost
    /// codec that requires materializing or decoding the full input.
    fn fold_b2b_source<'a>(
        &self,
        mut source: ByteSource<'a>,
        inner_shape: &[NonZeroU64],
    ) -> Result<FoldedB2B<'a>, CodecError> {
        if self.bytes_to_bytes.is_empty() {
            return Ok(FoldedB2B::Direct(source));
        }
        let bytes_representations = self.get_bytes_representations(inner_shape)?;
        for idx in (0..self.bytes_to_bytes.len()).rev() {
            if let SourceStep::Strip { prefix, suffix } = self.bytes_to_bytes[idx].source_step() {
                source = source.strip(prefix, suffix)?;
            } else {
                return Ok(FoldedB2B::ReadAndFold {
                    source,
                    bytes_representations,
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
        from_idx: usize,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ByteSource<'a>, CodecError> {
        let steps: smallvec::SmallVec<[SourceStep; 2]> = (0..=from_idx)
            .map(|i| self.bytes_to_bytes[i].source_step())
            .collect();
        let inner_materialize = steps.iter().position(|step| {
            !matches!(step, SourceStep::Strip { .. } | SourceStep::RangeDecode(_))
        });

        let rem_end = if let Some(inner_mat) = inner_materialize {
            for idx in (inner_mat..=from_idx).rev() {
                if let SourceStep::Strip { prefix, suffix } = &steps[idx] {
                    let len = bytes.len() as u64;
                    let stripped_len = prefix
                        .checked_add(*suffix)
                        .and_then(|strip| len.checked_sub(strip))
                        .ok_or_else(|| {
                            CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                                ByteRange::FromStart(*prefix, None),
                                len,
                            ))
                        })?;
                    let start = usize::try_from(*prefix).unwrap();
                    let end = usize::try_from(*prefix + stripped_len).unwrap();
                    bytes = bytes.slice(start..end);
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
        for (idx, step) in steps.into_iter().enumerate().take(rem_end).rev() {
            if let SourceStep::Strip { prefix, suffix } = step {
                source = source.strip(prefix, suffix)?;
            } else if let SourceStep::RangeDecode(decoder) = step {
                let Reads::Present { mut slices, .. } =
                    source.read_inline(&[ByteRange::FromStart(0, None)], false)?
                else {
                    return Err(CodecError::Other(
                        "expected in-memory bytes for range decoder".to_string(),
                    ));
                };
                let encoded = slices.pop().ok_or_else(|| {
                    CodecError::Other("expected single slice for range decoder".to_string())
                })?;
                source = ByteSource::range_decoded(encoded, decoder, bytes_representations[idx])?;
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
        match self.fold_b2b_source(source, inner_shape)? {
            FoldedB2B::Direct(inner_source) => {
                self.array_to_bytes
                    .clone()
                    .plan_decode(inner_source, inner_shape, request, options)
            }
            FoldedB2B::ReadAndFold {
                source,
                bytes_representations,
                from_idx,
            } => {
                request.indexer.validate(inner_shape)?;
                let shape_owned: ChunkShape = inner_shape.to_vec();
                let hint = whole_chunk_hint(&*self.array_to_bytes, inner_shape);
                let options = *options;
                Ok(Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, ctx| {
                        let Reads::Present { mut slices, .. } = reads else {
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
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "expected whole-chunk read slice for bytes-to-bytes decode"
                                    .to_string(),
                            )
                        })?;
                        let inner_source = self.finish_b2b_fold(
                            raw,
                            &bytes_representations,
                            from_idx,
                            &options,
                            ctx.resources(),
                        )?;
                        let next = self.array_to_bytes.clone().plan_decode(
                            inner_source,
                            &shape_owned,
                            request,
                            &options,
                        )?;
                        Ok(next.into_outcome())
                    },
                )
                .with_hint(hint))
            }
        }
    }

    /// Wrap an inner [`PreparedDecoder`] with `array_to_array`, returning a [`MissingDecoder`]
    /// for the outer data type and fill value if the chunk is known to be missing.
    fn wrap_prepared_a2a(
        &self,
        inner: Arc<dyn PreparedDecoder>,
        array_representations: ArrayRepresentations,
    ) -> Arc<dyn PreparedDecoder> {
        if self.array_to_array.is_empty() {
            return inner;
        }
        if inner.exists() == Some(false) {
            return Arc::new(MissingDecoder::new(
                self.data_type().clone(),
                self.fill_value().cloned(),
                &array_representations[0].0,
            ));
        }
        Arc::new(ArrayToArrayPreparedDecoder {
            array_to_array: self.array_to_array.clone(),
            array_representations,
            inner,
        })
    }

    /// Validate `element_indices`, verify subchunk support at `level`, and map `(shape,
    /// element_indices)` through `self.array_to_array`.
    ///
    /// Rejects non-invertible (missing element mapping) and non-rectangular (unrepresentable
    /// chunk-local subchunk grid) array-to-array mappings with
    /// [`CodecError::UnsupportedEncodedSubchunk`].
    fn map_subchunk_element(
        &self,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
    ) -> Result<(ChunkShape, ArrayIndices), CodecError> {
        validate_chunk_element_indices(shape, element_indices)?;
        let Some(subchunking) = self.array_to_bytes.as_subchunking() else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        if subchunking.subchunk_codecs().len() <= level {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        if self.array_to_array.is_empty() {
            return Ok((shape.to_vec(), ArrayIndices::from(element_indices)));
        }

        let mut shapes = Vec::with_capacity(self.array_to_array.len() + 1);
        shapes.push(shape.to_vec());
        let mut mapped_indices = ArrayIndices::from(element_indices);
        for codec in &self.array_to_array {
            let cur_shape = shapes.last().expect("shapes is non-empty");
            let Some(next_indices) = codec.encoded_element_indices(cur_shape, &mapped_indices)?
            else {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            };
            shapes.push(codec.encoded_shape(cur_shape)?);
            mapped_indices = next_indices;
        }

        let inner_shape = shapes.last().expect("shapes is non-empty");
        let inner_chunk_grid = ChunkGrid::new(SingleChunkGrid::new(inner_shape));
        let encoded_grids = subchunking
            .decoded_subchunk_grids(ChunkGridDecodedRef::Array(&inner_chunk_grid))
            .map_err(|err| CodecError::Other(err.to_string()))?;
        match encoded_grids.get(level) {
            Some(ChunkGridDecoded::Array(grid)) => {
                let mut decoded_grid = grid.clone();
                for (codec, decoded_shape) in self
                    .array_to_array
                    .iter()
                    .rev()
                    .zip(shapes.iter().rev().skip(1))
                {
                    let Some(next) =
                        codec.decoded_local_subchunk_grid(decoded_shape, &decoded_grid)?
                    else {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    };
                    decoded_grid = next;
                }
            }
            Some(ChunkGridDecoded::ChunkLocal) => {}
            Some(ChunkGridDecoded::None) | None => {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            }
        }

        Ok((inner_shape.clone(), mapped_indices))
    }

    /// Create a new bound codec chain from already-bound codecs.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if adjacent array codecs have mismatched data types or fill values.
    pub fn new(
        array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
        array_to_bytes: Arc<dyn ArrayToBytesCodecTraits>,
        bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
    ) -> Result<Self, CodecCreateError> {
        for pair in array_to_array.windows(2) {
            if pair[0].encoded_data_type() != pair[1].data_type() {
                return Err(CodecCreateError::Other(format!(
                    "adjacent array-to-array codecs have mismatched data types: {:?} != {:?}",
                    pair[0].encoded_data_type(),
                    pair[1].data_type(),
                )));
            }
            if pair[0].encoded_fill_value() != pair[1].fill_value() {
                return Err(CodecCreateError::Other(
                    "adjacent array-to-array codecs have mismatched fill values".to_string(),
                ));
            }
        }
        if let Some(last) = array_to_array.last() {
            if last.encoded_data_type() != array_to_bytes.data_type() {
                return Err(CodecCreateError::Other(format!(
                    "array-to-array codec encoded data type {:?} does not match array-to-bytes data type {:?}",
                    last.encoded_data_type(),
                    array_to_bytes.data_type(),
                )));
            }
            if last.encoded_fill_value() != array_to_bytes.fill_value() {
                return Err(CodecCreateError::Other(
                    "array-to-array codec encoded fill value does not match array-to-bytes fill value"
                        .to_string(),
                ));
            }
        }
        Ok(Self {
            array_to_array,
            array_to_bytes,
            bytes_to_bytes,
        })
    }
}

impl zarrs_plugin::ExtensionName for CodecChain {
    fn name(&self, _version: zarrs_plugin::ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        // CodecChain is an internal type and does not have a serialization name
        None
    }
}

impl CodecTraits for CodecChain {
    /// Returns [`None`] since a codec chain does not have standard codec metadata.
    ///
    /// [`CodecChain::create_metadatas()`] calls [`CodecTraits::configuration()`] for each codec in the chain.
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        None
    }
}

impl UnboundArrayToBytesCodecTraits for CodecChain {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        Ok(CodecChain::with_context(
            self,
            data_type,
            fill_value,
            codec_specific_options,
        )?)
    }
}

fn indexer_matches_subset(indexer: &PlanIndexer<'_>, expected: &ArraySubset) -> bool {
    indexer.as_array_subset().is_some_and(|subset| {
        subset.start() == expected.start() && subset.shape().as_ref() == expected.shape()
    })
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

    fn subchunk_codecs(&self) -> Vec<Arc<dyn ArrayToBytesCodecTraits>> {
        self.array_to_bytes
            .as_subchunking()
            .map_or_else(Vec::new, |codec| codec.subchunk_codecs())
    }

    fn decode_subchunk(
        &self,
        level: usize,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
        encoded: &EncodedSubchunk,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'static>, CodecError> {
        validate_chunk_subset(chunk_shape, decoded_subset)?;
        let Some(subchunking) = self.array_to_bytes.as_subchunking() else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        if subchunking.subchunk_codecs().len() <= level {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        if decoded_subset.is_empty() {
            return Err(CodecError::Other(format!(
                "subset {decoded_subset} is empty and cannot be an exact subchunk"
            )));
        }
        if self.array_to_array.is_empty() {
            return subchunking.decode_subchunk(
                level,
                chunk_shape,
                decoded_subset,
                encoded,
                options,
                resources,
            );
        }

        let mut cur_shape = chunk_shape.to_vec();
        let mut cur_subset = decoded_subset.clone();
        let mut post_steps: Vec<(&dyn ArrayToArrayCodecTraits, ChunkShape)> = Vec::new();
        for codec in &self.array_to_array {
            let Some(next_subset) = codec.encoded_subset(&cur_shape, &cur_subset)? else {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            };
            let plan = codec.plan_decode_request(
                &cur_shape,
                DecodeRequest {
                    indexer: PlanIndexer::Subset(cur_subset.clone()),
                    target: TaskTarget::Value,
                },
            )?;
            match plan {
                ArrayToArrayDecodePlan::PassThrough(req) => {
                    if !indexer_matches_subset(&req.indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                }
                ArrayToArrayDecodePlan::Subarray {
                    encoded_indexer,
                    decoded_shape,
                    ..
                } => {
                    if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                    post_steps.push((codec.as_ref(), decoded_shape));
                }
                ArrayToArrayDecodePlan::Whole(_) | ArrayToArrayDecodePlan::Mapped { .. } => {
                    return Err(CodecError::UnsupportedEncodedSubchunk);
                }
            }
            cur_shape = codec.encoded_shape(&cur_shape)?;
            cur_subset = next_subset;
        }

        let mut bytes = subchunking.decode_subchunk(
            level,
            &cur_shape,
            &cur_subset,
            encoded,
            options,
            resources,
        )?;
        for (codec, decoded_shape) in post_steps.into_iter().rev() {
            bytes = codec
                .decode(bytes, &decoded_shape, options, resources)?
                .into_owned();
        }
        Ok(bytes)
    }

    fn encode_subchunk(
        &self,
        level: usize,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
        bytes: ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<EncodedSubchunk, CodecError> {
        validate_chunk_subset(chunk_shape, decoded_subset)?;
        let Some(subchunking) = self.array_to_bytes.as_subchunking() else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        if subchunking.subchunk_codecs().len() <= level {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        if decoded_subset.is_empty() {
            return Err(CodecError::Other(format!(
                "subset {decoded_subset} is empty and cannot be an exact subchunk"
            )));
        }
        bytes.validate(decoded_subset.num_elements(), self.data_type())?;
        if self.array_to_array.is_empty() {
            return subchunking.encode_subchunk(
                level,
                chunk_shape,
                decoded_subset,
                bytes,
                options,
                resources,
            );
        }

        let mut cur_shape = chunk_shape.to_vec();
        let mut cur_subset = decoded_subset.clone();
        let mut cur_bytes = bytes;
        for codec in &self.array_to_array {
            if !codec.supports_partial_encode() {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            }
            let Some(next_subset) = codec.encoded_subset(&cur_shape, &cur_subset)? else {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            };
            match codec
                .plan_partial_encode_request(&cur_shape, PlanIndexer::Subset(cur_subset.clone()))?
            {
                ArrayToArrayEncodePlan::PassThrough(encoded_indexer) => {
                    if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                }
                ArrayToArrayEncodePlan::Transform {
                    encoded_indexer,
                    fragment_shape,
                } => {
                    if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                    cur_bytes = codec.encode(cur_bytes, &fragment_shape, options, resources)?;
                }
                ArrayToArrayEncodePlan::Unmapped(_) => {
                    return Err(CodecError::UnsupportedEncodedSubchunk);
                }
            }
            cur_shape = codec.encoded_shape(&cur_shape)?;
            cur_subset = next_subset;
        }

        subchunking.encode_subchunk(
            level,
            &cur_shape,
            &cur_subset,
            cur_bytes,
            options,
            resources,
        )
    }
}

impl ArrayToBytesCodecTraits for CodecChainBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        self.array_to_bytes.as_subchunking().map(|_| self as _)
    }

    fn supports_ranged_whole_decode(&self) -> bool {
        self.bytes_to_bytes.is_empty() && self.array_to_bytes.supports_ranged_whole_decode()
    }

    fn encode<'a>(
        &self,
        mut bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        bytes.validate(shape.iter().map(|v| v.get()).product(), self.data_type())?;

        let mut shape = ChunkShape::from(shape.to_vec());

        // array->array
        for codec in &self.array_to_array {
            bytes = codec.encode(bytes, &shape, options, resources)?;
            shape = codec.encoded_shape(&shape)?;
        }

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

    fn encode_payload<'a>(
        &self,
        mut bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<BytePayload<'a>, CodecError> {
        bytes.validate(shape.iter().map(|v| v.get()).product(), self.data_type())?;

        let mut shape = ChunkShape::from(shape.to_vec());

        // array->array
        for codec in &self.array_to_array {
            bytes = codec.encode(bytes, &shape, options, resources)?;
            shape = codec.encoded_shape(&shape)?;
        }

        // array->bytes
        if self.bytes_to_bytes.is_empty() {
            return self
                .array_to_bytes
                .encode_payload(bytes, &shape, options, resources);
        }

        let mut bytes = self
            .array_to_bytes
            .encode(bytes, &shape, options, resources)?;

        // bytes->bytes
        for codec in &self.bytes_to_bytes {
            bytes = codec.encode(bytes, options, resources)?;
        }

        Ok(BytePayload::Single(bytes))
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let array_representations = self.get_array_representations(shape)?;
        self.decode_from(0, &array_representations, bytes, options, resources)
    }

    fn decode_into(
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
            return decode_into_array_bytes_target(&bytes, output_target);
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

    fn create_incremental_encoder(
        self: Arc<Self>,
        shape: &[NonZeroU64],
        capabilities: StreamCapabilities,
        options: &CodecOptions,
    ) -> Result<Option<Box<dyn IncrementalEncoder>>, CodecError> {
        if !self.bytes_to_bytes.is_empty() {
            return Ok(None);
        }
        if self.array_to_array.is_empty() {
            return self.array_to_bytes.clone().create_incremental_encoder(
                shape,
                capabilities,
                options,
            );
        }
        if !self
            .array_to_array
            .iter()
            .all(|codec| codec.supports_partial_encode())
        {
            return Ok(None);
        }
        let Some(subchunking) = self.array_to_bytes.as_subchunking() else {
            return Ok(None);
        };

        let mut shapes = Vec::with_capacity(self.array_to_array.len() + 1);
        shapes.push(shape.to_vec());
        for codec in &self.array_to_array {
            let cur_shape = shapes.last().expect("shapes is non-empty");
            shapes.push(codec.encoded_shape(cur_shape)?);
        }
        let inner_shape = shapes.last().expect("shapes is non-empty");

        let inner_chunk_grid = ChunkGrid::new(SingleChunkGrid::new(inner_shape));
        let encoded_grids = subchunking
            .decoded_subchunk_grids(ChunkGridDecodedRef::Array(&inner_chunk_grid))
            .map_err(|err| CodecError::Other(err.to_string()))?;
        let Some(ChunkGridDecoded::Array(encoded_grid)) = encoded_grids.into_iter().next() else {
            return Ok(None);
        };

        let mut decoded_grid = encoded_grid.clone();
        for (codec, cur_shape) in self
            .array_to_array
            .iter()
            .rev()
            .zip(shapes.iter().rev().skip(1))
        {
            let Some(next) = codec.decoded_local_subchunk_grid(cur_shape, &decoded_grid)? else {
                return Ok(None);
            };
            decoded_grid = next;
        }

        // Probe the first subchunk with the partial-encode planner so codecs returning
        // `Unmapped` or non-rectangular subsets are rejected up front.
        let probe_indices = vec![0u64; decoded_grid.dimensionality()];
        if let Some(probe_subset) = decoded_grid.subset(&probe_indices)? {
            let mut cur_subset = probe_subset;
            for (codec, cur_shape) in self.array_to_array.iter().zip(&shapes) {
                let Some(next_subset) = codec.encoded_subset(cur_shape, &cur_subset)? else {
                    return Ok(None);
                };
                match codec
                    .plan_partial_encode_request(cur_shape, PlanIndexer::Subset(cur_subset))?
                {
                    ArrayToArrayEncodePlan::PassThrough(encoded_indexer)
                    | ArrayToArrayEncodePlan::Transform {
                        encoded_indexer, ..
                    } => {
                        if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                            return Ok(None);
                        }
                    }
                    ArrayToArrayEncodePlan::Unmapped(_) => return Ok(None),
                }
                cur_subset = next_subset;
            }
            if encoded_grid.exact_chunk_indices(&cur_subset)?.is_none() {
                return Ok(None);
            }
        }

        let Some(inner) = self.array_to_bytes.clone().create_incremental_encoder(
            inner_shape,
            capabilities,
            options,
        )?
        else {
            return Ok(None);
        };

        Ok(Some(Box::new(ArrayToArrayIncrementalEncoder {
            array_to_array: self.array_to_array.clone(),
            shapes,
            decoded_grid,
            encoded_grid,
            options: *options,
            inner,
        })))
    }

    fn plan_decode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self.array_to_array.is_empty() {
            // Preserve zero-copy deferred bytes-to-bytes `decode_into` on whole-chunk reads when
            // no outer checksum strip would be bypassed.
            if !self.bytes_to_bytes.is_empty()
                && request.indexer.is_whole(shape)
                && !matches!(
                    self.bytes_to_bytes.last().map(|c| c.source_step()),
                    Some(SourceStep::Strip { .. })
                )
            {
                return plan_decode_whole(self, source, shape, request, options);
            }
            return self.plan_decode_inner(source, shape, request, options);
        }
        if request.indexer.is_whole(shape)
            && !matches!(
                self.bytes_to_bytes.last().map(|c| c.source_step()),
                Some(SourceStep::Strip { .. })
            )
        {
            return plan_decode_whole(self, source, shape, request, options);
        }
        let array_representations = self.get_array_representations(shape)?;
        let inner_shape = array_representations[self.array_to_array.len()].0.clone();
        let a2a = self.array_to_array.clone();
        plan_decode_through_a2a(
            &a2a,
            &array_representations,
            request,
            options,
            |inner_req| self.plan_decode_inner(source, &inner_shape, inner_req, options),
        )
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            return self
                .array_to_bytes
                .clone()
                .prepare_decode(source, shape, options);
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
        match self.fold_b2b_source(source, &inner_shape)? {
            FoldedB2B::Direct(inner_source) => {
                match self.array_to_bytes.clone().prepare_decode(
                    inner_source,
                    &inner_shape,
                    options,
                )? {
                    PrepareDecode::Ready(prepared) => Ok(PrepareDecode::Ready(
                        self.wrap_prepared_a2a(prepared, array_representations),
                    )),
                    PrepareDecode::Plan(task) => {
                        if self.array_to_array.is_empty() {
                            Ok(PrepareDecode::Plan(task))
                        } else {
                            Ok(PrepareDecode::Plan(task.map(move |val| {
                                if let TaskValue::Prepared(inner) = val {
                                    TaskValue::Prepared(
                                        self.wrap_prepared_a2a(inner, array_representations),
                                    )
                                } else {
                                    val
                                }
                            })))
                        }
                    }
                }
            }
            FoldedB2B::ReadAndFold {
                source,
                bytes_representations,
                from_idx,
            } => {
                let outer_shape: ChunkShape = shape.to_vec();
                let hint = whole_chunk_hint(&*self, shape);
                let options = *options;
                let task = Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, ctx| {
                        let Reads::Present { mut slices, .. } = reads else {
                            let prepared: Arc<dyn PreparedDecoder> = Arc::new(MissingDecoder::new(
                                self.data_type().clone(),
                                self.fill_value().cloned(),
                                &outer_shape,
                            ));
                            return Ok(Outcome::Value(TaskValue::Prepared(prepared)));
                        };
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "expected whole-chunk read slice for bytes-to-bytes prepare"
                                    .to_string(),
                            )
                        })?;
                        let inner_source = self.finish_b2b_fold(
                            raw,
                            &bytes_representations,
                            from_idx,
                            &options,
                            ctx.resources(),
                        )?;
                        match self.array_to_bytes.clone().prepare_decode(
                            inner_source,
                            &inner_shape,
                            &options,
                        )? {
                            PrepareDecode::Ready(prepared) => {
                                Ok(Outcome::Value(TaskValue::Prepared(
                                    self.wrap_prepared_a2a(prepared, array_representations),
                                )))
                            }
                            PrepareDecode::Plan(task) => {
                                if self.array_to_array.is_empty() {
                                    Ok(Outcome::Next(Box::new(task)))
                                } else {
                                    Ok(Outcome::Next(Box::new(task.map(move |val| {
                                        if let TaskValue::Prepared(inner) = val {
                                            TaskValue::Prepared(
                                                self.wrap_prepared_a2a(
                                                    inner,
                                                    array_representations,
                                                ),
                                            )
                                        } else {
                                            val
                                        }
                                    }))))
                                }
                            }
                        }
                    },
                )
                .with_hint(hint);
                Ok(PrepareDecode::Plan(task))
            }
        }
    }

    fn supports_partial_encode(&self) -> bool {
        self.bytes_to_bytes.is_empty()
            && self.array_to_bytes.supports_partial_encode()
            && self
                .array_to_array
                .iter()
                .all(|codec| codec.supports_partial_encode())
    }

    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if self.array_to_array.is_empty() && self.bytes_to_bytes.is_empty() {
            return self
                .array_to_bytes
                .clone()
                .plan_partial_encode(source, shape, request, options);
        }
        if !self.bytes_to_bytes.is_empty()
            || !self
                .array_to_array
                .iter()
                .all(|codec| codec.supports_partial_encode())
        {
            return plan_partial_encode_whole(self, source, shape, request, options);
        }

        request.indexer.validate(shape)?;
        request
            .bytes
            .validate(request.indexer.as_indexer().len(), self.data_type())?;

        let array_representations = self.get_array_representations(shape)?;
        let PartialEncodeRequest {
            indexer,
            bytes,
            state,
            mode,
        } = request;

        let mut cur_indexer = indexer;
        let mut pre_steps: smallvec::SmallVec<[(Arc<dyn ArrayToArrayCodecTraits>, ChunkShape); 2]> =
            smallvec::SmallVec::new();
        for (idx, codec) in self.array_to_array.iter().enumerate() {
            let shape_i = &array_representations[idx].0;
            match codec.plan_partial_encode_request(shape_i, cur_indexer)? {
                ArrayToArrayEncodePlan::PassThrough(next_indexer) => {
                    cur_indexer = next_indexer;
                }
                ArrayToArrayEncodePlan::Transform {
                    encoded_indexer,
                    fragment_shape,
                } => {
                    pre_steps.push((Arc::clone(codec), fragment_shape));
                    cur_indexer = encoded_indexer;
                }
                ArrayToArrayEncodePlan::Unmapped(unmapped_indexer) => {
                    return self.plan_partial_encode_from_a2a(
                        source,
                        idx,
                        array_representations,
                        pre_steps,
                        unmapped_indexer,
                        bytes,
                        mode,
                        options,
                    );
                }
            }
        }

        let inner_state = state
            .and_then(|s| s.downcast::<ArrayToArrayEncodeState>())
            .map(|s| s.inner);
        let inner_shape = array_representations[self.array_to_array.len()].0.clone();

        if pre_steps.is_empty() {
            let inner_req = PartialEncodeRequest {
                indexer: cur_indexer,
                bytes,
                state: inner_state,
                mode,
            };
            let inner_task = self.array_to_bytes.clone().plan_partial_encode(
                source,
                &inner_shape,
                inner_req,
                options,
            )?;
            if mode == PartialWriteMode::ReturnBytes {
                return Ok(inner_task);
            }
            return Ok(wrap_a2a_encode_state(
                inner_task,
                self.array_to_array.clone(),
                array_representations,
            ));
        }

        let options = *options;
        let hint = StepHint {
            compute_bytes: bytes.size() as u64,
        };
        Ok(Task::compute(move |ctx| {
            let mut encoded_bytes = bytes;
            for (codec, fragment_shape) in pre_steps {
                encoded_bytes =
                    codec.encode(encoded_bytes, &fragment_shape, &options, ctx.resources())?;
            }
            let inner_req = PartialEncodeRequest {
                indexer: cur_indexer,
                bytes: encoded_bytes,
                state: inner_state,
                mode,
            };
            let inner_task = self.array_to_bytes.clone().plan_partial_encode(
                source,
                &inner_shape,
                inner_req,
                &options,
            )?;
            if mode == PartialWriteMode::ReturnBytes {
                return Ok(inner_task.into_outcome());
            }
            Ok(wrap_a2a_encode_state(
                inner_task,
                self.array_to_array.clone(),
                array_representations,
            )
            .into_outcome())
        })
        .with_hint(hint))
    }

    fn plan_locate_subchunk<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let (inner_shape, mapped_indices) =
            self.map_subchunk_element(shape, level, element_indices)?;
        match self.fold_b2b_source(source, &inner_shape)? {
            FoldedB2B::Direct(inner_source) => self.array_to_bytes.clone().plan_locate_subchunk(
                inner_source,
                &inner_shape,
                level,
                &mapped_indices,
                options,
            ),
            FoldedB2B::ReadAndFold {
                source,
                bytes_representations,
                from_idx,
            } => {
                let hint = whole_chunk_hint(&*self.array_to_bytes, &inner_shape);
                let options = *options;
                Ok(Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, ctx| {
                        let Reads::Present { mut slices, .. } = reads else {
                            return Ok(Outcome::Value(TaskValue::SubchunkLocation(None)));
                        };
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "expected whole-chunk read slice for encoded subchunk lookup"
                                    .to_string(),
                            )
                        })?;
                        let inner_source = self.finish_b2b_fold(
                            raw,
                            &bytes_representations,
                            from_idx,
                            &options,
                            ctx.resources(),
                        )?;
                        Ok(self
                            .array_to_bytes
                            .clone()
                            .plan_locate_subchunk(
                                inner_source,
                                &inner_shape,
                                level,
                                &mapped_indices,
                                &options,
                            )?
                            .into_outcome())
                    },
                )
                .with_hint(hint))
            }
        }
    }

    fn plan_store_encoded_subchunk<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        encoded: Option<CowBytes<'a>>,
        mode: PartialWriteMode,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let (inner_shape, mapped_indices) =
            self.map_subchunk_element(shape, level, element_indices)?;
        if self.bytes_to_bytes.is_empty() {
            return self.array_to_bytes.clone().plan_store_encoded_subchunk(
                source,
                &inner_shape,
                level,
                &mapped_indices,
                encoded,
                mode,
                options,
            );
        }

        let bytes_representations = self.get_bytes_representations(&inner_shape)?;
        let hint = whole_chunk_hint(&*self.array_to_bytes, &inner_shape);
        let options = *options;
        Ok(Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, ctx| {
                let inner_source = match reads {
                    Reads::Missing => {
                        if encoded.is_none() {
                            return Ok(Outcome::done());
                        }
                        ByteSource::missing()
                    }
                    Reads::Present { mut slices, .. } => {
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "expected whole-chunk read slice for encoded subchunk write"
                                    .to_string(),
                            )
                        })?;
                        let decoded = self.decode_bytes_to_bytes(
                            raw,
                            &bytes_representations,
                            0..self.bytes_to_bytes.len(),
                            &options,
                            ctx.resources(),
                        )?;
                        ByteSource::memory(decoded)
                    }
                };
                let inner_task = self.array_to_bytes.clone().plan_store_encoded_subchunk(
                    inner_source,
                    &inner_shape,
                    level,
                    &mapped_indices,
                    encoded,
                    PartialWriteMode::ReturnBytes,
                    &options,
                )?;
                Ok(inner_task
                    .then(move |val, finish_ctx| {
                        let updated = match val {
                            TaskValue::None => None,
                            TaskValue::Payload(payload) => Some(payload.into_contiguous()),
                            other => {
                                return Err(CodecError::Other(format!(
                                    "encoded subchunk update returned unexpected value: {other:?}"
                                )));
                            }
                        };
                        let mut bytes = match updated {
                            Some(bytes) => bytes,
                            None => {
                                if mode == PartialWriteMode::ReturnBytes {
                                    return Ok(Outcome::done());
                                }
                                if !options.store_empty_chunks() {
                                    return Ok(Outcome::write_op(WriteOp::Erase));
                                }
                                let fill_value = self
                                    .array_to_bytes
                                    .fill_value()
                                    .ok_or(CodecError::UndefinedFillValue)?;
                                let num_elements = inner_shape
                                    .iter()
                                    .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
                                    .ok_or("chunk element count overflows u64")?;
                                let fill_bytes = ArrayBytes::new_fill_value(
                                    self.array_to_bytes.data_type(),
                                    num_elements,
                                    fill_value,
                                )?;
                                self.array_to_bytes.encode(
                                    fill_bytes,
                                    &inner_shape,
                                    &options,
                                    finish_ctx.resources(),
                                )?
                            }
                        };
                        for codec in &self.bytes_to_bytes {
                            bytes = codec.encode(bytes, &options, finish_ctx.resources())?;
                        }
                        let payload = BytePayload::Single(bytes);
                        Ok(if mode == PartialWriteMode::ReturnBytes {
                            Outcome::Value(TaskValue::Payload(payload))
                        } else {
                            Outcome::write_op(WriteOp::Set(payload))
                        })
                    })
                    .into_outcome())
            },
        )
        .with_hint(hint))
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

        let array_representations = self.get_array_representations(shape)?;
        let bytes_representations = self.get_bytes_representations(
            &array_representations
                .last()
                .expect("array representations is non-empty")
                .0,
        )?;

        // bytes->bytes
        for (codec, bytes_representation) in std::iter::zip(
            self.bytes_to_bytes.iter().rev(),
            bytes_representations.iter().rev().skip(1),
        ) {
            let recommended_concurrency = &codec.recommended_concurrency(bytes_representation)?;
            concurrency_min = std::cmp::min(concurrency_min, recommended_concurrency.min());
            concurrency_max = std::cmp::max(concurrency_max, recommended_concurrency.max());
        }

        let recommended_concurrency = self
            .array_to_bytes
            .recommended_concurrency(&array_representations.last().unwrap().0)?;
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

/// Incremental encoder adapter that maps decoded subchunk indices and bytes through outer
/// array-to-array codecs before delegating to an inner subchunking [`IncrementalEncoder`].
#[derive(Debug)]
struct ArrayToArrayIncrementalEncoder {
    array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
    shapes: Vec<ChunkShape>,
    decoded_grid: ChunkGrid,
    encoded_grid: ChunkGrid,
    options: CodecOptions,
    inner: Box<dyn IncrementalEncoder>,
}

impl ArrayToArrayIncrementalEncoder {
    fn decoded_subset(&self, subchunk_indices: &[u64]) -> Result<ArraySubset, CodecError> {
        self.decoded_grid.subset(subchunk_indices)?.ok_or_else(|| {
            CodecError::Other(format!(
                "subchunk indices {subchunk_indices:?} are out of bounds for subchunk grid {:?}",
                self.decoded_grid.grid_shape()
            ))
        })
    }

    fn map_decoded_indices(
        &self,
        subchunk_indices: &[u64],
    ) -> Result<(ArraySubset, ArrayIndices), CodecError> {
        let decoded_subset = self.decoded_subset(subchunk_indices)?;
        let mut cur_subset = decoded_subset.clone();
        for (codec, cur_shape) in self.array_to_array.iter().zip(&self.shapes) {
            let Some(next_subset) = codec.encoded_subset(cur_shape, &cur_subset)? else {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            };
            cur_subset = next_subset;
        }
        let Some(encoded_indices) = self.encoded_grid.exact_chunk_indices(&cur_subset)? else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        Ok((decoded_subset, encoded_indices))
    }
}

impl IncrementalEncoder for ArrayToArrayIncrementalEncoder {
    fn prefix(&self) -> Option<BytePayload<'static>> {
        self.inner.prefix()
    }

    fn part_alignment(&self) -> u64 {
        self.inner.part_alignment()
    }

    fn subchunk_shape(&self, subchunk_indices: &[u64]) -> Result<ChunkShape, CodecError> {
        let subset = self.decoded_subset(subchunk_indices)?;
        subset.chunk_shape().ok_or_else(|| {
            CodecError::Other(format!(
                "subchunk indices {subchunk_indices:?} correspond to an empty subchunk"
            ))
        })
    }

    fn subchunk_plan(&self) -> Option<SubchunkPlan> {
        let inner_plan = self.inner.subchunk_plan()?;
        let num_subchunks = self
            .decoded_grid
            .grid_shape()
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))?;
        let mut by_encoded: Vec<Option<PlannedSubchunk>> = vec![None; num_subchunks];
        for linear in 0..num_subchunks {
            let decoded_indices = unravel_index(linear as u64, self.decoded_grid.grid_shape())?;
            let (decoded_subset, encoded_indices) =
                self.map_decoded_indices(&decoded_indices).ok()?;
            let enc_linear = ravel_indices(&encoded_indices, self.encoded_grid.grid_shape())?;
            let enc_slot = usize::try_from(enc_linear).ok()?;
            *by_encoded.get_mut(enc_slot)? = Some(PlannedSubchunk {
                indices: decoded_indices,
                subset: decoded_subset,
            });
        }
        let mut decoded_subchunks = Vec::with_capacity(inner_plan.subchunks.len());
        for enc_planned in inner_plan.subchunks {
            let enc_linear = ravel_indices(&enc_planned.indices, self.encoded_grid.grid_shape())?;
            let enc_slot = usize::try_from(enc_linear).ok()?;
            let decoded = by_encoded.get_mut(enc_slot)?.take()?;
            decoded_subchunks.push(decoded);
        }
        Some(SubchunkPlan::new(decoded_subchunks, inner_plan.ordered))
    }

    fn recommended_subchunk_concurrency(&self) -> Result<RecommendedConcurrency, CodecError> {
        self.inner.recommended_subchunk_concurrency()
    }

    fn encode_subchunk(
        &self,
        subchunk_indices: &[u64],
        bytes: ArrayBytes<'_>,
        resources: &ComputeResources,
    ) -> Result<Option<BytePayload<'static>>, CodecError> {
        let decoded_subset = self.decoded_subset(subchunk_indices)?;
        bytes.validate(
            decoded_subset.num_elements(),
            self.array_to_array[0].data_type(),
        )?;

        let mut cur_subset = decoded_subset;
        let mut cur_bytes = bytes;
        for (codec, cur_shape) in self.array_to_array.iter().zip(&self.shapes) {
            let Some(next_subset) = codec.encoded_subset(cur_shape, &cur_subset)? else {
                return Err(CodecError::UnsupportedEncodedSubchunk);
            };
            match codec.plan_partial_encode_request(cur_shape, PlanIndexer::Subset(cur_subset))? {
                ArrayToArrayEncodePlan::PassThrough(encoded_indexer) => {
                    if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                }
                ArrayToArrayEncodePlan::Transform {
                    encoded_indexer,
                    fragment_shape,
                } => {
                    if !indexer_matches_subset(&encoded_indexer, &next_subset) {
                        return Err(CodecError::UnsupportedEncodedSubchunk);
                    }
                    cur_bytes =
                        codec.encode(cur_bytes, &fragment_shape, &self.options, resources)?;
                }
                ArrayToArrayEncodePlan::Unmapped(_) => {
                    return Err(CodecError::UnsupportedEncodedSubchunk);
                }
            }
            cur_subset = next_subset;
        }

        let Some(encoded_indices) = self.encoded_grid.exact_chunk_indices(&cur_subset)? else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        self.inner
            .encode_subchunk(&encoded_indices, cur_bytes, resources)
    }

    fn validate_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        encoded: &EncodedSubchunk,
    ) -> Result<(), CodecError> {
        let (_decoded_subset, encoded_indices) = self.map_decoded_indices(subchunk_indices)?;
        self.inner
            .validate_encoded_subchunk(&encoded_indices, encoded)
    }

    fn record_subchunk(
        &mut self,
        subchunk_indices: &[u64],
        span: Option<(u64, u64)>,
    ) -> Result<(), CodecError> {
        let (_decoded_subset, encoded_indices) = self.map_decoded_indices(subchunk_indices)?;
        self.inner.record_subchunk(&encoded_indices, span)
    }

    fn finish(
        self: Box<Self>,
        resources: &ComputeResources,
    ) -> Result<StreamEnd<'static>, CodecError> {
        self.inner.finish(resources)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use zarrs_data_type::{
        DataType, DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits,
        FillValue, FixedDataTypeTraits,
    };

    use super::*;
    use crate::ArrayToArrayCodecGeometryIdentityTraits;

    #[derive(Debug)]
    struct TestU8;
    zarrs_plugin::impl_extension_aliases!(TestU8, v3: "test_u8");

    impl DataTypeTraits for TestU8 {
        fn into_data_type(self: Arc<Self>) -> DataType {
            DataType::Fixed(self)
        }

        fn configuration(&self, _version: ZarrVersion) -> Configuration {
            Configuration::default()
        }

        fn fill_value(
            &self,
            metadata: &zarrs_metadata::FillValueMetadata,
            _version: ZarrVersion,
        ) -> Result<FillValue, DataTypeFillValueMetadataError> {
            metadata
                .as_bytes()
                .filter(|b| b.len() == 1)
                .map(FillValue::new)
                .ok_or(DataTypeFillValueMetadataError)
        }

        fn metadata_fill_value(
            &self,
            fill_value: &FillValue,
        ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
            (fill_value.size() == 1)
                .then(|| fill_value.as_ne_bytes().to_vec().into())
                .ok_or(DataTypeFillValueError)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl FixedDataTypeTraits for TestU8 {
        fn size(&self) -> usize {
            1
        }
    }

    #[derive(Debug)]
    struct TestU16;
    zarrs_plugin::impl_extension_aliases!(TestU16, v3: "test_u16");

    impl DataTypeTraits for TestU16 {
        fn into_data_type(self: Arc<Self>) -> DataType {
            DataType::Fixed(self)
        }

        fn configuration(&self, _version: ZarrVersion) -> Configuration {
            Configuration::default()
        }

        fn fill_value(
            &self,
            metadata: &zarrs_metadata::FillValueMetadata,
            _version: ZarrVersion,
        ) -> Result<FillValue, DataTypeFillValueMetadataError> {
            metadata
                .as_bytes()
                .filter(|b| b.len() == 2)
                .map(FillValue::new)
                .ok_or(DataTypeFillValueMetadataError)
        }

        fn metadata_fill_value(
            &self,
            fill_value: &FillValue,
        ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
            (fill_value.size() == 2)
                .then(|| fill_value.as_ne_bytes().to_vec().into())
                .ok_or(DataTypeFillValueError)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl FixedDataTypeTraits for TestU16 {
        fn size(&self) -> usize {
            2
        }
    }

    #[derive(Debug)]
    struct IdentityA2A {
        data_type: DataType,
        fill_value: Option<FillValue>,
        encoded_data_type: DataType,
        encoded_fill_value: Option<FillValue>,
    }

    impl ArrayCodecTraits for IdentityA2A {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn fill_value(&self) -> Option<&FillValue> {
            self.fill_value.as_ref()
        }

        fn recommended_concurrency(
            &self,
            _shape: &[NonZeroU64],
        ) -> Result<RecommendedConcurrency, CodecError> {
            Ok(RecommendedConcurrency::new_maximum(1))
        }
    }

    impl ArrayToArrayCodecGeometryIdentityTraits for IdentityA2A {}

    impl ArrayToArrayCodecTraits for IdentityA2A {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
            self
        }

        fn encoded_data_type(&self) -> &DataType {
            &self.encoded_data_type
        }

        fn encoded_fill_value(&self) -> Option<&FillValue> {
            self.encoded_fill_value.as_ref()
        }

        fn encode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(bytes)
        }

        fn decode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(bytes)
        }
    }

    #[derive(Debug)]
    struct RawA2B {
        data_type: DataType,
        fill_value: Option<FillValue>,
    }

    impl ArrayCodecTraits for RawA2B {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn fill_value(&self) -> Option<&FillValue> {
            self.fill_value.as_ref()
        }

        fn recommended_concurrency(
            &self,
            _shape: &[NonZeroU64],
        ) -> Result<RecommendedConcurrency, CodecError> {
            Ok(RecommendedConcurrency::new_maximum(1))
        }
    }

    impl ArrayToBytesCodecTraits for RawA2B {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
            self
        }

        fn encoded_representation(
            &self,
            shape: &[NonZeroU64],
        ) -> Result<BytesRepresentation, CodecError> {
            let elems: u64 = shape.iter().map(|d| d.get()).product();
            let elem_size = self.data_type.as_fixed().unwrap().size() as u64;
            Ok(BytesRepresentation::FixedSize(elems * elem_size))
        }

        fn encode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            Ok(bytes.into_fixed()?)
        }

        fn decode<'a>(
            &self,
            bytes: CowBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(ArrayBytes::Fixed(bytes))
        }
    }

    #[test]
    fn codec_chain_bound_new_validates_adjacent_codecs() {
        let u8_dt = DataType::Fixed(Arc::new(TestU8));
        let u16_dt = DataType::Fixed(Arc::new(TestU16));
        let fv0 = Some(FillValue::from(0u8));
        let fv1 = Some(FillValue::from(1u8));
        let fv16 = Some(FillValue::from(0u16));

        let a2a_u8 = Arc::new(IdentityA2A {
            data_type: u8_dt.clone(),
            fill_value: fv0.clone(),
            encoded_data_type: u8_dt.clone(),
            encoded_fill_value: fv0.clone(),
        });
        let a2a_u16 = Arc::new(IdentityA2A {
            data_type: u16_dt.clone(),
            fill_value: fv16.clone(),
            encoded_data_type: u16_dt.clone(),
            encoded_fill_value: fv16.clone(),
        });
        let a2a_u8_fv1 = Arc::new(IdentityA2A {
            data_type: u8_dt.clone(),
            fill_value: fv1.clone(),
            encoded_data_type: u8_dt.clone(),
            encoded_fill_value: fv1.clone(),
        });
        let a2b_u8 = Arc::new(RawA2B {
            data_type: u8_dt.clone(),
            fill_value: fv0.clone(),
        });
        let a2b_u16 = Arc::new(RawA2B {
            data_type: u16_dt,
            fill_value: fv16,
        });
        let a2b_u8_fv1 = Arc::new(RawA2B {
            data_type: u8_dt,
            fill_value: fv1,
        });

        // Valid chain round-trips cleanly.
        let chain = CodecChainBound::new(vec![a2a_u8.clone()], a2b_u8.clone(), vec![]).unwrap();
        let shape = [NonZeroU64::new(4).unwrap()];
        let encoded = chain
            .encode(
                ArrayBytes::from(vec![1u8, 2, 3, 4]),
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = chain
            .decode(
                encoded,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(decoded, ArrayBytes::from(vec![1u8, 2, 3, 4]));

        // Mismatched a2a -> a2a data types or fill values fail.
        assert!(
            CodecChainBound::new(vec![a2a_u8.clone(), a2a_u16], a2b_u16.clone(), vec![]).is_err()
        );
        assert!(
            CodecChainBound::new(vec![a2a_u8.clone(), a2a_u8_fv1], a2b_u8_fv1.clone(), vec![])
                .is_err()
        );

        // Mismatched a2a -> a2b data types or fill values fail.
        assert!(CodecChainBound::new(vec![a2a_u8.clone()], a2b_u16, vec![]).is_err());
        assert!(CodecChainBound::new(vec![a2a_u8], a2b_u8_fv1, vec![]).is_err());
    }

    #[test]
    fn supports_ranged_whole_decode_forwarding() {
        #[derive(Debug)]
        struct RangedA2B {
            data_type: DataType,
            fill_value: FillValue,
        }
        impl ExtensionName for RangedA2B {
            fn name(&self, _: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
                None
            }
        }
        impl CodecTraits for RangedA2B {
            fn configuration(
                &self,
                _: ZarrVersion,
                _: &CodecMetadataOptions,
            ) -> Option<Configuration> {
                None
            }
        }
        impl ArrayCodecTraits for RangedA2B {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn recommended_concurrency(
                &self,
                _: &[NonZeroU64],
            ) -> Result<RecommendedConcurrency, CodecError> {
                Ok(RecommendedConcurrency::new_maximum(1))
            }
            fn data_type(&self) -> &DataType {
                &self.data_type
            }
            fn fill_value(&self) -> Option<&FillValue> {
                Some(&self.fill_value)
            }
        }
        impl ArrayToBytesCodecTraits for RangedA2B {
            fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
                self
            }
            fn supports_ranged_whole_decode(&self) -> bool {
                true
            }
            fn encoded_representation(
                &self,
                shape: &[NonZeroU64],
            ) -> Result<BytesRepresentation, CodecError> {
                Ok(BytesRepresentation::FixedSize(
                    shape.iter().map(|d| d.get()).product(),
                ))
            }
            fn encode<'a>(
                &self,
                bytes: ArrayBytes<'a>,
                _: &[NonZeroU64],
                _: &CodecOptions,
                _: &ComputeResources,
            ) -> Result<CowBytes<'a>, CodecError> {
                Ok(bytes.into_fixed()?)
            }
            fn encode_payload<'a>(
                &self,
                bytes: ArrayBytes<'a>,
                _: &[NonZeroU64],
                _: &CodecOptions,
                _: &ComputeResources,
            ) -> Result<BytePayload<'a>, CodecError> {
                let raw = bytes.into_fixed()?;
                let mid = raw.len() / 2;
                Ok(BytePayload::Vectored(vec![
                    CowBytes::from(raw[..mid].to_vec()),
                    CowBytes::from(raw[mid..].to_vec()),
                ]))
            }
            fn decode<'a>(
                &self,
                bytes: CowBytes<'a>,
                _: &[NonZeroU64],
                _: &CodecOptions,
                _: &ComputeResources,
            ) -> Result<ArrayBytes<'a>, CodecError> {
                Ok(ArrayBytes::Fixed(bytes))
            }
        }

        #[derive(Debug)]
        struct IdentityB2B;
        impl ExtensionName for IdentityB2B {
            fn name(&self, _: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
                None
            }
        }
        impl CodecTraits for IdentityB2B {
            fn configuration(
                &self,
                _: ZarrVersion,
                _: &CodecMetadataOptions,
            ) -> Option<Configuration> {
                None
            }
        }
        impl BytesToBytesCodecTraits for IdentityB2B {
            fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
                self
            }
            fn recommended_concurrency(
                &self,
                _: &BytesRepresentation,
            ) -> Result<RecommendedConcurrency, CodecError> {
                Ok(RecommendedConcurrency::new_maximum(1))
            }
            fn encoded_representation(&self, repr: &BytesRepresentation) -> BytesRepresentation {
                *repr
            }
            fn encode<'a>(
                &self,
                bytes: CowBytes<'a>,
                _: &CodecOptions,
                _: &ComputeResources,
            ) -> Result<CowBytes<'a>, CodecError> {
                Ok(bytes)
            }
            fn decode<'a>(
                &self,
                bytes: CowBytes<'a>,
                _: &BytesRepresentation,
                _: &CodecOptions,
                _: &ComputeResources,
            ) -> Result<CowBytes<'a>, CodecError> {
                Ok(bytes)
            }
        }

        let u8_dt = DataType::Fixed(Arc::new(TestU8));
        let fv0 = FillValue::from(0u8);
        let ranged_a2b = Arc::new(RangedA2B {
            data_type: u8_dt.clone(),
            fill_value: fv0.clone(),
        });
        let plain_a2b = Arc::new(RawA2B {
            data_type: u8_dt,
            fill_value: Some(fv0),
        });

        assert!(!plain_a2b.supports_ranged_whole_decode());
        let plain_chain = CodecChainBound::new(vec![], plain_a2b, vec![]).unwrap();
        assert!(!plain_chain.supports_ranged_whole_decode());

        let ranged_chain = CodecChainBound::new(vec![], ranged_a2b.clone(), vec![]).unwrap();
        assert!(ranged_chain.supports_ranged_whole_decode());

        let shape = [NonZeroU64::new(4).unwrap()];
        let opts = CodecOptions::default();
        let res = ComputeResources::new(1);
        let payload = ranged_chain
            .encode_payload(ArrayBytes::from(vec![1u8, 2, 3, 4]), &shape, &opts, &res)
            .unwrap();
        assert!(matches!(payload, BytePayload::Vectored(ref p) if p.len() == 2));
        assert_eq!(payload.into_contiguous().as_ref(), &[1u8, 2, 3, 4]);

        let wrapped_chain =
            CodecChainBound::new(vec![], ranged_a2b, vec![Arc::new(IdentityB2B)]).unwrap();
        assert!(!wrapped_chain.supports_ranged_whole_decode());
        let wrapped_payload = wrapped_chain
            .encode_payload(ArrayBytes::from(vec![1u8, 2, 3, 4]), &shape, &opts, &res)
            .unwrap();
        assert!(matches!(wrapped_payload, BytePayload::Single(_)));
        assert_eq!(wrapped_payload.into_contiguous().as_ref(), &[1u8, 2, 3, 4]);
    }
}
