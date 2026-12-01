//! An array to bytes codec formed by joining an array to array sequence, array to bytes, and bytes to bytes sequence of codecs.

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::{ArraySubset, ChunkGridCreateError};
use zarrs_plugin::{ExtensionName, ZarrVersion};

use crate::array::{
    ArrayBytes, BytesRepresentation, ChunkGrid, ChunkShape, CowBytes, DataType, FillValue,
};
use zarrs_codec::plan::{
    ArrayToArrayDecodePlan, ArrayToArrayEncodePlan, ByteSource, DecodeRequest, MappedDecodeFn,
    MissingDecoder, Outcome, PartialEncodeRequest, PartialEncodeState, PartialEncodeStateTraits,
    PartialWriteMode, PlanIndexer, PrepareDecode, PreparedDecoder, Reads, SourceStep, StepHint,
    Task, TaskTarget, TaskValue, WriteOp, place_fill_value, plan_decode_whole,
    plan_partial_encode_whole, whole_chunk_hint,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodecTraits,
    ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    BytesDecodeSource, BytesToBytesCodecTraits, ChunkGridDecoded, ChunkGridDecodedRef,
    ChunkGridEncoded, Codec, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, PartialEncoderCapability,
    RecommendedConcurrency, Resources, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits,
    UnboundArrayToArrayCodecTraits, UnboundArrayToBytesCodecTraits, decode_into_array_bytes_target,
};
#[cfg(feature = "async")]
use zarrs_codec::{
    AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoderTraits,
    AsyncBytesPartialEncoderTraits,
};
use zarrs_metadata::Configuration;
use zarrs_metadata::v3::MetadataV3;
use zarrs_storage::byte_range::ByteRange;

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
    ctx: &zarrs_codec::plan::ComputeCtx,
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
                target,
            } => match target {
                TaskTarget::Into(mut target) => {
                    codec.decode_into(
                        bytes,
                        &decoded_shape,
                        &mut target,
                        options,
                        ctx.resources(),
                    )?;
                }
                TaskTarget::Value => {
                    current =
                        Some(codec.decode(bytes, &decoded_shape, options, ctx.resources())?);
                }
            },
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
                let DecodeRequest { indexer, target } = request;
                let indexer = indexer.as_indexer();
                match target {
                    TaskTarget::Into(mut target) => {
                        if target.num_elements() != indexer.len() {
                            return Err(zarrs_codec::InvalidNumberOfElementsError::new(
                                target.num_elements(),
                                indexer.len(),
                            )
                            .into());
                        }
                        if whole {
                            decode_into_array_bytes_target(&bytes, &mut target)?;
                        } else if let Some(subset) = indexer.as_array_subset() {
                            let runs = subset.contiguous_linearised_indices(shape_u64)?;
                            bytes.extract_runs_into(&runs, &mut target)?;
                        } else {
                            let extracted =
                                bytes.extract_array_subset(indexer, shape_u64, data_type_i)?;
                            decode_into_array_bytes_target(&extracted, &mut target)?;
                        }
                    }
                    TaskTarget::Value => {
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
    /// chain.
    fn encode_from<'a>(
        &self,
        index: usize,
        array_representations: &ArrayRepresentations,
        mut bytes: ArrayBytes<'a>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let (shape, data_type) = &array_representations[index];
        bytes.validate(shape.iter().map(|v| v.get()).product(), data_type)?;

        // array->array
        for (codec, (shape, _data_type)) in std::iter::zip(
            &self.array_to_array[index..],
            &array_representations[index..],
        ) {
            bytes = codec.encode(bytes, shape, options, resources)?;
        }

        // array->bytes
        let inner_shape = &array_representations[self.array_to_array.len()].0;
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
        let encoded = self.encode_from(
            from_idx,
            array_representations,
            encoded_chunk,
            options,
            resources,
        )?;
        let payload = BytePayload::Single(encoded);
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
                let updated = zarrs_codec::update_array_bytes(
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
                            CodecError::InvalidByteRangeError(
                                zarrs_storage::byte_range::InvalidByteRangeError::new(
                                    ByteRange::FromStart(*prefix, None),
                                    len,
                                ),
                            )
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

    /// Initialise a synchronous partial decoder for chunks of `shape` backed by `input_handle`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if preparation fails.
    pub fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(
            crate::array::codec::planned_partial_decoder::PlannedArrayPartialDecoder::prepare_sync(
                self,
                input_handle,
                shape,
                options,
                resources,
            )?,
        ))
    }

    /// Initialise an asynchronous partial decoder for chunks of `shape` backed by `input_handle`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if preparation fails.
    #[cfg(feature = "async")]
    pub async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(
            crate::array::codec::planned_partial_decoder::PlannedArrayPartialDecoder::prepare_async(
                self,
                input_handle,
                shape,
                options,
                resources,
            )
            .await?,
        ))
    }

    #[cfg(test)]
    pub(crate) fn from_bound_for_test(
        array_to_array: Vec<Arc<dyn ArrayToArrayCodecTraits>>,
        array_to_bytes: Arc<dyn ArrayToBytesCodecTraits>,
        bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
    ) -> Arc<Self> {
        Arc::new(Self {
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
    /// Note that usage of the codec chain is explicit in [`Array`](crate::array::Array) and [`CodecChain::create_metadatas()`] will call [`CodecTraits::configuration()`] from for each codec.
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        None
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
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToBytesCodecTraits for CodecChainBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        self.array_to_bytes.as_subchunking().map(|_| self as _)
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

    fn partial_encoder(
        self: Arc<Self>,
        mut input_output_handle: Arc<dyn SyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        if self.plans_partial_encode() {
            return Ok(Arc::new(
                crate::array::codec::planned_partial_encoder::SyncPlannedArrayPartialEncoder::new(
                    self,
                    input_output_handle,
                    shape,
                ),
            ));
        }

        let (array_representations, bytes_representations) = self.get_representations(shape)?;

        for (codec, bytes_representation) in std::iter::zip(
            self.bytes_to_bytes.iter().rev(),
            bytes_representations.iter().rev().skip(1),
        ) {
            input_output_handle = Arc::clone(codec).partial_encoder(
                input_output_handle,
                bytes_representation,
                options,
                resources,
            )?;
        }

        let mut input_output_handle = self.array_to_bytes.clone().partial_encoder(
            input_output_handle,
            &array_representations.last().unwrap().0,
            options,
            resources,
        )?;

        for (codec, (shape, _data_type)) in std::iter::zip(
            self.array_to_array.iter().rev(),
            array_representations.iter().rev().skip(1),
        ) {
            input_output_handle =
                codec
                    .clone()
                    .partial_encoder(input_output_handle, shape, options, resources)?;
        }

        Ok(input_output_handle)
    }

    #[cfg(feature = "async")]
    async fn async_partial_encoder(
        self: Arc<Self>,
        mut input_output_handle: Arc<dyn AsyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        if self.plans_partial_encode() {
            return Ok(Arc::new(
                crate::array::codec::planned_partial_encoder::AsyncPlannedArrayPartialEncoder::new(
                    self,
                    input_output_handle,
                    shape,
                ),
            ));
        }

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
        capabilities: zarrs_codec::stream::StreamCapabilities,
        options: &CodecOptions,
    ) -> Result<Option<Box<dyn zarrs_codec::stream::IncrementalEncoder>>, CodecError> {
        if !self.array_to_array.is_empty() || !self.bytes_to_bytes.is_empty() {
            return Ok(None);
        }
        self.array_to_bytes
            .clone()
            .create_incremental_encoder(shape, capabilities, options)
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

    fn plans_partial_encode(&self) -> bool {
        self.array_to_array
            .iter()
            .all(|codec| codec.plans_partial_encode())
            && self.array_to_bytes.plans_partial_encode()
            && self
                .bytes_to_bytes
                .iter()
                .all(|codec| codec.plans_partial_encode())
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

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::array::codec::BytesCodec;
    use crate::array::{ArraySubset, ArraySubsetTraits, ChunkShapeTraits, data_type};

    #[cfg(feature = "transpose")]
    const JSON_TRANSPOSE1: &str = r#"{
    "name": "transpose",
    "configuration": {
      "order": [0, 2, 1]
    }
}"#;

    #[cfg(feature = "transpose")]
    const JSON_TRANSPOSE2: &str = r#"{
    "name": "transpose",
    "configuration": {
        "order": [2, 0, 1]
    }
}"#;

    #[cfg(feature = "blosc")]
    const JSON_BLOSC: &str = r#"{
    "name": "blosc",
    "configuration": {
        "cname": "lz4",
        "clevel": 5,
        "shuffle": "shuffle",
        "typesize": 2,
        "blocksize": 0
    }
}"#;

    #[cfg(feature = "gzip")]
    const JSON_GZIP: &str = r#"{
    "name": "gzip",
    "configuration": {
        "level": 1
    }
}"#;

    #[cfg(feature = "zstd")]
    const JSON_ZSTD: &str = r#"{
    "name": "zstd",
    "configuration": {
        "level": 1,
        "checksum": false
    }
}"#;

    #[cfg(feature = "bz2")]
    const JSON_BZ2: &str = r#"{ 
    "name": "numcodecs.bz2",
    "configuration": {
        "level": 5
    }
}"#;

    const JSON_BYTES: &str = r#"{
    "name": "bytes",
    "configuration": {
        "endian": "big"
    }
}"#;

    #[derive(Debug)]
    struct RepresentationCheckingBytesCodec {
        expected_decoded_representation: BytesRepresentation,
    }

    impl zarrs_plugin::ExtensionName for RepresentationCheckingBytesCodec {
        fn name(
            &self,
            _version: zarrs_plugin::ZarrVersion,
        ) -> Option<std::borrow::Cow<'static, str>> {
            None
        }
    }

    impl CodecTraits for RepresentationCheckingBytesCodec {
        fn configuration(
            &self,
            _version: zarrs_plugin::ZarrVersion,
            _options: &CodecMetadataOptions,
        ) -> Option<Configuration> {
            None
        }

        fn partial_encoder_capability(&self) -> PartialEncoderCapability {
            PartialEncoderCapability {
                partial_encode: false,
            }
        }
    }

    impl BytesToBytesCodecTraits for RepresentationCheckingBytesCodec {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
            self
        }

        fn recommended_concurrency(
            &self,
            _decoded_representation: &BytesRepresentation,
        ) -> Result<RecommendedConcurrency, CodecError> {
            Ok(RecommendedConcurrency::new_maximum(1))
        }

        fn encoded_representation(
            &self,
            decoded_representation: &BytesRepresentation,
        ) -> BytesRepresentation {
            match decoded_representation {
                BytesRepresentation::FixedSize(size) => BytesRepresentation::FixedSize(size + 1),
                BytesRepresentation::BoundedSize(size) => {
                    BytesRepresentation::BoundedSize(size + 1)
                }
                BytesRepresentation::UnboundedSize => BytesRepresentation::UnboundedSize,
            }
        }

        fn encode<'a>(
            &self,
            decoded_value: CowBytes<'a>,
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            let mut encoded = decoded_value.into_vec();
            encoded.push(0);
            Ok(CowBytes::from(encoded))
        }

        fn decode<'a>(
            &self,
            encoded_value: CowBytes<'a>,
            decoded_representation: &BytesRepresentation,
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            if decoded_representation != &self.expected_decoded_representation {
                return Err(CodecError::Other(format!(
                    "wrong decoded representation: expected {:?}, got {:?}",
                    self.expected_decoded_representation, decoded_representation
                )));
            }
            Ok(CowBytes::from(
                encoded_value[..encoded_value.len() - 1].to_vec(),
            ))
        }
    }

    #[cfg(feature = "crc32c")]
    const JSON_CRC32C: &str = r#"{ 
    "name": "crc32c"
}"#;

    #[cfg(feature = "pcodec")]
    const JSON_PCODEC: &str = r#"{ 
    "name": "numcodecs.pcodec"
}"#;

    #[cfg(feature = "gdeflate")]
    const JSON_GDEFLATE: &str = r#"{ 
    "name": "zarrs.gdeflate",
    "configuration": {
        "level": 5
    }
}"#;

    fn codec_chain_round_trip_impl(
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        elements: Vec<f32>,
        json_array_to_bytes: &str,
        decoded_region: &dyn ArraySubsetTraits,
        decoded_partial_chunk_true: &[f32],
    ) {
        let bytes: ArrayBytes = crate::array::transmute_to_bytes_vec(elements).into();

        let codec_configurations: Vec<MetadataV3> = vec![
            #[cfg(feature = "transpose")]
            serde_json::from_str(JSON_TRANSPOSE1).unwrap(),
            #[cfg(feature = "transpose")]
            serde_json::from_str(JSON_TRANSPOSE2).unwrap(),
            serde_json::from_str(json_array_to_bytes).unwrap(),
            #[cfg(feature = "blosc")]
            serde_json::from_str(JSON_BLOSC).unwrap(),
            #[cfg(feature = "gzip")]
            serde_json::from_str(JSON_GZIP).unwrap(),
            #[cfg(feature = "zstd")]
            serde_json::from_str(JSON_ZSTD).unwrap(),
            #[cfg(feature = "bz2")]
            serde_json::from_str(JSON_BZ2).unwrap(),
            #[cfg(feature = "gdeflate")]
            serde_json::from_str(JSON_GDEFLATE).unwrap(),
            #[cfg(feature = "crc32c")]
            serde_json::from_str(JSON_CRC32C).unwrap(),
        ];
        println!("{codec_configurations:?}");
        let not_just_bytes = codec_configurations.len() > 1;
        let codec = CodecChain::from_metadata(&codec_configurations)
            .unwrap()
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes.clone(),
                shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded.clone(),
                shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        if not_just_bytes {
            assert_ne!(encoded, decoded.clone().into_fixed().unwrap());
        }
        assert_eq!(bytes, decoded);

        // let encoded = codec
        //     .par_encode(bytes.clone(), &chunk_representation)
        //     .unwrap();
        // let decoded = codec
        //     .par_decode(encoded.clone(), &chunk_representation)
        //     .unwrap();
        // if not_just_bytes {
        //     assert_ne!(encoded, decoded);
        // }
        // assert_eq!(bytes, decoded);

        let input_handle = Arc::new(encoded);
        let partial_decoder = codec
            .clone()
            .partial_decoder(
                input_handle.clone(),
                shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        // When the innermost bytes-to-bytes codec is a range decoder (e.g. blosc), preparation
        // caches its compressed buffer rather than the uncompressed bytes.
        if matches!(
            codec
                .bytes_to_bytes_codecs()
                .first()
                .map(|c| c.source_step()),
            Some(SourceStep::RangeDecode(_))
        ) {
            assert!(partial_decoder.size_held() > 0);
        } else {
            assert_eq!(partial_decoder.size_held(), decoded.size());
        }
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();

        let decoded_partial_chunk: Vec<f32> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        println!("decoded_partial_chunk {decoded_partial_chunk:?}");
        assert_eq!(decoded_partial_chunk_true, decoded_partial_chunk);

        // println!("{} {}", encoded_chunk.len(), decoded_chunk.len());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_chain_round_trip_bytes() {
        let chunk_shape = ChunkShape::from(vec![
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
        ]);
        let elements: Vec<f32> = (0..chunk_shape.num_elements_usize())
            .map(|i| i as f32)
            .collect();
        let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
        let decoded_partial_chunk_true = vec![2.0, 6.0];
        codec_chain_round_trip_impl(
            &chunk_shape,
            &data_type::float32(),
            &FillValue::from(0f32),
            elements,
            JSON_BYTES,
            &decoded_region,
            &decoded_partial_chunk_true,
        );
    }

    #[test]
    fn codec_chain_partial_decoder_uses_decoded_byte_representation_at_cache_boundary() {
        let shape = ChunkShape::from(vec![NonZeroU64::new(4).unwrap()]);
        let data_type = data_type::uint16();
        let fill_value = FillValue::from(0u16);
        let expected_decoded_representation = BytesRepresentation::FixedSize(8);
        let codec = CodecChain::new(
            vec![],
            Arc::new(BytesCodec::new(Some(crate::array::Endianness::native()))),
            vec![Arc::new(RepresentationCheckingBytesCodec {
                expected_decoded_representation,
            })],
        )
        .with_context(
            data_type,
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

        let encoded_input: Arc<dyn SyncBytesPartialDecoderTraits> =
            Arc::new(CowBytes::from(vec![0; 9]));
        codec
            .partial_decoder(
                encoded_input,
                &shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
    }

    /// Missing input cannot be decoded or partially encoded if the fill value is undefined.
    #[test]
    fn codec_chain_undefined_fill_value_missing_input() {
        use zarrs_storage::store::MemoryStore;
        use zarrs_storage::{StoreKey, SyncListableStorageTraits};

        let shape = vec![NonZeroU64::new(4).unwrap()];
        let options = CodecOptions::default();
        let codec_chain =
            |json: &str| CodecChain::from_metadata(&[serde_json::from_str(json).unwrap()]).unwrap();
        #[allow(unused_mut)]
        let mut cases = vec![
            (
                "bytes",
                data_type::uint16(),
                codec_chain(r#"{"name": "bytes", "configuration": {"endian": "little"}}"#),
            ),
            (
                "vlen",
                data_type::string(),
                CodecChain::new(
                    vec![],
                    Arc::new(crate::array::codec::array_to_bytes::vlen::VlenCodec::default()),
                    vec![],
                ),
            ),
            (
                "vlen-utf8",
                data_type::string(),
                codec_chain(r#"{"name": "vlen-utf8"}"#),
            ),
        ];
        #[cfg(feature = "pcodec")]
        cases.push(("pcodec", data_type::float32(), codec_chain(JSON_PCODEC)));
        for (name, data_type, codec) in cases {
            let codec = codec
                .with_context(data_type.clone(), None, &CodecSpecificOptions::default())
                .unwrap();
            assert!(codec.fill_value().is_none());
            let store = Arc::new(MemoryStore::new());
            let input = Arc::new((store.clone(), StoreKey::new("c").unwrap()));

            // The error is returned when creating the partial decoder if it caches the decoded chunk
            let subset = ArraySubset::new_with_ranges(&[1..3]);
            let decoded = codec
                .clone()
                .partial_decoder(input.clone(), &shape, &options, &Resources::default())
                .and_then(|decoder| {
                    decoder
                        .partial_decode(&subset, &options, &Resources::default())
                        .map(|_| ())
                });
            assert!(
                matches!(decoded, Err(CodecError::UndefinedFillValue)),
                "{name}"
            );

            let bytes = ArrayBytes::new_fill_value(
                &data_type,
                2,
                &FillValue::new(vec![
                    0;
                    data_type.as_fixed().map_or(
                        0,
                        zarrs_data_type::FixedDataTypeTraits::size
                    )
                ]),
            )
            .unwrap();
            let encoded = codec
                .clone()
                .partial_encoder(input, &shape, &options, &Resources::default())
                .and_then(|encoder| {
                    encoder.partial_encode(&subset, &bytes, &options, &Resources::default())
                });
            assert!(
                matches!(encoded, Err(CodecError::UndefinedFillValue)),
                "{name}"
            );
            assert_eq!(store.list().unwrap(), Vec::<StoreKey>::new());
        }
    }

    #[cfg(feature = "pcodec")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_chain_round_trip_pcodec() {
        let chunk_shape = ChunkShape::from(vec![
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
        ]);
        let elements: Vec<f32> = (0..chunk_shape.num_elements_usize())
            .map(|i| i as f32)
            .collect();
        let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
        let decoded_partial_chunk_true = vec![2.0, 6.0];
        codec_chain_round_trip_impl(
            &chunk_shape,
            &data_type::float32(),
            &FillValue::from(0f32),
            elements,
            JSON_PCODEC,
            &decoded_region,
            &decoded_partial_chunk_true,
        );
    }

    #[derive(Debug)]
    struct DefaultPlanA2A {
        data_type: DataType,
        fill_value: Option<FillValue>,
    }

    impl ArrayCodecTraits for DefaultPlanA2A {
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

    impl zarrs_codec::ArrayToArrayCodecGeometryIdentityTraits for DefaultPlanA2A {}

    impl ArrayToArrayCodecTraits for DefaultPlanA2A {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
            self
        }

        fn encoded_data_type(&self) -> &DataType {
            &self.data_type
        }

        fn encoded_fill_value(&self) -> Option<&FillValue> {
            self.fill_value.as_ref()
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
    struct DefaultPlanA2B {
        inner: Arc<dyn ArrayToBytesCodecTraits>,
    }

    impl ArrayCodecTraits for DefaultPlanA2B {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn data_type(&self) -> &DataType {
            self.inner.data_type()
        }

        fn fill_value(&self) -> Option<&FillValue> {
            self.inner.fill_value()
        }

        fn recommended_concurrency(
            &self,
            shape: &[NonZeroU64],
        ) -> Result<RecommendedConcurrency, CodecError> {
            self.inner.recommended_concurrency(shape)
        }
    }

    impl ArrayToBytesCodecTraits for DefaultPlanA2B {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
            self
        }

        fn encoded_representation(
            &self,
            shape: &[NonZeroU64],
        ) -> Result<BytesRepresentation, CodecError> {
            self.inner.encoded_representation(shape)
        }

        fn encode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            shape: &[NonZeroU64],
            options: &CodecOptions,
            resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            self.inner.encode(bytes, shape, options, resources)
        }

        fn decode<'a>(
            &self,
            bytes: CowBytes<'a>,
            shape: &[NonZeroU64],
            options: &CodecOptions,
            resources: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            self.inner.decode(bytes, shape, options, resources)
        }
    }

    #[test]
    fn codec_chain_out_of_tree_partial_decode_fallback() {
        let shape = vec![NonZeroU64::new(4).unwrap()];
        let data_type = data_type::uint16();
        let fill_value = FillValue::from(0u16);
        let bytes_codec = BytesCodec::new(Some(crate::array::Endianness::native()))
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let chain = CodecChainBound::from_bound_for_test(
            vec![Arc::new(DefaultPlanA2A {
                data_type: data_type.clone(),
                fill_value: Some(fill_value),
            })],
            Arc::new(DefaultPlanA2B { inner: bytes_codec }),
            vec![Arc::new(RepresentationCheckingBytesCodec {
                expected_decoded_representation: BytesRepresentation::FixedSize(8),
            })],
        );
        let input: ArrayBytes<'static> =
            crate::array::transmute_to_bytes_vec(vec![10u16, 20, 30, 40]).into();
        let encoded = chain
            .encode(
                input,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoder = chain
            .partial_decoder(
                Arc::new(encoded),
                &shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        let subset = ArraySubset::new_with_ranges(&[1..3]);
        let decoded = decoder
            .partial_decode(&subset, &CodecOptions::default(), &Resources::default())
            .unwrap();
        let values: Vec<u16> = decoded
            .into_fixed()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        assert_eq!(values, vec![20, 30]);
    }
}
