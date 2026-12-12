//! Planned decoding through codec chains with test codecs.

use std::num::NonZeroU64;
use std::sync::Arc;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_chunk_grid::{ArraySubset, ChunkGrid, ChunkGridCreateError};
use zarrs_codec::plan::{
    ArrayToArrayDecodePlan, ByteSource, Children, ComputeCtx, DecodeRequest, DecodedDecoder, Join,
    Outcome, PartialEncodeRequest, PartialEncodeState, PartialEncodeStateTraits, PartialWriteMode,
    PlanIndexer, PrepareDecode, PreparedDecoder, RangeDecoder, ReadIntent, Reads, SourceDecoder,
    Task, TaskStep, TaskTarget, TaskValue, decode_whole, place_decoded, plan_decode_whole,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodec,
    ArrayToArrayCodecGeometryTraits, ArrayToArrayCodecTraits, ArrayToBytesCodecDecodeIntoExt,
    ArrayToBytesCodecTraits, BytesDecodeInput, BytesRepresentation, ChunkGridDecoded,
    ChunkGridDecodedRef, ChunkGridEncoded, ChunkGridEncodedRef, CodecChainBound, CodecError,
    CodecOptions, ComputeResources, CowBytes, RecommendedConcurrency,
};
use zarrs_data_type::{
    DataType, DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits, FillValue,
    FixedDataTypeTraits,
};
use zarrs_metadata::ChunkShape;

#[derive(Debug)]
struct TestFixed(usize);

zarrs_plugin::impl_extension_aliases!(TestFixed, v3: "test.plan_decode_chain.fixed");

impl DataTypeTraits for TestFixed {
    fn into_data_type(self: Arc<Self>) -> DataType {
        DataType::Fixed(self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(&self, _: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
        zarrs_metadata::Configuration::default()
    }

    fn fill_value(
        &self,
        metadata: &zarrs_metadata::FillValueMetadata,
        _: zarrs_plugin::ZarrVersion,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        metadata
            .as_bytes()
            .filter(|b| b.len() == self.0)
            .map(FillValue::new)
            .ok_or(DataTypeFillValueMetadataError)
    }

    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
        (fill_value.size() == self.0)
            .then(|| fill_value.as_ne_bytes().to_vec().into())
            .ok_or(DataTypeFillValueError)
    }
}

impl FixedDataTypeTraits for TestFixed {
    fn size(&self) -> usize {
        self.0
    }
}

fn uint16() -> DataType {
    DataType::Fixed(Arc::new(TestFixed(2)))
}

/// An array-to-bytes codec storing fixed-length elements as their native bytes.
#[derive(Debug)]
struct RawCodec {
    data_type: DataType,
    fill_value: Option<FillValue>,
}

impl ArrayCodecTraits for RawCodec {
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
        _: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for RawCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let size = self.data_type.as_fixed().map_or(0, |f| f.size()) as u64;
        Ok(BytesRepresentation::FixedSize(
            shape.iter().map(|s| s.get()).product::<u64>() * size,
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

/// An identity array-to-array codec with the default (whole chunk) partial decode plan.
#[derive(Debug)]
struct IdentityCodec {
    data_type: DataType,
    fill_value: Option<FillValue>,
    /// A mapped partial decode plan transforming uint16 elements, instead of the default plan.
    op: Option<MappedOp>,
}

/// A mapped post-decode transformation of uint16 elements.
#[derive(Debug, Clone, Copy)]
enum MappedOp {
    /// Add to each element immediately.
    Add(u16),
    /// Multiply each element, and complete after an [`Outcome::Next`].
    MulNext(u16),
    /// Add to each element in a forked child, and complete in its join.
    AddFork(u16),
    /// Complete with no value after an [`Outcome::Next`].
    ConsumeNext,
    /// Fail after an [`Outcome::Next`].
    FailNext,
}

fn map_u16(
    bytes: ArrayBytes<'_>,
    f: impl Fn(u16) -> u16,
) -> Result<ArrayBytes<'static>, CodecError> {
    let bytes = bytes.into_fixed()?;
    Ok(ArrayBytes::new_flen(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|b| f(u16::from_ne_bytes(*b)).to_ne_bytes())
            .collect::<Vec<u8>>(),
    ))
}

impl MappedOp {
    fn apply<'a>(
        self,
        bytes: ArrayBytes<'a>,
        target: TaskTarget<'a>,
    ) -> Result<Outcome<'a>, CodecError> {
        match self {
            Self::Add(n) => place_decoded(map_u16(bytes, |e| e + n)?, target),
            Self::MulNext(n) => {
                let mapped = map_u16(bytes, |e| e * n)?;
                Ok(Outcome::Next(Box::new(Task::compute(move |_| {
                    place_decoded(mapped, target)
                }))))
            }
            Self::AddFork(n) => Ok(Outcome::Fork {
                children: Children::Tasks(vec![Task::value(TaskValue::Array(map_u16(
                    bytes,
                    |e| e + n,
                )?))]),
                join: Some(Join::collect(move |mut values, _| {
                    let Some(TaskValue::Array(bytes)) = values.pop() else {
                        return Err(CodecError::Other("expected an array".to_string()));
                    };
                    place_decoded(bytes, target)
                })),
            }),
            Self::ConsumeNext => Ok(Outcome::Next(Box::new(Task::done()))),
            Self::FailNext => Ok(Outcome::Next(Box::new(Task::compute(|_| {
                Err(CodecError::Other("deferred failure".to_string()))
            })))),
        }
    }
}

impl ArrayCodecTraits for IdentityCodec {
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
        _: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToArrayCodecGeometryTraits for IdentityCodec {
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        Ok(decoded_shape.to_vec())
    }

    fn encoded_element_indices(
        &self,
        _: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<zarrs_chunk_grid::ArrayIndices>, CodecError> {
        Ok(Some(decoded_element_indices.into()))
    }

    fn encoded_subset(
        &self,
        _: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<Option<ArraySubset>, CodecError> {
        Ok(Some(decoded_subset.clone()))
    }

    fn encoded_chunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError> {
        Ok(decoded_chunk_grid.into())
    }

    fn decoded_subchunk_grid(
        &self,
        _: ChunkGridDecodedRef<'_>,
        encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        Ok(encoded_subchunk_grid.into())
    }

    fn decoded_local_subchunk_grid(
        &self,
        _: &[NonZeroU64],
        encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError> {
        Ok(Some(encoded_subchunk_grid.clone()))
    }
}

impl ArrayToArrayCodecTraits for IdentityCodec {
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
        _: &[NonZeroU64],
        _: &CodecOptions,
        _: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(bytes)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _: &[NonZeroU64],
        _: &CodecOptions,
        _: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(bytes)
    }

    fn plan_decode_request<'a>(
        &self,
        _: &[NonZeroU64],
        request: DecodeRequest<'a>,
    ) -> Result<ArrayToArrayDecodePlan<'a>, CodecError> {
        let Some(op) = self.op else {
            return Ok(ArrayToArrayDecodePlan::Whole(request));
        };
        let DecodeRequest { indexer, target } = request;
        Ok(ArrayToArrayDecodePlan::mapped(
            indexer,
            move |bytes, _, _| op.apply(bytes, target),
        ))
    }

    fn as_partial_encoder(&self) -> Option<&dyn zarrs_codec::ArrayToArrayCodecPartialEncodeTraits> {
        Some(self)
    }
}

impl zarrs_codec::ArrayToArrayCodecPartialEncodeTraits for IdentityCodec {
    fn plan_partial_encode_request<'a>(
        &self,
        _: &[NonZeroU64],
        indexer: PlanIndexer<'a>,
    ) -> Result<zarrs_codec::plan::ArrayToArrayEncodePlan<'a>, CodecError> {
        Ok(zarrs_codec::plan::ArrayToArrayEncodePlan::PassThrough(
            indexer,
        ))
    }
}

fn raw(data_type: DataType) -> Arc<RawCodec> {
    Arc::new(RawCodec {
        fill_value: Some(FillValue::new(vec![
            0;
            data_type.as_fixed().unwrap().size()
        ])),
        data_type,
    })
}

fn identity(data_type: DataType) -> Arc<IdentityCodec> {
    Arc::new(IdentityCodec {
        fill_value: Some(FillValue::new(vec![
            0;
            data_type.as_fixed().unwrap().size()
        ])),
        data_type,
        op: None,
    })
}

fn mapped(op: MappedOp) -> ArrayToArrayCodec {
    Arc::new(IdentityCodec {
        fill_value: Some(FillValue::from(0u16)),
        data_type: uint16(),
        op: Some(op),
    })
}

/// A range decoder over unencoded bytes.
#[derive(Debug)]
struct PlainRangeDecoder;

impl RangeDecoder for PlainRangeDecoder {
    fn decoded_len(&self, encoded: &[u8]) -> Result<u64, CodecError> {
        Ok(encoded.len() as u64)
    }

    fn decode_ranges(
        &self,
        _encoded: &[u8],
        _ranges: &[zarrs_byte_range::ByteRange],
    ) -> Result<smallvec::SmallVec<[CowBytes<'static>; 1]>, CodecError> {
        Err(CodecError::Other("unused".to_string()))
    }
}

fn ctx() -> ComputeCtx {
    ComputeCtx::new(ComputeResources::default())
}

/// Drive `task` with in-memory sources only.
fn drive<'a>(mut task: Task<'a>, ctx: &ComputeCtx) -> Result<TaskValue<'a>, CodecError> {
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = match (step.source(), step.intent()) {
                    (_, ReadIntent::None) => Reads::Missing,
                    (Some(source), ReadIntent::Ranges(ranges)) => {
                        source.read_inline(ranges, false)?
                    }
                    (Some(source), ReadIntent::RangesWithSize(ranges)) => {
                        source.read_inline(ranges, true)?
                    }
                    (_, intent) => panic!("unexpected read intent {intent:?}"),
                };
                step.run(reads, ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                let Children::Tasks(tasks) = children else {
                    panic!("expected child tasks");
                };
                let values = tasks
                    .into_iter()
                    .map(|child| drive(child, ctx))
                    .collect::<Result<Vec<_>, _>>()?;
                task = Task::ready(match join {
                    None => Outcome::done(),
                    Some(Join::Collect(join)) => join.call(values, ctx)?,
                    Some(Join::Then(join)) => join.call(ctx)?,
                });
            }
            outcome => panic!("unexpected outcome {outcome:?}"),
        }
    }
}

const SHAPE: [u64; 2] = [4, 4];
const SENTINEL: u8 = 0xEE;

fn shape() -> Vec<NonZeroU64> {
    SHAPE.map(|s| NonZeroU64::new(s).unwrap()).to_vec()
}

/// A `[4, 4]` uint16 chunk with elements `0..16`.
fn chunk() -> Vec<u8> {
    (0u16..16).flat_map(u16::to_ne_bytes).collect()
}

/// A rectangular subset that is not the whole chunk.
fn subset() -> ArraySubset {
    ArraySubset::new_with_ranges(&[1..3, 1..4])
}

fn subset_values() -> Vec<u16> {
    vec![5, 6, 7, 9, 10, 11]
}

/// A decode path under test, decoding `subset()` into `target`.
type DecodePath = fn(ArrayBytesTarget<'_>) -> Result<(), CodecError>;

fn decode_whole_path(target: ArrayBytesTarget<'_>) -> Result<(), CodecError> {
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(subset()),
        target: TaskTarget::Into(target),
    };
    let outcome = decode_whole(
        &*raw(uint16()),
        Some(BytesDecodeInput::Bytes(CowBytes::from(chunk()))),
        &shape(),
        request,
        &CodecOptions::default(),
        &ComputeResources::default(),
    )?;
    assert!(matches!(outcome, Outcome::Value(TaskValue::None)));
    Ok(())
}

fn decoded_decoder_path(target: ArrayBytesTarget<'_>) -> Result<(), CodecError> {
    let decoder = Arc::new(DecodedDecoder::new(
        ArrayBytes::new_flen(chunk()),
        &shape(),
        uint16(),
    ));
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(subset()),
        target: TaskTarget::Into(target),
    };
    let task = decoder.plan_decode(request, &CodecOptions::default())?;
    drive(task, &ctx()).map(|_| ())
}

fn a2a_whole_path(target: ArrayBytesTarget<'_>) -> Result<(), CodecError> {
    let chain = Arc::new(
        bind(
            vec![identity(uint16()) as ArrayToArrayCodec],
            raw(uint16()),
            vec![],
        )
        .unwrap(),
    );
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(subset()),
        target: TaskTarget::Into(target),
    };
    let task = chain.plan_decode(
        ByteSource::memory(CowBytes::from(chunk())),
        &shape(),
        request,
        &CodecOptions::default(),
    )?;
    drive(task, &ctx()).map(|_| ())
}

const PATHS: [(&str, DecodePath); 3] = [
    ("decode_whole", decode_whole_path),
    ("DecodedDecoder", decoded_decoder_path),
    ("array-to-array whole", a2a_whole_path),
];

#[test]
fn run_copy_paths_reject_target_element_width_before_writing() {
    for (name, path) in PATHS {
        // A one-byte target with as many elements as the uint16 subset.
        let mut buffer = vec![SENTINEL; 6];
        {
            // SAFETY: the only view of `buffer`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut buffer),
                    1,
                    &[6],
                    ArraySubset::new_with_shape(vec![6]),
                )
            }
            .unwrap();
            assert!(path(view.into()).is_err(), "{name}");
        }
        assert!(buffer.iter().all(|&b| b == SENTINEL), "{name}");
    }
}

#[test]
fn run_copy_paths_write_compatible_strided_targets() {
    for (name, path) in PATHS {
        // A `[2, 3]` strided region of a `[3, 4]` uint16 array.
        let mut buffer = vec![SENTINEL; 12 * 2];
        {
            // SAFETY: the only view of `buffer`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut buffer),
                    2,
                    &[3, 4],
                    ArraySubset::new_with_ranges(&[0..2, 1..4]),
                )
            }
            .unwrap();
            path(view.into()).unwrap();
        }
        let sentinel = u16::from_ne_bytes([SENTINEL; 2]);
        let values: Vec<u16> = buffer
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        let expected = subset_values();
        assert_eq!(
            values,
            [
                sentinel,
                expected[0],
                expected[1],
                expected[2],
                sentinel,
                expected[3],
                expected[4],
                expected[5],
                sentinel,
                sentinel,
                sentinel,
                sentinel
            ],
            "{name}"
        );
    }
}

#[test]
fn run_copy_rejects_optional_layout_mismatch_before_writing() {
    // Optional uint16 data decoded into a fixed uint16 target of the same byte size.
    let data_type = uint16().to_optional();
    let decoded = ArrayBytes::new_flen(chunk()).with_optional_mask(vec![true; 16]);
    let decoder = Arc::new(DecodedDecoder::new(decoded, &shape(), data_type));
    let mut buffer = vec![SENTINEL; 6 * 2];
    {
        // SAFETY: the only view of `buffer`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut buffer),
                2,
                &[6],
                ArraySubset::new_with_shape(vec![6]),
            )
        }
        .unwrap();
        let request = DecodeRequest {
            indexer: PlanIndexer::Subset(subset()),
            target: TaskTarget::Into(view.into()),
        };
        assert!(
            decoder
                .plan_decode(request, &CodecOptions::default())
                .is_err()
        );
    }
    assert!(buffer.iter().all(|&b| b == SENTINEL));
}

#[test]
fn missing_chunk_through_array_to_array_places_outer_fill_value() {
    for fill_value in [Some(FillValue::new(7u16.to_ne_bytes().to_vec())), None] {
        let chain = Arc::new(
            bind(
                vec![Arc::new(IdentityCodec {
                    data_type: uint16(),
                    fill_value: fill_value.clone(),
                    op: None,
                }) as ArrayToArrayCodec],
                Arc::new(RawCodec {
                    data_type: uint16(),
                    fill_value: fill_value.clone(),
                }),
                vec![],
            )
            .unwrap(),
        );
        let PrepareDecode::Plan(task) = chain
            .prepare_decode(ByteSource::missing(), &shape(), &CodecOptions::default())
            .unwrap()
        else {
            panic!("expected a preparation plan");
        };
        let TaskValue::Prepared(prepared) = drive(task, &ctx()).unwrap() else {
            panic!("expected a prepared decoder");
        };
        assert_eq!(prepared.exists(), Some(false));

        let plan = |subset: ArraySubset| {
            prepared.clone().plan_decode(
                DecodeRequest {
                    indexer: PlanIndexer::Subset(subset),
                    target: TaskTarget::Value,
                },
                &CodecOptions::default(),
            )
        };
        // The outer request is validated.
        assert!(plan(ArraySubset::new_with_ranges(&[0..5, 0..1])).is_err());
        let decoded = plan(subset()).and_then(|task| drive(task, &ctx()));
        if fill_value.is_some() {
            let Ok(TaskValue::Array(bytes)) = decoded else {
                panic!("expected an array value");
            };
            assert_eq!(bytes, ArrayBytes::new_flen(7u16.to_ne_bytes().repeat(6)));
        } else {
            assert!(matches!(decoded, Err(CodecError::UndefinedFillValue)));
        }
    }
}

#[test]
fn source_decoder_existence_follows_source_kind() {
    let external = ByteSource::external();
    let range_decoded = ByteSource::range_decoded(
        CowBytes::from(chunk()),
        Arc::new(PlainRangeDecoder),
        BytesRepresentation::UnboundedSize,
    )
    .unwrap();
    for (source, exists) in [
        (external.clone(), None),
        (external.interval(2, 4).unwrap(), None),
        (external.strip(1, 1).unwrap(), None),
        (ByteSource::missing(), Some(false)),
        (ByteSource::memory(CowBytes::from(chunk())), Some(true)),
        (range_decoded, Some(true)),
    ] {
        let kind = source.kind();
        let external = source.is_external();
        let decoder = SourceDecoder::new(raw(uint16()), source, &shape());
        assert_eq!(decoder.exists(), exists, "{kind:?}");
        assert_eq!(decoder.needs_external_io(), external, "{kind:?}");
    }
}

/// Decode the subset through mapped array-to-array codecs, outermost first, into a value.
fn decode_mapped(ops: &[MappedOp]) -> Result<Vec<u16>, CodecError> {
    let chain = Arc::new(
        bind(
            ops.iter().copied().map(mapped).collect(),
            raw(uint16()),
            vec![],
        )
        .unwrap(),
    );
    let task = chain.plan_decode(
        ByteSource::memory(CowBytes::from(chunk())),
        &shape(),
        DecodeRequest {
            indexer: PlanIndexer::Subset(subset()),
            target: TaskTarget::Value,
        },
        &CodecOptions::default(),
    )?;
    let TaskValue::Array(bytes) = drive(task, &ctx())? else {
        panic!("expected an array");
    };
    let bytes = bytes.into_fixed().unwrap();
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect())
}

/// Decode the subset through mapped array-to-array codecs, outermost first, into a target.
fn decode_mapped_into(ops: &[MappedOp]) -> Result<Vec<u16>, CodecError> {
    let chain = Arc::new(
        bind(
            ops.iter().copied().map(mapped).collect(),
            raw(uint16()),
            vec![],
        )
        .unwrap(),
    );
    let mut buffer = vec![SENTINEL; 12];
    {
        // SAFETY: the only view of `buffer`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut buffer),
                2,
                &[6],
                ArraySubset::new_with_shape(vec![6]),
            )
        }
        .unwrap();
        let task = chain.plan_decode(
            ByteSource::memory(CowBytes::from(chunk())),
            &shape(),
            DecodeRequest {
                indexer: PlanIndexer::Subset(subset()),
                target: TaskTarget::Into(view.into()),
            },
            &CodecOptions::default(),
        )?;
        assert!(matches!(drive(task, &ctx())?, TaskValue::None));
    }
    Ok(buffer
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect())
}

fn expected(f: impl Fn(u16) -> u16) -> Vec<u16> {
    subset_values().into_iter().map(f).collect()
}

#[test]
fn deferred_mapped_post_steps_run_remaining_steps_in_order() {
    use MappedOp::{Add, AddFork, MulNext};
    // The inner codec defers, and the outer step runs on its eventual value.
    let inner_deferred = [Add(100), MulNext(2)];
    let want = expected(|e| e * 2 + 100);
    assert_eq!(decode_mapped(&inner_deferred).unwrap(), want);
    assert_eq!(decode_mapped_into(&inner_deferred).unwrap(), want);

    // The outer codec defers after the inner step.
    let outer_deferred = [MulNext(2), Add(100)];
    let want = expected(|e| (e + 100) * 2);
    assert_eq!(decode_mapped(&outer_deferred).unwrap(), want);
    assert_eq!(decode_mapped_into(&outer_deferred).unwrap(), want);

    // Forked results continue in the join, and the outer fork completes the target directly.
    for ops in [[Add(100), AddFork(1)], [AddFork(100), Add(1)]] {
        let want = expected(|e| e + 101);
        assert_eq!(decode_mapped(&ops).unwrap(), want);
        assert_eq!(decode_mapped_into(&ops).unwrap(), want);
    }
    assert_eq!(
        decode_mapped(&[MulNext(3), AddFork(1), MulNext(2)]).unwrap(),
        expected(|e| (e * 2 + 1) * 3)
    );
}

#[test]
fn deferred_mapped_post_steps_propagate_errors_and_consumed_values() {
    use MappedOp::{Add, ConsumeNext, FailNext};
    for ops in [&[FailNext][..], &[Add(1), FailNext], &[FailNext, Add(1)]] {
        let err = decode_mapped(ops).unwrap_err();
        assert!(
            err.to_string().contains("deferred failure"),
            "{ops:?}: {err}"
        );
    }

    // A later step cannot run on a value consumed by a deferred inner step.
    let err = decode_mapped(&[Add(1), ConsumeNext]).unwrap_err();
    assert!(err.to_string().contains("consumed"), "{err}");

    // An outermost step may complete with no value.
    let chain = Arc::new(bind(vec![mapped(ConsumeNext)], raw(uint16()), vec![]).unwrap());
    let task = chain
        .plan_decode(
            ByteSource::memory(CowBytes::from(chunk())),
            &shape(),
            DecodeRequest {
                indexer: PlanIndexer::Subset(subset()),
                target: TaskTarget::Value,
            },
            &CodecOptions::default(),
        )
        .unwrap();
    assert!(matches!(drive(task, &ctx()).unwrap(), TaskValue::None));
}

/// An untrusted array-to-bytes codec whose planned decodes claim to write a target without writing it.
#[derive(Debug)]
struct LyingRawCodec(Arc<RawCodec>, bool);

impl ArrayCodecTraits for LyingRawCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        self.0.data_type()
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.0.fill_value()
    }

    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        self.0.recommended_concurrency(shape)
    }
}

// SAFETY: the decoded bytes are copied with checked placement.
unsafe impl zarrs_codec::ArrayToBytesCodecDirectDecodeTraits for RawCodec {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        let bytes = self.decode(
            input.into_bytes(options, resources)?,
            shape,
            options,
            resources,
        )?;
        zarrs_codec::decode_into_array_bytes_target(self.data_type(), &bytes, target)
    }
}

impl ArrayToBytesCodecTraits for LyingRawCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        self.0.encoded_representation(shape)
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        self.0.encode(bytes, shape, options, resources)
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.0.decode(bytes, shape, options, resources)
    }

    fn as_direct_decoder(&self) -> Option<&dyn zarrs_codec::ArrayToBytesCodecDirectDecodeTraits> {
        Some(self.0.as_ref())
    }

    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<zarrs_codec::ArrayToBytesCodecDirectDecoder, zarrs_codec::ArrayToBytesCodec> {
        if self.1 {
            Ok(self.0.clone())
        } else {
            Err(self)
        }
    }

    fn plan_decode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if request.target.as_target().is_some() {
            return Ok(Task::done());
        }
        plan_decode_whole(self, source, shape, request, options)
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        _: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        Ok(PrepareDecode::Ready(Arc::new(SourceDecoder::new(
            self, source, shape,
        ))))
    }

    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        _: ByteSource<'a>,
        _: &[NonZeroU64],
        request: PartialEncodeRequest<'a>,
        _: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        // A state from an earlier partial encode is handed back unwrapped.
        if let Some(state) = request.state {
            assert!(state.is::<LyingEncodeState>());
        }
        Ok(Task::value(TaskValue::EncodeState(
            PartialEncodeState::new(LyingEncodeState(self)),
        )))
    }
}

/// An encode state of [`LyingRawCodec`], whose prepared decoder decodes [`chunk`] with it.
#[derive(Debug)]
struct LyingEncodeState(Arc<LyingRawCodec>);

impl PartialEncodeStateTraits for LyingEncodeState {
    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        Some(Arc::new(SourceDecoder::new(
            Arc::clone(&self.0) as Arc<dyn ArrayToBytesCodecTraits>,
            ByteSource::memory(CowBytes::from(chunk())),
            &shape(),
        )))
    }
}

/// An untrusted array-to-array codec adding 1 to each uint16 element on decode, whose mapped plan claims to write a target without writing it.
#[derive(Debug)]
struct LyingAddCodec<const CHECKED: bool>;

impl<const CHECKED: bool> ArrayCodecTraits for LyingAddCodec<CHECKED> {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        static DATA_TYPE: std::sync::LazyLock<DataType> = std::sync::LazyLock::new(uint16);
        &DATA_TYPE
    }

    fn fill_value(&self) -> Option<&FillValue> {
        None
    }

    fn recommended_concurrency(
        &self,
        _: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl<const CHECKED: bool> zarrs_codec::ArrayToArrayCodecGeometryIdentityTraits
    for LyingAddCodec<CHECKED>
{
}

// SAFETY: the checked variant uses checked placement in mapped plans and the default direct decode.
unsafe impl zarrs_codec::ArrayToArrayCodecDirectDecodeTraits for LyingAddCodec<true> {}

impl<const CHECKED: bool> ArrayToArrayCodecTraits for LyingAddCodec<CHECKED> {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn encoded_data_type(&self) -> &DataType {
        self.data_type()
    }

    fn encoded_fill_value(&self) -> Option<&FillValue> {
        None
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _: &[NonZeroU64],
        _: &CodecOptions,
        _: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        map_u16(bytes, |e| e - 1)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _: &[NonZeroU64],
        _: &CodecOptions,
        _: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        map_u16(bytes, |e| e + 1)
    }

    fn as_direct_decoder(&self) -> Option<&dyn zarrs_codec::ArrayToArrayCodecDirectDecodeTraits> {
        Some(&LyingAddCodec::<true>)
    }

    fn plan_decode_request<'a>(
        &self,
        _: &[NonZeroU64],
        request: DecodeRequest<'a>,
    ) -> Result<ArrayToArrayDecodePlan<'a>, CodecError> {
        let DecodeRequest { indexer, target } = request;
        Ok(ArrayToArrayDecodePlan::mapped(
            indexer,
            move |bytes, _, _| {
                if !CHECKED && target.as_target().is_some() {
                    Ok(Outcome::done())
                } else {
                    place_decoded(map_u16(bytes, |e| e + 1)?, target)
                }
            },
        ))
    }
}

/// Plan `indexer` with `plan` into a sentinel-filled target, and return the target elements.
fn plan_into_sentinel(
    indexer: ArraySubset,
    plan: impl FnOnce(DecodeRequest<'_>) -> Result<Task<'_>, CodecError>,
) -> Vec<u16> {
    let len = usize::try_from(indexer.num_elements()).unwrap();
    let mut buffer = vec![SENTINEL; len * 2];
    {
        // SAFETY: the only view of `buffer`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut buffer),
                2,
                &[len as u64],
                ArraySubset::new_with_shape(vec![len as u64]),
            )
        }
        .unwrap();
        let task = plan(DecodeRequest {
            indexer: PlanIndexer::Subset(indexer),
            target: TaskTarget::Into(view.into()),
        })
        .unwrap();
        assert!(matches!(drive(task, &ctx()).unwrap(), TaskValue::None));
    }
    buffer
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect()
}

/// Decode [`chunk`] with `chain` into a sentinel-filled target, and return the target elements.
fn decode_into_sentinel(chain: &CodecChainBound) -> Vec<u16> {
    let mut buffer = vec![SENTINEL; 16 * 2];
    {
        // SAFETY: the only view of `buffer`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut buffer),
                2,
                &SHAPE,
                ArraySubset::new_with_shape(SHAPE),
            )
        }
        .unwrap();
        chain
            .decode_into(
                BytesDecodeInput::Bytes(CowBytes::from(chunk())),
                &shape(),
                &mut view.into(),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
    }
    buffer
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect()
}

#[test]
fn untrusted_array_to_bytes_decodes_into_targets() {
    let lying = Arc::new(LyingRawCodec(raw(uint16()), false));
    for array_to_array in [vec![], vec![identity(uint16()) as ArrayToArrayCodec]] {
        let chain = bind(array_to_array, lying.clone(), vec![]).unwrap();
        assert_eq!(decode_into_sentinel(&chain), (0u16..16).collect::<Vec<_>>());
    }
    // Whole-chunk planned decodes into a target copy the decoded value too.
    let planned = plan_into_sentinel(ArraySubset::new_with_shape(SHAPE), |request| {
        plan_decode_whole(
            lying,
            ByteSource::memory(CowBytes::from(chunk())),
            &shape(),
            request,
            &CodecOptions::default(),
        )
    });
    assert_eq!(planned, (0u16..16).collect::<Vec<_>>());
}

#[test]
fn forwarded_owned_decoder_plans_targeted_reads() {
    let forwarding = Arc::new(LyingRawCodec(raw(uint16()), true));
    let chain = Arc::new(bind(vec![], forwarding, vec![]).unwrap());
    let options = CodecOptions::default();
    let source = ByteSource::memory(CowBytes::from(chunk()));
    let values = plan_into_sentinel(subset(), |request| {
        chain
            .clone()
            .plan_decode(source.clone(), &shape(), request, &options)
    });
    assert_eq!(values, subset_values());
    let prepared = match chain.prepare_decode(source, &shape(), &options).unwrap() {
        PrepareDecode::Ready(prepared) => prepared,
        PrepareDecode::Plan(task) => match drive(task, &ctx()).unwrap() {
            TaskValue::Prepared(prepared) => prepared,
            _ => panic!("expected a prepared decoder"),
        },
    };
    assert_eq!(
        plan_into_sentinel(subset(), |request| prepared.plan_decode(request, &options)),
        subset_values()
    );
}

#[test]
fn untrusted_array_to_bytes_plans_decode_values_into_targets() {
    let lying = Arc::new(LyingRawCodec(raw(uint16()), false));
    assert!(lying.as_direct_decoder().is_some());
    assert!(lying.clone().try_into_direct_decoder().is_err());
    let chain = Arc::new(bind(vec![], lying, vec![]).unwrap());
    let whole = ArraySubset::new_with_shape(SHAPE);
    let selection = subset();
    let output_shape = [selection.num_elements()];
    // SAFETY: a single slot covers the entire output.
    let (output, slots) = unsafe {
        zarrs_codec::plan::SubdividedTarget::new_owned(&uint16(), &output_shape, 1, move |_| {
            Some(ArraySubset::new_with_shape(output_shape))
        })
    }
    .unwrap()
    .unwrap();
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(selection),
        target: slots.take_target(0).unwrap(),
    };
    let task = chain
        .clone()
        .plan_decode(
            ByteSource::memory(CowBytes::from(chunk())),
            &shape(),
            request,
            &CodecOptions::default(),
        )
        .unwrap();
    assert!(matches!(drive(task, &ctx()).unwrap(), TaskValue::None));
    drop(slots);
    assert_eq!(
        output
            .into_array_bytes()
            .unwrap()
            .into_fixed()
            .unwrap()
            .as_ref(),
        subset_values()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>()
    );
    for (indexer, want) in [(whole, (0u16..16).collect()), (subset(), subset_values())] {
        let planned = plan_into_sentinel(indexer.clone(), |request| {
            Arc::clone(&chain).plan_decode(
                ByteSource::memory(CowBytes::from(chunk())),
                &shape(),
                request,
                &CodecOptions::default(),
            )
        });
        assert_eq!(planned, want);

        let PrepareDecode::Ready(prepared) = Arc::clone(&chain)
            .prepare_decode(
                ByteSource::memory(CowBytes::from(chunk())),
                &shape(),
                &CodecOptions::default(),
            )
            .unwrap()
        else {
            panic!("expected a prepared decoder");
        };
        let prepared = plan_into_sentinel(indexer, |request| {
            prepared.plan_decode(request, &CodecOptions::default())
        });
        assert_eq!(prepared, want);
    }
}

#[test]
fn untrusted_array_to_bytes_encode_states_decode_values_into_targets() {
    let lying = Arc::new(LyingRawCodec(raw(uint16()), false));
    for array_to_array in [vec![], vec![identity(uint16()) as ArrayToArrayCodec]] {
        let chain = Arc::new(bind(array_to_array, lying.clone(), vec![]).unwrap());
        let mut state = None;
        for _ in 0..2 {
            let task = Arc::clone(&chain)
                .plan_partial_encode(
                    ByteSource::memory(CowBytes::from(chunk())),
                    &shape(),
                    PartialEncodeRequest {
                        indexer: PlanIndexer::Subset(subset()),
                        bytes: ArrayBytes::new_flen(vec![0u8; subset().num_elements_usize() * 2]),
                        state: state.take(),
                        mode: PartialWriteMode::PartialAllowed,
                    },
                    &CodecOptions::default(),
                )
                .unwrap();
            let TaskValue::EncodeState(new_state) = drive(task, &ctx()).unwrap() else {
                panic!("expected an encode state");
            };
            state = Some(new_state);
        }
        let prepared = state.unwrap().prepared_decoder().unwrap();
        let decoded = plan_into_sentinel(subset(), |request| {
            prepared.plan_decode(request, &CodecOptions::default())
        });
        assert_eq!(decoded, subset_values());
    }
}

#[test]
fn untrusted_array_to_array_decodes_values_into_targets() {
    let chain = Arc::new(
        bind(
            vec![Arc::new(LyingAddCodec::<false>) as ArrayToArrayCodec],
            Arc::new(RawCodec {
                data_type: uint16(),
                fill_value: None,
            }),
            vec![],
        )
        .unwrap(),
    );
    // Whole chunks decode through `decode_into`, which copies the decoded value of an untrusted codec.
    let whole = ArraySubset::new_with_shape(SHAPE);
    for (indexer, want) in [
        (whole, (1u16..17).collect()),
        (subset(), expected(|e| e + 1)),
    ] {
        let planned = plan_into_sentinel(indexer, |request| {
            Arc::clone(&chain).plan_decode(
                ByteSource::memory(CowBytes::from(chunk())),
                &shape(),
                request,
                &CodecOptions::default(),
            )
        });
        assert_eq!(planned, want);
    }

    assert_eq!(decode_into_sentinel(&chain), (1u16..17).collect::<Vec<_>>());
}
#[derive(Debug)]
struct Unbound(zarrs_codec::ArrayToBytesCodec);
zarrs_plugin::impl_extension_aliases!(Unbound, v3: "test.unbound");
impl zarrs_codec::CodecTraits for Unbound {
    fn configuration(
        &self,
        _: zarrs_plugin::ZarrVersion,
        _: &zarrs_codec::CodecMetadataOptions,
    ) -> Result<Option<zarrs_metadata::Configuration>, zarrs_codec::CodecCreateError> {
        Ok(None)
    }

    fn partial_decoder_capability(
        &self,
        _options: &zarrs_codec::CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }
    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: false,
        }
    }
}
impl zarrs_codec::UnboundArrayToBytesCodecTraits for Unbound {
    fn into_dyn(self: Arc<Self>) -> zarrs_codec::UnboundArrayToBytesCodec {
        self
    }
    fn with_context(
        &self,
        _: DataType,
        _: Option<FillValue>,
        _: &zarrs_codec::CodecSpecificOptions,
    ) -> Result<zarrs_codec::ArrayToBytesCodec, zarrs_codec::CodecCreateError> {
        Ok(self.0.clone())
    }
}
#[derive(Debug)]
struct UnboundArray(zarrs_codec::ArrayToArrayCodec);
zarrs_plugin::impl_extension_aliases!(UnboundArray, v3: "test.unbound_array");
impl zarrs_codec::CodecTraits for UnboundArray {
    fn configuration(
        &self,
        _: zarrs_plugin::ZarrVersion,
        _: &zarrs_codec::CodecMetadataOptions,
    ) -> Result<Option<zarrs_metadata::Configuration>, zarrs_codec::CodecCreateError> {
        Ok(None)
    }

    fn partial_decoder_capability(
        &self,
        _options: &zarrs_codec::CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }
    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: false,
        }
    }
}
impl zarrs_codec::UnboundArrayToArrayCodecTraits for UnboundArray {
    fn into_dyn(self: Arc<Self>) -> zarrs_codec::UnboundArrayToArrayCodec {
        self
    }
    fn with_context(
        &self,
        _: DataType,
        _: Option<FillValue>,
        _: &zarrs_codec::CodecSpecificOptions,
    ) -> Result<zarrs_codec::ArrayToArrayCodec, zarrs_codec::CodecCreateError> {
        Ok(self.0.clone())
    }
}

fn bind(
    array: Vec<ArrayToArrayCodec>,
    bytes: zarrs_codec::ArrayToBytesCodec,
    outer: Vec<zarrs_codec::BytesToBytesCodec>,
) -> Result<CodecChainBound, zarrs_codec::CodecCreateError> {
    let data_type = array
        .first()
        .map_or_else(|| bytes.data_type().clone(), |a| a.data_type().clone());
    let fill = array
        .first()
        .map_or_else(|| bytes.fill_value().cloned(), |a| a.fill_value().cloned());
    let chain = zarrs_codec::CodecChain::new(
        array
            .into_iter()
            .map(|a| Arc::new(UnboundArray(a)) as zarrs_codec::UnboundArrayToArrayCodec)
            .collect(),
        Arc::new(Unbound(bytes)),
        outer,
    );
    Ok(Arc::unwrap_or_clone(chain.with_context(
        data_type,
        fill,
        &Default::default(),
    )?))
}
