//! Planned decoding through codec chains with test codecs.

use std::num::NonZeroU64;
use std::sync::Arc;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_chunk_grid::ArraySubset;
use zarrs_codec::plan::{
    ByteSource, Children, ComputeCtx, DecodeRequest, Join, Outcome, PlanIndexer, PrepareDecode,
    ReadIntent, Reads, SourceDecoder, Task, TaskStep, TaskTarget, TaskValue, plan_decode_whole,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits,
    ArrayToBytesCodecTraits, BytesDecodeInput, BytesRepresentation, CodecError, CodecOptions,
    ComputeResources, CowBytes, RecommendedConcurrency,
};
use zarrs_data_type::{
    DataType, DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits, FillValue,
    FixedDataTypeTraits,
};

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
fn raw(data_type: DataType) -> Arc<RawCodec> {
    Arc::new(RawCodec {
        fill_value: Some(FillValue::new(vec![
            0;
            data_type.as_fixed().unwrap().size()
        ])),
        data_type,
    })
}

fn ctx() -> ComputeCtx {
    ComputeCtx::new(ComputeResources::new(1))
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
#[test]
fn forwarded_owned_decoder_plans_targeted_reads() {
    let forwarding = Arc::new(LyingRawCodec(raw(uint16()), true));
    let chain = bind(forwarding);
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
    let chain = bind(lying);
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

#[derive(Debug)]
struct Unbound(Arc<LyingRawCodec>);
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
fn bind(codec: Arc<LyingRawCodec>) -> Arc<zarrs_codec::CodecChainBound> {
    zarrs_codec::CodecChain::new(vec![], Arc::new(Unbound(codec)), vec![])
        .with_context(
            uint16(),
            Some(FillValue::new(vec![0; 2])),
            &Default::default(),
        )
        .unwrap()
}
