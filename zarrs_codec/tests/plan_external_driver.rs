//! External driver contract test for `zarrs_codec::plan`.
//!
//! Exercises the public sans-I/O task protocol purely from outside `zarrs_codec` and without
//! touching any storage trait or async runtime.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::num::NonZeroU64;
use std::sync::Arc;

use smallvec::SmallVec;
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_byte_range::{ByteRange, InvalidByteRangeError};
use zarrs_chunk_grid::{ArraySubset, Indexer};
use zarrs_codec::plan::{
    ByteSource, ByteSourceKind, ChildStep, Children, ComputeCtx, DecodeRequest, IndexedTasks, Join,
    Outcome, PartialEncodeRequest, PartialWriteMode, PlanIndexer, ReadIntent, Reads, ResolvedRange,
    SubdividedTarget, Task, TaskStep, TaskTarget, TaskValue, WriteOp,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits,
    ArrayToBytesCodecTraits, BytesRepresentation, CodecError, CodecOptions, ComputeResources,
    CowBytes, RecommendedConcurrency,
};
use zarrs_data_type::{
    DataType, DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits, FillValue,
    FixedDataTypeTraits,
};

/// Counting global allocator used to assert `TaskStep::Ready` performs zero heap allocations on the calling thread.
struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    COUNTING.with(|c| c.set(true));
    let result = f();
    COUNTING.with(|c| c.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    (result, allocs)
}

// SAFETY: delegates directly to the system allocator.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn read_in_memory<'a>(
    src: &ByteSource<'a>,
    intent: &ReadIntent,
    object: Option<&[u8]>,
    external_reads: &mut usize,
) -> Result<Reads<'a>, CodecError> {
    match intent {
        ReadIntent::None => Ok(Reads::Missing),
        ReadIntent::Exists => {
            if !src.is_external() {
                match src.kind() {
                    ByteSourceKind::Missing => Ok(Reads::Missing),
                    ByteSourceKind::Memory | ByteSourceKind::RangeDecoded => {
                        Ok(Reads::present(SmallVec::new()))
                    }
                    _ => Err(CodecError::Other(
                        "unsupported byte source kind".to_string(),
                    )),
                }
            } else {
                *external_reads += 1;
                match object {
                    None => Ok(Reads::Missing),
                    Some(_) => Ok(Reads::present(SmallVec::new())),
                }
            }
        }
        ReadIntent::SizeOnly => {
            if !src.is_external() {
                src.read_inline(&[], true)
            } else {
                *external_reads += 1;
                match object {
                    None => Ok(Reads::Missing),
                    Some(data) => Ok(Reads::present_with_size(
                        SmallVec::new(),
                        Some(src.resolve_total_size(data.len() as u64)?),
                    )),
                }
            }
        }
        ReadIntent::Ranges(ranges) | ReadIntent::RangesWithSize(ranges) => {
            let need_size = matches!(intent, ReadIntent::RangesWithSize(_));
            if !src.is_external() {
                src.read_inline(ranges, need_size)
            } else {
                *external_reads += 1;
                let resolved: SmallVec<[ResolvedRange; 1]> = ranges
                    .iter()
                    .map(|&r| src.resolve_range(r))
                    .collect::<Result<_, _>>()?;
                match object {
                    None => Ok(Reads::Missing),
                    Some(data) => {
                        let mut slices = SmallVec::with_capacity(resolved.len());
                        for r in resolved {
                            let ext = r.external_range();
                            let bounds = ext.checked_range_usize(data.len()).ok_or_else(|| {
                                CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                                    ext,
                                    data.len() as u64,
                                ))
                            })?;
                            slices.push(r.finish(CowBytes::from(data[bounds].to_vec()))?);
                        }
                        let total_size = if need_size {
                            Some(src.resolve_total_size(data.len() as u64)?)
                        } else {
                            None
                        };
                        Ok(Reads::present_with_size(slices, total_size))
                    }
                }
            }
        }
        _ => Err(CodecError::Other("unsupported read intent".to_string())),
    }
}

/// Minimal external in-memory driver exercising only the public `zarrs_codec::plan` API.
fn drive_in_memory<'a>(
    mut task: Task<'a>,
    object: Option<&[u8]>,
    ctx: &ComputeCtx,
) -> Result<(TaskValue<'a>, usize), CodecError> {
    let mut external_reads = 0usize;
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = match (step.source(), step.intent()) {
                    (_, ReadIntent::None) => Reads::Missing,
                    (
                        Some(src),
                        intent @ (ReadIntent::Ranges(_)
                        | ReadIntent::RangesWithSize(_)
                        | ReadIntent::SizeOnly
                        | ReadIntent::Exists),
                    ) => {
                        assert_eq!(step.needs_external_io(), src.is_external());
                        read_in_memory(src, intent, object, &mut external_reads)?
                    }
                    (
                        None,
                        ReadIntent::Ranges(_)
                        | ReadIntent::RangesWithSize(_)
                        | ReadIntent::SizeOnly
                        | ReadIntent::Exists,
                    ) => {
                        return Err(CodecError::Other(
                            "deferred range step missing byte source".to_string(),
                        ));
                    }
                    (_, _) => {
                        return Err(CodecError::Other("unsupported read intent".to_string()));
                    }
                };
                step.run(reads, ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok((value, external_reads)),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                let wants_values = join.as_ref().is_some_and(Join::wants_values);
                let mut values = wants_values.then(|| Vec::with_capacity(children.len()));
                match children {
                    Children::Tasks(tasks) => {
                        for child in tasks {
                            let (v, r) = drive_in_memory(child, object, ctx)?;
                            external_reads += r;
                            if let Some(vs) = &mut values {
                                vs.push(v);
                            }
                        }
                    }
                    Children::Indexed(indexed) => {
                        for i in 0..indexed.len() {
                            let v = match indexed.step(i)? {
                                ChildStep::Skip => TaskValue::None,
                                ChildStep::Compute => {
                                    let out = indexed.compute(i, Reads::Missing, ctx)?;
                                    let (v, r) = drive_in_memory(Task::ready(out), object, ctx)?;
                                    external_reads += r;
                                    v
                                }
                                ChildStep::Read { source, intent, .. } => {
                                    let reads = read_in_memory(
                                        &source,
                                        &intent,
                                        object,
                                        &mut external_reads,
                                    )?;
                                    let out = indexed.compute(i, reads, ctx)?;
                                    let (v, r) = drive_in_memory(Task::ready(out), object, ctx)?;
                                    external_reads += r;
                                    v
                                }
                            };
                            if let Some(vs) = &mut values {
                                vs.push(v);
                            }
                        }
                        drop(indexed);
                    }
                }
                let next_outcome = match join {
                    None => Outcome::done(),
                    Some(Join::Collect(j)) => j.call(values.unwrap_or_default(), ctx)?,
                    Some(Join::Then(j)) => j.call(ctx)?,
                };
                match next_outcome {
                    Outcome::Value(value) => return Ok((value, external_reads)),
                    Outcome::Next(next) => task = *next,
                    other => task = Task::ready(other),
                }
            }
            _ => return Err(CodecError::Other("unsupported outcome".to_string())),
        }
    }
}

#[test]
fn ready_tasks_allocate_nothing() {
    let ctx = ComputeCtx::new(ComputeResources::default());

    let ((value, reads), allocs) = count_allocs(|| {
        let task = Task::done();
        drive_in_memory(task, None, &ctx).unwrap()
    });
    assert!(matches!(value, TaskValue::None));
    assert_eq!(reads, 0);
    assert_eq!(allocs, 0, "Task::done must not heap allocate");

    let raw = [1u8, 2, 3, 4];
    let ((value, reads), allocs) = count_allocs(|| {
        let task = Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::Borrowed(
            &raw,
        ))));
        drive_in_memory(task, None, &ctx).unwrap()
    });
    assert_eq!(reads, 0);
    assert_eq!(allocs, 0, "Task::value must not heap allocate");
    let TaskValue::Payload(BytePayload::Single(bytes)) = value else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes.as_ref(), &raw);
}

#[test]
fn external_driver_steps_reads_compute_and_deep_trampoline() {
    let ctx = ComputeCtx::new(ComputeResources::default());
    let data: Vec<u8> = (0u8..32).collect();

    // Pure compute step (no I/O)
    let task = Task::compute(|c| {
        assert_eq!(
            c.resources().compute_target(),
            ComputeResources::default().compute_target()
        );
        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
            CowBytes::from(vec![42]),
        ))))
    });
    let (val, reads) = drive_in_memory(task, Some(&data), &ctx).unwrap();
    assert_eq!(reads, 0);
    let TaskValue::Payload(BytePayload::Single(b)) = val else {
        panic!("expected Bytes");
    };
    assert_eq!(b.as_ref(), &[42]);

    // Multi-range read on present object
    let task = Task::read(
        ByteSource::external(),
        &[ByteRange::FromStart(2, Some(3)), ByteRange::Suffix(2)][..],
        |reads, _| {
            let Reads::Present { slices, .. } = reads else {
                panic!("expected present");
            };
            let mut out = Vec::new();
            for s in slices {
                out.extend_from_slice(&s);
            }
            Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                CowBytes::from(out),
            ))))
        },
    );
    let (val, reads) = drive_in_memory(task, Some(&data), &ctx).unwrap();
    assert_eq!(reads, 1);
    let TaskValue::Payload(BytePayload::Single(b)) = val else {
        panic!("expected Bytes");
    };
    assert_eq!(b.as_ref(), &[2, 3, 4, 30, 31]);

    // Missing object yields Reads::Missing
    let task = Task::read(
        ByteSource::external(),
        [ByteRange::FromStart(0, None)],
        |reads, _| {
            assert!(matches!(reads, Reads::Missing));
            Ok(Outcome::done())
        },
    );
    let (val, reads) = drive_in_memory(task, None, &ctx).unwrap();
    assert_eq!(reads, 1);
    assert!(matches!(val, TaskValue::None));

    // Out-of-bounds range returns InvalidByteRangeError
    let task = Task::read(
        ByteSource::external(),
        [ByteRange::FromStart(30, Some(5))],
        |_, _| Ok(Outcome::done()),
    );
    assert!(matches!(
        drive_in_memory(task, Some(&data), &ctx),
        Err(CodecError::InvalidByteRangeError(_))
    ));

    // Deep Outcome::Next trampoline runs iteratively without growing the stack
    fn chain(remaining: usize) -> Task<'static> {
        if remaining == 0 {
            Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::from(
                vec![7],
            ))))
        } else {
            Task::compute(move |_| Ok(Outcome::Next(Box::new(chain(remaining - 1)))))
        }
    }
    let (val, reads) = drive_in_memory(chain(2_000), None, &ctx).unwrap();
    assert_eq!(reads, 0);
    let TaskValue::Payload(BytePayload::Single(b)) = val else {
        panic!("expected Bytes");
    };
    assert_eq!(b.as_ref(), &[7]);
}

/// Minimal identity fixed-u16 codec using the default `ArrayToBytesCodecTraits::plan_decode`.
#[derive(Debug)]
struct RawU16Codec {
    data_type: DataType,
    fill_value: FillValue,
}

impl ArrayCodecTraits for RawU16Codec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn fill_value(&self) -> Option<&FillValue> {
        Some(&self.fill_value)
    }

    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for RawU16Codec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let count: u64 = shape.iter().map(|d| d.get()).product();
        Ok(BytesRepresentation::FixedSize(count * 2))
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

#[derive(Debug)]
struct FixedTestDataType(usize);

zarrs_plugin::impl_extension_aliases!(FixedTestDataType, v3: "test.fixed");

impl DataTypeTraits for FixedTestDataType {
    fn into_data_type(self: Arc<Self>) -> DataType {
        DataType::Fixed(self)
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
            .filter(|bytes| bytes.len() == self.0)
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

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl FixedDataTypeTraits for FixedTestDataType {
    fn size(&self) -> usize {
        self.0
    }
}

#[test]
fn default_plan_decode_whole_works_through_external_driver() {
    let codec = Arc::new(RawU16Codec {
        data_type: DataType::Fixed(Arc::new(FixedTestDataType(2))),
        fill_value: FillValue::from(99u16),
    });
    let shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
    let raw: Vec<u8> = (0u16..16).flat_map(u16::to_ne_bytes).collect();
    let ctx = ComputeCtx::new(ComputeResources::default());
    let options = CodecOptions::default();

    // Subset value decode (present)
    let subset = ArraySubset::new_with_ranges(&[1..3, 2..4]);
    let task = codec
        .clone()
        .plan_decode(
            ByteSource::external(),
            &shape,
            DecodeRequest {
                indexer: PlanIndexer::Subset(subset.clone()),
                target: TaskTarget::Value,
            },
            &options,
        )
        .unwrap();
    let (val, reads) = drive_in_memory(task, Some(&raw), &ctx).unwrap();
    assert_eq!(reads, 1);
    let TaskValue::Array(bytes) = val else {
        panic!("expected Array");
    };
    let expected: Vec<u8> = [6u16, 7, 10, 11]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    assert_eq!(bytes.into_fixed().unwrap().as_ref(), expected.as_slice());

    // Subset into target (present)
    let mut out = vec![0u8; 4 * 2];
    {
        // SAFETY: sole view of `out`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut out),
                2,
                &[2, 2],
                ArraySubset::new_with_shape(vec![2, 2]),
            )
            .unwrap()
        };
        let task = codec
            .clone()
            .plan_decode(
                ByteSource::external(),
                &shape,
                DecodeRequest {
                    indexer: PlanIndexer::Subset(subset),
                    target: TaskTarget::Into(ArrayBytesTarget::from(view)),
                },
                &options,
            )
            .unwrap();
        let (val, reads) = drive_in_memory(task, Some(&raw), &ctx).unwrap();
        assert_eq!(reads, 1);
        assert!(matches!(val, TaskValue::None));
    }
    assert_eq!(out, expected);

    // Generic indexer on missing object produces fill values
    let coords: Vec<Vec<u64>> = vec![vec![3, 3], vec![0, 1]];
    let indexer: &dyn Indexer = &coords;
    let task = codec
        .plan_decode(
            ByteSource::external(),
            &shape,
            DecodeRequest {
                indexer: PlanIndexer::Borrowed(indexer),
                target: TaskTarget::Value,
            },
            &options,
        )
        .unwrap();
    let (val, reads) = drive_in_memory(task, None, &ctx).unwrap();
    assert_eq!(reads, 1);
    let TaskValue::Array(bytes) = val else {
        panic!("expected Array");
    };
    let expected_fill: Vec<u8> = [99u16, 99].into_iter().flat_map(u16::to_ne_bytes).collect();
    assert_eq!(
        bytes.into_fixed().unwrap().as_ref(),
        expected_fill.as_slice()
    );
}

#[test]
fn default_prepare_decode_reuses_decoded_chunk_through_external_driver() {
    use zarrs_codec::plan::PrepareDecode;

    let codec = Arc::new(RawU16Codec {
        data_type: DataType::Fixed(Arc::new(FixedTestDataType(2))),
        fill_value: FillValue::from(77u16),
    });
    let shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
    let raw: Vec<u8> = (0u16..16).flat_map(u16::to_ne_bytes).collect();
    let ctx = ComputeCtx::new(ComputeResources::default());
    let options = CodecOptions::default();

    // Prepare against present chunk: 1 external read, then 0 external reads for repeated decodes.
    let PrepareDecode::Plan(plan) = codec
        .clone()
        .prepare_decode(ByteSource::external(), &shape, &options)
        .unwrap()
    else {
        panic!("expected PrepareDecode::Plan");
    };
    let (val, reads) = drive_in_memory(plan, Some(&raw), &ctx).unwrap();
    assert_eq!(reads, 1);
    let TaskValue::Prepared(prepared) = val else {
        panic!("expected Prepared");
    };
    assert_eq!(prepared.exists(), Some(true));
    assert_eq!(prepared.size_held(), 32);
    assert!(!prepared.needs_external_io());

    for row in 0..4u64 {
        let subset = ArraySubset::new_with_ranges(&[row..row + 1, 1..3]);
        let task = prepared
            .clone()
            .plan_decode(
                DecodeRequest {
                    indexer: PlanIndexer::Subset(subset),
                    target: TaskTarget::Value,
                },
                &options,
            )
            .unwrap();
        let (val, reads) = drive_in_memory(task, None, &ctx).unwrap();
        assert_eq!(reads, 0);
        let TaskValue::Array(bytes) = val else {
            panic!("expected Array");
        };
        let expected: Vec<u8> = [(row * 4 + 1) as u16, (row * 4 + 2) as u16]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        assert_eq!(bytes.into_fixed().unwrap().as_ref(), expected.as_slice());
    }

    // Prepare against missing chunk: returns MissingDecoder with 0 reads on subsequent decodes.
    let PrepareDecode::Plan(plan) = codec
        .prepare_decode(ByteSource::external(), &shape, &options)
        .unwrap()
    else {
        panic!("expected PrepareDecode::Plan");
    };
    let (val, reads) = drive_in_memory(plan, None, &ctx).unwrap();
    assert_eq!(reads, 1);
    let TaskValue::Prepared(prepared) = val else {
        panic!("expected Prepared");
    };
    assert_eq!(prepared.exists(), Some(false));
    assert_eq!(prepared.size_held(), 0);
    assert!(!prepared.needs_external_io());

    let subset = ArraySubset::new_with_ranges(&[0..1, 0..2]);
    let task = prepared
        .plan_decode(
            DecodeRequest {
                indexer: PlanIndexer::Subset(subset),
                target: TaskTarget::Value,
            },
            &options,
        )
        .unwrap();
    let (val, reads) = drive_in_memory(task, None, &ctx).unwrap();
    assert_eq!(reads, 0);
    let TaskValue::Array(bytes) = val else {
        panic!("expected Array");
    };
    let expected: Vec<u8> = [77u16, 77].into_iter().flat_map(u16::to_ne_bytes).collect();
    assert_eq!(bytes.into_fixed().unwrap().as_ref(), expected.as_slice());
}

#[test]
fn external_driver_drives_indexed_fork_into_subdivided_target() {
    struct SegmentTasks<'a> {
        source: ByteSource<'a>,
        target: SubdividedTarget<'a>,
        segments: [(u64, u64); 3],
    }

    impl<'a> IndexedTasks<'a> for SegmentTasks<'a> {
        fn len(&self) -> usize {
            self.segments.len()
        }

        fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError> {
            let (off, len) = self.segments[index];
            if len == 0 {
                return Ok(ChildStep::Skip);
            }
            Ok(ChildStep::Read {
                source: self.source.interval(off, len)?,
                intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
            })
        }

        fn compute(
            &self,
            index: usize,
            reads: Reads<'a>,
            _ctx: &ComputeCtx,
        ) -> Result<Outcome<'a>, CodecError> {
            let Reads::Present { mut slices, .. } = reads else {
                return Err(CodecError::Other("missing".to_string()));
            };
            let bytes = slices.pop().unwrap();
            let mut slot = self.target.take(index)?;
            zarrs_codec::decode_into_array_bytes_target(
                &DataType::Fixed(Arc::new(FixedTestDataType(1))),
                &ArrayBytes::new_flen(bytes),
                &mut slot,
            )?;
            Ok(Outcome::done())
        }
    }

    let ctx = ComputeCtx::new(ComputeResources::default());
    let object: Vec<u8> = (10u8..20).collect();
    let mut out = [0u8; 6];
    let shape = [6u64];
    {
        // SAFETY: sole view of `out`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut out),
                1,
                &shape,
                ArraySubset::new_with_shape(shape),
            )
            .unwrap()
        };
        let subsets = [
            Some(ArraySubset::new_with_ranges(&[0..2])),
            None,
            Some(ArraySubset::new_with_ranges(&[2..6])),
        ];
        // SAFETY: disjoint ranges [0..2) and [2..6).
        let subdivided = unsafe {
            SubdividedTarget::new(ArrayBytesTarget::from(view), subsets.len(), move |i| {
                subsets[i].clone()
            })
        };
        let indexed = Arc::new(SegmentTasks {
            source: ByteSource::external(),
            target: subdivided,
            segments: [(1, 2), (0, 0), (5, 4)],
        });
        let (val, reads) = drive_in_memory(
            Task::ready(Outcome::Fork {
                children: Children::Indexed(indexed),
                join: None,
            }),
            Some(&object),
            &ctx,
        )
        .unwrap();
        assert!(matches!(val, TaskValue::None));
        assert_eq!(reads, 2);
    }
    assert_eq!(out, [11, 12, 15, 16, 17, 18]);
}

#[test]
fn external_driver_resolves_existence_queries() {
    let ctx = ComputeCtx::new(ComputeResources::default());
    let object = [1u8, 2, 3];
    let exists = |reads: Reads<'_>, _: &ComputeCtx| {
        let present = match reads {
            Reads::Missing => false,
            Reads::Present {
                slices, total_size, ..
            } => {
                assert!(slices.is_empty());
                assert_eq!(total_size, None);
                true
            }
        };
        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
            CowBytes::from(vec![u8::from(present)]),
        ))))
    };
    for (source, object, expected, expected_reads) in [
        (ByteSource::external(), Some(&object[..]), true, 1),
        (ByteSource::external(), None, false, 1),
        (ByteSource::missing(), Some(&object[..]), false, 0),
        (
            ByteSource::memory(CowBytes::from(object.to_vec())),
            None,
            true,
            0,
        ),
    ] {
        let (val, reads) = drive_in_memory(Task::exists(source, exists), object, &ctx).unwrap();
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[u8::from(expected)]);
        assert_eq!(reads, expected_reads);
    }
}

/// Minimal external in-memory write driver exercising `Outcome::Write` and size intents.
fn drive_write_in_memory<'a>(
    mut task: Task<'a>,
    object: &mut Option<Vec<u8>>,
    ctx: &ComputeCtx,
) -> Result<(TaskValue<'a>, usize), CodecError> {
    let mut external_reads = 0usize;
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = match (step.source(), step.intent()) {
                    (_, ReadIntent::None) => Reads::Missing,
                    (Some(src), intent) => {
                        read_in_memory(src, intent, object.as_deref(), &mut external_reads)?
                    }
                    (None, _) => {
                        return Err(CodecError::Other("missing source".to_string()));
                    }
                };
                step.run(reads, ctx)?
            }
        };
        match outcome {
            Outcome::Value(v) => return Ok((v, external_reads)),
            Outcome::Next(next) => task = *next,
            Outcome::Write { ops, then } => {
                for op in ops {
                    match op {
                        WriteOp::Set(payload) => {
                            *object = Some(payload.into_contiguous().into_vec());
                        }
                        WriteOp::SetPartial(parts) => {
                            let buf = object.get_or_insert_with(Vec::new);
                            for (offset, bytes) in parts {
                                let off = usize::try_from(offset).unwrap();
                                if buf.len() < off + bytes.len() {
                                    buf.resize(off + bytes.len(), 0);
                                }
                                buf[off..off + bytes.len()].copy_from_slice(&bytes);
                            }
                        }
                        WriteOp::Erase => {
                            *object = None;
                        }
                        _ => return Err(CodecError::Other("unsupported write op".to_string())),
                    }
                }
                return Ok((then.map_or(TaskValue::None, |b| *b), external_reads));
            }
            _ => return Err(CodecError::Other("unsupported outcome".to_string())),
        }
    }
}

#[test]
fn default_plan_partial_encode_whole_works_through_external_driver() {
    let codec = Arc::new(RawU16Codec {
        data_type: DataType::Fixed(Arc::new(FixedTestDataType(2))),
        fill_value: FillValue::from(5u16),
    });
    let shape = [NonZeroU64::new(4).unwrap()];
    let ctx = ComputeCtx::new(ComputeResources::default());
    let options = CodecOptions::default();

    let mut object = Some(b"garbage".to_vec());

    // Whole-chunk update skips reading the existing corrupt object.
    let whole = ArraySubset::new_with_ranges(&[0..4]);
    let data: Vec<u8> = [10u16, 20, 30, 40]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let task = codec
        .clone()
        .plan_partial_encode(
            ByteSource::external(),
            &shape,
            PartialEncodeRequest {
                indexer: PlanIndexer::Subset(whole.clone()),
                bytes: ArrayBytes::new_flen(data),
                state: None,
                mode: PartialWriteMode::FullOnly,
            },
            &options,
        )
        .unwrap();
    let (val, reads) = drive_write_in_memory(task, &mut object, &ctx).unwrap();
    assert!(matches!(val, TaskValue::None));
    assert_eq!(reads, 0);
    assert_eq!(
        bytemuck::cast_slice::<u8, u16>(object.as_deref().unwrap()),
        &[10u16, 20, 30, 40]
    );

    // Partial update reads once, modifies, and writes back.
    let part: Vec<u8> = [99u16, 88].into_iter().flat_map(u16::to_ne_bytes).collect();
    let task = codec
        .clone()
        .plan_partial_encode(
            ByteSource::external(),
            &shape,
            PartialEncodeRequest {
                indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[1..3])),
                bytes: ArrayBytes::new_flen(part),
                state: None,
                mode: PartialWriteMode::FullOnly,
            },
            &options,
        )
        .unwrap();
    let (_, reads) = drive_write_in_memory(task, &mut object, &ctx).unwrap();
    assert_eq!(reads, 1);
    assert_eq!(
        bytemuck::cast_slice::<u8, u16>(object.as_deref().unwrap()),
        &[10u16, 99, 88, 40]
    );

    // Replacing whole chunk with fill value erases without reading.
    let fill: Vec<u8> = [5u16; 4].into_iter().flat_map(u16::to_ne_bytes).collect();
    let task = codec
        .plan_partial_encode(
            ByteSource::external(),
            &shape,
            PartialEncodeRequest {
                indexer: PlanIndexer::Subset(whole),
                bytes: ArrayBytes::new_flen(fill),
                state: None,
                mode: PartialWriteMode::FullOnly,
            },
            &options,
        )
        .unwrap();
    let (_, reads) = drive_write_in_memory(task, &mut object, &ctx).unwrap();
    assert_eq!(reads, 0);
    assert!(object.is_none());
}
