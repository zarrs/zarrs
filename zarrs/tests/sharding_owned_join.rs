#![allow(missing_docs)]

//! The `sharding_indexed` joins that adopt owned decode buffers.
//!
//! An external driver may run the join before every child has written its region, or while a child
//! still holds its slot.
//! The join must then return zeros (and nulls for optional data types) or an error, respectively.

use std::num::NonZeroU64;
use std::sync::Arc;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::{CodecChain, ShardingCodecBuilder, driver};
use zarrs::array::{ArraySubset, DataType, Element, FillValue, Resources, data_type};
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DecodeRequest, Join, JoinThenFn, Outcome,
    PlanIndexer, PrepareDecode, PreparedDecoder, Reads, TaskStep, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayToBytesCodecTraits,
    BytesToBytesCodec, CodecOptions, ComputeResources, CowBytes,
};

const SHARD_SHAPE: [u64; 2] = [4, 6];
const SUBCHUNK_SHAPE: [u64; 2] = [2, 2];
/// Spans six subchunks, each partially.
const SUBSET: [std::ops::Range<u64>; 2] = [1..4, 1..5];
/// The caller's target for the shape fallback: a `[4, 3]` strided view of a `[4, 6]` array, which
/// cannot be reshaped in place to the `[3, 4]` subset shape.
const TARGET_ARRAY_SHAPE: [u64; 2] = [4, 6];
const TARGET_REGION: [std::ops::Range<u64>; 2] = [0..4, 0..3];
const SENTINEL: u8 = 0xAB;

fn nz(shape: [u64; 2]) -> Vec<NonZeroU64> {
    shape.map(|s| NonZeroU64::new(s).unwrap()).to_vec()
}

/// The innermost fixed size and optional nesting depth of `data_type`.
fn layout(data_type: &DataType) -> (usize, usize) {
    let mut data_type = data_type;
    let mut depth = 0;
    while let Some(inner) = data_type.optional_inner() {
        data_type = inner;
        depth += 1;
    }
    (data_type.as_fixed().unwrap().size(), depth)
}

/// Zeros for fixed data, and nulls at every optional level.
fn zeroed(data_type: &DataType, num_elements: usize) -> ArrayBytes<'static> {
    let (size, depth) = layout(data_type);
    let mut bytes = ArrayBytes::new_flen(vec![0u8; num_elements * size]);
    for _ in 0..depth {
        bytes = bytes.with_optional_mask(vec![false; num_elements]);
    }
    bytes
}

/// Caller-owned buffers for the shape fallback target.
struct Buffers {
    size: usize,
    data: Vec<u8>,
    masks: Vec<Vec<u8>>,
}

impl Buffers {
    fn new(data_type: &DataType) -> Self {
        let (size, depth) = layout(data_type);
        let n = usize::try_from(TARGET_ARRAY_SHAPE.iter().product::<u64>()).unwrap();
        Self {
            size,
            data: vec![SENTINEL; n * size],
            masks: vec![vec![SENTINEL; n]; depth],
        }
    }

    fn target(&mut self) -> ArrayBytesTarget<'_> {
        let region = ArraySubset::new_with_ranges(&TARGET_REGION);
        // SAFETY: the data and each mask have a single view.
        let data = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut self.data),
                self.size,
                &TARGET_ARRAY_SHAPE,
                region.clone(),
            )
        }
        .unwrap();
        let masks = self.masks.iter_mut().map(|mask| {
            // SAFETY: as above.
            unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(mask),
                    1,
                    &TARGET_ARRAY_SHAPE,
                    region.clone(),
                )
            }
            .unwrap()
        });
        ArrayBytesTarget::from(data)
            .with_optional_masks(masks)
            .unwrap()
    }

    /// The target region in C order as array bytes, checking that bytes outside it are untouched.
    fn region(&self) -> ArrayBytes<'static> {
        let cols = usize::try_from(TARGET_ARRAY_SHAPE[1]).unwrap();
        let region_cols = usize::try_from(TARGET_REGION[1].end).unwrap();
        let split = |bytes: &[u8], size: usize| {
            let mut inside = Vec::new();
            for (i, element) in bytes.chunks_exact(size).enumerate() {
                if i % cols < region_cols {
                    inside.extend_from_slice(element);
                } else {
                    assert!(element.iter().all(|&b| b == SENTINEL));
                }
            }
            inside
        };
        let mut bytes = ArrayBytes::new_flen(split(&self.data, self.size));
        for mask in self.masks.iter().rev() {
            bytes =
                bytes.with_optional_mask(zarrs_codec::ArrayBytesMask::new(split(mask, 1)).unwrap());
        }
        bytes
    }
}

struct Case {
    data_type: DataType,
    prepared: Arc<dyn PreparedDecoder>,
    expected: ArrayBytes<'static>,
}

/// A shard codec over `subchunk_bytes_to_bytes` codecs, so that subchunk decodes over the in-memory
/// shard can be deferred (and hold their slot).
fn case(
    data_type: DataType,
    fill_value: FillValue,
    decoded: ArrayBytes<'static>,
    subchunk_bytes_to_bytes: Vec<BytesToBytesCodec>,
) -> Case {
    let sharding = ShardingCodecBuilder::new(nz(SUBCHUNK_SHAPE), &data_type)
        .bytes_to_bytes_codecs(subchunk_bytes_to_bytes)
        .build_arc();
    let codec = CodecChain::new(vec![], sharding, vec![])
        .with_context(
            data_type.clone(),
            Some(fill_value),
            &zarrs_codec::CodecSpecificOptions::default(),
        )
        .unwrap();
    let shape = nz(SHARD_SHAPE);
    let options = CodecOptions::default();
    let encoded = codec
        .encode(decoded.clone(), &shape, &options, &ComputeResources::new(1))
        .unwrap()
        .into_vec();
    let PrepareDecode::Plan(task) = codec
        .prepare_decode(
            ByteSource::memory(CowBytes::from(encoded)),
            &shape,
            &options,
        )
        .unwrap()
    else {
        panic!("expected a preparation plan");
    };
    // The source is in memory, so the handle is never read.
    let TaskValue::Prepared(prepared) = driver::drive(
        task,
        &Vec::<u8>::new(),
        &options,
        &Resources::from(ComputeResources::new(1)),
    )
    .unwrap() else {
        panic!("expected a prepared decoder");
    };
    let expected = decoded
        .extract_array_subset(
            &ArraySubset::new_with_ranges(&SUBSET),
            &SHARD_SHAPE,
            &data_type,
        )
        .unwrap()
        .into_owned();
    Case {
        data_type,
        prepared,
        expected,
    }
}

fn request(target: TaskTarget<'_>) -> DecodeRequest<'_> {
    DecodeRequest {
        indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&SUBSET)),
        target,
    }
}

/// Plan `target` and split the fork into its children and join.
fn fork<'a>(case: &Case, target: TaskTarget<'a>) -> (Children<'a>, JoinThenFn<'a>) {
    let task = case
        .prepared
        .clone()
        .plan_decode(request(target), &CodecOptions::default())
        .unwrap();
    let TaskStep::Ready(Outcome::Fork {
        children,
        join: Some(Join::Then(join)),
    }) = task.into_step()
    else {
        panic!("expected a fork with a barrier join");
    };
    (children, join)
}

/// Run the first child without driving its continuation, which holds the child's slot.
fn hold_first_child<'a>(children: Children<'a>, ctx: &ComputeCtx) -> Outcome<'a> {
    let Children::Indexed(indexed) = children else {
        panic!("expected indexed children");
    };
    let reads = match indexed.step(0).unwrap() {
        ChildStep::Compute => Reads::Missing,
        ChildStep::Read { source, intent, .. } => {
            let zarrs_codec::plan::ReadIntent::Ranges(ranges) = intent else {
                panic!("expected a range read");
            };
            source.read_inline(&ranges, false).unwrap()
        }
        ChildStep::Skip => panic!("expected a child step"),
    };
    let held = indexed.compute(0, reads, ctx).unwrap();
    assert!(
        matches!(held, Outcome::Next(_)),
        "the child should hold its slot"
    );
    held
}

fn check(case: &Case) {
    let ctx = ComputeCtx::new(ComputeResources::new(1));
    let options = CodecOptions::default();
    let num_elements = SUBSET.iter().map(|r| r.end - r.start).product::<u64>();
    let num_elements = usize::try_from(num_elements).unwrap();

    // Value join: skipped children yield zeros and nulls.
    let (children, join) = fork(case, TaskTarget::Value);
    drop(children);
    let Outcome::Value(TaskValue::Array(bytes)) = join.call(&ctx).unwrap() else {
        panic!("expected an array value");
    };
    assert_eq!(bytes, zeroed(&case.data_type, num_elements));

    // Value join: a live child handle fails the join.
    let (children, join) = fork(case, TaskTarget::Value);
    let held = hold_first_child(children, &ctx);
    assert!(join.call(&ctx).is_err());
    drop(held);

    // Value join: normal decoding.
    let task = case
        .prepared
        .clone()
        .plan_decode(request(TaskTarget::Value), &options)
        .unwrap();
    let TaskValue::Array(bytes) = driver::drive(
        task,
        &Vec::<u8>::new(),
        &options,
        &Resources::from(ComputeResources::new(1)),
    )
    .unwrap() else {
        panic!("expected an array value");
    };
    assert_eq!(bytes, case.expected);

    // Shape fallback join: skipped children copy zeros and nulls into the caller's target.
    let mut buffers = Buffers::new(&case.data_type);
    {
        let (children, join) = fork(case, TaskTarget::Into(buffers.target()));
        drop(children);
        assert!(matches!(
            join.call(&ctx).unwrap(),
            Outcome::Value(TaskValue::None)
        ));
    }
    assert_eq!(buffers.region(), zeroed(&case.data_type, num_elements));

    // Shape fallback join: a live child handle fails the join without writing the target.
    let mut buffers = Buffers::new(&case.data_type);
    {
        let (children, join) = fork(case, TaskTarget::Into(buffers.target()));
        let held = hold_first_child(children, &ctx);
        assert!(join.call(&ctx).is_err());
        drop(held);
    }
    assert!(buffers.data.iter().all(|&b| b == SENTINEL));

    // Shape fallback join: normal decoding.
    let mut buffers = Buffers::new(&case.data_type);
    {
        let task = case
            .prepared
            .clone()
            .plan_decode(request(TaskTarget::Into(buffers.target())), &options)
            .unwrap();
        driver::drive(
            task,
            &Vec::<u8>::new(),
            &options,
            &Resources::from(ComputeResources::new(1)),
        )
        .unwrap();
    }
    assert_eq!(buffers.region(), case.expected);
}

#[cfg(feature = "gzip")]
#[test]
fn sharding_owned_join_uint16() {
    let elements: Vec<u16> = (100..124).collect();
    let data_type = data_type::uint16();
    check(&case(
        data_type.clone(),
        FillValue::from(7u16),
        u16::to_array_bytes(&data_type, &elements)
            .unwrap()
            .into_owned(),
        vec![Arc::new(zarrs::array::codec::GzipCodec::new(5).unwrap())],
    ));
}

#[test]
fn sharding_owned_join_optional_optional_uint16() {
    let elements: Vec<Option<Option<u16>>> = (0..24u16)
        .map(|i| match i % 3 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(100 + i)),
        })
        .collect();
    let data_type = data_type::uint16().to_optional().to_optional();
    check(&case(
        data_type.clone(),
        FillValue::new_optional_null(),
        Option::<Option<u16>>::to_array_bytes(&data_type, &elements)
            .unwrap()
            .into_owned(),
        vec![],
    ));
}
