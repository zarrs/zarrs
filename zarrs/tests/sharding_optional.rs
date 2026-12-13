#![allow(missing_docs)]

//! Tests for the `sharding_indexed` codec with optional data types.

use std::fmt::Debug;
use std::num::NonZeroU64;
use std::sync::Arc;
#[cfg(feature = "async")]
use zarrs::array::AsyncArrayPartialDecoderDecodeIntoExt as _;
use zarrs::array::SyncArrayPartialDecoderDecodeIntoExt as _;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::ShardingCodecBuilder;
use zarrs::array::{
    ArrayBuilder, ArraySubset, ComputeResources, DataType, ElementOwned, FillValue, Resources,
    data_type,
};
use zarrs::storage::store::MemoryStore;
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesMask, ArrayBytesTarget,
    ArrayToBytesCodecTraits, CodecOptions, CodecSpecificOptions,
};

const SHAPE: [u64; 2] = [8, 6];
const SHARD_SHAPE: [u64; 2] = [4, 6];
const SUBCHUNK_SHAPE: [u64; 2] = [2, 2];

/// Elements at `indices` of an array with shape [`SHAPE`].
fn select<T: Clone>(elements: &[T], indices: &[[u64; 2]]) -> Vec<T> {
    indices
        .iter()
        .map(|[i, j]| elements[usize::try_from(i * SHAPE[1] + j).unwrap()].clone())
        .collect()
}

/// The innermost data type of (possibly nested) optional data types, and the nesting depth.
fn optional_innermost(data_type: &DataType) -> (&DataType, usize) {
    let mut data_type = data_type;
    let mut depth = 0;
    while let Some(inner) = data_type.optional_inner() {
        data_type = inner;
        depth += 1;
    }
    (data_type, depth)
}

/// Decode fixed length (optional) `$data_type` data of `$shape` with `$decode_into` into a new target.
macro_rules! decode_into_new {
    ($data_type:expr, $shape:expr, |$target:ident| $decode_into:expr) => {{
        let (inner_data_type, depth) = optional_innermost($data_type);
        let data_type_size = inner_data_type
            .as_fixed()
            .expect("expected fixed data type")
            .size();
        let shape: Vec<u64> = $shape;
        let num_elements = usize::try_from(shape.iter().product::<u64>())?;
        let mut data = vec![0u8; num_elements * data_type_size];
        let mut masks = vec![vec![0u8; num_elements]; depth];
        {
            let subset = ArraySubset::new_with_shape(shape.clone());
            // SAFETY: the data buffer is accessed only through this view during decoding.
            let data_view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut data),
                    data_type_size,
                    &shape,
                    subset.clone(),
                )?
            };
            let mask_views = masks
                .iter_mut()
                .map(|mask| {
                    // SAFETY: masks are distinct from the data and each other.
                    unsafe {
                        ArrayBytesFixedDisjointView::new(
                            UnsafeCellSlice::new(mask),
                            1,
                            &shape,
                            subset.clone(),
                        )
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut $target = ArrayBytesTarget::from(data_view)
                .with_optional_masks(mask_views)
                .unwrap();
            $decode_into?;
        }
        let masks = masks
            .into_iter()
            .map(ArrayBytesMask::new)
            .collect::<Result<Vec<_>, _>>()?;
        ArrayBytes::new_flen(data).with_optional_masks(masks)
    }};
}

fn sharding_optional_round_trip<T: ElementOwned + Clone + PartialEq + Debug>(
    data_type: &DataType,
    elements: &[T],
) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(MemoryStore::default());
    let mut builder = ArrayBuilder::new(
        SHAPE.to_vec(),
        SHARD_SHAPE.to_vec(),
        data_type.clone(),
        FillValue::new_optional_null(),
    );
    builder.subchunk_shape(SUBCHUNK_SHAPE.to_vec());
    let array = builder.build(store, "/")?;
    array.store_array_subset(
        &array.subset_all(),
        T::to_array_bytes(data_type, elements)?,
        &Resources::default(),
    )?;

    // Retrieve the entire array (spanning multiple shards)
    assert_eq!(
        array.retrieve_array_subset::<Vec<T>>(&array.subset_all(), &Resources::default())?,
        elements
    );

    // Retrieve a subset spanning multiple shards and partial subchunks
    let subset = ArraySubset::new_with_ranges(&[3..7, 1..4]);
    let indices: Vec<[u64; 2]> = (3..7).flat_map(|i| (1..4).map(move |j| [i, j])).collect();
    assert_eq!(
        array.retrieve_array_subset::<Vec<T>>(&subset, &Resources::default())?,
        select(elements, &indices)
    );
    Ok(())
}

/// Encode a shard, then decode it entirely and partially with a generic indexer spanning multiple subchunks.
async fn sharding_optional_codec<T: ElementOwned + Clone + PartialEq + Debug>(
    data_type: DataType,
    elements: &[T],
) -> Result<(), Box<dyn std::error::Error>> {
    let shard_shape = SHARD_SHAPE.map(|size| NonZeroU64::new(size).unwrap());
    let shard_elements = &elements[..usize::try_from(SHARD_SHAPE.iter().product::<u64>())?];
    let codec = zarrs::array::codec::CodecChain::new(
        vec![],
        ShardingCodecBuilder::new(
            SUBCHUNK_SHAPE
                .map(|size| NonZeroU64::new(size).unwrap())
                .to_vec(),
            &data_type,
        )
        .build_arc(),
        vec![],
    )
    .with_context(
        data_type.clone(),
        Some(FillValue::new_optional_null()),
        &CodecSpecificOptions::default(),
    )?;
    let options = CodecOptions::default();
    let encoded = codec
        .encode(
            T::to_array_bytes(&data_type, shard_elements)?,
            &shard_shape,
            &options,
            &ComputeResources::default(),
        )?
        .into_vec();

    // Decode
    let decoded = codec.decode(
        encoded.clone().into(),
        &shard_shape,
        &options,
        &ComputeResources::default(),
    )?;
    assert_eq!(T::from_array_bytes(&data_type, decoded)?, shard_elements);

    // Partial decode with a generic indexer
    let select_indexer = |indexer: &[Vec<u64>]| {
        select(
            shard_elements,
            &indexer.iter().map(|i| [i[0], i[1]]).collect::<Vec<_>>(),
        )
    };
    let indexer = vec![vec![0, 0], vec![3, 5], vec![2, 3], vec![0, 1], vec![3, 0]];
    let expected = select_indexer(&indexer);
    // Generic indexers spanning multiple subchunks or one subchunk (missing in some tests)
    let indexers = [
        {
            let mut repeated = indexer.clone();
            repeated.push(vec![0, 0]);
            repeated
        },
        vec![vec![2, 2], vec![3, 3], vec![2, 3]],
        vec![vec![1, 1], vec![0, 0]],
    ];
    let partial_decoder: zarrs::array::SyncArrayPartialDecoder =
        Arc::new(zarrs::array::PlannedArrayPartialDecoder::prepare_sync(
            codec.clone(),
            Arc::new(encoded.clone()),
            &shard_shape,
            &options,
            &Resources::default(),
        )?);
    let decoded = partial_decoder.partial_decode(&indexer, &options, &Resources::default())?;
    assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected);

    // Partial decode with an array subset spanning multiple (partial) subchunks
    let subset = ArraySubset::new_with_ranges(&[1..4, 1..5]);
    let expected_subset = select(
        shard_elements,
        &(1..4)
            .flat_map(|i| (1..5).map(move |j| [i, j]))
            .collect::<Vec<_>>(),
    );
    let fixed = optional_innermost(&data_type).0.is_fixed();
    let decoded = partial_decoder.partial_decode(&subset, &options, &Resources::default())?;
    assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected_subset);
    if fixed {
        let decoded = decode_into_new!(&data_type, subset.shape().to_vec(), |target| {
            partial_decoder.partial_decode_into(
                &subset,
                &mut target,
                &options,
                &Resources::default(),
            )
        });
        assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected_subset);
        for indexer in &indexers {
            let decoded = decode_into_new!(&data_type, vec![indexer.len() as u64], |target| {
                partial_decoder.partial_decode_into(
                    indexer,
                    &mut target,
                    &options,
                    &Resources::default(),
                )
            });
            assert_eq!(
                T::from_array_bytes(&data_type, decoded)?,
                select_indexer(indexer)
            );
        }
    }

    #[cfg(feature = "async")]
    {
        let partial_decoder: zarrs::array::AsyncArrayPartialDecoder = Arc::new(
            zarrs::array::PlannedArrayPartialDecoder::prepare_async(
                codec.clone(),
                Arc::new(encoded),
                &shard_shape,
                &options,
                &Resources::default(),
            )
            .await?,
        );
        let decoded = partial_decoder
            .partial_decode(&indexer, &options, &Resources::default())
            .await?;
        assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected);
        let decoded = partial_decoder
            .partial_decode(&subset, &options, &Resources::default())
            .await?;
        assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected_subset);
        if fixed {
            let decoded = decode_into_new!(&data_type, subset.shape().to_vec(), |target| {
                partial_decoder
                    .partial_decode_into(&subset, &mut target, &options, &Resources::default())
                    .await
            });
            assert_eq!(T::from_array_bytes(&data_type, decoded)?, expected_subset);
            for indexer in &indexers {
                let decoded = decode_into_new!(&data_type, vec![indexer.len() as u64], |target| {
                    partial_decoder
                        .partial_decode_into(indexer, &mut target, &options, &Resources::default())
                        .await
                });
                assert_eq!(
                    T::from_array_bytes(&data_type, decoded)?,
                    select_indexer(indexer)
                );
            }
        }
    }
    Ok(())
}

async fn sharding_optional<T: ElementOwned + Clone + PartialEq + Debug>(
    data_type: DataType,
    element: impl Fn(u64) -> T,
) -> Result<(), Box<dyn std::error::Error>> {
    let elements: Vec<T> = (0..SHAPE.iter().product()).map(element).collect();
    sharding_optional_round_trip(&data_type, &elements)?;
    sharding_optional_codec(data_type, &elements).await
}

#[tokio::test]
async fn sharding_optional_uint8() -> Result<(), Box<dyn std::error::Error>> {
    sharding_optional(data_type::uint8().to_optional(), |i| {
        (i % 3 != 0).then(|| u8::try_from(i).unwrap())
    })
    .await
}

#[tokio::test]
async fn sharding_optional_optional_uint16() -> Result<(), Box<dyn std::error::Error>> {
    sharding_optional(
        data_type::uint16().to_optional().to_optional(),
        |i| match i % 3 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(u16::try_from(i).unwrap())),
        },
    )
    .await
}

#[tokio::test]
async fn sharding_optional_string() -> Result<(), Box<dyn std::error::Error>> {
    sharding_optional(data_type::string().to_optional(), |i| {
        (i % 4 != 0).then(|| format!("element {i}"))
    })
    .await
}

#[tokio::test]
async fn sharding_optional_missing_subchunks() -> Result<(), Box<dyn std::error::Error>> {
    // The subchunks of the first two rows are entirely the (null) fill value, so they are not stored
    let row = |i: u64| i / SHAPE[1];
    sharding_optional(data_type::uint8().to_optional(), |i| {
        (row(i) >= 2 && i % 3 != 0).then(|| u8::try_from(i).unwrap())
    })
    .await?;
    sharding_optional(
        data_type::uint16().to_optional().to_optional(),
        |i| match (row(i), i % 3) {
            (0 | 1, _) | (_, 0) => None,
            (_, 1) => Some(None),
            _ => Some(Some(u16::try_from(i).unwrap())),
        },
    )
    .await
}
