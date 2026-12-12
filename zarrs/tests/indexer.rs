//! Tests for generic indexers.
#![cfg(feature = "async")]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};
use zarrs::array::{ComputeResources, Resources};

use itertools::Itertools;
use zarrs::array::codec::{
    BytesCodec, ShardingCodecBuilder, SqueezeCodec, SyncBytesPartialEncoderTraits, VlenCodec,
};
#[cfg(feature = "transpose")]
use zarrs::array::codec::{TransposeCodec, TransposeOrder};
use zarrs::array::{
    ArraySubset, ChunkShape, ChunkShapeTraits, CodecChain, DataType, ElementOwned, Indexer,
    IndexerError, data_type,
};
use zarrs_codec::{
    ArrayToBytesCodecTraits, CodecOptions, CodecSpecificOptions, UnboundArrayToBytesCodecTraits,
};
use zarrs_data_type::FillValue;

fn indexer_basic<T: Indexer>(
    indexer: T,
    dimensionality: usize,
    output_shape: &[u64],
    indices: &[Vec<u64>],
    linearised_indices: &[u64],
    contiguous_indices: &[(u64, u64)],
) {
    assert_eq!(indexer.dimensionality(), dimensionality);
    assert_eq!(indexer.len(), indices.len() as u64);
    assert_eq!(indexer.is_empty(), indices.is_empty());
    assert_eq!(indexer.output_shape(), output_shape);
    assert_eq!(
        indexer
            .iter_contiguous_linearised_indices(&[4, 4])
            .unwrap()
            .collect_vec(),
        contiguous_indices
    );
    assert_eq!(
        indexer
            .iter_indices()
            .map(|indices| indices.to_vec())
            .collect_vec(),
        indices
    );
    assert_eq!(
        indexer
            .iter_linearised_indices(&[4, 4])
            .unwrap()
            .collect_vec(),
        linearised_indices
    );
    assert!(matches!(
        indexer.iter_linearised_indices(&[4, 4, 4]),
        Err(IndexerError::IncompatibleDimensionality(_))
    )); // incompatible dimensionality
    assert!(matches!(
        indexer.iter_contiguous_linearised_indices(&[4, 4, 4]),
        Err(IndexerError::IncompatibleDimensionality(_))
    )); // incompatible dimensionality
    assert!(matches!(
        indexer.iter_linearised_indices(&[3, 3]),
        Err(IndexerError::OutOfBounds(_, _))
    )); // OOB
    assert!(matches!(
        indexer.iter_contiguous_linearised_indices(&[3, 3]),
        Err(IndexerError::OutOfBounds(_, _))
    )); // OOB
}

#[test]
fn indexer_indices_list() {
    let indexer = [vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]];
    indexer_basic(
        indexer,
        2,
        &[4],
        &[vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]],
        &[0, 1, 3, 5],
        &[(0, 1), (1, 1), (3, 1), (5, 1)], // TODO: Fusion of contiguous indices
    );
}

#[test]
fn indexer_indices_vec() {
    let indexer = vec![vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]];
    indexer_basic(
        indexer,
        2,
        &[4],
        &[vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]],
        &[0, 1, 3, 5],
        &[(0, 1), (1, 1), (3, 1), (5, 1)], // TODO: Fusion of contiguous indices
    );
}

#[test]
fn indexer_indices_slice() {
    let indexer = vec![vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]];
    indexer_basic(
        &indexer,
        2,
        &[4],
        &[vec![0, 0], vec![0, 1], vec![0, 3], vec![1, 1]],
        &[0, 1, 3, 5],
        &[(0, 1), (1, 1), (3, 1), (5, 1)], // TODO: Fusion of contiguous indices
    );
}

#[test]
fn indexer_array_subset1() {
    let indexer = ArraySubset::new_with_ranges(&[1..4, 2..4]);
    indexer_basic(
        indexer,
        2,
        &[3, 2],
        &[
            vec![1, 2],
            vec![1, 3],
            vec![2, 2],
            vec![2, 3],
            vec![3, 2],
            vec![3, 3],
        ],
        &[6, 7, 10, 11, 14, 15],
        &[(6, 2), (10, 2), (14, 2)],
    );
}

#[test]
fn indexer_array_subset1_ref() {
    let indexer = ArraySubset::new_with_ranges(&[1..4, 2..4]);
    indexer_basic(
        &indexer,
        2,
        &[3, 2],
        &[
            vec![1, 2],
            vec![1, 3],
            vec![2, 2],
            vec![2, 3],
            vec![3, 2],
            vec![3, 3],
        ],
        &[6, 7, 10, 11, 14, 15],
        &[(6, 2), (10, 2), (14, 2)],
    );
}

#[test]
fn indexer_array_subset2() {
    let indexer = ArraySubset::new_with_ranges(&[0..1, 0..4]);
    indexer_basic(
        &indexer,
        2,
        &[1, 4],
        &[vec![0, 0], vec![0, 1], vec![0, 2], vec![0, 3]],
        &[0, 1, 2, 3],
        &[(0, 4)],
    );
}

#[test]
fn indexer_array_subsets_list() {
    let indexer = [
        ArraySubset::new_with_ranges(&[1..4, 2..4]),
        ArraySubset::new_with_ranges(&[0..1, 0..4]),
    ];
    indexer_basic(
        indexer,
        2,
        &[10],
        &[
            vec![1, 2],
            vec![1, 3],
            vec![2, 2],
            vec![2, 3],
            vec![3, 2],
            vec![3, 3],
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![0, 3],
        ],
        &[6, 7, 10, 11, 14, 15, 0, 1, 2, 3],
        &[(6, 2), (10, 2), (14, 2), (0, 4)],
    );
}

#[test]
fn indexer_array_subsets_slice() {
    let indexer = [
        ArraySubset::new_with_ranges(&[1..4, 2..4]),
        ArraySubset::new_with_ranges(&[0..1, 0..4]),
    ];
    indexer_basic(
        &indexer,
        2,
        &[10],
        &[
            vec![1, 2],
            vec![1, 3],
            vec![2, 2],
            vec![2, 3],
            vec![3, 2],
            vec![3, 3],
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![0, 3],
        ],
        &[6, 7, 10, 11, 14, 15, 0, 1, 2, 3],
        &[(6, 2), (10, 2), (14, 2), (0, 4)],
    );
}

#[test]
fn indexer_array_subsets_vec() {
    let indexer = vec![
        ArraySubset::new_with_ranges(&[1..4, 2..4]),
        ArraySubset::new_with_ranges(&[0..1, 0..4]),
    ];
    indexer_basic(
        indexer,
        2,
        &[10],
        &[
            vec![1, 2],
            vec![1, 3],
            vec![2, 2],
            vec![2, 3],
            vec![3, 2],
            vec![3, 3],
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![0, 3],
        ],
        &[6, 7, 10, 11, 14, 15, 0, 1, 2, 3],
        &[(6, 2), (10, 2), (14, 2), (0, 4)],
    );
}

#[async_generic::async_generic]
fn indexer_partial_decode_impl<T: ElementOwned>(
    codec: &Arc<dyn UnboundArrayToBytesCodecTraits>,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    data_type: &DataType,
    bytes: &[T],
) -> Vec<T> {
    let fill_value = FillValue::from(0u32);
    let bound_codec = zarrs::array::codec::CodecChain::new(vec![], codec.clone(), vec![])
        .with_context(
            data_type.clone(),
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let encoded_chunk = Arc::new(
        bound_codec
            .encode(
                T::to_array_bytes(data_type, bytes).unwrap(),
                shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap()
            .into_vec(),
    );

    let partial_decoder = if _async {
        Arc::new(
            zarrs::array::PlannedArrayPartialDecoder::prepare_async(
                bound_codec.clone(),
                encoded_chunk.clone(),
                shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap(),
        ) as zarrs::array::AsyncArrayPartialDecoder
    } else {
        Arc::new(
            zarrs::array::PlannedArrayPartialDecoder::prepare_sync(
                bound_codec.clone(),
                encoded_chunk,
                shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap(),
        ) as zarrs::array::SyncArrayPartialDecoder
    };

    T::from_array_bytes(
        data_type,
        if _async {
            partial_decoder
                .partial_decode(indexer, &CodecOptions::default(), &Resources::default())
                .await
        } else {
            partial_decoder.partial_decode(indexer, &CodecOptions::default(), &Resources::default())
        }
        .unwrap(),
    )
    .unwrap()
}

// #[async_generic::async_generic]
fn indexer_partial_encode_impl<T: ElementOwned>(
    codec: &Arc<dyn UnboundArrayToBytesCodecTraits>,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    elements_partial_encode: &[T],
    data_type: &DataType,
    bytes: &[T],
) -> Vec<T> {
    let fill_value = FillValue::from(0u32);
    let bound_codec = zarrs::array::codec::CodecChain::new(vec![], codec.clone(), vec![])
        .with_context(
            data_type.clone(),
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let encoded_chunk = Arc::new(
        bound_codec
            .encode(
                T::to_array_bytes(data_type, bytes).unwrap(),
                shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap()
            .into_vec(),
    );

    // TODO: Async partial encoder
    let output = Arc::new(Mutex::new(Some(encoded_chunk.to_vec())));
    let partial_encoder = zarrs::array::SyncPlannedArrayPartialEncoder::new(
        bound_codec.clone(),
        output.clone(),
        shape,
    );
    use zarrs::array::{
        SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits, SyncBytesPartialDecoderTraits,
    };
    assert_eq!(
        partial_encoder.supports_partial_encode(),
        bound_codec.supports_partial_encode() && output.supports_partial_encode()
    );
    assert_eq!(
        partial_encoder.supports_partial_decode(),
        bound_codec.supports_partial_decode() && output.supports_partial_decode()
    );

    partial_encoder
        .partial_encode(
            indexer,
            &T::to_array_bytes(data_type, elements_partial_encode).unwrap(),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();

    let output = output.lock().unwrap().clone().unwrap();
    T::from_array_bytes(
        data_type,
        bound_codec
            .decode(
                output.into(),
                shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap(),
    )
    .unwrap()
}

#[tokio::test]
async fn async_indexer_array_subsets_fixed() {
    let shape: ChunkShape = vec![
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(4).unwrap(),
        NonZeroU64::new(4).unwrap(),
    ];
    let indexer = [
        ArraySubset::new_with_ranges(&[0..1, 1..4, 2..4]),
        ArraySubset::new_with_ranges(&[0..1, 0..1, 0..4]),
    ];
    let elements: Vec<f32> = (0..shape.num_elements_usize())
        .map(|i| i as f32)
        .collect_vec();
    let expected = vec![6.0, 7.0, 10.0, 11.0, 14.0, 15.0, 0.0, 1.0, 2.0, 3.0];

    let elements_partial_encode = vec![
        60.0, 70.0, 100.0, 110.0, 140.0, 150.0, 0.0, 10.0, 20.0, 30.0,
    ];
    let expected_partial_encode = vec![
        0.0, 10.0, 20.0, 30.0, //
        4.0, 5.0, 60.0, 70.0, //
        8.0, 9.0, 100.0, 110.0, //
        12.0, 13.0, 140.0, 150.0, //
    ];

    let codecs: Vec<(Arc<dyn UnboundArrayToBytesCodecTraits>, bool)> = vec![
        (Arc::new(BytesCodec::little()), true),
        (
            Arc::new(CodecChain::new(
                vec![
                    Arc::new(SqueezeCodec::new()),
                    #[cfg(feature = "transpose")]
                    Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap())),
                ],
                Arc::new(BytesCodec::little()),
                vec![],
            )),
            true,
        ),
        (
            Arc::new(CodecChain::new(
                vec![
                    Arc::new(SqueezeCodec::new()),
                    #[cfg(feature = "transpose")]
                    Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap())),
                ],
                ShardingCodecBuilder::new(
                    vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(2).unwrap()],
                    &data_type::float32(),
                )
                .build_arc(),
                vec![],
            )),
            false, // FIXME: Add generic indexing support to sharding indexed partial encoder
        ),
    ];

    for (codec, test_partial_encoding) in codecs {
        assert_eq!(
            indexer_partial_decode_impl(&codec, &shape, &indexer, &data_type::float32(), &elements),
            expected
        );
        #[cfg(feature = "async")]
        assert_eq!(
            indexer_partial_decode_impl_async(
                &codec,
                &shape,
                &indexer,
                &data_type::float32(),
                &elements
            )
            .await,
            expected
        );
        if test_partial_encoding {
            assert_eq!(
                indexer_partial_encode_impl(
                    &codec,
                    &shape,
                    &indexer,
                    &elements_partial_encode,
                    &data_type::float32(),
                    &elements,
                ),
                expected_partial_encode
            );
        }
    }
}

#[cfg(feature = "async")]
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn async_indexer_array_subsets_variable() {
    let shape: ChunkShape = vec![
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(4).unwrap(),
        NonZeroU64::new(4).unwrap(),
    ];
    let indexer = [
        ArraySubset::new_with_ranges(&[0..1, 1..4, 2..4]),
        ArraySubset::new_with_ranges(&[0..1, 0..1, 0..4]),
    ];
    let elements: Vec<String> = (0usize..shape.num_elements_usize())
        .map(|i| {
            std::iter::repeat_n(char::from_digit((i + 10) as u32, 26).unwrap(), i + 1)
                .collect::<String>()
        })
        .collect_vec();
    println!("{elements:#?}");
    // let expected = vec![6.0, 7.0, 10.0, 11.0, 14.0, 15.0, 0.0, 1.0, 2.0, 3.0];
    let expected = vec![
        "ggggggg",
        "hhhhhhhh",
        "kkkkkkkkkkk",
        "llllllllllll",
        "ooooooooooooooo",
        "pppppppppppppppp",
        "a",
        "bb",
        "ccc",
        "dddd",
    ];

    let elements_partial_encode = [
        "60.0", "70.0", "100.0", "110.0", "140.0", "150.0", "0.0", "10.0", "20.0", "30.0",
    ]
    .into_iter()
    .map(std::string::ToString::to_string)
    .collect::<Vec<_>>();
    let expected_partial_encode = vec![
        "0.0",
        "10.0",
        "20.0",
        "30.0", //
        "eeeee",
        "ffffff",
        "60.0",
        "70.0", //
        "iiiiiiiii",
        "jjjjjjjjjj",
        "100.0",
        "110.0", //
        "mmmmmmmmmmmmm",
        "nnnnnnnnnnnnnn",
        "140.0",
        "150.0", //
    ];
    let codecs: Vec<(Arc<dyn UnboundArrayToBytesCodecTraits>, bool)> = vec![
        (Arc::new(VlenCodec::default()), true),
        (
            Arc::new(CodecChain::new(
                vec![
                    Arc::new(SqueezeCodec::new()),
                    #[cfg(feature = "transpose")]
                    Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap())),
                ],
                Arc::new(VlenCodec::default()),
                vec![],
            )),
            true,
        ),
        (
            Arc::new(CodecChain::new(
                vec![
                    Arc::new(SqueezeCodec::new()),
                    #[cfg(feature = "transpose")]
                    Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap())),
                ],
                ShardingCodecBuilder::new(
                    vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(2).unwrap()],
                    &data_type::string(),
                )
                .array_to_bytes_codec(Arc::new(VlenCodec::default()))
                .build_arc(),
                vec![],
            )),
            false, // FIXME: Add generic indexing support to sharding indexed partial encoder
        ),
    ];

    for (codec, test_partial_encoding) in codecs {
        assert_eq!(
            indexer_partial_decode_impl(&codec, &shape, &indexer, &data_type::string(), &elements),
            expected
        );
        assert_eq!(
            indexer_partial_decode_impl_async(
                &codec,
                &shape,
                &indexer,
                &data_type::string(),
                &elements
            )
            .await,
            expected,
        );
        if test_partial_encoding {
            assert_eq!(
                indexer_partial_encode_impl(
                    &codec,
                    &shape,
                    &indexer,
                    &elements_partial_encode,
                    &data_type::string(),
                    &elements
                ),
                expected_partial_encode
            );
        }
    }
}

#[test]
fn inverted_byte_range_indexer_returns_error() {
    use std::ops::Range;
    use zarrs::array::{ArrayBuilder, ArrayBytes};
    use zarrs_chunk_grid::{IndexerError, IndexerIterator};
    use zarrs_storage::store::MemoryStore;

    struct InvertedRangeIndexer;

    impl Indexer for InvertedRangeIndexer {
        fn dimensionality(&self) -> usize {
            1
        }

        fn output_shape(&self) -> Vec<u64> {
            vec![1]
        }

        fn len(&self) -> u64 {
            1
        }

        fn validate(&self, _array_shape: &[u64]) -> Result<(), IndexerError> {
            Ok(())
        }

        fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = zarrs::array::ArrayIndices>> {
            Box::new(std::iter::once(zarrs::array::ArrayIndices::from(
                [0u64].as_slice(),
            )))
        }

        fn iter_linearised_indices(
            &self,
            _array_shape: &[u64],
        ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
            Ok(Box::new(std::iter::once(0)))
        }

        fn iter_contiguous_linearised_indices(
            &self,
            _array_shape: &[u64],
        ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
            Ok(Box::new(std::iter::once((0, 1))))
        }

        fn iter_contiguous_byte_ranges(
            &self,
            _array_shape: &[u64],
            _element_size: usize,
        ) -> Result<Box<dyn IndexerIterator<Item = Range<u64>>>, IndexerError> {
            Ok(Box::new(std::iter::once(Range { start: 8, end: 4 })))
        }
    }

    let resources = Resources::default();
    let options = CodecOptions::default();

    // BytesCodec partial encode on an existing chunk must return Err rather than panicking.
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::uint32(), 0u32)
        .build(store, "/bytes")
        .unwrap();
    array
        .store_chunk(&[0], vec![1u32, 2, 3, 4], &resources)
        .unwrap();
    let encoder = array.partial_encoder(&[0], &resources).unwrap();
    assert!(
        encoder
            .partial_encode(
                &InvertedRangeIndexer,
                &ArrayBytes::from(9u32.to_ne_bytes().as_slice()),
                &options,
                &resources,
            )
            .is_err()
    );

    // PackBitsCodec partial decode must return Err rather than panicking.
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![8], vec![8], data_type::bool(), FillValue::from(false))
        .array_to_bytes_codec(Arc::new(zarrs::array::codec::PackBitsCodec::default()))
        .build(store, "/packbits")
        .unwrap();
    array.store_chunk(&[0], vec![true; 8], &resources).unwrap();
    let decoder = array.partial_decoder(&[0], &resources).unwrap();
    assert!(
        decoder
            .partial_decode(&InvertedRangeIndexer, &options, &resources)
            .is_err()
    );
}
