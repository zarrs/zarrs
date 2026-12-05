#![allow(missing_docs)]

//! Matrix test comparing partial chunk reads (`retrieve_partial_chunk`,
//! `retrieve_partial_chunk_into`, `partial_decoder`, and async equivalents)
//! against whole-chunk `retrieve_chunk` + extraction across codec chains,
//! indexers, stores, and chunk states.

use std::num::NonZeroU64;
use std::sync::Arc;
#[cfg(feature = "async")]
use zarrs_codec::AsyncArrayPartialDecoderDecodeIntoExt as _;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::{
    BytesCodec, NumcodecsPackBitsCodec, PackBitsCodec, ShardingCodecBuilder, ShardingIndexLocation,
    VlenCodec,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesMask, ArrayBytesTarget,
    ArraySubset, CodecOptions, DataType, Element, Endianness, FillValue, Indexer, Resources,
    data_type,
};
use zarrs::metadata::v3::MetadataV3;
use zarrs::storage::store::MemoryStore;
use zarrs_codec::{
    BytesToBytesCodecTraits, Codec, SyncArrayPartialDecoderDecodeIntoExt as _,
    UnboundArrayToArrayCodecTraits, UnboundArrayToBytesCodecTraits,
};
use zarrs_filesystem::FilesystemStore;
use zarrs_storage::SyncReadableWritableListableStorage;

#[cfg(feature = "crc32c")]
use zarrs::array::codec::Crc32cCodec;
#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
#[cfg(feature = "blosc")]
use zarrs::array::codec::{BloscCodec, BloscCompressor, BloscShuffleMode};

#[cfg(feature = "async")]
use zarrs::storage::AsyncReadableWritableListableStorage;
#[cfg(feature = "async")]
use zarrs::storage::storage_adapter::sync_to_async::{
    SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
};

#[cfg(feature = "async")]
struct TokioSpawnBlocking;

#[cfg(feature = "async")]
impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
    async fn spawn_blocking<F, R>(&self, func: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        tokio::task::spawn_blocking(func).await.unwrap()
    }
}

#[derive(Copy, Clone, Debug)]
enum ChunkState {
    Missing,
    Present,
    AllFill,
}

enum TestIndexer {
    Subset(ArraySubset),
    Elements(Vec<Vec<u64>>),
}

impl TestIndexer {
    fn as_indexer(&self) -> &dyn Indexer {
        match self {
            Self::Subset(s) => s,
            Self::Elements(e) => e,
        }
    }
}

struct ChainCase {
    name: &'static str,
    chunk_shape: Vec<u64>,
    data_type: DataType,
    fill_value: FillValue,
    array_to_array: Vec<Arc<dyn UnboundArrayToArrayCodecTraits>>,
    array_to_bytes: Arc<dyn UnboundArrayToBytesCodecTraits>,
    bytes_to_bytes: Vec<Arc<dyn BytesToBytesCodecTraits>>,
    present_chunk: ArrayBytes<'static>,
    all_fill_chunk: ArrayBytes<'static>,
}

fn a2a_from_metadata(json: &str) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
    let metadata: MetadataV3 = serde_json::from_str(json).expect("valid codec metadata");
    match Codec::from_metadata(&metadata).expect("known codec") {
        Codec::ArrayToArray(codec) => codec,
        _ => panic!("expected array-to-array codec"),
    }
}

fn opposite_endianness() -> Endianness {
    if cfg!(target_endian = "little") {
        Endianness::Big
    } else {
        Endianness::Little
    }
}

fn u16_present_bytes(num_elements: usize) -> ArrayBytes<'static> {
    let values: Vec<u16> = (0..num_elements)
        .map(|i| u16::try_from((i * 17 + 3) % 65535 + 1).unwrap())
        .collect();
    Element::into_array_bytes(&data_type::uint16(), values)
        .unwrap()
        .into_owned()
}

fn u16_fill_bytes(num_elements: usize) -> ArrayBytes<'static> {
    Element::into_array_bytes(&data_type::uint16(), vec![0u16; num_elements])
        .unwrap()
        .into_owned()
}

/// Build an 8x8 `uint16` chunk where the top-left 4x4 subchunk is all fill (`0`)
/// and the other subchunks contain varied non-zero values (with one inner 2x2 subchunk
/// in the bottom-right also left all-fill for nested sharding coverage).
fn sharded_u16_present_bytes() -> ArrayBytes<'static> {
    let mut values = vec![0u16; 64];
    for r in 0..8usize {
        for c in 0..8usize {
            // Leave [0..4, 0..4] all-fill and [6..8, 6..8] all-fill.
            if (r < 4 && c < 4) || (r >= 6 && c >= 6) {
                continue;
            }
            values[r * 8 + c] = u16::try_from(r * 100 + c * 7 + 1).unwrap();
        }
    }
    Element::into_array_bytes(&data_type::uint16(), values)
        .unwrap()
        .into_owned()
}

fn build_cases() -> Vec<ChainCase> {
    let mut cases = Vec::new();
    let nz = |v: u64| NonZeroU64::new(v).unwrap();

    // 1. bytes (opposite endianness)
    cases.push(ChainCase {
        name: "bytes",
        chunk_shape: vec![8, 8],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![],
        array_to_bytes: Arc::new(BytesCodec::new(Some(opposite_endianness()))),
        bytes_to_bytes: vec![],
        present_chunk: u16_present_bytes(64),
        all_fill_chunk: u16_fill_bytes(64),
    });

    // 2. bytes + crc32c
    #[cfg(feature = "crc32c")]
    cases.push(ChainCase {
        name: "bytes_crc32c",
        chunk_shape: vec![8, 8],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![Arc::new(Crc32cCodec::new())],
        present_chunk: u16_present_bytes(64),
        all_fill_chunk: u16_fill_bytes(64),
    });

    // 3. bytes + blosc
    #[cfg(feature = "blosc")]
    cases.push(ChainCase {
        name: "bytes_blosc",
        chunk_shape: vec![8, 8],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![Arc::new(
            BloscCodec::new(
                BloscCompressor::BloscLZ,
                5.try_into().unwrap(),
                None,
                BloscShuffleMode::BitShuffle,
                Some(2),
            )
            .unwrap(),
        )],
        present_chunk: u16_present_bytes(64),
        all_fill_chunk: u16_fill_bytes(64),
    });

    // 4. bytes + zstd
    #[cfg(feature = "zstd")]
    cases.push(ChainCase {
        name: "bytes_zstd",
        chunk_shape: vec![8, 8],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![Arc::new(ZstdCodec::new(1, false))],
        present_chunk: u16_present_bytes(64),
        all_fill_chunk: u16_fill_bytes(64),
    });

    // 5. transpose
    #[cfg(feature = "transpose")]
    cases.push(ChainCase {
        name: "transpose",
        chunk_shape: vec![6, 8],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![a2a_from_metadata(
            r#"{"name": "transpose", "configuration": {"order": [1, 0]}}"#,
        )],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![],
        present_chunk: u16_present_bytes(48),
        all_fill_chunk: u16_fill_bytes(48),
    });

    // 6. reshape
    cases.push(ChainCase {
        name: "reshape",
        chunk_shape: vec![4, 6],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![a2a_from_metadata(
            r#"{"name": "reshape", "configuration": {"shape": [2, 12]}}"#,
        )],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![],
        present_chunk: u16_present_bytes(24),
        all_fill_chunk: u16_fill_bytes(24),
    });

    // 7. squeeze
    cases.push(ChainCase {
        name: "squeeze",
        chunk_shape: vec![4, 1, 6],
        data_type: data_type::uint16(),
        fill_value: FillValue::from(0u16),
        array_to_array: vec![a2a_from_metadata(r#"{"name": "zarrs.squeeze"}"#)],
        array_to_bytes: Arc::new(BytesCodec::default()),
        bytes_to_bytes: vec![],
        present_chunk: u16_present_bytes(24),
        all_fill_chunk: u16_fill_bytes(24),
    });

    // 8. bitround
    #[cfg(feature = "bitround")]
    {
        let present: Vec<f32> = (0..48).map(|i| (i as f32) * 0.375 + 1.125).collect();
        let fill = vec![0.0f32; 48];
        cases.push(ChainCase {
            name: "bitround",
            chunk_shape: vec![6, 8],
            data_type: data_type::float32(),
            fill_value: FillValue::from(0.0f32),
            array_to_array: vec![a2a_from_metadata(
                r#"{"name": "bitround", "configuration": {"keepbits": 8}}"#,
            )],
            array_to_bytes: Arc::new(BytesCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&data_type::float32(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::float32(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 9. cast_value
    {
        let present: Vec<i32> = (0..48).map(|i| (i * 5) - 100).collect();
        let fill = vec![0i32; 48];
        cases.push(ChainCase {
            name: "cast_value",
            chunk_shape: vec![6, 8],
            data_type: data_type::int32(),
            fill_value: FillValue::from(0i32),
            array_to_array: vec![a2a_from_metadata(
                r#"{"name": "cast_value", "configuration": {"data_type": "int16"}}"#,
            )],
            array_to_bytes: Arc::new(BytesCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&data_type::int32(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::int32(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 10. fixedscaleoffset
    {
        let present: Vec<f32> = (0..48).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let fill = vec![0.0f32; 48];
        cases.push(ChainCase {
            name: "fixedscaleoffset",
            chunk_shape: vec![6, 8],
            data_type: data_type::float32(),
            fill_value: FillValue::from(0.0f32),
            array_to_array: vec![a2a_from_metadata(
                r#"{"name": "numcodecs.fixedscaleoffset", "configuration": {"offset": 0, "scale": 100, "dtype": "<f4", "astype": "<i2"}}"#,
            )],
            array_to_bytes: Arc::new(BytesCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&data_type::float32(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::float32(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 11. packbits (uint4)
    {
        let present: Vec<u8> = (0..48u8).map(|i| (i % 15) + 1).collect();
        let fill = vec![0u8; 48];
        cases.push(ChainCase {
            name: "packbits",
            chunk_shape: vec![6, 8],
            data_type: data_type::uint4(),
            fill_value: FillValue::from(0u8),
            array_to_array: vec![],
            array_to_bytes: Arc::new(PackBitsCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: ArrayBytes::new_flen(present),
            all_fill_chunk: ArrayBytes::new_flen(fill),
        });
    }

    // 12. numcodecs.packbits
    {
        let present: Vec<bool> = (0..48).map(|i| i % 3 == 0 || i % 7 == 1).collect();
        let fill = vec![false; 48];
        cases.push(ChainCase {
            name: "numcodecs_packbits",
            chunk_shape: vec![6, 8],
            data_type: data_type::bool(),
            fill_value: FillValue::from(false),
            array_to_array: vec![Arc::new(NumcodecsPackBitsCodec::new())],
            array_to_bytes: Arc::new(BytesCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&data_type::bool(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::bool(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 13. vlen (string)
    {
        let present: Vec<String> = (0..24)
            .map(|i| {
                if i % 5 == 0 {
                    String::new()
                } else {
                    format!("elem_{i}_{}", "x".repeat(i % 4))
                }
            })
            .collect();
        let fill = vec![String::new(); 24];
        cases.push(ChainCase {
            name: "vlen",
            chunk_shape: vec![4, 6],
            data_type: data_type::string(),
            fill_value: FillValue::from(""),
            array_to_array: vec![],
            array_to_bytes: Arc::new(VlenCodec::default()),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&data_type::string(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::string(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 14. optional (optional uint16)
    {
        let opt_dt = data_type::uint16().to_optional();
        let present: Vec<Option<u16>> = (0..48u16)
            .map(|i| if i % 4 == 0 { None } else { Some(i * 11 + 5) })
            .collect();
        let fill: Vec<Option<u16>> = vec![None; 48];
        cases.push(ChainCase {
            name: "optional",
            chunk_shape: vec![6, 8],
            data_type: opt_dt.clone(),
            fill_value: FillValue::new_optional_null(),
            array_to_array: vec![],
            array_to_bytes: zarrs::array::codec::default_array_to_bytes_codec(&opt_dt),
            bytes_to_bytes: vec![],
            present_chunk: Element::into_array_bytes(&opt_dt, present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&opt_dt, fill)
                .unwrap()
                .into_owned(),
        });
    }

    // 15-18. sharding (End/Start, with and without crc32c)
    for (loc_name, location) in [
        ("end", ShardingIndexLocation::End),
        ("start", ShardingIndexLocation::Start),
    ] {
        let mut builder = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &data_type::uint16());
        builder.index_location(location);
        builder.index_bytes_to_bytes_codecs(vec![]);
        cases.push(ChainCase {
            name: if loc_name == "end" {
                "sharding_end"
            } else {
                "sharding_start"
            },
            chunk_shape: vec![8, 8],
            data_type: data_type::uint16(),
            fill_value: FillValue::from(0u16),
            array_to_array: vec![],
            array_to_bytes: builder.build_arc(),
            bytes_to_bytes: vec![],
            present_chunk: sharded_u16_present_bytes(),
            all_fill_chunk: u16_fill_bytes(64),
        });

        #[cfg(feature = "crc32c")]
        {
            let mut builder = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &data_type::uint16());
            builder.index_location(location);
            builder.index_bytes_to_bytes_codecs(vec![Arc::new(Crc32cCodec::new())]);
            builder.bytes_to_bytes_codecs(vec![Arc::new(Crc32cCodec::new())]);
            cases.push(ChainCase {
                name: if loc_name == "end" {
                    "sharding_end_crc32c"
                } else {
                    "sharding_start_crc32c"
                },
                chunk_shape: vec![8, 8],
                data_type: data_type::uint16(),
                fill_value: FillValue::from(0u16),
                array_to_array: vec![],
                array_to_bytes: builder.build_arc(),
                bytes_to_bytes: vec![],
                present_chunk: sharded_u16_present_bytes(),
                all_fill_chunk: u16_fill_bytes(64),
            });
        }
    }

    // 19. nested sharding
    {
        #[cfg_attr(not(feature = "zstd"), allow(unused_mut))]
        let mut inner_builder = ShardingCodecBuilder::new(vec![nz(2), nz(2)], &data_type::uint16());
        #[cfg(feature = "zstd")]
        inner_builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(1, false))]);
        let mut outer_builder = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &data_type::uint16());
        outer_builder.array_to_bytes_codec(inner_builder.build_arc());
        cases.push(ChainCase {
            name: "nested_sharding",
            chunk_shape: vec![8, 8],
            data_type: data_type::uint16(),
            fill_value: FillValue::from(0u16),
            array_to_array: vec![],
            array_to_bytes: outer_builder.build_arc(),
            bytes_to_bytes: vec![],
            present_chunk: sharded_u16_present_bytes(),
            all_fill_chunk: u16_fill_bytes(64),
        });
    }

    // 20. multi-stage chain: transpose + cast_value + bytes + zstd
    #[cfg(all(feature = "transpose", feature = "zstd"))]
    {
        let present: Vec<i32> = (0..48).map(|i| (i * 7) - 90).collect();
        let fill = vec![0i32; 48];
        cases.push(ChainCase {
            name: "transpose_cast_zstd",
            chunk_shape: vec![6, 8],
            data_type: data_type::int32(),
            fill_value: FillValue::from(0i32),
            array_to_array: vec![
                a2a_from_metadata(r#"{"name": "transpose", "configuration": {"order": [1, 0]}}"#),
                a2a_from_metadata(
                    r#"{"name": "cast_value", "configuration": {"data_type": "int16"}}"#,
                ),
            ],
            array_to_bytes: Arc::new(BytesCodec::default()),
            bytes_to_bytes: vec![Arc::new(ZstdCodec::new(1, false))],
            present_chunk: Element::into_array_bytes(&data_type::int32(), present)
                .unwrap()
                .into_owned(),
            all_fill_chunk: Element::into_array_bytes(&data_type::int32(), fill)
                .unwrap()
                .into_owned(),
        });
    }

    cases
}

fn indexers_for_shape(chunk_shape: &[u64]) -> Vec<(&'static str, TestIndexer)> {
    let subset_ranges: Vec<std::ops::Range<u64>> = chunk_shape
        .iter()
        .map(|&s| if s <= 2 { 0..s } else { 1..s - 1 })
        .collect();
    let empty_ranges: Vec<std::ops::Range<u64>> = chunk_shape
        .iter()
        .enumerate()
        .map(|(i, &s)| if i == 0 { 0..0 } else { 0..s.min(2) })
        .collect();

    // Non-monotonic strided element coordinates spanning the whole chunk.
    let mut elements = Vec::new();
    match chunk_shape {
        [r, c] => {
            for i in (0..*r).rev().step_by(2) {
                for j in (0..*c).step_by(3) {
                    elements.push(vec![i, j]);
                }
            }
            elements.push(vec![r - 1, c - 1]);
            elements.push(vec![0, 0]);
        }
        [d0, d1, d2] => {
            for i in (0..*d0).rev().step_by(2) {
                for j in 0..*d1 {
                    for k in (0..*d2).step_by(2) {
                        elements.push(vec![i, j, k]);
                    }
                }
            }
            elements.push(vec![d0 - 1, d1 - 1, d2 - 1]);
        }
        _ => unreachable!("unexpected test chunk dimensionality"),
    }

    vec![
        (
            "subset",
            TestIndexer::Subset(ArraySubset::new_with_ranges(&subset_ranges)),
        ),
        ("strided_elements", TestIndexer::Elements(elements)),
        (
            "empty",
            TestIndexer::Subset(ArraySubset::new_with_ranges(&empty_ranges)),
        ),
        (
            "whole",
            TestIndexer::Subset(ArraySubset::new_with_shape(chunk_shape)),
        ),
    ]
}

fn optional_innermost(data_type: &DataType) -> (&DataType, usize) {
    let mut dt = data_type;
    let mut depth = 0;
    while let Some(inner) = dt.optional_inner() {
        dt = inner;
        depth += 1;
    }
    (dt, depth)
}

/// Compare two `ArrayBytes` semantically (ignoring underlying data bytes where an optional mask is 0).
fn assert_array_bytes_eq(
    data_type: &DataType,
    actual: &ArrayBytes<'_>,
    expected: &ArrayBytes<'_>,
    context: &str,
) {
    match (data_type, actual, expected) {
        (DataType::Optional(opt), ArrayBytes::Optional(a), ArrayBytes::Optional(e)) => {
            assert_eq!(a.mask(), e.mask(), "{context}: optional mask mismatch");
            let mask = a.mask();
            match (opt.data_type(), a.data(), e.data()) {
                (DataType::Fixed(fixed), ArrayBytes::Fixed(ab), ArrayBytes::Fixed(eb)) => {
                    let elem_size = fixed.size();
                    assert_eq!(
                        ab.len(),
                        eb.len(),
                        "{context}: optional data length mismatch"
                    );
                    for (i, &valid) in mask.iter().enumerate() {
                        if valid != 0 {
                            let range = i * elem_size..(i + 1) * elem_size;
                            assert_eq!(
                                &ab[range.clone()],
                                &eb[range],
                                "{context}: optional fixed element {i} mismatch"
                            );
                        }
                    }
                }
                _ => assert_array_bytes_eq(opt.data_type(), a.data(), e.data(), context),
            }
        }
        _ => assert_eq!(actual, expected, "{context}: array bytes mismatch"),
    }
}

struct TargetBuffers {
    data: Vec<u8>,
    masks: Vec<Vec<u8>>,
    element_size: usize,
    shape: Vec<u64>,
}

impl TargetBuffers {
    fn new(data_type: &DataType, shape: Vec<u64>) -> Option<Self> {
        let (inner, depth) = optional_innermost(data_type);
        let fixed = inner.as_fixed()?;
        let element_size = fixed.size();
        let num_elements = usize::try_from(shape.iter().product::<u64>()).unwrap();
        Some(Self {
            data: vec![0xa5; num_elements * element_size],
            masks: vec![vec![0xa5; num_elements]; depth],
            element_size,
            shape,
        })
    }

    fn as_target(&mut self) -> ArrayBytesTarget<'_> {
        let subset = ArraySubset::new_with_shape(self.shape.clone());
        // SAFETY: each view exclusively owns its buffer for the duration of this borrow.
        let data_view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut self.data),
                self.element_size,
                &self.shape,
                subset.clone(),
            )
        }
        .unwrap();
        let mask_views: Vec<_> = self
            .masks
            .iter_mut()
            .map(|mask| {
                // SAFETY: as above.
                unsafe {
                    ArrayBytesFixedDisjointView::new(
                        UnsafeCellSlice::new(mask),
                        1,
                        &self.shape,
                        subset.clone(),
                    )
                }
                .unwrap()
            })
            .collect();
        ArrayBytesTarget::from(data_view)
            .with_optional_masks(mask_views)
            .unwrap()
    }

    fn into_array_bytes(self) -> ArrayBytes<'static> {
        let masks: Vec<_> = self
            .masks
            .into_iter()
            .map(|m| ArrayBytesMask::new(m).unwrap())
            .collect();
        ArrayBytes::new_flen(self.data).with_optional_masks(masks)
    }
}

fn build_array<TStorage: ?Sized + 'static>(
    case: &ChainCase,
    storage: Arc<TStorage>,
    path: &str,
) -> Array<TStorage> {
    let mut builder = ArrayBuilder::new(
        case.chunk_shape.clone(),
        case.chunk_shape.clone(),
        case.data_type.clone(),
        case.fill_value.clone(),
    );
    builder.array_to_array_codecs(case.array_to_array.clone());
    builder.array_to_bytes_codec(case.array_to_bytes.clone());
    builder.bytes_to_bytes_codecs(case.bytes_to_bytes.clone());
    builder.build(storage, path).unwrap()
}

fn verify_sync_store(store_name: &str, storage: SyncReadableWritableListableStorage) {
    let cases = build_cases();
    let resources = Resources::default();
    let options = CodecOptions::default();

    for case in &cases {
        let chunk_indices = vec![0u64; case.chunk_shape.len()];
        let indexers = indexers_for_shape(&case.chunk_shape);

        for state in [
            ChunkState::Missing,
            ChunkState::Present,
            ChunkState::AllFill,
        ] {
            let path = format!("/{}/{state:?}", case.name);
            let array = build_array(case, storage.clone(), &path);
            match state {
                ChunkState::Missing => {}
                ChunkState::Present => {
                    array
                        .store_chunk(&chunk_indices, case.present_chunk.clone(), &resources)
                        .unwrap();
                }
                ChunkState::AllFill => {
                    let store_empty = array
                        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
                    store_empty
                        .store_chunk(&chunk_indices, case.all_fill_chunk.clone(), &resources)
                        .unwrap();
                }
            }

            let whole: ArrayBytes<'static> =
                array.retrieve_chunk(&chunk_indices, &resources).unwrap();
            let decoder = array.partial_decoder(&chunk_indices, &resources).unwrap();

            for (idx_name, test_indexer) in &indexers {
                let indexer = test_indexer.as_indexer();
                let ctx = format!("sync/{store_name}/{}/{state:?}/{idx_name}", case.name);
                let expected = whole
                    .extract_array_subset(indexer, &case.chunk_shape, &case.data_type)
                    .unwrap()
                    .into_owned();

                // 1. retrieve_partial_chunk
                let got: ArrayBytes<'static> = array
                    .retrieve_partial_chunk(&chunk_indices, indexer, &resources)
                    .unwrap();
                assert_array_bytes_eq(
                    &case.data_type,
                    &got,
                    &expected,
                    &format!("{ctx} (retrieve_partial_chunk)"),
                );

                // 2. retrieve_partial_chunk_into
                if let Some(mut bufs) = TargetBuffers::new(&case.data_type, indexer.output_shape())
                {
                    let mut target = bufs.as_target();
                    array
                        .retrieve_partial_chunk_into(
                            &chunk_indices,
                            indexer,
                            &mut target,
                            &resources,
                        )
                        .unwrap();
                    let got = bufs.into_array_bytes();
                    assert_array_bytes_eq(
                        &case.data_type,
                        &got,
                        &expected,
                        &format!("{ctx} (retrieve_partial_chunk_into)"),
                    );
                }

                // 3. partial_decoder::partial_decode (reused across all indexers)
                let got = decoder
                    .partial_decode(indexer, &options, &resources)
                    .unwrap();
                assert_array_bytes_eq(
                    &case.data_type,
                    &got,
                    &expected,
                    &format!("{ctx} (partial_decoder::partial_decode)"),
                );

                // 4. partial_decoder::partial_decode_into (reused across all indexers)
                if let Some(mut bufs) = TargetBuffers::new(&case.data_type, indexer.output_shape())
                {
                    let mut target = bufs.as_target();
                    decoder
                        .partial_decode_into(indexer, &mut target, &options, &resources)
                        .unwrap();
                    let got = bufs.into_array_bytes();
                    assert_array_bytes_eq(
                        &case.data_type,
                        &got,
                        &expected,
                        &format!("{ctx} (partial_decoder::partial_decode_into)"),
                    );
                }
            }
        }
    }
}

#[cfg(feature = "async")]
async fn verify_async_store(store_name: &str, storage: AsyncReadableWritableListableStorage) {
    let cases = build_cases();
    let resources = Resources::default();
    let options = CodecOptions::default();

    for case in &cases {
        let chunk_indices = vec![0u64; case.chunk_shape.len()];
        let indexers = indexers_for_shape(&case.chunk_shape);

        for state in [
            ChunkState::Missing,
            ChunkState::Present,
            ChunkState::AllFill,
        ] {
            let path = format!("/{}/{state:?}", case.name);
            let array = build_array(case, storage.clone(), &path);
            match state {
                ChunkState::Missing => {}
                ChunkState::Present => {
                    array
                        .async_store_chunk(&chunk_indices, case.present_chunk.clone(), &resources)
                        .await
                        .unwrap();
                }
                ChunkState::AllFill => {
                    let store_empty = array
                        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
                    store_empty
                        .async_store_chunk(&chunk_indices, case.all_fill_chunk.clone(), &resources)
                        .await
                        .unwrap();
                }
            }

            let whole: ArrayBytes<'static> = array
                .async_retrieve_chunk(&chunk_indices, &resources)
                .await
                .unwrap();
            let decoder = array
                .async_partial_decoder(&chunk_indices, &resources)
                .await
                .unwrap();

            for (idx_name, test_indexer) in &indexers {
                let indexer = test_indexer.as_indexer();
                let ctx = format!("async/{store_name}/{}/{state:?}/{idx_name}", case.name);
                let expected = whole
                    .extract_array_subset(indexer, &case.chunk_shape, &case.data_type)
                    .unwrap()
                    .into_owned();

                // 1. async_retrieve_partial_chunk
                let got: ArrayBytes<'static> = array
                    .async_retrieve_partial_chunk(&chunk_indices, indexer, &resources)
                    .await
                    .unwrap();
                assert_array_bytes_eq(
                    &case.data_type,
                    &got,
                    &expected,
                    &format!("{ctx} (async_retrieve_partial_chunk)"),
                );

                // 2. async_retrieve_partial_chunk_into
                if let Some(mut bufs) = TargetBuffers::new(&case.data_type, indexer.output_shape())
                {
                    let mut target = bufs.as_target();
                    array
                        .async_retrieve_partial_chunk_into(
                            &chunk_indices,
                            indexer,
                            &mut target,
                            &resources,
                        )
                        .await
                        .unwrap();
                    let got = bufs.into_array_bytes();
                    assert_array_bytes_eq(
                        &case.data_type,
                        &got,
                        &expected,
                        &format!("{ctx} (async_retrieve_partial_chunk_into)"),
                    );
                }

                // 3. async_partial_decoder::partial_decode
                let got = decoder
                    .partial_decode(indexer, &options, &resources)
                    .await
                    .unwrap();
                assert_array_bytes_eq(
                    &case.data_type,
                    &got,
                    &expected,
                    &format!("{ctx} (async_partial_decoder::partial_decode)"),
                );

                // 4. async_partial_decoder::partial_decode_into
                if let Some(mut bufs) = TargetBuffers::new(&case.data_type, indexer.output_shape())
                {
                    let mut target = bufs.as_target();
                    decoder
                        .partial_decode_into(indexer, &mut target, &options, &resources)
                        .await
                        .unwrap();
                    let got = bufs.into_array_bytes();
                    assert_array_bytes_eq(
                        &case.data_type,
                        &got,
                        &expected,
                        &format!("{ctx} (async_partial_decoder::partial_decode_into)"),
                    );
                }
            }
        }
    }
}

#[test]
fn partial_read_matrix_sync_memory() {
    let store: SyncReadableWritableListableStorage = Arc::new(MemoryStore::new());
    verify_sync_store("memory", store);
}

#[test]
fn partial_read_matrix_sync_filesystem() {
    let dir = tempfile::TempDir::new().unwrap();
    let store: SyncReadableWritableListableStorage =
        Arc::new(FilesystemStore::new(dir.path()).unwrap());
    verify_sync_store("filesystem", store);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn partial_read_matrix_async_memory() {
    let store: AsyncReadableWritableListableStorage = Arc::new(MemoryStore::new());
    verify_async_store("memory", store).await;
}

#[cfg(feature = "async")]
#[tokio::test]
async fn partial_read_matrix_async_filesystem() {
    let dir = tempfile::TempDir::new().unwrap();
    let fs = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let store: AsyncReadableWritableListableStorage =
        Arc::new(SyncToAsyncStorageAdapter::new(fs, TokioSpawnBlocking));
    verify_async_store("filesystem", store).await;
}
