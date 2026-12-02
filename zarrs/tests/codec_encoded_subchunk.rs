#![allow(missing_docs)]
#![cfg(all(feature = "transpose", feature = "crc32c", feature = "gzip"))]

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::array_to_array::cast_value::CastValueCodecConfiguration;
use zarrs::array::codec::array_to_array::fixedscaleoffset::FixedScaleOffsetCodecConfiguration;
use zarrs::array::codec::array_to_array::reshape::ReshapeShape;
use zarrs::array::codec::array_to_bytes::sharding::{ShardingCodecBuilder, ShardingIndexLocation};
use zarrs::array::codec::driver::{drive, drive_write};
use zarrs::array::codec::{
    CastValueCodec, CodecChain, Crc32cCodec, FixedScaleOffsetCodec, GzipCodec,
    NumcodecsPackBitsCodec, ReshapeCodec, SqueezeCodec, TransposeCodec, TransposeOrder,
};
use zarrs::array::{
    ArrayBuilder, ArrayBytes, ArraySubset, ArrayToBytesCodecSubchunkingTraits,
    ArrayToBytesCodecTraits, CodecError, CodecOptions, CodecSpecificOptions, ComputeResources,
    CowBytes, EncodedSubchunk, FillValue, Resources, data_type,
};
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{StoreKey, SyncReadableStorageTraits};
use zarrs_codec::plan::{ByteSource, PartialWriteMode, TaskValue, plan_retrieve_encoded_subchunk};

fn nz(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).unwrap()
}

#[test]
fn codec_chain_rejects_non_invertible_and_non_rectangular_encoded_subchunk_mappings() {
    let options = CodecOptions::default();

    // Non-invertible (no element mapping): numcodecs.packbits in front of sharding.
    let packbits = Arc::new(NumcodecsPackBitsCodec::new());
    let sharding = ShardingCodecBuilder::new(vec![nz(1)], &data_type::uint8()).build_arc();
    let chain = CodecChain::new(vec![packbits], sharding, vec![])
        .with_context(
            data_type::bool(),
            Some(FillValue::from(false)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let shape = [nz(4), nz(3)];
    assert!(matches!(
        chain
            .clone()
            .plan_locate_subchunk(ByteSource::external(), &shape, 0, &[0, 0], &options),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
    assert!(matches!(
        chain.plan_store_encoded_subchunk(
            ByteSource::external(),
            &shape,
            0,
            &[0, 0],
            None,
            PartialWriteMode::PartialAllowed,
            &options,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));

    // Non-rectangular reshape: [2, 6] reshaped to [3, 4] with [3, 1] column subchunks.
    let reshape = Arc::new(ReshapeCodec::new(
        ReshapeShape::new([nz(3).into(), nz(4).into()]).unwrap(),
    ));
    let sharding = ShardingCodecBuilder::new(vec![nz(3), nz(1)], &data_type::uint16()).build_arc();
    let chain = CodecChain::new(vec![reshape], sharding, vec![])
        .with_context(
            data_type::uint16(),
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let shape = [nz(2), nz(6)];
    assert!(matches!(
        chain
            .clone()
            .plan_locate_subchunk(ByteSource::external(), &shape, 0, &[0, 0], &options),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
    assert!(matches!(
        chain.plan_store_encoded_subchunk(
            ByteSource::external(),
            &shape,
            0,
            &[0, 0],
            None,
            PartialWriteMode::PartialAllowed,
            &options,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
}

#[test]
fn codec_plan_locate_retrieve_and_store_encoded_subchunk_roundtrip() {
    let options = CodecOptions::default();
    let resources = Resources::default();
    let dt = data_type::uint16();

    for location in [ShardingIndexLocation::Start, ShardingIndexLocation::End] {
        for with_b2b in [None, Some("crc32c"), Some("gzip")] {
            let inner = ShardingCodecBuilder::new(vec![nz(2), nz(2)], &dt)
                .index_location(location)
                .build_arc();
            let mut outer = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &dt);
            outer.index_location(location).array_to_bytes_codec(inner);
            let b2b: Vec<Arc<dyn zarrs_codec::BytesToBytesCodecTraits>> = match with_b2b {
                None => vec![],
                Some("crc32c") => vec![Arc::new(Crc32cCodec::new())],
                Some("gzip") => vec![Arc::new(GzipCodec::new(5).unwrap())],
                _ => unreachable!(),
            };
            let chain = CodecChain::new(
                vec![Arc::new(TransposeCodec::new(
                    TransposeOrder::new(&[1, 0]).unwrap(),
                ))],
                outer.build_arc(),
                b2b,
            )
            .with_context(
                dt.clone(),
                Some(FillValue::from(0u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

            let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
                MemoryStore::default(),
            )));
            let key = StoreKey::new("chunk").unwrap();
            let handle = (store.clone(), key.clone());
            let shape = [nz(8), nz(8)];

            // Missing chunk -> None on retrieve, no-op on erase
            let task = plan_retrieve_encoded_subchunk(
                chain.clone(),
                ByteSource::external(),
                &shape,
                1,
                &[5, 3],
                &options,
            )
            .unwrap();
            let TaskValue::EncodedSubchunk(None) =
                drive(task, &handle, &options, &resources).unwrap()
            else {
                panic!("expected missing subchunk");
            };
            let erase_task = chain
                .clone()
                .plan_store_encoded_subchunk(
                    ByteSource::external(),
                    &shape,
                    1,
                    &[5, 3],
                    None,
                    PartialWriteMode::PartialAllowed,
                    &options,
                )
                .unwrap();
            drive_write(erase_task, &handle, &options, &resources).unwrap();
            assert!(store.get(&key).unwrap().is_none());

            // Encode one level-1 subchunk and store it verbatim into an empty shard
            let subchunk_codec = chain.subchunk_codec_at_level(1).unwrap();
            let sub_data: Vec<u16> = vec![10, 20, 30, 40];
            let encoded_bytes = subchunk_codec
                .encode(
                    ArrayBytes::new_flen(bytemuck::cast_slice(&sub_data).to_vec()),
                    &[nz(2), nz(2)],
                    &options,
                    &ComputeResources::default(),
                )
                .unwrap();

            for mode in [PartialWriteMode::PartialAllowed, PartialWriteMode::FullOnly] {
                let store_task = chain
                    .clone()
                    .plan_store_encoded_subchunk(
                        ByteSource::external(),
                        &shape,
                        1,
                        &[5, 3],
                        Some(encoded_bytes.clone()),
                        mode,
                        &options,
                    )
                    .unwrap();
                drive_write(store_task, &handle, &options, &resources).unwrap();

                // Trailing index partial writes should not issue size queries when store reports size.
                store.reset();
                let retrieve_task = plan_retrieve_encoded_subchunk(
                    chain.clone(),
                    ByteSource::external(),
                    &shape,
                    1,
                    &[5, 3],
                    &options,
                )
                .unwrap();
                let TaskValue::EncodedSubchunk(Some(retrieved)) =
                    drive(retrieve_task, &handle, &options, &resources).unwrap()
                else {
                    panic!("expected stored subchunk");
                };
                assert_eq!(retrieved.bytes().as_ref(), encoded_bytes.as_slice());
                assert_eq!(retrieved.shape(), &[nz(2), nz(2)]);

                // Erase it and verify the shard is erased cleanly.
                let erase_task = chain
                    .clone()
                    .plan_store_encoded_subchunk(
                        ByteSource::external(),
                        &shape,
                        1,
                        &[5, 3],
                        None,
                        mode,
                        &options,
                    )
                    .unwrap();
                drive_write(erase_task, &handle, &options, &resources).unwrap();
                assert!(store.get(&key).unwrap().is_none());
            }
        }
    }
}

#[test]
fn codec_plan_encoded_subchunk_through_squeeze_and_reshape() {
    let options = CodecOptions::default();
    let resources = Resources::default();
    let dt = data_type::uint16();

    // Squeeze [1, 4] -> [4] with subchunks [2]
    let squeeze_chain = CodecChain::new(
        vec![Arc::new(SqueezeCodec::new())],
        ShardingCodecBuilder::new(vec![nz(2)], &dt).build_arc(),
        vec![],
    )
    .with_context(
        dt.clone(),
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();
    let store = Arc::new(MemoryStore::default());
    let key = StoreKey::new("squeeze").unwrap();
    let handle = (store.clone(), key.clone());
    let encoded = CowBytes::from(bytemuck::cast_slice::<u16, u8>(&[7, 8]).to_vec());
    let write = squeeze_chain
        .clone()
        .plan_store_encoded_subchunk(
            ByteSource::external(),
            &[nz(1), nz(4)],
            0,
            &[0, 2],
            Some(encoded.clone()),
            PartialWriteMode::PartialAllowed,
            &options,
        )
        .unwrap();
    drive_write(write, &handle, &options, &resources).unwrap();
    let read = plan_retrieve_encoded_subchunk(
        squeeze_chain.clone(),
        ByteSource::external(),
        &[nz(1), nz(4)],
        0,
        &[0, 2],
        &options,
    )
    .unwrap();
    let TaskValue::EncodedSubchunk(Some(got)) = drive(read, &handle, &options, &resources).unwrap()
    else {
        panic!("expected subchunk");
    };
    assert_eq!(got.bytes().as_ref(), encoded.as_slice());
    assert_eq!(got.shape(), &[nz(2)]);

    // Valid rectangular reshape: [2, 6] -> [12] with subchunks [3]
    let reshape_chain = CodecChain::new(
        vec![Arc::new(ReshapeCodec::new(
            ReshapeShape::new([nz(12).into()]).unwrap(),
        ))],
        ShardingCodecBuilder::new(vec![nz(3)], &dt).build_arc(),
        vec![],
    )
    .with_context(
        dt,
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();
    let key = StoreKey::new("reshape").unwrap();
    let handle = (store, key);
    let encoded = CowBytes::from(bytemuck::cast_slice::<u16, u8>(&[1, 2, 3]).to_vec());
    let write = reshape_chain
        .clone()
        .plan_store_encoded_subchunk(
            ByteSource::external(),
            &[nz(2), nz(6)],
            0,
            &[1, 3],
            Some(encoded.clone()),
            PartialWriteMode::PartialAllowed,
            &options,
        )
        .unwrap();
    drive_write(write, &handle, &options, &resources).unwrap();
    let read = plan_retrieve_encoded_subchunk(
        reshape_chain,
        ByteSource::external(),
        &[nz(2), nz(6)],
        0,
        &[1, 3],
        &options,
    )
    .unwrap();
    let TaskValue::EncodedSubchunk(Some(got)) = drive(read, &handle, &options, &resources).unwrap()
    else {
        panic!("expected subchunk");
    };
    assert_eq!(got.bytes().as_ref(), encoded.as_slice());
    assert_eq!(got.shape(), &[nz(3)]);
}

#[test]
fn decode_and_encode_subchunk_through_transpose_and_nested_sharding() {
    let options = CodecOptions::default();
    let compute = ComputeResources::default();
    let resources = Resources::default();
    let dt = data_type::uint16();

    // Outer transpose [1, 0] -> outer sharding [4, 8] -> inner transpose [1, 0] -> inner sharding [4, 2]
    // Note outer chunk [8, 8] -> transposed [8, 8] -> outer subchunk [4, 8] (decoded [8, 4])
    // -> inner transposed [8, 4] -> inner subchunk [4, 2] (decoded in outer shard [2, 4], decoded in array [4, 2])
    let inner_sharding = ShardingCodecBuilder::new(vec![nz(4), nz(2)], &dt).build_arc();
    let mut outer_sharding = ShardingCodecBuilder::new(vec![nz(4), nz(8)], &dt);
    outer_sharding
        .array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))])
        .array_to_bytes_codec(inner_sharding);

    let mut builder = ArrayBuilder::new(vec![8, 8], vec![8, 8], dt.clone(), 0u16);
    builder
        .array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))])
        .array_to_bytes_codec(outer_sharding.build_arc())
        .bytes_to_bytes_codecs(vec![Arc::new(Crc32cCodec::new())]);
    let array = builder
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap();

    let data: Vec<u16> = (1..=64).collect();
    array.store_chunk(&[0, 0], &data, &resources).unwrap();

    let chain = array
        .codecs()
        .with_context(
            dt,
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let chunk_shape = [nz(8), nz(8)];

    // Level 0: decoded subchunk [0..8, 4..8] -> encoded [4..8, 0..8] with encoded shape [4, 8]
    let sub0 = ArraySubset::new_with_ranges(&[0..8, 4..8]);
    let retrieved0 = array
        .retrieve_encoded_subchunk_at_level(0, &[0, 1], &resources)
        .unwrap()
        .unwrap();
    assert_eq!(retrieved0.shape(), &[nz(4), nz(8)]);
    let decoded0 = chain
        .decode_subchunk(0, &chunk_shape, &sub0, &retrieved0, &options, &compute)
        .unwrap();
    let expected0 = array
        .retrieve_subchunk_at_level::<Vec<u16>>(0, &[0, 1], &resources)
        .unwrap();
    assert_eq!(
        decoded0.into_fixed().unwrap().as_ref(),
        bytemuck::cast_slice::<_, u8>(&expected0)
    );

    // Level 1: decoded subchunk [4..8, 6..8] -> outer subchunk [0..8, 4..8] -> relative [4..8, 2..4]
    // -> outer transpose [2..4, 4..8] -> inner transpose [4..8, 2..4] -> inner subchunk shape [4, 2]
    let sub1 = ArraySubset::new_with_ranges(&[4..8, 6..8]);
    let retrieved1 = array
        .retrieve_encoded_subchunk_at_level(1, &[1, 3], &resources)
        .unwrap()
        .unwrap();
    assert_eq!(retrieved1.shape(), &[nz(4), nz(2)]);
    let decoded1 = chain
        .decode_subchunk(1, &chunk_shape, &sub1, &retrieved1, &options, &compute)
        .unwrap();
    let expected1 = array
        .retrieve_subchunk_at_level::<Vec<u16>>(1, &[1, 3], &resources)
        .unwrap();
    assert_eq!(
        decoded1.into_fixed().unwrap().as_ref(),
        bytemuck::cast_slice::<_, u8>(&expected1)
    );

    // Encode a fresh array-domain subchunk at level 1, store it via store_encoded_subchunk_at_level,
    // and verify retrieve_subchunk_at_level returns the exact array-domain values!
    let target = builder
        .build(Arc::new(MemoryStore::default()), "/target")
        .unwrap();
    let fresh: Vec<u16> = vec![101, 102, 103, 104, 105, 106, 107, 108];
    let encoded1 = chain
        .encode_subchunk(
            1,
            &chunk_shape,
            &sub1,
            ArrayBytes::new_flen(bytemuck::cast_slice(&fresh).to_vec()),
            &options,
            &compute,
        )
        .unwrap();
    assert_eq!(encoded1.shape(), &[nz(4), nz(2)]);
    // SAFETY: `encoded1` was produced by `encode_subchunk` for the same codec chain and subchunk.
    unsafe {
        target
            .store_encoded_subchunk_at_level(
                1,
                &[1, 3],
                encoded1.bytes().clone().into(),
                &resources,
            )
            .unwrap();
    }
    assert_eq!(
        target
            .retrieve_subchunk_at_level::<Vec<u16>>(1, &[1, 3], &resources)
            .unwrap(),
        fresh
    );
    let roundtrip = chain
        .decode_subchunk(1, &chunk_shape, &sub1, &encoded1, &options, &compute)
        .unwrap();
    assert_eq!(
        roundtrip.into_fixed().unwrap().as_ref(),
        bytemuck::cast_slice::<_, u8>(&fresh)
    );
}

#[test]
fn decode_and_encode_subchunk_through_value_and_shape_a2a_codecs() {
    let options = CodecOptions::default();
    let compute = ComputeResources::default();
    let resources = Resources::default();

    // 1. CastValueCodec: int32 array -> int16 subchunks
    {
        let cast = Arc::new(
            CastValueCodec::new_with_configuration(
                &serde_json::from_str::<CastValueCodecConfiguration>(r#"{"data_type":"int16"}"#)
                    .unwrap(),
            )
            .unwrap(),
        );
        let sharding = ShardingCodecBuilder::new(vec![nz(2)], &data_type::int16()).build_arc();
        let mut builder = ArrayBuilder::new(vec![4], vec![4], data_type::int32(), 0i32);
        builder
            .array_to_array_codecs(vec![cast])
            .array_to_bytes_codec(sharding);
        let array = builder
            .build(Arc::new(MemoryStore::default()), "/cast")
            .unwrap();
        let chain = array
            .codecs()
            .with_context(
                data_type::int32(),
                Some(FillValue::from(0i32)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let sub = ArraySubset::new_with_ranges(&[2..4]);
        let vals = [100i32, -250i32];
        let encoded = chain
            .encode_subchunk(
                0,
                &[nz(4)],
                &sub,
                ArrayBytes::new_flen(bytemuck::cast_slice(&vals).to_vec()),
                &options,
                &compute,
            )
            .unwrap();
        assert_eq!(encoded.shape(), &[nz(2)]);
        // Underlying encoded subchunk holds 2 int16 values = 4 bytes
        assert_eq!(encoded.bytes().len(), 4);
        // SAFETY: produced by `encode_subchunk` for this codec chain.
        unsafe {
            array
                .store_encoded_subchunk(&[1], encoded.bytes().clone().into(), &resources)
                .unwrap();
        }
        assert_eq!(
            array
                .retrieve_subchunk::<Vec<i32>>(&[1], &resources)
                .unwrap(),
            vals
        );
        let decoded = chain
            .decode_subchunk(0, &[nz(4)], &sub, &encoded, &options, &compute)
            .unwrap();
        assert_eq!(
            decoded.into_fixed().unwrap().as_ref(),
            bytemuck::cast_slice::<_, u8>(&vals)
        );
    }

    // 2. FixedScaleOffsetCodec: float32 -> int16 (offset=10.0, scale=10.0)
    {
        let fso = Arc::new(
            FixedScaleOffsetCodec::new_with_configuration(
                &serde_json::from_str::<FixedScaleOffsetCodecConfiguration>(
                    r#"{"offset":10.0,"scale":10.0,"dtype":"<f4","astype":"<i2"}"#,
                )
                .unwrap(),
            )
            .unwrap(),
        );
        let sharding = ShardingCodecBuilder::new(vec![nz(2)], &data_type::int16()).build_arc();
        let mut builder = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 10.0f32);
        builder
            .array_to_array_codecs(vec![fso])
            .array_to_bytes_codec(sharding);
        let array = builder
            .build(Arc::new(MemoryStore::default()), "/fso")
            .unwrap();
        let chain = array
            .codecs()
            .with_context(
                data_type::float32(),
                Some(FillValue::from(10.0f32)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let sub = ArraySubset::new_with_ranges(&[0..2]);
        let vals = [12.5f32, 15.0f32];
        let encoded = chain
            .encode_subchunk(
                0,
                &[nz(4)],
                &sub,
                ArrayBytes::new_flen(bytemuck::cast_slice(&vals).to_vec()),
                &options,
                &compute,
            )
            .unwrap();
        assert_eq!(encoded.shape(), &[nz(2)]);
        assert_eq!(encoded.bytes().len(), 4);
        // SAFETY: produced by `encode_subchunk` for this codec chain.
        unsafe {
            array
                .store_encoded_subchunk(&[0], encoded.bytes().clone().into(), &resources)
                .unwrap();
        }
        assert_eq!(
            array
                .retrieve_subchunk::<Vec<f32>>(&[0], &resources)
                .unwrap(),
            vals
        );
        let decoded = chain
            .decode_subchunk(0, &[nz(4)], &sub, &encoded, &options, &compute)
            .unwrap();
        assert_eq!(
            decoded.into_fixed().unwrap().as_ref(),
            bytemuck::cast_slice::<_, u8>(&vals)
        );
    }

    // 3. Reshape [2, 6] -> [12] and Squeeze [1, 4] -> [4]
    {
        let reshape = Arc::new(ReshapeCodec::new(
            ReshapeShape::new([nz(12).into()]).unwrap(),
        ));
        let sharding = ShardingCodecBuilder::new(vec![nz(3)], &data_type::uint16()).build_arc();
        let chain = CodecChain::new(vec![reshape], sharding, vec![])
            .with_context(
                data_type::uint16(),
                Some(FillValue::from(0u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let sub = ArraySubset::new_with_ranges(&[1..2, 3..6]);
        let vals = [10u16, 20, 30];
        let encoded = chain
            .encode_subchunk(
                0,
                &[nz(2), nz(6)],
                &sub,
                ArrayBytes::new_flen(bytemuck::cast_slice(&vals).to_vec()),
                &options,
                &compute,
            )
            .unwrap();
        assert_eq!(encoded.shape(), &[nz(3)]);
        let decoded = chain
            .decode_subchunk(0, &[nz(2), nz(6)], &sub, &encoded, &options, &compute)
            .unwrap();
        assert_eq!(
            decoded.into_fixed().unwrap().as_ref(),
            bytemuck::cast_slice::<_, u8>(&vals)
        );
    }

    // 4. BitroundCodec (lossy encode, identity decode)
    #[cfg(feature = "bitround")]
    {
        use zarrs::array::codec::BitroundCodec;
        let bitround = Arc::new(BitroundCodec::new(5));
        let sharding = ShardingCodecBuilder::new(vec![nz(2)], &data_type::float32()).build_arc();
        let chain = CodecChain::new(vec![bitround], sharding, vec![])
            .with_context(
                data_type::float32(),
                Some(FillValue::from(0.0f32)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let sub = ArraySubset::new_with_ranges(&[0..2]);
        let vals = [1.234_567_9f32, 9.876_543f32];
        let encoded = chain
            .encode_subchunk(
                0,
                &[nz(4)],
                &sub,
                ArrayBytes::new_flen(bytemuck::cast_slice(&vals).to_vec()),
                &options,
                &compute,
            )
            .unwrap();
        let decoded = chain
            .decode_subchunk(0, &[nz(4)], &sub, &encoded, &options, &compute)
            .unwrap();
        let decoded_fixed = decoded.into_fixed().unwrap();
        let decoded_vals: &[f32] = bytemuck::cast_slice(decoded_fixed.as_ref());
        // Rounding occurred on encode (not exact equal to high-precision input, close within 5 mantissa bits)
        assert_ne!(decoded_vals[0], vals[0]);
        assert!((decoded_vals[0] - vals[0]).abs() < 0.05);
        assert!((decoded_vals[1] - vals[1]).abs() < 0.5);
    }
}

#[test]
fn decode_and_encode_subchunk_overhanging_and_errors() {
    let options = CodecOptions::default();
    let compute = ComputeResources::default();
    let dt = data_type::uint16();

    let inner = ShardingCodecBuilder::new(vec![nz(2), nz(2)], &dt).build_arc();
    let mut outer = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &dt);
    outer.array_to_bytes_codec(inner);
    let chain = CodecChain::new(vec![], outer.build_arc(), vec![])
        .with_context(
            dt.clone(),
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

    // Overhanging edge chunk shape [5, 5]: level-0 edge subchunk [4..5, 4..5] has shape [1, 1]
    let edge = ArraySubset::new_with_ranges(&[4..5, 4..5]);
    let encoded_edge = chain
        .encode_subchunk(
            0,
            &[nz(5), nz(5)],
            &edge,
            ArrayBytes::new_flen(bytemuck::cast_slice(&[42u16]).to_vec()),
            &options,
            &compute,
        )
        .unwrap();
    assert_eq!(encoded_edge.shape(), &[nz(1), nz(1)]);
    let decoded_edge = chain
        .decode_subchunk(0, &[nz(5), nz(5)], &edge, &encoded_edge, &options, &compute)
        .unwrap();
    assert_eq!(
        decoded_edge.into_fixed().unwrap().as_ref(),
        bytemuck::cast_slice::<_, u8>(&[42u16])
    );

    // Mismatched EncodedSubchunk shape rejected
    let wrong_shape = EncodedSubchunk::new(encoded_edge.bytes().clone(), vec![nz(2), nz(2)]);
    assert!(
        chain
            .decode_subchunk(0, &[nz(5), nz(5)], &edge, &wrong_shape, &options, &compute)
            .is_err()
    );

    // Non-exact subsets rejected (partial subchunk, misaligned, spanning two level-0 subchunks)
    for bad in [
        ArraySubset::new_with_ranges(&[0..2, 0..2]), // level 0 is [4, 4]
        ArraySubset::new_with_ranges(&[1..5, 0..4]), // misaligned
        ArraySubset::new_with_ranges(&[0..0, 0..4]), // empty
        ArraySubset::new_with_ranges(&[0..6, 0..4]), // out of bounds
    ] {
        let len = usize::try_from(bad.num_elements()).unwrap() * 2;
        assert!(
            chain
                .encode_subchunk(
                    0,
                    &[nz(5), nz(5)],
                    &bad,
                    ArrayBytes::new_flen(vec![0u8; len]),
                    &options,
                    &compute,
                )
                .is_err(),
            "expected error for level 0 subset {bad}"
        );
    }

    // Level 1 subset spanning two level-0 subchunks rejected
    let spanning = ArraySubset::new_with_ranges(&[3..5, 0..2]);
    assert!(
        chain
            .encode_subchunk(
                1,
                &[nz(8), nz(8)],
                &spanning,
                ArrayBytes::new_flen(vec![0u8; 8]),
                &options,
                &compute,
            )
            .is_err()
    );

    // Level beyond hierarchy rejected with UnsupportedEncodedSubchunk
    assert!(matches!(
        chain.encode_subchunk(
            2,
            &[nz(8), nz(8)],
            &ArraySubset::new_with_ranges(&[0..2, 0..2]),
            ArrayBytes::new_flen(vec![0u8; 8]),
            &options,
            &compute,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
    assert!(matches!(
        chain.decode_subchunk(
            2,
            &[nz(8), nz(8)],
            &ArraySubset::new_with_ranges(&[0..2, 0..2]),
            &encoded_edge,
            &options,
            &compute,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));

    // Non-invertible (packbits) and non-rectangular (reshape [2, 6] -> [3, 4]) rejected
    let packbits_chain = CodecChain::new(
        vec![Arc::new(NumcodecsPackBitsCodec::new())],
        ShardingCodecBuilder::new(vec![nz(1)], &data_type::uint8()).build_arc(),
        vec![],
    )
    .with_context(
        data_type::bool(),
        Some(FillValue::from(false)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        packbits_chain.encode_subchunk(
            0,
            &[nz(4), nz(3)],
            &ArraySubset::new_with_ranges(&[0..2, 0..2]),
            ArrayBytes::new_flen(vec![0u8; 4]),
            &options,
            &compute,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
    assert!(matches!(
        packbits_chain.decode_subchunk(
            0,
            &[nz(4), nz(3)],
            &ArraySubset::new_with_ranges(&[0..2, 0..2]),
            &EncodedSubchunk::new(bytes::Bytes::from_static(&[0]), vec![nz(1)]),
            &options,
            &compute,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));

    let non_rect_chain = CodecChain::new(
        vec![Arc::new(ReshapeCodec::new(
            ReshapeShape::new([nz(3).into(), nz(4).into()]).unwrap(),
        ))],
        ShardingCodecBuilder::new(vec![nz(3), nz(1)], &dt).build_arc(),
        vec![],
    )
    .with_context(
        dt,
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        non_rect_chain.encode_subchunk(
            0,
            &[nz(2), nz(6)],
            &ArraySubset::new_with_ranges(&[0..2, 0..2]),
            ArrayBytes::new_flen(vec![0u8; 8]),
            &options,
            &compute,
        ),
        Err(CodecError::UnsupportedEncodedSubchunk)
    ));
}
