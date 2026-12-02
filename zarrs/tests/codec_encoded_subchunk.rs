#![allow(missing_docs)]
#![cfg(all(
    feature = "sharding",
    feature = "transpose",
    feature = "crc32c",
    feature = "gzip"
))]

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::array_to_array::reshape::ReshapeShape;
use zarrs::array::codec::array_to_bytes::sharding::{ShardingCodecBuilder, ShardingIndexLocation};
use zarrs::array::codec::driver::{drive, drive_write};
use zarrs::array::codec::{
    CodecChain, Crc32cCodec, GzipCodec, NumcodecsPackBitsCodec, ReshapeCodec, SqueezeCodec,
    TransposeCodec, TransposeOrder,
};
use zarrs::array::{
    ArrayBytes, ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits, CodecError,
    CodecOptions, CodecSpecificOptions, ComputeResources, CowBytes, FillValue, Resources,
    data_type,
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
