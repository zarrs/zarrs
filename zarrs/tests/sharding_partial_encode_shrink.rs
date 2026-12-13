//! Partial encodes that leave fewer encoded subchunks must not shrink a shard below its existing length.
//!
//! A shard is never truncated by a partial encode, so a shard with a trailing index that ended before the existing shard would leave the old index as the suffix that readers decode.
#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::ShardingCodecBuilder;
use zarrs::array::{Array, ArrayBuilder, ArrayBytes, ArraySubset, Resources, data_type};
use zarrs::metadata_ext::codec::sharding::ShardingIndexLocation;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::store::MemoryStore;
use zarrs_codec::plan::{
    ByteSource, PartialEncodeRequest, PartialWriteMode, PlanIndexer, TaskValue,
};
use zarrs_codec::{ArrayToBytesCodecTraits, CodecOptions, UnboundArrayToBytesCodecTraits};

/// Arrays of one shard with three subchunks of two elements, optionally followed by a `crc32c` codec.
fn arrays<TStorage: ?Sized>(
    store: &Arc<TStorage>,
) -> Vec<(ShardingIndexLocation, bool, Array<TStorage>)> {
    let mut arrays = vec![];
    #[cfg(feature = "crc32c")]
    let crc32c_variants: &[bool] = &[false, true];
    #[cfg(not(feature = "crc32c"))]
    let crc32c_variants: &[bool] = &[false];

    for location in [ShardingIndexLocation::Start, ShardingIndexLocation::End] {
        for &crc32c in crc32c_variants {
            let codec: Arc<dyn UnboundArrayToBytesCodecTraits> =
                ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap()], &data_type::uint8())
                    .index_location(location)
                    .build_arc();
            let mut builder = ArrayBuilder::new(vec![6], vec![6], data_type::uint8(), 0u8);
            builder.array_to_bytes_codec(codec);
            #[cfg(feature = "crc32c")]
            if crc32c {
                builder
                    .bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::Crc32cCodec::new())]);
            }
            let path = format!("/{location:?}_{crc32c}");
            arrays.push((
                location,
                crc32c,
                builder.build(store.clone(), &path).unwrap(),
            ));
        }
    }
    arrays
}

/// Fill all subchunks, then empty the last subchunk and then the middle subchunk.
fn updates() -> [(ArraySubset, Vec<u8>); 3] {
    [
        (
            ArraySubset::new_with_ranges(&[0..6]),
            vec![1, 2, 3, 4, 5, 6],
        ),
        (ArraySubset::new_with_ranges(&[4..6]), vec![0, 0]),
        (ArraySubset::new_with_ranges(&[2..4]), vec![0, 0]),
    ]
}

const EXPECTED: [u8; 6] = [1, 2, 0, 0, 0, 0];

fn run_shrinking_matrix_sync<TStorage>(store_name: &str, store: Arc<TStorage>)
where
    TStorage: zarrs::storage::SyncReadableWritableStorageTraits + 'static,
{
    let perf = Arc::new(PerformanceMetricsStorageAdapter::new(store));
    for (location, crc32c, array) in arrays(&perf) {
        for reuse_encoder in [false, true] {
            array.erase_chunk(&[0]).unwrap();
            perf.reset();
            let handle = (perf.clone(), array.chunk_key(&[0]).unwrap());
            let mut state = None;
            for (subset, bytes) in updates() {
                let mode = if crc32c {
                    PartialWriteMode::FullOnly
                } else {
                    PartialWriteMode::PartialAllowed
                };
                let options = CodecOptions::default();
                let task = array
                    .codecs_bound()
                    .plan_partial_encode(
                        ByteSource::external(),
                        &[NonZeroU64::new(6).unwrap()],
                        PartialEncodeRequest {
                            indexer: PlanIndexer::Subset(subset),
                            bytes: ArrayBytes::new_flen(bytes),
                            mode,
                            state: state.take(),
                        },
                        &options,
                    )
                    .unwrap();
                let result = zarrs::array::codec::driver::drive_write(
                    task,
                    &handle,
                    &options,
                    &Resources::default(),
                )
                .unwrap();
                if reuse_encoder && let TaskValue::EncodeState(next) = result {
                    state = Some(next);
                }
            }
            // Fresh encoders of a trailing-index shard read the index with a suffix read, which needs
            // the size of an existing shard.
            let expected_size_queries =
                if location == ShardingIndexLocation::End && !crc32c && !reuse_encoder {
                    updates().len() - 1
                } else {
                    0
                };
            assert_eq!(
                perf.size_queries(),
                expected_size_queries,
                "{store_name} {location:?} crc32c={crc32c} reuse={reuse_encoder}: unexpected size queries"
            );
            assert_eq!(
                array
                    .retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                    .unwrap_or_else(|err| {
                        panic!("{store_name} {location:?} {crc32c} {reuse_encoder}: {err}")
                    }),
                EXPECTED,
                "{store_name} {location:?} {crc32c} {reuse_encoder}"
            );
        }
    }
}

#[test]
fn partial_encode_shrinking_shard_memory() {
    run_shrinking_matrix_sync("memory", Arc::new(MemoryStore::new()));
}

#[test]
fn nested_update_preserves_untouched_encoded_subchunk() {
    use zarrs::array::codec::CodecChain;
    use zarrs::array::codec::driver::drive_write;
    let dt = data_type::uint8();
    let nz = |n| NonZeroU64::new(n).unwrap();
    let inner = ShardingCodecBuilder::new(vec![nz(2)], &dt).build_arc();
    let outer = ShardingCodecBuilder::new(vec![nz(4)], &dt)
        .index_location(ShardingIndexLocation::End)
        .index_bytes_to_bytes_codecs(vec![])
        .array_to_bytes_codec(inner)
        .build_arc();
    let codec = CodecChain::new(vec![], outer, vec![])
        .with_context(dt, Some(0u8.into()), &Default::default())
        .unwrap();
    let options = CodecOptions::default();
    let resources = Resources::default();
    let mut encoded = codec
        .encode(
            ArrayBytes::new_flen(vec![1, 2, 3, 4, 5, 6, 7, 8]),
            &[nz(8)],
            &options,
            resources.compute(),
        )
        .unwrap()
        .into_vec();
    let entry = |shard: &[u8]| {
        let index = &shard[shard.len() - 16..];
        let start = u64::from_le_bytes(index[..8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(index[8..].try_into().unwrap()) as usize;
        start..start + len
    };
    let range = entry(&encoded);
    let original = encoded[range.clone()].to_vec();
    encoded[range.clone()].fill(0xff);
    let handle = std::sync::Mutex::new(Some(encoded));
    let task = codec
        .clone()
        .plan_partial_encode(
            ByteSource::external(),
            &[nz(8)],
            PartialEncodeRequest {
                indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[1..2])),
                bytes: ArrayBytes::new_flen(vec![9]),
                mode: PartialWriteMode::FullOnly,
                state: None,
            },
            &options,
        )
        .unwrap();
    drive_write(task, &handle, &options, &resources).unwrap();
    let mut out = handle.into_inner().unwrap().unwrap();
    let range = entry(&out);
    assert_eq!(out[range.clone()], vec![0xff; original.len()]);
    out[range].copy_from_slice(&original);
    assert_eq!(
        codec
            .decode(out.into(), &[nz(8)], &options, resources.compute())
            .unwrap()
            .into_fixed()
            .unwrap()
            .as_ref(),
        &[1, 9, 3, 4, 5, 6, 7, 8]
    );
}
