//! Compaction validates shard spans before copying or deciding that the shard is compact.
#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::ShardingCodecBuilder;
use zarrs::array::{Array, ArrayBuilder, Resources, data_type};
use zarrs::metadata_ext::codec::sharding::ShardingIndexLocation;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{StoreKey, SyncReadableStorageTraits, SyncWritableStorageTraits};

type Store = PerformanceMetricsStorageAdapter<MemoryStore>;

const LOCATIONS: [ShardingIndexLocation; 2] =
    [ShardingIndexLocation::Start, ShardingIndexLocation::End];

const INDEX_SIZE: usize = size_of::<[u64; 8]>();

/// The encoded data and index of a shard.
type Shard<'a> = (&'a [u8], [u64; 8]);

/// An empty subchunk entry.
const E: u64 = u64::MAX;

fn data_start(location: ShardingIndexLocation) -> u64 {
    match location {
        ShardingIndexLocation::Start => INDEX_SIZE as u64,
        ShardingIndexLocation::End => 0,
    }
}

fn shard(location: ShardingIndexLocation, data: &[u8], index: [u64; 8]) -> Vec<u8> {
    let index = index.into_iter().flat_map(u64::to_le_bytes);
    match location {
        ShardingIndexLocation::Start => index.chain(data.iter().copied()).collect(),
        ShardingIndexLocation::End => data.iter().copied().chain(index).collect(),
    }
}

/// An array of 4 elements in a shard of 4 subchunks, with `encoded` as its shard and reset store metrics.
fn stored(location: ShardingIndexLocation, encoded: &[u8]) -> (Arc<Store>, Array<Store>, StoreKey) {
    let codec = ShardingCodecBuilder::new(vec![NonZeroU64::new(1).unwrap()], &data_type::uint8())
        .index_bytes_to_bytes_codecs(vec![])
        .index_location(location)
        .build_arc();
    let mut builder = ArrayBuilder::new(vec![4], vec![4], data_type::uint8(), 0u8);
    builder.array_to_bytes_codec(codec);
    let store = Arc::new(Store::new(Arc::new(MemoryStore::new())));
    let array = builder.build(store.clone(), "/").unwrap();
    let key = array.chunk_key(&[0]).unwrap();
    store.set(&key, encoded.to_vec().into()).unwrap();
    store.reset();
    (store, array, key)
}

fn assert_unchanged(store: &Store, key: &StoreKey, encoded: &[u8]) {
    assert_eq!(store.writes(), 0);
    assert_eq!(store.keys_erased(), 0);
    assert_eq!(store.get(key).unwrap().unwrap().as_ref(), encoded);
}

fn corrupt_shards(location: ShardingIndexLocation) -> Vec<Vec<u8>> {
    let last = |offset, size| [E, E, E, E, E, E, offset, size];
    let mut shards: Vec<_> = [
        (u64::MAX - 1, 2),
        (2, u64::MAX - 1),
        (u64::MAX - 1, 1),
        (0, u64::MAX - 1),
        (u64::MAX, 0),
        (0, u64::MAX),
        (INDEX_SIZE as u64, 1),
        // Within the shard, but in its index
        (0, 1),
    ]
    .into_iter()
    .map(|(offset, size)| shard(location, &[], last(offset, size)))
    .collect();
    shards.extend([
        // The reported sizes equal the data length: validate spans before the no-op shortcut.
        shard(location, &[1, 2], last(u64::MAX - 1, 2)),
        // These reported sizes would overflow an unchecked u64 sum.
        shard(location, &[], [0, u64::MAX - 1, 0, 2, E, E, E, E]),
        // Truncated indexes
        vec![],
        vec![0; INDEX_SIZE - 1],
    ]);
    shards
}

#[test]
fn compact_rejects_corrupt_indexes_without_writing() {
    for location in LOCATIONS {
        for encoded in corrupt_shards(location) {
            let (store, array, key) = stored(location, &encoded);
            assert!(array.compact_chunk(&[0], &Resources::default()).is_err());
            assert_unchanged(&store, &key, &encoded);
        }
    }
}

#[test]
fn compact() {
    let res = Resources::default();
    for location in LOCATIONS {
        let d = data_start(location);
        #[rustfmt::skip]
        // The decoded shard, if it can be decoded
        let cases: [(Shard, Option<Shard>, Option<[u8; 4]>); 5] = [
            // Missing and shared subchunks
            ((&[99, 99, 11, 99, 99, 23], [d + 2, 1, E, E, d + 5, 1, d + 5, 1]),
             Some((&[11, 23, 23], [d, 1, E, E, d + 1, 1, d + 2, 1])), Some([11, 0, 23, 23])),
            // An empty subchunk
            ((&[99], [d + 1, 0, E, E, E, E, E, E]), Some((&[], [d, 0, E, E, E, E, E, E])), None),
            // Already compact
            ((&[], [E; 8]), None, Some([0; 4])),
            // Shared subchunks would be duplicated, growing the shard
            ((&[7], [d, 1, d, 1, d, 1, d, 1]), None, Some([7, 7, 7, 7])),
            // Shared subchunks would be duplicated, replacing the trailing byte
            ((&[7, 99], [d, 1, d, 1, E, E, E, E]), None, Some([7, 7, 0, 0])),
        ];
        for ((data, index), compacted, decoded) in cases {
            let encoded = shard(location, data, index);
            let (store, array, key) = stored(location, &encoded);
            let check_decoded = || {
                if let Some(decoded) = decoded {
                    assert_eq!(
                        array.retrieve_chunk::<Vec<u8>>(&[0], &res).unwrap(),
                        decoded
                    );
                }
            };
            check_decoded();
            let expected = compacted.map_or(encoded, |(data, index)| shard(location, data, index));
            assert_eq!(
                array.compact_chunk(&[0], &res).unwrap(),
                compacted.is_some()
            );
            assert_eq!(store.writes(), usize::from(compacted.is_some()));
            assert_eq!(store.get(&key).unwrap().unwrap().as_ref(), expected);
            check_decoded();
            // Compacting again is a no-op
            store.reset();
            assert!(!array.compact_chunk(&[0], &res).unwrap());
            assert_unchanged(&store, &key, &expected);
        }
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_compact_rejects_corrupt_indexes_without_writing() {
    let res = Resources::default();
    for location in LOCATIONS {
        for encoded in corrupt_shards(location) {
            let (store, array, key) = stored(location, &encoded);
            let compacted = array.async_compact_chunk(&[0], &res);
            assert!(compacted.await.is_err());
            assert_unchanged(&store, &key, &encoded);
        }
    }
}
