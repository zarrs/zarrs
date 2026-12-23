//! A corrupt shard index must return an error rather than panic or return the wrong data.
#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::Arc;
#[cfg(feature = "gzip")]
use zarrs::array::codec::GzipCodec;
use zarrs::array::codec::{ShardingCodec, ShardingCodecBuilder};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset, CodecOptions,
    Resources, data_type,
};
use zarrs::metadata_ext::codec::sharding::ShardingIndexLocation;
use zarrs::storage::SyncWritableStorageTraits;
use zarrs::storage::store::MemoryStore;

const LOCATIONS: [ShardingIndexLocation; 2] =
    [ShardingIndexLocation::Start, ShardingIndexLocation::End];

/// The encoded size of the shard index of a 4x4 shard with 2x2 subchunks.
const INDEX_SIZE: u64 = 64;

/// The encoded data of the shard.
const DATA: [u8; 4] = [10, 20, 30, 40];

/// The inner codecs of the sharding codec.
#[derive(Clone, Copy, Debug)]
enum Inner {
    /// The `bytes` codec, with a fixed encoded size.
    Bytes,
    /// The `bytes` and `gzip` codecs, with an unbounded encoded size.
    #[cfg(feature = "gzip")]
    Gzip,
    /// A nested sharding codec with its index at the end, which partially decodes a suffix.
    Sharding,
}

const INNERS: &[Inner] = &[
    Inner::Bytes,
    #[cfg(feature = "gzip")]
    Inner::Gzip,
    Inner::Sharding,
];

fn sharding_codec(location: ShardingIndexLocation, inner: Inner) -> Arc<ShardingCodec> {
    let mut builder =
        ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint8());
    builder
        .index_bytes_to_bytes_codecs(vec![])
        .index_location(location);
    match inner {
        Inner::Bytes => {}
        #[cfg(feature = "gzip")]
        Inner::Gzip => {
            builder.bytes_to_bytes_codecs(vec![Arc::new(GzipCodec::new(5).unwrap())]);
        }
        Inner::Sharding => {
            let inner_codec = ShardingCodecBuilder::new(
                vec![NonZeroU64::new(1).unwrap(); 2],
                &data_type::uint8(),
            )
            .index_bytes_to_bytes_codecs(vec![])
            .index_location(ShardingIndexLocation::End)
            .build_arc();
            builder.array_to_bytes_codec(inner_codec);
        }
    }
    builder.build_arc()
}

/// The offset of the shard data.
fn data_start(location: ShardingIndexLocation) -> u64 {
    match location {
        ShardingIndexLocation::Start => INDEX_SIZE,
        ShardingIndexLocation::End => 0,
    }
}

/// Encode a shard of [`DATA`] with subchunk [1, 1] at `offset` with `size` and the other subchunks empty.
fn encoded_shard(location: ShardingIndexLocation, offset: u64, size: u64) -> Vec<u8> {
    let mut index = [u64::MAX; 8];
    index[6] = offset;
    index[7] = size;
    let index = index.into_iter().flat_map(u64::to_le_bytes);
    match location {
        ShardingIndexLocation::Start => index.chain(DATA).collect(),
        ShardingIndexLocation::End => DATA.into_iter().chain(index).collect(),
    }
}

/// Corrupt (offset, size) entries for subchunk [1, 1].
fn corrupt_entries(location: ShardingIndexLocation) -> Vec<(u64, u64)> {
    let data_start = data_start(location);
    let mut entries = vec![
        // The subchunk end overflows
        (u64::MAX - 1, 2),
        (2, u64::MAX - 1),
        // The subchunk is beyond the shard
        (u64::MAX - 1, 1),
        (data_start, u64::MAX - 1),
        // The subchunk is smaller than its encoded size
        (data_start, 1),
    ];
    if location == ShardingIndexLocation::Start {
        // The subchunk overlaps the shard index
        entries.push((0, 4));
        entries.push((INDEX_SIZE - 1, 4));
        // An empty subchunk inside the shard index
        entries.push((0, 0));
    }
    entries
}

fn array(
    location: ShardingIndexLocation,
    inner: Inner,
    encoded_shard: Vec<u8>,
) -> Array<MemoryStore> {
    let mut builder = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::uint8(), 0u8);
    builder.array_to_bytes_codec(sharding_codec(location, inner));
    let store = Arc::new(MemoryStore::new());
    let array = builder.build(store.clone(), "/").unwrap();
    store
        .set(&array.chunk_key(&[0, 0]).unwrap(), encoded_shard.into())
        .unwrap();
    array
}

/// Arrays with a corrupt shard index, and their names.
fn corrupt_arrays() -> Vec<(String, Array<MemoryStore>, bool)> {
    let mut arrays = Vec::new();
    for location in LOCATIONS {
        for &inner in INNERS {
            for (offset, size) in corrupt_entries(location) {
                let name = format!("{location:?} {inner:?} ({offset}, {size})");
                let shard = encoded_shard(location, offset, size);
                let in_data = offset == data_start(location) && size == 1;
                arrays.push((name, array(location, inner, shard), in_data));
            }
        }
    }
    arrays
}

/// Array subsets intersecting subchunk [1, 1].
fn subsets() -> [ArraySubset; 4] {
    [[0..4, 0..4], [2..4, 2..4], [3..4, 3..4], [1..4, 1..4]]
        .map(|ranges| ArraySubset::new_with_ranges(&ranges))
}

/// Element indexers intersecting subchunk [1, 1].
fn indexers() -> [Vec<Vec<u64>>; 2] {
    [vec![vec![3, 3]], vec![vec![3, 3], vec![0, 0], vec![2, 3]]]
}

/// Returns whether retrieving `subset` into an output view fails.
fn retrieve_into_fails(array: &Array<MemoryStore>, subset: &ArraySubset) -> bool {
    let shape = subset.shape();
    let mut output = vec![0u8; subset.num_elements_usize()];
    let output_slice = unsafe_cell_slice::UnsafeCellSlice::new(&mut output);
    let view = unsafe {
        // SAFETY: this is the only view over output and covers it exactly.
        ArrayBytesFixedDisjointView::new(output_slice, 1, shape, ArraySubset::new_with_shape(shape))
            .unwrap()
    };
    array
        .retrieve_array_subset_into(
            subset,
            &mut ArrayBytesTarget::Fixed(view),
            &Resources::default(),
        )
        .is_err()
}

#[test]
fn compact_rejects_corrupt_shard_index() {
    for (name, array, in_data) in corrupt_arrays() {
        assert_eq!(
            array.compact_chunk(&[0, 0], &Resources::default()).is_err(),
            !in_data,
            "{name}"
        );
    }
}

#[test]
fn rejects_corrupt_shard_index() {
    let res = Resources::default();
    for (name, array, _) in corrupt_arrays() {
        assert!(
            array.retrieve_chunk::<Vec<u8>>(&[0, 0], &res).is_err(),
            "{name}"
        );
        for subset in subsets() {
            let retrieved = array.retrieve_array_subset::<Vec<u8>>(&subset, &res);
            assert!(retrieved.is_err(), "{name} {subset:?}");
            assert!(retrieve_into_fails(&array, &subset), "{name} {subset:?}");
        }
        for indexer in indexers() {
            let retrieved = array.retrieve_partial_chunk::<Vec<u8>>(&[0, 0], &indexer, &res);
            assert!(retrieved.is_err(), "{name} {indexer:?}");
        }
        if let Ok(decoder) = array.partial_decoder(&[0, 0], &res) {
            for subset in subsets() {
                assert!(
                    decoder
                        .partial_decode(&subset, array.codec_options(), &res)
                        .is_err(),
                    "{name} {subset:?}"
                );
            }
        }
    }
}

#[test]
fn decode_rejects_subchunk_in_shard_index_at_end() {
    let res = Resources::default();
    for &inner in INNERS {
        // Subchunk [1, 1] references the shard index after the data
        let location = ShardingIndexLocation::End;
        let array = array(location, inner, encoded_shard(location, 4, 4));
        assert!(
            array.retrieve_chunk::<Vec<u8>>(&[0, 0], &res).is_err(),
            "{inner:?}"
        );
        let subset = ArraySubset::new_with_ranges(&[0..4, 0..4]);
        assert!(retrieve_into_fails(&array, &subset), "{inner:?}");
        assert!(array.compact_chunk(&[0, 0], &res).is_err(), "{inner:?}");
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_rejects_corrupt_shard_index() {
    let res = Resources::default();
    for (name, array, _) in corrupt_arrays() {
        for subset in subsets() {
            let retrieved = array.async_retrieve_array_subset::<Vec<u8>>(&subset, &res);
            assert!(retrieved.await.is_err(), "{name} {subset:?}");
        }
        for indexer in indexers() {
            let retrieved = array.async_retrieve_partial_chunk::<Vec<u8>>(&[0, 0], &indexer, &res);
            assert!(retrieved.await.is_err(), "{name} {indexer:?}");
        }
        if let Ok(decoder) = array.async_partial_decoder(&[0, 0], &res).await {
            for subset in subsets() {
                assert!(
                    decoder
                        .partial_decode(&subset, array.codec_options(), &res)
                        .await
                        .is_err(),
                    "{name} {subset:?}"
                );
            }
        }
    }
}

#[test]
fn partial_encode_rejects_corrupt_subchunk_encoded_size() {
    let res = Resources::default();
    let options = CodecOptions::default();
    for location in LOCATIONS {
        // Subchunk [1, 1] has size 1, but a 2x2 uint8 bytes subchunk must be 4 bytes.
        let array = array(
            location,
            Inner::Bytes,
            encoded_shard(location, data_start(location), 1),
        );
        let encoder = array.partial_encoder(&[0, 0], &res).unwrap();
        let subset = ArraySubset::new_with_ranges(&[3..4, 3..4]);
        assert!(
            encoder
                .partial_encode(
                    &subset,
                    &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                    &options,
                    &res
                )
                .is_err(),
            "{location:?}"
        );
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_partial_encode_rejects_corrupt_subchunk_encoded_size() {
    let res = Resources::default();
    let options = CodecOptions::default();
    for location in LOCATIONS {
        let array = array(
            location,
            Inner::Bytes,
            encoded_shard(location, data_start(location), 1),
        );
        let encoder = array.async_partial_encoder(&[0, 0], &res).await.unwrap();
        let subset = ArraySubset::new_with_ranges(&[3..4, 3..4]);
        assert!(
            encoder
                .partial_encode(
                    &subset,
                    &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                    &options,
                    &res
                )
                .await
                .is_err(),
            "{location:?}"
        );
    }
}

#[test]
#[ignore = "partial encoding accepts a subchunk that overlaps the shard index"] // FIXME
fn partial_encode_rejects_straddling_subchunk_overlapping_trailing_index() {
    let res = Resources::default();
    let options = CodecOptions::default();
    // DATA is 4 bytes (0..4) followed by the 64-byte trailing index (4..68).
    // Subchunk [1, 1] at 2..6 has valid 4-byte encoded size, but overlaps the trailing index.
    let shard = encoded_shard(ShardingIndexLocation::End, 2, 4);
    let subset = ArraySubset::new_with_ranges(&[3..4, 3..4]);
    let generic_indexer = vec![vec![3u64, 3]];

    for use_subset in [true, false] {
        let array = array(ShardingIndexLocation::End, Inner::Bytes, shard.clone());
        let encoder = array.partial_encoder(&[0, 0], &res).unwrap();
        let result = if use_subset {
            encoder.partial_encode(
                &subset,
                &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                &options,
                &res,
            )
        } else {
            encoder.partial_encode(
                &generic_indexer,
                &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                &options,
                &res,
            )
        };
        assert!(result.is_err(), "use_subset={use_subset}");
    }
}

#[cfg(feature = "async")]
#[tokio::test]
#[ignore = "partial encoding accepts a subchunk that overlaps the shard index"] // FIXME
async fn async_partial_encode_rejects_straddling_subchunk_overlapping_trailing_index() {
    let res = Resources::default();
    let options = CodecOptions::default();
    let shard = encoded_shard(ShardingIndexLocation::End, 2, 4);
    let subset = ArraySubset::new_with_ranges(&[3..4, 3..4]);
    let generic_indexer = vec![vec![3u64, 3]];

    for use_subset in [true, false] {
        let array = array(ShardingIndexLocation::End, Inner::Bytes, shard.clone());
        let encoder = array.async_partial_encoder(&[0, 0], &res).await.unwrap();
        let result = if use_subset {
            encoder
                .partial_encode(
                    &subset,
                    &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                    &options,
                    &res,
                )
                .await
        } else {
            encoder
                .partial_encode(
                    &generic_indexer,
                    &zarrs::array::ArrayBytes::from([99u8].as_slice()),
                    &options,
                    &res,
                )
                .await
        };
        assert!(result.is_err(), "use_subset={use_subset}");
    }
}
