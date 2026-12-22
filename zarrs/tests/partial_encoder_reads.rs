//! A partial encoder decodes the index of a shard at most once between writes.
//!
//! The tests are written in their asynchronous form, from which `ambisync` derives the synchronous tests.
#![cfg(feature = "sharding")]
#![allow(missing_docs)]

use std::error::Error;
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArraySubset, CodecOptions, Resources, data_type,
};
use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs_storage::store::MemoryStore;
#[cfg(feature = "crc32c")]
use zarrs_storage::{SyncReadableStorageTraits, SyncWritableStorageTraits};

#[cfg(feature = "crc32c")]
use zarrs::array::codec::CodecIoError;
#[cfg(feature = "crc32c")]
use zarrs_codec::{CodecError, ValidateChecksums};

type TestResult = Result<(), Box<dyn Error>>;

/// A store that counts the reads from it.
type MetricsStore = PerformanceMetricsStorageAdapter<MemoryStore>;

/// An array of `0..32` in one shard of 8 element subchunks, or an empty array if not `stored`.
fn sharded_array(stored: bool) -> Result<(Arc<MetricsStore>, Array<MetricsStore>), Box<dyn Error>> {
    let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
        MemoryStore::default(),
    )));
    let data_type = data_type::uint8();
    let sharding = ShardingCodecBuilder::new(vec![NonZeroU64::new(8).unwrap()], &data_type);
    let array = ArrayBuilder::new(vec![32], vec![32], data_type, 0u8)
        .array_to_bytes_codec(sharding.build_arc())
        .build(store.clone(), "/array")?;
    if stored {
        let data: Vec<u8> = (0..32).collect();
        array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;
    }
    store.reset();
    Ok((store, array))
}

#[ambisync::test]
async fn async_partial_decodes_share_shard_index() -> TestResult {
    let (store, array) = sharded_array(true)?;
    let (options, resources) = (CodecOptions::default(), Resources::default());
    let encoder = array.async_partial_encoder(&[0], &resources).await?;
    assert_eq!(encoder.size_held(), 0);

    for (range, reads) in [(1..3, 2), (9..11, 3), (1..3, 4)] {
        let expected: Vec<u8> = (range.start as u8..range.end as u8).collect();
        let subset = ArraySubset::new_with_ranges(&[range]);
        let bytes = encoder
            .partial_decode(&subset, &options, &resources)
            .await?;
        assert_eq!(bytes.into_fixed()?.as_ref(), expected);
        assert_eq!(store.reads(), reads);
    }
    assert!(encoder.size_held() > 0);
    encoder.local_subchunk_grids(&options, &resources).await?;
    assert_eq!(store.reads(), 4);

    // A write replaces the retained index, and later reads see the written elements.
    let written = ArraySubset::new_with_ranges(&[0..8]);
    encoder
        .partial_encode(
            &written,
            &ArrayBytes::new_flen(vec![7u8; 8]),
            &options,
            &resources,
        )
        .await?;
    let subset = ArraySubset::new_with_ranges(&[6..10]);
    let bytes = encoder
        .partial_decode(&subset, &options, &resources)
        .await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), [7, 7, 8, 9]);

    encoder.erase().await?;
    assert_eq!(encoder.size_held(), 0);
    let bytes = encoder
        .partial_decode(&subset, &options, &resources)
        .await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), [0; 4]);
    Ok(())
}

/// Reading a whole shard does not first read its index.
#[ambisync::test]
async fn async_whole_decode_reads_once() -> TestResult {
    let (store, array) = sharded_array(true)?;
    let (options, resources) = (CodecOptions::default(), Resources::default());
    let encoder = array.async_partial_encoder(&[0], &resources).await?;
    let bytes = encoder
        .partial_decode(&ArraySubset::new_with_shape([32]), &options, &resources)
        .await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), (0..32).collect::<Vec<u8>>());
    assert_eq!(store.reads(), 1);
    Ok(())
}

/// A missing shard is retained as missing until it is written.
#[ambisync::test]
async fn async_missing_shard_is_read_once() -> TestResult {
    let (store, array) = sharded_array(false)?;
    let (options, resources) = (CodecOptions::default(), Resources::default());
    let encoder = array.async_partial_encoder(&[0], &resources).await?;
    let subset = ArraySubset::new_with_ranges(&[1..3]);
    for _ in 0..2 {
        let bytes = encoder
            .partial_decode(&subset, &options, &resources)
            .await?;
        assert_eq!(bytes.into_fixed()?.as_ref(), [0, 0]);
        assert_eq!(store.reads(), 1);
    }
    assert!(!encoder.exists().await?);
    encoder
        .partial_encode(
            &subset,
            &ArrayBytes::new_flen(vec![5u8, 6]),
            &options,
            &resources,
        )
        .await?;
    assert!(encoder.exists().await?);
    let bytes = encoder
        .partial_decode(&subset, &options, &resources)
        .await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), [5, 6]);
    Ok(())
}

/// An index read without validating its checksum is not reused by a read that validates checksums.
#[cfg(feature = "crc32c")]
#[ambisync::test]
async fn async_unvalidated_index_is_not_reused() -> TestResult {
    let (store, array) = sharded_array(true)?;
    // The index is at the end of the shard, followed by its checksum.
    let key = array.chunk_key(&[0])?;
    let mut shard = SyncReadableStorageTraits::get(&store, &key)?
        .unwrap()
        .to_vec();
    *shard.last_mut().unwrap() ^= 1;
    SyncWritableStorageTraits::set(&store, &key, shard.into())?;

    let resources = Resources::default();
    let encoder = array.async_partial_encoder(&[0], &resources).await?;
    let subset = ArraySubset::new_with_ranges(&[1..3]);
    let never = CodecOptions::default().with_validate_checksums(ValidateChecksums::Never);
    let always = CodecOptions::default().with_validate_checksums(ValidateChecksums::Always);
    let bytes = encoder.partial_decode(&subset, &never, &resources).await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), [1, 2]);
    let result = encoder.partial_decode(&subset, &always, &resources).await;
    assert!(matches!(
        result,
        Err(CodecIoError::Codec(CodecError::InvalidChecksum))
    ));
    let grids = encoder.local_subchunk_grids(&always, &resources).await;
    assert!(matches!(
        grids,
        Err(CodecIoError::Codec(CodecError::InvalidChecksum))
    ));
    Ok(())
}
