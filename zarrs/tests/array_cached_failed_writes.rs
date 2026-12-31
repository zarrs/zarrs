#![allow(missing_docs)]
//! Writes through an `ArrayCached` that fail invalidate the chunks they may have changed.

use std::error::Error;
use std::sync::Arc;

use zarrs::array::cache::{SyncChunkCacheDecoded, SyncChunkCacheTraits};
use zarrs::array::{ArrayBuilder, ArrayCached, Resources, data_type};
use zarrs::storage::StoreKey;

mod common;
use common::{Operation, TestStore};

type TestResult = Result<(), Box<dyn Error>>;

/// Fail to write or erase `key` of `store`.
fn fail_writes(store: &TestStore, key: StoreKey) {
    store.fail_if(move |k, operation| {
        *k == key && !matches!(operation, Operation::Read(_) | Operation::Size)
    });
}

#[test]
fn failed_writes_invalidate_the_chunks_they_may_have_changed() -> TestResult {
    let store = Arc::new(TestStore::default());
    let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8)
        .build_arc(store.clone(), "/array")?;
    let cached = ArrayCached::new(array.clone(), SyncChunkCacheDecoded::new_chunk_limit(2));
    let resources = Resources::default();
    // Each write fails to write chunk 1, after writing any other chunk, and invalidates the chunks it writes
    for write in 0..6 {
        cached.store_chunks(&[0..2], &[1u8, 2, 3, 4], &resources)?;
        cached.retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)?;
        assert_eq!(cached.cache().len(), 2);

        fail_writes(&store, array.chunk_key(&[1])?);
        let (result, invalidated) = match write {
            0 => (cached.store_chunk(&[1], &[5u8, 6], &resources), 1),
            1 => (cached.store_chunks(&[0..2], &[5u8, 6, 7, 8], &resources), 2),
            2 => (
                cached.store_array_subset(&[1..4], &[5u8, 6, 7], &resources),
                2,
            ),
            3 => (
                cached.store_partial_chunk(&[1], &[0..1], &[5u8], &resources),
                1,
            ),
            4 => (cached.erase_chunk(&[1]), 1),
            _ => (cached.erase_chunks(&[0..2], &resources), 2),
        };
        store.stop_failing();
        assert!(result.is_err());
        assert_eq!(cached.cache().len(), 2 - invalidated);
        assert_eq!(
            cached.retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)?,
            array.retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)?
        );
    }
    Ok(())
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_failed_writes_invalidate_the_chunks_they_may_have_changed() -> TestResult {
    use zarrs::array::cache::{AsyncChunkCacheDecoded, AsyncChunkCacheTraits};

    let store = Arc::new(TestStore::default());
    let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8)
        .build_arc(store.clone(), "/array")?;
    let cached = ArrayCached::new(array.clone(), AsyncChunkCacheDecoded::new_chunk_limit(2));
    let resources = Resources::default();
    for write in 0..6 {
        cached
            .async_store_chunks(&[0..2], &[1u8, 2, 3, 4], &resources)
            .await?;
        cached
            .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)
            .await?;
        assert_eq!(cached.cache().len().await, 2);

        fail_writes(&store, array.chunk_key(&[1])?);
        let (result, invalidated) = match write {
            0 => (
                cached.async_store_chunk(&[1], &[5u8, 6], &resources).await,
                1,
            ),
            1 => (
                cached
                    .async_store_chunks(&[0..2], &[5u8, 6, 7, 8], &resources)
                    .await,
                2,
            ),
            2 => (
                cached
                    .async_store_array_subset(&[1..4], &[5u8, 6, 7], &resources)
                    .await,
                2,
            ),
            3 => (
                cached
                    .async_store_partial_chunk(&[1], &[0..1], &[5u8], &resources)
                    .await,
                1,
            ),
            4 => (cached.async_erase_chunk(&[1]).await, 1),
            _ => (cached.async_erase_chunks(&[0..2], &resources).await, 2),
        };
        store.stop_failing();
        assert!(result.is_err());
        assert_eq!(cached.cache().len().await, 2 - invalidated);
        assert_eq!(
            cached
                .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)
                .await?,
            array
                .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &resources)
                .await?
        );
    }
    Ok(())
}
