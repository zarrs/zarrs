//! Multi-chunk reads identify a chunk that is corrupt or that the store fails to read, without discarding the original error.

use std::error::Error;
use std::sync::Arc;

use ambisync::ambisync;
#[ambisync]
use zarrs::array::cache::AsyncChunkCacheDecoded;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayCached, ArrayError, CowBytes, ElementOrder, Resources,
    data_type,
};
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::store::MemoryStore;
#[ambisync]
use zarrs::storage::{
    AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{OffsetBytesIterator, StorageError, StoreKey, StorePrefix};
use zarrs_codec::CodecError;

/// An array with shape [6, 8] and chunk shape [2, 2].
fn uint16_builder() -> ArrayBuilder {
    ArrayBuilder::new(vec![6, 8], vec![2, 2], data_type::uint16(), 0u16)
}

/// The `string` equivalent of [`uint16_builder`].
fn string_builder() -> ArrayBuilder {
    ArrayBuilder::new(vec![6, 8], vec![2, 2], data_type::string(), "")
}

/// Return `array` with an empty cache that can hold every chunk.
#[ambisync]
fn async_with_cache<TStorage: ?Sized>(
    array: Array<TStorage>,
) -> ArrayCached<TStorage, AsyncChunkCacheDecoded> {
    ArrayCached::new(array, AsyncChunkCacheDecoded::new_chunk_limit(12))
}

fn check_error(error: &ArrayError) {
    let ArrayError::ChunkRetrieveError(failure) = error else {
        panic!("expected the chunk indices in {error}");
    };
    assert_eq!(failure.chunk_indices.as_slice(), [1, 2]);
    assert_eq!(
        error.to_string(),
        format!("failed to retrieve chunk [1, 2]: {}", failure.source)
    );
    assert!(error.source().unwrap().is::<CodecError>());
}

fn corrupt_arrays() -> [Array<MemoryStore>; 3] {
    let [fixed, variable] = [uint16_builder(), string_builder()].map(|builder| {
        let store = Arc::new(MemoryStore::new());
        let array = builder.build(store.clone(), "/data").unwrap();
        let key = array.chunk_key(&[1, 2]).unwrap();
        SyncWritableStorageTraits::set(&*store, &key, vec![1].into()).unwrap();
        array
    });
    // Fixed-width F-order reads decode directly into the output buffer.
    [fixed.with_element_order(ElementOrder::F), fixed, variable]
}

/// Subsets that include all or part of chunk [1, 2], which is `[2..4, 4..6]`, with or without other chunks.
const SUBSETS: [[std::ops::Range<u64>; 2]; 4] =
    [[2..6, 2..8], [2..6, 2..5], [2..4, 4..6], [2..4, 4..5]];

/// Return the subsets in [`SUBSETS`] that span multiple chunks.
fn multi_chunk_subsets() -> impl Iterator<Item = [std::ops::Range<u64>; 2]> {
    SUBSETS.into_iter().take(2)
}

#[ambisync::test]
async fn async_array_subset_decode_error() {
    let resources = Resources::default();
    for array in corrupt_arrays() {
        // The caller has the chunk indices if it reads by chunk.
        let result = array
            .async_retrieve_chunk::<ArrayBytes>(&[1, 2], &resources)
            .await;
        assert!(matches!(result, Err(ArrayError::CodecError(_))));
        let cached = async_with_cache(array.clone());
        for subset in multi_chunk_subsets() {
            check_error(
                &array
                    .async_retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                    .await
                    .unwrap_err(),
            );
            check_error(
                &cached
                    .async_retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                    .await
                    .unwrap_err(),
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Operation {
    Read,
    Write,
    Erase,
}

/// A store that fails to perform `operation` on `failing`, which are chunks of the array at `/data`.
struct FailingStore {
    inner: MemoryStore,
    operation: Operation,
    failing: Vec<[u64; 2]>,
}

/// Return the chunk with `key` in the array at `/data`.
fn key_to_chunk(key: &StoreKey) -> [u64; 2] {
    let chunk_indices = key.as_str().strip_prefix("data/c/").unwrap().split('/');
    let chunk_indices: Vec<_> = chunk_indices.map(|index| index.parse().unwrap()).collect();
    chunk_indices.try_into().unwrap()
}

impl FailingStore {
    /// A store that fails to perform `operation` on chunk [1, 2] of the array at `/data`.
    fn new(operation: Operation) -> Self {
        Self {
            inner: MemoryStore::new(),
            operation,
            failing: vec![[1, 2]],
        }
    }
}

#[ambisync]
impl FailingStore {
    /// Fail if this is `operation` on one of the `failing` chunks.
    ///
    /// An asynchronous operation yields first, so that the other chunks are in flight.
    async fn async_check(&self, operation: Operation, key: &StoreKey) -> Result<(), StorageError> {
        ambisync::alt!(sync => {}, async => tokio::task::yield_now().await);
        let chunk = key_to_chunk(key);
        if operation == self.operation && self.failing.contains(&chunk) {
            return Err(StorageError::Other("permission denied".to_string()));
        }
        Ok(())
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncReadableStorageTraits for FailingStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        self.async_check(Operation::Read, key).await?;
        AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges).await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        AsyncReadableStorageTraits::size_key(&self.inner, key).await
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncWritableStorageTraits for FailingStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.async_check(Operation::Write, key).await?;
        AsyncWritableStorageTraits::set(&self.inner, key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.async_check(Operation::Write, key).await?;
        AsyncWritableStorageTraits::set_partial_many(&self.inner, key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.async_check(Operation::Erase, key).await?;
        AsyncWritableStorageTraits::erase(&self.inner, key).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase_prefix(&self.inner, prefix).await
    }

    async fn flush(&self) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::flush(&self.inner).await
    }

    fn supports_set_partial(&self) -> bool {
        true
    }
}

fn check_store_error(error: &ArrayError) {
    let ArrayError::ChunkRetrieveError(failure) = error else {
        panic!("expected the chunk indices in {error}");
    };
    assert_eq!(failure.chunk_indices.as_slice(), [1, 2]);
    assert!(matches!(
        &failure.source,
        CodecError::StorageError(StorageError::Other(message)) if message == "permission denied"
    ));
    assert_eq!(
        error.to_string(),
        "failed to retrieve chunk [1, 2]: permission denied"
    );
}

/// Store errors have the same form whether the subset covers all or part of the chunk.
#[ambisync::test]
async fn async_read_error() {
    let resources = Resources::default();
    for builder in [uint16_builder(), string_builder()] {
        let store = Arc::new(FailingStore::new(Operation::Read));
        let array = builder.build(store, "/data").unwrap();
        for subset in multi_chunk_subsets() {
            let cached = async_with_cache(array.clone());
            check_store_error(
                &array
                    .async_retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                    .await
                    .unwrap_err(),
            );
            check_store_error(
                &cached
                    .async_retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                    .await
                    .unwrap_err(),
            );
        }
    }
}

/// Chunks in flight when another chunk fails are still stored or erased.
#[cfg(feature = "async")]
#[tokio::test]
async fn async_chunks_in_flight_finish() {
    let resources = Resources::default().with_compute_target(6);
    let chunks = [1..3, 1..4];
    for operation in [Operation::Write, Operation::Erase] {
        let store = Arc::new(FailingStore::new(operation));
        let array = uint16_builder().build(store, "/data").unwrap();
        let mut result = array
            .async_store_chunks(&chunks, &[1u16; 24], &resources)
            .await;
        if operation == Operation::Erase {
            result.unwrap();
            result = array.async_erase_chunks(&chunks, &resources).await;
        }
        assert!(matches!(result, Err(ArrayError::StorageError(_))));
        for chunk_indices in [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]] {
            let chunk = array.async_retrieve_encoded_chunk(&chunk_indices).await;
            let failed = chunk_indices == [1, 2];
            let stored = (operation == Operation::Write) != failed;
            assert_eq!(chunk.unwrap().is_some(), stored);
        }
    }
}
