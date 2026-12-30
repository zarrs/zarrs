//! Multi-chunk reads identify a chunk that is corrupt or that the store fails to read, without discarding the original error.

use std::error::Error;
use std::sync::Arc;

use ambisync::ambisync;
#[ambisync]
use zarrs::array::cache::AsyncChunkCacheDecoded;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayCached, ArrayError, ElementOrder, Resources, data_type,
};
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::store::MemoryStore;
#[ambisync]
use zarrs::storage::{AsyncMaybePartialValues, AsyncReadableStorageTraits};
use zarrs::storage::{StorageError, StoreKey, SyncWritableStorageTraits};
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

/// A store that fails to read `key`.
struct FailingStore {
    inner: MemoryStore,
    key: StoreKey,
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncReadableStorageTraits for FailingStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        if *key == self.key {
            return Err(StorageError::Other("permission denied".to_string()));
        }
        AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges).await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        AsyncReadableStorageTraits::size_key(&self.inner, key).await
    }

    fn supports_get_partial(&self) -> bool {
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
        let store = Arc::new(FailingStore {
            inner: MemoryStore::new(),
            key: StoreKey::new("data/c/1/2").unwrap(),
        });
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
