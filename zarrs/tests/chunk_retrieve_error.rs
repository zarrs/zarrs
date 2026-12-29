//! Multi-chunk reads identify a corrupt chunk without discarding its codec error.

use std::error::Error;
use std::sync::Arc;

use zarrs::array::cache::SyncChunkCacheDecoded;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayCached, ArrayError, ElementOrder, Resources, data_type,
};
use zarrs::storage::SyncWritableStorageTraits;
use zarrs::storage::store::MemoryStore;
use zarrs_codec::CodecError;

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
    let [fixed, variable] = [
        ArrayBuilder::new(vec![6, 8], vec![2, 2], data_type::uint16(), 0u16),
        ArrayBuilder::new(vec![6, 8], vec![2, 2], data_type::string(), ""),
    ]
    .map(|builder| {
        let store = Arc::new(MemoryStore::new());
        let array = builder.build(store.clone(), "/data").unwrap();
        store
            .set(&array.chunk_key(&[1, 2]).unwrap(), vec![1].into())
            .unwrap();
        array
    });
    // Fixed-width F-order reads decode directly into the output buffer.
    [fixed.with_element_order(ElementOrder::F), fixed, variable]
}

#[test]
fn multi_chunk_decode_error() {
    let resources = Resources::default();
    for array in corrupt_arrays() {
        // The chunk is known to the caller for single-chunk reads.
        assert!(matches!(
            array.retrieve_chunk::<ArrayBytes>(&[1, 2], &resources),
            Err(ArrayError::CodecError(_))
        ));
        let cached = ArrayCached::new(array.clone(), SyncChunkCacheDecoded::new_chunk_limit(4));
        let subset = [2..6, 2..8];
        check_error(
            &array
                .retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                .unwrap_err(),
        );
        check_error(
            &cached
                .retrieve_array_subset::<ArrayBytes>(&subset, &resources)
                .unwrap_err(),
        );
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_multi_chunk_decode_error() {
    use zarrs::array::cache::AsyncChunkCacheDecoded;

    let resources = Resources::default();
    for array in corrupt_arrays() {
        let cached = ArrayCached::new(array.clone(), AsyncChunkCacheDecoded::new_chunk_limit(4));
        let subset = [2..6, 2..8];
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
