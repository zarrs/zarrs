//! Reads of indexers with more than [`u64::MAX`] elements return errors rather than panicking.

use std::sync::Arc;

use zarrs::array::{Array, ArrayBuilder, ArraySubset, Resources, data_type};
use zarrs_storage::store::MemoryStore;

/// An array with a single chunk of `2^64` elements.
fn array() -> Array<MemoryStore> {
    let shape = vec![1u64 << 32, 1 << 32];
    ArrayBuilder::new(shape.clone(), shape, data_type::uint8(), 0u8)
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap()
}

#[test]
fn retrieve_array_subset_length_overflow() {
    let array = array();
    assert!(
        array
            .retrieve_array_subset::<Vec<u8>>(&[0..1 << 32, 0..1 << 32], &Resources::default())
            .is_err()
    );
    assert!(
        array
            .retrieve_array_subset::<Vec<u8>>(&array.subset_all(), &Resources::default())
            .is_err()
    );
    assert!(
        array
            .retrieve_chunk::<Vec<u8>>(&[0, 0], &Resources::default())
            .is_err()
    );
    assert!(
        array
            .retrieve_partial_chunk::<Vec<u8>>(
                &[0, 0],
                &ArraySubset::new_with_shape([1u64 << 32, 1 << 32]),
                &Resources::default()
            )
            .is_err()
    );
}
