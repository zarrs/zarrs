#![allow(missing_docs)]
#![allow(clippy::single_range_in_vec_init)]

//! Array operations resolve `..` and other ranges without an end against the shape that they index.
//!
//! The tests are written in their asynchronous form, from which `ambisync` derives the synchronous tests.

use std::sync::Arc;

use ambisync::ambisync;
use unsafe_cell_slice::UnsafeCellSlice;
#[ambisync]
use zarrs::array::cache::AsyncChunkCacheDecoded;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCached, ArrayError,
    ArraySubset, ArraySubsetTraits, Indexer, ResolveArraySubset, ResolveIndexer, Resources,
    data_type, subset,
};
#[ambisync]
use zarrs::array::{AsyncArrayReadOps, AsyncArrayUpdateOps};
use zarrs::storage::store::MemoryStore;

const SHAPE: [u64; 2] = [7, 9];
const CHUNK_SHAPE: [u64; 2] = [4, 4];
const CHUNK_GRID_SHAPE: [u64; 2] = [2, 3];

/// The number of elements in all of the chunks, some of which are outside of the array.
const NUM_CHUNK_ELEMENTS: u16 = 8 * 12;

fn array_with_shape(shape: &[u64], sharded: bool) -> Array<MemoryStore> {
    let mut builder = ArrayBuilder::new(
        shape.to_vec(),
        CHUNK_SHAPE.to_vec(),
        data_type::uint16(),
        0u16,
    );
    if sharded {
        builder.subchunk_shape(vec![2, 2]);
    }
    builder
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap()
}

/// Elements that are not the fill value.
fn elements(num_elements: u64) -> Vec<u16> {
    (1..=u16::try_from(num_elements).unwrap()).collect()
}

/// A subset for parameters of either type.
trait Resolve: ResolveArraySubset + ResolveIndexer {}
impl<T: ResolveArraySubset + ResolveIndexer> Resolve for T {}

/// Subsets of an array with a `shape` of at least `[2, 3]`, and the ranges that they must be equivalent to.
fn subsets(shape: &[u64]) -> Vec<(Box<dyn Resolve>, ArraySubset)> {
    let &[y, x] = shape else {
        panic!("expected two dimensions")
    };
    let explicit = |y, x| ArraySubset::new_with_ranges(&[y, x]);
    vec![
        (Box::new(..), explicit(0..y, 0..x)),
        (Box::new([.., ..]), explicit(0..y, 0..x)),
        (Box::new([1.., 2..]), explicit(1..y, 2..x)),
        (Box::new(vec![0.., 1..]), explicit(0..y, 1..x)),
        (Box::new([..=1, ..=2]), explicit(0..2, 0..3)),
        (Box::new(subset![0..1, ..]), explicit(0..1, 0..x)),
        (Box::new(subset![.., 1..=2]), explicit(0..y, 1..3)),
        (Box::new(subset![1.., ..2]), explicit(1..y, 0..2)),
        // Starts past the end, so it is empty
        (Box::new(subset![100.., ..]), explicit(0..0, 0..x)),
    ]
}

/// A target for the elements of `shape` in `output`.
fn target<'a>(output: &'a mut [u16], shape: &'a [u64]) -> ArrayBytesTarget<'a> {
    // SAFETY: this is the only view of `output`
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(
            UnsafeCellSlice::new(bytemuck::cast_slice_mut::<u16, u8>(output)),
            size_of::<u16>(),
            shape,
            ArraySubset::new_with_shape(shape),
        )
    };
    view.unwrap().into()
}

/// Reads of a subset must match those of its explicit ranges.
#[ambisync]
async fn async_check_reads<A: AsyncArrayReadOps>(array: &A) {
    let resources = Resources::default();

    for (subset, explicit) in subsets(&SHAPE) {
        let expected: Vec<u16> = array
            .async_retrieve_array_subset(&explicit, &resources)
            .await
            .unwrap();
        assert_eq!(expected.len(), explicit.num_elements_usize());
        assert_eq!(
            array
                .async_retrieve_array_subset::<Vec<u16>>(&*subset, &resources)
                .await
                .unwrap(),
            expected,
            "{explicit}"
        );
        let mut output = vec![0; expected.len()];
        array
            .async_retrieve_array_subset_into(
                &*subset,
                &mut target(&mut output, explicit.shape()),
                &resources,
            )
            .await
            .unwrap();
        assert_eq!(output, expected, "{explicit}");
        assert_eq!(
            array.chunks_in_array_subset(&*subset).unwrap(),
            array.chunks_in_array_subset(&explicit).unwrap(),
            "{explicit}"
        );
    }

    for (chunks, explicit) in subsets(&CHUNK_GRID_SHAPE) {
        assert_eq!(
            array.chunks_subset(&*chunks).unwrap(),
            array.chunks_subset(&explicit).unwrap(),
            "{explicit}"
        );
        assert_eq!(
            array.chunks_subset_bounded(&*chunks).unwrap(),
            array.chunks_subset_bounded(&explicit).unwrap(),
            "{explicit}"
        );
        assert_eq!(
            array
                .async_retrieve_chunks::<Vec<u16>>(&*chunks, &resources)
                .await
                .unwrap(),
            array
                .async_retrieve_chunks::<Vec<u16>>(&explicit, &resources)
                .await
                .unwrap(),
            "{explicit}"
        );
        let encoded = array
            .async_retrieve_encoded_chunks(&*chunks, &resources)
            .await
            .unwrap();
        assert_eq!(encoded.len(), explicit.num_elements_usize());
        assert_eq!(
            encoded,
            array
                .async_retrieve_encoded_chunks(&explicit, &resources)
                .await
                .unwrap(),
            "{explicit}"
        );
    }

    // The last chunk extends past the end of the array
    for chunk_indices in [[0, 0], [1, 2]] {
        for (indexer, explicit) in subsets(&CHUNK_SHAPE) {
            let expected: Vec<u16> = array
                .async_retrieve_partial_chunk(&chunk_indices, &explicit, &resources)
                .await
                .unwrap();
            assert_eq!(expected.len(), explicit.num_elements_usize());
            assert_eq!(
                array
                    .async_retrieve_partial_chunk::<Vec<u16>>(&chunk_indices, &*indexer, &resources)
                    .await
                    .unwrap(),
                expected,
                "{explicit}"
            );
            let mut output = vec![0; expected.len()];
            array
                .async_retrieve_partial_chunk_into(
                    &chunk_indices,
                    &*indexer,
                    &mut target(&mut output, explicit.shape()),
                    &resources,
                )
                .await
                .unwrap();
            assert_eq!(output, expected, "{explicit}");
        }
    }

    if let Some(subchunk_grid) = array.subchunk_grid().as_chunk_grid() {
        for (subchunks, explicit) in subsets(subchunk_grid.grid_shape()) {
            let expected: Vec<u16> = array
                .async_retrieve_subchunks(&explicit, &resources)
                .await
                .unwrap();
            assert_eq!(
                array
                    .async_retrieve_subchunks::<Vec<u16>>(&*subchunks, &resources)
                    .await
                    .unwrap(),
                expected,
                "{explicit}"
            );
            assert_eq!(
                array
                    .async_retrieve_subchunks_at_level::<Vec<u16>>(0, &*subchunks, &resources)
                    .await
                    .unwrap(),
                expected,
                "{explicit}"
            );
        }
    }
}

/// The elements of all chunks of `array`, and whether each of the chunks exists.
#[ambisync]
async fn async_contents<A: AsyncArrayReadOps>(array: &A) -> (Vec<u16>, Vec<bool>) {
    let resources = Resources::default();
    let chunks = ArraySubset::new_with_shape(CHUNK_GRID_SHAPE);
    let elements = array
        .async_retrieve_chunks(&chunks, &resources)
        .await
        .unwrap();
    let encoded = array
        .async_retrieve_encoded_chunks(&chunks, &resources)
        .await
        .unwrap();
    (elements, encoded.iter().map(Option::is_some).collect())
}

/// Writes of a subset must match those of its explicit ranges.
///
/// The arrays are read before each write, so a cache must be invalidated by the write.
#[ambisync]
async fn async_check_writes<A: AsyncArrayUpdateOps>(array: impl Fn() -> A) {
    let resources = Resources::default();

    for (subset, explicit) in subsets(&SHAPE) {
        let (actual, expected) = (array(), array());
        async_contents(&actual).await;
        let elements = elements(explicit.num_elements());
        actual
            .async_store_array_subset(&*subset, &elements, &resources)
            .await
            .unwrap();
        expected
            .async_store_array_subset(&explicit, &elements, &resources)
            .await
            .unwrap();
        assert_eq!(
            async_contents(&actual).await,
            async_contents(&expected).await,
            "{explicit}"
        );
    }

    for (chunks, explicit) in subsets(&CHUNK_GRID_SHAPE) {
        let (actual, expected) = (array(), array());
        async_contents(&actual).await;
        let elements = elements(expected.chunks_subset(&explicit).unwrap().num_elements());
        actual
            .async_store_chunks(&*chunks, &elements, &resources)
            .await
            .unwrap();
        expected
            .async_store_chunks(&explicit, &elements, &resources)
            .await
            .unwrap();
        assert_eq!(
            async_contents(&actual).await,
            async_contents(&expected).await,
            "{explicit}"
        );
    }

    for (chunks, explicit) in subsets(&CHUNK_GRID_SHAPE) {
        let (actual, expected) = (array(), array());
        let elements = elements(NUM_CHUNK_ELEMENTS.into());
        for array in [&actual, &expected] {
            array
                .async_store_chunks(&.., &elements, &resources)
                .await
                .unwrap();
            assert_eq!(async_contents(array).await.0, elements);
        }
        actual
            .async_erase_chunks(&*chunks, &resources)
            .await
            .unwrap();
        expected
            .async_erase_chunks(&explicit, &resources)
            .await
            .unwrap();
        let actual = async_contents(&actual).await;
        assert_eq!(actual, async_contents(&expected).await, "{explicit}");
        let num_missing = actual.1.iter().filter(|exists| !**exists).count();
        assert_eq!(num_missing, explicit.num_elements_usize(), "{explicit}");
    }

    for (indexer, explicit) in subsets(&CHUNK_SHAPE) {
        let (actual, expected) = (array(), array());
        async_contents(&actual).await;
        let elements = elements(explicit.num_elements());
        actual
            .async_store_partial_chunk(&[1, 2], &*indexer, &elements, &resources)
            .await
            .unwrap();
        expected
            .async_store_partial_chunk(&[1, 2], &explicit, &elements, &resources)
            .await
            .unwrap();
        assert_eq!(
            async_contents(&actual).await,
            async_contents(&expected).await,
            "{explicit}"
        );
    }
}

/// A subset that depends on a shape must have its dimensionality.
#[ambisync]
async fn async_check_incompatible_dimensionality<A: AsyncArrayUpdateOps>(array: &A) {
    fn check<T>(result: Result<T, ArrayError>) {
        assert!(matches!(
            result,
            Err(ArrayError::IncompatibleDimensionalityError(_))
        ));
    }

    let resources = Resources::default();
    let elements = [1u16];
    let mut output = [0u16];
    let shape = [1];

    check(
        array
            .async_retrieve_array_subset::<Vec<u16>>(&[..], &resources)
            .await,
    );
    check(
        array
            .async_retrieve_array_subset::<Vec<u16>>(&subset![0..1, .., ..], &resources)
            .await,
    );
    check(
        array
            .async_retrieve_array_subset_into(&[..], &mut target(&mut output, &shape), &resources)
            .await,
    );
    check(
        array
            .async_store_array_subset(&[..], &elements, &resources)
            .await,
    );
    assert!(array.chunks_in_array_subset(&[..]).is_err());

    check(
        array
            .async_retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &[..], &resources)
            .await,
    );
    check(
        array
            .async_retrieve_partial_chunk_into(
                &[0, 0],
                &[..],
                &mut target(&mut output, &shape),
                &resources,
            )
            .await,
    );
    check(
        array
            .async_store_partial_chunk(&[0, 0], &[..], &elements, &resources)
            .await,
    );

    check(array.chunks_subset(&[..]));
    check(array.chunks_subset_bounded(&[..]));
    check(
        array
            .async_retrieve_chunks::<Vec<u16>>(&[..], &resources)
            .await,
    );
    check(array.async_retrieve_encoded_chunks(&[..], &resources).await);
    check(array.async_store_chunks(&[..], &elements, &resources).await);
    check(array.async_erase_chunks(&[..], &resources).await);

    if array.subchunk_grid().as_chunk_grid().is_some() {
        check(
            array
                .async_retrieve_subchunks::<Vec<u16>>(&[..], &resources)
                .await,
        );
    }

    // Subsets that do not depend on a shape have the same error as an `ArraySubset`
    for subset in [
        &ArraySubset::new_with_ranges(&[0..1]) as &dyn ResolveArraySubset,
        &[0..1],
        &[..1],
    ] {
        assert!(matches!(
            array
                .async_retrieve_array_subset::<Vec<u16>>(subset, &resources)
                .await,
            Err(ArrayError::InvalidArraySubset(..))
        ));
    }
}

#[ambisync::test]
async fn async_resolve_reads() {
    for sharded in [false, cfg!(feature = "sharding")] {
        let array = array_with_shape(&SHAPE, sharded);
        array
            .async_store_chunks(
                &..,
                elements(NUM_CHUNK_ELEMENTS.into()),
                &Resources::default(),
            )
            .await
            .unwrap();
        async_check_reads(&array).await;
        async_check_reads(&ArrayCached::new(
            array,
            AsyncChunkCacheDecoded::new_chunk_limit(6),
        ))
        .await;
    }
}

#[ambisync::test]
async fn async_resolve_writes() {
    for sharded in [false, cfg!(feature = "sharding")] {
        async_check_writes(|| array_with_shape(&SHAPE, sharded)).await;
        async_check_writes(|| {
            ArrayCached::new(
                array_with_shape(&SHAPE, sharded),
                AsyncChunkCacheDecoded::new_chunk_limit(6),
            )
        })
        .await;
    }
}

#[ambisync::test]
async fn async_resolve_incompatible_dimensionality() {
    for sharded in [false, cfg!(feature = "sharding")] {
        let array = array_with_shape(&SHAPE, sharded);
        async_check_incompatible_dimensionality(&array).await;
        async_check_incompatible_dimensionality(&ArrayCached::new(
            array,
            AsyncChunkCacheDecoded::new_chunk_limit(6),
        ))
        .await;
    }
}

/// Explicit bounds are not clamped, so elements past the end of the array have the fill value.
#[ambisync::test]
async fn async_resolve_out_of_bounds() {
    let resources = Resources::default();
    let array = array_with_shape(&SHAPE, false);
    array
        .async_store_array_subset(&.., elements(7 * 9), &resources)
        .await
        .unwrap();
    let elements: Vec<u16> = array
        .async_retrieve_array_subset(&subset![6..8, ..], &resources)
        .await
        .unwrap();
    assert_eq!(elements[..9], [55, 56, 57, 58, 59, 60, 61, 62, 63]);
    assert_eq!(elements[9..], [0; 9]);
    assert!(
        array
            .async_retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &subset![..5, ..], &resources)
            .await
            .is_err()
    );
    assert!(
        array
            .async_erase_chunks(&subset![..3, ..], &resources)
            .await
            .is_err()
    );
}

#[ambisync::test]
async fn async_resolve_zero_sized() {
    let resources = Resources::default();
    let array = array_with_shape(&[0, 9], false);
    let elements: Vec<u16> = vec![];
    array
        .async_store_chunks(&.., &elements, &resources)
        .await
        .unwrap();
    array.async_erase_chunks(&.., &resources).await.unwrap();
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<u16>>(&.., &resources)
            .await
            .unwrap(),
        elements
    );
    assert_eq!(
        array
            .async_retrieve_chunks::<Vec<u16>>(&.., &resources)
            .await
            .unwrap(),
        elements
    );
    assert!(
        array
            .async_retrieve_encoded_chunks(&.., &resources)
            .await
            .unwrap()
            .is_empty()
    );
}

#[ambisync::test]
async fn async_resolve_zero_dimensional() {
    let resources = Resources::default();
    let array = ArrayBuilder::new(vec![], Vec::<u64>::new(), data_type::uint16(), 0u16)
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap();
    array
        .async_store_array_subset(&.., &[1u16], &resources)
        .await
        .unwrap();
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<u16>>(&.., &resources)
            .await
            .unwrap(),
        [1]
    );
    assert_eq!(
        array
            .async_retrieve_partial_chunk::<Vec<u16>>(&[], &.., &resources)
            .await
            .unwrap(),
        [1]
    );
    array.async_erase_chunks(&.., &resources).await.unwrap();
    assert_eq!(
        array
            .async_retrieve_chunks::<Vec<u16>>(&.., &resources)
            .await
            .unwrap(),
        [0]
    );
}

/// Trait objects and lists of indices are accepted, as well as subsets that depend on a shape.
#[ambisync::test]
async fn async_resolve_concrete() {
    let resources = Resources::default();
    let array = array_with_shape(&SHAPE, false);
    array
        .async_store_array_subset(&.., elements(7 * 9), &resources)
        .await
        .unwrap();

    let subset = ArraySubset::new_with_ranges(&[1..2, 2..4]);
    let array_subset: &dyn ArraySubsetTraits = &subset;
    let indexer: &dyn Indexer = &subset;
    let indices = vec![vec![1, 2], vec![1, 3]];
    let expected = [12, 13];
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<u16>>(array_subset, &resources)
            .await
            .unwrap(),
        expected
    );
    for indexer in [
        array_subset as &dyn ResolveIndexer,
        indexer,
        &indices,
        &indices.as_slice(),
    ] {
        assert_eq!(
            array
                .async_retrieve_partial_chunk::<Vec<u16>>(&[0, 0], indexer, &resources)
                .await
                .unwrap(),
            expected
        );
    }
    array
        .async_erase_chunks(&vec![vec![0, 0], vec![1, 2]], &resources)
        .await
        .unwrap();
    assert_eq!(
        async_contents(&array).await.1,
        [false, true, true, true, true, false]
    );
}
