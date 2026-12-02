#![allow(missing_docs)]

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::chunk_grid::{
    ChunkEdgeLengths, RectangularChunkGrid, RectangularChunkGridDimensionConfiguration,
    RectilinearChunkGrid, RegularBoundedChunkGrid, RegularChunkGrid,
};
use zarrs::array::{
    ArrayBuilder, ArrayIndices, ArrayShape, ArraySubset, ChunkGrid, ChunkGridTraits, ChunkShape,
    IncompatibleDimensionError, IncompatibleDimensionalityError, data_type,
};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_plugin::{ExtensionName, ZarrVersion};
use zarrs_storage::store::MemoryStore;

fn shape(s: &[u64]) -> Vec<NonZeroU64> {
    s.iter().map(|&n| NonZeroU64::new(n).unwrap()).collect()
}

/// Wrapper delegating all required methods to an inner grid while keeping the default
/// [`ChunkGridTraits::exact_chunk_indices`] implementation so overrides can be compared against it.
#[derive(Debug)]
struct DefaultExactGrid(ChunkGrid);

impl ExtensionName for DefaultExactGrid {
    fn name(&self, version: ZarrVersion) -> Option<Cow<'static, str>> {
        self.0.name(version)
    }
}

unsafe impl ChunkGridTraits for DefaultExactGrid {
    fn create(
        _metadata: &MetadataV3,
        _array_shape: &ArrayShape,
    ) -> Result<ChunkGrid, ChunkGridCreateError> {
        Err(ChunkGridCreateError::Other("test wrapper".to_string()))
    }

    fn configuration(&self) -> Configuration {
        self.0.configuration()
    }

    fn dimensionality(&self) -> usize {
        self.0.dimensionality()
    }

    fn array_shape(&self) -> &[u64] {
        self.0.array_shape()
    }

    fn grid_shape(&self) -> &[u64] {
        self.0.grid_shape()
    }

    fn chunk_edge_lengths(
        &self,
        dimension: usize,
    ) -> Result<Vec<NonZeroU64>, IncompatibleDimensionError> {
        self.0.chunk_edge_lengths(dimension)
    }

    fn chunk_shape(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ChunkShape>, IncompatibleDimensionalityError> {
        self.0.chunk_shape(chunk_indices)
    }

    fn chunk_shape_u64(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ArrayShape>, IncompatibleDimensionalityError> {
        self.0.chunk_shape_u64(chunk_indices)
    }

    fn chunk_origin(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.0.chunk_origin(chunk_indices)
    }

    fn subset(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ArraySubset>, IncompatibleDimensionalityError> {
        self.0.subset(chunk_indices)
    }

    fn chunk_indices(
        &self,
        array_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.0.chunk_indices(array_indices)
    }

    fn chunk_element_indices(
        &self,
        array_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, IncompatibleDimensionalityError> {
        self.0.chunk_element_indices(array_indices)
    }
}

fn check(grid: &ChunkGrid) {
    let reference = DefaultExactGrid(grid.clone());
    for indices in ArraySubset::new_with_shape(grid.grid_shape()).indices() {
        let subset = grid.subset(&indices).unwrap().unwrap();
        let expected = subset
            .inbounds_shape(grid.array_shape())
            .then_some(indices.clone());
        assert_eq!(grid.exact_chunk_indices(&subset).unwrap(), expected);
        assert_eq!(reference.exact_chunk_indices(&subset).unwrap(), expected);
    }
    for subset in [
        ArraySubset::new_with_ranges(&[0..1, 0..1]), // partial chunk
        ArraySubset::new_with_ranges(&[0..4, 0..3]), // multiple chunks
        ArraySubset::new_with_ranges(&[1..3, 0..3]), // misaligned start
        ArraySubset::new_empty(2),
        ArraySubset::new_with_ranges(&[100..102, 0..3]),
        ArraySubset::new_with_ranges(&[0..2, 100..103]),
        ArraySubset::new_with_start_shape([u64::MAX, 0], [2, 3]).unwrap(),
    ] {
        let got = grid.exact_chunk_indices(&subset).unwrap();
        let ref_got = reference.exact_chunk_indices(&subset).unwrap();
        assert_eq!(
            got, ref_got,
            "override disagreed with default for {subset:?}"
        );
        assert_eq!(got, None, "{subset:?}");
    }
    let wrong_dim = ArraySubset::new_with_shape(vec![1]);
    assert!(grid.exact_chunk_indices(&wrong_dim).is_err());
    assert!(reference.exact_chunk_indices(&wrong_dim).is_err());
}

#[test]
fn exact_regular_bounded_rectilinear_rectangular_and_repeat_subsets() {
    check(&ChunkGrid::new(
        RegularChunkGrid::new(vec![6, 6], shape(&[2, 3])).unwrap(),
    ));
    check(&ChunkGrid::new(
        RegularBoundedChunkGrid::new(vec![5, 7], shape(&[2, 3])).unwrap(),
    ));
    let bounded = ChunkGrid::new(RegularBoundedChunkGrid::new(vec![5, 7], shape(&[2, 3])).unwrap());
    assert_eq!(
        bounded
            .exact_chunk_indices(&ArraySubset::new_with_ranges(&[4..5, 6..7]))
            .unwrap(),
        Some(ArrayIndices::from([2, 2].as_slice()))
    );
    assert_eq!(
        bounded
            .exact_chunk_indices(&ArraySubset::new_with_ranges(&[4..6, 6..7]))
            .unwrap(),
        None
    );

    let clipped = ChunkGrid::new(
        RectilinearChunkGrid::new(
            vec![5, 7],
            &[
                ChunkEdgeLengths::encode(&shape(&[2, 2, 1])),
                ChunkEdgeLengths::encode(&shape(&[3, 3, 1])),
            ],
        )
        .unwrap(),
    );
    check(&clipped);
    assert_eq!(
        clipped
            .exact_chunk_indices(&ArraySubset::new_with_ranges(&[4..5, 6..7]))
            .unwrap(),
        Some(ArrayIndices::from([2, 2].as_slice()))
    );

    let varying = ChunkGrid::new(
        RectilinearChunkGrid::new(
            vec![6, 6],
            &[
                ChunkEdgeLengths::encode(&shape(&[2, 4])),
                ChunkEdgeLengths::encode(&shape(&[3, 2, 1])),
            ],
        )
        .unwrap(),
    );
    check(&varying);

    let mixed_rectilinear = ChunkGrid::new(
        RectilinearChunkGrid::new(
            vec![6, 6],
            &[
                ChunkEdgeLengths::Scalar(NonZeroU64::new(2).unwrap()),
                ChunkEdgeLengths::encode(&shape(&[1, 3, 2])),
            ],
        )
        .unwrap(),
    );
    check(&mixed_rectilinear);

    let rectangular = ChunkGrid::new(
        RectangularChunkGrid::new(
            vec![6, 6],
            &[
                RectangularChunkGridDimensionConfiguration::Varying(shape(&[2, 4])),
                RectangularChunkGridDimensionConfiguration::Fixed(NonZeroU64::new(3).unwrap()),
            ],
        )
        .unwrap(),
    );
    check(&rectangular);

    // Sharded array subchunk grid uses `RepeatChunkGrid`
    let mut builder = ArrayBuilder::new(vec![8, 9], vec![4, 3], data_type::uint16(), 0u16);
    builder.subchunk_shape(vec![2, 3]);
    let array = builder
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap();
    let repeat_grid = array.subchunk_grid().as_chunk_grid().unwrap().clone();
    check(&repeat_grid);
    // Spanning across a tile boundary in dim 0
    assert_eq!(
        repeat_grid
            .exact_chunk_indices(&ArraySubset::new_with_ranges(&[3..5, 0..3]))
            .unwrap(),
        None
    );
}

#[test]
fn overhanging_regular_chunks_do_not_make_out_of_bounds_subsets_valid() {
    let grid = ChunkGrid::new(RegularChunkGrid::new(vec![5, 7], shape(&[2, 3])).unwrap());
    let reference = DefaultExactGrid(grid.clone());
    // `subset` includes the whole nominal edge chunk. Neither an out-of-bounds chunk nor
    // an arbitrary clipping of it satisfies the exact, in-bounds subset contract.
    for subset in [
        ArraySubset::new_with_ranges(&[4..6, 6..9]),
        ArraySubset::new_with_ranges(&[4..5, 6..7]),
    ] {
        assert_eq!(grid.exact_chunk_indices(&subset).unwrap(), None);
        assert_eq!(reference.exact_chunk_indices(&subset).unwrap(), None);
    }
}

#[test]
fn zero_dimensional_and_zero_sized_grids() {
    let empty_dim_grids = [
        ChunkGrid::new(RegularChunkGrid::new(vec![0, 6], shape(&[2, 3])).unwrap()),
        ChunkGrid::new(RegularBoundedChunkGrid::new(vec![0, 6], shape(&[2, 3])).unwrap()),
        ChunkGrid::new(
            RectilinearChunkGrid::new(
                vec![0, 6],
                &[
                    ChunkEdgeLengths::Scalar(NonZeroU64::new(2).unwrap()),
                    ChunkEdgeLengths::Scalar(NonZeroU64::new(3).unwrap()),
                ],
            )
            .unwrap(),
        ),
        ChunkGrid::new(
            RectangularChunkGrid::new(
                vec![0, 6],
                &[
                    RectangularChunkGridDimensionConfiguration::Fixed(NonZeroU64::new(2).unwrap()),
                    RectangularChunkGridDimensionConfiguration::Fixed(NonZeroU64::new(3).unwrap()),
                ],
            )
            .unwrap(),
        ),
    ];
    for grid in empty_dim_grids {
        let reference = DefaultExactGrid(grid.clone());
        for subset in [
            ArraySubset::new_empty(2),
            ArraySubset::new_with_ranges(&[0..2, 0..3]),
        ] {
            assert_eq!(grid.exact_chunk_indices(&subset).unwrap(), None);
            assert_eq!(reference.exact_chunk_indices(&subset).unwrap(), None);
        }
    }

    let zero_d_grids = [
        ChunkGrid::new(RegularChunkGrid::new(vec![], vec![]).unwrap()),
        ChunkGrid::new(RegularBoundedChunkGrid::new(vec![], vec![]).unwrap()),
        ChunkGrid::new(RectilinearChunkGrid::new(vec![], &[]).unwrap()),
        ChunkGrid::new(RectangularChunkGrid::new(vec![], &[]).unwrap()),
    ];
    let zero_d_subset = ArraySubset::new_with_shape(Vec::<u64>::new());
    for grid in zero_d_grids {
        let reference = DefaultExactGrid(grid.clone());
        assert_eq!(
            grid.exact_chunk_indices(&zero_d_subset).unwrap(),
            Some(ArrayIndices::new())
        );
        assert_eq!(
            reference.exact_chunk_indices(&zero_d_subset).unwrap(),
            Some(ArrayIndices::new())
        );
    }
}
