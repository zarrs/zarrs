# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Add `ChunkGridCreateError` for chunk grid creation and configuration failures
- Add `IncompatibleDimensionError`
- Add `unravel_index`, which returns `None` for a shape with a zero-sized dimension
- Add `ArraySubsetTraits::is_whole`, which returns true if a subset is all of an array of a shape
- Add `Indexer::covers_array`, which returns true if an indexer references every element of an array of a shape exactly once in C order
- Add `ResolveArraySubset` and `ResolveIndexer` for array subsets and indexers that can depend on the shape of an array ([#539](https://github.com/zarrs/zarrs/issues/539))
  - Implemented for `..`, lists of ranges (e.g. `[2.., 5..]`), and every `ArraySubsetTraits` or `Indexer` respectively
- Add `DimensionRange`, a range along a dimension that can extend to its end, and the `subset!` macro to create an array of them from ranges of different types (e.g. `subset![0..5, ..]`)
- Implement `Indexer` for lists of `Vec<u64>` (e.g. `vec![vec![0, 1], vec![2, 3]]`) as well as of `ArrayIndices`
- Add `ContiguousLinearisedIndices::new_strided` for the contiguous runs of a strided grid of elements (e.g. a transposed or column-major layout), returning `StridedIndicesError` on element-count or index overflow
- Implement `Clone` for `ContiguousIndices[Into]Iterator`, `LinearisedIndices[Into]Iterator` and `ContiguousLinearisedIndices[Into]Iterator`
- Implement `Debug`, `PartialEq`, and `Eq` for `LinearisedIndices` and `ContiguousLinearisedIndices`
- Add the `prelude` module for implementing chunk grids

### Changed
- **Breaking change.** `ChunkGrid` is an `Arc<dyn ChunkGridTraits>` alias. Pass an existing `Arc<ConcreteGrid>` directly or import `ChunkGridExt` to call `ChunkGrid::new(grid)` and `ChunkGrid::from_metadata`.
  - Use `ExtensionName::name_v3()` and `ChunkGridTraits::configuration()` to read the components previously returned by `metadata()`.
- **Breaking**: `ArrayIndices` is a `TinyVec<[u64; 4]>` rather than a `Vec<u64>`, and `ArrayIndicesTinyVec` is removed
  - Indices of up to four dimensions are held inline, so `ChunkGridTraits::{chunk_origin,chunk_indices,chunk_element_indices}` and the indices of iterators do not allocate
- **Breaking**: Add the required `Indexer::validate` method for validating an indexer against an array shape
- **Breaking**: Add `IndexerError::LengthOverflow`, returned by `Indexer::validate` for an indexer with more than `u64::MAX` elements
- **Breaking**: Add the required `ChunkGridTraits::chunk_edge_lengths` method
- **Breaking**: Chunk grid plugin creation APIs (`ChunkGridTraits::create`, `ChunkGrid::from_metadata`, `ChunkGrid[Runtime]Plugin`) return `ChunkGridCreateError` rather than `PluginCreateError`
- **Breaking**: `ArraySubset::{new_with_start_end_inc,new_with_start_end_exc}` accept any `impl AsRef<[u64]>` rather than `ArrayIndices`, as do `ArraySubset::{new_with_shape,new_with_start_shape}` rather than a `Vec<u64>`, so a subset can be created without allocating
- **Breaking**: `LinearisedIndices::{new,new_unchecked}` and `ContiguousLinearisedIndices::new` take the subset as a `&impl ArraySubsetTraits` rather than an `ArraySubset`, and the array shape as a `&[u64]` rather than a `Vec<u64>`
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- *Behavioural change*: Zero sized dimensions are no longer considered _unlimited_, so `array_indices_inbounds` and `chunk_indices_inbounds` always return `false` for zero-sized arrays
- Improve indexing performance
  - `ArraySubset` stores its start and shape inline for up to four dimensions, so creating, cloning, offsetting and intersecting subsets does not allocate
  - `Indices`, `LinearisedIndices`, `ContiguousIndices` and `ContiguousLinearisedIndices` iterate forwards by stepping their indices through only the dimensions with more than one index, unravelling only the first index of an iterator
  - `ContiguousLinearisedIndices[Into]Iterator::nth` skips runs by carrying through their dimensions, rather than stepping through each run
  - `ContiguousIndices::new` (and so `contiguous_[linearised_]indices`) reuses the subset it is given and checks bounds without allocating
  - `ArraySubsetTraits::{linearised_indices,contiguous_linearised_indices}` no longer copy the subset
  - `ArraySubset::bound` computes the bounded start and shape in one pass
  - Remove temporary vectors from `ChunkGridTraits::{chunks_subset,chunks_in_array_subset,iter_chunk_indices,par_iter_chunk_indices}`
  - Reserve capacity for fallible indexer collections and optional chunk-shape conversion
- **Breaking**: Bump `zarrs_plugin` to 0.5.0
- Bump `zarrs_metadata` to 0.7.6 and `itertools` to 0.15.0

### Fixed
- An empty array subset is now always in-bounds, since it references no elements (unless it has an incompatible dimensionality)
- `ravel_indices` returns `None` if `indices` and `shape` have a different length
- `Indexer::as_array_subset()` returns `Some` for `Vec<Range<u64>>` and `&[Range<u64>]`
- `ArraySubset[Traits]::inbounds_shape` returns `false` for a subset whose end exceeds `u64::MAX`, and `LinearisedIndices::new`, `ContiguousIndices::new` and `ContiguousLinearisedIndices::new` return an error for it, rather than wrapping in release builds
- `Indices` iterators over a subset with five or more dimensions no longer yield nothing if the number of elements in the subset exceeds `u64::MAX`
- `LinearisedIndices` and `ContiguousLinearisedIndices` panic if a linearised index exceeds `u64::MAX`, rather than wrapping in release builds, and no longer overflow in debug builds for an array with more than `u64::MAX` elements whose subset's linearised indices fit
- `Indexer::len` and `ArraySubset[Traits]::num_elements` saturate at `u64::MAX` for more than `u64::MAX` elements, rather than panicking in debug builds and wrapping in release builds, and `Indexer::validate` rejects such indexers
- `ChunkShapeTraits::{num_elements,num_elements_u64}` saturate at `u64::MAX` for a chunk shape with more than `u64::MAX` elements, rather than panicking in debug builds and wrapping in release builds (to zero, which was undefined behaviour for `num_elements`)

## [0.5.1] - 2026-02-08

### Added
- Add `ArraySubset::offset` for offsetting by an `offset` (i.e., a new start at `self.start() + offset`).

## [0.5.0] - 2026-02-02

### Changed
- **Breaking**: Add `create()` method to `ChunkGridTraits` trait
- **Breaking**: Remove `create_fn` parameter from `ChunkGridPlugin::new()` and add `T: ChunkGridTraits` bound
- **Breaking**: Bump the MSRV to 1.91 and Rust 2024 edition

## [0.4.1] - 2026-01-14

### Added
- Add `ravel_indices()` utility function

## [0.4.0] - 2026-01-13

### Added
- Add `ChunkGrid::metadata()`

### Changed
- **Breaking**: Change `DataType[Runtime]Plugin` to the new `Plugin` system from `zarrs_plugin`
- **Breaking**: Revise `ChunkGridTraits`:
  - Replace `create_metadata()` with `configuration()`
- **Breaking**: Add `ExtensionName` supertrait to `ChunkGridTraits`

## [0.3.0] - 2026-01-09

### Added
- Add sealed `ArraySubsetTraits` trait
  - Implemented by `ArraySubset`, `[Range<u64>; N]`, `[Range<u64>]`, and `Vec<Range<u64>>`.
- Add sealed `ChunkShapeTraits` trait
  - Implemented by `T: AsRef<[NonZeroU64]>`

### Changed
- **Breaking**: Move various items to the crate root:
  - `ArraySubset` and `ArraySubsetError`
  - `Indexer`, `IndexerError`, and `IndexerIterator` (renamed from `IncompatibleIndexerError`)
  - `IncompatibleDimensionalityError`
  - `iterators` module
- **Breaking**: Change `ChunkGridTraits::chunks_in_array_subset()` to accept `&dyn ArraySubsetTraits` instead of `&ArraySubset`

### Removed
- **Breaking**: Remove `IncompatibleStartEndIndicesError`
- **Breaking**: Remove `IncompatibleOffsetError`
- **Breaking**: Make `indexer` and `array_subset` modules private

## [0.2.0] - 2025-12-31

### Added
- Add runtime chunk grid registration: `[un]register_chunk_grid` and `ChunkGridRuntime{Plugin,RegistryHandle}`, 

### Changed
- **Breaking**: `ChunkGridPlugin::new()` now takes a `default_name_fn` parameter
- **Breaking**: `ChunkGridPlugin::match_name()` now takes a `ZarrVersions` parameter (use `Plugin2::match_name()`)
- **Breaking**: Bump MSRV to 1.88

### Fixed
- Remove unused `half` dependency

## [0.1.0] - 2025-12-26

### Added
- Initial release
- Split from the `zarrs::array::chunk_grid`, `zarrs:array_subset` and `zarrs::indexer` modules of `zarrs` 0.23.0-dev
- Add `ArrayIndicesTinyVec` type

### Changed
- **Breaking**: Return `ArrayIndicesTinyVec` instead of `ArrayIndices` from:
  - `Indexer::iter_indices()`
  - `ChunkGridTraitsIterators::iter_chunk_indices_and_subsets()`
- **Breaking**: Change `Item` associated type of `[Par]Indices[Into]Iterator` from `ArrayIndices` to `ArrayIndicesTinyVec`
- **Breaking**: Change `Item` associated type of `[Par]ContiguousIndices[Into]Iterator` from `(ArrayIndices, u64)` to `(ArrayIndicesTinyVec, u64)`
- **Breaking**: Change return type `ChunkGridTraits::{array_shape,grid_shape}()` to `&[u64]` instead of `&ArrayShape`
- **Breaking**: Change `ChunkGridPlugin::new()` `create_fn` signature from `fn(&(MetadataV3, ArrayShape))` to `fn(&MetadataV3, &ArrayShape)`

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_chunk_grid-v0.5.1...HEAD
[0.5.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_chunk_grid-v0.5.1
[0.5.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_chunk_grid-v0.5.0
[0.4.1]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_chunk_grid-v0.4.1
[0.4.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_chunk_grid-v0.4.0
[0.3.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_chunk_grid-v0.3.0
[0.2.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_chunk_grid-v0.2.0
[0.1.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_chunk_grid-v0.1.0
