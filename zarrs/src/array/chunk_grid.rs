//! Zarr chunk grids.
//!
//! See <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-grids>.
//!
//! A [`ChunkGrid`](zarrs_chunk_grid::ChunkGrid) is an [`Arc`](std::sync::Arc) wrapped [`ChunkGridTraits`] implementation.
//! Chunk grids are Zarr extension points and they can be registered through [`inventory`] as a [`ChunkGridPlugin`](zarrs_chunk_grid::ChunkGridPlugin).
//!
#![doc = include_str!("../../doc/status/chunk_grids.md")]

pub mod rectangular;
pub mod rectilinear;
pub mod regular;
pub mod regular_bounded;
pub(crate) mod repeat;

pub use rectangular::*;
pub use rectilinear::*;
pub use regular::*;
pub use regular_bounded::*;

/// Re-export the `zarrs_chunk_grid` API.
///
/// The API is mostly useful to implementors of custom chunk grids.
/// Users can import less used types (e.g. errors) from this crate if needed.
pub use zarrs_chunk_grid as api;

use zarrs_chunk_grid::{ChunkGridCreateError, ChunkGridTraits};
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::ZarrVersion;

pub(super) fn chunk_grid_metadata(
    chunk_grid: &dyn ChunkGridTraits,
) -> Result<MetadataV3, ChunkGridCreateError> {
    let name = chunk_grid
        .name(ZarrVersion::V3)
        .ok_or_else(|| ChunkGridCreateError::other("chunk grid has no Zarr V3 name"))?;
    Ok(super::extension_metadata(
        name.into_owned(),
        chunk_grid.configuration(),
    ))
}

#[cfg(test)]
mod tests {
    use super::chunk_grid_metadata;
    use crate::array::{ChunkGrid, ChunkGridExt};
    use zarrs_metadata::v3::MetadataV3;

    #[test]
    fn chunk_grid_configuration_regular() {
        let json = r#"
    {
        "name": "regular",
        "configuration": {
            "chunk_shape": [5, 20, 400]
        }
    }"#;
        let metadata = serde_json::from_str::<MetadataV3>(json).unwrap();
        let grid = ChunkGrid::from_metadata(&metadata, &[400, 400, 400]).unwrap();
        assert_eq!(chunk_grid_metadata(grid.as_ref()).unwrap(), metadata);
    }

    #[test]
    fn chunk_grid_configuration_rectangular() {
        let json = r#"
    {
        "name": "rectangular",
        "configuration": {
            "chunk_shape": [[5, 5, 5, 15, 15, 20, 35], 10]
        }
    }"#;
        let metadata = serde_json::from_str::<MetadataV3>(json).unwrap();
        let grid = ChunkGrid::from_metadata(&metadata, &[100, 100]).unwrap();
        assert_eq!(chunk_grid_metadata(grid.as_ref()).unwrap(), metadata);
    }
}
