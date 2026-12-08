//! The `default` chunk key encoding.

use std::sync::Arc;

use zarrs_chunk_key_encoding::{
    ChunkKeyEncoding, ChunkKeyEncodingCreateError, ChunkKeyEncodingError, ChunkKeyEncodingPlugin,
    ChunkKeyEncodingTraits,
};
use zarrs_metadata::v3::MetadataV3;
use zarrs_metadata::{ChunkKeySeparator, Configuration};
pub use zarrs_metadata_ext::chunk_key_encoding::default::DefaultChunkKeyEncodingConfiguration;

zarrs_plugin::impl_extension_aliases!(DefaultChunkKeyEncoding, v3: "default");

// Register the chunk key encoding.
inventory::submit! {
    ChunkKeyEncodingPlugin::new::<DefaultChunkKeyEncoding>()
}

/// A `default` chunk key encoding.
///
/// The key for a chunk with grid index (k, j, i, …) is formed by taking the initial prefix c, and appending for each dimension:
/// - the separator character, followed by,
/// - the ASCII decimal string representation of the chunk index within that dimension.
///
/// See <https://zarr-specs.readthedocs.io/en/latest/v3/chunk-key-encodings/default/index.html>.
#[derive(Debug, Clone)]
pub struct DefaultChunkKeyEncoding {
    separator: ChunkKeySeparator,
}

impl DefaultChunkKeyEncoding {
    /// Create a new `default` chunk key encoding with separator `separator`.
    #[must_use]
    pub const fn new(separator: ChunkKeySeparator) -> Self {
        Self { separator }
    }

    /// Create a new `default` chunk key encoding with separator `.`.
    #[must_use]
    pub const fn new_dot() -> Self {
        Self {
            separator: ChunkKeySeparator::Dot,
        }
    }

    /// Create a new `default` chunk key encoding with separator `/`.
    #[must_use]
    pub const fn new_slash() -> Self {
        Self {
            separator: ChunkKeySeparator::Slash,
        }
    }
}

impl Default for DefaultChunkKeyEncoding {
    /// Create a `default` chunk key encoding with default separator: `/`.
    fn default() -> Self {
        Self {
            separator: ChunkKeySeparator::Slash,
        }
    }
}

impl ChunkKeyEncodingTraits for DefaultChunkKeyEncoding {
    fn create(metadata: &MetadataV3) -> Result<ChunkKeyEncoding, ChunkKeyEncodingCreateError> {
        let configuration: DefaultChunkKeyEncodingConfiguration =
            metadata.to_typed_configuration()?;
        let default = DefaultChunkKeyEncoding::new(configuration.separator);
        Ok(Arc::new(default))
    }

    fn configuration(&self) -> Configuration {
        DefaultChunkKeyEncodingConfiguration {
            separator: self.separator,
        }
        .into()
    }

    fn encode(&self, chunk_grid_indices: &[u64]) -> Result<String, ChunkKeyEncodingError> {
        Ok(super::join_chunk_key(
            "c",
            chunk_grid_indices,
            self.separator,
            "",
        ))
    }

    fn encode_into(
        &self,
        chunk_grid_indices: &[u64],
        key: &mut String,
    ) -> Result<(), ChunkKeyEncodingError> {
        key.reserve(super::chunk_key_capacity("c", chunk_grid_indices, ""));
        super::push_chunk_key(key, "c", chunk_grid_indices, self.separator, "");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{NodePath, data_key};
    use zarrs_storage::StoreKey;

    #[test]
    fn slash_nd() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultChunkKeyEncoding::new_slash());
        let key = data_key(
            &NodePath::root(),
            &chunk_key_encoding.encode(&[1, 23, 45]).unwrap(),
        )
        .unwrap();
        assert_eq!(key, StoreKey::new("c/1/23/45").unwrap());
    }

    #[test]
    fn dot_nd() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultChunkKeyEncoding::new_dot());
        let key = data_key(
            &NodePath::root(),
            &chunk_key_encoding.encode(&[1, 23, 45]).unwrap(),
        )
        .unwrap();
        assert_eq!(key, StoreKey::new("c.1.23.45").unwrap());
    }

    #[test]
    fn slash_scalar() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultChunkKeyEncoding::new_slash());
        let key = data_key(&NodePath::root(), &chunk_key_encoding.encode(&[]).unwrap()).unwrap();
        assert_eq!(key, StoreKey::new("c").unwrap());
    }

    #[test]
    fn dot_scalar() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultChunkKeyEncoding::new_dot());
        let key = data_key(&NodePath::root(), &chunk_key_encoding.encode(&[]).unwrap()).unwrap();
        assert_eq!(key, StoreKey::new("c").unwrap());
    }
}
