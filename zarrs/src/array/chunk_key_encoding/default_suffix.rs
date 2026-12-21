//! The `default_suffix` chunk key encoding.

use std::sync::Arc;

use derive_more::Display;
use serde::{Deserialize, Serialize};

use zarrs_chunk_key_encoding::{
    ChunkKeyEncoding, ChunkKeyEncodingCreateError, ChunkKeyEncodingError, ChunkKeyEncodingPlugin,
    ChunkKeyEncodingTraits,
};
use zarrs_metadata::v3::MetadataV3;
use zarrs_metadata::{ChunkKeySeparator, Configuration, ConfigurationSerialize};

/// Configuration parameters for a `default_suffix` chunk key encoding.
// TODO: move to zarrs_metadata_ex on stabilisation
#[derive(Serialize, Deserialize, Clone, Eq, PartialEq, Debug, Display)]
#[serde(deny_unknown_fields)]
#[display("{}", serde_json::to_string(self).unwrap_or_default())]
pub struct DefaultSuffixChunkKeyEncodingConfiguration {
    /// The chunk key separator.
    #[serde(default = "default_separator")]
    pub separator: ChunkKeySeparator,
    /// The chunk key suffix.
    pub suffix: String,
}

impl ConfigurationSerialize for DefaultSuffixChunkKeyEncodingConfiguration {}

const fn default_separator() -> ChunkKeySeparator {
    ChunkKeySeparator::Slash
}

zarrs_plugin::impl_extension_aliases!(DefaultSuffixChunkKeyEncoding,
    v3: "zarrs.default_suffix", []
);

// Register the chunk key encoding.
inventory::submit! {
    ChunkKeyEncodingPlugin::new::<DefaultSuffixChunkKeyEncoding>()
}

/// A `default_suffix` chunk key encoding.
///
/// <div class="warning">
/// This chunk key encoding is experimental and may be incompatible with other Zarr V3 implementations.
/// </div>
///
/// This matches the functionality of the `default` chunk key encoding, but a suffix is appended to each key.
#[derive(Debug, Clone)]
pub struct DefaultSuffixChunkKeyEncoding {
    separator: ChunkKeySeparator,
    suffix: String,
}

impl DefaultSuffixChunkKeyEncoding {
    /// Create a new `default_suffix` chunk key encoding.
    #[must_use]
    pub const fn new(separator: ChunkKeySeparator, suffix: String) -> Self {
        Self { separator, suffix }
    }
}

impl ChunkKeyEncodingTraits for DefaultSuffixChunkKeyEncoding {
    fn create(metadata: &MetadataV3) -> Result<ChunkKeyEncoding, ChunkKeyEncodingCreateError> {
        crate::warn_experimental_extension(metadata.name(), "chunk key encoding");
        let configuration: DefaultSuffixChunkKeyEncodingConfiguration =
            metadata.to_typed_configuration()?;
        let default =
            DefaultSuffixChunkKeyEncoding::new(configuration.separator, configuration.suffix);
        Ok(Arc::new(default))
    }

    fn configuration(&self) -> Configuration {
        DefaultSuffixChunkKeyEncodingConfiguration {
            separator: self.separator,
            suffix: self.suffix.clone(),
        }
        .into()
    }

    fn encode(&self, chunk_grid_indices: &[u64]) -> Result<String, ChunkKeyEncodingError> {
        Ok(super::join_chunk_key(
            "c",
            chunk_grid_indices,
            self.separator,
            &self.suffix,
        ))
    }

    fn encode_into(
        &self,
        chunk_grid_indices: &[u64],
        key: &mut String,
    ) -> Result<(), ChunkKeyEncodingError> {
        key.reserve(super::chunk_key_capacity(
            "c",
            chunk_grid_indices,
            &self.suffix,
        ));
        super::push_chunk_key(key, "c", chunk_grid_indices, self.separator, &self.suffix);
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
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultSuffixChunkKeyEncoding::new(
            ChunkKeySeparator::Slash,
            ".tiff".to_string(),
        ));
        let key = data_key(
            &NodePath::root(),
            &chunk_key_encoding.encode(&[1, 23, 45]).unwrap(),
        )
        .unwrap();
        assert_eq!(key, StoreKey::new("c/1/23/45.tiff").unwrap());
    }

    #[test]
    fn dot_nd() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultSuffixChunkKeyEncoding::new(
            ChunkKeySeparator::Dot,
            ".tiff".to_string(),
        ));
        let key = data_key(
            &NodePath::root(),
            &chunk_key_encoding.encode(&[1, 23, 45]).unwrap(),
        )
        .unwrap();
        assert_eq!(key, StoreKey::new("c.1.23.45.tiff").unwrap());
    }

    #[test]
    fn slash_scalar() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultSuffixChunkKeyEncoding::new(
            ChunkKeySeparator::Slash,
            ".tiff".to_string(),
        ));
        let key = data_key(&NodePath::root(), &chunk_key_encoding.encode(&[]).unwrap()).unwrap();
        assert_eq!(key, StoreKey::new("c.tiff").unwrap());
    }

    #[test]
    fn dot_scalar() {
        let chunk_key_encoding: ChunkKeyEncoding = Arc::new(DefaultSuffixChunkKeyEncoding::new(
            ChunkKeySeparator::Dot,
            ".tiff".to_string(),
        ));
        let key = data_key(&NodePath::root(), &chunk_key_encoding.encode(&[]).unwrap()).unwrap();
        assert_eq!(key, StoreKey::new("c.tiff").unwrap());
    }
}
