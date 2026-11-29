//! The chunk key encoding API for the [`zarrs`](https://docs.rs/zarrs/latest/zarrs/index.html) crate.
//!
//! ## Licence
//! `zarrs_chunk_key_encoding` is licensed under either of
//!  - the Apache License, Version 2.0 [LICENSE-APACHE](https://docs.rs/crate/zarrs_chunk_key_encoding/latest/source/LICENCE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0> or
//!  - the MIT license [LICENSE-MIT](https://docs.rs/crate/zarrs_chunk_key_encoding/latest/source/LICENCE-MIT) or <http://opensource.org/licenses/MIT>, at your option.
//!
//! Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

use std::sync::{Arc, LazyLock};

use derive_more::{Deref, From};
use zarrs_metadata::Configuration;
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::{
    ExtensionAliases, ExtensionName, MaybeSend, MaybeSync, Plugin, RuntimePlugin, RuntimeRegistry,
    ZarrVersion, ZarrVersion3,
};

/// A chunk key encoding creation error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum ChunkKeyEncodingCreateError {
    /// The chunk key encoding is not supported.
    #[error("chunk key encoding `{name}` is not supported")]
    Unsupported {
        /// The chunk key encoding name.
        name: String,
    },
    /// The chunk key encoding configuration is invalid.
    #[error("invalid chunk key encoding configuration: {0}")]
    ConfigurationInvalid(#[from] std::sync::Arc<serde_json::Error>),
    /// Other.
    #[error("{_0}")]
    Other(String),
}

impl ChunkKeyEncodingCreateError {
    /// Create a new [`ChunkKeyEncodingCreateError::Other`] from a displayable error or message.
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "taking `impl ToString` by value keeps `.map_err(Self::other)` and string literals ergonomic"
    )]
    pub fn other(error: impl ToString) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<&str> for ChunkKeyEncodingCreateError {
    fn from(error: &str) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<String> for ChunkKeyEncodingCreateError {
    fn from(error: String) -> Self {
        Self::Other(error)
    }
}

/// A chunk key encoding error.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ChunkKeyEncodingError {
    /// The chunk grid indices are incompatible with the chunk key encoding.
    #[error("chunk key encoding is incompatible with {_0} dimensional chunk grid indices: {_1}")]
    IncompatibleDimensionality(usize, String),
    /// Any other error.
    #[error("{_0}")]
    Other(String),
}

impl ChunkKeyEncodingError {
    /// Create a new [`ChunkKeyEncodingError::Other`].
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "taking `impl ToString` by value keeps `.map_err(Self::other)` and string literals ergonomic"
    )]
    pub fn other(error: impl ToString) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<&str> for ChunkKeyEncodingError {
    fn from(error: &str) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<String> for ChunkKeyEncodingError {
    fn from(error: String) -> Self {
        Self::Other(error)
    }
}

/// A chunk key encoding.
#[derive(Debug, Clone, From, Deref)]
pub struct ChunkKeyEncoding(Arc<dyn ChunkKeyEncodingTraits>);

impl<T: ChunkKeyEncodingTraits + 'static> From<Arc<T>> for ChunkKeyEncoding {
    fn from(chunk_key_encoding: Arc<T>) -> Self {
        Self(chunk_key_encoding)
    }
}

/// A chunk key encoding plugin.
#[derive(Deref)]
pub struct ChunkKeyEncodingPlugin(
    Plugin<ChunkKeyEncoding, MetadataV3, ChunkKeyEncodingCreateError>,
);
inventory::collect!(ChunkKeyEncodingPlugin);

impl ChunkKeyEncodingPlugin {
    /// Create a new [`ChunkKeyEncodingPlugin`] for a type implementing [`ExtensionAliases<ZarrVersion3>`].
    pub const fn new<T: ExtensionAliases<ZarrVersion3> + ChunkKeyEncodingTraits>() -> Self {
        Self(Plugin::new(T::matches_name, T::create))
    }
}

/// A runtime chunk key encoding plugin for dynamic registration.
pub type ChunkKeyEncodingRuntimePlugin =
    RuntimePlugin<ChunkKeyEncoding, MetadataV3, ChunkKeyEncodingCreateError>;

/// Global runtime registry for chunk key encoding plugins.
pub static CHUNK_KEY_ENCODING_RUNTIME_REGISTRY: LazyLock<
    RuntimeRegistry<ChunkKeyEncodingRuntimePlugin>,
> = LazyLock::new(RuntimeRegistry::new);

/// A handle to a registered chunk key encoding plugin.
pub type ChunkKeyEncodingRuntimeRegistryHandle = Arc<ChunkKeyEncodingRuntimePlugin>;

/// Register a chunk key encoding plugin at runtime.
///
/// Runtime-registered plugins take precedence over compile-time registered plugins.
///
/// # Returns
/// A handle that can be used to unregister the plugin later.
pub fn register_chunk_key_encoding(
    plugin: ChunkKeyEncodingRuntimePlugin,
) -> ChunkKeyEncodingRuntimeRegistryHandle {
    CHUNK_KEY_ENCODING_RUNTIME_REGISTRY.register(plugin)
}

/// Unregister a runtime chunk key encoding plugin.
///
/// # Returns
/// `true` if the plugin was found and removed, `false` otherwise.
pub fn unregister_chunk_key_encoding(handle: &ChunkKeyEncodingRuntimeRegistryHandle) -> bool {
    CHUNK_KEY_ENCODING_RUNTIME_REGISTRY.unregister(handle)
}

impl ExtensionName for ChunkKeyEncoding {
    fn name(&self, version: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        self.0.name(version)
    }
}

impl ChunkKeyEncoding {
    /// Create a chunk key encoding.
    pub fn new<T: ChunkKeyEncodingTraits + 'static>(chunk_key_encoding: T) -> Self {
        let chunk_key_encoding: Arc<dyn ChunkKeyEncodingTraits> = Arc::new(chunk_key_encoding);
        chunk_key_encoding.into()
    }

    /// Create the metadata for the chunk key encoding.
    ///
    /// # Panics
    ///
    /// Panics if the chunk key encoding has no name for V3.
    #[must_use]
    pub fn metadata(&self) -> MetadataV3 {
        let name = self
            .name_v3()
            .expect("chunk key encoding must have a V3 name");
        let configuration = self.0.configuration();
        if configuration.is_empty() {
            MetadataV3::new(name.into_owned())
        } else {
            MetadataV3::new_with_configuration(name.into_owned(), configuration)
        }
    }

    /// Create a chunk key encoding from metadata.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkKeyEncodingCreateError`] if the metadata is invalid or not associated with a registered chunk key encoding plugin.
    pub fn from_metadata(metadata: &MetadataV3) -> Result<Self, ChunkKeyEncodingCreateError> {
        let name = metadata.name();

        // Check runtime registry first (higher priority)
        {
            let result = CHUNK_KEY_ENCODING_RUNTIME_REGISTRY.with_plugins(|plugins| {
                for plugin in plugins {
                    if plugin.match_name(name) {
                        return Some(plugin.create(metadata));
                    }
                }
                None
            });
            if let Some(result) = result {
                return result;
            }
        }

        // Fall back to compile-time registered plugins
        for plugin in inventory::iter::<ChunkKeyEncodingPlugin> {
            if plugin.match_name(name) {
                return plugin.create(metadata);
            }
        }
        Err(ChunkKeyEncodingCreateError::Unsupported {
            name: name.to_string(),
        })
    }
}

impl<T> From<T> for ChunkKeyEncoding
where
    T: ChunkKeyEncodingTraits + 'static,
{
    fn from(chunk_key_encoding: T) -> Self {
        Self::new(chunk_key_encoding)
    }
}

/// Chunk key encoding traits.
pub trait ChunkKeyEncodingTraits: ExtensionName + core::fmt::Debug + MaybeSend + MaybeSync {
    /// Create a chunk key encoding from Zarr V3 metadata.
    ///
    /// # Errors
    /// Returns [`ChunkKeyEncodingCreateError`] if the plugin cannot be created.
    fn create(metadata: &MetadataV3) -> Result<ChunkKeyEncoding, ChunkKeyEncodingCreateError>
    where
        Self: Sized;

    /// The configuration of the chunk key encoding.
    fn configuration(&self) -> Configuration;

    /// Encode chunk grid indices (grid cell coordinates) into a chunk key.
    ///
    /// The returned key is relative to the array path, and is combined with it to form a store key.
    /// It must not start or end with `/`, or contain `//`.
    ///
    /// # Errors
    /// Returns a [`ChunkKeyEncodingError`] if `chunk_grid_indices` cannot be encoded,
    /// such as if they are incompatible with the dimensionality of the chunk key encoding.
    fn encode(&self, chunk_grid_indices: &[u64]) -> Result<String, ChunkKeyEncodingError>;

    /// Encode chunk grid indices (grid cell coordinates) into a chunk key and append it to `key`.
    ///
    /// `key` can already contain the array path, allowing the store key to be built directly
    /// in one allocation. The default implementation appends the key returned by
    /// [`encode`](ChunkKeyEncodingTraits::encode).
    ///
    /// # Errors
    /// Returns a [`ChunkKeyEncodingError`] if `chunk_grid_indices` cannot be encoded.
    fn encode_into(
        &self,
        chunk_grid_indices: &[u64],
        key: &mut String,
    ) -> Result<(), ChunkKeyEncodingError> {
        key.push_str(&self.encode(chunk_grid_indices)?);
        Ok(())
    }
}
