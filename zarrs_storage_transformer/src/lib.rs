//! The storage transformer API for the [`zarrs`](https://docs.rs/zarrs/latest/zarrs/index.html) crate.
//!
//! A Zarr storage transformer modifies a request to read or write data before passing that request to a following storage transformer or store.
//! A [`StorageTransformerChain`] represents a sequence of storage transformers.
//! A storage transformer chain and individual storage transformers all have the same interface as a [store](zarrs_storage::store).
//!
//! See <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#storage-transformers>.
//!
//! ## Implementing a storage transformer
//! Implement [`StorageTransformerTraits`], plus `SyncStorageTransformerTraits` (`sync` feature) and/or `AsyncStorageTransformerTraits` (`async` feature) for each supported variant, and return `Some(self)` from the matching `into_sync` / `into_async` method.
//! A storage transformer chain fails with [`zarrs_storage::StorageError::Unsupported`] on storage of a variant that one of its transformers does not support.
//!
//! Implement `AsyncStorageTransformerTraits` with `#[maybe_send_sync::async_trait]`.
//! This requires a direct dependency on [`maybe_send_sync`](https://docs.rs/maybe_send_sync) with the `async_trait` feature.
//! If sync or async support is optional in your crate, gate that implementation and the `into_sync` / `into_async` override behind a feature of your crate that enables `zarrs_storage_transformer/sync` / `zarrs_storage_transformer/async`.
//! These methods have default implementations returning [`None`] so that enabling either feature does not break implementations that do not support that variant; forgetting the override is only detected at runtime.
//!
//! ## Licence
//! `zarrs_storage_transformer` is licensed under either of
//!  - the Apache License, Version 2.0 [LICENSE-APACHE](https://docs.rs/crate/zarrs_storage_transformer/latest/source/LICENCE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0> or
//!  - the MIT license [LICENSE-MIT](https://docs.rs/crate/zarrs_storage_transformer/latest/source/LICENCE-MIT) or <http://opensource.org/licenses/MIT>, at your option.
//!
//! Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "async")]
pub mod async_prelude;
pub mod prelude;
#[cfg(feature = "sync")]
pub mod sync_prelude;

mod storage_transformer_chain;
use std::sync::{Arc, LazyLock};

pub use storage_transformer_chain::StorageTransformerChain;
use zarrs_metadata::Configuration;
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::{
    ExtensionAliases, ExtensionName, Plugin2, RuntimePlugin2, RuntimeRegistry, ZarrVersion3,
};
#[cfg(any(feature = "sync", feature = "async"))]
use zarrs_storage::StorageError;
#[cfg(feature = "async")]
use zarrs_storage::{
    AsyncListableStorage, AsyncReadableStorage, AsyncReadableWritableStorage, AsyncWritableStorage,
};
use zarrs_storage::{MaybeSend, MaybeSync, NodePath};
#[cfg(feature = "sync")]
use zarrs_storage::{
    SyncListableStorage, SyncReadableStorage, SyncReadableWritableStorage, SyncWritableStorage,
};

/// A storage transformer creation error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum StorageTransformerCreateError {
    /// The storage transformer is not supported.
    #[error("storage transformer `{name}` is not supported")]
    Unsupported {
        /// The storage transformer name.
        name: String,
    },
    /// The storage transformer configuration is invalid.
    #[error("invalid storage transformer configuration: {0}")]
    ConfigurationInvalid(#[from] std::sync::Arc<serde_json::Error>),
    /// Other.
    #[error("{_0}")]
    Other(String),
}

impl StorageTransformerCreateError {
    /// Create a new [`StorageTransformerCreateError::Other`] from a displayable error or message.
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "taking `impl ToString` by value keeps `.map_err(Self::other)` and string literals ergonomic"
    )]
    pub fn other(error: impl ToString) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<&str> for StorageTransformerCreateError {
    fn from(error: &str) -> Self {
        Self::Other(error.to_string())
    }
}

impl From<String> for StorageTransformerCreateError {
    fn from(error: String) -> Self {
        Self::Other(error)
    }
}

/// An [`Arc`] wrapped storage transformer.
pub type StorageTransformer = Arc<dyn StorageTransformerTraits>;

/// A storage transformer plugin.
#[derive(derive_more::Deref)]
pub struct StorageTransformerPlugin(
    Plugin2<StorageTransformer, MetadataV3, NodePath, StorageTransformerCreateError>,
);
inventory::collect!(StorageTransformerPlugin);

impl StorageTransformerPlugin {
    /// Create a new [`StorageTransformerPlugin`] for a type implementing [`ExtensionAliases<ZarrVersion3>`] and [`StorageTransformerTraits`].
    pub const fn new<T: ExtensionAliases<ZarrVersion3> + StorageTransformerTraits>() -> Self {
        Self(Plugin2::new(T::matches_name, T::create))
    }
}

/// A runtime storage transformer plugin for dynamic registration.
pub type StorageTransformerRuntimePlugin =
    RuntimePlugin2<StorageTransformer, MetadataV3, NodePath, StorageTransformerCreateError>;

/// Global runtime registry for storage transformer plugins.
pub static STORAGE_TRANSFORMER_RUNTIME_REGISTRY: LazyLock<
    RuntimeRegistry<StorageTransformerRuntimePlugin>,
> = LazyLock::new(RuntimeRegistry::new);

/// A handle to a registered storage transformer plugin.
pub type StorageTransformerRuntimeRegistryHandle = Arc<StorageTransformerRuntimePlugin>;

/// Register a storage transformer plugin at runtime.
///
/// Runtime-registered plugins take precedence over compile-time registered plugins.
///
/// # Returns
/// A handle that can be used to unregister the plugin later.
pub fn register_storage_transformer(
    plugin: StorageTransformerRuntimePlugin,
) -> StorageTransformerRuntimeRegistryHandle {
    STORAGE_TRANSFORMER_RUNTIME_REGISTRY.register(plugin)
}

/// Unregister a runtime storage transformer plugin.
///
/// # Returns
/// `true` if the plugin was found and removed, `false` otherwise.
pub fn unregister_storage_transformer(handle: &StorageTransformerRuntimeRegistryHandle) -> bool {
    STORAGE_TRANSFORMER_RUNTIME_REGISTRY.unregister(handle)
}

/// Create a storage transformer from metadata.
///
/// # Errors
///
/// Returns [`StorageTransformerCreateError`] if the metadata is invalid or not associated with a registered storage transformer plugin.
pub fn try_create_storage_transformer(
    metadata: &MetadataV3,
    path: &NodePath,
) -> Result<StorageTransformer, StorageTransformerCreateError> {
    let name = metadata.name();

    // Check runtime registry first (higher priority)
    {
        let result = STORAGE_TRANSFORMER_RUNTIME_REGISTRY.with_plugins(|plugins| {
            for plugin in plugins {
                if plugin.match_name(name) {
                    return Some(plugin.create(metadata, path));
                }
            }
            None
        });
        if let Some(result) = result {
            return result;
        }
    }

    // Fall back to compile-time registered plugins
    for plugin in inventory::iter::<StorageTransformerPlugin> {
        if plugin.match_name(name) {
            return plugin.create(metadata, path);
        }
    }
    Err(StorageTransformerCreateError::Unsupported {
        name: name.to_string(),
    })
}

/// A storage transformer extension (Zarr V3 only).
///
/// Synchronous and asynchronous support is implemented separately with `SyncStorageTransformerTraits` (`sync` feature) and `AsyncStorageTransformerTraits` (`async` feature).
/// Implement `into_sync` / `into_async` to return `Some(self)` for each supported variant.
pub trait StorageTransformerTraits:
    ExtensionName + core::fmt::Debug + MaybeSend + MaybeSync
{
    /// Create a storage transformer from metadata and path.
    ///
    /// # Errors
    /// Returns [`StorageTransformerCreateError`] if the plugin cannot be created.
    fn create(
        metadata: &MetadataV3,
        path: &NodePath,
    ) -> Result<StorageTransformer, StorageTransformerCreateError>
    where
        Self: Sized;

    /// Create configuration.
    fn configuration(&self) -> Configuration;

    /// Return this storage transformer as a [`SyncStorageTransformerTraits`] if it supports synchronous storage.
    ///
    /// The default implementation returns [`None`].
    #[cfg(feature = "sync")]
    fn into_sync(self: Arc<Self>) -> Option<Arc<dyn SyncStorageTransformerTraits>> {
        None
    }

    /// Return this storage transformer as an [`AsyncStorageTransformerTraits`] if it supports asynchronous storage.
    ///
    /// The default implementation returns [`None`].
    #[cfg(feature = "async")]
    fn into_async(self: Arc<Self>) -> Option<Arc<dyn AsyncStorageTransformerTraits>> {
        None
    }
}

/// Synchronous storage transformer methods.
#[cfg(feature = "sync")]
pub trait SyncStorageTransformerTraits: StorageTransformerTraits {
    /// Create a readable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    fn create_readable_transformer(
        self: Arc<Self>,
        storage: SyncReadableStorage,
    ) -> Result<SyncReadableStorage, StorageError>;

    /// Create a writable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    fn create_writable_transformer(
        self: Arc<Self>,
        storage: SyncWritableStorage,
    ) -> Result<SyncWritableStorage, StorageError>;

    /// Create a readable and writable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    fn create_readable_writable_transformer(
        self: Arc<Self>,
        storage: SyncReadableWritableStorage,
    ) -> Result<SyncReadableWritableStorage, StorageError>;

    /// Create a listable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    fn create_listable_transformer(
        self: Arc<Self>,
        storage: SyncListableStorage,
    ) -> Result<SyncListableStorage, StorageError>;
}

/// Asynchronous storage transformer methods.
#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
pub trait AsyncStorageTransformerTraits: StorageTransformerTraits {
    /// Create an asynchronous readable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    async fn create_async_readable_transformer(
        self: Arc<Self>,
        storage: AsyncReadableStorage,
    ) -> Result<AsyncReadableStorage, StorageError>;

    /// Create an asynchronous writable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    async fn create_async_writable_transformer(
        self: Arc<Self>,
        storage: AsyncWritableStorage,
    ) -> Result<AsyncWritableStorage, StorageError>;

    /// Create an asynchronous readable and writable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    async fn create_async_readable_writable_transformer(
        self: Arc<Self>,
        storage: AsyncReadableWritableStorage,
    ) -> Result<AsyncReadableWritableStorage, StorageError>;

    /// Create an asynchronous listable transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails.
    async fn create_async_listable_transformer(
        self: Arc<Self>,
        storage: AsyncListableStorage,
    ) -> Result<AsyncListableStorage, StorageError>;
}
