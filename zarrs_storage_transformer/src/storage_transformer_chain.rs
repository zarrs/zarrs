//! A sequence of storage transformers.

#[cfg(any(feature = "sync", feature = "async"))]
use std::sync::Arc;

use derive_more::From;

#[cfg(feature = "async")]
use super::AsyncStorageTransformerTraits;
#[cfg(feature = "sync")]
use super::SyncStorageTransformerTraits;
use super::{StorageTransformer, StorageTransformerCreateError, try_create_storage_transformer};
use zarrs_metadata::v3::MetadataV3;
use zarrs_storage::NodePath;
#[cfg(any(feature = "sync", feature = "async"))]
use zarrs_storage::StorageError;
#[cfg(feature = "async")]
use zarrs_storage::{
    AsyncListableStorage, AsyncReadableStorage, AsyncReadableWritableStorage, AsyncWritableStorage,
};
#[cfg(feature = "sync")]
use zarrs_storage::{
    SyncListableStorage, SyncReadableStorage, SyncReadableWritableStorage, SyncWritableStorage,
};

#[cfg(any(feature = "sync", feature = "async"))]
fn unsupported(transformer: &StorageTransformer, variant: &str) -> StorageError {
    let name = transformer.name_v3().unwrap_or_default();
    StorageError::Unsupported(format!(
        "storage transformer `{name}` does not support {variant} storage"
    ))
}

#[cfg(feature = "sync")]
fn as_sync(
    transformer: &StorageTransformer,
) -> Result<Arc<dyn SyncStorageTransformerTraits>, StorageError> {
    transformer
        .clone()
        .into_sync()
        .ok_or_else(|| unsupported(transformer, "synchronous"))
}

#[cfg(feature = "async")]
fn as_async(
    transformer: &StorageTransformer,
) -> Result<Arc<dyn AsyncStorageTransformerTraits>, StorageError> {
    transformer
        .clone()
        .into_async()
        .ok_or_else(|| unsupported(transformer, "asynchronous"))
}

/// Configuration for a storage transformer chain.
#[derive(Debug, Clone, Default, From)]
pub struct StorageTransformerChain(Vec<StorageTransformer>);

impl StorageTransformerChain {
    /// Create a storage transformer chain from a list of storage transformers.
    #[must_use]
    pub fn new(storage_transformers: Vec<StorageTransformer>) -> Self {
        Self(storage_transformers)
    }

    /// Create a storage transformer chain from configurations.
    ///
    /// # Errors
    /// Returns [`StorageTransformerCreateError`] if there is a configuration issue or attempt to create an unregistered storage transformer.
    pub fn from_metadata(
        metadatas: &[MetadataV3],
        path: &NodePath,
    ) -> Result<Self, StorageTransformerCreateError> {
        let mut storage_transformers = Vec::with_capacity(metadatas.len());
        for metadata in metadatas {
            let storage_transformer = match try_create_storage_transformer(metadata, path) {
                Ok(storage_transformer) => Ok(storage_transformer),
                Err(err) => {
                    if metadata.must_understand() {
                        Err(err)
                    } else {
                        continue;
                    }
                }
            }?;
            storage_transformers.push(storage_transformer);
        }
        Ok(Self(storage_transformers))
    }

    /// Create Zarr V3 metadata for the storage transformer chain.
    ///
    /// # Errors
    /// Returns a [`StorageTransformerCreateError`] if a transformer has no Zarr V3 name.
    pub fn try_metadata(&self) -> Result<Vec<MetadataV3>, StorageTransformerCreateError> {
        self.0
            .iter()
            .map(|storage_transformer| {
                let name = storage_transformer
                    .name_v3()
                    .ok_or_else(|| {
                        StorageTransformerCreateError::other(
                            "storage transformer has no Zarr V3 name",
                        )
                    })?
                    .into_owned();
                Ok(MetadataV3::new_with_configuration(
                    name,
                    storage_transformer.configuration(),
                ))
            })
            .collect()
    }
}

impl StorageTransformerChain {
    #[cfg(feature = "sync")]
    /// Create a readable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub fn create_readable_transformer(
        &self,
        mut storage: SyncReadableStorage,
    ) -> Result<SyncReadableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_sync(transformer)?.create_readable_transformer(storage)?;
        }
        Ok(storage)
    }

    #[cfg(feature = "sync")]
    /// Create a writable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub fn create_writable_transformer(
        &self,
        mut storage: SyncWritableStorage,
    ) -> Result<SyncWritableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_sync(transformer)?.create_writable_transformer(storage)?;
        }
        Ok(storage)
    }

    #[cfg(feature = "sync")]
    /// Create a readable and writable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub fn create_readable_writable_transformer(
        &self,
        mut storage: SyncReadableWritableStorage,
    ) -> Result<SyncReadableWritableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_sync(transformer)?.create_readable_writable_transformer(storage)?;
        }
        Ok(storage)
    }

    #[cfg(feature = "sync")]
    /// Create a listable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub fn create_listable_transformer(
        &self,
        mut storage: SyncListableStorage,
    ) -> Result<SyncListableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_sync(transformer)?.create_listable_transformer(storage)?;
        }
        Ok(storage)
    }

    #[cfg(feature = "async")]
    /// Create an asynchronous readable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub async fn create_async_readable_transformer(
        &self,
        mut storage: AsyncReadableStorage,
    ) -> Result<AsyncReadableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_async(transformer)?
                .create_async_readable_transformer(storage)
                .await?;
        }
        Ok(storage)
    }

    #[cfg(feature = "async")]
    /// Create an asynchronous writable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub async fn create_async_writable_transformer(
        &self,
        mut storage: AsyncWritableStorage,
    ) -> Result<AsyncWritableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_async(transformer)?
                .create_async_writable_transformer(storage)
                .await?;
        }
        Ok(storage)
    }

    #[cfg(feature = "async")]
    /// Create an asynchronous readable and writable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub async fn create_async_readable_writable_transformer(
        &self,
        mut storage: AsyncReadableWritableStorage,
    ) -> Result<AsyncReadableWritableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_async(transformer)?
                .create_async_readable_writable_transformer(storage)
                .await?;
        }
        Ok(storage)
    }

    #[cfg(feature = "async")]
    /// Create an asynchronous listable storage transformer.
    ///
    /// # Errors
    /// Returns an error if creation fails or a transformer does not support this storage variant.
    pub async fn create_async_listable_transformer(
        &self,
        mut storage: AsyncListableStorage,
    ) -> Result<AsyncListableStorage, StorageError> {
        for transformer in &self.0 {
            storage = as_async(transformer)?
                .create_async_listable_transformer(storage)
                .await?;
        }
        Ok(storage)
    }
}
