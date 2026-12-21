#![allow(missing_docs)]

use std::error::Error;
use std::sync::Arc;

#[cfg(feature = "async")]
use zarrs::array::storage_transformer::AsyncStorageTransformerTraits;
use zarrs::array::storage_transformer::{
    StorageTransformer, StorageTransformerChain, StorageTransformerCreateError,
    StorageTransformerPlugin, StorageTransformerTraits, SyncStorageTransformerTraits,
};
use zarrs::array::{Array, ArrayBuilder, ArrayCreateError, data_type};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::node::{NodePath, meta_key_v3};
use zarrs::plugin::{ExtensionName, ZarrVersion};
use zarrs::storage::store::MemoryStore;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncListableStorage, AsyncReadableStorage, AsyncReadableWritableStorage, AsyncWritableStorage,
};
use zarrs::storage::{
    StorageError, SyncListableStorage, SyncReadableStorage, SyncReadableWritableStorage,
    SyncWritableStorage, SyncWritableStorageTraits,
};

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Debug)]
struct UnnamedStorageTransformer;

impl ExtensionName for UnnamedStorageTransformer {
    fn name(&self, _: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        None
    }
}

impl StorageTransformerTraits for UnnamedStorageTransformer {
    fn create(
        _: &MetadataV3,
        _: &NodePath,
    ) -> Result<StorageTransformer, StorageTransformerCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }
}

#[test]
fn unnamed_storage_transformer_fails_when_built() {
    let chain = StorageTransformerChain::new(vec![Arc::new(UnnamedStorageTransformer)]);
    assert!(matches!(
        chain.try_metadata(),
        Err(StorageTransformerCreateError::Other(ref message)) if message.contains("no Zarr V3 name")
    ));
    let mut builder = ArrayBuilder::new([4], [2], data_type::uint8(), 0u8);
    builder.storage_transformers(chain);
    assert!(matches!(
        builder.build_metadata(),
        Err(ArrayCreateError::StorageTransformersCreateError(
            StorageTransformerCreateError::Other(ref message)
        )) if message.contains("no Zarr V3 name")
    ));
}

zarrs::plugin::impl_extension_aliases!(UnusableStorageTransformer,
    v3: "zarrs.test_unusable", []
);

inventory::submit! {
    StorageTransformerPlugin::new::<UnusableStorageTransformer>()
}

/// A storage transformer that cannot create a transformed storage.
///
/// Any operation that goes through the storage transformers of an array fails.
#[derive(Debug)]
struct UnusableStorageTransformer;

fn unusable() -> StorageError {
    StorageError::Other("the storage transformer is unusable".to_string())
}

impl StorageTransformerTraits for UnusableStorageTransformer {
    fn create(
        _metadata: &MetadataV3,
        _path: &NodePath,
    ) -> Result<StorageTransformer, StorageTransformerCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn into_sync(self: Arc<Self>) -> Option<Arc<dyn SyncStorageTransformerTraits>> {
        Some(self)
    }

    #[cfg(feature = "async")]
    fn into_async(self: Arc<Self>) -> Option<Arc<dyn AsyncStorageTransformerTraits>> {
        Some(self)
    }
}

impl SyncStorageTransformerTraits for UnusableStorageTransformer {
    fn create_readable_transformer(
        self: Arc<Self>,
        _storage: SyncReadableStorage,
    ) -> Result<SyncReadableStorage, StorageError> {
        Err(unusable())
    }

    fn create_writable_transformer(
        self: Arc<Self>,
        _storage: SyncWritableStorage,
    ) -> Result<SyncWritableStorage, StorageError> {
        Err(unusable())
    }

    fn create_readable_writable_transformer(
        self: Arc<Self>,
        _storage: SyncReadableWritableStorage,
    ) -> Result<SyncReadableWritableStorage, StorageError> {
        Err(unusable())
    }

    fn create_listable_transformer(
        self: Arc<Self>,
        _storage: SyncListableStorage,
    ) -> Result<SyncListableStorage, StorageError> {
        Err(unusable())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncStorageTransformerTraits for UnusableStorageTransformer {
    async fn create_async_readable_transformer(
        self: Arc<Self>,
        _storage: AsyncReadableStorage,
    ) -> Result<AsyncReadableStorage, StorageError> {
        Err(unusable())
    }

    async fn create_async_writable_transformer(
        self: Arc<Self>,
        _storage: AsyncWritableStorage,
    ) -> Result<AsyncWritableStorage, StorageError> {
        Err(unusable())
    }

    async fn create_async_readable_writable_transformer(
        self: Arc<Self>,
        _storage: AsyncReadableWritableStorage,
    ) -> Result<AsyncReadableWritableStorage, StorageError> {
        Err(unusable())
    }

    async fn create_async_listable_transformer(
        self: Arc<Self>,
        _storage: AsyncListableStorage,
    ) -> Result<AsyncListableStorage, StorageError> {
        Err(unusable())
    }
}

zarrs::plugin::impl_extension_aliases!(SyncOnlyStorageTransformer,
    v3: "zarrs.test_sync_only", []
);

/// A pass-through storage transformer that only supports synchronous storage.
#[derive(Debug)]
struct SyncOnlyStorageTransformer;

impl StorageTransformerTraits for SyncOnlyStorageTransformer {
    fn create(
        _metadata: &MetadataV3,
        _path: &NodePath,
    ) -> Result<StorageTransformer, StorageTransformerCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn into_sync(self: Arc<Self>) -> Option<Arc<dyn SyncStorageTransformerTraits>> {
        Some(self)
    }
}

impl SyncStorageTransformerTraits for SyncOnlyStorageTransformer {
    fn create_readable_transformer(
        self: Arc<Self>,
        storage: SyncReadableStorage,
    ) -> Result<SyncReadableStorage, StorageError> {
        Ok(storage)
    }

    fn create_writable_transformer(
        self: Arc<Self>,
        storage: SyncWritableStorage,
    ) -> Result<SyncWritableStorage, StorageError> {
        Ok(storage)
    }

    fn create_readable_writable_transformer(
        self: Arc<Self>,
        storage: SyncReadableWritableStorage,
    ) -> Result<SyncReadableWritableStorage, StorageError> {
        Ok(storage)
    }

    fn create_listable_transformer(
        self: Arc<Self>,
        storage: SyncListableStorage,
    ) -> Result<SyncListableStorage, StorageError> {
        Ok(storage)
    }
}

fn sync_only_chain() -> StorageTransformerChain {
    StorageTransformerChain::new(vec![Arc::new(SyncOnlyStorageTransformer)])
}

#[test]
fn sync_only_storage_transformer() -> TestResult {
    let store = Arc::new(MemoryStore::default());
    sync_only_chain().create_readable_writable_transformer(store)?;
    Ok(())
}

#[cfg(feature = "async")]
#[tokio::test]
async fn sync_only_storage_transformer_rejects_async_storage() {
    let store = Arc::new(MemoryStore::default());
    let result = sync_only_chain()
        .create_async_readable_writable_transformer(store)
        .await;
    assert!(matches!(
        result,
        Err(StorageError::Unsupported(message)) if message.contains("zarrs.test_sync_only")
    ));
}

fn array_builder() -> ArrayBuilder {
    let mut builder = ArrayBuilder::new(vec![4, 4], vec![2, 2], data_type::uint8(), 0u8);
    builder.storage_transformers(StorageTransformerChain::new(vec![Arc::new(
        UnusableStorageTransformer,
    )]));
    builder
}

/// All array I/O goes through the storage transformers of an array, including storing and erasing
/// metadata. The exception is reading metadata in `Array::[async_]open`, because the storage
/// transformers of an array are only known after its metadata is read.
#[test]
fn metadata_uses_storage_transformers() -> TestResult {
    let store = Arc::new(MemoryStore::default());
    let array = array_builder().build(store.clone(), "/array")?;
    assert!(array.store_metadata().is_err());

    let key = meta_key_v3(array.path());
    store.set(&key, serde_json::to_vec(array.metadata())?.into())?;
    let opened = Array::open(store.clone(), "/array")?;
    assert_eq!(
        opened.storage_transformers().try_metadata()?,
        array.storage_transformers().try_metadata()?
    );

    assert!(opened.erase_metadata().is_err());
    Array::open(store, "/array")?;
    Ok(())
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_metadata_uses_storage_transformers() -> TestResult {
    use zarrs::storage::AsyncWritableStorageTraits;

    let store = Arc::new(zarrs::storage::store::MemoryStore::new());
    let array = array_builder().build(store.clone(), "/array")?;
    assert!(array.async_store_metadata().await.is_err());

    let key = meta_key_v3(array.path());
    AsyncWritableStorageTraits::set(&store, &key, serde_json::to_vec(array.metadata())?.into())
        .await?;
    let opened = Array::async_open(store.clone(), "/array").await?;
    assert_eq!(
        opened.storage_transformers().try_metadata()?,
        array.storage_transformers().try_metadata()?
    );

    assert!(opened.async_erase_metadata().await.is_err());
    Array::async_open(store, "/array").await?;
    Ok(())
}
