use std::sync::Arc;

use super::byte_range::{ByteRange, ByteRangeIterator};
#[cfg(feature = "async")]
use super::{
    AsyncListableStorageTraits, AsyncMaybePartialValues, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits,
};
use super::{
    MaybeBytes, StorageError, StoreKey, StorePrefix, SyncListableStorageTraits,
    SyncMaybePartialValues, SyncReadableStorageTraits, SyncWritableStorageTraits,
};
use crate::OffsetBytesIterator;

/// A storage handle.
///
/// This is a handle to borrowed storage which can be owned and cloned, even if the storage it references is unsized.
#[derive(Clone)]
pub struct StorageHandle<TStorage: ?Sized>(Arc<TStorage>);

impl<TStorage: ?Sized> StorageHandle<TStorage> {
    /// Create a new storage handle.
    pub const fn new(storage: Arc<TStorage>) -> Self {
        Self(storage)
    }
}

impl<TStorage: ?Sized + SyncReadableStorageTraits> SyncReadableStorageTraits
    for StorageHandle<TStorage>
{
    fn get(&self, key: &super::StoreKey) -> Result<MaybeBytes, super::StorageError> {
        self.0.get(key)
    }

    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.0.get_partial(key, byte_range)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
        self.0.get_partial_many(key, byte_ranges)
    }

    fn size_key(&self, key: &super::StoreKey) -> Result<Option<u64>, super::StorageError> {
        self.0.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.0.supports_get_partial()
    }
}

impl<TStorage: ?Sized + SyncListableStorageTraits> SyncListableStorageTraits
    for StorageHandle<TStorage>
{
    fn list(&self) -> Result<super::StoreKeys, super::StorageError> {
        self.0.list()
    }

    fn list_prefix(
        &self,
        prefix: &super::StorePrefix,
    ) -> Result<super::StoreKeys, super::StorageError> {
        self.0.list_prefix(prefix)
    }

    fn list_dir(
        &self,
        prefix: &super::StorePrefix,
    ) -> Result<super::StoreKeysPrefixes, super::StorageError> {
        self.0.list_dir(prefix)
    }

    fn size(&self) -> Result<u64, super::StorageError> {
        self.0.size()
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.0.size_prefix(prefix)
    }
}

impl<TStorage: ?Sized + SyncWritableStorageTraits> SyncWritableStorageTraits
    for StorageHandle<TStorage>
{
    fn set(
        &self,
        key: &super::StoreKey,
        value: super::CowBytes<'_>,
    ) -> Result<(), super::StorageError> {
        self.0.set(key, value)
    }

    fn set_partial(
        &self,
        key: &StoreKey,
        offset: u64,
        value: super::CowBytes<'_>,
    ) -> Result<(), StorageError> {
        self.0.set_partial(key, offset, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), super::StorageError> {
        self.0.set_partial_many(key, offset_values)
    }

    fn erase(&self, key: &super::StoreKey) -> Result<(), super::StorageError> {
        self.0.erase(key)
    }

    fn erase_many(&self, keys: &[super::StoreKey]) -> Result<(), super::StorageError> {
        self.0.erase_many(keys)
    }

    fn erase_prefix(&self, prefix: &super::StorePrefix) -> Result<(), super::StorageError> {
        self.0.erase_prefix(prefix)
    }

    fn flush(&self) -> Result<(), StorageError> {
        self.0.flush()
    }

    fn supports_set_partial(&self) -> bool {
        self.0.supports_set_partial()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncReadableStorageTraits> AsyncReadableStorageTraits
    for StorageHandle<TStorage>
{
    async fn get(&self, key: &super::StoreKey) -> Result<MaybeBytes, super::StorageError> {
        self.0.get(key).await
    }

    async fn get_partial<'a>(
        &'a self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.0.get_partial(key, byte_range).await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        self.0.get_partial_many(key, byte_ranges).await
    }

    async fn size_key(&self, key: &super::StoreKey) -> Result<Option<u64>, super::StorageError> {
        self.0.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.0.supports_get_partial()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncListableStorageTraits> AsyncListableStorageTraits
    for StorageHandle<TStorage>
{
    async fn list(&self) -> Result<super::StoreKeys, super::StorageError> {
        self.0.list().await
    }

    async fn list_prefix(
        &self,
        prefix: &super::StorePrefix,
    ) -> Result<super::StoreKeys, super::StorageError> {
        self.0.list_prefix(prefix).await
    }

    async fn list_dir(
        &self,
        prefix: &super::StorePrefix,
    ) -> Result<super::StoreKeysPrefixes, super::StorageError> {
        self.0.list_dir(prefix).await
    }

    async fn size(&self) -> Result<u64, super::StorageError> {
        self.0.size().await
    }

    async fn size_prefix(&self, prefix: &super::StorePrefix) -> Result<u64, super::StorageError> {
        self.0.size_prefix(prefix).await
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncWritableStorageTraits> AsyncWritableStorageTraits
    for StorageHandle<TStorage>
{
    async fn set(&self, key: &StoreKey, value: super::CowBytes<'_>) -> Result<(), StorageError> {
        self.0.set(key, value).await
    }

    async fn set_partial(
        &self,
        key: &StoreKey,
        offset: u64,
        value: super::CowBytes<'_>,
    ) -> Result<(), StorageError> {
        self.0.set_partial(key, offset, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), super::StorageError> {
        self.0.set_partial_many(key, offset_values).await
    }

    async fn erase(&self, key: &super::StoreKey) -> Result<(), super::StorageError> {
        self.0.erase(key).await
    }

    async fn erase_many(&self, keys: &[super::StoreKey]) -> Result<(), super::StorageError> {
        self.0.erase_many(keys).await
    }

    async fn erase_prefix(&self, prefix: &super::StorePrefix) -> Result<(), super::StorageError> {
        self.0.erase_prefix(prefix).await
    }

    async fn flush(&self) -> Result<(), StorageError> {
        self.0.flush().await
    }

    fn supports_set_partial(&self) -> bool {
        self.0.supports_set_partial()
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use ambisync::ambisync;

    use super::*;
    use crate::store::MemoryStore;
    use crate::{Bytes, CowBytes, StorageHandle};

    #[ambisync::test]
    async fn async_memory_storage_handle() -> Result<(), Box<dyn Error>> {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(StorageHandle::new(store));
        crate::store_test::async_store_write(&store).await?;
        crate::store_test::async_store_read(&store).await?;
        crate::store_test::async_store_list(&store).await?;
        crate::store_test::async_store_list_size(&store).await?;
        Ok(())
    }

    /// A store with its own `get_partial`, which does not support `get_partial_many`.
    struct GetPartialStore;

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncReadableStorageTraits for GetPartialStore {
        async fn get_partial(
            &self,
            _key: &StoreKey,
            _byte_range: ByteRange,
        ) -> Result<MaybeBytes, StorageError> {
            Ok(Some(Bytes::from_static(b"partial")))
        }

        async fn get_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
            Err(StorageError::Unsupported("get_partial_many".to_string()))
        }

        async fn size_key(&self, _key: &StoreKey) -> Result<Option<u64>, StorageError> {
            Ok(None)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[ambisync::test]
    async fn async_storage_handle_forwards_get_partial() {
        let store = StorageHandle::new(Arc::new(GetPartialStore));
        let value = AsyncReadableStorageTraits::get_partial(
            &store,
            &StoreKey::new("key").unwrap(),
            ByteRange::FromStart(0, None),
        )
        .await
        .unwrap();
        assert_eq!(value.unwrap(), b"partial".as_slice());
    }

    /// A store with its own `set_partial`, which does not support `set_partial_many`.
    struct SetPartialStore;

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncWritableStorageTraits for SetPartialStore {
        async fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            Ok(())
        }

        async fn set_partial(
            &self,
            _key: &StoreKey,
            _offset: u64,
            _value: CowBytes<'_>,
        ) -> Result<(), StorageError> {
            Ok(())
        }

        async fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Err(StorageError::Unsupported("set_partial_many".to_string()))
        }

        async fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }

        async fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            true
        }
    }

    #[ambisync::test]
    async fn async_storage_handle_forwards_set_partial() {
        let store = StorageHandle::new(Arc::new(SetPartialStore));
        AsyncWritableStorageTraits::set_partial(
            &store,
            &StoreKey::new("key").unwrap(),
            0,
            b"partial".as_slice().into(),
        )
        .await
        .unwrap();
    }
}
