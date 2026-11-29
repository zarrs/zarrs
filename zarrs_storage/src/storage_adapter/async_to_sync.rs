//! An async to sync storage adapter.
//!
//! This adapter has footguns, see [`AsyncToSyncStorageAdapter`].
//!
//! The docs for the [`AsyncToSyncBlockOn`] trait include an example implementation for the `tokio` runtime.

use std::sync::Arc;

use futures::StreamExt;

use crate::byte_range::ByteRangeIterator;
use crate::{
    AsyncListableStorageTraits, AsyncMultipartWriter, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits, CowBytes, MaybeSend, MaybeSync, OffsetBytesIterator,
    PartialReadMeta, PartialReadOptions, ReadHints, StorageError, StoreKey, StoreKeys,
    StoreKeysPrefixes, StorePrefix, SyncBytesIterator, SyncListableStorageTraits,
    SyncMaybeBytesIterator, SyncMultipartWriter, SyncReadableStorageTraits,
    SyncWritableStorageTraits, WriteHints, WritePayload,
};

/// Trait for an asynchronous runtime implementing `block_on`.
///
/// ### Example `tokio` implementation of [`AsyncToSyncBlockOn`].
/// ```rust,ignore
/// # use zarrs_storage::storage_adapter::async_to_sync::AsyncToSyncBlockOn;
/// struct TokioBlockOn(tokio::runtime::Handle);
///
/// impl AsyncToSyncBlockOn for TokioBlockOn {
///     fn block_on<F: core::future::Future>(&self, future: F) -> F::Output {
///         self.0.block_on(future)
///     }
/// }
pub trait AsyncToSyncBlockOn: MaybeSend + MaybeSync {
    /// Runs a future to completion.
    fn block_on<F: core::future::Future>(&self, future: F) -> F::Output;
}

/// An async to sync storage adapter.
///
/// The [`AsyncToSyncBlockOn`] implementation must be compatible with the asynchonous store.
/// Incompatibility may result in runtime errors. For example:
/// > there is no reactor running, must be called from the context of a Tokio 1.x runtime
///
/// An [`AsyncToSyncStorageAdapter`] will panic if called within an asynchronous execution context!
pub struct AsyncToSyncStorageAdapter<TStorage: ?Sized, TBlockOn: AsyncToSyncBlockOn> {
    storage: Arc<TStorage>,
    block_on: Arc<TBlockOn>,
}

impl<TStorage: ?Sized, TBlockOn: AsyncToSyncBlockOn> AsyncToSyncStorageAdapter<TStorage, TBlockOn> {
    /// Create a new async to sync storage adapter.
    #[must_use]
    pub fn new(storage: Arc<TStorage>, block_on: TBlockOn) -> Self {
        Self {
            storage,
            block_on: Arc::new(block_on),
        }
    }

    fn block_on<F: core::future::Future>(&self, future: F) -> F::Output {
        self.block_on.block_on(future)
    }
}

impl<TStorage: ?Sized + AsyncReadableStorageTraits, TBlockOn: AsyncToSyncBlockOn>
    SyncReadableStorageTraits for AsyncToSyncStorageAdapter<TStorage, TBlockOn>
{
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let results = self.block_on(self.storage.get_partial_many(key, byte_ranges))?;
        if let Some(mut results) = results {
            let results = self.block_on(async {
                let mut values = Vec::with_capacity(results.size_hint().0);
                while let Some(value) = results.next().await {
                    values.push(value);
                }
                values
            });
            Ok(Some(Box::new(results.into_iter())))
        } else {
            Ok(None)
        }
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let result = self.block_on(self.storage.get_partial_many_with_meta(
            key,
            byte_ranges,
            options,
        ))?;
        if let Some((mut results, meta)) = result {
            let results = self.block_on(async {
                let mut values = Vec::with_capacity(results.size_hint().0);
                while let Some(value) = results.next().await {
                    values.push(value);
                }
                values
            });
            Ok(Some((Box::new(results.into_iter()), meta)))
        } else {
            Ok(None)
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.block_on(self.storage.size_key(key))
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

impl<TStorage: ?Sized + AsyncListableStorageTraits, TBlockOn: AsyncToSyncBlockOn>
    SyncListableStorageTraits for AsyncToSyncStorageAdapter<TStorage, TBlockOn>
{
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.block_on(self.storage.list())
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.block_on(self.storage.list_prefix(prefix))
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.block_on(self.storage.list_dir(prefix))
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.block_on(self.storage.size_prefix(prefix))
    }
}

impl<TStorage: ?Sized + AsyncWritableStorageTraits, TBlockOn: AsyncToSyncBlockOn + 'static>
    SyncWritableStorageTraits for AsyncToSyncStorageAdapter<TStorage, TBlockOn>
{
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.block_on(self.storage.set(key, value))
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.block_on(self.storage.set_payload(key, value))
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.block_on(self.storage.set_partial_many(key, offset_values))
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.block_on(self.storage.erase(key))
    }

    fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        self.block_on(self.storage.erase_many(keys))
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.block_on(self.storage.erase_prefix(prefix))
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    fn flush(&self) -> Result<(), StorageError> {
        self.block_on(self.storage.flush())
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        let writer = self.block_on(self.storage.set_multipart(key))?;
        Ok(Box::new(AsyncToSyncMultipartWriter {
            writer,
            block_on: Arc::clone(&self.block_on),
        }))
    }
}

struct AsyncToSyncMultipartWriter<TBlockOn: AsyncToSyncBlockOn> {
    writer: Box<dyn AsyncMultipartWriter>,
    block_on: Arc<TBlockOn>,
}

impl<TBlockOn: AsyncToSyncBlockOn> SyncMultipartWriter for AsyncToSyncMultipartWriter<TBlockOn> {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.block_on.block_on(self.writer.write(part))
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.block_on.block_on(self.writer.write_payload(payload))
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.block_on.block_on(self.writer.patch(offset, bytes))
    }

    fn finish(self: Box<Self>) -> Result<(), StorageError> {
        self.block_on.block_on(self.writer.finish())
    }

    fn abort(self: Box<Self>) -> Result<(), StorageError> {
        self.block_on.block_on(self.writer.abort())
    }
}
