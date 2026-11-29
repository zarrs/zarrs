//! A sync to async storage adapter.
//!
//! The docs for the [`SyncToAsyncSpawnBlocking`] trait include an example implementation for the `tokio` runtime.

use std::sync::Arc;

use futures::stream;

use crate::byte_range::ByteRangeIterator;
use crate::{
    AsyncBytesIterator, AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncMultipartWriter,
    AsyncReadableStorageTraits, AsyncWritableStorageTraits, Bytes, CowBytes, MaybeSend, MaybeSync,
    OffsetBytesIterator, PartialReadMeta, PartialReadOptions, ReadHints, StorageError, StoreKey,
    StoreKeys, StoreKeysPrefixes, StorePrefix, SyncListableStorageTraits, SyncMultipartWriter,
    SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints, WritePayload,
};

/// Trait for spawning synchronous work onto an asynchronous runtime.
///
/// ### Example `tokio` implementation of [`SyncToAsyncSpawnBlocking`].
/// ```rust,ignore
/// # use zarrs_storage::storage_adapter::sync_to_async::SyncToAsyncSpawnBlocking;
/// struct TokioSpawnBlocking;
///
/// impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
///     fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
///     where
///         F: FnOnce() -> R + Send + 'static,
///         R: Send + 'static,
///     {
///         async move {
///             tokio::task::spawn_blocking(f).await.unwrap()
///         }
///     }
/// }
/// ```
pub trait SyncToAsyncSpawnBlocking: MaybeSend + MaybeSync {
    /// Spawns a blocking task.
    fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + MaybeSend
    where
        F: FnOnce() -> R + MaybeSend + 'static,
        R: MaybeSend + 'static;
}

/// A sync to async storage adapter.
///
/// A [`SyncToAsyncStorageAdapter`] uses `spawn_blocking` to run synchronous operations
/// asynchronously without blocking the async runtime.
pub struct SyncToAsyncStorageAdapter<TStorage: ?Sized, TSpawnBlocking: SyncToAsyncSpawnBlocking> {
    storage: Arc<TStorage>,
    spawn_blocking: Arc<TSpawnBlocking>,
}

impl<TStorage: ?Sized, TSpawnBlocking: SyncToAsyncSpawnBlocking>
    SyncToAsyncStorageAdapter<TStorage, TSpawnBlocking>
{
    /// Create a new sync to async storage adapter.
    #[must_use]
    pub fn new(storage: Arc<TStorage>, spawn_blocking: TSpawnBlocking) -> Self {
        Self {
            storage,
            spawn_blocking: Arc::new(spawn_blocking),
        }
    }

    async fn spawn_blocking<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + MaybeSend + 'static,
        R: MaybeSend + 'static,
    {
        self.spawn_blocking.spawn_blocking(f).await
    }
}

#[maybe_send_sync::async_trait]
impl<
        TStorage: ?Sized + SyncReadableStorageTraits + 'static,
        TSpawnBlocking: SyncToAsyncSpawnBlocking,
    > AsyncReadableStorageTraits for SyncToAsyncStorageAdapter<TStorage, TSpawnBlocking>
{
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let key = key.clone();
        let byte_ranges: Vec<_> = byte_ranges.collect();
        let storage = self.storage.clone();

        let results = self
            .spawn_blocking(
                move || -> Result<Option<Vec<Result<Bytes, StorageError>>>, StorageError> {
                    let iterator =
                        storage.get_partial_many(&key, Box::new(byte_ranges.into_iter()))?;
                    match iterator {
                        Some(iterator) => Ok(Some(iterator.collect::<Vec<_>>())),
                        None => Ok(None),
                    }
                },
            )
            .await?;

        if let Some(results) = results {
            Ok(Some(Box::pin(stream::iter(results))))
        } else {
            Ok(None)
        }
    }

    async fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let key = key.clone();
        let byte_ranges: Vec<_> = byte_ranges.collect();
        let if_match = options.if_match.cloned();
        let storage = self.storage.clone();

        let results = self
            .spawn_blocking(
                move || -> Result<Option<(Vec<Result<Bytes, StorageError>>, PartialReadMeta)>, StorageError> {
                    let options = PartialReadOptions::default().with_if_match(if_match.as_ref());
                    let result = storage.get_partial_many_with_meta(
                        &key,
                        Box::new(byte_ranges.into_iter()),
                        &options,
                    )?;
                    match result {
                        Some((iterator, meta)) => Ok(Some((iterator.collect::<Vec<_>>(), meta))),
                        None => Ok(None),
                    }
                },
            )
            .await?;

        if let Some((results, meta)) = results {
            Ok(Some((Box::pin(stream::iter(results)), meta)))
        } else {
            Ok(None)
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let key = key.clone();
        let storage = self.storage.clone();

        self.spawn_blocking(move || storage.size_key(&key)).await
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

#[maybe_send_sync::async_trait]
impl<
        TStorage: ?Sized + SyncListableStorageTraits + 'static,
        TSpawnBlocking: SyncToAsyncSpawnBlocking,
    > AsyncListableStorageTraits for SyncToAsyncStorageAdapter<TStorage, TSpawnBlocking>
{
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.list()).await
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let prefix = prefix.clone();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.list_prefix(&prefix))
            .await
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let prefix = prefix.clone();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.list_dir(&prefix)).await
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let prefix = prefix.clone();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.size_prefix(&prefix))
            .await
    }
}

#[maybe_send_sync::async_trait]
impl<
        TStorage: ?Sized + SyncWritableStorageTraits + 'static,
        TSpawnBlocking: SyncToAsyncSpawnBlocking + 'static,
    > AsyncWritableStorageTraits for SyncToAsyncStorageAdapter<TStorage, TSpawnBlocking>
{
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let key = key.clone();
        let storage = self.storage.clone();
        // The value must outlive this method to cross onto the blocking thread.
        let value = value.into_static();
        self.spawn_blocking(move || storage.set(&key, value)).await
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        let key = key.clone();
        let storage = self.storage.clone();
        // The payload must outlive this method to cross onto the blocking thread.
        // Flatten borrowed parts with one copy, rather than copying each part here and again
        // when a store flattens the payload.
        let value = match value {
            WritePayload::Vectored(parts)
                if parts
                    .iter()
                    .any(|part| matches!(part, CowBytes::Borrowed(_))) =>
            {
                WritePayload::Vectored(parts)
                    .into_contiguous()
                    .into_static()
                    .into()
            }
            value => value.into_static(),
        };
        self.spawn_blocking(move || storage.set_payload(&key, value))
            .await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        let key = key.clone();
        // The values must outlive this method to cross onto the blocking thread.
        let offset_values: Vec<_> = offset_values
            .map(|(offset, value)| (offset, value.into_static()))
            .collect();
        let storage = self.storage.clone();

        self.spawn_blocking(move || {
            storage.set_partial_many(&key, Box::new(offset_values.into_iter()))
        })
        .await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        let key = key.clone();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.erase(&key)).await
    }

    async fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        let keys = keys.to_vec();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.erase_many(&keys)).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        let prefix = prefix.clone();
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.erase_prefix(&prefix))
            .await
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    async fn flush(&self) -> Result<(), StorageError> {
        let storage = self.storage.clone();
        self.spawn_blocking(move || storage.flush()).await
    }

    async fn set_multipart(
        &self,
        key: &StoreKey,
    ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
        let key = key.clone();
        let storage = self.storage.clone();
        let writer = self
            .spawn_blocking(move || storage.set_multipart(&key))
            .await?;
        Ok(Box::new(SyncToAsyncMultipartWriter {
            writer: Some(writer),
            spawn_blocking: Arc::clone(&self.spawn_blocking),
        }))
    }
}

struct SyncToAsyncMultipartWriter<TSpawnBlocking: SyncToAsyncSpawnBlocking> {
    writer: Option<Box<dyn SyncMultipartWriter>>,
    spawn_blocking: Arc<TSpawnBlocking>,
}

impl<TSpawnBlocking: SyncToAsyncSpawnBlocking> SyncToAsyncMultipartWriter<TSpawnBlocking> {
    fn take_writer(&mut self) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        self.writer.take().ok_or_else(|| {
            StorageError::Other(
                "multipart writer is no longer available (already finished, aborted, or cancelled)"
                    .to_string(),
            )
        })
    }
}

impl<TSpawnBlocking: SyncToAsyncSpawnBlocking + 'static>
    SyncToAsyncMultipartWriter<TSpawnBlocking>
{
    /// Run `f` with the writer on a blocking thread, then put the writer back.
    async fn with_writer(
        &mut self,
        f: impl FnOnce(&mut dyn SyncMultipartWriter) -> Result<(), StorageError> + MaybeSend + 'static,
    ) -> Result<(), StorageError> {
        let mut writer = self.take_writer()?;
        let (writer, result) = self
            .spawn_blocking
            .spawn_blocking(move || {
                let result = f(writer.as_mut());
                (writer, result)
            })
            .await;
        self.writer = Some(writer);
        result
    }
}

#[maybe_send_sync::async_trait]
impl<TSpawnBlocking: SyncToAsyncSpawnBlocking + 'static> AsyncMultipartWriter
    for SyncToAsyncMultipartWriter<TSpawnBlocking>
{
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        let part = part.into_static();
        self.with_writer(move |w| w.write(part)).await
    }

    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        let payload = payload.into_static();
        self.with_writer(move |w| w.write_payload(payload)).await
    }

    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        let bytes = bytes.into_static();
        self.with_writer(move |w| w.patch(offset, bytes)).await
    }

    async fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
        let writer = self.take_writer()?;
        self.spawn_blocking
            .spawn_blocking(move || writer.finish())
            .await
    }

    async fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
        let Some(writer) = self.writer.take() else {
            return Ok(());
        };
        self.spawn_blocking
            .spawn_blocking(move || writer.abort())
            .await
    }
}
