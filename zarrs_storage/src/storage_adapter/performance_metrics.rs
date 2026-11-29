//! A storage transformer which records performance metrics.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::byte_range::ByteRangeIterator;
#[cfg(feature = "async")]
use crate::{
    AsyncBytesIterator, AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncMultipartWriter,
    AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use crate::{
    Bytes, CowBytes, MaybeBytes, OffsetBytesIterator, PartialReadMeta, PartialReadOptions,
    ReadHints, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix,
    SyncBytesIterator, SyncListableStorageTraits, SyncMaybeBytesIterator, SyncMultipartWriter,
    SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints, WritePayload,
};

#[derive(Debug, Default)]
struct PerformanceMetricsCounters {
    bytes_read: AtomicUsize,
    bytes_written: AtomicUsize,
    reads: AtomicUsize,
    writes: AtomicUsize,
    keys_erased: AtomicUsize,
    size_queries: AtomicUsize,
}

impl PerformanceMetricsCounters {
    fn record_write(&self, bytes: usize) {
        self.bytes_written.fetch_add(bytes, Ordering::Relaxed);
        self.writes.fetch_add(1, Ordering::Relaxed);
    }
}

struct PerformanceMetricsMultipartWriter<TWriter> {
    writer: TWriter,
    counters: Arc<PerformanceMetricsCounters>,
}

impl SyncMultipartWriter for PerformanceMetricsMultipartWriter<Box<dyn SyncMultipartWriter>> {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(part.len());
        self.writer.write(part)
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.counters.record_write(payload.len());
        self.writer.write_payload(payload)
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(bytes.len());
        self.writer.patch(offset, bytes)
    }

    fn finish(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.finish()
    }

    fn abort(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.abort()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncMultipartWriter for PerformanceMetricsMultipartWriter<Box<dyn AsyncMultipartWriter>> {
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(part.len());
        self.writer.write(part).await
    }

    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.counters.record_write(payload.len());
        self.writer.write_payload(payload).await
    }

    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(bytes.len());
        self.writer.patch(offset, bytes).await
    }

    async fn finish(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.finish().await
    }

    async fn abort(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.abort().await
    }
}

/// The performance metrics storage transformer. Accumulates metrics, such as bytes read and written.
///
/// It is intended to aid in testing by allowing the application to validate that metrics (e.g., bytes read/written, total read/write operations) match expected values for specific operations.
///
/// ### Example
/// ```rust
/// # use std::sync::{Arc, Mutex};
/// # use zarrs_storage::store::MemoryStore;
/// # use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
/// let store = Arc::new(MemoryStore::new());
/// let store = Arc::new(PerformanceMetricsStorageAdapter::new(store));
/// // do some store operations...
/// // assert_eq!(store.bytes_read(), ...);
/// // assert_eq!(store.bytes_written(), ...);
/// // assert_eq!(store.reads(), ...);
/// // assert_eq!(store.writes(), ...);
/// // assert_eq!(store.keys_erased(), ...);
/// // assert_eq!(store.size_queries(), ...);
/// ```
#[derive(Debug)]
pub struct PerformanceMetricsStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    counters: Arc<PerformanceMetricsCounters>,
}

impl<TStorage: ?Sized> PerformanceMetricsStorageAdapter<TStorage> {
    /// Create a new performance metrics storage transformer.
    #[must_use]
    pub fn new(storage: Arc<TStorage>) -> Self {
        Self {
            storage,
            counters: Arc::new(PerformanceMetricsCounters::default()),
        }
    }

    /// Reset the performance metrics.
    pub fn reset(&self) {
        self.counters.bytes_read.store(0, Ordering::Relaxed);
        self.counters.bytes_written.store(0, Ordering::Relaxed);
        self.counters.reads.store(0, Ordering::Relaxed);
        self.counters.writes.store(0, Ordering::Relaxed);
        self.counters.keys_erased.store(0, Ordering::Relaxed);
        self.counters.size_queries.store(0, Ordering::Relaxed);
    }

    /// Returns the number of bytes read.
    pub fn bytes_read(&self) -> usize {
        self.counters.bytes_read.load(Ordering::Relaxed)
    }

    /// Returns the number of bytes written.
    pub fn bytes_written(&self) -> usize {
        self.counters.bytes_written.load(Ordering::Relaxed)
    }

    /// Returns the number of read requests.
    pub fn reads(&self) -> usize {
        self.counters.reads.load(Ordering::Relaxed)
    }

    /// Returns the number of write requests.
    pub fn writes(&self) -> usize {
        self.counters.writes.load(Ordering::Relaxed)
    }

    /// Returns the number of key erase requests.
    ///
    /// Includes keys erased that may not have existed, and excludes prefix erase requests.
    pub fn keys_erased(&self) -> usize {
        self.counters.keys_erased.load(Ordering::Relaxed)
    }

    /// Returns the number of key size requests.
    ///
    /// Excludes prefix size requests.
    pub fn size_queries(&self) -> usize {
        self.counters.size_queries.load(Ordering::Relaxed)
    }
}

impl<TStorage: ?Sized + SyncReadableStorageTraits> SyncReadableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let value = self.storage.get(key);
        let bytes_read = value
            .as_ref()
            .map_or(0, |v| v.as_ref().map_or(0, Bytes::len));
        self.counters
            .bytes_read
            .fetch_add(bytes_read, Ordering::Relaxed);
        self.counters.reads.fetch_add(1, Ordering::Relaxed);
        value
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let size_hint_lower_bound = byte_ranges.size_hint().0;
        let values = self.storage.get_partial_many(key, byte_ranges)?;
        if let Some(values) = values {
            let values = values.collect::<Vec<_>>();
            let bytes_read = values
                .iter()
                .map(|b| b.as_ref().map_or(0, Bytes::len))
                .sum();
            self.counters
                .bytes_read
                .fetch_add(bytes_read, Ordering::Relaxed);
            self.counters
                .reads
                .fetch_add(values.len(), Ordering::Relaxed);
            Ok(Some(Box::new(values.into_iter())))
        } else {
            if size_hint_lower_bound > 0 {
                // If the key is found to be empty, consider that as a read
                self.counters.reads.fetch_add(1, Ordering::Relaxed);
            }
            Ok(None)
        }
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let size_hint_lower_bound = byte_ranges.size_hint().0;
        let result = self
            .storage
            .get_partial_many_with_meta(key, byte_ranges, options)?;
        if let Some((values, meta)) = result {
            let values = values.collect::<Vec<_>>();
            let bytes_read = values
                .iter()
                .map(|b| b.as_ref().map_or(0, Bytes::len))
                .sum();
            self.counters
                .bytes_read
                .fetch_add(bytes_read, Ordering::Relaxed);
            self.counters
                .reads
                .fetch_add(values.len(), Ordering::Relaxed);
            Ok(Some((Box::new(values.into_iter()), meta)))
        } else {
            if size_hint_lower_bound > 0 {
                self.counters.reads.fetch_add(1, Ordering::Relaxed);
            }
            Ok(None)
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.counters.size_queries.fetch_add(1, Ordering::Relaxed);
        self.storage.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

impl<TStorage: ?Sized + SyncListableStorageTraits> SyncListableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.storage.list()
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.storage.list_prefix(prefix)
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.storage.list_dir(prefix)
    }

    fn size(&self) -> Result<u64, StorageError> {
        self.storage.size()
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.storage.size_prefix(prefix)
    }
}

impl<TStorage: ?Sized + SyncWritableStorageTraits> SyncWritableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(value.len());
        self.storage.set(key, value)
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.counters.record_write(value.len());
        self.storage.set_payload(key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        let offset_values: Vec<_> = offset_values.collect();
        let bytes_written = offset_values
            .iter()
            .map(|(_, bytes)| bytes.len())
            .sum::<usize>();
        self.counters
            .bytes_written
            .fetch_add(bytes_written, Ordering::Relaxed);
        self.counters
            .writes
            .fetch_add(offset_values.len(), Ordering::Relaxed);
        self.storage
            .set_partial_many(key, Box::new(offset_values.into_iter()))
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.counters.keys_erased.fetch_add(1, Ordering::Relaxed);
        self.storage.erase(key)
    }

    fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        self.counters
            .keys_erased
            .fetch_add(keys.len(), Ordering::Relaxed);
        self.storage.erase_many(keys)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.storage.erase_prefix(prefix)
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    fn flush(&self) -> Result<(), StorageError> {
        self.storage.flush()
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        let writer = self.storage.set_multipart(key)?;
        Ok(Box::new(PerformanceMetricsMultipartWriter {
            writer,
            counters: Arc::clone(&self.counters),
        }))
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncReadableStorageTraits> AsyncReadableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let value = self.storage.get(key).await;
        let bytes_read = value
            .as_ref()
            .map_or(0, |v| v.as_ref().map_or(0, Bytes::len));
        self.counters
            .bytes_read
            .fetch_add(bytes_read, Ordering::Relaxed);
        self.counters.reads.fetch_add(1, Ordering::Relaxed);
        value
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let size_hint_lower_bound = byte_ranges.size_hint().0;
        let values = self.storage.get_partial_many(key, byte_ranges).await?;
        if let Some(values) = values {
            use futures::{stream, StreamExt};
            let values = values.collect::<Vec<_>>().await;
            let bytes_read = values
                .iter()
                .map(|b| b.as_ref().map_or(0, Bytes::len))
                .sum();
            self.counters
                .bytes_read
                .fetch_add(bytes_read, Ordering::Relaxed);
            self.counters
                .reads
                .fetch_add(values.len(), Ordering::Relaxed);
            Ok(Some(Box::pin(stream::iter(values))))
        } else {
            if size_hint_lower_bound > 0 {
                // If the key is found to be empty, consider that as a read
                self.counters.reads.fetch_add(1, Ordering::Relaxed);
            }
            Ok(None)
        }
    }

    async fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let size_hint_lower_bound = byte_ranges.size_hint().0;
        let result = self
            .storage
            .get_partial_many_with_meta(key, byte_ranges, options)
            .await?;
        if let Some((values, meta)) = result {
            use futures::{stream, StreamExt};
            let values = values.collect::<Vec<_>>().await;
            let bytes_read = values
                .iter()
                .map(|b| b.as_ref().map_or(0, Bytes::len))
                .sum();
            self.counters
                .bytes_read
                .fetch_add(bytes_read, Ordering::Relaxed);
            self.counters
                .reads
                .fetch_add(values.len(), Ordering::Relaxed);
            Ok(Some((Box::pin(stream::iter(values)), meta)))
        } else {
            if size_hint_lower_bound > 0 {
                self.counters.reads.fetch_add(1, Ordering::Relaxed);
            }
            Ok(None)
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.counters.size_queries.fetch_add(1, Ordering::Relaxed);
        self.storage.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncListableStorageTraits> AsyncListableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        self.storage.list().await
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.storage.list_prefix(prefix).await
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.storage.list_dir(prefix).await
    }

    async fn size(&self) -> Result<u64, StorageError> {
        self.storage.size().await
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.storage.size_prefix(prefix).await
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncWritableStorageTraits> AsyncWritableStorageTraits
    for PerformanceMetricsStorageAdapter<TStorage>
{
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.record_write(value.len());
        self.storage.set(key, value).await
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        self.counters.record_write(value.len());
        self.storage.set_payload(key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        let offset_values: Vec<_> = offset_values.collect();
        let bytes_written = offset_values
            .iter()
            .map(|(_, bytes)| bytes.len())
            .sum::<usize>();
        self.counters
            .bytes_written
            .fetch_add(bytes_written, Ordering::Relaxed);
        self.counters
            .writes
            .fetch_add(offset_values.len(), Ordering::Relaxed);
        self.storage
            .set_partial_many(key, Box::new(offset_values.into_iter()))
            .await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.counters.keys_erased.fetch_add(1, Ordering::Relaxed);
        self.storage.erase(key).await
    }

    async fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        self.counters
            .keys_erased
            .fetch_add(keys.len(), Ordering::Relaxed);
        self.storage.erase_many(keys).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.storage.erase_prefix(prefix).await
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    async fn flush(&self) -> Result<(), StorageError> {
        self.storage.flush().await
    }

    async fn set_multipart(
        &self,
        key: &StoreKey,
    ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
        let writer = self.storage.set_multipart(key).await?;
        Ok(Box::new(PerformanceMetricsMultipartWriter {
            writer,
            counters: Arc::clone(&self.counters),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    #[cfg(feature = "async")]
    use crate::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use crate::store::MemoryStore;
    use crate::store_test;

    #[cfg(feature = "async")]
    struct InlineSpawnBlocking;

    #[cfg(feature = "async")]
    impl SyncToAsyncSpawnBlocking for InlineSpawnBlocking {
        fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            std::future::ready(f())
        }
    }

    #[test]
    fn performance_metrics() {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(PerformanceMetricsStorageAdapter::new(store));
        store_test::store_write(&store).unwrap();
        store_test::store_read(&store).unwrap();
        store_test::store_list(&store).unwrap();
        store_test::store_list_size(&store).unwrap();
        assert!(store.bytes_read() >= 12);
        assert!(store.bytes_written() >= 10);
        assert!(store.reads() >= 8);
        assert!(store.writes() >= 14);
        assert!(store.keys_erased() >= 4);
        assert!(store.size_queries() >= 4);
        store.reset();
        assert_eq!(store.bytes_read(), 0);
        assert_eq!(store.bytes_written(), 0);
        assert_eq!(store.reads(), 0);
        assert_eq!(store.writes(), 0);
        assert_eq!(store.keys_erased(), 0);
        assert_eq!(store.size_queries(), 0);
    }

    #[cfg(feature = "async")]
    #[test]
    fn async_erase_performance_metrics() {
        futures::executor::block_on(async {
            let store = Arc::new(MemoryStore::new());
            let store = Arc::new(SyncToAsyncStorageAdapter::new(store, InlineSpawnBlocking));
            let store = PerformanceMetricsStorageAdapter::new(store);
            let key = StoreKey::new("key").unwrap();
            AsyncWritableStorageTraits::erase(&store, &key)
                .await
                .unwrap();
            AsyncWritableStorageTraits::erase_many(&store, &[key.clone(), key])
                .await
                .unwrap();
            assert_eq!(store.keys_erased(), 3);
        });
    }
}
