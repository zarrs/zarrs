#![allow(missing_docs)]

use std::error::Error;
use std::sync::Arc;

use zarrs_storage::storage_adapter::async_to_sync::{
    AsyncToSyncBlockOn, AsyncToSyncStorageAdapter,
};
use zarrs_storage::storage_adapter::sync_to_async::{
    SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
};
use zarrs_storage::store::MemoryStore;

struct TokioSpawnBlocking;

impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
    async fn spawn_blocking<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        tokio::task::spawn_blocking(f).await.unwrap()
    }
}

struct TokioBlockOn(tokio::runtime::Runtime);

impl AsyncToSyncBlockOn for TokioBlockOn {
    fn block_on<F: core::future::Future>(&self, future: F) -> F::Output {
        self.0.block_on(future)
    }
}

#[tokio::test]
async fn sync_to_async_memory_store() -> Result<(), Box<dyn Error>> {
    let store = Arc::new(MemoryStore::new());
    let store = Arc::new(SyncToAsyncStorageAdapter::new(store, TokioSpawnBlocking));
    zarrs_storage::store_test::async_store_write(&store).await?;
    zarrs_storage::store_test::async_store_read(&store).await?;
    zarrs_storage::store_test::async_store_list(&store).await?;
    zarrs_storage::store_test::async_store_list_size(&store).await?;
    Ok(())
}

#[test]
fn async_to_sync_memory_store() {
    let store = Arc::new(MemoryStore::new());
    let store = Arc::new(SyncToAsyncStorageAdapter::new(store, TokioSpawnBlocking));
    let store = Arc::new(AsyncToSyncStorageAdapter::new(
        store,
        TokioBlockOn(tokio::runtime::Runtime::new().unwrap()),
    ));
    zarrs_storage::store_test::store_write(&store).unwrap();
    zarrs_storage::store_test::store_read(&store).unwrap();
    zarrs_storage::store_test::store_list(&store).unwrap();
    zarrs_storage::store_test::store_list_size(&store).unwrap();
}

use std::sync::atomic::{AtomicUsize, Ordering};
use zarrs_storage::byte_range::ByteRangeIterator;
use zarrs_storage::storage_adapter::usage_log::UsageLogStorageAdapter;
use zarrs_storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, Bytes, StorageError, StoreKey,
    SyncMaybeBytesIterator, SyncReadableStorageTraits,
};

struct ErrorStore(AtomicUsize);

impl ErrorStore {
    fn values(&self, count: usize) -> impl Iterator<Item = Result<Bytes, StorageError>> + '_ {
        (0..count).map(|i| {
            self.0.fetch_add(1, Ordering::SeqCst);
            if i == 1 {
                Err(StorageError::Other("second item".into()))
            } else {
                Ok(Bytes::from(i.to_string()))
            }
        })
    }
}

impl SyncReadableStorageTraits for ErrorStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        Ok((key.as_str() != "missing").then(|| Box::new(self.values(ranges.count())) as _))
    }

    fn size_key(&self, _: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(Some(3))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for ErrorStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        use futures::StreamExt;
        Ok((key.as_str() != "missing").then(|| {
            futures::stream::iter(self.values(ranges.count()))
                .then(|value| async {
                    tokio::task::yield_now().await;
                    value
                })
                .boxed()
        }))
    }

    async fn size_key(&self, _: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(Some(3))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[test]
fn adapter_collection_errors_empty_and_missing() {
    let source = Arc::new(ErrorStore(AtomicUsize::new(0)));
    let adapter = AsyncToSyncStorageAdapter::new(
        source.clone(),
        TokioBlockOn(tokio::runtime::Runtime::new().unwrap()),
    );
    let key = StoreKey::new("data").unwrap();
    let ranges = || Box::new((0u64..3).map(|i| (i..i + 1).into())) as ByteRangeIterator<'static>;
    let mut results = adapter.get_partial_many(&key, ranges()).unwrap().unwrap();
    assert_eq!(results.next().unwrap().unwrap().as_ref(), b"0");
    assert_eq!(
        results.next().unwrap().unwrap_err().to_string(),
        "second item"
    );
    assert_eq!(results.next().unwrap().unwrap().as_ref(), b"2");
    assert!(results.next().is_none());
    assert_eq!(source.0.load(Ordering::SeqCst), 3);
    assert!(adapter
        .get_partial_many(&key, Box::new(std::iter::empty()))
        .unwrap()
        .unwrap()
        .next()
        .is_none());
    assert!(adapter
        .get_partial_many(&StoreKey::new("missing").unwrap(), ranges())
        .unwrap()
        .is_none());

    let log = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let usage = UsageLogStorageAdapter::new(source.clone(), log.clone(), String::new);
    source.0.store(0, Ordering::SeqCst);
    assert!(SyncReadableStorageTraits::get_partial_many(&usage, &key, ranges()).is_err());
    assert_eq!(source.0.load(Ordering::SeqCst), 2);
    assert_eq!(*log.lock().unwrap(), Vec::<u8>::new());
    source.0.store(0, Ordering::SeqCst);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    assert!(runtime
        .block_on(AsyncReadableStorageTraits::get_partial_many(
            &usage,
            &key,
            ranges()
        ))
        .is_err());
    assert_eq!(source.0.load(Ordering::SeqCst), 2);
    assert_eq!(*log.lock().unwrap(), Vec::<u8>::new());
}

#[test]
fn adapters_forward_set_payload() {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{
        AsyncWritableStorageTraits, CowBytes, OffsetBytesIterator, StorageHandle, StorePrefix,
        SyncWritableStorageTraits, WritePayload,
    };

    struct PayloadSpy(Mutex<Vec<(StoreKey, usize, Vec<u8>)>>);

    impl PayloadSpy {
        fn record(&self, key: &StoreKey, value: WritePayload<'_>) {
            let parts = match &value {
                WritePayload::Single(_) => 1,
                WritePayload::Vectored(parts) => parts.len(),
            };
            self.0
                .lock()
                .unwrap()
                .push((key.clone(), parts, value.into_contiguous().to_vec()));
        }
    }

    impl SyncWritableStorageTraits for PayloadSpy {
        fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            panic!("set_payload must be forwarded, not flattened to set");
        }

        fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
            self.record(key, value);
            Ok(())
        }

        fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }

        fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }

        fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            false
        }

        fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for PayloadSpy {
        async fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            panic!("set_payload must be forwarded, not flattened to set");
        }

        async fn set_payload(
            &self,
            key: &StoreKey,
            value: WritePayload<'_>,
        ) -> Result<(), StorageError> {
            self.record(key, value);
            Ok(())
        }

        async fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }

        async fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }

        async fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            false
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    let spy = Arc::new(PayloadSpy(Mutex::new(Vec::new())));
    let key = StoreKey::new("k").unwrap();
    let payload = || WritePayload::Vectored(vec![vec![1, 2].into(), vec![3].into()]);

    let handle = StorageHandle::new(spy.clone());
    SyncWritableStorageTraits::set_payload(&handle, &key, payload()).unwrap();

    let metrics = PerformanceMetricsStorageAdapter::new(spy.clone());
    SyncWritableStorageTraits::set_payload(&metrics, &key, payload()).unwrap();
    assert_eq!(metrics.writes(), 1);
    assert_eq!(metrics.bytes_written(), 3);

    let log = Arc::new(Mutex::new(Vec::<u8>::new()));
    let usage = UsageLogStorageAdapter::new(spy.clone(), log.clone(), String::new);
    SyncWritableStorageTraits::set_payload(&usage, &key, payload()).unwrap();
    assert!(String::from_utf8(log.lock().unwrap().clone())
        .unwrap()
        .contains("set_payload(k, len=3) -> Ok(())"));

    let rt = tokio::runtime::Runtime::new().unwrap();
    let s2a = Arc::new(SyncToAsyncStorageAdapter::new(
        spy.clone(),
        TokioSpawnBlocking,
    ));
    rt.block_on(AsyncWritableStorageTraits::set_payload(
        s2a.as_ref(),
        &key,
        payload(),
    ))
    .unwrap();

    let a2s = AsyncToSyncStorageAdapter::new(spy.clone(), TokioBlockOn(rt));
    a2s.set_payload(&key, payload()).unwrap();

    let recorded = spy.0.lock().unwrap();
    assert_eq!(recorded.len(), 5);
    for (k, parts, bytes) in recorded.iter() {
        assert_eq!(k, &key);
        assert_eq!(*parts, 2);
        assert_eq!(bytes, &[1, 2, 3]);
    }
}

#[test]
fn adapters_forward_write_hints() {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{
        AsyncWritableStorageTraits, CowBytes, MultipartCapabilities, MultipartPatch,
        OffsetBytesIterator, StorageHandle, StorePrefix, SyncWritableStorageTraits, WriteHints,
    };

    struct HintedStore(WriteHints);

    impl SyncWritableStorageTraits for HintedStore {
        fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            Ok(())
        }
        fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }
        fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }
        fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }
        fn supports_set_partial(&self) -> bool {
            self.0.supports_set_partial
        }
        fn write_hints(&self) -> WriteHints {
            self.0
        }

        fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for HintedStore {
        async fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            Ok(())
        }
        async fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }
        async fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }
        async fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }
        fn supports_set_partial(&self) -> bool {
            self.0.supports_set_partial
        }
        fn write_hints(&self) -> WriteHints {
            self.0
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    let expected = WriteHints::default()
        .with_supports_set_partial(true)
        .with_atomic_replace(true)
        .with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(5 * 1024 * 1024))
                .with_min_part_size(5 * 1024 * 1024)
                .with_preferred_part_size(8 * 1024 * 1024),
        );
    let inner = Arc::new(HintedStore(expected));

    let handle = StorageHandle::new(inner.clone());
    assert_eq!(SyncWritableStorageTraits::write_hints(&handle), expected);
    assert_eq!(AsyncWritableStorageTraits::write_hints(&handle), expected);

    let metrics = PerformanceMetricsStorageAdapter::new(inner.clone());
    assert_eq!(SyncWritableStorageTraits::write_hints(&metrics), expected);
    assert_eq!(AsyncWritableStorageTraits::write_hints(&metrics), expected);

    let usage = UsageLogStorageAdapter::new(
        inner.clone(),
        Arc::new(Mutex::new(Vec::<u8>::new())),
        String::new,
    );
    assert_eq!(SyncWritableStorageTraits::write_hints(&usage), expected);
    assert_eq!(AsyncWritableStorageTraits::write_hints(&usage), expected);

    let s2a = SyncToAsyncStorageAdapter::new(inner.clone(), TokioSpawnBlocking);
    assert_eq!(s2a.write_hints(), expected);

    let rt = tokio::runtime::Runtime::new().unwrap();
    let a2s = AsyncToSyncStorageAdapter::new(inner, TokioBlockOn(rt));
    assert_eq!(a2s.write_hints(), expected);
}

#[test]
fn adapters_forward_flush() {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{
        AsyncWritableStorageTraits, CowBytes, OffsetBytesIterator, StorageHandle, StorePrefix,
        SyncWritableStorageTraits,
    };

    #[derive(Default)]
    struct FlushCounter(AtomicUsize);

    impl FlushCounter {
        fn take(&self) -> usize {
            self.0.swap(0, Ordering::SeqCst)
        }
    }

    impl SyncWritableStorageTraits for FlushCounter {
        fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            Ok(())
        }
        fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }
        fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }
        fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }
        fn supports_set_partial(&self) -> bool {
            false
        }

        fn flush(&self) -> Result<(), StorageError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for FlushCounter {
        async fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
            Ok(())
        }
        async fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Ok(())
        }
        async fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
            Ok(())
        }
        async fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
            Ok(())
        }
        fn supports_set_partial(&self) -> bool {
            false
        }

        async fn flush(&self) -> Result<(), StorageError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let inner = Arc::new(FlushCounter::default());
    let rt = tokio::runtime::Runtime::new().unwrap();

    let handle = StorageHandle::new(inner.clone());
    SyncWritableStorageTraits::flush(&handle).unwrap();
    assert_eq!(inner.take(), 1);
    rt.block_on(AsyncWritableStorageTraits::flush(&handle))
        .unwrap();
    assert_eq!(inner.take(), 1);

    let metrics = PerformanceMetricsStorageAdapter::new(inner.clone());
    SyncWritableStorageTraits::flush(&metrics).unwrap();
    assert_eq!(inner.take(), 1);
    rt.block_on(AsyncWritableStorageTraits::flush(&metrics))
        .unwrap();
    assert_eq!(inner.take(), 1);

    let log = Arc::new(Mutex::new(Vec::<u8>::new()));
    let usage = UsageLogStorageAdapter::new(inner.clone(), log.clone(), String::new);
    SyncWritableStorageTraits::flush(&usage).unwrap();
    assert_eq!(inner.take(), 1);
    rt.block_on(AsyncWritableStorageTraits::flush(&usage))
        .unwrap();
    assert_eq!(inner.take(), 1);
    let log_text = String::from_utf8(log.lock().unwrap().clone()).unwrap();
    assert_eq!(log_text.matches("flush() -> Ok(())").count(), 2);

    let s2a = SyncToAsyncStorageAdapter::new(inner.clone(), TokioSpawnBlocking);
    rt.block_on(s2a.flush()).unwrap();
    assert_eq!(inner.take(), 1);

    let a2s = AsyncToSyncStorageAdapter::new(inner.clone(), TokioBlockOn(rt));
    a2s.flush().unwrap();
    assert_eq!(inner.take(), 1);
}

#[test]
fn adapters_forward_multipart_writers() -> Result<(), Box<dyn Error>> {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{
        AsyncListableStorageTraits, AsyncMultipartWriter, AsyncWritableStorageTraits, CowBytes,
        MultipartCapabilities, MultipartPatch, OffsetBytesIterator, StorageHandle, StoreKeys,
        StoreKeysPrefixes, StorePrefix, SyncListableStorageTraits, SyncMultipartWriter,
        SyncWritableStorageTraits, WriteHints, WritePayload,
    };

    struct MockMultipartStore {
        inner: Arc<MemoryStore>,
        multipart: MultipartCapabilities,
    }

    struct MockMultipartWriter {
        inner: Arc<MemoryStore>,
        key: StoreKey,
        patch: MultipartPatch,
        buf: Vec<u8>,
        finished: bool,
    }

    impl MockMultipartWriter {
        fn write_part(&mut self, part: CowBytes<'_>) {
            self.buf.extend_from_slice(&part);
        }

        fn patch_bytes(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
            let len = bytes.len() as u64;
            if !self.patch.supports_range(offset, len) {
                return Err(StorageError::Unsupported(
                    "patch outside supported prefix".to_string(),
                ));
            }
            let Some(end) = offset.checked_add(len) else {
                return Err(StorageError::Other("patch overflow".to_string()));
            };
            if end > self.buf.len() as u64 {
                return Err(StorageError::Other("patch past written bytes".to_string()));
            }
            let start = usize::try_from(offset).unwrap();
            let end = usize::try_from(end).unwrap();
            self.buf[start..end].copy_from_slice(&bytes);
            Ok(())
        }
    }

    impl SyncMultipartWriter for MockMultipartWriter {
        fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
            self.write_part(part);
            Ok(())
        }

        fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
            self.patch_bytes(offset, bytes)
        }

        fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
            self.finished = true;
            SyncWritableStorageTraits::set(&*self.inner, &self.key, self.buf.clone().into())
        }

        fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
            self.buf.clear();
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncMultipartWriter for MockMultipartWriter {
        async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
            self.write_part(part);
            Ok(())
        }

        async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
            self.patch_bytes(offset, bytes)
        }

        async fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
            self.finished = true;
            SyncWritableStorageTraits::set(&*self.inner, &self.key, self.buf.clone().into())
        }

        async fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
            self.buf.clear();
            Ok(())
        }
    }

    impl SyncReadableStorageTraits for MockMultipartStore {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            SyncReadableStorageTraits::get_partial_many(&*self.inner, key, byte_ranges)
        }
        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(&*self.inner, key)
        }
        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    impl SyncListableStorageTraits for MockMultipartStore {
        fn list(&self) -> Result<StoreKeys, StorageError> {
            SyncListableStorageTraits::list(&*self.inner)
        }
        fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
            SyncListableStorageTraits::list_prefix(&*self.inner, prefix)
        }
        fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            SyncListableStorageTraits::list_dir(&*self.inner, prefix)
        }
        fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
            SyncListableStorageTraits::size_prefix(&*self.inner, prefix)
        }
    }

    impl SyncWritableStorageTraits for MockMultipartStore {
        fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            SyncWritableStorageTraits::set(&*self.inner, key, value)
        }
        fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            SyncWritableStorageTraits::set_partial_many(&*self.inner, key, offset_values)
        }
        fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            SyncWritableStorageTraits::erase(&*self.inner, key)
        }
        fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            SyncWritableStorageTraits::erase_prefix(&*self.inner, prefix)
        }
        fn supports_set_partial(&self) -> bool {
            true
        }
        fn write_hints(&self) -> WriteHints {
            WriteHints::default()
                .with_supports_set_partial(true)
                .with_atomic_replace(true)
                .with_multipart(self.multipart)
        }
        fn set_multipart(
            &self,
            key: &StoreKey,
        ) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
            if !self.multipart.supported {
                return Err(StorageError::Unsupported("not supported".to_string()));
            }
            Ok(Box::new(MockMultipartWriter {
                inner: Arc::clone(&self.inner),
                key: key.clone(),
                patch: self.multipart.patch,
                buf: Vec::new(),
                finished: false,
            }))
        }

        fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for MockMultipartStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            AsyncReadableStorageTraits::get_partial_many(&*self.inner, key, byte_ranges).await
        }
        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            AsyncReadableStorageTraits::size_key(&*self.inner, key).await
        }
        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncListableStorageTraits for MockMultipartStore {
        async fn list(&self) -> Result<StoreKeys, StorageError> {
            AsyncListableStorageTraits::list(&*self.inner).await
        }
        async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
            AsyncListableStorageTraits::list_prefix(&*self.inner, prefix).await
        }
        async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            AsyncListableStorageTraits::list_dir(&*self.inner, prefix).await
        }
        async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
            AsyncListableStorageTraits::size_prefix(&*self.inner, prefix).await
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for MockMultipartStore {
        async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::set(&*self.inner, key, value).await
        }
        async fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::set_partial_many(&*self.inner, key, offset_values).await
        }
        async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase(&*self.inner, key).await
        }
        async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase_prefix(&*self.inner, prefix).await
        }
        fn supports_set_partial(&self) -> bool {
            true
        }
        fn write_hints(&self) -> WriteHints {
            SyncWritableStorageTraits::write_hints(self)
        }
        async fn set_multipart(
            &self,
            key: &StoreKey,
        ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
            if !self.multipart.supported {
                return Err(StorageError::Unsupported("not supported".to_string()));
            }
            Ok(Box::new(MockMultipartWriter {
                inner: Arc::clone(&self.inner),
                key: key.clone(),
                patch: self.multipart.patch,
                buf: Vec::new(),
                finished: false,
            }))
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    for patch in [
        MultipartPatch::Unsupported,
        MultipartPatch::Prefix(128),
        MultipartPatch::Anywhere,
    ] {
        let caps = MultipartCapabilities::default()
            .with_supported(true)
            .with_patch(patch)
            .with_min_part_size(5 * 1024 * 1024)
            .with_preferred_part_size(5 * 1024 * 1024);
        let mock = Arc::new(MockMultipartStore {
            inner: Arc::new(MemoryStore::new()),
            multipart: caps,
        });

        // Direct sync + handle + metrics + usage log
        zarrs_storage::store_test::store_multipart(&*mock)?;
        let handle = StorageHandle::new(mock.clone());
        zarrs_storage::store_test::store_multipart(&handle)?;
        let metrics = PerformanceMetricsStorageAdapter::new(mock.clone());
        zarrs_storage::store_test::store_multipart(&metrics)?;
        assert!(metrics.writes() > 0);
        assert!(metrics.bytes_written() > 0);
        let log = Arc::new(Mutex::new(Vec::<u8>::new()));
        let usage = UsageLogStorageAdapter::new(mock.clone(), log.clone(), String::new);
        zarrs_storage::store_test::store_multipart(&usage)?;
        let log_text = String::from_utf8(log.lock().unwrap().clone()).unwrap();
        assert!(log_text.contains("set_multipart("));
        assert!(log_text.contains("multipart_write("));
        assert!(log_text.contains("multipart_write_payload("));
        assert!(log_text.contains("multipart_patch("));
        assert!(log_text.contains("multipart_finish("));
        assert!(log_text.contains("multipart_abort("));

        // Async via SyncToAsync and direct async + AsyncToSync
        let rt = tokio::runtime::Runtime::new().unwrap();
        let s2a = Arc::new(SyncToAsyncStorageAdapter::new(
            mock.clone(),
            TokioSpawnBlocking,
        ));
        rt.block_on(zarrs_storage::store_test::async_store_multipart(&*s2a))?;
        rt.block_on(zarrs_storage::store_test::async_store_multipart(&handle))?;
        rt.block_on(zarrs_storage::store_test::async_store_multipart(&metrics))?;
        rt.block_on(zarrs_storage::store_test::async_store_multipart(&usage))?;

        let a2s = AsyncToSyncStorageAdapter::new(mock.clone(), TokioBlockOn(rt));
        zarrs_storage::store_test::store_multipart(&a2s)?;
    }

    // Verify exact metrics accounting for multipart calls
    let mock = Arc::new(MockMultipartStore {
        inner: Arc::new(MemoryStore::new()),
        multipart: MultipartCapabilities::default()
            .with_supported(true)
            .with_patch(MultipartPatch::Anywhere),
    });
    let metrics = PerformanceMetricsStorageAdapter::new(mock);
    let key = StoreKey::new("exact").unwrap();
    let mut writer = SyncWritableStorageTraits::set_multipart(&metrics, &key)?;
    writer.write(vec![1, 2].into())?;
    writer.write_payload(WritePayload::Vectored(vec![
        vec![3].into(),
        vec![4, 5].into(),
    ]))?;
    writer.patch(0, vec![9, 8].into())?;
    writer.finish()?;
    assert_eq!(metrics.writes(), 3);
    assert_eq!(metrics.bytes_written(), 7);
    Ok(())
}

#[test]
fn adapters_forward_read_hints() {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{ReadCoalescing, ReadHints, StorageHandle};

    struct ReadHintedStore(ReadHints);

    impl SyncReadableStorageTraits for ReadHintedStore {
        fn get_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            Ok(None)
        }
        fn size_key(&self, _key: &StoreKey) -> Result<Option<u64>, StorageError> {
            Ok(None)
        }
        fn supports_get_partial(&self) -> bool {
            self.0.supports_get_partial
        }
        fn read_hints(&self) -> ReadHints {
            self.0
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for ReadHintedStore {
        async fn get_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            Ok(None)
        }
        async fn size_key(&self, _key: &StoreKey) -> Result<Option<u64>, StorageError> {
            Ok(None)
        }
        fn supports_get_partial(&self) -> bool {
            self.0.supports_get_partial
        }
        fn read_hints(&self) -> ReadHints {
            self.0
        }
    }

    let expected = ReadHints::default()
        .with_supports_get_partial(true)
        .with_reports_size_on_partial_read(true)
        .with_supports_conditional_read(true)
        .with_coalescing(Some(ReadCoalescing::new(64 * 1024, 16 * 1024 * 1024)))
        .with_ranged_read_min_bytes(Some(16 * 1024 * 1024))
        .with_prefetch_bytes(Some(64 * 1024));
    let inner = Arc::new(ReadHintedStore(expected));

    let handle = StorageHandle::new(inner.clone());
    assert_eq!(SyncReadableStorageTraits::read_hints(&handle), expected);
    assert_eq!(AsyncReadableStorageTraits::read_hints(&handle), expected);

    let metrics = PerformanceMetricsStorageAdapter::new(inner.clone());
    assert_eq!(SyncReadableStorageTraits::read_hints(&metrics), expected);
    assert_eq!(AsyncReadableStorageTraits::read_hints(&metrics), expected);

    let usage = UsageLogStorageAdapter::new(
        inner.clone(),
        Arc::new(Mutex::new(Vec::<u8>::new())),
        String::new,
    );
    assert_eq!(SyncReadableStorageTraits::read_hints(&usage), expected);
    assert_eq!(AsyncReadableStorageTraits::read_hints(&usage), expected);

    let s2a = SyncToAsyncStorageAdapter::new(inner.clone(), TokioSpawnBlocking);
    assert_eq!(s2a.read_hints(), expected);

    let rt = tokio::runtime::Runtime::new().unwrap();
    let a2s = AsyncToSyncStorageAdapter::new(inner, TokioBlockOn(rt));
    assert_eq!(a2s.read_hints(), expected);
}

#[test]
fn adapters_forward_get_partial_many_with_meta() -> Result<(), Box<dyn Error>> {
    use futures::TryStreamExt;
    use std::sync::Mutex;
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::{
        AsyncBytesIterator, ObjectVersion, PartialReadMeta, PartialReadOptions, ReadHints,
        StorageHandle, SyncBytesIterator, SyncWritableStorageTraits,
    };

    struct VersionedStore {
        inner: MemoryStore,
        version: ObjectVersion,
    }

    impl SyncReadableStorageTraits for VersionedStore {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            SyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges)
        }

        fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            if let Some(expected) = options.if_match {
                if expected != &self.version {
                    return Err(StorageError::PreconditionFailed(key.clone()));
                }
            }
            let Some((iter, mut meta)) = SyncReadableStorageTraits::get_partial_many_with_meta(
                &self.inner,
                key,
                byte_ranges,
                &PartialReadOptions::default(),
            )?
            else {
                return Ok(None);
            };
            meta.version = Some(self.version.clone());
            Ok(Some((iter, meta)))
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(&self.inner, key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }

        fn read_hints(&self) -> ReadHints {
            ReadHints::default()
                .with_supports_get_partial(true)
                .with_reports_size_on_partial_read(true)
                .with_supports_conditional_read(true)
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for VersionedStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges).await
        }

        async fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            if let Some(expected) = options.if_match {
                if expected != &self.version {
                    return Err(StorageError::PreconditionFailed(key.clone()));
                }
            }
            let Some((iter, mut meta)) = AsyncReadableStorageTraits::get_partial_many_with_meta(
                &self.inner,
                key,
                byte_ranges,
                &PartialReadOptions::default(),
            )
            .await?
            else {
                return Ok(None);
            };
            meta.version = Some(self.version.clone());
            Ok(Some((iter, meta)))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            AsyncReadableStorageTraits::size_key(&self.inner, key).await
        }

        fn supports_get_partial(&self) -> bool {
            true
        }

        fn read_hints(&self) -> ReadHints {
            SyncReadableStorageTraits::read_hints(self)
        }
    }

    let version = ObjectVersion::new("\"v1\"");
    let wrong = ObjectVersion::new("\"v2\"");
    let store = Arc::new(VersionedStore {
        inner: MemoryStore::new(),
        version: version.clone(),
    });
    let key = StoreKey::new("k").unwrap();
    SyncWritableStorageTraits::set(&store.inner, &key, vec![10, 20, 30, 40].into())?;

    let check_sync = |s: &dyn SyncReadableStorageTraits| -> Result<(), Box<dyn Error>> {
        let (iter, meta) = s
            .get_partial_many_with_meta(
                &key,
                Box::new([ByteRange::Suffix(2)].into_iter()),
                &PartialReadOptions::default().with_if_match(Some(&version)),
            )?
            .unwrap();
        assert_eq!(iter.collect::<Result<Vec<_>, _>>()?, vec![vec![30, 40]]);
        assert_eq!(meta.total_size, Some(4));
        assert_eq!(meta.version, Some(version.clone()));

        let err = s
            .get_partial_many_with_meta(
                &key,
                Box::new([ByteRange::Suffix(2)].into_iter()),
                &PartialReadOptions::default().with_if_match(Some(&wrong)),
            )
            .err()
            .unwrap();
        assert!(matches!(err, StorageError::PreconditionFailed(ref k) if k == &key));
        Ok(())
    };

    let handle = StorageHandle::new(store.clone());
    check_sync(&handle)?;

    let metrics = PerformanceMetricsStorageAdapter::new(store.clone());
    check_sync(&metrics)?;
    assert_eq!(metrics.size_queries(), 0);
    assert_eq!(metrics.reads(), 1);
    assert_eq!(metrics.bytes_read(), 2);

    let log = Arc::new(Mutex::new(Vec::<u8>::new()));
    let usage = UsageLogStorageAdapter::new(store.clone(), log.clone(), String::new);
    check_sync(&usage)?;
    assert!(String::from_utf8(log.lock().unwrap().clone())
        .unwrap()
        .contains("get_partial_many_with_meta(k"));

    let rt = tokio::runtime::Runtime::new().unwrap();
    let s2a = Arc::new(SyncToAsyncStorageAdapter::new(
        store.clone(),
        TokioSpawnBlocking,
    ));
    rt.block_on(async {
        for async_store in [
            Arc::new(StorageHandle::new(store.clone())) as Arc<dyn AsyncReadableStorageTraits>,
            Arc::new(PerformanceMetricsStorageAdapter::new(store.clone())),
            Arc::new(UsageLogStorageAdapter::new(
                store.clone(),
                Arc::new(Mutex::new(Vec::<u8>::new())),
                String::new,
            )),
            s2a.clone(),
        ] {
            let (iter, meta) = async_store
                .get_partial_many_with_meta(
                    &key,
                    Box::new([ByteRange::Suffix(2)].into_iter()),
                    &PartialReadOptions::default().with_if_match(Some(&version)),
                )
                .await?
                .unwrap();
            assert_eq!(iter.try_collect::<Vec<_>>().await?, vec![vec![30, 40]]);
            assert_eq!(meta.total_size, Some(4));
            assert_eq!(meta.version, Some(version.clone()));

            let err = async_store
                .get_partial_many_with_meta(
                    &key,
                    Box::new([ByteRange::Suffix(2)].into_iter()),
                    &PartialReadOptions::default().with_if_match(Some(&wrong)),
                )
                .await
                .err()
                .unwrap();
            assert!(matches!(err, StorageError::PreconditionFailed(ref k) if k == &key));
        }
        Ok::<_, Box<dyn Error>>(())
    })?;

    let a2s = AsyncToSyncStorageAdapter::new(store, TokioBlockOn(rt));
    check_sync(&a2s)?;
    Ok(())
}
