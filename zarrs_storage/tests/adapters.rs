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
