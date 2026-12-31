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

use ambisync::ambisync;
use std::sync::atomic::{AtomicUsize, Ordering};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::storage_adapter::usage_log::UsageLogStorageAdapter;
use zarrs_storage::{
    AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits, Bytes,
    CowBytes, MaybeBytes, OffsetBytesIterator, PartialValues, StorageError, StorageHandle,
    StoreKey, StorePrefix, SyncMaybePartialValues, SyncReadableStorageTraits,
    SyncWritableStorageTraits,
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
    ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
        Ok((key.as_str() != "missing")
            .then(|| PartialValues::new(Box::new(self.values(ranges.count())) as _)))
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
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        use futures::StreamExt;
        Ok((key.as_str() != "missing").then(|| {
            PartialValues::new(
                futures::stream::iter(self.values(ranges.count()))
                    .then(|value| async {
                        tokio::task::yield_now().await;
                        value
                    })
                    .boxed(),
            )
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
    let partial = adapter.get_partial_many(&key, ranges()).unwrap().unwrap();
    assert_eq!(partial.size, None);
    let mut results = partial.values;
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
        .values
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
fn adapters_forward_flush() {
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;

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
        fn flush(&self) -> Result<(), StorageError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            false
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
        async fn flush(&self) -> Result<(), StorageError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            false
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

/// A store that supports only the methods for a single value.
struct SingleValueStore;

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncReadableStorageTraits for SingleValueStore {
    async fn get(&self, _key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        Ok(Some(Bytes::from_static(b"get")))
    }

    async fn get_partial(
        &self,
        _key: &StoreKey,
        _byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        Ok(Some(Bytes::from_static(b"get_partial")))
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

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncWritableStorageTraits for SingleValueStore {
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

#[tokio::test]
async fn sync_to_async_forwards_single_value_methods() -> Result<(), Box<dyn Error>> {
    let store = SyncToAsyncStorageAdapter::new(Arc::new(SingleValueStore), TokioSpawnBlocking);
    let key = StoreKey::new("key")?;
    assert_eq!(store.get(&key).await?.unwrap(), b"get".as_slice());
    assert_eq!(
        store
            .get_partial(&key, ByteRange::Suffix(1))
            .await?
            .unwrap(),
        b"get_partial".as_slice()
    );
    store.set_partial(&key, 0, vec![0].into()).await?;
    Ok(())
}

#[test]
fn async_to_sync_forwards_single_value_methods() -> Result<(), Box<dyn Error>> {
    let store = AsyncToSyncStorageAdapter::new(
        Arc::new(SingleValueStore),
        TokioBlockOn(tokio::runtime::Runtime::new()?),
    );
    let key = StoreKey::new("key")?;
    assert_eq!(store.get(&key)?.unwrap(), b"get".as_slice());
    assert_eq!(
        store.get_partial(&key, ByteRange::Suffix(1))?.unwrap(),
        b"get_partial".as_slice()
    );
    store.set_partial(&key, 0, vec![0].into())?;
    Ok(())
}

#[ambisync::test]
async fn async_storage_handle_forwards_single_value_methods() -> Result<(), Box<dyn Error>> {
    let store = StorageHandle::new(Arc::new(SingleValueStore));
    let key = StoreKey::new("key")?;
    let value = AsyncReadableStorageTraits::get(&store, &key).await?;
    assert_eq!(value.unwrap(), b"get".as_slice());
    let value = AsyncReadableStorageTraits::get_partial(&store, &key, ByteRange::Suffix(1)).await?;
    assert_eq!(value.unwrap(), b"get_partial".as_slice());
    AsyncWritableStorageTraits::set_partial(&store, &key, 0, vec![0].into()).await?;
    Ok(())
}

#[test]
fn adapters_report_size_on_partial_read() -> Result<(), Box<dyn Error>> {
    use futures::TryStreamExt;
    use std::sync::Mutex;
    use zarrs_storage::storage_adapter::deferred_write::DeferredWriteStorageAdapter;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;

    let key = StoreKey::new("k")?;
    let ranges = || Box::new([ByteRange::Suffix(2)].into_iter());
    let store = Arc::new(MemoryStore::new());
    SyncWritableStorageTraits::set(&store, &key, vec![10, 20, 30, 40].into())?;
    let rt = tokio::runtime::Runtime::new()?;

    let check_sync = |store: &dyn SyncReadableStorageTraits, size| {
        let partial = store.get_partial_many(&key, ranges()).unwrap().unwrap();
        assert_eq!(partial.size, Some(size));
        let values = partial.values.collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(values, [vec![30, 40]]);
    };
    let check_async = |store: &dyn AsyncReadableStorageTraits, size| {
        rt.block_on(async {
            let partial = store
                .get_partial_many(&key, ranges())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(partial.size, Some(size));
            let values = partial.values.try_collect::<Vec<_>>().await.unwrap();
            assert_eq!(values, [vec![30, 40]]);
        });
    };

    check_sync(&store, 4);
    check_async(&store, 4);

    let handle = StorageHandle::new(store.clone());
    check_sync(&handle, 4);
    check_async(&handle, 4);

    let metrics = PerformanceMetricsStorageAdapter::new(store.clone());
    check_sync(&metrics, 4);
    check_async(&metrics, 4);
    assert_eq!(metrics.size_queries(), 0);

    let log = Arc::new(Mutex::new(Vec::<u8>::new()));
    let usage = UsageLogStorageAdapter::new(store.clone(), log, String::new);
    check_sync(&usage, 4);
    check_async(&usage, 4);

    let sync_to_async = Arc::new(SyncToAsyncStorageAdapter::new(
        store.clone(),
        TokioSpawnBlocking,
    ));
    check_async(&sync_to_async, 4);
    check_sync(
        &AsyncToSyncStorageAdapter::new(
            sync_to_async,
            TokioBlockOn(tokio::runtime::Runtime::new()?),
        ),
        4,
    );

    // The size is that of the value in whichever store served the read
    let deferred = DeferredWriteStorageAdapter::new(Arc::new(MemoryStore::new()), store.clone());
    check_sync(&deferred, 4);
    SyncWritableStorageTraits::set(&deferred, &key, vec![0, 10, 20, 30, 40].into())?;
    check_sync(&deferred, 5);

    let deferred = DeferredWriteStorageAdapter::new(Arc::new(MemoryStore::new()), store);
    check_async(&deferred, 4);
    rt.block_on(AsyncWritableStorageTraits::set(
        &deferred,
        &key,
        vec![0, 10, 20, 30, 40].into(),
    ))?;
    check_async(&deferred, 5);
    Ok(())
}
