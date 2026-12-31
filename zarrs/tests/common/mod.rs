//! Items shared by the integration tests.
#![allow(dead_code)]

use std::sync::Mutex;

use ambisync::ambisync;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
#[cfg(feature = "async")]
use zarrs::storage::storage_adapter::sync_to_async::SyncToAsyncSpawnBlocking;
use zarrs::storage::store::MemoryStore;
#[ambisync]
use zarrs::storage::{
    AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{
    CowBytes, OffsetBytesIterator, PartialValues, StorageError, StoreKey, StorePrefix,
};

/// Spawns blocking tasks with [`tokio`].
#[cfg(feature = "async")]
pub(crate) struct TokioSpawnBlocking;

#[cfg(feature = "async")]
impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
    async fn spawn_blocking<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        tokio::task::spawn_blocking(f).await.unwrap()
    }
}

/// An operation on a key of a [`TestStore`].
#[derive(Debug)]
pub(crate) enum Operation {
    /// A read of byte ranges, which are `[0..]` for a whole value.
    Read(Vec<ByteRange>),
    /// A query of the size of a value.
    Size,
    /// A write of a whole value of `len` bytes, at `address` in memory.
    Write {
        address: usize,
        len: usize,
    },
    /// A write of byte ranges.
    WritePartial,
    Erase,
}

type FailurePredicate = Box<dyn Fn(&StoreKey, &Operation) -> bool + Send + Sync>;

#[derive(Default)]
struct Record {
    operations: Vec<(StoreKey, Operation)>,
    active: usize,
    peak: usize,
}

/// A [`MemoryStore`] that records the operations on its keys, and can fail them.
///
/// Erasing a prefix is not recorded and does not fail.
#[derive(Default)]
pub(crate) struct TestStore {
    inner: MemoryStore,
    record: Mutex<Record>,
    fails: Mutex<Option<FailurePredicate>>,
    omit_size: bool,
}

impl TestStore {
    /// A store that does not report the size of a value with partial reads.
    pub(crate) fn without_size() -> Self {
        Self {
            omit_size: true,
            ..Self::default()
        }
    }

    /// The underlying store, whose operations are not recorded and do not fail.
    pub(crate) fn inner(&self) -> &MemoryStore {
        &self.inner
    }

    /// Fail the operations for which `fails` returns `true`, in place of any earlier condition.
    pub(crate) fn fail_if(
        &self,
        fails: impl Fn(&StoreKey, &Operation) -> bool + Send + Sync + 'static,
    ) {
        *self.fails.lock().unwrap() = Some(Box::new(fails));
    }

    pub(crate) fn stop_failing(&self) {
        *self.fails.lock().unwrap() = None;
    }

    /// Take the operations recorded so far, including those that failed.
    pub(crate) fn take_operations(&self) -> Vec<(StoreKey, Operation)> {
        std::mem::take(&mut self.record.lock().unwrap().operations)
    }

    /// The peak number of operations in progress.
    pub(crate) fn peak(&self) -> usize {
        self.record.lock().unwrap().peak
    }

    /// Clear the recorded operations and the peak.
    pub(crate) fn reset(&self) {
        *self.record.lock().unwrap() = Record::default();
    }
}

#[ambisync]
impl TestStore {
    /// Record an operation, let other operations start, and then fail if it should.
    async fn async_begin(&self, key: &StoreKey, operation: Operation) -> Result<(), StorageError> {
        let fails =
            (self.fails.lock().unwrap().as_ref()).is_some_and(|fails| fails(key, &operation));
        {
            let mut record = self.record.lock().unwrap();
            record.operations.push((key.clone(), operation));
            record.active += 1;
            record.peak = record.peak.max(record.active);
        }
        ambisync::alt!(
            sync => std::thread::sleep(std::time::Duration::from_millis(1)),
            async => tokio::task::yield_now().await
        );
        self.record.lock().unwrap().active -= 1;
        if fails {
            Err(StorageError::Other(format!("injected failure of {key}")))
        } else {
            Ok(())
        }
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncReadableStorageTraits for TestStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        let byte_ranges: Vec<_> = byte_ranges.collect();
        self.async_begin(key, Operation::Read(byte_ranges.clone()))
            .await?;
        let byte_ranges = Box::new(byte_ranges.into_iter());
        let partial =
            AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges).await?;
        Ok(partial.map(|partial| {
            if self.omit_size {
                PartialValues::new(partial.values)
            } else {
                partial
            }
        }))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.async_begin(key, Operation::Size).await?;
        AsyncReadableStorageTraits::size_key(&self.inner, key).await
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl AsyncWritableStorageTraits for TestStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let operation = Operation::Write {
            address: value.as_ptr() as usize,
            len: value.len(),
        };
        self.async_begin(key, operation).await?;
        AsyncWritableStorageTraits::set(&self.inner, key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.async_begin(key, Operation::WritePartial).await?;
        AsyncWritableStorageTraits::set_partial_many(&self.inner, key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.async_begin(key, Operation::Erase).await?;
        AsyncWritableStorageTraits::erase(&self.inner, key).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase_prefix(&self.inner, prefix).await
    }

    async fn flush(&self) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::flush(&self.inner).await
    }

    fn supports_set_partial(&self) -> bool {
        true
    }
}
