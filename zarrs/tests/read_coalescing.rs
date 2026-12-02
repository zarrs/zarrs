#![allow(missing_docs)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zarrs::array::codec::Crc32cCodec;
use zarrs::array::{Array, ArrayBuilder, ArraySubset, Resources, data_type};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{
    ReadCoalescing, ReadHints, StorageError, StoreKey, SyncMaybeBytesIterator,
    SyncReadableStorageTraits,
};

/// A store with a read coalescing hint that records the byte ranges of each request.
struct RecordingStore {
    inner: Arc<MemoryStore>,
    coalescing: Option<ReadCoalescing>,
    requests: Mutex<Vec<Vec<ByteRange>>>,
}

impl SyncReadableStorageTraits for RecordingStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        self.requests.lock().unwrap().push(byte_ranges.clone());
        self.inner
            .get_partial_many(key, Box::new(byte_ranges.into_iter()))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_coalescing(self.coalescing)
    }
}

/// Build an uncompressed 32x32 uint16 array in one shard of 8x8 subchunks of 4x4 elements.
fn build_sharded_memory_store(with_crc32c: bool, sequential_write: bool) -> Arc<MemoryStore> {
    let inner = Arc::new(MemoryStore::new());
    let mut builder = ArrayBuilder::new(vec![32, 32], vec![32, 32], data_type::uint16(), 0u16);
    builder.subchunk_shape(vec![4, 4]);
    if with_crc32c {
        builder.bytes_to_bytes_codecs(vec![Arc::new(Crc32cCodec::new())]);
    }
    let array = builder.build(inner.clone(), "/array").unwrap();
    array.store_metadata().unwrap();
    let elements: Vec<u16> = (0..32 * 32).collect();
    let write_resources = if sequential_write {
        Resources::default().with_compute_target(1)
    } else {
        Resources::default()
    };
    array
        .store_array_subset(&array.subset_all(), elements, &write_resources)
        .unwrap();
    assert!(
        inner
            .get(&"array/c/0/0".try_into().unwrap())
            .unwrap()
            .is_some()
    );
    inner
}

/// The number of storage requests and the elements of a read of a row of the subchunks of a shard.
fn read_subchunk_row(
    coalescing: Option<ReadCoalescing>,
    coalescing_override: Option<ReadCoalescing>,
    with_crc32c: bool,
    sequential_write: bool,
) -> (Vec<Vec<ByteRange>>, Vec<u16>) {
    let inner = build_sharded_memory_store(with_crc32c, sequential_write);
    let store = Arc::new(RecordingStore {
        inner,
        coalescing,
        requests: Mutex::default(),
    });
    let array = Array::open(store.clone(), "/array").unwrap();
    store.requests.lock().unwrap().clear();
    let resources = Resources::default().with_read_coalescing(coalescing_override);
    let elements: Vec<u16> = array
        .retrieve_array_subset(&ArraySubset::new_with_ranges(&[4..8, 0..32]), &resources)
        .unwrap();
    let requests = store.requests.lock().unwrap().clone();
    (requests, elements)
}

#[test]
fn subchunk_reads_are_coalesced() {
    let expected: Vec<u16> = (4 * 32..8 * 32).collect();

    // The shard index, then each subchunk of the row
    let (requests, elements) = read_subchunk_row(None, None, false, false);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 1 + 8);

    // The shard index, then the row of subchunks (which need not be adjacent in the shard)
    let coalescing = Some(ReadCoalescing::new(4096, 1024 * 1024));
    let (requests, elements) = read_subchunk_row(coalescing, None, false, false);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 2);

    // Disabled by a resource override
    let (requests, elements) =
        read_subchunk_row(coalescing, Some(ReadCoalescing::new(0, 0)), false, false);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 1 + 8);

    // Enabled by a resource override
    let (requests, elements) = read_subchunk_row(None, coalescing, false, false);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 2);

    // Large spans split at max_coalesced_bytes when subchunks are contiguous
    // (8 subchunks of 32 bytes = 256 bytes; cap at 96 -> 3 fetches of 96, 96, 64)
    let (requests, elements) =
        read_subchunk_row(Some(ReadCoalescing::new(4096, 96)), None, false, true);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 1 + 3);

    // Works transparently with crc32c-framed subchunks
    let (requests, elements) = read_subchunk_row(coalescing, None, true, false);
    assert_eq!(elements, expected);
    assert_eq!(requests.len(), 2);

    // Partial reads cutting across multiple subchunks also coalesce into one request
    let inner = build_sharded_memory_store(false, false);
    let store = Arc::new(RecordingStore {
        inner,
        coalescing,
        requests: Mutex::default(),
    });
    let array = Array::open(store.clone(), "/array").unwrap();
    store.requests.lock().unwrap().clear();
    let partial_subset = ArraySubset::new_with_ranges(&[5..7, 0..32]);
    let partial: Vec<u16> = array
        .retrieve_array_subset(&partial_subset, &Resources::default())
        .unwrap();
    let expected_partial: Vec<u16> = (5 * 32..7 * 32).collect();
    assert_eq!(partial, expected_partial);
    assert_eq!(store.requests.lock().unwrap().len(), 2);
}

#[test]
fn single_step_multi_range_bytes_read_is_coalesced() {
    // Unsharded 8x16 u16 chunk; reading columns 0..4 across 4 rows emits 4 byte ranges with 24-byte gaps.
    let inner = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![8, 16], vec![8, 16], data_type::uint16(), 0u16)
        .build(inner.clone(), "/array")
        .unwrap();
    array.store_metadata().unwrap();
    let elements: Vec<u16> = (0..8 * 16).collect();
    array
        .store_array_subset(
            &array.subset_all(),
            elements.as_slice(),
            &Resources::default(),
        )
        .unwrap();

    let subset = ArraySubset::new_with_ranges(&[0..4, 0..4]);
    let expected: Vec<u16> = (0..4u16)
        .flat_map(|r| (0..4u16).map(move |c| r * 16 + c))
        .collect();

    // Without coalescing: 1 request containing 4 separate ranges
    let store_no = Arc::new(RecordingStore {
        inner: inner.clone(),
        coalescing: None,
        requests: Mutex::default(),
    });
    let array_no = Array::open(store_no.clone(), "/array").unwrap();
    store_no.requests.lock().unwrap().clear();
    let out_no: Vec<u16> = array_no
        .retrieve_array_subset(&subset, &Resources::default())
        .unwrap();
    assert_eq!(out_no, expected);
    let reqs_no = store_no.requests.lock().unwrap();
    assert_eq!(reqs_no.len(), 1);
    assert_eq!(reqs_no[0].len(), 4);

    // With coalescing (max_gap >= 24): collapses all 4 ranges into 1 single range!
    let store_yes = Arc::new(RecordingStore {
        inner,
        coalescing: Some(ReadCoalescing::new(64, 4096)),
        requests: Mutex::default(),
    });
    let array_yes = Array::open(store_yes.clone(), "/array").unwrap();
    store_yes.requests.lock().unwrap().clear();
    let out_yes: Vec<u16> = array_yes
        .retrieve_array_subset(&subset, &Resources::default())
        .unwrap();
    assert_eq!(out_yes, expected);
    let reqs_yes = store_yes.requests.lock().unwrap();
    assert_eq!(reqs_yes.len(), 1);
    assert_eq!(reqs_yes[0].len(), 1);
}

#[test]
fn sync_io_target_limits_concurrent_subchunk_reads() {
    struct DelayedStore {
        inner: Arc<MemoryStore>,
        in_flight: AtomicUsize,
        peak: AtomicUsize,
    }

    impl SyncReadableStorageTraits for DelayedStore {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(cur, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            let res = self.inner.get_partial_many(key, byte_ranges);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            res
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            self.inner.size_key(key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    let inner = build_sharded_memory_store(false, false);
    let store = Arc::new(DelayedStore {
        inner,
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let array = Array::open(store.clone(), "/array").unwrap();
    store.peak.store(0, Ordering::SeqCst);

    let resources = Resources::default()
        .with_compute_target(8)
        .with_io_target(2);
    let out: Vec<u16> = array
        .retrieve_array_subset(&ArraySubset::new_with_ranges(&[0..8, 0..32]), &resources)
        .unwrap();
    let expected: Vec<u16> = (0..8 * 32).collect();
    assert_eq!(out, expected);
    assert!(
        store.peak.load(Ordering::SeqCst) <= 2,
        "peak in-flight {} exceeded io_target 2",
        store.peak.load(Ordering::SeqCst)
    );
}

#[cfg(feature = "async")]
mod asynchronous {
    use super::*;
    use zarrs::storage::{AsyncMaybeBytesIterator, AsyncReadableStorageTraits};

    /// An asynchronous store with a read coalescing hint that records the byte ranges of each request.
    struct AsyncRecordingStore {
        inner: Arc<MemoryStore>,
        coalescing: Option<ReadCoalescing>,
        requests: Mutex<Vec<Vec<ByteRange>>>,
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for AsyncRecordingStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
            self.requests.lock().unwrap().push(byte_ranges.clone());
            AsyncReadableStorageTraits::get_partial_many(
                &self.inner,
                key,
                Box::new(byte_ranges.into_iter()),
            )
            .await
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            AsyncReadableStorageTraits::size_key(&self.inner, key).await
        }

        fn supports_get_partial(&self) -> bool {
            true
        }

        fn read_hints(&self) -> ReadHints {
            ReadHints::default()
                .with_supports_get_partial(true)
                .with_reports_size_on_partial_read(true)
                .with_coalescing(self.coalescing)
        }
    }

    async fn read_subchunk_row(
        coalescing: Option<ReadCoalescing>,
        coalescing_override: Option<ReadCoalescing>,
        with_crc32c: bool,
        sequential_write: bool,
    ) -> (Vec<Vec<ByteRange>>, Vec<u16>) {
        let inner = build_sharded_memory_store(with_crc32c, sequential_write);
        let store = Arc::new(AsyncRecordingStore {
            inner,
            coalescing,
            requests: Mutex::default(),
        });
        let array = Array::async_open(store.clone(), "/array").await.unwrap();
        store.requests.lock().unwrap().clear();
        let resources = Resources::default().with_read_coalescing(coalescing_override);
        let elements: Vec<u16> = array
            .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[4..8, 0..32]), &resources)
            .await
            .unwrap();
        let requests = store.requests.lock().unwrap().clone();
        (requests, elements)
    }

    #[tokio::test]
    async fn async_subchunk_reads_are_coalesced() {
        let expected: Vec<u16> = (4 * 32..8 * 32).collect();

        let (requests, elements) = read_subchunk_row(None, None, false, false).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 1 + 8);

        let coalescing = Some(ReadCoalescing::new(4096, 1024 * 1024));
        let (requests, elements) = read_subchunk_row(coalescing, None, false, false).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 2);

        // Disabled by resource override
        let (requests, elements) =
            read_subchunk_row(coalescing, Some(ReadCoalescing::new(0, 0)), false, false).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 1 + 8);

        // Enabled by resource override
        let (requests, elements) = read_subchunk_row(None, coalescing, false, false).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 2);

        // Large spans split at max_coalesced_bytes when subchunks are contiguous
        let (requests, elements) =
            read_subchunk_row(Some(ReadCoalescing::new(4096, 96)), None, false, true).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 1 + 3);

        // Works with crc32c-framed subchunks
        let (requests, elements) = read_subchunk_row(coalescing, None, true, false).await;
        assert_eq!(elements, expected);
        assert_eq!(requests.len(), 2);
    }

    #[tokio::test]
    async fn async_io_target_controls_concurrent_subchunk_reads() {
        struct AsyncDelayedStore {
            inner: Arc<MemoryStore>,
            in_flight: AtomicUsize,
            peak: AtomicUsize,
        }

        #[maybe_send_sync::async_trait]
        impl AsyncReadableStorageTraits for AsyncDelayedStore {
            async fn get_partial_many<'a>(
                &'a self,
                key: &StoreKey,
                byte_ranges: ByteRangeIterator<'a>,
            ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
                let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(2)).await;
                let res =
                    AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges)
                        .await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                res
            }

            async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
                AsyncReadableStorageTraits::size_key(&self.inner, key).await
            }

            fn supports_get_partial(&self) -> bool {
                true
            }
        }

        let inner = build_sharded_memory_store(false, false);
        let store = Arc::new(AsyncDelayedStore {
            inner,
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        });
        let array = Array::async_open(store.clone(), "/array").await.unwrap();

        // io_target = 3 caps peak in-flight at 3 even with 16 subchunks
        store.peak.store(0, Ordering::SeqCst);
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(3);
        let out: Vec<u16> = array
            .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[0..8, 0..32]), &resources)
            .await
            .unwrap();
        let expected: Vec<u16> = (0..8 * 32).collect();
        assert_eq!(out, expected);
        let peak = store.peak.load(Ordering::SeqCst);
        assert!(
            (2..=3).contains(&peak),
            "expected peak in 2..=3, got {peak}"
        );

        // io_target = 16 overlaps all 16 subchunks even when compute_target = 1
        store.peak.store(0, Ordering::SeqCst);
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16);
        let out: Vec<u16> = array
            .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[0..8, 0..32]), &resources)
            .await
            .unwrap();
        assert_eq!(out, expected);
        assert_eq!(store.peak.load(Ordering::SeqCst), 16);
    }
}
