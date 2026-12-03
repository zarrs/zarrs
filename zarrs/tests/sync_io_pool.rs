#![allow(missing_docs, clippy::cast_possible_truncation)]
#![cfg(not(target_arch = "wasm32"))]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use zarrs::array::{CodecOptions, Resources};
use zarrs::storage::StorageError;
use zarrs::storage::byte_range::ByteRangeIterator;

#[test]
fn sync_io_pool_probe_first_synthetic_fork_promotes_slow_and_stays_inline_fast() {
    use zarrs::array::codec::{SyncBytesPartialDecoderTraits, driver};
    use zarrs_codec::CowBytes;
    use zarrs_codec::plan::{ByteSource, Children, Join, Outcome, Reads, Task, TaskValue};
    use zarrs_storage::byte_range::ByteRange;

    struct SyntheticHandle {
        delay: Duration,
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
    }

    impl SyncBytesPartialDecoderTraits for SyntheticHandle {
        fn exists(&self) -> Result<bool, StorageError> {
            Ok(true)
        }

        fn size(&self) -> Result<Option<u64>, StorageError> {
            Ok(Some(64))
        }

        fn size_held(&self) -> usize {
            0
        }

        fn partial_decode_many(
            &self,
            decoded_regions: ByteRangeIterator,
            _options: &CodecOptions,
            _resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
            let cur = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak_in_flight.fetch_max(cur, Ordering::Relaxed);
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            let out = decoded_regions
                .map(|r| match r {
                    ByteRange::FromStart(offset, Some(len)) => {
                        CowBytes::from(vec![offset as u8; len as usize])
                    }
                    ByteRange::FromStart(..) | ByteRange::Suffix(_) => CowBytes::from(vec![0u8; 4]),
                })
                .collect();
            self.in_flight.fetch_sub(1, Ordering::Relaxed);
            Ok(Some(out))
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    let make_fork = || {
        let children: Vec<Task<'static>> = (0..12u64)
            .map(|i| {
                Task::read(
                    ByteSource::external(),
                    [ByteRange::FromStart(i, Some(4))],
                    move |reads, _ctx| {
                        let Reads::Present { slices, .. } = reads else {
                            panic!("expected Present reads");
                        };
                        let slice = slices[0].as_ref();
                        assert_eq!(slice, &[i as u8; 4]);
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![
                            i as u8,
                        ]))))
                    },
                )
            })
            .collect();
        Task::ready(Outcome::Fork {
            children: Children::Tasks(children),
            join: Some(Join::collect(|values, _ctx| {
                let bytes: Vec<u8> = values
                    .into_iter()
                    .map(|v| match v {
                        TaskValue::Bytes(b) => b[0],
                        _ => unreachable!(),
                    })
                    .collect();
                Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(bytes))))
            })),
        })
    };

    let resources = Resources::default()
        .with_compute_target(1)
        .with_io_target(12);

    // 1. Slow handle with NO prior root read triggers `ProbeFirst`, measures item 0 (8 ms >= 100 µs),
    //    and dispatches the remaining 11 items concurrently on IoPool.
    let slow = SyntheticHandle {
        delay: Duration::from_millis(8),
        in_flight: AtomicUsize::new(0),
        peak_in_flight: AtomicUsize::new(0),
    };
    let val = driver::drive(make_fork(), &slow, &CodecOptions::default(), &resources).unwrap();
    let TaskValue::Bytes(bytes) = val else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes.as_ref(), &(0..12u8).collect::<Vec<_>>());
    assert!(
        slow.peak_in_flight.load(Ordering::Relaxed) >= 6,
        "expected ProbeFirst to promote slow fork to IoPool, got peak={}",
        slow.peak_in_flight.load(Ordering::Relaxed)
    );

    // 2. Fast handle triggers `ProbeFirst`, measures item 0 below the threshold, and finishes
    //    inline. The threshold is raised so scheduling delays on a loaded machine cannot exceed it.
    let fast = SyntheticHandle {
        delay: Duration::ZERO,
        in_flight: AtomicUsize::new(0),
        peak_in_flight: AtomicUsize::new(0),
    };
    let fast_resources = resources.with_sync_io_pool_threshold(Some(Duration::from_secs(1)));
    let val = driver::drive(
        make_fork(),
        &fast,
        &CodecOptions::default(),
        &fast_resources,
    )
    .unwrap();
    let TaskValue::Bytes(bytes) = val else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes.as_ref(), &(0..12u8).collect::<Vec<_>>());
    assert_eq!(fast.peak_in_flight.load(Ordering::Relaxed), 1);
}

#[cfg(feature = "sharding")]
mod sharded {
    use std::collections::HashSet;
    use std::fmt;
    use std::num::NonZeroU64;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::thread::ThreadId;

    use zarrs::array::{Array, ArrayBuilder, ArraySubset, data_type};
    use zarrs::storage::store::MemoryStore;
    use zarrs::storage::{
        MaybeBytes, PartialReadMeta, PartialReadOptions, ReadCoalescing, ReadHints, StoreKey,
        SyncBytesIterator, SyncMaybeBytesIterator, SyncReadableStorageTraits,
    };

    use super::*;

    struct InstrumentedStore {
        inner: Arc<MemoryStore>,
        delay: Duration,
        coalescing: Option<ReadCoalescing>,
        requests: AtomicUsize,
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
        thread_ids: Mutex<HashSet<ThreadId>>,
        fail_on_request: AtomicUsize,
        reentrant: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        reentrant_fired: AtomicBool,
    }

    impl fmt::Debug for InstrumentedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("InstrumentedStore")
                .field("delay", &self.delay)
                .field("coalescing", &self.coalescing)
                .finish_non_exhaustive()
        }
    }

    impl InstrumentedStore {
        fn new(
            inner: Arc<MemoryStore>,
            delay: Duration,
            coalescing: Option<ReadCoalescing>,
        ) -> Self {
            Self {
                inner,
                delay,
                coalescing,
                requests: AtomicUsize::new(0),
                in_flight: AtomicUsize::new(0),
                peak_in_flight: AtomicUsize::new(0),
                thread_ids: Mutex::new(HashSet::new()),
                fail_on_request: AtomicUsize::new(0),
                reentrant: Mutex::new(None),
                reentrant_fired: AtomicBool::new(false),
            }
        }

        fn reset(&self) {
            self.requests.store(0, Ordering::Relaxed);
            self.peak_in_flight.store(0, Ordering::Relaxed);
            self.thread_ids.lock().unwrap().clear();
            self.fail_on_request.store(0, Ordering::Relaxed);
            self.reentrant_fired.store(false, Ordering::Relaxed);
        }

        fn peak_in_flight(&self) -> usize {
            self.peak_in_flight.load(Ordering::Relaxed)
        }

        fn distinct_threads(&self) -> usize {
            self.thread_ids.lock().unwrap().len()
        }

        fn fail_on(&self, one_based_request: usize) {
            self.fail_on_request
                .store(one_based_request, Ordering::Relaxed);
        }

        fn set_reentrant(&self, cb: Arc<dyn Fn() + Send + Sync>) {
            *self.reentrant.lock().unwrap() = Some(cb);
        }

        fn enter(&self) -> Result<InFlightGuard<'_>, StorageError> {
            let req = self.requests.fetch_add(1, Ordering::Relaxed) + 1;
            let cur = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak_in_flight.fetch_max(cur, Ordering::Relaxed);
            self.thread_ids
                .lock()
                .unwrap()
                .insert(std::thread::current().id());
            let guard = InFlightGuard(&self.in_flight);
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            let fail_at = self.fail_on_request.load(Ordering::Relaxed);
            if fail_at != 0 && req == fail_at {
                return Err(StorageError::Other(format!(
                    "injected storage error on request {req}"
                )));
            }
            if !self.reentrant_fired.load(Ordering::Relaxed)
                && let Some(cb) = self.reentrant.lock().unwrap().clone()
                && !self.reentrant_fired.swap(true, Ordering::AcqRel)
            {
                cb();
            }
            Ok(guard)
        }
    }

    struct InFlightGuard<'a>(&'a AtomicUsize);

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    impl SyncReadableStorageTraits for InstrumentedStore {
        fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
            let _guard = self.enter()?;
            self.inner.get(key)
        }

        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            let _guard = self.enter()?;
            self.inner.get_partial_many(key, byte_ranges)
        }

        fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            let _guard = self.enter()?;
            self.inner
                .get_partial_many_with_meta(key, byte_ranges, options)
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            self.inner.size_key(key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }

        fn read_hints(&self) -> ReadHints {
            ReadHints::default().with_coalescing(self.coalescing)
        }
    }

    fn build_sharded_store(
        shape: [u64; 2],
        shard_shape: [u64; 2],
        subchunk_shape: [u64; 2],
    ) -> (Arc<MemoryStore>, Vec<u16>) {
        let inner = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new(
            shape.to_vec(),
            shard_shape.to_vec(),
            data_type::uint16(),
            0u16,
        );
        builder.subchunk_shape(subchunk_shape.to_vec());
        let array = builder.build(Arc::clone(&inner), "/").unwrap();
        let data: Vec<u16> = (0..(shape[0] * shape[1]))
            .map(|i| (i % 65531) as u16)
            .collect();
        array
            .store_array_subset(&array.subset_all(), &data, &Resources::default())
            .unwrap();
        (inner, data)
    }

    fn open_sharded(
        store: Arc<InstrumentedStore>,
        shape: [u64; 2],
        shard_shape: [u64; 2],
        subchunk_shape: [u64; 2],
    ) -> Array<InstrumentedStore> {
        let mut builder = ArrayBuilder::new(
            shape.to_vec(),
            shard_shape.to_vec(),
            data_type::uint16(),
            0u16,
        );
        builder.subchunk_shape(subchunk_shape.to_vec());
        builder.build(store, "/").unwrap()
    }

    fn slice_rect(
        full: &[u16],
        cols: usize,
        rows: std::ops::Range<usize>,
        col_range: std::ops::Range<usize>,
    ) -> Vec<u16> {
        rows.flat_map(|r| col_range.clone().map(move |c| full[r * cols + c]))
            .collect()
    }

    #[test]
    fn sync_io_pool_overlaps_slow_sharded_reads_beyond_compute_threads() {
        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(8),
            None,
        ));
        let array = open_sharded(Arc::clone(&store), [64, 64], [64, 64], [16, 16]);

        // Partial region straddling 4x4 = 16 subchunks (mix of partial and whole subchunks).
        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        let expected = slice_rect(&full, 64, 4..60, 4..60);

        // compute_target = 1, io_target = 16, default threshold (100 µs): slow store triggers IoPool.
        store.reset();
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16);
        let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, expected);
        assert!(
            store.peak_in_flight() >= 8,
            "expected sync IoPool to overlap slow reads beyond compute_target=1, got peak={}",
            store.peak_in_flight()
        );

        // Disabling sync IoPool via `None` keeps all reads serial when compute_target = 1.
        store.reset();
        let disabled = resources.with_sync_io_pool_threshold(None);
        let actual_disabled: Vec<u16> = array.retrieve_array_subset(&subset, &disabled).unwrap();
        assert_eq!(actual_disabled, expected);
        assert_eq!(store.peak_in_flight(), 1);
    }

    #[test]
    fn sync_io_pool_stays_inline_on_fast_store_unless_forced() {
        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::ZERO,
            None,
        ));
        let array = open_sharded(Arc::clone(&store), [64, 64], [64, 64], [16, 16]);
        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        let expected = slice_rect(&full, 64, 4..60, 4..60);

        // A fast 0ms store stays inline on the calling thread. The threshold is raised from the 100 µs
        // default so scheduling delays on a loaded machine cannot exceed it.
        store.reset();
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16)
            .with_sync_io_pool_threshold(Some(Duration::from_secs(1)));
        let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(store.peak_in_flight(), 1);
        assert_eq!(store.distinct_threads(), 1);

        // Forcing `Some(Duration::ZERO)` dispatches subchunk reads onto IoPool even on 0ms stores.
        store.reset();
        let forced = resources.with_sync_io_pool_threshold(Some(Duration::ZERO));
        let actual_forced: Vec<u16> = array.retrieve_array_subset(&subset, &forced).unwrap();
        assert_eq!(actual_forced, expected);
        assert!(
            store.distinct_threads() >= 2,
            "expected forced sync IoPool to dispatch reads to worker threads, saw {} distinct thread(s)",
            store.distinct_threads()
        );
    }

    #[test]
    fn sync_io_pool_overlaps_coalesced_reads() {
        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        // Max coalesced span = 1024 bytes (~2 subchunks of 512 bytes each), yielding ~8 groups across
        // 16 subchunks so coalesced group fetches overlap concurrently on IoPool.
        let coalescing = ReadCoalescing::new(0, 1024);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(8),
            Some(coalescing),
        ));
        let array = open_sharded(Arc::clone(&store), [64, 64], [64, 64], [16, 16]);
        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        let expected = slice_rect(&full, 64, 4..60, 4..60);

        store.reset();
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16);
        let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, expected);
        assert!(
            store.peak_in_flight() >= 4,
            "expected coalesced slow sync reads to overlap on IoPool, got peak={}",
            store.peak_in_flight()
        );
    }

    #[test]
    fn sync_io_pool_prepared_decoder_partial_decode_many_reuses_io_hint() {
        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(8),
            None,
        ));
        let array = open_sharded(Arc::clone(&store), [64, 64], [64, 64], [16, 16]);

        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16);
        let decoder = array.partial_decoder(&[0, 0], &resources).unwrap();

        // `prepare_sync` already observed the 8 ms shard-index latency and persisted it in `SyncIoHint`,
        // so the very first `partial_decode_many` batch immediately dispatches all subsets on IoPool.
        store.reset();
        let subsets: Vec<ArraySubset> = (0..4)
            .flat_map(|r| {
                (0..4).map(move |c| {
                    ArraySubset::new_with_ranges(&[r * 16..(r + 1) * 16, c * 16..(c + 1) * 16])
                })
            })
            .collect();
        let decoded = decoder
            .partial_decode_many(&subsets, &CodecOptions::default(), &resources)
            .unwrap();
        assert_eq!(decoded.len(), 16);
        for (idx, bytes) in decoded.into_iter().enumerate() {
            let r0 = (idx / 4) * 16;
            let c0 = (idx % 4) * 16;
            let got: Vec<u16> = bytes
                .into_fixed()
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect();
            let expected = slice_rect(&full, 64, r0..r0 + 16, c0..c0 + 16);
            assert_eq!(got, expected);
        }
        assert!(
            store.peak_in_flight() >= 8,
            "expected partial_decode_many to reuse prepare_sync latency hint and overlap on IoPool, got peak={}",
            store.peak_in_flight()
        );
    }

    #[test]
    fn sync_io_pool_subchunk_cache_batching_overlaps_misses() {
        use zarrs::array::ArrayCached;
        use zarrs::array::cache::{
            SubchunkCache, SyncChunkCacheDecoded, SyncChunkCachePartialDecoder,
        };

        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(8),
            None,
        ));
        let array = open_sharded(Arc::clone(&store), [64, 64], [64, 64], [16, 16]);
        let cache = SubchunkCache::new(
            0,
            SyncChunkCacheDecoded::new_chunk_limit(64),
            SyncChunkCachePartialDecoder::new_chunk_limit(4),
        );
        let cached = ArrayCached::new(array, cache);

        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        let expected = slice_rect(&full, 64, 4..60, 4..60);

        store.reset();
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16);
        let actual: Vec<u16> = cached.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, expected);
        assert!(
            store.peak_in_flight() >= 8,
            "expected SubchunkCache batched misses to overlap on IoPool, got peak={}",
            store.peak_in_flight()
        );
    }

    #[test]
    fn sync_io_pool_byte_budget_1_byte_and_nested_sharding_no_deadlock() {
        use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;

        let dt = data_type::uint16();
        let nz = |n| NonZeroU64::new(n).unwrap();
        let make_outer = || {
            let inner_sharding = ShardingCodecBuilder::new(vec![nz(16), nz(16)], &dt).build();
            ShardingCodecBuilder::new(vec![nz(32), nz(32)], &dt)
                .array_to_bytes_codec(Arc::new(inner_sharding))
                .build()
        };

        let inner = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(vec![64, 64], vec![64, 64], dt.clone(), 0u16)
            .array_to_bytes_codec(Arc::new(make_outer()))
            .build(Arc::clone(&inner), "/")
            .unwrap();
        let full: Vec<u16> = (0..64 * 64).map(|i| i as u16).collect();
        array
            .store_array_subset(&array.subset_all(), &full, &Resources::default())
            .unwrap();

        let subset = ArraySubset::new_with_ranges(&[8..56, 8..56]);
        let expected = slice_rect(&full, 64, 8..56, 8..56);

        for compute_target in [1, 4] {
            for coalescing in [None, Some(ReadCoalescing::new(0, 512))] {
                let store = Arc::new(InstrumentedStore::new(
                    Arc::clone(&inner),
                    Duration::ZERO,
                    coalescing,
                ));
                let array = ArrayBuilder::new(vec![64, 64], vec![64, 64], dt.clone(), 0u16)
                    .array_to_bytes_codec(Arc::new(make_outer()))
                    .build(store, "/")
                    .unwrap();

                let resources = Resources::default()
                    .with_compute_target(compute_target)
                    .with_io_target(16)
                    .with_fetched_bytes_limit(Some(1))
                    .with_sync_io_pool_threshold(Some(Duration::ZERO));
                let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn sync_io_pool_propagates_storage_error_and_handles_reentrant_reads() {
        let (inner, full) = build_sharded_store([64, 64], [64, 64], [16, 16]);
        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        let expected = slice_rect(&full, 64, 4..60, 4..60);

        // 1. Storage error mid-fork propagates cleanly without hanging.
        let err_store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(2),
            None,
        ));
        err_store.fail_on(4);
        let err_array = open_sharded(Arc::clone(&err_store), [64, 64], [64, 64], [16, 16]);
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(16)
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
        let err = err_array
            .retrieve_array_subset::<Vec<u16>>(&subset, &resources)
            .unwrap_err();
        assert!(
            err.to_string().contains("injected storage error"),
            "unexpected error: {err}"
        );
        assert_eq!(err_store.in_flight.load(Ordering::SeqCst), 0);

        // 2. Re-entrant drive invoked from inside a storage read on an IoPool worker falls back
        //    cleanly to inline execution with zero deadlock and zero panic.
        let nested_store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::ZERO,
            None,
        ));
        let nested_array = Arc::new(open_sharded(
            Arc::clone(&nested_store),
            [64, 64],
            [64, 64],
            [16, 16],
        ));
        let outer_store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::ZERO,
            None,
        ));
        let nested_subset = subset.clone();
        let nested_expected = expected.clone();
        let nested_resources = resources.clone();
        outer_store.set_reentrant(Arc::new(move || {
            let got: Vec<u16> = nested_array
                .retrieve_array_subset(&nested_subset, &nested_resources)
                .unwrap();
            assert_eq!(got, nested_expected);
        }));
        let outer_array = open_sharded(Arc::clone(&outer_store), [64, 64], [64, 64], [16, 16]);
        let actual: Vec<u16> = outer_array
            .retrieve_array_subset(&subset, &resources)
            .unwrap();
        assert_eq!(actual, expected);
        assert!(outer_store.reentrant_fired.load(Ordering::SeqCst));
    }

    fn build_unsharded_store(
        shape: [u64; 2],
        chunk_shape: [u64; 2],
    ) -> (Arc<MemoryStore>, Vec<u16>) {
        let inner = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(
            shape.to_vec(),
            chunk_shape.to_vec(),
            data_type::uint16(),
            0u16,
        )
        .build(Arc::clone(&inner), "/")
        .unwrap();
        let data: Vec<u16> = (0..(shape[0] * shape[1]))
            .map(|i| (i % 65531) as u16)
            .collect();
        array
            .store_array_subset(&array.subset_all(), &data, &Resources::default())
            .unwrap();
        (inner, data)
    }

    fn open_unsharded(
        store: Arc<InstrumentedStore>,
        shape: [u64; 2],
        chunk_shape: [u64; 2],
    ) -> Array<InstrumentedStore> {
        ArrayBuilder::new(
            shape.to_vec(),
            chunk_shape.to_vec(),
            data_type::uint16(),
            0u16,
        )
        .build(store, "/")
        .unwrap()
    }

    #[test]
    fn sync_io_pool_overlaps_slow_unsharded_multi_chunk_reads() {
        let (inner, full) = build_unsharded_store([64, 64], [8, 8]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(2),
            None,
        ));
        let array = open_unsharded(Arc::clone(&store), [64, 64], [8, 8]);
        let resources = Resources::default()
            .with_compute_target(4)
            .with_io_target(16);

        // The whole array (whole chunks), and a region with partial edge chunks.
        for (subset, expected) in [
            (array.subset_all(), full.clone()),
            (
                ArraySubset::new_with_ranges(&[4..60, 4..60]),
                slice_rect(&full, 64, 4..60, 4..60),
            ),
        ] {
            store.reset();
            let inline: Vec<u16> = array
                .retrieve_array_subset(
                    &subset,
                    &resources.clone().with_sync_io_pool_threshold(None),
                )
                .unwrap();
            assert_eq!(inline, expected);
            assert!(store.peak_in_flight() <= 4);

            store.reset();
            let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
            assert_eq!(actual, expected);
            assert!(
                store.peak_in_flight() > 4,
                "expected the I/O pool to overlap chunk reads beyond compute_target=4, got peak={}",
                store.peak_in_flight()
            );
        }
    }

    #[test]
    fn sync_io_pool_overlaps_slow_unsharded_variable_length_reads() {
        let inner = Arc::new(MemoryStore::new());
        let builder = || ArrayBuilder::new(vec![32, 32], vec![8, 8], data_type::string(), "");
        let array = builder().build(Arc::clone(&inner), "/").unwrap();
        let full: Vec<String> = (0..32 * 32).map(|i| format!("e{i}")).collect();
        array
            .store_array_subset(&array.subset_all(), full.clone(), &Resources::default())
            .unwrap();
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(2),
            None,
        ));
        let array = builder().build(Arc::clone(&store), "/").unwrap();
        let resources = Resources::default()
            .with_compute_target(4)
            .with_io_target(16);
        let subset = ArraySubset::new_with_ranges(&[4..28, 4..28]);
        let expected: Vec<String> = (4..28)
            .flat_map(|r| (4..28).map(move |c| format!("e{}", r * 32 + c)))
            .collect();
        store.reset();
        let actual: Vec<String> = array.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, expected);
        assert!(
            store.peak_in_flight() > 4,
            "expected the I/O pool to overlap chunk reads beyond compute_target=4, got peak={}",
            store.peak_in_flight()
        );
    }

    #[test]
    fn sync_io_pool_unsharded_multi_chunk_reads_stay_inline_below_threshold() {
        let (inner, full) = build_unsharded_store([64, 64], [8, 8]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(2),
            None,
        ));
        let array = open_unsharded(Arc::clone(&store), [64, 64], [8, 8]);
        let resources = Resources::default()
            .with_compute_target(4)
            .with_io_target(16)
            .with_sync_io_pool_threshold(Some(Duration::from_secs(1)));
        let subset = ArraySubset::new_with_ranges(&[4..60, 4..60]);
        store.reset();
        let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
        assert_eq!(actual, slice_rect(&full, 64, 4..60, 4..60));
        assert!(
            store.peak_in_flight() <= 4,
            "expected reads below the threshold to stay within compute_target=4, got peak={}",
            store.peak_in_flight()
        );
    }

    #[test]
    fn sync_io_pool_unsharded_multi_chunk_reads_one_byte_budget_no_deadlock() {
        let (inner, full) = build_unsharded_store([64, 64], [8, 8]);
        let store = Arc::new(InstrumentedStore::new(
            Arc::clone(&inner),
            Duration::from_millis(1),
            None,
        ));
        let array = open_unsharded(Arc::clone(&store), [64, 64], [8, 8]);
        let resources = Resources::default()
            .with_compute_target(4)
            .with_io_target(16)
            .with_fetched_bytes_limit(Some(1));
        for subset in [
            array.subset_all(),
            ArraySubset::new_with_ranges(&[4..60, 4..60]),
        ] {
            store.reset();
            let actual: Vec<u16> = array.retrieve_array_subset(&subset, &resources).unwrap();
            let ranges = subset.to_ranges();
            let expected = slice_rect(
                &full,
                64,
                ranges[0].start as usize..ranges[0].end as usize,
                ranges[1].start as usize..ranges[1].end as usize,
            );
            assert_eq!(actual, expected);
        }
    }
}
