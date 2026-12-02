#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "async")]
use std::time::Duration;

#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
use zarrs::array::{ArrayBuilder, ArraySubset, Resources, data_type};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{
    CowBytes, ReadCoalescing, ReadHints, StorageError, StoreKey, SyncMaybeBytesIterator,
    SyncReadableStorageTraits, SyncWritableStorageTraits,
};

struct InFlightMetrics {
    current_requests: AtomicUsize,
    peak_requests: AtomicUsize,
    current_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

impl InFlightMetrics {
    fn new() -> Self {
        Self {
            current_requests: AtomicUsize::new(0),
            peak_requests: AtomicUsize::new(0),
            current_bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.current_requests.store(0, Ordering::SeqCst);
        self.peak_requests.store(0, Ordering::SeqCst);
        self.current_bytes.store(0, Ordering::SeqCst);
        self.peak_bytes.store(0, Ordering::SeqCst);
    }

    fn enter(&self, bytes: usize) -> MetricsGuard<'_> {
        let reqs = self.current_requests.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_requests.fetch_max(reqs, Ordering::SeqCst);
        let cur_bytes = self.current_bytes.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.peak_bytes.fetch_max(cur_bytes, Ordering::SeqCst);
        MetricsGuard {
            metrics: self,
            bytes,
        }
    }
}

struct MetricsGuard<'a> {
    metrics: &'a InFlightMetrics,
    bytes: usize,
}

impl Drop for MetricsGuard<'_> {
    fn drop(&mut self) {
        self.metrics.current_requests.fetch_sub(1, Ordering::SeqCst);
        self.metrics
            .current_bytes
            .fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

fn ranges_known_bytes(ranges: &[ByteRange]) -> usize {
    ranges
        .iter()
        .map(|r| match *r {
            ByteRange::FromStart(_, Some(len)) | ByteRange::Suffix(len) => {
                usize::try_from(len).unwrap_or(usize::MAX)
            }
            ByteRange::FromStart(_, None) => 0,
        })
        .sum()
}

struct TrackingStore {
    inner: Arc<MemoryStore>,
    hints: ReadHints,
    metrics: Arc<InFlightMetrics>,
    #[cfg(feature = "async")]
    async_delay: Option<Duration>,
}

impl TrackingStore {
    fn new(inner: Arc<MemoryStore>, coalescing: Option<ReadCoalescing>) -> Self {
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_ranged_read_min_bytes(Some(0))
            .with_coalescing(coalescing);
        Self {
            inner,
            hints,
            metrics: Arc::new(InFlightMetrics::new()),
            #[cfg(feature = "async")]
            async_delay: None,
        }
    }

    #[cfg(feature = "async")]
    fn with_async_delay(mut self, delay: Duration) -> Self {
        self.async_delay = Some(delay);
        self
    }

    fn reset(&self) {
        self.metrics.reset();
    }

    #[cfg(feature = "async")]
    fn peak_requests(&self) -> usize {
        self.metrics.peak_requests.load(Ordering::SeqCst)
    }

    #[cfg(feature = "async")]
    fn peak_bytes(&self) -> usize {
        self.metrics.peak_bytes.load(Ordering::SeqCst)
    }
}

impl SyncReadableStorageTraits for TrackingStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let _guard = self.metrics.enter(ranges_known_bytes(&ranges));
        std::thread::yield_now();
        SyncReadableStorageTraits::get_partial_many(&*self.inner, key, Box::new(ranges.into_iter()))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(&*self.inner, key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        self.hints
    }
}

impl SyncWritableStorageTraits for TrackingStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set(&*self.inner, key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: zarrs::storage::OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(&*self.inner, key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(&*self.inner, key)
    }

    fn erase_prefix(&self, prefix: &zarrs::storage::StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(&*self.inner, prefix)
    }

    fn supports_set_partial(&self) -> bool {
        SyncWritableStorageTraits::supports_set_partial(&*self.inner)
    }

    fn flush(&self) -> Result<(), StorageError> {
        SyncWritableStorageTraits::flush(&*self.inner)
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for TrackingStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let _guard = self.metrics.enter(ranges_known_bytes(&ranges));
        if let Some(delay) = self.async_delay {
            tokio::time::sleep(delay).await;
        } else {
            futures_yield_once().await;
        }
        SyncReadableStorageTraits::get_partial_many(&*self.inner, key, Box::new(ranges.into_iter()))
            .map(|opt| {
                opt.map(|iter| {
                    let items: Vec<_> = iter.collect();
                    Box::pin(futures::stream::iter(items)) as zarrs::storage::AsyncBytesIterator<'a>
                })
            })
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(&*self.inner, key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        self.hints
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for TrackingStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set(&*self.inner, key, value)
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: zarrs::storage::OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(&*self.inner, key, offset_values)
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(&*self.inner, key)
    }

    async fn erase_prefix(&self, prefix: &zarrs::storage::StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(&*self.inner, prefix)
    }

    fn supports_set_partial(&self) -> bool {
        SyncWritableStorageTraits::supports_set_partial(&*self.inner)
    }

    async fn flush(&self) -> Result<(), StorageError> {
        SyncWritableStorageTraits::flush(&*self.inner)
    }
}

#[cfg(feature = "async")]
async fn futures_yield_once() {
    struct YieldOnce(bool);
    impl std::future::Future for YieldOnce {
        type Output = ();
        fn poll(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<()> {
            if self.0 {
                std::task::Poll::Ready(())
            } else {
                self.0 = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }
    }
    YieldOnce(false).await;
}

fn build_nested_sharded_u32_array(
    store: Arc<TrackingStore>,
    with_zstd: bool,
) -> zarrs::array::Array<TrackingStore> {
    #[cfg_attr(not(feature = "zstd"), allow(unused_mut))]
    let mut inner_builder = ShardingCodecBuilder::new(
        vec![NonZeroU64::new(8).unwrap(), NonZeroU64::new(8).unwrap()],
        &data_type::uint32(),
    );
    #[cfg(feature = "zstd")]
    if with_zstd {
        inner_builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(1, false))]);
    }
    #[cfg(not(feature = "zstd"))]
    let _ = with_zstd;
    let inner_sharding = inner_builder.build();

    let mut outer_builder = ShardingCodecBuilder::new(
        vec![NonZeroU64::new(16).unwrap(), NonZeroU64::new(16).unwrap()],
        &data_type::uint32(),
    );
    outer_builder.array_to_bytes_codec(Arc::new(inner_sharding));
    let outer_sharding = outer_builder.build();

    let mut builder = ArrayBuilder::new(vec![64, 64], vec![64, 64], data_type::uint32(), 0u32);
    builder.array_to_bytes_codec(Arc::new(outer_sharding));
    let array = builder.build(store, "/array").unwrap();
    array.store_metadata().unwrap();
    array
}

fn build_nested_sharded_string_array(
    store: Arc<TrackingStore>,
) -> zarrs::array::Array<TrackingStore> {
    let inner_sharding = ShardingCodecBuilder::new(
        vec![NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()],
        &data_type::string(),
    )
    .build();
    let mut outer_builder = ShardingCodecBuilder::new(
        vec![NonZeroU64::new(8).unwrap(), NonZeroU64::new(8).unwrap()],
        &data_type::string(),
    );
    outer_builder.array_to_bytes_codec(Arc::new(inner_sharding));
    let outer_sharding = outer_builder.build();

    let mut builder = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::string(), "");
    builder.array_to_bytes_codec(Arc::new(outer_sharding));
    let array = builder.build(store, "/array_str").unwrap();
    array.store_metadata().unwrap();
    array
}

#[test]
fn sync_one_byte_budget_single_and_two_level_nested_no_deadlock() {
    for coalescing in [None, Some(ReadCoalescing::new(64, 2048))] {
        let inner = Arc::new(MemoryStore::new());
        let store = Arc::new(TrackingStore::new(inner, coalescing));
        let array = build_nested_sharded_u32_array(store.clone(), true);
        let data: Vec<u32> = (1..=64 * 64).collect();
        array
            .store_chunk(&[0, 0], &data, &Resources::default())
            .unwrap();

        for limit in [Some(0), Some(1), Some(256)] {
            let res = Resources::default()
                .with_compute_target(4)
                .with_io_target(16)
                .with_fetched_bytes_limit(limit);
            store.reset();
            let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
            assert_eq!(got, data);

            let sub = ArraySubset::new_with_ranges(&[4..60, 4..60]);
            let mut expected = Vec::with_capacity(56 * 56);
            for r in 4..60 {
                for c in 4..60 {
                    expected.push(data[r * 64 + c]);
                }
            }
            let got_sub: Vec<u32> = array.retrieve_partial_chunk(&[0, 0], &sub, &res).unwrap();
            assert_eq!(got_sub, expected);
        }

        // Variable-length nested shard (uses `Join::Collect` across both levels).
        let str_array = build_nested_sharded_string_array(store.clone());
        let strings: Vec<String> = (0..16 * 16).map(|i| format!("elem-{i:04}")).collect();
        str_array
            .store_chunk(&[0, 0], &strings, &Resources::default())
            .unwrap();
        let res = Resources::default()
            .with_compute_target(4)
            .with_io_target(16)
            .with_fetched_bytes_limit(Some(1));
        let got_str: Vec<String> = str_array.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got_str, strings);
    }
}

#[cfg(feature = "async")]
#[test]
fn async_one_byte_budget_two_level_nested_and_ordered_streams() {
    futures::executor::block_on(async {
        for coalescing in [None, Some(ReadCoalescing::new(64, 2048))] {
            for offload_threshold in [None, Some(1)] {
                let inner = Arc::new(MemoryStore::new());
                let store = Arc::new(TrackingStore::new(inner, coalescing));

                // 1. Two-level nested sharding on fixed-length uint32 (TaskTarget::Owned / unordered).
                let array = build_nested_sharded_u32_array(store.clone(), true);
                let data: Vec<u32> = (1..=64 * 64).collect();
                array
                    .async_store_chunk(&[0, 0], &data, &Resources::default())
                    .await
                    .unwrap();

                let res_1b = Resources::default()
                    .with_io_target(32)
                    .with_compute_offload_threshold(offload_threshold)
                    .with_fetched_bytes_limit(Some(1));

                store.reset();
                let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res_1b).await.unwrap();
                assert_eq!(got, data);
                assert_eq!(
                    store.peak_requests(),
                    1,
                    "1-byte budget must serialize nested leaf fetches (coalescing={coalescing:?}, offload={offload_threshold:?})"
                );

                // Partial read across nested levels with 0-byte budget as well.
                let res_0b = res_1b.clone().with_fetched_bytes_limit(Some(0));
                let sub = ArraySubset::new_with_ranges(&[4..60, 4..60]);
                let mut expected = Vec::with_capacity(56 * 56);
                for r in 4..60 {
                    for c in 4..60 {
                        expected.push(data[r * 64 + c]);
                    }
                }
                store.reset();
                let got_sub: Vec<u32> = array
                    .async_retrieve_partial_chunk(&[0, 0], &sub, &res_0b)
                    .await
                    .unwrap();
                assert_eq!(got_sub, expected);
                assert_eq!(store.peak_requests(), 1);

                // 2. Two-level nested sharding on variable-length string (`Join::Collect` -> `FuturesOrdered`).
                let str_array = build_nested_sharded_string_array(store.clone());
                let strings: Vec<String> = (0..16 * 16).map(|i| format!("str-{i:04}")).collect();
                str_array
                    .async_store_chunk(&[0, 0], &strings, &Resources::default())
                    .await
                    .unwrap();
                store.reset();
                let got_str: Vec<String> = str_array
                    .async_retrieve_chunk(&[0, 0], &res_1b)
                    .await
                    .unwrap();
                assert_eq!(got_str, strings);
                assert_eq!(store.peak_requests(), 1);
            }
        }
    });
}

#[cfg(feature = "async")]
#[test]
fn async_byte_budget_bounds_peak_in_flight_bytes_and_allows_bounded_concurrency() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        let inner = Arc::new(MemoryStore::new());
        // No coalescing so each 2048 B subchunk is its own range request.
        let store =
            Arc::new(TrackingStore::new(inner, None).with_async_delay(Duration::from_millis(5)));
        // 4 x 4 = 16 subchunks of 16 x 32 u32 = 2048 bytes each.
        let sharding = ShardingCodecBuilder::new(
            vec![NonZeroU64::new(16).unwrap(), NonZeroU64::new(32).unwrap()],
            &data_type::uint32(),
        )
        .build();
        let mut builder =
            ArrayBuilder::new(vec![64, 128], vec![64, 128], data_type::uint32(), 0u32);
        builder.array_to_bytes_codec(Arc::new(sharding));
        let array = builder.build(store.clone(), "/array").unwrap();
        array.store_metadata().unwrap();
        let data: Vec<u32> = (1..=64 * 128).collect();
        array
            .async_store_chunk(&[0, 0], &data, &Resources::default())
            .await
            .unwrap();

        // 1-byte budget: strictly 1 request in flight at a time.
        let res_1b = Resources::default()
            .with_io_target(16)
            .with_fetched_bytes_limit(Some(1));
        store.reset();
        let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res_1b).await.unwrap();
        assert_eq!(got, data);
        assert_eq!(store.peak_requests(), 1);
        assert!(store.peak_bytes() <= 2048);

        // 4096-byte budget: allows exactly 2 subchunks (2 * 2048 B) in flight simultaneously.
        let res_4k = Resources::default()
            .with_io_target(16)
            .with_fetched_bytes_limit(Some(4096));
        store.reset();
        let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res_4k).await.unwrap();
        assert_eq!(got, data);
        assert_eq!(store.peak_requests(), 2);
        assert!(store.peak_bytes() <= 4096);

        // Unconstrained (`None`): all 16 subchunks run in parallel up to `io_target(16)`.
        let res_none = Resources::default()
            .with_io_target(16)
            .with_fetched_bytes_limit(None);
        store.reset();
        let got: Vec<u32> = array
            .async_retrieve_chunk(&[0, 0], &res_none)
            .await
            .unwrap();
        assert_eq!(got, data);
        assert_eq!(store.peak_requests(), 16);
    });
}

#[cfg(feature = "async")]
#[test]
fn async_direct_driver_one_byte_budget_heap_bitset_and_cancellation() {
    use zarrs::array::CodecOptions;
    use zarrs::array::codec::driver::{async_drive, async_drive_offload};
    use zarrs::storage::Bytes;
    use zarrs_codec::plan::{ByteSource, Children, Join, Outcome, Reads, Task, TaskValue};

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        let inner = Arc::new(MemoryStore::new());
        let key: StoreKey = "blob".try_into().unwrap();
        // 72 slices of 64 bytes (> 64 children to exercise heap `FinishedBits`).
        let payload: Vec<u8> = (0..(72 * 64)).map(|i| (i % 251) as u8).collect();
        SyncWritableStorageTraits::set(
            &*inner,
            &key,
            CowBytes::Shared(Bytes::from(payload.clone())),
        )
        .unwrap();

        let store = Arc::new(TrackingStore::new(inner, None));
        let handle = (store.clone(), key.clone());

        let make_ordered_task = || {
            let children: Vec<Task<'static>> = (0..72usize)
                .map(|i| {
                    Task::read(
                        ByteSource::external(),
                        [ByteRange::FromStart((i * 64) as u64, Some(64))],
                        move |reads, _ctx| match reads {
                            Reads::Present { slices, .. } => Ok(Outcome::Value(TaskValue::Bytes(
                                CowBytes::from(slices[0].as_ref().to_vec()),
                            ))),
                            Reads::Missing => Ok(Outcome::done()),
                        },
                    )
                })
                .collect();
            Task::ready(Outcome::Fork {
                children: Children::Tasks(children),
                join: Some(Join::collect(|vals, _ctx| {
                    let mut out = Vec::with_capacity(72 * 64);
                    for v in vals {
                        if let TaskValue::Bytes(b) = v {
                            out.extend_from_slice(&b);
                        }
                    }
                    Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(out))))
                })),
            })
        };

        let res = Resources::default()
            .with_io_target(16)
            .with_fetched_bytes_limit(Some(1))
            .with_compute_offload_threshold(Some(1));

        // Drive via both `async_drive` and `async_drive_offload` with 72 ordered children & 1B budget.
        store.reset();
        let val = async_drive(make_ordered_task(), &handle, &CodecOptions::default(), &res)
            .await
            .unwrap();
        let TaskValue::Bytes(got) = val else {
            panic!("expected bytes");
        };
        assert_eq!(got.as_ref(), payload.as_slice());
        assert_eq!(store.peak_requests(), 1);

        store.reset();
        let val = async_drive_offload(make_ordered_task(), &handle, &CodecOptions::default(), &res)
            .await
            .unwrap();
        let TaskValue::Bytes(got) = val else {
            panic!("expected bytes");
        };
        assert_eq!(got.as_ref(), payload.as_slice());
        assert_eq!(store.peak_requests(), 1);

        // Poll once and drop mid-flight while waiters are queued on the 1-byte budget.
        let slow_store = Arc::new(
            TrackingStore::new(Arc::new(MemoryStore::new()), None)
                .with_async_delay(Duration::from_millis(20)),
        );
        SyncWritableStorageTraits::set(&*slow_store, &key, CowBytes::Shared(Bytes::from(payload)))
            .unwrap();
        let slow_handle = (slow_store, key);
        let options = CodecOptions::default();
        let mut fut = Box::pin(async_drive(
            make_ordered_task(),
            &slow_handle,
            &options,
            &res,
        ));
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        drop(fut);
    });
}
