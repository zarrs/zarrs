#![cfg(all(feature = "async", not(target_arch = "wasm32")))]
#![allow(missing_docs)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use futures::FutureExt;
use zarrs::array::codec::driver::async_drive_offload;
use zarrs::array::{
    ArrayBuilder, ArrayBytes, ArrayBytesTarget, ArraySubset, CodecOptions, ElementOrder, FillValue,
    Resources, Tensor, data_type,
};
use zarrs::plugin::{ExtensionName, ZarrVersion};
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{ReadCoalescing, StoreKey};
use zarrs_codec::plan::{ByteSource, Outcome, StepHint, Task, TaskValue};
use zarrs_codec::{
    BytesRepresentation, BytesToBytesCodecTraits, CodecError, CodecMetadataOptions, CodecTraits,
    ComputeResources, CowBytes, RecommendedConcurrency,
};
use zarrs_metadata::Configuration;

/// A passthrough bytes-to-bytes codec that counts whether `decode` ran on a Rayon worker thread
/// or inline on the polling thread, and optionally synchronizes with a test hook for cancellation.
#[derive(Debug, Default)]
struct TrackingCodec {
    rayon_hits: AtomicUsize,
    inline_hits: AtomicUsize,
    gate: Option<Arc<DecodeGate>>,
}

#[derive(Debug)]
struct DecodeGate {
    entered: Mutex<bool>,
    entered_cv: Condvar,
    release: Mutex<bool>,
    release_cv: Condvar,
    finished: AtomicBool,
}

impl DecodeGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            release: Mutex::new(false),
            release_cv: Condvar::new(),
            finished: AtomicBool::new(false),
        })
    }

    fn signal_entered_and_wait(&self) {
        {
            let mut entered = self.entered.lock().unwrap();
            *entered = true;
            self.entered_cv.notify_all();
        }
        let mut release = self.release.lock().unwrap();
        while !*release {
            release = self.release_cv.wait(release).unwrap();
        }
    }

    fn wait_until_entered(&self) {
        let mut entered = self.entered.lock().unwrap();
        while !*entered {
            entered = self.entered_cv.wait(entered).unwrap();
        }
    }

    fn release(&self) {
        let mut release = self.release.lock().unwrap();
        *release = true;
        self.release_cv.notify_all();
    }
}

impl TrackingCodec {
    fn reset(&self) {
        self.rayon_hits.store(0, Ordering::SeqCst);
        self.inline_hits.store(0, Ordering::SeqCst);
    }

    fn rayon_hits(&self) -> usize {
        self.rayon_hits.load(Ordering::SeqCst)
    }

    fn inline_hits(&self) -> usize {
        self.inline_hits.load(Ordering::SeqCst)
    }
}

impl ExtensionName for TrackingCodec {
    fn name(&self, _version: ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        Some(std::borrow::Cow::Borrowed("zarrs.test.tracking"))
    }
}

impl CodecTraits for TrackingCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        None
    }
}

impl BytesToBytesCodecTraits for TrackingCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self
    }

    fn recommended_concurrency(
        &self,
        _decoded_representation: &BytesRepresentation,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    fn encoded_representation(
        &self,
        decoded_representation: &BytesRepresentation,
    ) -> BytesRepresentation {
        *decoded_representation
    }

    fn encode<'a>(
        &self,
        decoded_value: CowBytes<'a>,
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        Ok(decoded_value)
    }

    fn decode<'a>(
        &self,
        encoded_value: CowBytes<'a>,
        _decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        if rayon::current_thread_index().is_some() {
            self.rayon_hits.fetch_add(1, Ordering::SeqCst);
        } else {
            self.inline_hits.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(gate) = &self.gate {
            gate.signal_entered_and_wait();
            gate.finished.store(true, Ordering::SeqCst);
        }
        Ok(encoded_value)
    }
}

fn current_thread_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

#[test]
fn async_drive_offload_runs_on_rayon_and_respects_threshold() {
    let rt = current_thread_rt();
    let store = Arc::new(MemoryStore::new());
    let handle = (store, StoreKey::new("k").unwrap());
    let options = CodecOptions::default();

    rt.block_on(async {
        let poller_tid = std::thread::current().id();

        // At or above threshold: runs on a Rayon worker thread.
        let on_rayon = Arc::new(AtomicBool::new(false));
        let on_rayon_c = Arc::clone(&on_rayon);
        let task = Task::compute(move |_| {
            assert_ne!(std::thread::current().id(), poller_tid);
            on_rayon_c.store(rayon::current_thread_index().is_some(), Ordering::SeqCst);
            Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![1u8]))))
        })
        .with_hint(StepHint { compute_bytes: 64 });
        let resources = Resources::default().with_compute_offload_threshold(Some(64));
        let val = async_drive_offload(task, &handle, &options, &resources)
            .await
            .unwrap();
        assert!(matches!(val, TaskValue::Bytes(_)));
        assert!(on_rayon.load(Ordering::SeqCst));

        // Below threshold: runs inline on the polling thread.
        let on_rayon = Arc::new(AtomicBool::new(true));
        let on_rayon_c = Arc::clone(&on_rayon);
        let task = Task::compute(move |_| {
            assert_eq!(std::thread::current().id(), poller_tid);
            on_rayon_c.store(rayon::current_thread_index().is_some(), Ordering::SeqCst);
            Ok(Outcome::done())
        })
        .with_hint(StepHint { compute_bytes: 63 });
        let _ = async_drive_offload(task, &handle, &options, &resources)
            .await
            .unwrap();
        assert!(!on_rayon.load(Ordering::SeqCst));

        // Threshold None: runs inline even with huge compute_bytes.
        let on_rayon = Arc::new(AtomicBool::new(true));
        let on_rayon_c = Arc::clone(&on_rayon);
        let task = Task::compute(move |_| {
            assert_eq!(std::thread::current().id(), poller_tid);
            on_rayon_c.store(rayon::current_thread_index().is_some(), Ordering::SeqCst);
            Ok(Outcome::done())
        })
        .with_hint(StepHint {
            compute_bytes: 1_000_000,
        });
        let resources_none = Resources::default().with_compute_offload_threshold(None);
        let _ = async_drive_offload(task, &handle, &options, &resources_none)
            .await
            .unwrap();
        assert!(!on_rayon.load(Ordering::SeqCst));
    });

    // Polling inside a 1-thread Rayon pool must run inline and never self-deadlock.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let poller_tid = std::thread::current().id();
        let resources = Resources::default().with_compute_offload_threshold(Some(0));
        let task = Task::compute(move |_| {
            assert_eq!(std::thread::current().id(), poller_tid);
            Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![7u8]))))
        })
        .with_hint(StepHint {
            compute_bytes: 1_000_000,
        });
        let val =
            futures::executor::block_on(async_drive_offload(task, &handle, &options, &resources))
                .unwrap();
        assert!(matches!(val, TaskValue::Bytes(b) if b.as_ref() == [7u8]));
    });
}

#[test]
fn async_drive_offload_propagates_panic() {
    let rt = current_thread_rt();
    let store = Arc::new(MemoryStore::new());
    let handle = (store, StoreKey::new("k").unwrap());
    let options = CodecOptions::default();
    let resources = Resources::default().with_compute_offload_threshold(Some(1));

    rt.block_on(async {
        let task = Task::compute(|_| -> Result<Outcome<'static>, CodecError> {
            panic!("boom on rayon");
        })
        .with_hint(StepHint { compute_bytes: 64 });
        let res =
            std::panic::AssertUnwindSafe(async_drive_offload(task, &handle, &options, &resources))
                .catch_unwind()
                .await;
        let payload = res.expect_err("expected panic to be resumed");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        assert_eq!(msg, Some("boom on rayon"));
    });
}

#[test]
fn async_array_reads_offload_fixed_variable_optional_and_f_order() {
    let rt = current_thread_rt();
    let offload_res = Resources::default().with_compute_offload_threshold(Some(64));
    let inline_res = Resources::default().with_compute_offload_threshold(None);
    let high_res = Resources::default().with_compute_offload_threshold(Some(10_000_000));

    // 1. Unsharded fixed-length multi-chunk array (C-order and F-order).
    for sharded in [false, true] {
        let codec = Arc::new(TrackingCodec::default());
        let store = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new(vec![16, 16], vec![8, 8], data_type::uint32(), 0u32);
        builder.bytes_to_bytes_codecs(vec![codec.clone()]);
        if sharded {
            builder.subchunk_shape(vec![4, 4]);
        }
        let array = builder.build(store, "/").unwrap();
        let data: Vec<u32> = (0..256).collect();
        array
            .store_array_subset(&array.subset_all(), &data, &Resources::default())
            .unwrap();

        rt.block_on(async {
            // Whole chunk (C-order).
            let expected: Vec<u32> = array
                .retrieve_chunk(&[0, 0], &Resources::default())
                .unwrap();
            codec.reset();
            let c: Vec<u32> = array
                .async_retrieve_chunk(&[0, 0], &offload_res)
                .await
                .unwrap();
            assert_eq!(c, expected);
            assert!(codec.rayon_hits() > 0, "sharded={sharded} whole chunk");
            assert_eq!(codec.inline_hits(), 0);

            // Whole chunk if exists (C-order).
            codec.reset();
            let c: Option<Vec<u32>> = array
                .async_retrieve_chunk_if_exists(&[0, 1], &offload_res)
                .await
                .unwrap();
            assert!(c.is_some());
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            // Partial chunk (C-order).
            let sub = ArraySubset::new_with_ranges(&[0..4, 0..8]);
            let expected_p: Vec<u32> = array
                .retrieve_partial_chunk(&[0, 0], &sub, &Resources::default())
                .unwrap();
            codec.reset();
            let p: Vec<u32> = array
                .async_retrieve_partial_chunk(&[0, 0], &sub, &offload_res)
                .await
                .unwrap();
            assert_eq!(p, expected_p);
            assert!(codec.rayon_hits() > 0, "sharded={sharded} partial chunk");
            assert_eq!(codec.inline_hits(), 0);

            // Multi-chunk array subset (C-order, both without and with coalescing).
            let straddle = ArraySubset::new_with_ranges(&[2..14, 2..14]);
            let expected_s: Vec<u32> = array
                .retrieve_array_subset(&straddle, &Resources::default())
                .unwrap();
            for coal in [None, Some(ReadCoalescing::new(4096, 1024 * 1024))] {
                codec.reset();
                let res = offload_res.clone().with_read_coalescing(coal);
                let s: Vec<u32> = array
                    .async_retrieve_array_subset(&straddle, &res)
                    .await
                    .unwrap();
                assert_eq!(s, expected_s);
                assert!(
                    codec.rayon_hits() > 0,
                    "sharded={sharded} subset coal={coal:?}"
                );
                assert_eq!(codec.inline_hits(), 0);
            }

            // F-order chunk, chunk_if_exists, partial_chunk, and multi-chunk subset.
            let f_array = array.clone().with_element_order(ElementOrder::F);

            let expected_fc: Tensor<'static> = f_array
                .retrieve_chunk(&[0, 0], &Resources::default())
                .unwrap();
            codec.reset();
            let fc: Tensor<'static> = f_array
                .async_retrieve_chunk(&[0, 0], &offload_res)
                .await
                .unwrap();
            assert_eq!(fc.order(), ElementOrder::F);
            assert_eq!(fc.as_parts(), expected_fc.as_parts());
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            codec.reset();
            let fce: Option<Tensor<'static>> = f_array
                .async_retrieve_chunk_if_exists(&[1, 0], &offload_res)
                .await
                .unwrap();
            assert!(fce.is_some());
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            let expected_fp: Tensor<'static> = f_array
                .retrieve_partial_chunk(&[0, 0], &sub, &Resources::default())
                .unwrap();
            codec.reset();
            let fp: Tensor<'static> = f_array
                .async_retrieve_partial_chunk(&[0, 0], &sub, &offload_res)
                .await
                .unwrap();
            assert_eq!(fp.as_parts(), expected_fp.as_parts());
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            let expected_fs: Tensor<'static> = f_array
                .retrieve_array_subset(&straddle, &Resources::default())
                .unwrap();
            codec.reset();
            let fs: Tensor<'static> = f_array
                .async_retrieve_array_subset(&straddle, &offload_res)
                .await
                .unwrap();
            assert_eq!(fs.as_parts(), expected_fs.as_parts());
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            // Partial decoder (prepare_async + partial_decode).
            codec.reset();
            let pd = array
                .async_partial_decoder(&[0, 0], &offload_res)
                .await
                .unwrap();
            let pd_bytes = pd
                .partial_decode(&sub, array.codec_options(), &offload_res)
                .await
                .unwrap();
            assert_eq!(pd_bytes.into_fixed().unwrap().len(), 32 * 4);
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);

            // Caller-borrowed `*_into` paths stay inline (use `compute_target(1)` to isolate
            // async offload from `ShardingCodec`'s internal sync Rayon subchunk parallelism).
            let single_offload_res = offload_res.clone().with_compute_target(1);
            codec.reset();
            let mut buf = Vec::<u8>::with_capacity(64 * 4);
            let mut target = ArrayBytesTarget::from(
                unsafe {
                    zarrs_codec::ArrayBytesFixedDisjointView::new(
                        unsafe_cell_slice::UnsafeCellSlice::new(buf.spare_capacity_mut()),
                        4,
                        &[8, 8],
                        ArraySubset::new_with_shape(vec![8, 8]),
                    )
                }
                .unwrap(),
            );
            array
                .async_retrieve_chunk_into(&[0, 0], &mut target, &single_offload_res)
                .await
                .unwrap();
            assert_eq!(codec.rayon_hits(), 0);
            assert!(codec.inline_hits() > 0);

            codec.reset();
            let mut sub_buf = Vec::<u8>::with_capacity(12 * 12 * 4);
            let mut sub_target = ArrayBytesTarget::from(
                unsafe {
                    zarrs_codec::ArrayBytesFixedDisjointView::new(
                        unsafe_cell_slice::UnsafeCellSlice::new(sub_buf.spare_capacity_mut()),
                        4,
                        &[12, 12],
                        ArraySubset::new_with_shape(vec![12, 12]),
                    )
                }
                .unwrap(),
            );
            array
                .async_retrieve_array_subset_into(&straddle, &mut sub_target, &single_offload_res)
                .await
                .unwrap();
            assert_eq!(codec.rayon_hits(), 0);
            assert!(codec.inline_hits() > 0);

            // Threshold None or above chunk size stays inline.
            for res in [
                inline_res.clone().with_compute_target(1),
                high_res.clone().with_compute_target(1),
            ] {
                codec.reset();
                let _: Vec<u32> = array
                    .async_retrieve_array_subset(&straddle, &res)
                    .await
                    .unwrap();
                assert_eq!(codec.rayon_hits(), 0);
                assert!(codec.inline_hits() > 0);
            }
        });
    }

    // 2. Variable-length string multi-chunk array offloads.
    {
        let codec = Arc::new(TrackingCodec::default());
        let store = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(vec![8], vec![4], data_type::string(), "")
            .bytes_to_bytes_codecs(vec![codec.clone()])
            .build(store, "/")
            .unwrap();
        let strings: Vec<String> = (0..8)
            .map(|i| format!("element-{i:04}-payload-bytes"))
            .collect();
        array
            .store_array_subset(&array.subset_all(), &strings, &Resources::default())
            .unwrap();

        rt.block_on(async {
            codec.reset();
            let got: Vec<String> = array
                .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[1..7]), &offload_res)
                .await
                .unwrap();
            assert_eq!(got, &strings[1..7]);
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);
        });
    }

    // 3. Optional fixed-length sharded multi-chunk array offloads.
    {
        let codec = Arc::new(TrackingCodec::default());
        let store = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(
            vec![64],
            vec![32],
            data_type::uint32().to_optional(),
            FillValue::new_optional_null(),
        )
        .subchunk_shape(vec![16])
        .bytes_to_bytes_codecs(vec![codec.clone()])
        .build(store, "/")
        .unwrap();
        let vals: Vec<Option<u32>> = (0..64).map(|i| (i % 3 != 0).then_some(i as u32)).collect();
        array
            .store_array_subset(&array.subset_all(), &vals, &Resources::default())
            .unwrap();

        rt.block_on(async {
            codec.reset();
            let subset = ArraySubset::new_with_ranges(&[8..56]);
            let got: Vec<Option<u32>> = array
                .async_retrieve_array_subset(&subset, &offload_res)
                .await
                .unwrap();
            assert_eq!(got, &vals[8..56]);
            assert!(codec.rayon_hits() > 0);
            assert_eq!(codec.inline_hits(), 0);
        });
    }
}

#[test]
fn async_offload_cancellation_mid_rayon_decode_is_safe() {
    let rt = current_thread_rt();
    let gate = DecodeGate::new();
    let codec = Arc::new(TrackingCodec {
        rayon_hits: AtomicUsize::new(0),
        inline_hits: AtomicUsize::new(0),
        gate: Some(Arc::clone(&gate)),
    });
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![16, 16], vec![8, 8], data_type::uint32(), 0u32)
        .subchunk_shape(vec![4, 4])
        .bytes_to_bytes_codecs(vec![codec.clone()])
        .build(store, "/")
        .unwrap();
    let data: Vec<u32> = (0..256).collect();
    array
        .store_array_subset(&array.subset_all(), &data, &Resources::default())
        .unwrap();

    // Start an async sharded subset decode that allocates an `OwnedOutput`, subdivides it into
    // `OwnedFixedTarget`s, and offloads subchunk decodes onto Rayon. Cancel (drop) the future
    // while a Rayon thread is paused inside `TrackingCodec::decode`, then release the Rayon
    // worker so it writes into its `OwnedFixedTarget` after the caller future is gone.
    let res = Resources::default()
        .with_compute_offload_threshold(Some(1))
        .with_compute_target(2);
    let subset = ArraySubset::new_with_ranges(&[2..14, 2..14]);

    let gate_c = Arc::clone(&gate);
    let waiter = std::thread::spawn(move || {
        gate_c.wait_until_entered();
    });

    rt.block_on(async {
        let mut fut = Box::pin(async {
            let _: ArrayBytes<'static> = array
                .async_retrieve_array_subset(&subset, &res)
                .await
                .unwrap();
        });
        // Poll until at least one Rayon worker enters `TrackingCodec::decode`.
        futures::future::poll_fn(|cx| {
            let _ = fut.as_mut().poll(cx);
            if *gate.entered.lock().unwrap() {
                std::task::Poll::Ready(())
            } else {
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        })
        .await;
        // Dropping `fut` here cancels the async drive and drops `OwnedOutput` while Rayon is live.
        drop(fut);
    });

    waiter.join().unwrap();
    // Release the Rayon workers so they complete writing into their keepalive-owned targets.
    gate.release();

    // Wait briefly for the worker to finish writing and drop its Arc<OwnedOutputInner>.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !gate.finished.load(Ordering::SeqCst) {
        assert!(
            std::time::Instant::now() < deadline,
            "Rayon worker did not finish after release"
        );
        std::thread::yield_now();
    }
    assert!(codec.rayon_hits() > 0);
}

#[test]
fn async_drive_offload_with_external_read_and_missing_source() {
    let rt = current_thread_rt();
    let store = Arc::new(MemoryStore::new());
    let handle = (store, StoreKey::new("missing").unwrap());
    let options = CodecOptions::default();
    let resources = Resources::default().with_compute_offload_threshold(Some(1));

    rt.block_on(async {
        let task = Task::read(
            ByteSource::external(),
            [zarrs::storage::byte_range::ByteRange::FromStart(0, None)],
            |reads, _| {
                assert!(matches!(reads, zarrs_codec::plan::Reads::Missing));
                assert!(rayon::current_thread_index().is_some());
                Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![42u8]))))
            },
        )
        .with_hint(StepHint { compute_bytes: 128 });
        let val = async_drive_offload(task, &handle, &options, &resources)
            .await
            .unwrap();
        assert!(matches!(val, TaskValue::Bytes(b) if b.as_ref() == [42u8]));
    });
}
