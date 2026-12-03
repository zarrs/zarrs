#![allow(missing_docs)]

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
use zarrs::array::codec::array_to_bytes::sharding::{
    ShardingCodecBuilder, ShardingCodecOptions, ShardingIndexLocation, SubchunkWriteOrder,
};
#[cfg(feature = "transpose")]
use zarrs::array::codec::{TransposeCodec, TransposeOrder};
use zarrs::array::{ArrayBuilder, ArrayBytes, CodecOptions, Resources, data_type};
use zarrs::storage::byte_range::ByteRangeIterator;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncBytesIterator, AsyncMaybeBytesIterator, AsyncMultipartWriter, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits,
};
use zarrs::storage::{
    Bytes, CowBytes, MultipartCapabilities, MultipartPatch, OffsetBytesIterator, StorageError,
    StoreKey, StorePrefix, SyncBytesIterator, SyncMaybeBytesIterator, SyncMultipartWriter,
    SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints, WritePayload,
};
use zarrs_codec::{ArrayToBytesCodecTraits, CodecSpecificOptions};
use zarrs_filesystem::FilesystemStore;

#[derive(Default, Debug)]
struct StoreCounters {
    set_payload_calls: AtomicUsize,
    set_multipart_calls: AtomicUsize,
    write_payload_calls: AtomicUsize,
    patch_calls: AtomicUsize,
    finish_calls: AtomicUsize,
    abort_calls: AtomicUsize,
    erase_calls: AtomicUsize,
    fail_on_write_call: AtomicUsize,
    multipart_unimplemented: AtomicBool,
}

struct MockMultipartStore {
    data: Arc<Mutex<HashMap<StoreKey, Bytes>>>,
    hints: WriteHints,
    counters: Arc<StoreCounters>,
}

impl MockMultipartStore {
    fn new(hints: WriteHints) -> Self {
        Self {
            data: Arc::new(Mutex::new(HashMap::new())),
            hints,
            counters: Arc::new(StoreCounters::default()),
        }
    }

    fn counters(&self) -> &StoreCounters {
        &self.counters
    }

    fn get_bytes(&self, key: &StoreKey) -> Option<Bytes> {
        self.data.lock().unwrap().get(key).cloned()
    }
}

struct MockMultipartWriter {
    key: StoreKey,
    data: Arc<Mutex<HashMap<StoreKey, Bytes>>>,
    counters: Arc<StoreCounters>,
    patch_cap: MultipartPatch,
    buf: Vec<u8>,
    committed: bool,
}

impl MockMultipartWriter {
    fn write_slice(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        let call = self
            .counters
            .write_payload_calls
            .fetch_add(1, Ordering::SeqCst)
            + 1;
        let fail_at = self.counters.fail_on_write_call.load(Ordering::SeqCst);
        if fail_at != 0 && call == fail_at {
            return Err(StorageError::Other("injected multipart write error".into()));
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn write_payload_inner(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        let call = self
            .counters
            .write_payload_calls
            .fetch_add(1, Ordering::SeqCst)
            + 1;
        let fail_at = self.counters.fail_on_write_call.load(Ordering::SeqCst);
        if fail_at != 0 && call == fail_at {
            return Err(StorageError::Other("injected multipart write error".into()));
        }
        match payload {
            WritePayload::Single(b) => self.buf.extend_from_slice(&b),
            WritePayload::Vectored(parts) => {
                for part in parts {
                    self.buf.extend_from_slice(&part);
                }
            }
        }
        Ok(())
    }

    fn patch_inner(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        if !self.patch_cap.supports_range(offset, bytes.len() as u64) {
            return Err(StorageError::Unsupported("patch unsupported".into()));
        }
        self.counters.patch_calls.fetch_add(1, Ordering::SeqCst);
        let start = usize::try_from(offset).unwrap();
        let end = start + bytes.len();
        self.buf[start..end].copy_from_slice(&bytes);
        Ok(())
    }

    fn finish_inner(&mut self) {
        self.counters.finish_calls.fetch_add(1, Ordering::SeqCst);
        self.data
            .lock()
            .unwrap()
            .insert(self.key.clone(), Bytes::from(std::mem::take(&mut self.buf)));
        self.committed = true;
    }

    fn abort_inner(&mut self) {
        self.counters.abort_calls.fetch_add(1, Ordering::SeqCst);
        self.buf.clear();
        self.committed = true;
    }
}

impl SyncMultipartWriter for MockMultipartWriter {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.write_slice(&part)
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.write_payload_inner(payload)
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.patch_inner(offset, bytes)
    }

    fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
        self.finish_inner();
        Ok(())
    }

    fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
        self.abort_inner();
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncMultipartWriter for MockMultipartWriter {
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.write_slice(&part)
    }

    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.write_payload_inner(payload)
    }

    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.patch_inner(offset, bytes)
    }

    async fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
        self.finish_inner();
        Ok(())
    }

    async fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
        self.abort_inner();
        Ok(())
    }
}

impl SyncReadableStorageTraits for MockMultipartStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let Some(bytes) = self.data.lock().unwrap().get(key).cloned() else {
            return Ok(None);
        };
        let mut results = Vec::new();
        for range in byte_ranges {
            let start_end = range.checked_range(bytes.len() as u64).ok_or_else(|| {
                zarrs::storage::byte_range::InvalidByteRangeError::new(range, bytes.len() as u64)
            })?;
            let start = usize::try_from(start_end.start).unwrap();
            let end = usize::try_from(start_end.end).unwrap();
            results.push(Ok(bytes.slice(start..end)));
        }
        Ok(Some(Box::new(results.into_iter()) as SyncBytesIterator<'a>))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(self.data.lock().unwrap().get(key).map(|b| b.len() as u64))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl SyncWritableStorageTraits for MockMultipartStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.data
            .lock()
            .unwrap()
            .insert(key.clone(), value.into_bytes());
        Ok(())
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.counters
            .set_payload_calls
            .fetch_add(1, Ordering::SeqCst);
        self.data
            .lock()
            .unwrap()
            .insert(key.clone(), value.into_contiguous().into_bytes());
        Ok(())
    }

    fn set_partial_many<'a>(
        &'a self,
        _key: &StoreKey,
        _offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        Err(StorageError::Unsupported("set_partial_many".into()))
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.counters.erase_calls.fetch_add(1, Ordering::SeqCst);
        self.data.lock().unwrap().remove(key);
        Ok(())
    }

    fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    fn write_hints(&self) -> WriteHints {
        self.hints
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        if self.counters.multipart_unimplemented.load(Ordering::SeqCst) {
            return Err(StorageError::Unsupported("multipart unimplemented".into()));
        }
        self.counters
            .set_multipart_calls
            .fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MockMultipartWriter {
            key: key.clone(),
            data: self.data.clone(),
            counters: self.counters.clone(),
            patch_cap: self.hints.multipart.patch,
            buf: Vec::new(),
            committed: false,
        }))
    }

    fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for MockMultipartStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        SyncReadableStorageTraits::get_partial_many(self, key, byte_ranges).map(|opt| {
            opt.map(|iter| {
                let items: Vec<_> = iter.collect();
                Box::pin(futures::stream::iter(items)) as AsyncBytesIterator<'a>
            })
        })
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(self, key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for MockMultipartStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set(self, key, value)
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_payload(self, key, value)
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(self, key, offset_values)
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(self, key)
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(self, prefix)
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    fn write_hints(&self) -> WriteHints {
        self.hints
    }

    async fn set_multipart(
        &self,
        key: &StoreKey,
    ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
        if self.counters.multipart_unimplemented.load(Ordering::SeqCst) {
            return Err(StorageError::Unsupported("multipart unimplemented".into()));
        }
        self.counters
            .set_multipart_calls
            .fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MockMultipartWriter {
            key: key.clone(),
            data: self.data.clone(),
            counters: self.counters.clone(),
            patch_cap: self.hints.multipart.patch,
            buf: Vec::new(),
            committed: false,
        }))
    }

    async fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

fn nz(shape: &[u64]) -> Vec<NonZeroU64> {
    shape.iter().map(|&v| NonZeroU64::new(v).unwrap()).collect()
}

fn sharded_options(order: SubchunkWriteOrder) -> CodecSpecificOptions {
    CodecSpecificOptions::default()
        .with_option(ShardingCodecOptions::default().with_subchunk_write_order(order))
}

fn multipart_hints(patch: MultipartPatch, preferred_part_size: u64) -> WriteHints {
    WriteHints::default().with_multipart(
        MultipartCapabilities::default()
            .with_supported(true)
            .with_patch(patch)
            .with_preferred_part_size(preferred_part_size),
    )
}

#[test]
fn deterministic_orders_stream_byte_identical_to_encode() {
    let orders = [
        SubchunkWriteOrder::C,
        SubchunkWriteOrder::Lexicographic,
        SubchunkWriteOrder::Colexicographic,
        SubchunkWriteOrder::Morton,
    ];
    let locations = [ShardingIndexLocation::End, ShardingIndexLocation::Start];
    let shard_shape = nz(&[16, 16]);
    // Leave top-left 4x4 subchunk fill (0) so omission is exercised too.
    let mut data = vec![0u32; 256];
    for r in 0..16 {
        for c in 0..16 {
            if r >= 4 || c >= 4 {
                data[r * 16 + c] = (r * 16 + c + 1) as u32;
            }
        }
    }

    for &compute_target in &[1usize, 4usize] {
        for location in locations {
            for order in orders {
                // Small preferred part size (128 bytes) forces multiple multipart flushes.
                let store = Arc::new(MockMultipartStore::new(multipart_hints(
                    MultipartPatch::Anywhere,
                    128,
                )));
                let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
                sharding.index_location(location);

                let array =
                    ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
                        .array_to_bytes_codec(Arc::new(sharding.build()))
                        .codec_specific_options(sharded_options(order))
                        .build(store.clone(), "/")
                        .unwrap();

                let resources = Resources::default()
                    .with_compute_target(compute_target)
                    .with_stream_encode_min_bytes(Some(0));
                array.store_chunk(&[0, 0], &data, &resources).unwrap();

                assert_eq!(
                    store.counters().set_multipart_calls.load(Ordering::SeqCst),
                    1
                );
                assert!(
                    store.counters().write_payload_calls.load(Ordering::SeqCst) >= 2,
                    "expected multiple streamed part flushes"
                );
                assert_eq!(store.counters().finish_calls.load(Ordering::SeqCst), 1);
                assert_eq!(
                    store.counters().patch_calls.load(Ordering::SeqCst),
                    usize::from(location == ShardingIndexLocation::Start)
                );

                let key = array.chunk_key(&[0, 0]).unwrap();
                let stored = store.get_bytes(&key).unwrap();
                let expected = array
                    .codecs_bound()
                    .encode(
                        ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
                        &shard_shape,
                        &CodecOptions::default(),
                        resources.compute(),
                    )
                    .unwrap();
                assert_eq!(
                    stored.as_ref(),
                    expected.as_ref(),
                    "byte mismatch for threads={compute_target} {location:?} {order:?}"
                );

                let decoded: Vec<u32> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
                assert_eq!(decoded, data);
            }
        }
    }
}

#[test]
fn all_fill_shard_opens_zero_multipart_uploads() {
    let data = vec![0u32; 64];
    let nonzero = vec![42u32; 64];

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let store = Arc::new(MockMultipartStore::new(multipart_hints(
            MultipartPatch::Anywhere,
            64,
        )));
        let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
        sharding.index_location(location);

        let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .build(store.clone(), "/")
            .unwrap();

        let buffered = Resources::default().with_stream_encode_min_bytes(None);
        let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));

        // Seed an existing chunk via buffered write.
        array.store_chunk(&[0, 0], &nonzero, &buffered).unwrap();
        let key = array.chunk_key(&[0, 0]).unwrap();
        assert!(store.get_bytes(&key).is_some());

        // Overwriting with all-fill streamed opens 0 multipart uploads and erases the chunk.
        array.store_chunk(&[0, 0], &data, &streamed).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().erase_calls.load(Ordering::SeqCst), 1);
        assert!(store.get_bytes(&key).is_none());

        // With store_empty_chunks = true -> still 0 multipart opens, writes index-only via set_payload.
        let store_empty =
            array.with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
        let before_set_payload = store.counters().set_payload_calls.load(Ordering::SeqCst);
        store_empty.store_chunk(&[0, 0], &data, &streamed).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(
            store.counters().set_payload_calls.load(Ordering::SeqCst) - before_set_payload,
            1
        );
        let stored = store.get_bytes(&key).unwrap();
        let expected = store_empty
            .codecs_bound()
            .encode(
                ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
                &nz(&[8, 8]),
                store_empty.codec_options(),
                streamed.compute(),
            )
            .unwrap();
        assert_eq!(stored.as_ref(), expected.as_ref());
    }
}

#[test]
fn append_only_store_streams_end_index_and_falls_back_for_start_index() {
    let data: Vec<u32> = (1u32..=256).collect();
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));

    // End index streams on append-only (Patch::Unsupported) stores.
    let end_store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Unsupported,
        128,
    )));
    let mut end_sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    end_sharding.index_location(ShardingIndexLocation::End);
    let end_array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(end_sharding.build()))
        .build(end_store.clone(), "/")
        .unwrap();
    end_array.store_chunk(&[0, 0], &data, &streamed).unwrap();
    assert_eq!(
        end_store
            .counters()
            .set_multipart_calls
            .load(Ordering::SeqCst),
        1
    );
    let decoded: Vec<u32> = end_array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);

    // Start index falls back cleanly to buffered set_payload on append-only stores.
    let start_store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Unsupported,
        128,
    )));
    let mut start_sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    start_sharding.index_location(ShardingIndexLocation::Start);
    let start_array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(start_sharding.build()))
        .build(start_store.clone(), "/")
        .unwrap();
    start_array.store_chunk(&[0, 0], &data, &streamed).unwrap();
    assert_eq!(
        start_store
            .counters()
            .set_multipart_calls
            .load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        start_store
            .counters()
            .set_payload_calls
            .load(Ordering::SeqCst),
        1
    );
    let decoded: Vec<u32> = start_array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);
}

#[test]
fn mid_stream_error_aborts_and_preserves_existing_chunk() {
    let store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    let array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .build(store.clone(), "/")
        .unwrap();

    let original: Vec<u32> = (1u32..=256).collect();
    let replacement: Vec<u32> = (1001u32..=1256).collect();
    let buffered = Resources::default().with_stream_encode_min_bytes(None);
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));

    array.store_chunk(&[0, 0], &original, &buffered).unwrap();
    store
        .counters()
        .fail_on_write_call
        .store(2, Ordering::SeqCst);

    let err = array.store_chunk(&[0, 0], &replacement, &streamed);
    assert!(err.is_err());
    assert_eq!(store.counters().abort_calls.load(Ordering::SeqCst), 1);
    assert_eq!(store.counters().finish_calls.load(Ordering::SeqCst), 0);

    // Original chunk remains intact.
    let decoded: Vec<u32> = array.retrieve_chunk(&[0, 0], &buffered).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn unimplemented_multipart_falls_back_to_set_payload() {
    let store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    store
        .counters()
        .multipart_unimplemented
        .store(true, Ordering::SeqCst);
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    let array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=256).collect();
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));
    array.store_chunk(&[0, 0], &data, &streamed).unwrap();

    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        0
    );
    assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
    let decoded: Vec<u32> = array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);
}

#[test]
fn threshold_gating_controls_streaming() {
    let data: Vec<u32> = (1u32..=256).collect(); // 1024 bytes decoded
    let decoded_len = (data.len() * size_of::<u32>()) as u64;

    let store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    let array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .build(store.clone(), "/")
        .unwrap();

    // Above decoded length -> buffered.
    array
        .store_chunk(
            &[0, 0],
            &data,
            &Resources::default().with_stream_encode_min_bytes(Some(decoded_len + 1)),
        )
        .unwrap();
    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        0
    );

    // At decoded length -> streams.
    array
        .store_chunk(
            &[0, 0],
            &data,
            &Resources::default().with_stream_encode_min_bytes(Some(decoded_len)),
        )
        .unwrap();
    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        1
    );

    // None -> buffered.
    array
        .store_chunk(
            &[0, 0],
            &data,
            &Resources::default().with_stream_encode_min_bytes(None),
        )
        .unwrap();
    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        1
    );
}

#[cfg(feature = "transpose")]
#[test]
fn array_to_array_codec_runs_upfront_then_streams() {
    let store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    let array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))])
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=256).collect();
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));
    array.store_chunk(&[0, 0], &data, &streamed).unwrap();

    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        1
    );

    let key = array.chunk_key(&[0, 0]).unwrap();
    let stored = store.get_bytes(&key).unwrap();
    let expected = array
        .codecs_bound()
        .encode(
            ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
            &nz(&[16, 16]),
            &CodecOptions::default(),
            streamed.compute(),
        )
        .unwrap();
    assert_eq!(stored.as_ref(), expected.as_ref());

    let decoded: Vec<u32> = array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);

    // All-fill through transpose erases without opening multipart.
    array
        .store_chunk(&[0, 0], vec![0u32; 256], &streamed)
        .unwrap();
    assert_eq!(
        store.counters().set_multipart_calls.load(Ordering::SeqCst),
        1
    );
    assert!(store.get_bytes(&key).is_none());
}

#[cfg(feature = "zstd")]
#[test]
fn outer_bytes_to_bytes_does_not_stream_and_nested_sharding_streams() {
    let data: Vec<u32> = (1u32..=256).collect();
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));

    // Outer Zstd disables streaming.
    let outer_store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    let outer_array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))])
        .build(outer_store.clone(), "/")
        .unwrap();
    outer_array.store_chunk(&[0, 0], &data, &streamed).unwrap();
    assert_eq!(
        outer_store
            .counters()
            .set_multipart_calls
            .load(Ordering::SeqCst),
        0
    );
    let decoded: Vec<u32> = outer_array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);

    // 2-level nested sharding streams and splits concurrency cleanly.
    let nested_store = Arc::new(MockMultipartStore::new(multipart_hints(
        MultipartPatch::Anywhere,
        128,
    )));
    let mut inner = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    inner.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);
    let mut outer = ShardingCodecBuilder::new(nz(&[8, 8]), &data_type::uint32());
    outer.array_to_bytes_codec(Arc::new(inner.build()));
    let nested_array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(outer.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(nested_store.clone(), "/")
        .unwrap();

    nested_array.store_chunk(&[0, 0], &data, &streamed).unwrap();
    assert_eq!(
        nested_store
            .counters()
            .set_multipart_calls
            .load(Ordering::SeqCst),
        1
    );
    let decoded: Vec<u32> = nested_array.retrieve_chunk(&[0, 0], &streamed).unwrap();
    assert_eq!(decoded, data);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_store_chunk_streams_and_matches_encode() {
    let data: Vec<u32> = (1u32..=256).collect();
    let streamed = Resources::default().with_stream_encode_min_bytes(Some(0));

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let store = Arc::new(MockMultipartStore::new(multipart_hints(
            MultipartPatch::Anywhere,
            128,
        )));
        let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
        sharding.index_location(location);
        let array = ArrayBuilder::new(vec![16, 16], vec![16, 16], data_type::uint32(), 0u32)
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .codec_specific_options(sharded_options(SubchunkWriteOrder::Morton))
            .build(store.clone(), "/")
            .unwrap();

        array
            .async_store_chunk(&[0, 0], &data, &streamed)
            .await
            .unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            1
        );

        let key = array.chunk_key(&[0, 0]).unwrap();
        let stored = store.get_bytes(&key).unwrap();
        let expected = array
            .codecs_bound()
            .encode(
                ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
                &nz(&[16, 16]),
                &CodecOptions::default(),
                streamed.compute(),
            )
            .unwrap();
        assert_eq!(stored.as_ref(), expected.as_ref());

        let decoded: Vec<u32> = array
            .async_retrieve_chunk(&[0, 0], &streamed)
            .await
            .unwrap();
        assert_eq!(decoded, data);
    }
}

#[test]
fn filesystem_store_streamed_large_shard_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());

    // 2 MiB uncompressed shard (512 x 1024 u32 = 2 MiB) exceeds FilesystemStore's 1 MiB preferred part size.
    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let mut sharding = ShardingCodecBuilder::new(nz(&[64, 128]), &data_type::uint32());
        sharding.index_location(location);
        let path = match location {
            ShardingIndexLocation::End => "/end",
            ShardingIndexLocation::Start => "/start",
        };
        let array = ArrayBuilder::new(vec![512, 1024], vec![512, 1024], data_type::uint32(), 0u32)
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
            .build(store.clone(), path)
            .unwrap();

        let data: Vec<u32> = (1u32..=(512 * 1024)).collect();
        let resources = Resources::default();
        array.store_chunk(&[0, 0], &data, &resources).unwrap();

        let decoded: Vec<u32> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded, data);
    }
}
