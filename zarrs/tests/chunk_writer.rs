#![allow(missing_docs)]

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use walkdir::WalkDir;
use zarrs::array::codec::{
    BytesCodec, ShardingCodecBuilder, ShardingCodecOptions, ShardingIndexLocation,
    SubchunkWriteOrder,
};
use zarrs::array::storage_transformer::{
    StorageTransformer, StorageTransformerChain, StorageTransformerCreateError,
    StorageTransformerPlugin, StorageTransformerTraits, SyncStorageTransformerTraits,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayError, ArraySubset, ArrayToBytesCodecSubchunkingTraits,
    ArrayToBytesCodecTraits, BytesRepresentation, ChunkShape, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    CowBytes, DataType, ElementOrder, EncodedSubchunk, FillValue, RecommendedConcurrency,
    Resources, SyncChunkWriter, UnboundArrayToBytesCodecTraits, data_type,
};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::node::NodePath;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{
    Bytes, MultipartCapabilities, MultipartPatch, StorageError, StoreKey, StorePrefix,
    SyncListableStorage, SyncMultipartWriter, SyncReadableStorage, SyncReadableStorageTraits,
    SyncReadableWritableStorage, SyncWritableStorage, SyncWritableStorageTraits, WriteHints,
    WritePayload,
};
use zarrs_filesystem::FilesystemStore;
use zarrs_storage::byte_range::{ByteRangeIterator, InvalidByteRangeError};

#[derive(Default, Debug)]
struct MockCounters {
    set_calls: AtomicUsize,
    set_payload_calls: AtomicUsize,
    set_multipart_calls: AtomicUsize,
    patch_calls: AtomicUsize,
    finish_calls: AtomicUsize,
    abort_calls: AtomicUsize,
    erase_calls: AtomicUsize,
    fail_next_multipart_write: AtomicBool,
    /// `set_multipart` returns `Unsupported` despite the write hints.
    multipart_unimplemented: AtomicBool,
}

#[derive(Debug)]
struct MockMultipartStore {
    data: Arc<Mutex<HashMap<StoreKey, Bytes>>>,
    hints: WriteHints,
    counters: Arc<MockCounters>,
}

impl MockMultipartStore {
    fn new(hints: WriteHints) -> Self {
        Self {
            data: Arc::new(Mutex::new(HashMap::new())),
            hints,
            counters: Arc::new(MockCounters::default()),
        }
    }

    fn counters(&self) -> &Arc<MockCounters> {
        &self.counters
    }
}

struct MockSyncMultipartWriter {
    data: Arc<Mutex<HashMap<StoreKey, Bytes>>>,
    key: StoreKey,
    patch: MultipartPatch,
    counters: Arc<MockCounters>,
    buffer: Vec<u8>,
    finished: bool,
    aborted: bool,
}

impl SyncMultipartWriter for MockSyncMultipartWriter {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        if self
            .counters
            .fail_next_multipart_write
            .swap(false, Ordering::SeqCst)
        {
            return Err(StorageError::Other("injected multipart write error".into()));
        }
        self.buffer.extend_from_slice(&part);
        Ok(())
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.patch_calls.fetch_add(1, Ordering::SeqCst);
        let len = bytes.len() as u64;
        if !self.patch.supports_range(offset, len) {
            return Err(StorageError::Unsupported(format!(
                "patch offset={offset} len={len} exceeds {:?}",
                self.patch
            )));
        }
        let start = usize::try_from(offset)
            .map_err(|_| StorageError::Other("patch offset out of bounds".into()))?;
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| StorageError::Other("patch range overflow".into()))?;
        if end > self.buffer.len() {
            return Err(StorageError::Other(format!(
                "patch range {start}..{end} exceeds written length {}",
                self.buffer.len()
            )));
        }
        self.buffer[start..end].copy_from_slice(&bytes);
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> Result<(), StorageError> {
        self.counters.finish_calls.fetch_add(1, Ordering::SeqCst);
        self.finished = true;
        self.data.lock().unwrap().insert(
            self.key.clone(),
            Bytes::from(std::mem::take(&mut self.buffer)),
        );
        Ok(())
    }

    fn abort(mut self: Box<Self>) -> Result<(), StorageError> {
        self.counters.abort_calls.fetch_add(1, Ordering::SeqCst);
        self.aborted = true;
        self.buffer.clear();
        Ok(())
    }
}

impl SyncReadableStorageTraits for MockMultipartStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::SyncMaybeBytesIterator<'a>, StorageError> {
        let Some(value) = self.data.lock().unwrap().get(key).cloned() else {
            return Ok(None);
        };
        let mut results = Vec::new();
        for range in byte_ranges {
            let r = range
                .checked_range(value.len() as u64)
                .ok_or_else(|| InvalidByteRangeError::new(range, value.len() as u64))?;
            let start = usize::try_from(r.start).unwrap();
            let end = usize::try_from(r.end).unwrap();
            results.push(Ok(value.slice(start..end)));
        }
        Ok(Some(Box::new(results.into_iter())))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(self.data.lock().unwrap().get(key).map(|v| v.len() as u64))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl SyncWritableStorageTraits for MockMultipartStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.counters.set_calls.fetch_add(1, Ordering::SeqCst);
        self.data
            .lock()
            .unwrap()
            .insert(key.clone(), value.into_bytes());
        Ok(())
    }

    fn set_payload(&self, key: &StoreKey, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.counters
            .set_payload_calls
            .fetch_add(1, Ordering::SeqCst);
        self.data
            .lock()
            .unwrap()
            .insert(key.clone(), payload.into_contiguous().into_bytes());
        Ok(())
    }

    fn set_partial_many(
        &self,
        _key: &StoreKey,
        _offset_values: zarrs_storage::OffsetBytesIterator<'_>,
    ) -> Result<(), StorageError> {
        Err(StorageError::Unsupported("set_partial_many".into()))
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.counters.erase_calls.fetch_add(1, Ordering::SeqCst);
        self.data.lock().unwrap().remove(key);
        Ok(())
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.data
            .lock()
            .unwrap()
            .retain(|k, _| !k.has_prefix(prefix));
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    fn write_hints(&self) -> WriteHints {
        self.hints
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        if !self.hints.multipart.supported
            || self.counters.multipart_unimplemented.load(Ordering::SeqCst)
        {
            return Err(StorageError::Unsupported("multipart".into()));
        }
        self.counters
            .set_multipart_calls
            .fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MockSyncMultipartWriter {
            data: Arc::clone(&self.data),
            key: key.clone(),
            patch: self.hints.multipart.patch,
            counters: Arc::clone(&self.counters),
            buffer: Vec::new(),
            finished: false,
            aborted: false,
        }))
    }

    fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

fn build_sharded_array<TStorage: ?Sized>(
    storage: Arc<TStorage>,
    shape: Vec<u64>,
    chunk_shape: Vec<u64>,
    subchunk_shape: Vec<u64>,
    index_location: ShardingIndexLocation,
    order: SubchunkWriteOrder,
    compressed: bool,
) -> Array<TStorage> {
    let subchunk_nz: Vec<NonZeroU64> = subchunk_shape
        .iter()
        .map(|&v| NonZeroU64::new(v).unwrap())
        .collect();
    let mut sharding = ShardingCodecBuilder::new(subchunk_nz, &data_type::uint16());
    sharding
        .index_location(index_location)
        .array_to_bytes_codec(Arc::new(BytesCodec::little()));
    #[cfg(feature = "zstd")]
    if compressed {
        sharding.bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::ZstdCodec::new(
            0, false,
        ))]);
    }
    #[cfg(not(feature = "zstd"))]
    let _ = compressed;

    let mut builder = ArrayBuilder::new(shape, chunk_shape, data_type::uint16(), 7u16);
    builder.array_to_bytes_codec(sharding.build_arc());
    let array = builder.build(storage, "/array").unwrap();
    array
        .with_codec_specific_options(
            &CodecSpecificOptions::default()
                .with_option(ShardingCodecOptions::default().with_subchunk_write_order(order)),
        )
        .unwrap()
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[test]
fn sync_chunk_writer_is_send_static() {
    fn assert_send_static<T: Send + 'static>() {}
    assert_send_static::<SyncChunkWriter>();
}

#[test]
fn sync_chunk_writer_memory_deterministic_orders_byte_identical() {
    let resources = Resources::default();
    // 12x12 chunk with 3x4 subchunks -> 4x3 subchunk grid; top 3 rows are fill value so the top
    // row of subchunks is omitted.
    let data: Vec<u16> = (0..144u16)
        .map(|i| if i < 36 { 7 } else { i + 10 })
        .collect();

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        for order in [
            #[allow(deprecated)]
            SubchunkWriteOrder::C,
            SubchunkWriteOrder::Lexicographic,
            SubchunkWriteOrder::Colexicographic,
            SubchunkWriteOrder::Morton,
        ] {
            for compressed in [false, true] {
                let ref_store = Arc::new(MemoryStore::new());
                let ref_array = build_sharded_array(
                    ref_store.clone(),
                    vec![12, 12],
                    vec![12, 12],
                    vec![3, 4],
                    location,
                    order,
                    compressed,
                );
                ref_array
                    .store_chunk(&[0, 0], data.clone(), &resources)
                    .unwrap();
                let expected = ref_array
                    .retrieve_encoded_chunk(&[0, 0])
                    .unwrap()
                    .expect("reference shard stored");

                let inc_store = Arc::new(MemoryStore::new());
                let inc_array = build_sharded_array(
                    inc_store.clone(),
                    vec![12, 12],
                    vec![12, 12],
                    vec![3, 4],
                    location,
                    order,
                    compressed,
                );
                let chunk_shape = inc_array.chunk_shape(&[0, 0]).unwrap();
                let encoder = inc_array
                    .codecs_bound()
                    .clone()
                    .create_incremental_encoder(
                        &chunk_shape,
                        zarrs::array::codec::stream::StreamCapabilities::default()
                            .with_patch(zarrs::array::codec::stream::PatchSupport::Anywhere),
                        inc_array.codec_options(),
                    )
                    .unwrap()
                    .unwrap();
                let plan = encoder.subchunk_plan().unwrap();

                let mut writer = inc_array.chunk_writer(&[0, 0]).unwrap();
                let full_bytes =
                    ArrayBytes::from(zarrs::array::transmute_to_bytes_vec(data.clone()));
                for sub in &plan.subchunks {
                    let sub_bytes = full_bytes
                        .extract_array_subset(&sub.subset, &[12, 12], &data_type::uint16())
                        .unwrap();
                    writer
                        .write_subchunk(&sub.indices, sub_bytes, &resources)
                        .unwrap();
                }
                writer.finish(&resources).unwrap();

                let actual = inc_array
                    .retrieve_encoded_chunk(&[0, 0])
                    .unwrap()
                    .expect("incremental shard stored");
                assert_eq!(
                    actual, expected,
                    "location={location:?} order={order:?} compressed={compressed}"
                );
                let roundtrip: Vec<u16> = inc_array.retrieve_chunk(&[0, 0], &resources).unwrap();
                assert_eq!(roundtrip, data);
            }
        }
    }
}

#[test]
fn sync_chunk_writer_memory_parallel_batch_and_arbitrary_order() {
    let store = Arc::new(MemoryStore::new());
    let array = build_sharded_array(
        store,
        vec![8, 8],
        vec![8, 8],
        vec![4, 4],
        ShardingIndexLocation::Start,
        SubchunkWriteOrder::Unordered,
        true,
    );

    // Parallel batch with compute_target = 4, writing in arbitrary order with one fill subchunk
    // and leaving [1, 0] unwritten.
    let resources = Resources::default().with_compute_target(4);
    let mut writer = array.chunk_writer(&[0, 0]).unwrap();
    writer
        .write_subchunks(
            [
                ([1u64, 1], vec![44u16; 16]),
                ([0, 0], vec![7u16; 16]), // fill value -> omitted
                ([0, 1], vec![22u16; 16]),
            ],
            &resources,
        )
        .unwrap();
    writer.finish(&resources).unwrap();

    let decoded: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
    for r in 0..8usize {
        for c in 0..8usize {
            let expected = match (r / 4, c / 4) {
                (0, 1) => 22,
                (1, 1) => 44,
                _ => 7,
            };
            assert_eq!(decoded[r * 8 + c], expected, "at ({r}, {c})");
        }
    }

    // Also exercise compute_target = 1 sequential path in write_subchunks.
    let serial_resources = Resources::default().with_compute_target(1);
    let mut writer = array.chunk_writer(&[0, 0]).unwrap();
    writer
        .write_subchunks(
            [([0u64, 0], vec![10u16; 16]), ([1, 0], vec![30u16; 16])],
            &serial_resources,
        )
        .unwrap();
    writer.finish(&serial_resources).unwrap();
    let decoded: Vec<u16> = array.retrieve_chunk(&[0, 0], &serial_resources).unwrap();
    assert_eq!(decoded[0], 10);
    assert_eq!(decoded[4 * 8], 30);
    assert_eq!(decoded[4], 7);
}

#[test]
fn sync_chunk_writer_validation_errors_and_element_order() {
    let store = Arc::new(MemoryStore::new());
    let array = build_sharded_array(
        store.clone(),
        vec![4, 6],
        vec![4, 6],
        vec![2, 3],
        ShardingIndexLocation::End,
        SubchunkWriteOrder::Lexicographic,
        false,
    );
    let resources = Resources::default();

    // Out-of-bounds chunk_indices rejected
    assert!(array.chunk_writer(&[1, 0]).is_err());
    assert!(array.chunk_writer(&[0]).is_err());

    let mut writer = array.chunk_writer(&[0, 0]).unwrap();
    // Out-of-bounds subchunk, wrong dimensionality, wrong length -> Err, writer stays usable
    assert!(
        writer
            .write_subchunk(&[2, 0], vec![1u16; 6], &resources)
            .is_err()
    );
    assert!(
        writer
            .write_subchunk(&[0], vec![1u16; 6], &resources)
            .is_err()
    );
    assert!(
        writer
            .write_subchunk(&[0, 0], vec![1u16; 5], &resources)
            .is_err()
    );

    // Write valid subchunk, then duplicate -> Err, writer stays usable
    writer
        .write_subchunk(&[0, 0], vec![1u16, 2, 3, 4, 5, 6], &resources)
        .unwrap();
    assert!(
        writer
            .write_subchunk(&[0, 0], vec![9u16; 6], &resources)
            .is_err()
    );
    assert!(
        writer
            .write_subchunk(&[0, 0], vec![7u16; 6], &resources)
            .is_err()
    );

    // Write fill subchunk, then duplicate -> Err
    writer
        .write_subchunk(&[0, 1], vec![7u16; 6], &resources)
        .unwrap();
    assert!(
        writer
            .write_subchunk(&[0, 1], vec![7u16; 6], &resources)
            .is_err()
    );
    assert!(
        writer
            .write_subchunk(&[0, 1], vec![9u16; 6], &resources)
            .is_err()
    );

    // Finish succeeds with the valid writes
    writer.finish(&resources).unwrap();
    let sub: Vec<u16> = array
        .retrieve_partial_chunk(
            &[0, 0],
            &ArraySubset::new_with_ranges(&[0..2, 0..3]),
            &resources,
        )
        .unwrap();
    assert_eq!(sub, vec![1, 2, 3, 4, 5, 6]);

    // ElementOrder::F input is reordered to C order before encoding
    let f_array = array.with_element_order(ElementOrder::F);
    let mut writer = f_array.chunk_writer(&[0, 0]).unwrap();
    // 2x3 matrix in Fortran (column-major) order: [[1, 3, 5], [2, 4, 6]] -> flat F = [1, 2, 3, 4, 5, 6]
    writer
        .write_subchunk(&[0, 0], vec![1u16, 2, 3, 4, 5, 6], &resources)
        .unwrap();
    writer.finish(&resources).unwrap();
    let c_sub: Vec<u16> = f_array
        .with_element_order(ElementOrder::C)
        .retrieve_partial_chunk(
            &[0, 0],
            &ArraySubset::new_with_ranges(&[0..2, 0..3]),
            &resources,
        )
        .unwrap();
    assert_eq!(c_sub, vec![1, 3, 5, 2, 4, 6]);

    // Unsupported codecs return ArrayError::UnsupportedMethod
    let plain_array = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::uint16(), 0u16)
        .build(store.clone(), "/plain")
        .unwrap();
    assert!(matches!(
        plain_array.chunk_writer(&[0, 0]),
        Err(ArrayError::UnsupportedMethod(_))
    ));

    #[cfg(feature = "crc32c")]
    {
        let mut b = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::uint16(), 0u16);
        b.array_to_bytes_codec(
            ShardingCodecBuilder::new(
                vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(2).unwrap()],
                &data_type::uint16(),
            )
            .build_arc(),
        );
        b.bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::Crc32cCodec::new())]);
        let b2b_array = b.build(store, "/sharded_b2b").unwrap();
        assert!(matches!(
            b2b_array.chunk_writer(&[0, 0]),
            Err(ArrayError::UnsupportedMethod(_))
        ));
    }
}

fn find_zarrs_tmp_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    WalkDir::new(dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".zarrs.tmp"))
        .map(|e| e.into_path())
        .collect()
}

#[test]
fn sync_chunk_writer_filesystem_multipart_atomicity_drop_and_abort() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let resources = Resources::default();

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let array = build_sharded_array(
            store.clone(),
            vec![8, 8],
            vec![8, 8],
            vec![4, 4],
            location,
            SubchunkWriteOrder::Lexicographic,
            true,
        );

        // Seed an initial chunk so we can verify invisibility before finish and preservation on
        // drop/abort.
        let initial: Vec<u16> = (0..64).map(|i| 100 + i).collect();
        array
            .store_chunk(&[0, 0], initial.clone(), &resources)
            .unwrap();

        // Start streaming a replacement; before finish, old value is still visible.
        let mut writer = array.chunk_writer(&[0, 0]).unwrap();
        writer
            .write_subchunk(&[0, 0], vec![500u16; 16], &resources)
            .unwrap();
        let observed: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(observed, initial);

        // Dropping mid-stream cleans up `.zarrs.tmp` and leaves old value intact.
        drop(writer);
        assert!(
            find_zarrs_tmp_files(dir.path()).is_empty(),
            "leftover .zarrs.tmp after drop"
        );
        let observed: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(observed, initial);

        // Explicit abort cleans up `.zarrs.tmp` and leaves old value intact.
        let mut writer = array.chunk_writer(&[0, 0]).unwrap();
        writer
            .write_subchunk(&[0, 1], vec![600u16; 16], &resources)
            .unwrap();
        writer.abort().unwrap();
        assert!(
            find_zarrs_tmp_files(dir.path()).is_empty(),
            "leftover .zarrs.tmp after abort"
        );
        let observed: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(observed, initial);

        // Complete commit replaces the chunk atomically with no leftover `.zarrs.tmp`.
        let mut writer = array.chunk_writer(&[0, 0]).unwrap();
        writer
            .write_subchunks(
                [([0u64, 0], vec![11u16; 16]), ([1, 1], vec![22u16; 16])],
                &resources,
            )
            .unwrap();
        writer.finish(&resources).unwrap();
        assert!(find_zarrs_tmp_files(dir.path()).is_empty());

        let committed: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(committed[0], 11);
        assert_eq!(committed[4 * 8 + 4], 22);
        assert_eq!(committed[4], 7);
    }
}

#[test]
fn sync_chunk_writer_all_fill_zero_multipart_and_erases_existing() {
    let resources = Resources::default();
    let hints = WriteHints::default().with_multipart(
        MultipartCapabilities::default()
            .with_supported(true)
            .with_patch(MultipartPatch::Anywhere),
    );

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let store = Arc::new(MockMultipartStore::new(hints));
        let array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            location,
            SubchunkWriteOrder::Lexicographic,
            false,
        );

        // Pre-populate chunk so we verify erase removes it.
        array
            .store_chunk(&[0, 0], vec![99u16; 16], &resources)
            .unwrap();
        assert!(array.retrieve_encoded_chunk(&[0, 0]).unwrap().is_some());

        // Write only fill-value subchunks -> 0 set_multipart calls, erases existing chunk.
        let mut writer = array.chunk_writer(&[0, 0]).unwrap();
        writer
            .write_subchunk(&[0, 0], vec![7u16; 4], &resources)
            .unwrap();
        writer
            .write_subchunk(&[1, 1], vec![7u16; 4], &resources)
            .unwrap();
        writer.finish(&resources).unwrap();

        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().erase_calls.load(Ordering::SeqCst), 1);
        assert!(array.retrieve_encoded_chunk(&[0, 0]).unwrap().is_none());

        // Finish immediately with zero writes -> 0 set_multipart calls, erases existing chunk.
        array
            .store_chunk(&[0, 0], vec![88u16; 16], &resources)
            .unwrap();
        let writer = array.chunk_writer(&[0, 0]).unwrap();
        writer.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().erase_calls.load(Ordering::SeqCst), 2);
        assert!(array.retrieve_encoded_chunk(&[0, 0]).unwrap().is_none());

        // With store_empty_chunks == true -> still 0 set_multipart calls, commits index-only shard
        // via set_payload byte-identical to store_chunk.
        let store_empty_array =
            array.with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
        let ref_store = Arc::new(MemoryStore::new());
        let ref_array = build_sharded_array(
            ref_store,
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            location,
            SubchunkWriteOrder::Lexicographic,
            false,
        )
        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
        ref_array
            .store_chunk(&[0, 0], vec![7u16; 16], &resources)
            .unwrap();
        let expected = ref_array.retrieve_encoded_chunk(&[0, 0]).unwrap().unwrap();

        let mut writer = store_empty_array.chunk_writer(&[0, 0]).unwrap();
        writer
            .write_subchunk(&[0, 0], vec![7u16; 4], &resources)
            .unwrap();
        writer.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
        let actual = store_empty_array
            .retrieve_encoded_chunk(&[0, 0])
            .unwrap()
            .unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn sync_chunk_writer_falls_back_when_multipart_is_unimplemented() {
    let resources = Resources::default();
    for patch in [MultipartPatch::Unsupported, MultipartPatch::Anywhere] {
        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let hints = WriteHints::default().with_multipart(
                MultipartCapabilities::default()
                    .with_supported(true)
                    .with_patch(patch),
            );
            let store = Arc::new(MockMultipartStore::new(hints));
            store
                .counters()
                .multipart_unimplemented
                .store(true, Ordering::SeqCst);
            let array = build_sharded_array(
                store.clone(),
                vec![4, 4],
                vec![4, 4],
                vec![2, 2],
                location,
                SubchunkWriteOrder::Lexicographic,
                false,
            );
            let mut w = array.chunk_writer(&[0, 0]).unwrap();
            w.write_subchunk(&[0, 0], vec![1u16; 4], &resources)
                .unwrap();
            w.write_subchunk(&[1, 1], vec![2u16; 4], &resources)
                .unwrap();
            w.finish(&resources).unwrap();
            assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
            let decoded: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
            assert_eq!(decoded[0], 1);
            assert_eq!(decoded[2 * 4 + 2], 2);
            assert_eq!(decoded[2], 7);
        }
    }
}

#[test]
fn sync_chunk_writer_patch_capabilities_matrix() {
    let resources = Resources::default();
    // 2x2 subchunks -> 4 * 16 bytes + 4 bytes crc32c = 68 bytes (or 64 without crc32c).
    let index_size = if cfg!(feature = "crc32c") {
        68u64
    } else {
        64u64
    };

    // 1. MultipartPatch::Unsupported:
    //    - End index streams via set_multipart with 0 patch calls.
    //    - Start index falls back to buffered set_payload with 0 set_multipart calls.
    {
        let hints = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Unsupported)
                .with_min_part_size(5 * 1024 * 1024),
        );
        let store = Arc::new(MockMultipartStore::new(hints));
        let end_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::End,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = end_array.chunk_writer(&[0, 0]).unwrap();
        w.write_subchunk(&[0, 0], vec![1u16; 4], &resources)
            .unwrap();
        w.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(store.counters().patch_calls.load(Ordering::SeqCst), 0);
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 0);
        let decoded: Vec<u16> = end_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded[0], 1);

        let store = Arc::new(MockMultipartStore::new(hints));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.chunk_writer(&[0, 0]).unwrap();
        w.write_subchunk(&[1, 1], vec![2u16; 4], &resources)
            .unwrap();
        w.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
        let decoded: Vec<u16> = start_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded[2 * 4 + 2], 2);
    }

    // 2. MultipartPatch::Prefix(max_patch_prefix):
    //    - Start index with index_size <= max_patch_prefix AND total size < min_part_size streams
    //      via set_multipart + patch(0, ...).
    //    - Start index with index_size > max_patch_prefix falls back to buffered set_payload.
    {
        let hints_fits = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(index_size))
                .with_min_part_size(5 * 1024 * 1024),
        );
        let store = Arc::new(MockMultipartStore::new(hints_fits));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.chunk_writer(&[0, 0]).unwrap();
        w.write_subchunk(&[0, 1], vec![3u16; 4], &resources)
            .unwrap();
        w.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(store.counters().patch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 0);
        let encoded = start_array
            .retrieve_encoded_chunk(&[0, 0])
            .unwrap()
            .unwrap();
        assert!((encoded.len() as u64) < hints_fits.multipart.min_part_size);
        let decoded: Vec<u16> = start_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded[2], 3);

        // Also test Prefix(max_patch_prefix) when total written bytes >= min_part_size.
        let hints_small_min_part = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(index_size))
                .with_min_part_size(32),
        );
        let store = Arc::new(MockMultipartStore::new(hints_small_min_part));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.chunk_writer(&[0, 0]).unwrap();
        w.write_subchunk(&[0, 0], vec![5u16; 4], &resources)
            .unwrap();
        w.write_subchunk(&[1, 1], vec![6u16; 4], &resources)
            .unwrap();
        w.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(store.counters().patch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 0);
        let encoded = start_array
            .retrieve_encoded_chunk(&[0, 0])
            .unwrap()
            .unwrap();
        assert!((encoded.len() as u64) >= hints_small_min_part.multipart.min_part_size);
        let decoded: Vec<u16> = start_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded[0], 5);
        assert_eq!(decoded[2 * 4 + 2], 6);

        let hints_too_small = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(index_size - 1))
                .with_min_part_size(5 * 1024 * 1024),
        );
        let store = Arc::new(MockMultipartStore::new(hints_too_small));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.chunk_writer(&[0, 0]).unwrap();
        w.write_subchunk(&[0, 1], vec![4u16; 4], &resources)
            .unwrap();
        w.finish(&resources).unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().patch_calls.load(Ordering::SeqCst), 0);
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
        let decoded: Vec<u16> = start_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(decoded[2], 4);
    }

    // 3. MultipartPatch::Anywhere streams both Start and End via set_multipart, and aborts +
    //    poisons on mid-stream I/O error.
    {
        let hints = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Anywhere),
        );
        let store = Arc::new(MockMultipartStore::new(hints));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        start_array
            .store_chunk(&[0, 0], vec![55u16; 16], &resources)
            .unwrap();

        let mut w = start_array.chunk_writer(&[0, 0]).unwrap();
        store
            .counters()
            .fail_next_multipart_write
            .store(true, Ordering::SeqCst);
        assert!(
            w.write_subchunk(&[0, 0], vec![1u16; 4], &resources)
                .is_err()
        );
        assert_eq!(store.counters().abort_calls.load(Ordering::SeqCst), 1);
        // Subsequent write and finish are rejected; existing chunk remains intact.
        assert!(
            w.write_subchunk(&[0, 1], vec![2u16; 4], &resources)
                .is_err()
        );
        assert!(w.finish(&resources).is_err());
        assert_eq!(store.counters().finish_calls.load(Ordering::SeqCst), 0);
        let preserved: Vec<u16> = start_array.retrieve_chunk(&[0, 0], &resources).unwrap();
        assert_eq!(preserved, vec![55u16; 16]);
    }
}

zarrs::plugin::impl_extension_aliases!(MetricsStorageTransformer,
    v3: "zarrs.test_chunk_writer_metrics", []
);

inventory::submit! {
    StorageTransformerPlugin::new::<MetricsStorageTransformer>()
}

static TRANSFORMER_CREATED_WRITABLE: AtomicUsize = AtomicUsize::new(0);
static TRANSFORMER_LAST_METRICS: Mutex<
    Option<Arc<PerformanceMetricsStorageAdapter<dyn SyncWritableStorageTraits>>>,
> = Mutex::new(None);

#[derive(Debug, Default)]
struct MetricsStorageTransformer;

impl StorageTransformerTraits for MetricsStorageTransformer {
    fn create(
        _metadata: &MetadataV3,
        _path: &NodePath,
    ) -> Result<StorageTransformer, StorageTransformerCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn into_sync(self: Arc<Self>) -> Option<Arc<dyn SyncStorageTransformerTraits>> {
        Some(self)
    }

    #[cfg(feature = "async")]
    fn into_async(
        self: Arc<Self>,
    ) -> Option<Arc<dyn zarrs::array::storage_transformer::AsyncStorageTransformerTraits>> {
        Some(self)
    }
}

impl SyncStorageTransformerTraits for MetricsStorageTransformer {
    fn create_readable_transformer(
        self: Arc<Self>,
        storage: SyncReadableStorage,
    ) -> Result<SyncReadableStorage, StorageError> {
        Ok(storage)
    }

    fn create_writable_transformer(
        self: Arc<Self>,
        storage: SyncWritableStorage,
    ) -> Result<SyncWritableStorage, StorageError> {
        TRANSFORMER_CREATED_WRITABLE.fetch_add(1, Ordering::SeqCst);
        let adapter = Arc::new(PerformanceMetricsStorageAdapter::new(storage));
        *TRANSFORMER_LAST_METRICS.lock().unwrap() = Some(adapter.clone());
        Ok(adapter)
    }

    fn create_readable_writable_transformer(
        self: Arc<Self>,
        storage: SyncReadableWritableStorage,
    ) -> Result<SyncReadableWritableStorage, StorageError> {
        Ok(storage)
    }

    fn create_listable_transformer(
        self: Arc<Self>,
        storage: SyncListableStorage,
    ) -> Result<SyncListableStorage, StorageError> {
        Ok(storage)
    }
}

#[test]
fn sync_chunk_writer_goes_through_storage_transformers() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let mut builder = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::uint16(), 7u16);
    builder
        .array_to_bytes_codec(
            ShardingCodecBuilder::new(
                vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(2).unwrap()],
                &data_type::uint16(),
            )
            .build_arc(),
        )
        .storage_transformers(StorageTransformerChain::new(vec![Arc::new(
            MetricsStorageTransformer,
        )]));
    let array = builder.build(store, "/transformed").unwrap();

    let before = TRANSFORMER_CREATED_WRITABLE.load(Ordering::SeqCst);
    let resources = Resources::default();
    let mut writer = array.chunk_writer(&[0, 0]).unwrap();
    writer
        .write_subchunk(&[0, 0], vec![123u16; 4], &resources)
        .unwrap();
    writer.finish(&resources).unwrap();

    assert_eq!(
        TRANSFORMER_CREATED_WRITABLE.load(Ordering::SeqCst),
        before + 1
    );
    let metrics = TRANSFORMER_LAST_METRICS
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .clone();
    assert!(metrics.writes() >= 1);
    assert!(metrics.bytes_written() > 0);
    let decoded: Vec<u16> = array.retrieve_chunk(&[0, 0], &resources).unwrap();
    assert_eq!(decoded[0], 123);
    assert_eq!(decoded[2], 7);
}

#[cfg(feature = "async")]
mod async_tests {
    use super::*;
    use futures::StreamExt;
    use zarrs::array::AsyncChunkWriter;
    use zarrs::array::storage_transformer::AsyncStorageTransformerTraits;
    use zarrs::storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use zarrs::storage::{
        AsyncListableStorage, AsyncMaybeBytesIterator, AsyncMultipartWriter, AsyncReadableStorage,
        AsyncReadableStorageTraits, AsyncReadableWritableStorage, AsyncWritableStorage,
        AsyncWritableStorageTraits,
    };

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

    struct MockAsyncMultipartWriter {
        inner: MockSyncMultipartWriter,
    }

    #[maybe_send_sync::async_trait]
    impl AsyncMultipartWriter for MockAsyncMultipartWriter {
        async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
            self.inner.write(part)
        }

        async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
            self.inner.patch(offset, bytes)
        }

        async fn finish(self: Box<Self>) -> Result<(), StorageError> {
            Box::new(self.inner).finish()
        }

        async fn abort(self: Box<Self>) -> Result<(), StorageError> {
            Box::new(self.inner).abort()
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for MockMultipartStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            let Some(value) = self.data.lock().unwrap().get(key).cloned() else {
                return Ok(None);
            };
            let mut results = Vec::new();
            for range in byte_ranges {
                let r = range
                    .checked_range(value.len() as u64)
                    .ok_or_else(|| InvalidByteRangeError::new(range, value.len() as u64))?;
                let start = usize::try_from(r.start).unwrap();
                let end = usize::try_from(r.end).unwrap();
                results.push(Ok(value.slice(start..end)));
            }
            Ok(Some(futures::stream::iter(results).boxed()))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(self, key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for MockMultipartStore {
        async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            SyncWritableStorageTraits::set(self, key, value)
        }

        async fn set_payload(
            &self,
            key: &StoreKey,
            payload: WritePayload<'_>,
        ) -> Result<(), StorageError> {
            SyncWritableStorageTraits::set_payload(self, key, payload)
        }

        async fn set_partial_many<'a>(
            &'a self,
            _key: &StoreKey,
            _offset_values: zarrs_storage::OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            Err(StorageError::Unsupported("set_partial_many".into()))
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
            if !self.hints.multipart.supported
                || self.counters.multipart_unimplemented.load(Ordering::SeqCst)
            {
                return Err(StorageError::Unsupported("multipart".into()));
            }
            self.counters
                .set_multipart_calls
                .fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockAsyncMultipartWriter {
                inner: MockSyncMultipartWriter {
                    data: Arc::clone(&self.data),
                    key: key.clone(),
                    patch: self.hints.multipart.patch,
                    counters: Arc::clone(&self.counters),
                    buffer: Vec::new(),
                    finished: false,
                    aborted: false,
                },
            }))
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    static ASYNC_TRANSFORMER_CREATED_WRITABLE: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_TRANSFORMER_LAST_METRICS: Mutex<
        Option<Arc<PerformanceMetricsStorageAdapter<dyn AsyncWritableStorageTraits>>>,
    > = Mutex::new(None);

    #[maybe_send_sync::async_trait]
    impl AsyncStorageTransformerTraits for MetricsStorageTransformer {
        async fn create_async_readable_transformer(
            self: Arc<Self>,
            storage: AsyncReadableStorage,
        ) -> Result<AsyncReadableStorage, StorageError> {
            Ok(storage)
        }

        async fn create_async_writable_transformer(
            self: Arc<Self>,
            storage: AsyncWritableStorage,
        ) -> Result<AsyncWritableStorage, StorageError> {
            ASYNC_TRANSFORMER_CREATED_WRITABLE.fetch_add(1, Ordering::SeqCst);
            let adapter = Arc::new(PerformanceMetricsStorageAdapter::new(storage));
            *ASYNC_TRANSFORMER_LAST_METRICS.lock().unwrap() = Some(adapter.clone());
            Ok(adapter)
        }

        async fn create_async_readable_writable_transformer(
            self: Arc<Self>,
            storage: AsyncReadableWritableStorage,
        ) -> Result<AsyncReadableWritableStorage, StorageError> {
            Ok(storage)
        }

        async fn create_async_listable_transformer(
            self: Arc<Self>,
            storage: AsyncListableStorage,
        ) -> Result<AsyncListableStorage, StorageError> {
            Ok(storage)
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[tokio::test]
    async fn async_chunk_writer_is_send_static_and_tokio_spawnable() {
        fn assert_send_static<T: Send + 'static>() {}
        assert_send_static::<AsyncChunkWriter>();

        let store = Arc::new(MemoryStore::new());
        let array = build_sharded_array(
            store,
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
        let handle = tokio::spawn(async move {
            let mut writer = writer;
            let resources = Resources::default();
            writer
                .write_subchunk(&[0, 0], vec![42u16; 4], &resources)
                .await
                .unwrap();
            writer
                .write_subchunks([([1u64, 1], vec![99u16; 4])], &resources)
                .await
                .unwrap();
            writer.finish(&resources).await.unwrap();
        });
        handle.await.unwrap();

        let decoded: Vec<u16> = array
            .async_retrieve_chunk(&[0, 0], &Resources::default())
            .await
            .unwrap();
        assert_eq!(decoded[0], 42);
        assert_eq!(decoded[2 * 4 + 2], 99);
        assert_eq!(decoded[2], 7);
    }

    #[tokio::test]
    async fn async_chunk_writer_memory_deterministic_orders_and_parallel_batch() {
        let resources = Resources::default().with_compute_target(4);
        let data: Vec<u16> = (0..144u16)
            .map(|i| if i < 36 { 7 } else { i + 10 })
            .collect();

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            for order in [
                SubchunkWriteOrder::Lexicographic,
                SubchunkWriteOrder::Colexicographic,
                SubchunkWriteOrder::Morton,
            ] {
                let ref_store = Arc::new(MemoryStore::new());
                let ref_array = build_sharded_array(
                    ref_store,
                    vec![12, 12],
                    vec![12, 12],
                    vec![3, 4],
                    location,
                    order,
                    true,
                );
                ref_array
                    .async_store_chunk(&[0, 0], data.clone(), &resources)
                    .await
                    .unwrap();
                let expected = ref_array
                    .async_retrieve_encoded_chunk(&[0, 0])
                    .await
                    .unwrap()
                    .unwrap();

                let inc_store = Arc::new(MemoryStore::new());
                let inc_array = build_sharded_array(
                    inc_store,
                    vec![12, 12],
                    vec![12, 12],
                    vec![3, 4],
                    location,
                    order,
                    true,
                );
                let chunk_shape = inc_array.chunk_shape(&[0, 0]).unwrap();
                let encoder = inc_array
                    .codecs_bound()
                    .clone()
                    .create_incremental_encoder(
                        &chunk_shape,
                        zarrs::array::codec::stream::StreamCapabilities::default()
                            .with_patch(zarrs::array::codec::stream::PatchSupport::Anywhere),
                        inc_array.codec_options(),
                    )
                    .unwrap()
                    .unwrap();
                let plan = encoder.subchunk_plan().unwrap();
                let full_bytes =
                    ArrayBytes::from(zarrs::array::transmute_to_bytes_vec(data.clone()));
                let batch: Vec<_> = plan
                    .subchunks
                    .iter()
                    .map(|sub| {
                        let sub_bytes = full_bytes
                            .extract_array_subset(&sub.subset, &[12, 12], &data_type::uint16())
                            .unwrap()
                            .into_owned();
                        (sub.indices.clone(), sub_bytes)
                    })
                    .collect();

                let mut writer = inc_array.async_chunk_writer(&[0, 0]).await.unwrap();
                writer.write_subchunks(batch, &resources).await.unwrap();
                writer.finish(&resources).await.unwrap();

                let actual = inc_array
                    .async_retrieve_encoded_chunk(&[0, 0])
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(actual, expected, "location={location:?} order={order:?}");
            }
        }
    }

    #[tokio::test]
    async fn async_chunk_writer_filesystem_multipart_atomicity_drop_and_abort() {
        let dir = tempfile::tempdir().unwrap();
        let sync_store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let store = Arc::new(SyncToAsyncStorageAdapter::new(
            sync_store,
            TokioSpawnBlocking,
        ));
        let resources = Resources::default();

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let array = build_sharded_array(
                store.clone(),
                vec![8, 8],
                vec![8, 8],
                vec![4, 4],
                location,
                SubchunkWriteOrder::Lexicographic,
                true,
            );
            let initial: Vec<u16> = (0..64).map(|i| 200 + i).collect();
            array
                .async_store_chunk(&[0, 0], initial.clone(), &resources)
                .await
                .unwrap();

            // Invisible before finish; dropping mid-stream cleans up `.zarrs.tmp`.
            let mut writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
            writer
                .write_subchunk(&[0, 0], vec![500u16; 16], &resources)
                .await
                .unwrap();
            let observed: Vec<u16> = array
                .async_retrieve_chunk(&[0, 0], &resources)
                .await
                .unwrap();
            assert_eq!(observed, initial);

            drop(writer);
            assert!(
                find_zarrs_tmp_files(dir.path()).is_empty(),
                "leftover .zarrs.tmp after async drop"
            );
            let observed: Vec<u16> = array
                .async_retrieve_chunk(&[0, 0], &resources)
                .await
                .unwrap();
            assert_eq!(observed, initial);

            // Explicit abort cleans up `.zarrs.tmp` and leaves existing chunk intact.
            let mut writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
            writer
                .write_subchunk(&[0, 1], vec![600u16; 16], &resources)
                .await
                .unwrap();
            writer.abort().await.unwrap();
            assert!(
                find_zarrs_tmp_files(dir.path()).is_empty(),
                "leftover .zarrs.tmp after async abort"
            );
            let observed: Vec<u16> = array
                .async_retrieve_chunk(&[0, 0], &resources)
                .await
                .unwrap();
            assert_eq!(observed, initial);

            // Finish commits cleanly with no leftover `.zarrs.tmp`.
            let mut writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
            writer
                .write_subchunks(
                    [([0u64, 0], vec![15u16; 16]), ([1, 1], vec![25u16; 16])],
                    &resources,
                )
                .await
                .unwrap();
            writer.finish(&resources).await.unwrap();
            assert!(find_zarrs_tmp_files(dir.path()).is_empty());

            let committed: Vec<u16> = array
                .async_retrieve_chunk(&[0, 0], &resources)
                .await
                .unwrap();
            assert_eq!(committed[0], 15);
            assert_eq!(committed[4 * 8 + 4], 25);
            assert_eq!(committed[4], 7);
        }
    }

    #[tokio::test]
    async fn async_chunk_writer_falls_back_when_multipart_is_unimplemented() {
        let resources = Resources::default();
        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let hints = WriteHints::default().with_multipart(
                MultipartCapabilities::default()
                    .with_supported(true)
                    .with_patch(MultipartPatch::Anywhere),
            );
            let store = Arc::new(MockMultipartStore::new(hints));
            store
                .counters()
                .multipart_unimplemented
                .store(true, Ordering::SeqCst);
            let array = build_sharded_array(
                store.clone(),
                vec![4, 4],
                vec![4, 4],
                vec![2, 2],
                location,
                SubchunkWriteOrder::Lexicographic,
                false,
            );
            let mut w = array.async_chunk_writer(&[0, 0]).await.unwrap();
            w.write_subchunk(&[1, 1], vec![2u16; 4], &resources)
                .await
                .unwrap();
            w.finish(&resources).await.unwrap();
            assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);
            let decoded: Vec<u16> = array
                .async_retrieve_chunk(&[0, 0], &resources)
                .await
                .unwrap();
            assert_eq!(decoded[2 * 4 + 2], 2);
            assert_eq!(decoded[0], 7);
        }
    }

    #[tokio::test]
    async fn async_chunk_writer_all_fill_and_patch_capabilities() {
        let resources = Resources::default();
        let index_size = if cfg!(feature = "crc32c") {
            68u64
        } else {
            64u64
        };

        // All-fill chunk writes: 0 set_multipart calls and erases existing chunk.
        let hints_anywhere = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Anywhere),
        );
        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let store = Arc::new(MockMultipartStore::new(hints_anywhere));
            let array = build_sharded_array(
                store.clone(),
                vec![4, 4],
                vec![4, 4],
                vec![2, 2],
                location,
                SubchunkWriteOrder::Lexicographic,
                false,
            );
            array
                .async_store_chunk(&[0, 0], vec![99u16; 16], &resources)
                .await
                .unwrap();
            let mut writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
            writer
                .write_subchunk(&[0, 0], vec![7u16; 4], &resources)
                .await
                .unwrap();
            writer.finish(&resources).await.unwrap();
            assert_eq!(
                store.counters().set_multipart_calls.load(Ordering::SeqCst),
                0
            );
            assert_eq!(store.counters().erase_calls.load(Ordering::SeqCst), 1);
            assert!(
                array
                    .async_retrieve_encoded_chunk(&[0, 0])
                    .await
                    .unwrap()
                    .is_none()
            );
        }

        // Unsupported: End streams, Start falls back to set_payload.
        let hints_unsupported = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Unsupported),
        );
        let store = Arc::new(MockMultipartStore::new(hints_unsupported));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.async_chunk_writer(&[0, 0]).await.unwrap();
        w.write_subchunk(&[0, 0], vec![8u16; 4], &resources)
            .await
            .unwrap();
        w.finish(&resources).await.unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);

        // Prefix(index_size): streams with total < min_part_size and patches offset 0.
        let hints_prefix_fits = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(index_size))
                .with_min_part_size(5 * 1024 * 1024),
        );
        let store = Arc::new(MockMultipartStore::new(hints_prefix_fits));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.async_chunk_writer(&[0, 0]).await.unwrap();
        w.write_subchunk(&[1, 0], vec![9u16; 4], &resources)
            .await
            .unwrap();
        w.finish(&resources).await.unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(store.counters().patch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 0);
        let decoded: Vec<u16> = start_array
            .async_retrieve_chunk(&[0, 0], &resources)
            .await
            .unwrap();
        assert_eq!(decoded[2 * 4], 9);

        // Prefix(index_size - 1): falls back to set_payload.
        let hints_prefix_small = WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Prefix(index_size - 1)),
        );
        let store = Arc::new(MockMultipartStore::new(hints_prefix_small));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let mut w = start_array.async_chunk_writer(&[0, 0]).await.unwrap();
        w.write_subchunk(&[1, 0], vec![12u16; 4], &resources)
            .await
            .unwrap();
        w.finish(&resources).await.unwrap();
        assert_eq!(
            store.counters().set_multipart_calls.load(Ordering::SeqCst),
            0
        );
        assert_eq!(store.counters().set_payload_calls.load(Ordering::SeqCst), 1);

        // Anywhere: mid-stream write error aborts and poisons writer.
        let store = Arc::new(MockMultipartStore::new(hints_anywhere));
        let start_array = build_sharded_array(
            store.clone(),
            vec![4, 4],
            vec![4, 4],
            vec![2, 2],
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        start_array
            .async_store_chunk(&[0, 0], vec![77u16; 16], &resources)
            .await
            .unwrap();
        let mut w = start_array.async_chunk_writer(&[0, 0]).await.unwrap();
        store
            .counters()
            .fail_next_multipart_write
            .store(true, Ordering::SeqCst);
        assert!(
            w.write_subchunk(&[0, 0], vec![1u16; 4], &resources)
                .await
                .is_err()
        );
        assert_eq!(store.counters().abort_calls.load(Ordering::SeqCst), 1);
        assert!(w.finish(&resources).await.is_err());
        let preserved: Vec<u16> = start_array
            .async_retrieve_chunk(&[0, 0], &resources)
            .await
            .unwrap();
        assert_eq!(preserved, vec![77u16; 16]);
    }

    #[tokio::test]
    async fn async_chunk_writer_goes_through_storage_transformers() {
        let dir = tempfile::tempdir().unwrap();
        let sync_store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let store = Arc::new(SyncToAsyncStorageAdapter::new(
            sync_store,
            TokioSpawnBlocking,
        ));
        let mut builder = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::uint16(), 7u16);
        builder
            .array_to_bytes_codec(
                ShardingCodecBuilder::new(
                    vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(2).unwrap()],
                    &data_type::uint16(),
                )
                .build_arc(),
            )
            .storage_transformers(StorageTransformerChain::new(vec![Arc::new(
                MetricsStorageTransformer,
            )]));
        let array = builder.build(store, "/transformed_async").unwrap();

        let before = ASYNC_TRANSFORMER_CREATED_WRITABLE.load(Ordering::SeqCst);
        let resources = Resources::default();
        let mut writer = array.async_chunk_writer(&[0, 0]).await.unwrap();
        writer
            .write_subchunk(&[0, 0], vec![321u16; 4], &resources)
            .await
            .unwrap();
        writer.finish(&resources).await.unwrap();

        assert_eq!(
            ASYNC_TRANSFORMER_CREATED_WRITABLE.load(Ordering::SeqCst),
            before + 1
        );
        let metrics = ASYNC_TRANSFORMER_LAST_METRICS
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .clone();
        assert!(metrics.writes() >= 1);
        assert!(metrics.bytes_written() > 0);
        let decoded: Vec<u16> = array
            .async_retrieve_chunk(&[0, 0], &resources)
            .await
            .unwrap();
        assert_eq!(decoded[0], 321);
        assert_eq!(decoded[2], 7);
    }

    #[tokio::test]
    async fn async_chunk_writer_write_encoded_subchunk() {
        let dir = tempfile::tempdir().unwrap();
        let sync_store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let fs_store = Arc::new(SyncToAsyncStorageAdapter::new(
            sync_store,
            TokioSpawnBlocking,
        ));
        let mem_store = Arc::new(MemoryStore::default());
        let resources = Resources::default();

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let source = build_sharded_array(
                mem_store.clone(),
                vec![4, 6],
                vec![4, 6],
                vec![2, 3],
                location,
                SubchunkWriteOrder::C,
                false,
            );
            let data: Vec<u16> = (1..=24).collect();
            source
                .async_store_chunk(&[0, 0], &data, &resources)
                .await
                .unwrap();

            for use_fs in [false, true] {
                let target_path = format!("/async_enc_{location:?}_{use_fs}");
                let mut builder =
                    ArrayBuilder::new(vec![4, 6], vec![4, 6], data_type::uint16(), 7u16);
                let mut sharding = ShardingCodecBuilder::new(
                    vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(3).unwrap()],
                    &data_type::uint16(),
                );
                sharding
                    .index_location(location)
                    .array_to_bytes_codec(Arc::new(BytesCodec::little()));
                builder.array_to_bytes_codec(sharding.build_arc());

                macro_rules! run_case {
                    ($store:expr) => {{
                        let target = builder.build($store, &target_path).unwrap();
                        let mut writer = target.async_chunk_writer(&[0, 0]).await.unwrap();
                        for idx in [[0, 0], [0, 1], [1, 0], [1, 1]] {
                            let encoded = source
                                .async_retrieve_encoded_subchunk(&idx, &resources)
                                .await
                                .unwrap()
                                .unwrap();
                            writer.write_encoded_subchunk(&idx, &encoded).await.unwrap();
                        }
                        // Duplicate rejected without poisoning writer
                        let dup = source
                            .async_retrieve_encoded_subchunk(&[0, 0], &resources)
                            .await
                            .unwrap()
                            .unwrap();
                        assert!(writer.write_encoded_subchunk(&[0, 0], &dup).await.is_err());
                        writer.finish(&resources).await.unwrap();

                        let got: Vec<u16> = target
                            .async_retrieve_chunk(&[0, 0], &resources)
                            .await
                            .unwrap();
                        assert_eq!(got, data);
                    }};
                }

                if use_fs {
                    run_case!(fs_store.clone());
                } else {
                    run_case!(mem_store.clone());
                }
            }
        }
    }
}

/// Format-private test codec whose [`zarrs_codec::stream::IncrementalEncoder`] does not support
/// pre-encoded Zarr subchunk passthrough.
#[derive(Debug)]
struct FormatPrivateCodec;

#[derive(Debug)]
struct FormatPrivateCodecBound {
    data_type: DataType,
    fill_value: Option<FillValue>,
}

#[derive(Debug)]
struct FormatPrivateIncrementalEncoder;

zarrs_plugin::impl_extension_aliases!(FormatPrivateCodec, v3: "zarrs.test.format_private");

impl CodecTraits for FormatPrivateCodec {
    fn configuration(
        &self,
        _version: zarrs_plugin::ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        Some(Configuration::default())
    }
}

impl UnboundArrayToBytesCodecTraits for FormatPrivateCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        Ok(Arc::new(FormatPrivateCodecBound {
            data_type,
            fill_value,
        }))
    }
}

impl zarrs_codec::ArrayCodecTraits for FormatPrivateCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for FormatPrivateCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::UnboundedSize)
    }

    fn encode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        Ok(CowBytes::new())
    }

    fn decode<'a>(
        &self,
        _bytes: CowBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(ArrayBytes::new_flen(Vec::new()))
    }

    fn create_incremental_encoder(
        self: Arc<Self>,
        _shape: &[NonZeroU64],
        _capabilities: zarrs_codec::stream::StreamCapabilities,
        _options: &CodecOptions,
    ) -> Result<Option<Box<dyn zarrs_codec::stream::IncrementalEncoder>>, CodecError> {
        Ok(Some(Box::new(FormatPrivateIncrementalEncoder)))
    }
}

impl zarrs_codec::stream::IncrementalEncoder for FormatPrivateIncrementalEncoder {
    fn subchunk_shape(&self, _subchunk_indices: &[u64]) -> Result<ChunkShape, CodecError> {
        Ok(vec![NonZeroU64::new(2).unwrap()])
    }

    fn encode_subchunk(
        &self,
        _subchunk_indices: &[u64],
        _bytes: ArrayBytes<'_>,
        _resources: &ComputeResources,
    ) -> Result<Option<zarrs_codec::stream::BytePayload<'static>>, CodecError> {
        Ok(None)
    }

    fn record_subchunk(
        &mut self,
        _subchunk_indices: &[u64],
        _span: Option<(u64, u64)>,
    ) -> Result<(), CodecError> {
        Ok(())
    }

    fn finish(
        self: Box<Self>,
        _resources: &ComputeResources,
    ) -> Result<zarrs_codec::stream::StreamEnd<'static>, CodecError> {
        Ok(zarrs_codec::stream::StreamEnd::erase())
    }
}

#[test]
fn sync_chunk_writer_write_encoded_subchunk_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let fs_store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let resources = Resources::default();
    let options = CodecOptions::default();
    let compute = ComputeResources::default();
    let nz = |v: u64| NonZeroU64::new(v).unwrap();

    for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let mem = Arc::new(MemoryStore::default());
        let source = build_sharded_array(
            mem.clone(),
            vec![4, 6],
            vec![4, 6],
            vec![2, 3],
            location,
            SubchunkWriteOrder::C,
            false,
        );
        let data: Vec<u16> = (1..=24).collect();
        source.store_chunk(&[0, 0], &data, &resources).unwrap();

        let chain = source
            .codecs()
            .with_context(
                data_type::uint16(),
                Some(FillValue::from(7u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        // Mix pre-encoded subchunks from retrieve_encoded_subchunk, encode_subchunk, and normal
        // write_subchunk on both buffered (MemoryStore) and multipart (FilesystemStore) sinks.
        for use_fs in [false, true] {
            let mut builder = ArrayBuilder::new(vec![4, 6], vec![4, 6], data_type::uint16(), 7u16);
            let mut sharding = ShardingCodecBuilder::new(vec![nz(2), nz(3)], &data_type::uint16());
            sharding
                .index_location(location)
                .array_to_bytes_codec(Arc::new(BytesCodec::little()));
            builder.array_to_bytes_codec(sharding.build_arc());

            macro_rules! verify_sink {
                ($store:expr, $path:expr) => {{
                    let target = builder.build($store, $path).unwrap();
                    let mut writer = target.chunk_writer(&[0, 0]).unwrap();

                    // [0, 0]: from retrieve_encoded_subchunk
                    let enc00 = source
                        .retrieve_encoded_subchunk(&[0, 0], &resources)
                        .unwrap()
                        .unwrap();

                    // Validation failures must error cleanly before opening multipart or poisoning
                    // Same byte length (12) but transposed shape [3, 2] instead of [2, 3]
                    let wrong_shape =
                        EncodedSubchunk::new(enc00.bytes().clone(), vec![nz(3), nz(2)]);
                    assert!(
                        writer
                            .write_encoded_subchunk(&[0, 0], &wrong_shape)
                            .is_err()
                    );
                    let wrong_size =
                        EncodedSubchunk::new(Bytes::from_static(&[1, 2]), vec![nz(2), nz(3)]);
                    assert!(writer.write_encoded_subchunk(&[0, 0], &wrong_size).is_err());
                    assert!(writer.write_encoded_subchunk(&[2, 0], &enc00).is_err());
                    assert!(writer.write_encoded_subchunk(&[0], &enc00).is_err());

                    // Valid writes still succeed after validation errors
                    writer.write_encoded_subchunk(&[0, 0], &enc00).unwrap();
                    // Duplicate rejected
                    assert!(writer.write_encoded_subchunk(&[0, 0], &enc00).is_err());

                    // [0, 1]: encoded via ArrayToBytesCodecSubchunkingTraits::encode_subchunk
                    let sub01: Vec<u16> = source.retrieve_subchunk(&[0, 1], &resources).unwrap();
                    let enc01 = chain
                        .encode_subchunk(
                            0,
                            &[nz(4), nz(6)],
                            &ArraySubset::new_with_ranges(&[0..2, 3..6]),
                            ArrayBytes::new_flen(bytemuck::cast_slice::<_, u8>(&sub01).to_vec()),
                            &options,
                            &compute,
                        )
                        .unwrap();
                    writer.write_encoded_subchunk(&[0, 1], &enc01).unwrap();

                    // [1, 0]: written via regular write_subchunk
                    let sub10: Vec<u16> = source.retrieve_subchunk(&[1, 0], &resources).unwrap();
                    writer.write_subchunk(&[1, 0], sub10, &resources).unwrap();

                    // [1, 1]: via retrieve_encoded_subchunk
                    let enc11 = source
                        .retrieve_encoded_subchunk(&[1, 1], &resources)
                        .unwrap()
                        .unwrap();
                    assert_eq!(enc11.shape(), &[nz(2), nz(3)]);
                    writer.write_encoded_subchunk(&[1, 1], &enc11).unwrap();

                    writer.finish(&resources).unwrap();

                    let got: Vec<u16> = target.retrieve_chunk(&[0, 0], &resources).unwrap();
                    assert_eq!(got, data);
                }};
            }

            let path = format!("/sync_enc_{location:?}_{use_fs}");
            if use_fs {
                verify_sink!(fs_store.clone(), &path);
            } else {
                verify_sink!(mem.clone(), &path);
            }
        }
    }

    // Validation error before any valid write must not open a multipart upload
    let mock = Arc::new(MockMultipartStore::new(
        WriteHints::default().with_multipart(
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Anywhere),
        ),
    ));
    let array = build_sharded_array(
        mock.clone(),
        vec![4, 4],
        vec![4, 4],
        vec![2, 2],
        ShardingIndexLocation::End,
        SubchunkWriteOrder::C,
        false,
    );
    let mut writer = array.chunk_writer(&[0, 0]).unwrap();
    let bad = EncodedSubchunk::new(Bytes::from_static(&[0; 8]), vec![nz(3), nz(2)]);
    assert!(writer.write_encoded_subchunk(&[0, 0], &bad).is_err());
    assert_eq!(
        mock.counters().set_multipart_calls.load(Ordering::SeqCst),
        0
    );
    writer.abort().unwrap();

    // Format-private IncrementalEncoder returns CodecError::UnsupportedEncodedSubchunk
    let mut builder = ArrayBuilder::new(vec![4], vec![4], data_type::uint8(), 0u8);
    builder.array_to_bytes_codec(Arc::new(FormatPrivateCodec));
    let private_array = builder
        .build(Arc::new(MemoryStore::default()), "/private")
        .unwrap();
    let mut writer = private_array.chunk_writer(&[0]).unwrap();
    let dummy = EncodedSubchunk::new(Bytes::from_static(&[1, 2]), vec![nz(2)]);
    assert!(matches!(
        writer.write_encoded_subchunk(&[0], &dummy),
        Err(ArrayError::CodecError(
            CodecError::UnsupportedEncodedSubchunk
        ))
    ));
    writer.abort().unwrap();
}
