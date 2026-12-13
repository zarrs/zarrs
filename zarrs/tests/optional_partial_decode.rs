#![allow(missing_docs)]

use std::sync::{Arc, Mutex};

use zarrs::array::codec::array_to_bytes::optional::OptionalCodec;
use zarrs::array::codec::{BytesCodec, CodecChain, PackBitsCodec};
use zarrs::array::{ArrayBuilder, ArraySubset, FillValue, Resources, data_type};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{
    CowBytes, OffsetBytesIterator, StorageError, StoreKey, StorePrefix, SyncMaybePartialValues,
    SyncReadableStorageTraits, SyncWritableStorageTraits,
};

struct RecordingStore {
    inner: Arc<MemoryStore>,
    reads: Mutex<Vec<Vec<ByteRange>>>,
}

impl RecordingStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(MemoryStore::new()),
            reads: Mutex::new(Vec::new()),
        }
    }

    fn clear_reads(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn take_reads(&self) -> Vec<Vec<ByteRange>> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }

    fn record_ranges(&self, ranges: &[ByteRange]) {
        self.reads.lock().unwrap().push(ranges.to_vec());
    }
}

impl SyncReadableStorageTraits for RecordingStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        self.record_ranges(&ranges);
        SyncReadableStorageTraits::get_partial_many(
            self.inner.as_ref(),
            key,
            Box::new(ranges.into_iter()),
        )
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(self.inner.as_ref(), key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl SyncWritableStorageTraits for RecordingStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set(self.inner.as_ref(), key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(self.inner.as_ref(), key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(self.inner.as_ref(), key)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(self.inner.as_ref(), prefix)
    }

    fn flush(&self) -> Result<(), StorageError> {
        SyncWritableStorageTraits::flush(self.inner.as_ref())
    }

    fn supports_set_partial(&self) -> bool {
        SyncWritableStorageTraits::supports_set_partial(self.inner.as_ref())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for RecordingStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        self.record_ranges(&ranges);
        AsyncReadableStorageTraits::get_partial_many(
            self.inner.as_ref(),
            key,
            Box::new(ranges.into_iter()),
        )
        .await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        AsyncReadableStorageTraits::size_key(self.inner.as_ref(), key).await
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for RecordingStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::set(self.inner.as_ref(), key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::set_partial_many(self.inner.as_ref(), key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase(self.inner.as_ref(), key).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase_prefix(self.inner.as_ref(), prefix).await
    }

    async fn flush(&self) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::flush(self.inner.as_ref()).await
    }

    fn supports_set_partial(&self) -> bool {
        AsyncWritableStorageTraits::supports_set_partial(self.inner.as_ref())
    }
}

fn total_range_bytes(reads: &[Vec<ByteRange>], total_len: u64) -> u64 {
    reads
        .iter()
        .flatten()
        .map(|r| {
            let checked = r.checked_range(total_len).unwrap();
            checked.end - checked.start
        })
        .sum()
}

fn max_range_end(reads: &[Vec<ByteRange>], total_len: u64) -> u64 {
    reads
        .iter()
        .flatten()
        .map(|r| r.checked_range(total_len).unwrap().end)
        .max()
        .unwrap_or(0)
}

#[test]
fn all_null_subset_skips_data_io_and_sparse_subset_reads_only_needed_bytes() {
    let store = Arc::new(RecordingStore::new());
    let mask_codecs = Arc::new(CodecChain::new(
        vec![],
        Arc::new(PackBitsCodec::default()),
        vec![],
    ));
    let data_codecs = Arc::new(CodecChain::new(
        vec![],
        Arc::new(BytesCodec::little()),
        vec![],
    ));
    let array = ArrayBuilder::new(
        vec![16, 16],
        vec![16, 16],
        data_type::uint32().to_optional(),
        FillValue::new_optional_null(),
    )
    .array_to_bytes_codec(Arc::new(OptionalCodec::new(mask_codecs, data_codecs)))
    .build(store.clone(), "/")
    .unwrap();

    // Rows 0..8 are entirely null; rows 8..16 have alternating present/null values.
    let mut data: Vec<Option<u32>> = vec![None; 256];
    for r in 8..16 {
        for c in 0..16 {
            if (r + c) % 2 == 0 {
                data[r * 16 + c] = Some((r * 16 + c + 1) as u32);
            }
        }
    }
    let resources = Resources::default();
    array.store_chunk(&[0, 0], &data, &resources).unwrap();

    let key = array.chunk_key(&[0, 0]).unwrap();
    let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
        .unwrap()
        .unwrap();
    let total_len = stored.len() as u64;
    let mask_len = u64::from_le_bytes(stored[0..8].try_into().unwrap());
    let data_offset = 16 + mask_len;

    let planned = |indexer: &dyn zarrs_chunk_grid::Indexer| -> Vec<Option<u32>> {
        use zarrs::array::ElementOwned;
        use zarrs_codec::ArrayToBytesCodecTraits;
        use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
        let task = array
            .codecs_bound()
            .plan_decode(
                ByteSource::external(),
                &[std::num::NonZeroU64::new(16).unwrap(); 2],
                DecodeRequest {
                    indexer: PlanIndexer::Borrowed(indexer),
                    target: TaskTarget::Value,
                },
                array.codec_options(),
            )
            .unwrap();
        let TaskValue::Array(bytes) = zarrs::array::codec::driver::drive(
            task,
            &(store.clone(), key.clone()),
            array.codec_options(),
            &resources,
        )
        .unwrap() else {
            panic!("expected decoded array")
        };
        Option::<u32>::from_array_bytes(&data_type::uint32().to_optional(), bytes).unwrap()
    };
    // 1. All-null subset: single request reading only [0..16 + mask_len], zero data I/O.
    store.clear_reads();
    let null_subset = ArraySubset::new_with_ranges(&[0..8, 0..16]);
    let decoded_null: Vec<Option<u32>> = planned(&null_subset);
    assert_eq!(decoded_null, vec![None; 128]);
    let reads = store.take_reads();
    assert_eq!(reads.len(), 1, "expected 1 header+mask read, got {reads:?}");
    assert!(
        max_range_end(&reads, total_len) <= data_offset,
        "all-null subset read past mask into data section: {reads:?}"
    );

    // 2. Partial valid subset: reads header+mask plus ONLY the sparse bytes for the requested rows.
    store.clear_reads();
    let sparse_subset = ArraySubset::new_with_ranges(&[12..14, 4..8]);
    let decoded_sparse: Vec<Option<u32>> = planned(&sparse_subset);
    let mut expected_sparse = Vec::new();
    for r in 12..14 {
        for c in 4..8 {
            expected_sparse.push(data[r * 16 + c]);
        }
    }
    assert_eq!(decoded_sparse, expected_sparse);
    let reads = store.take_reads();
    assert_eq!(
        reads.len(),
        2,
        "expected header+mask + data reads: {reads:?}"
    );
    // 4 valid elements in 2x4 subset * 4 bytes = 16 bytes of data (vs 256 bytes total data).
    let bytes_read = total_range_bytes(&reads, total_len);
    assert_eq!(bytes_read, data_offset + 16);

    // 3. Generic out-of-order + duplicate coordinate indexer mixing null and present elements.
    let coords: Vec<Vec<u64>> = vec![
        vec![15, 15],
        vec![0, 0],
        vec![15, 15],
        vec![8, 2],
        vec![8, 3],
        vec![12, 6],
        vec![8, 2],
    ];
    let decoded_coords: Vec<Option<u32>> = planned(&coords);
    let expected_coords: Vec<Option<u32>> = coords
        .iter()
        .map(|xy| data[(xy[0] * 16 + xy[1]) as usize])
        .collect();
    assert_eq!(decoded_coords, expected_coords);
}

#[test]
fn whole_subchunks_share_a_storage_request() {
    use zarrs_codec::ArrayToBytesCodecTraits;
    use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
    let store = Arc::new(RecordingStore::new());
    let data_type = data_type::uint8();
    let codec = zarrs::array::codec::ShardingCodecBuilder::new(
        vec![std::num::NonZeroU64::new(2).unwrap()],
        &data_type,
    )
    .build_arc();
    let array = ArrayBuilder::new([8], [8], data_type, 0u8)
        .array_to_bytes_codec(codec)
        .bytes_to_bytes_codecs(vec![])
        .build(store.clone(), "/")
        .unwrap();
    let resources = Resources::default().with_compute_target(1);
    array
        .store_chunk(&[0], &[1u8, 2, 3, 4, 5, 6, 7, 8], &resources)
        .unwrap();
    store.clear_reads();
    let task = array
        .codecs_bound()
        .plan_decode(
            ByteSource::external(),
            &[std::num::NonZeroU64::new(8).unwrap()],
            DecodeRequest {
                indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[2..8])),
                target: TaskTarget::Value,
            },
            array.codec_options(),
        )
        .unwrap();
    let TaskValue::Array(bytes) = zarrs::array::codec::driver::drive(
        task,
        &(store.clone(), array.chunk_key(&[0]).unwrap()),
        array.codec_options(),
        &resources,
    )
    .unwrap() else {
        panic!("expected decoded values")
    };
    assert_eq!(bytes.into_fixed().unwrap().as_ref(), &[3, 4, 5, 6, 7, 8]);
    let reads = store.take_reads();
    assert_eq!(reads.iter().map(Vec::len).collect::<Vec<_>>(), [1, 3]);
}
