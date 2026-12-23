#![allow(missing_docs)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
use zarrs::array::codec::array_to_bytes::optional::OptionalCodec;
use zarrs::array::codec::{BytesCodec, CodecChain, PackBitsCodec, ShardingCodecBuilder};
use zarrs::array::{ArrayBuilder, ArraySubset, CodecOptions, FillValue, Resources, data_type};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{
    CowBytes, OffsetBytesIterator, PartialValues, StorageError, StoreKey, StorePrefix,
    SyncMaybePartialValues, SyncReadableStorageTraits, SyncWritableStorageTraits,
};

/// Records partial reads, whose values it returns without the size of the chunk.
struct RecordingStore {
    inner: Arc<MemoryStore>,
    reads: Mutex<Vec<Vec<ByteRange>>>,
    size_queries: AtomicUsize,
}

impl RecordingStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(MemoryStore::new()),
            reads: Mutex::new(Vec::new()),
            size_queries: AtomicUsize::new(0),
        }
    }

    fn clear_reads(&self) {
        self.reads.lock().unwrap().clear();
        self.size_queries.store(0, Ordering::Relaxed);
    }

    /// Take the recorded reads, which must not have requested the size of the chunk.
    fn take_reads(&self) -> Vec<Vec<ByteRange>> {
        assert_eq!(self.size_queries.load(Ordering::Relaxed), 0);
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
        let partial = SyncReadableStorageTraits::get_partial_many(
            self.inner.as_ref(),
            key,
            Box::new(ranges.into_iter()),
        )?;
        Ok(partial.map(|partial| PartialValues::new(partial.values)))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.size_queries.fetch_add(1, Ordering::Relaxed);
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
        let partial = AsyncReadableStorageTraits::get_partial_many(
            self.inner.as_ref(),
            key,
            Box::new(ranges.into_iter()),
        )
        .await?;
        Ok(partial.map(|partial| PartialValues::new(partial.values)))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.size_queries.fetch_add(1, Ordering::Relaxed);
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
#[ignore = "partial decoding with `optional` is not yet supported"] // FIXME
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

    // 1. All-null subset: single request reading only [0..16 + mask_len], zero data I/O.
    store.clear_reads();
    let null_subset = ArraySubset::new_with_ranges(&[0..8, 0..16]);
    let decoded_null: Vec<Option<u32>> = array
        .retrieve_array_subset(&null_subset, &resources)
        .unwrap();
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
    let decoded_sparse: Vec<Option<u32>> = array
        .retrieve_array_subset(&sparse_subset, &resources)
        .unwrap();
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
    let decoded_coords: Vec<Option<u32>> = array
        .retrieve_partial_chunk(&[0, 0], &coords, &resources)
        .unwrap();
    let expected_coords: Vec<Option<u32>> = coords
        .iter()
        .map(|xy| data[(xy[0] * 16 + xy[1]) as usize])
        .collect();
    assert_eq!(decoded_coords, expected_coords);
}

#[cfg(feature = "zstd")]
#[test]
#[ignore = "partial decoding with `optional` is not yet supported"] // FIXME
fn compressed_mask_reads_header_then_mask_and_skips_data_when_null() {
    let store = Arc::new(RecordingStore::new());
    let mask_codecs = Arc::new(CodecChain::new(
        vec![],
        Arc::new(PackBitsCodec::default()),
        vec![Arc::new(ZstdCodec::new(0, false))],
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

    let mut data: Vec<Option<u32>> = vec![None; 256];
    for (i, slot) in data.iter_mut().enumerate().skip(128) {
        *slot = Some(i as u32 + 10);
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

    // All-null subset: 2 reads (16B header + mask_len), zero data I/O.
    store.clear_reads();
    let null_subset = ArraySubset::new_with_ranges(&[0..8, 0..16]);
    let decoded: Vec<Option<u32>> = array
        .retrieve_array_subset(&null_subset, &resources)
        .unwrap();
    assert_eq!(decoded, vec![None; 128]);
    let reads = store.take_reads();
    assert_eq!(reads.len(), 2, "expected header + mask reads: {reads:?}");
    assert!(max_range_end(&reads, total_len) <= data_offset);

    // Valid subset: 3 reads (16B header + mask_len + sparse range).
    store.clear_reads();
    let valid_subset = ArraySubset::new_with_ranges(&[10..11, 2..6]);
    let decoded: Vec<Option<u32>> = array
        .retrieve_array_subset(&valid_subset, &resources)
        .unwrap();
    let expected: Vec<Option<u32>> = (2..6).map(|c| data[10 * 16 + c]).collect();
    assert_eq!(decoded, expected);
    let reads = store.take_reads();
    assert_eq!(
        reads.len(),
        3,
        "expected header + mask + data reads: {reads:?}"
    );
    assert_eq!(total_range_bytes(&reads, total_len), data_offset + 16);
}

#[test]
#[ignore = "partial decoding with `optional` is not yet supported"] // FIXME
fn prepared_partial_decoder_caches_mask_and_skips_data_io_on_null_queries() {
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

    let mut data: Vec<Option<u32>> = vec![None; 256];
    for r in 8..16 {
        for c in 0..16 {
            data[r * 16 + c] = Some((r * 16 + c) as u32);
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

    // Opening the partial decoder reads ONLY header + mask once (0 data bytes).
    store.clear_reads();
    let decoder = array.partial_decoder(&[0, 0], &resources).unwrap();
    assert!(decoder.exists().unwrap());
    // 256-byte mask + 4 cached 64-byte block prefix u64 entries.
    assert_eq!(decoder.size_held(), 256 + (256 / 64) * size_of::<u64>());
    let prep_reads = store.take_reads();
    assert_eq!(prep_reads.len(), 1);
    assert!(max_range_end(&prep_reads, total_len) <= data_offset);

    // Null query issues ZERO storage reads!
    let null_bytes = decoder
        .partial_decode(
            &ArraySubset::new_with_ranges(&[0..4, 0..8]),
            &CodecOptions::default(),
            &resources,
        )
        .unwrap();
    let null_opt = null_bytes.into_optional().unwrap();
    assert!(null_opt.mask().iter().all(|&m| m == 0));
    assert!(store.take_reads().is_empty());

    // Valid query reads ONLY the 4 requested u32 values (16 bytes) without re-reading header/mask!
    let valid_bytes = decoder
        .partial_decode(
            &ArraySubset::new_with_ranges(&[10..11, 0..4]),
            &CodecOptions::default(),
            &resources,
        )
        .unwrap();
    let reads = store.take_reads();
    assert_eq!(reads.len(), 1);
    assert_eq!(total_range_bytes(&reads, total_len), 16);
    let (inner_data, inner_mask) = valid_bytes.into_optional().unwrap().into_parts();
    assert_eq!(inner_mask.as_ref(), &[1, 1, 1, 1]);
    let fixed = inner_data.into_fixed().unwrap();
    let values: &[u32] = bytemuck::cast_slice(&fixed);
    assert_eq!(values, &[160, 161, 162, 163]);
}

/// Data codecs that decode whole inputs do so once, when the partial decoder is opened.
#[cfg(feature = "zstd")]
#[test]
#[ignore = "partial decoding with `optional` is not yet supported"] // FIXME
fn prepared_partial_decoder_retains_compressed_data() {
    let store = Arc::new(RecordingStore::new());
    let codecs = |bytes_to_bytes| {
        Arc::new(CodecChain::new(
            vec![],
            Arc::new(BytesCodec::little()),
            bytes_to_bytes,
        ))
    };
    let array = ArrayBuilder::new(
        vec![32],
        vec![16],
        data_type::uint32().to_optional(),
        FillValue::new_optional_null(),
    )
    .array_to_bytes_codec(Arc::new(OptionalCodec::new(
        Arc::new(CodecChain::new(
            vec![],
            Arc::new(PackBitsCodec::default()),
            vec![],
        )),
        codecs(vec![Arc::new(ZstdCodec::new(5, false))]),
    )))
    .build(store.clone(), "/")
    .unwrap();
    let resources = Resources::default();
    let data: Vec<Option<u32>> = (0..32u32)
        .map(|i| (i < 16 && i % 3 != 0).then_some(i))
        .collect();
    // Store the null chunk [1] rather than omitting it
    array
        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true))
        .store_array_subset(&array.subset_all(), &data, &resources)
        .unwrap();

    let decoder = array.partial_decoder(&[0], &resources).unwrap();
    // The mask and the 10 present elements
    assert_eq!(decoder.size_held(), 16 + 10 * size_of::<u32>());
    store.clear_reads();
    for start in 0..12 {
        let decoded = decoder
            .partial_decode(
                &ArraySubset::new_with_ranges(&[start..start + 4]),
                &CodecOptions::default(),
                &resources,
            )
            .unwrap();
        let expected: Vec<Option<u32>> = data[start as usize..start as usize + 4].to_vec();
        let (values, mask) = decoded.into_optional().unwrap().into_parts();
        let values = values.into_fixed().unwrap();
        let decoded: Vec<Option<u32>> = std::iter::zip(values.as_chunks::<4>().0, mask.iter())
            .map(|(value, &present)| (present != 0).then(|| u32::from_ne_bytes(*value)))
            .collect();
        assert_eq!(decoded, expected);
    }
    assert!(store.take_reads().is_empty());

    // The data of a null chunk is not read
    let decoder = array.partial_decoder(&[1], &resources).unwrap();
    assert_eq!(decoder.size_held(), 16);
    assert_eq!(store.take_reads().len(), 1);
}

#[test]
fn nested_optional_and_sharded_optional_partial_decode() {
    let resources = Resources::default();

    // 1. Nested optional<optional<u32>>: outer null, inner null, and present values.
    let store = Arc::new(RecordingStore::new());
    let array = ArrayBuilder::new(
        vec![8, 8],
        vec![8, 8],
        data_type::uint32().to_optional().to_optional(),
        FillValue::new_optional_null(),
    )
    .build(store.clone(), "/")
    .unwrap();

    let data: Vec<Option<Option<u32>>> = (0..64)
        .map(|i| match i % 4 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(i as u32 * 5)),
        })
        .collect();
    array.store_chunk(&[0, 0], &data, &resources).unwrap();

    let subset = ArraySubset::new_with_ranges(&[2..6, 1..5]);
    let decoded: Vec<Option<Option<u32>>> =
        array.retrieve_array_subset(&subset, &resources).unwrap();
    let mut expected = Vec::new();
    for r in 2..6 {
        for c in 1..5 {
            expected.push(data[r * 8 + c]);
        }
    }
    assert_eq!(decoded, expected);

    // 2. Sharded optional<u32>: partial read straddling subchunks.
    let shard_store = Arc::new(RecordingStore::new());
    let opt_dt = data_type::uint32().to_optional();
    let sharding = ShardingCodecBuilder::new(
        vec![
            std::num::NonZeroU64::new(4).unwrap(),
            std::num::NonZeroU64::new(4).unwrap(),
        ],
        &opt_dt,
    );
    let sharded = ArrayBuilder::new(
        vec![8, 8],
        vec![8, 8],
        opt_dt,
        FillValue::new_optional_null(),
    )
    .array_to_bytes_codec(Arc::new(sharding.build()))
    .build(shard_store.clone(), "/")
    .unwrap();

    let sdata: Vec<Option<u32>> = (0..64)
        .map(|i| if i < 32 { None } else { Some(i as u32 + 1) })
        .collect();
    sharded.store_chunk(&[0, 0], &sdata, &resources).unwrap();

    let sub = ArraySubset::new_with_ranges(&[2..6, 2..6]);
    let decoded: Vec<Option<u32>> = sharded.retrieve_array_subset(&sub, &resources).unwrap();
    let mut expected = Vec::new();
    for r in 2..6 {
        for c in 2..6 {
            expected.push(sdata[r * 8 + c]);
        }
    }
    assert_eq!(decoded, expected);
}

#[cfg(feature = "async")]
#[tokio::test]
#[ignore = "partial decoding with `optional` is not yet supported"] // FIXME
async fn async_optional_partial_decode_skips_data_io_on_null_subset() {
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

    let mut data: Vec<Option<u32>> = vec![None; 256];
    for r in 8..16 {
        for c in 0..16 {
            data[r * 16 + c] = Some((r * 16 + c + 1) as u32);
        }
    }
    let resources = Resources::default();
    array
        .async_store_chunk(&[0, 0], &data, &resources)
        .await
        .unwrap();

    let key = array.chunk_key(&[0, 0]).unwrap();
    let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
        .unwrap()
        .unwrap();
    let total_len = stored.len() as u64;
    let mask_len = u64::from_le_bytes(stored[0..8].try_into().unwrap());
    let data_offset = 16 + mask_len;

    store.clear_reads();
    let decoded_null: Vec<Option<u32>> = array
        .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[0..8, 0..16]), &resources)
        .await
        .unwrap();
    assert_eq!(decoded_null, vec![None; 128]);
    let reads = store.take_reads();
    assert_eq!(reads.len(), 1);
    assert!(max_range_end(&reads, total_len) <= data_offset);

    store.clear_reads();
    let decoded_valid: Vec<Option<u32>> = array
        .async_retrieve_array_subset(&ArraySubset::new_with_ranges(&[10..11, 4..8]), &resources)
        .await
        .unwrap();
    let expected: Vec<Option<u32>> = (4..8).map(|c| data[10 * 16 + c]).collect();
    assert_eq!(decoded_valid, expected);
    let reads = store.take_reads();
    assert_eq!(reads.len(), 2);
    assert_eq!(total_range_bytes(&reads, total_len), data_offset + 16);
}

#[test]
fn corrupt_optional_header_is_rejected_on_partial_decode() {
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
        vec![8, 8],
        vec![8, 8],
        data_type::uint32().to_optional(),
        FillValue::new_optional_null(),
    )
    .array_to_bytes_codec(Arc::new(OptionalCodec::new(mask_codecs, data_codecs)))
    .build(store.clone(), "/")
    .unwrap();

    let data: Vec<Option<u32>> = (0..64).map(|i| Some(i as u32)).collect();
    let resources = Resources::default();
    array.store_chunk(&[0, 0], &data, &resources).unwrap();

    // Corrupt `data_len` in the header so 16 + mask_len + data_len != total_len.
    let key = array.chunk_key(&[0, 0]).unwrap();
    let mut raw = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
        .unwrap()
        .unwrap()
        .to_vec();
    raw[8..16].copy_from_slice(&999_999u64.to_le_bytes());
    SyncWritableStorageTraits::set(store.inner.as_ref(), &key, raw.into()).unwrap();

    let err = array.retrieve_array_subset::<Vec<Option<u32>>>(
        &ArraySubset::new_with_ranges(&[0..2, 0..2]),
        &resources,
    );
    assert!(err.is_err());
}
