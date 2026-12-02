#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
use zarrs::array::codec::array_to_bytes::sharding::{
    ShardingCodecBuilder, ShardingCodecOptions, ShardingIndexLocation, SubchunkWriteOrder,
};
use zarrs::array::{
    ArrayBuilder, ArrayBytes, CodecOptions, ElementOrder, IntoArrayBytes, Resources, data_type,
};
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::store::MemoryStore;
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use zarrs::storage::{
    CowBytes, StorageError, StoreKey, SyncMaybeBytesIterator, SyncReadableStorageTraits,
    SyncWritableStorageTraits, WritePayload,
};
use zarrs_codec::{ArrayToBytesCodecTraits, CodecSpecificOptions};
#[cfg(feature = "zstd")]
use zarrs_filesystem::FilesystemStore;

#[derive(Clone, Debug)]
struct RecordedWrite {
    #[allow(dead_code)]
    key: StoreKey,
    part_count: usize,
    is_vectored: bool,
    #[allow(dead_code)]
    total_bytes: usize,
}

struct RecordingStore {
    inner: Arc<MemoryStore>,
    writes: Mutex<Vec<RecordedWrite>>,
}

impl RecordingStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(MemoryStore::new()),
            writes: Mutex::new(Vec::new()),
        }
    }

    fn take_writes(&self) -> Vec<RecordedWrite> {
        std::mem::take(&mut *self.writes.lock().unwrap())
    }

    fn record(&self, key: &StoreKey, payload: &WritePayload<'_>) {
        let (is_vectored, part_count) = match payload {
            WritePayload::Single(_) => (false, 1),
            WritePayload::Vectored(parts) => (true, parts.len()),
        };
        self.writes.lock().unwrap().push(RecordedWrite {
            key: key.clone(),
            part_count,
            is_vectored,
            total_bytes: payload.len(),
        });
    }
}

impl SyncReadableStorageTraits for RecordingStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        SyncReadableStorageTraits::get_partial_many(self.inner.as_ref(), key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(self.inner.as_ref(), key)
    }

    fn supports_get_partial(&self) -> bool {
        SyncReadableStorageTraits::supports_get_partial(self.inner.as_ref())
    }
}

impl SyncWritableStorageTraits for RecordingStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let payload = WritePayload::Single(value);
        self.record(key, &payload);
        SyncWritableStorageTraits::set_payload(self.inner.as_ref(), key, payload)
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.record(key, &value);
        SyncWritableStorageTraits::set_payload(self.inner.as_ref(), key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: zarrs::storage::OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(self.inner.as_ref(), key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(self.inner.as_ref(), key)
    }

    fn erase_prefix(&self, prefix: &zarrs::storage::StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(self.inner.as_ref(), prefix)
    }

    fn supports_set_partial(&self) -> bool {
        SyncWritableStorageTraits::supports_set_partial(self.inner.as_ref())
    }

    fn flush(&self) -> Result<(), StorageError> {
        SyncWritableStorageTraits::flush(self.inner.as_ref())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for RecordingStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        AsyncReadableStorageTraits::get_partial_many(self.inner.as_ref(), key, byte_ranges).await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        AsyncReadableStorageTraits::size_key(self.inner.as_ref(), key).await
    }

    fn supports_get_partial(&self) -> bool {
        AsyncReadableStorageTraits::supports_get_partial(self.inner.as_ref())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for RecordingStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let payload = WritePayload::Single(value);
        self.record(key, &payload);
        AsyncWritableStorageTraits::set_payload(self.inner.as_ref(), key, payload).await
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        self.record(key, &value);
        AsyncWritableStorageTraits::set_payload(self.inner.as_ref(), key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: zarrs::storage::OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::set_partial_many(self.inner.as_ref(), key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase(self.inner.as_ref(), key).await
    }

    async fn erase_prefix(&self, prefix: &zarrs::storage::StorePrefix) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::erase_prefix(self.inner.as_ref(), prefix).await
    }

    fn supports_set_partial(&self) -> bool {
        AsyncWritableStorageTraits::supports_set_partial(self.inner.as_ref())
    }

    async fn flush(&self) -> Result<(), StorageError> {
        AsyncWritableStorageTraits::flush(self.inner.as_ref()).await
    }
}

fn sharded_options(order: SubchunkWriteOrder) -> CodecSpecificOptions {
    CodecSpecificOptions::default()
        .with_option(ShardingCodecOptions::default().with_subchunk_write_order(order))
}

fn nz(shape: &[u64]) -> Vec<NonZeroU64> {
    shape.iter().map(|&v| NonZeroU64::new(v).unwrap()).collect()
}

#[test]
fn fixed_size_deterministic_orders_emit_vectored_and_match_encode() {
    let deterministic_orders = [
        SubchunkWriteOrder::C,
        SubchunkWriteOrder::Lexicographic,
        SubchunkWriteOrder::Colexicographic,
        SubchunkWriteOrder::Morton,
    ];
    let index_locations = [ShardingIndexLocation::Start, ShardingIndexLocation::End];
    let shard_shape = nz(&[8, 8]);
    let data: Vec<u32> = (0u32..64).map(|i| if i < 16 { 0 } else { i + 1 }).collect();

    for index_location in index_locations {
        for order in deterministic_orders {
            let store = Arc::new(RecordingStore::new());
            let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
            sharding.index_location(index_location);

            let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
                .array_to_bytes_codec(Arc::new(sharding.build()))
                .codec_specific_options(sharded_options(order))
                .build(store.clone(), "/")
                .unwrap();

            array
                .store_chunk(&[0, 0], &data, &Resources::default())
                .unwrap();

            let writes = store.take_writes();
            assert_eq!(writes.len(), 1);
            assert!(
                writes[0].is_vectored,
                "expected vectored write for {index_location:?} / {order:?}"
            );
            assert_eq!(writes[0].part_count, 5);

            // Stored bytes must be byte-for-byte identical to `CodecChainBound::encode`.
            let key = array.chunk_key(&[0, 0]).unwrap();
            let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
                .unwrap()
                .unwrap();
            let expected = array
                .codecs_bound()
                .encode(
                    ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
                    &shard_shape,
                    &CodecOptions::default(),
                    Resources::default().compute(),
                )
                .unwrap();
            assert_eq!(
                stored.as_ref(),
                expected.as_ref(),
                "byte mismatch for {index_location:?} / {order:?}"
            );

            // Round-trip decode matches.
            let decoded: Vec<u32> = array
                .retrieve_chunk(&[0, 0], &Resources::default())
                .unwrap();
            assert_eq!(decoded, data);
        }
    }
}

#[test]
fn fixed_size_unordered_uses_single_bounded_payload() {
    let store = Arc::new(RecordingStore::new());
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());

    let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Unordered))
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=64).collect();
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();

    let writes = store.take_writes();
    assert_eq!(writes.len(), 1);
    assert!(!writes[0].is_vectored);
    assert_eq!(writes[0].part_count, 1);

    let decoded: Vec<u32> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    assert_eq!(decoded, data);
}

#[test]
fn all_fill_shard_erases_without_set_payload() {
    let store = Arc::new(RecordingStore::new());
    let sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());

    let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(store.clone(), "/")
        .unwrap();

    let fill_data = vec![0u32; 64];
    array
        .store_chunk(&[0, 0], &fill_data, &Resources::default())
        .unwrap();

    assert!(store.take_writes().is_empty());
    let key = array.chunk_key(&[0, 0]).unwrap();
    assert!(
        SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
            .unwrap()
            .is_none()
    );
}

#[test]
fn unbounded_string_emits_vectored_across_all_orders() {
    let index_locations = [ShardingIndexLocation::Start, ShardingIndexLocation::End];
    let shard_shape = nz(&[4, 4]);
    let data: Vec<String> = (0..16)
        .map(|i| {
            if i < 4 {
                String::new()
            } else {
                format!("elem-{i}")
            }
        })
        .collect();

    for index_location in index_locations {
        // Default Unordered emits vectored for UnboundedSize codecs (vlen string).
        let store = Arc::new(RecordingStore::new());
        let mut sharding = ShardingCodecBuilder::new(nz(&[2, 2]), &data_type::string());
        sharding.index_location(index_location);

        let array = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::string(), "")
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .build(store.clone(), "/")
            .unwrap();

        array
            .store_chunk(&[0, 0], &data, &Resources::default())
            .unwrap();

        let writes = store.take_writes();
        assert_eq!(writes.len(), 1);
        assert!(writes[0].is_vectored);
        // Row 0 is all "", row 1 has "elem-4..7", so all 4 subchunks have non-empty strings -> 4 + 1 = 5 parts.
        assert_eq!(writes[0].part_count, 5);

        let decoded: Vec<String> = array
            .retrieve_chunk(&[0, 0], &Resources::default())
            .unwrap();
        assert_eq!(decoded, data);

        // Deterministic orders match `CodecChainBound::encode` byte-for-byte.
        for order in [
            SubchunkWriteOrder::Lexicographic,
            SubchunkWriteOrder::Colexicographic,
            SubchunkWriteOrder::Morton,
        ] {
            let store = Arc::new(RecordingStore::new());
            let mut sharding = ShardingCodecBuilder::new(nz(&[2, 2]), &data_type::string());
            sharding.index_location(index_location);

            let array = ArrayBuilder::new(vec![4, 4], vec![4, 4], data_type::string(), "")
                .array_to_bytes_codec(Arc::new(sharding.build()))
                .codec_specific_options(sharded_options(order))
                .build(store.clone(), "/")
                .unwrap();

            array
                .store_chunk(&[0, 0], &data, &Resources::default())
                .unwrap();

            let writes = store.take_writes();
            assert_eq!(writes.len(), 1);
            assert!(writes[0].is_vectored);
            assert_eq!(writes[0].part_count, 5);

            let key = array.chunk_key(&[0, 0]).unwrap();
            let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
                .unwrap()
                .unwrap();
            let expected = array
                .codecs_bound()
                .encode(
                    data.as_slice()
                        .into_array_bytes(&data_type::string(), ElementOrder::C)
                        .unwrap(),
                    &shard_shape,
                    &CodecOptions::default(),
                    Resources::default().compute(),
                )
                .unwrap();
            assert_eq!(stored.as_ref(), expected.as_ref());
        }
    }
}

#[cfg(feature = "zstd")]
#[test]
fn bounded_zstd_emits_vectored_for_deterministic_orders_and_single_for_unordered() {
    let orders = [
        SubchunkWriteOrder::Lexicographic,
        SubchunkWriteOrder::Colexicographic,
        SubchunkWriteOrder::Morton,
    ];
    let index_locations = [ShardingIndexLocation::Start, ShardingIndexLocation::End];
    let shard_shape = nz(&[8, 8]);

    // Leave the top-left 4x4 subchunk entirely fill (0) so only 3 subchunks are non-empty.
    let mut data = vec![0u32; 64];
    for r in 0..8 {
        for c in 0..8 {
            if r >= 4 || c >= 4 {
                data[r * 8 + c] = (r * 8 + c + 1) as u32;
            }
        }
    }

    for index_location in index_locations {
        for order in orders {
            let store = Arc::new(RecordingStore::new());
            let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
            sharding
                .index_location(index_location)
                .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

            let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
                .array_to_bytes_codec(Arc::new(sharding.build()))
                .codec_specific_options(sharded_options(order))
                .build(store.clone(), "/")
                .unwrap();

            array
                .store_chunk(&[0, 0], &data, &Resources::default())
                .unwrap();

            let writes = store.take_writes();
            assert_eq!(writes.len(), 1);
            assert!(writes[0].is_vectored);
            // 3 non-empty subchunks + 1 shard index = 4 parts.
            assert_eq!(writes[0].part_count, 4);

            let key = array.chunk_key(&[0, 0]).unwrap();
            let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
                .unwrap()
                .unwrap();
            let expected = array
                .codecs_bound()
                .encode(
                    ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
                    &shard_shape,
                    &CodecOptions::default(),
                    Resources::default().compute(),
                )
                .unwrap();
            assert_eq!(stored.as_ref(), expected.as_ref());

            let decoded: Vec<u32> = array
                .retrieve_chunk(&[0, 0], &Resources::default())
                .unwrap();
            assert_eq!(decoded, data);
        }

        // Default Unordered on BoundedSize Zstd retains single preallocated bounded buffer.
        let store = Arc::new(RecordingStore::new());
        let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
        sharding
            .index_location(index_location)
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

        let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .build(store.clone(), "/")
            .unwrap();

        array
            .store_chunk(&[0, 0], &data, &Resources::default())
            .unwrap();

        let writes = store.take_writes();
        assert_eq!(writes.len(), 1);
        assert!(!writes[0].is_vectored);
        assert_eq!(writes[0].part_count, 1);

        let decoded: Vec<u32> = array
            .retrieve_chunk(&[0, 0], &Resources::default())
            .unwrap();
        assert_eq!(decoded, data);
    }
}

#[cfg(feature = "zstd")]
#[test]
fn outer_bytes_to_bytes_collapses_to_single_payload() {
    let store = Arc::new(RecordingStore::new());
    let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    sharding.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

    let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))])
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=64).collect();
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();

    let writes = store.take_writes();
    assert_eq!(writes.len(), 1);
    assert!(!writes[0].is_vectored);
    assert_eq!(writes[0].part_count, 1);

    let decoded: Vec<u32> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    assert_eq!(decoded, data);
}

#[cfg(feature = "zstd")]
#[test]
fn nested_sharding_flattens_vectored_parts() {
    let store = Arc::new(RecordingStore::new());
    let mut inner = ShardingCodecBuilder::new(nz(&[2, 2]), &data_type::uint32());
    inner.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

    let mut outer = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    outer.array_to_bytes_codec(Arc::new(inner.build()));

    let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(outer.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=64).collect();
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();

    let writes = store.take_writes();
    assert_eq!(writes.len(), 1);
    assert!(writes[0].is_vectored);
    // 4 outer subchunks * (4 inner subchunks + 1 inner index) + 1 outer index = 21 parts.
    assert_eq!(writes[0].part_count, 21);

    let shard_shape = nz(&[8, 8]);
    let key = array.chunk_key(&[0, 0]).unwrap();
    let stored = SyncReadableStorageTraits::get(store.inner.as_ref(), &key)
        .unwrap()
        .unwrap();
    let expected = array
        .codecs_bound()
        .encode(
            ArrayBytes::from(bytemuck::cast_slice::<u32, u8>(&data)),
            &shard_shape,
            &CodecOptions::default(),
            Resources::default().compute(),
        )
        .unwrap();
    assert_eq!(stored.as_ref(), expected.as_ref());

    let decoded: Vec<u32> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    assert_eq!(decoded, data);
}

#[cfg(all(feature = "async", feature = "zstd"))]
#[tokio::test]
async fn async_store_chunk_emits_vectored_payload() {
    let store = Arc::new(RecordingStore::new());
    let mut sharding = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    sharding.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

    let array = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(sharding.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(store.clone(), "/")
        .unwrap();

    let data: Vec<u32> = (1u32..=64).collect();
    array
        .async_store_chunk(&[0, 0], &data, &Resources::default())
        .await
        .unwrap();

    let writes = store.take_writes();
    assert_eq!(writes.len(), 1);
    assert!(writes[0].is_vectored);
    assert_eq!(writes[0].part_count, 5);

    let decoded: Vec<u32> = array
        .async_retrieve_chunk(&[0, 0], &Resources::default())
        .await
        .unwrap();
    assert_eq!(decoded, data);
}

#[cfg(feature = "zstd")]
#[test]
fn filesystem_store_vectored_shard_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());

    let mut inner = ShardingCodecBuilder::new(nz(&[4, 4]), &data_type::uint32());
    inner.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);

    let mut outer = ShardingCodecBuilder::new(nz(&[8, 8]), &data_type::uint32());
    outer.array_to_bytes_codec(Arc::new(inner.build()));

    let array = ArrayBuilder::new(vec![32, 32], vec![32, 32], data_type::uint32(), 0u32)
        .array_to_bytes_codec(Arc::new(outer.build()))
        .codec_specific_options(sharded_options(SubchunkWriteOrder::Lexicographic))
        .build(store, "/")
        .unwrap();

    // 16 outer subchunks * 4 inner subchunks + indices = 81 parts (> 64 write_vectored batch size).
    let data: Vec<u32> = (1u32..=(32 * 32)).collect();
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();

    let decoded: Vec<u32> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    assert_eq!(decoded, data);
}
