#![allow(missing_docs)]

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use unsafe_cell_slice::UnsafeCellSlice;
#[cfg(feature = "zstd")]
use zarrs::array::codec::ZstdCodec;
use zarrs::array::codec::array_to_bytes::sharding::{ShardingCodecBuilder, ShardingIndexLocation};
#[cfg(feature = "transpose")]
use zarrs::array::codec::{TransposeCodec, TransposeOrder};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset, ElementOrder,
    Resources, Tensor, data_type,
};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError};
#[cfg(feature = "async")]
use zarrs::storage::{
    AsyncBytesIterator, AsyncMaybeBytesIterator, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits,
};
use zarrs::storage::{
    Bytes, CowBytes, ObjectVersion, OffsetBytesIterator, PartialReadMeta, PartialReadOptions,
    ReadHints, StorageError, StoreKey, StorePrefix, SyncBytesIterator, SyncMaybeBytesIterator,
    SyncReadableStorageTraits, SyncWritableStorageTraits,
};

#[derive(Clone)]
enum MutationHook {
    None,
    /// After the initial read of the target key, overwrite it with `new_bytes` and bump version.
    OverwriteAfterInitial {
        key: StoreKey,
        new_bytes: Bytes,
        triggered: Arc<AtomicUsize>,
    },
    /// After the initial read of the target key, erase it. When `return_none_on_missing_if_match`
    /// is true, subsequent conditional reads return `Ok(None)` (404 semantics); otherwise they
    /// return `Err(StorageError::PreconditionFailed)`.
    EraseAfterInitial {
        key: StoreKey,
        return_none_on_missing_if_match: bool,
        triggered: Arc<AtomicUsize>,
    },
}

#[derive(Default, Clone, Debug)]
struct CallStats {
    get_calls: usize,
    partial_calls: usize,
    partial_meta_calls: usize,
    if_match_calls: usize,
    ranges: Vec<Vec<ByteRange>>,
}

struct MockRangedStore {
    data: Mutex<HashMap<StoreKey, (Bytes, u64)>>,
    hints: ReadHints,
    clamp_ranges: bool,
    hook: Mutex<MutationHook>,
    stats: Mutex<CallStats>,
}

impl MockRangedStore {
    fn new(hints: ReadHints, clamp_ranges: bool) -> Self {
        Self {
            data: Mutex::new(HashMap::new()),
            hints,
            clamp_ranges,
            hook: Mutex::new(MutationHook::None),
            stats: Mutex::new(CallStats::default()),
        }
    }

    fn stats(&self) -> CallStats {
        self.stats.lock().unwrap().clone()
    }

    fn clear_stats(&self) {
        *self.stats.lock().unwrap() = CallStats::default();
    }

    fn set_hook(&self, hook: MutationHook) {
        *self.hook.lock().unwrap() = hook;
    }

    fn put_raw(&self, key: StoreKey, bytes: Bytes) {
        let mut map = self.data.lock().unwrap();
        let next_ver = map.get(&key).map_or(1, |(_, v)| v + 1);
        map.insert(key, (bytes, next_ver));
    }

    fn get_raw(&self, key: &StoreKey) -> Option<Bytes> {
        self.data.lock().unwrap().get(key).map(|(b, _)| b.clone())
    }

    fn extract_range(&self, buf: &Bytes, range: ByteRange) -> Result<Bytes, StorageError> {
        let len = buf.len() as u64;
        match range {
            ByteRange::FromStart(offset, None) => {
                if offset > len {
                    return Err(InvalidByteRangeError::new(range, len).into());
                }
                Ok(buf.slice(offset as usize..))
            }
            ByteRange::FromStart(offset, Some(req_len)) => {
                let end = offset.saturating_add(req_len);
                if self.clamp_ranges && offset == 0 && end > len {
                    return Ok(buf.clone());
                }
                if end > len {
                    return Err(InvalidByteRangeError::new(range, len).into());
                }
                Ok(buf.slice(offset as usize..end as usize))
            }
            ByteRange::Suffix(req_len) => {
                if req_len > len {
                    if self.clamp_ranges {
                        return Ok(buf.clone());
                    }
                    return Err(InvalidByteRangeError::new(range, len).into());
                }
                Ok(buf.slice((len - req_len) as usize..))
            }
        }
    }

    fn maybe_trigger_hook_after_initial(&self, key: &StoreKey) {
        let hook = self.hook.lock().unwrap().clone();
        match hook {
            MutationHook::None => {}
            MutationHook::OverwriteAfterInitial {
                key: target,
                new_bytes,
                triggered,
            } if &target == key => {
                if triggered.fetch_add(1, Ordering::SeqCst) == 0 {
                    self.put_raw(target, new_bytes);
                }
            }
            MutationHook::EraseAfterInitial {
                key: target,
                triggered,
                ..
            } if &target == key => {
                if triggered.fetch_add(1, Ordering::SeqCst) == 0 {
                    self.data.lock().unwrap().remove(&target);
                }
            }
            MutationHook::OverwriteAfterInitial { .. } | MutationHook::EraseAfterInitial { .. } => {
            }
        }
    }

    fn read_partial_impl(
        &self,
        key: &StoreKey,
        ranges: Vec<ByteRange>,
        options: &PartialReadOptions<'_>,
        with_meta: bool,
    ) -> Result<Option<(Vec<Bytes>, PartialReadMeta)>, StorageError> {
        {
            let mut st = self.stats.lock().unwrap();
            if with_meta {
                st.partial_meta_calls += 1;
            } else {
                st.partial_calls += 1;
            }
            if options.if_match.is_some() {
                st.if_match_calls += 1;
            }
            st.ranges.push(ranges.clone());
        }

        if options.if_match.is_some() && !self.hints.supports_conditional_read {
            return Err(StorageError::Unsupported(
                "conditional reads disabled in mock".to_string(),
            ));
        }

        let entry = self.data.lock().unwrap().get(key).cloned();
        let Some((buf, ver)) = entry else {
            if options.if_match.is_some() {
                let return_none = matches!(
                    &*self.hook.lock().unwrap(),
                    MutationHook::EraseAfterInitial {
                        return_none_on_missing_if_match: true,
                        ..
                    }
                );
                if return_none {
                    return Ok(None);
                }
                return Err(StorageError::PreconditionFailed(key.clone()));
            }
            return Ok(None);
        };

        let ver_token = ObjectVersion::new(format!("v{ver}"));
        if let Some(expected) = options.if_match
            && expected != &ver_token
        {
            return Err(StorageError::PreconditionFailed(key.clone()));
        }

        let mut slices = Vec::with_capacity(ranges.len());
        for range in ranges {
            slices.push(self.extract_range(&buf, range)?);
        }

        let meta = PartialReadMeta::default()
            .with_total_size(
                self.hints
                    .reports_size_on_partial_read
                    .then_some(buf.len() as u64),
            )
            .with_version(self.hints.supports_conditional_read.then_some(ver_token));

        if options.if_match.is_none() {
            self.maybe_trigger_hook_after_initial(key);
        }

        Ok(Some((slices, meta)))
    }
}

impl SyncReadableStorageTraits for MockRangedStore {
    fn get(&self, key: &StoreKey) -> Result<Option<Bytes>, StorageError> {
        self.stats.lock().unwrap().get_calls += 1;
        Ok(self.get_raw(key))
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let res = self.read_partial_impl(key, ranges, &PartialReadOptions::default(), false)?;
        Ok(res.map(|(slices, _)| Box::new(slices.into_iter().map(Ok)) as SyncBytesIterator<'a>))
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let res = self.read_partial_impl(key, ranges, options, true)?;
        Ok(res.map(|(slices, meta)| {
            (
                Box::new(slices.into_iter().map(Ok)) as SyncBytesIterator<'a>,
                meta,
            )
        }))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(self
            .data
            .lock()
            .unwrap()
            .get(key)
            .map(|(b, _)| b.len() as u64))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        self.hints
    }
}

impl SyncWritableStorageTraits for MockRangedStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.put_raw(key.clone(), Bytes::copy_from_slice(&value));
        Ok(())
    }

    fn set_partial_many<'a>(
        &'a self,
        _key: &StoreKey,
        _offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        Err(StorageError::Unsupported(
            "set_partial_many not supported in mock".to_string(),
        ))
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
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

    fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for MockRangedStore {
    async fn get(&self, key: &StoreKey) -> Result<Option<Bytes>, StorageError> {
        self.stats.lock().unwrap().get_calls += 1;
        Ok(self.get_raw(key))
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let res = self.read_partial_impl(key, ranges, &PartialReadOptions::default(), false)?;
        Ok(res.map(|(slices, _)| {
            Box::pin(futures::stream::iter(slices.into_iter().map(Ok))) as AsyncBytesIterator<'a>
        }))
    }

    async fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let res = self.read_partial_impl(key, ranges, options, true)?;
        Ok(res.map(|(slices, meta)| {
            (
                Box::pin(futures::stream::iter(slices.into_iter().map(Ok)))
                    as AsyncBytesIterator<'a>,
                meta,
            )
        }))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(self
            .data
            .lock()
            .unwrap()
            .get(key)
            .map(|(b, _)| b.len() as u64))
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
impl AsyncWritableStorageTraits for MockRangedStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.put_raw(key.clone(), Bytes::copy_from_slice(&value));
        Ok(())
    }

    async fn set_partial_many<'a>(
        &'a self,
        _key: &StoreKey,
        _offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        Err(StorageError::Unsupported(
            "set_partial_many not supported in mock".to_string(),
        ))
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.data.lock().unwrap().remove(key);
        Ok(())
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.data
            .lock()
            .unwrap()
            .retain(|k, _| !k.has_prefix(prefix));
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    async fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

fn build_sharded_array(
    store: Arc<MockRangedStore>,
    shape: Vec<u64>,
    shard_shape: Vec<u64>,
    subchunk_shape: Vec<u64>,
    index_location: ShardingIndexLocation,
) -> Array<MockRangedStore> {
    let subchunk_shape: Vec<NonZeroU64> = subchunk_shape
        .into_iter()
        .map(|v| NonZeroU64::new(v).unwrap())
        .collect();
    let sharding = ShardingCodecBuilder::new(subchunk_shape, &data_type::uint32())
        .index_location(index_location)
        .build();
    let mut builder = ArrayBuilder::new(shape, shard_shape, data_type::uint32(), 0u32);
    builder.array_to_bytes_codec(Arc::new(sharding));
    let array = builder.build(store, "/array").unwrap();
    array.store_metadata().unwrap();
    array
}

fn u32_target<'a>(buf: &'a mut [u8], shape: &[u64]) -> ArrayBytesTarget<'a> {
    let subset = ArraySubset::new_with_shape(shape);
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(buf), size_of::<u32>(), shape, subset)
    }
    .unwrap();
    ArrayBytesTarget::from(view)
}

fn expected_f_order_2d(c_order: &[u32], rows: usize, cols: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows * cols);
    for c in 0..cols {
        for r in 0..rows {
            out.push(c_order[r * cols + c]);
        }
    }
    out
}

#[test]
fn ranged_whole_shard_reads_threshold_and_outer_b2b() {
    let chunk_bytes = 32 * 32 * 4u64; // 4096 bytes
    let data: Vec<u32> = (1..=32 * 32).collect();

    // 1. Below `ranged_read_min_bytes`: whole chunk read stays on single `get`.
    let hints_above = ReadHints::default()
        .with_supports_get_partial(true)
        .with_reports_size_on_partial_read(true)
        .with_ranged_read_min_bytes(Some(chunk_bytes + 1));
    let store = Arc::new(MockRangedStore::new(hints_above, true));
    let array = build_sharded_array(
        store.clone(),
        vec![64, 32],
        vec![32, 32],
        vec![8, 8],
        ShardingIndexLocation::End,
    );
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();
    store.clear_stats();
    let got: Vec<u32> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    assert_eq!(got, data);
    let st = store.stats();
    assert_eq!(st.get_calls, 1);
    assert_eq!(st.partial_calls + st.partial_meta_calls, 0);

    // 2. At `ranged_read_min_bytes`: whole-chunk paths use ranged reads with 0 `get` calls.
    let hints_ranged = ReadHints::default()
        .with_supports_get_partial(true)
        .with_reports_size_on_partial_read(true)
        .with_ranged_read_min_bytes(Some(chunk_bytes));
    let store = Arc::new(MockRangedStore::new(hints_ranged, true));
    let array = build_sharded_array(
        store.clone(),
        vec![64, 32],
        vec![32, 32],
        vec![8, 8],
        ShardingIndexLocation::End,
    );
    let data_chunk1: Vec<u32> = (10_000..10_000 + 32 * 32).collect();
    array
        .store_chunk(&[0, 0], &data, &Resources::default())
        .unwrap();
    array
        .store_chunk(&[1, 0], &data_chunk1, &Resources::default())
        .unwrap();
    let res = Resources::default();

    // retrieve_chunk (C order): index suffix + 16 bounded subchunk ranges (no monolithic full read)
    store.clear_stats();
    let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
    assert_eq!(got, data);
    let st = store.stats();
    assert_eq!(st.get_calls, 0);
    assert_eq!(st.partial_calls + st.partial_meta_calls, 1 + 16);
    assert!(
        st.ranges
            .iter()
            .flatten()
            .all(|r| *r != ByteRange::FromStart(0, None)),
        "ranged whole-shard read must fetch bounded subchunk ranges, not FromStart(0, None)"
    );

    // retrieve_chunk_into
    store.clear_stats();
    let mut buf = vec![0u32; 32 * 32];
    let mut target = u32_target(bytemuck::cast_slice_mut(&mut buf), &[32, 32]);
    array
        .retrieve_chunk_into(&[0, 0], &mut target, &res)
        .unwrap();
    assert_eq!(buf, data);
    assert_eq!(store.stats().get_calls, 0);

    // retrieve_chunk (F order)
    store.clear_stats();
    let f_array = array.with_element_order(ElementOrder::F);
    let got_f: Tensor<'static> = f_array.retrieve_chunk(&[0, 0], &res).unwrap();
    assert_eq!(got_f.order(), ElementOrder::F);
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(got_f.as_parts().0),
        expected_f_order_2d(&data, 32, 32)
    );
    assert_eq!(store.stats().get_calls, 0);

    // retrieve_chunk_if_exists (present & missing, C & F order)
    store.clear_stats();
    let present: Option<Vec<u32>> = array.retrieve_chunk_if_exists(&[0, 0], &res).unwrap();
    assert_eq!(present.as_deref(), Some(data.as_slice()));
    assert_eq!(store.stats().get_calls, 0);

    store.clear_stats();
    let present_f: Option<Tensor<'static>> =
        f_array.retrieve_chunk_if_exists(&[0, 0], &res).unwrap();
    let present_f = present_f.expect("present");
    assert_eq!(present_f.order(), ElementOrder::F);
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(present_f.as_parts().0),
        expected_f_order_2d(&data, 32, 32)
    );
    assert_eq!(store.stats().get_calls, 0);

    // Missing shard returns fill value / None via ranged read (0 `get` calls).
    array.erase_chunk(&[1, 0]).unwrap();
    store.clear_stats();
    let missing_chunk: Vec<u32> = array.retrieve_chunk(&[1, 0], &res).unwrap();
    assert_eq!(missing_chunk, vec![0u32; 32 * 32]);
    assert_eq!(store.stats().get_calls, 0);

    store.clear_stats();
    let missing_opt: Option<Vec<u32>> = array.retrieve_chunk_if_exists(&[1, 0], &res).unwrap();
    assert!(missing_opt.is_none());
    assert_eq!(store.stats().get_calls, 0);

    // Multi-shard retrieve_array_subset covering both chunks.
    array.store_chunk(&[1, 0], &data_chunk1, &res).unwrap();
    store.clear_stats();
    let all: Vec<u32> = array
        .retrieve_array_subset(&array.subset_all(), &res)
        .unwrap();
    let mut expected_all = data.clone();
    expected_all.extend_from_slice(&data_chunk1);
    assert_eq!(all, expected_all);
    assert_eq!(store.stats().get_calls, 0);

    // 3. Transpose + Sharding stays ranged-capable (`supports_ranged_whole_decode() == true`).
    #[cfg(feature = "transpose")]
    {
        let store_t = Arc::new(MockRangedStore::new(hints_ranged, true));
        let mut builder = ArrayBuilder::new(vec![32, 32], vec![32, 32], data_type::uint32(), 0u32);
        builder
            .array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
                TransposeOrder::new(&[1, 0]).unwrap(),
            ))])
            .subchunk_shape(vec![8, 8]);
        let array_t = builder.build(store_t.clone(), "/array").unwrap();
        array_t.store_chunk(&[0, 0], &data, &res).unwrap();
        store_t.clear_stats();
        let got_t: Vec<u32> = array_t.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got_t, data);
        assert_eq!(store_t.stats().get_calls, 0);
    }

    // 4. Inner Zstd (on subchunks) stays ranged-capable, while outer Zstd (bytes-to-bytes wrapping
    // Sharding) disables ranged whole decode -> single `get`.
    #[cfg(feature = "zstd")]
    {
        let store_inner_z = Arc::new(MockRangedStore::new(hints_ranged, true));
        let mut builder = ArrayBuilder::new(vec![32, 32], vec![32, 32], data_type::uint32(), 0u32);
        builder
            .subchunk_shape(vec![8, 8])
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);
        let array_inner_z = builder.build(store_inner_z.clone(), "/array").unwrap();
        array_inner_z.store_chunk(&[0, 0], &data, &res).unwrap();
        store_inner_z.clear_stats();
        let got_inner_z: Vec<u32> = array_inner_z.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got_inner_z, data);
        assert_eq!(store_inner_z.stats().get_calls, 0);

        let store_z = Arc::new(MockRangedStore::new(hints_ranged, true));
        let sharding = ShardingCodecBuilder::new(
            vec![NonZeroU64::new(8).unwrap(), NonZeroU64::new(8).unwrap()],
            &data_type::uint32(),
        )
        .build();
        let mut builder = ArrayBuilder::new(vec![32, 32], vec![32, 32], data_type::uint32(), 0u32);
        builder
            .array_to_bytes_codec(Arc::new(sharding))
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);
        let array_z = builder.build(store_z.clone(), "/array").unwrap();
        array_z.store_chunk(&[0, 0], &data, &res).unwrap();
        store_z.clear_stats();
        let got_z: Vec<u32> = array_z.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got_z, data);
        assert_eq!(store_z.stats().get_calls, 1);
        assert_eq!(
            store_z.stats().partial_calls + store_z.stats().partial_meta_calls,
            0
        );
    }
}

#[cfg(feature = "async")]
#[test]
fn ranged_whole_shard_reads_async() {
    futures::executor::block_on(async {
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_ranged_read_min_bytes(Some(0));
        let store = Arc::new(MockRangedStore::new(hints, true));
        let array = build_sharded_array(
            store.clone(),
            vec![64, 32],
            vec![32, 32],
            vec![8, 8],
            ShardingIndexLocation::End,
        );
        let data0: Vec<u32> = (1..=32 * 32).collect();
        let data1: Vec<u32> = (10_000..10_000 + 32 * 32).collect();
        // Force offload threshold low so async OwnedOutput + Rayon paths are exercised.
        let res = Resources::default().with_compute_offload_threshold(Some(1));
        array
            .async_store_chunk(&[0, 0], &data0, &res)
            .await
            .unwrap();
        array
            .async_store_chunk(&[1, 0], &data1, &res)
            .await
            .unwrap();

        // C-order retrieve_chunk
        store.clear_stats();
        let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res).await.unwrap();
        assert_eq!(got, data0);
        assert_eq!(store.stats().get_calls, 0);

        // retrieve_chunk_into
        store.clear_stats();
        let mut buf = vec![0u32; 32 * 32];
        let mut target = u32_target(bytemuck::cast_slice_mut(&mut buf), &[32, 32]);
        array
            .async_retrieve_chunk_into(&[0, 0], &mut target, &res)
            .await
            .unwrap();
        assert_eq!(buf, data0);
        assert_eq!(store.stats().get_calls, 0);

        // F-order retrieve_chunk (OwnedOutput + Rayon offload)
        store.clear_stats();
        let f_array = array.with_element_order(ElementOrder::F);
        let got_f: Tensor<'static> = f_array.async_retrieve_chunk(&[0, 0], &res).await.unwrap();
        assert_eq!(got_f.order(), ElementOrder::F);
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(got_f.as_parts().0),
            expected_f_order_2d(&data0, 32, 32)
        );
        assert_eq!(store.stats().get_calls, 0);

        // if_exists (C & F order, present & missing)
        store.clear_stats();
        let got_opt: Option<Vec<u32>> = array
            .async_retrieve_chunk_if_exists(&[0, 0], &res)
            .await
            .unwrap();
        assert_eq!(got_opt.as_deref(), Some(data0.as_slice()));
        assert_eq!(store.stats().get_calls, 0);

        store.clear_stats();
        let got_f_opt: Option<Tensor<'static>> = f_array
            .async_retrieve_chunk_if_exists(&[0, 0], &res)
            .await
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(got_f_opt.unwrap().as_parts().0),
            expected_f_order_2d(&data0, 32, 32)
        );
        assert_eq!(store.stats().get_calls, 0);

        array.async_erase_chunk(&[1, 0]).await.unwrap();
        store.clear_stats();
        assert!(
            array
                .async_retrieve_chunk_if_exists::<Vec<u32>>(&[1, 0], &res)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(store.stats().get_calls, 0);
    });
}

#[test]
fn suffix_and_prefix_prefetch_clamping_store() {
    let data: Vec<u32> = (1..=16 * 16).collect();
    let res = Resources::default().with_compute_target(1);

    for index_location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        // Small shard (1024 B data + index < 64 KiB prefetch): completes in EXACTLY 1 round trip!
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_ranged_read_min_bytes(Some(0))
            .with_prefetch_bytes(Some(64 * 1024));
        let store = Arc::new(MockRangedStore::new(hints, true));
        let array = build_sharded_array(
            store.clone(),
            vec![16, 16],
            vec![16, 16],
            vec![4, 4],
            index_location,
        );
        array.store_chunk(&[0, 0], &data, &res).unwrap();

        // Whole ranged chunk read -> 1 round trip!
        store.clear_stats();
        let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got, data);
        let st = store.stats();
        assert_eq!(st.get_calls, 0);
        assert_eq!(
            st.partial_calls + st.partial_meta_calls,
            1,
            "small shard ({index_location:?}) should complete in 1 round trip"
        );

        // Partial chunk read -> 1 round trip!
        store.clear_stats();
        let partial: Vec<u32> = array
            .retrieve_partial_chunk(
                &[0, 0],
                &ArraySubset::new_with_ranges(&[4..12, 4..12]),
                &res,
            )
            .unwrap();
        let mut expected = Vec::new();
        for r in 4..12 {
            for c in 4..12 {
                expected.push(data[r * 16 + c]);
            }
        }
        assert_eq!(partial, expected);
        let st = store.stats();
        assert_eq!(st.get_calls, 0);
        assert_eq!(
            st.partial_calls + st.partial_meta_calls,
            1,
            "partial read on small shard ({index_location:?}) should complete in 1 round trip"
        );

        // Async whole & partial read -> 1 round trip!
        #[cfg(feature = "async")]
        futures::executor::block_on(async {
            store.clear_stats();
            let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res).await.unwrap();
            assert_eq!(got, data);
            assert_eq!(store.stats().get_calls, 0);
            assert_eq!(
                store.stats().partial_calls + store.stats().partial_meta_calls,
                1
            );

            store.clear_stats();
            let partial: Vec<u32> = array
                .async_retrieve_partial_chunk(
                    &[0, 0],
                    &ArraySubset::new_with_ranges(&[4..12, 4..12]),
                    &res,
                )
                .await
                .unwrap();
            assert_eq!(partial, expected);
            assert_eq!(store.stats().get_calls, 0);
            assert_eq!(
                store.stats().partial_calls + store.stats().partial_meta_calls,
                1
            );
        });
    }

    // Larger shard with partial window: prefetch covers ONLY the subchunks adjacent to the index.
    // 4 subchunks in 1D (shape [1024], subchunk [256] => 1024 B each = 4096 B data).
    // Sequential write puts subchunk 0 at [0..1024), 1 at [1024..2048), 2 at [2048..3072), 3 at [3072..4096).
    let data_1d: Vec<u32> = (1..=1024).collect();
    for (index_location, covered_range, uncovered_range) in [
        (ShardingIndexLocation::End, 768..1024, 0..256),
        (ShardingIndexLocation::Start, 0..256, 768..1024),
    ] {
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_prefetch_bytes(Some(1500)); // covers 1 adjacent 1024 B subchunk, not the far one
        let store = Arc::new(MockRangedStore::new(hints, true));
        let array = build_sharded_array(
            store.clone(),
            vec![1024],
            vec![1024],
            vec![256],
            index_location,
        );
        array.store_chunk(&[0], &data_1d, &res).unwrap();

        // Reading only the covered adjacent subchunk takes 1 round trip!
        store.clear_stats();
        let got: Vec<u32> = array
            .retrieve_partial_chunk(
                &[0],
                &ArraySubset::new_with_ranges(std::slice::from_ref(&covered_range)),
                &res,
            )
            .unwrap();
        assert_eq!(
            got,
            data_1d[covered_range.start as usize..covered_range.end as usize]
        );
        assert_eq!(
            store.stats().partial_calls + store.stats().partial_meta_calls,
            1
        );

        // Reading only the uncovered far subchunk takes 2 round trips (index+prefetch, then far subchunk).
        store.clear_stats();
        let got: Vec<u32> = array
            .retrieve_partial_chunk(
                &[0],
                &ArraySubset::new_with_ranges(std::slice::from_ref(&uncovered_range)),
                &res,
            )
            .unwrap();
        assert_eq!(
            got,
            data_1d[uncovered_range.start as usize..uncovered_range.end as usize]
        );
        assert_eq!(
            store.stats().partial_calls + store.stats().partial_meta_calls,
            2
        );
    }
}

#[test]
fn suffix_and_prefix_prefetch_strict_store_fallback() {
    let data: Vec<u32> = (1..=16 * 16).collect();
    let res = Resources::default().with_compute_target(1);

    for index_location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        // Strict store (`clamp_ranges = false`) returns `InvalidByteRangeError` when widened range
        // exceeds object size; driver falls back once to `FromStart(0, None)` and serves all
        // subchunks from memory with zero further fetches.
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_ranged_read_min_bytes(Some(0))
            .with_prefetch_bytes(Some(64 * 1024));
        let store = Arc::new(MockRangedStore::new(hints, false));
        let array = build_sharded_array(
            store.clone(),
            vec![16, 16],
            vec![16, 16],
            vec![4, 4],
            index_location,
        );
        array.store_chunk(&[0, 0], &data, &res).unwrap();

        store.clear_stats();
        let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got, data);
        let st = store.stats();
        assert_eq!(st.get_calls, 0);
        // 1 failed widened range + 1 full-object fallback = 2 partial_meta_calls, 0 subchunk calls!
        assert_eq!(st.partial_meta_calls, 2);
        assert_eq!(st.partial_calls, 0);
        assert_eq!(st.ranges[1], vec![ByteRange::FromStart(0, None)]);

        #[cfg(feature = "async")]
        futures::executor::block_on(async {
            store.clear_stats();
            let got: Vec<u32> = array.async_retrieve_chunk(&[0, 0], &res).await.unwrap();
            assert_eq!(got, data);
            let st = store.stats();
            assert_eq!(st.get_calls, 0);
            assert_eq!(st.partial_meta_calls, 2);
            assert_eq!(st.partial_calls, 0);
        });
    }
}

#[test]
fn prefetch_truncated_shard_errors_cleanly() {
    for clamp in [true, false] {
        for index_location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let hints = ReadHints::default()
                .with_supports_get_partial(true)
                .with_reports_size_on_partial_read(true)
                .with_ranged_read_min_bytes(Some(0))
                .with_prefetch_bytes(Some(64 * 1024));
            let store = Arc::new(MockRangedStore::new(hints, clamp));
            let array = build_sharded_array(
                store.clone(),
                vec![16, 16],
                vec![16, 16],
                vec![4, 4],
                index_location,
            );
            // Write a corrupt 4-byte shard (smaller than shard index size).
            let key = array.chunk_key(&[0, 0]).unwrap();
            store.put_raw(key, Bytes::from_static(&[1, 2, 3, 4]));
            let res = Resources::default();
            assert!(
                array.retrieve_chunk::<Vec<u32>>(&[0, 0], &res).is_err(),
                "truncated shard must error cleanly (clamp={clamp}, loc={index_location:?})"
            );
            #[cfg(feature = "async")]
            futures::executor::block_on(async {
                assert!(
                    array
                        .async_retrieve_chunk::<Vec<u32>>(&[0, 0], &res)
                        .await
                        .is_err()
                );
            });
        }
    }
}

#[test]
fn conditional_if_match_concurrent_overwrite_fallback() {
    let hints = ReadHints::default()
        .with_supports_get_partial(true)
        .with_reports_size_on_partial_read(true)
        .with_supports_conditional_read(true)
        .with_ranged_read_min_bytes(Some(0))
        .with_prefetch_bytes(None);
    let store = Arc::new(MockRangedStore::new(hints, true));
    let array = build_sharded_array(
        store.clone(),
        vec![64, 32],
        vec![32, 32],
        vec![8, 8],
        ShardingIndexLocation::End,
    );
    let res = Resources::default();

    let v1_data: Vec<u32> = (1..=32 * 32).collect();
    let v2_data: Vec<u32> = (50_000..50_000 + 32 * 32).collect();
    let key0 = array.chunk_key(&[0, 0]).unwrap();

    // Encode v1 and v2 shards.
    array.store_chunk(&[0, 0], &v1_data, &res).unwrap();
    let v1_bytes = store.get_raw(&key0).unwrap();
    array.store_chunk(&[0, 0], &v2_data, &res).unwrap();
    let v2_bytes = store.get_raw(&key0).unwrap();
    // Also populate chunk [1, 0] with v2_data for multi-shard test.
    array.store_chunk(&[1, 0], &v2_data, &res).unwrap();

    let reset_for_overwrite = || {
        store.set_hook(MutationHook::None);
        store.put_raw(key0.clone(), v1_bytes.clone());
        store.clear_stats();
        store.set_hook(MutationHook::OverwriteAfterInitial {
            key: key0.clone(),
            new_bytes: v2_bytes.clone(),
            triggered: Arc::new(AtomicUsize::new(0)),
        });
    };

    // Sync retrieve_chunk
    reset_for_overwrite();
    let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
    assert_eq!(got, v2_data);
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    // Sync retrieve_chunk_into
    reset_for_overwrite();
    let mut buf = vec![0u32; 32 * 32];
    let mut target = u32_target(bytemuck::cast_slice_mut(&mut buf), &[32, 32]);
    array
        .retrieve_chunk_into(&[0, 0], &mut target, &res)
        .unwrap();
    assert_eq!(buf, v2_data);
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    // Sync retrieve_chunk_if_exists (C & F order)
    reset_for_overwrite();
    let got: Option<Vec<u32>> = array.retrieve_chunk_if_exists(&[0, 0], &res).unwrap();
    assert_eq!(got.as_deref(), Some(v2_data.as_slice()));
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    let f_array = array.with_element_order(ElementOrder::F);
    reset_for_overwrite();
    let got_f: Option<Tensor<'static>> = f_array.retrieve_chunk_if_exists(&[0, 0], &res).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(got_f.unwrap().as_parts().0),
        expected_f_order_2d(&v2_data, 32, 32)
    );
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    // Sync retrieve_partial_chunk & retrieve_partial_chunk_into
    let sub = ArraySubset::new_with_ranges(&[0..16, 0..16]);
    let mut expected_sub = Vec::with_capacity(16 * 16);
    for r in 0..16 {
        for c in 0..16 {
            expected_sub.push(v2_data[r * 32 + c]);
        }
    }
    reset_for_overwrite();
    let got_sub: Vec<u32> = array.retrieve_partial_chunk(&[0, 0], &sub, &res).unwrap();
    assert_eq!(got_sub, expected_sub);
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    reset_for_overwrite();
    let mut sub_buf = vec![0u32; 16 * 16];
    let mut sub_target = u32_target(bytemuck::cast_slice_mut(&mut sub_buf), &[16, 16]);
    array
        .retrieve_partial_chunk_into(&[0, 0], &sub, &mut sub_target, &res)
        .unwrap();
    assert_eq!(sub_buf, expected_sub);
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    // Sync retrieve_encoded_subchunk_at_level
    reset_for_overwrite();
    let subchunk = array
        .retrieve_encoded_subchunk_at_level(0, &[0, 0], &res)
        .unwrap()
        .expect("subchunk present");
    assert!(!subchunk.bytes().is_empty());
    assert!(store.stats().if_match_calls > 0);
    assert!(store.stats().get_calls > 0);

    // Async paths (including OwnedOutput C-order multi-shard and F-order with Rayon offload!)
    #[cfg(feature = "async")]
    futures::executor::block_on(async {
        let async_res = Resources::default().with_compute_offload_threshold(Some(1));

        // async_retrieve_chunk (C order)
        reset_for_overwrite();
        let got: Vec<u32> = array
            .async_retrieve_chunk(&[0, 0], &async_res)
            .await
            .unwrap();
        assert_eq!(got, v2_data);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // async_retrieve_chunk (F order via OwnedOutput + Rayon offload -> clean fallback)
        reset_for_overwrite();
        let got_f: Tensor<'static> = f_array
            .async_retrieve_chunk(&[0, 0], &async_res)
            .await
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(got_f.as_parts().0),
            expected_f_order_2d(&v2_data, 32, 32)
        );
        assert!(store.stats().if_match_calls > 0);

        // async_retrieve_chunk_into
        reset_for_overwrite();
        let mut buf = vec![0u32; 32 * 32];
        let mut target = u32_target(bytemuck::cast_slice_mut(&mut buf), &[32, 32]);
        array
            .async_retrieve_chunk_into(&[0, 0], &mut target, &async_res)
            .await
            .unwrap();
        assert_eq!(buf, v2_data);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // async_retrieve_chunk_if_exists (C & F order)
        reset_for_overwrite();
        let got: Option<Vec<u32>> = array
            .async_retrieve_chunk_if_exists(&[0, 0], &async_res)
            .await
            .unwrap();
        assert_eq!(got.as_deref(), Some(v2_data.as_slice()));
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        reset_for_overwrite();
        let got_f: Option<Tensor<'static>> = f_array
            .async_retrieve_chunk_if_exists(&[0, 0], &async_res)
            .await
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(got_f.unwrap().as_parts().0),
            expected_f_order_2d(&v2_data, 32, 32)
        );
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // async_retrieve_partial_chunk (C & F order via OwnedOutput)
        reset_for_overwrite();
        let got_sub: Vec<u32> = array
            .async_retrieve_partial_chunk(&[0, 0], &sub, &async_res)
            .await
            .unwrap();
        assert_eq!(got_sub, expected_sub);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        reset_for_overwrite();
        let got_sub_f: Tensor<'static> = f_array
            .async_retrieve_partial_chunk(&[0, 0], &sub, &async_res)
            .await
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(got_sub_f.as_parts().0),
            expected_f_order_2d(&expected_sub, 16, 16)
        );
        assert!(store.stats().if_match_calls > 0);

        // async_retrieve_partial_chunk_into
        reset_for_overwrite();
        let mut sub_buf = vec![0u32; 16 * 16];
        let mut sub_target = u32_target(bytemuck::cast_slice_mut(&mut sub_buf), &[16, 16]);
        array
            .async_retrieve_partial_chunk_into(&[0, 0], &sub, &mut sub_target, &async_res)
            .await
            .unwrap();
        assert_eq!(sub_buf, expected_sub);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // Multi-shard async_retrieve_array_subset (OwnedOutput fallback)
        reset_for_overwrite();
        let all: Vec<u32> = array
            .async_retrieve_array_subset(&array.subset_all(), &async_res)
            .await
            .unwrap();
        let mut expected_all = v2_data.clone();
        expected_all.extend_from_slice(&v2_data);
        assert_eq!(all, expected_all);
        assert!(store.stats().if_match_calls > 0);

        // async_retrieve_encoded_subchunk_at_level
        reset_for_overwrite();
        let subchunk = array
            .async_retrieve_encoded_subchunk_at_level(0, &[0, 0], &async_res)
            .await
            .unwrap()
            .expect("subchunk present");
        assert!(!subchunk.bytes().is_empty());
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);
    });
}

#[test]
fn conditional_if_match_concurrent_erase_fallback() {
    let hints = ReadHints::default()
        .with_supports_get_partial(true)
        .with_reports_size_on_partial_read(true)
        .with_supports_conditional_read(true)
        .with_ranged_read_min_bytes(Some(0))
        .with_prefetch_bytes(None);
    let store = Arc::new(MockRangedStore::new(hints, true));
    let array = build_sharded_array(
        store.clone(),
        vec![32, 32],
        vec![32, 32],
        vec![8, 8],
        ShardingIndexLocation::End,
    );
    let res = Resources::default();
    let v1_data: Vec<u32> = (1..=32 * 32).collect();
    let key0 = array.chunk_key(&[0, 0]).unwrap();
    array.store_chunk(&[0, 0], &v1_data, &res).unwrap();
    let v1_bytes = store.get_raw(&key0).unwrap();

    // Test both 412 (`Err(PreconditionFailed)`) and 404 (`Ok(None)`) semantics on vanished objects.
    for return_none_on_missing_if_match in [false, true] {
        let reset_for_erase = || {
            store.set_hook(MutationHook::None);
            store.put_raw(key0.clone(), v1_bytes.clone());
            store.clear_stats();
            store.set_hook(MutationHook::EraseAfterInitial {
                key: key0.clone(),
                return_none_on_missing_if_match,
                triggered: Arc::new(AtomicUsize::new(0)),
            });
        };

        // Sync retrieve_chunk -> pure fill value (0)
        reset_for_erase();
        let got: Vec<u32> = array.retrieve_chunk(&[0, 0], &res).unwrap();
        assert_eq!(got, vec![0u32; 32 * 32]);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // Sync retrieve_chunk_if_exists -> None
        reset_for_erase();
        assert!(
            array
                .retrieve_chunk_if_exists::<Vec<u32>>(&[0, 0], &res)
                .unwrap()
                .is_none()
        );
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        // Sync retrieve_partial_chunk -> pure fill value (0)
        reset_for_erase();
        let sub = ArraySubset::new_with_ranges(&[0..16, 0..16]);
        let got_sub: Vec<u32> = array.retrieve_partial_chunk(&[0, 0], &sub, &res).unwrap();
        assert_eq!(got_sub, vec![0u32; 16 * 16]);
        assert!(store.stats().if_match_calls > 0);
        assert!(store.stats().get_calls > 0);

        #[cfg(feature = "async")]
        futures::executor::block_on(async {
            let async_res = Resources::default().with_compute_offload_threshold(Some(1));

            reset_for_erase();
            let got: Vec<u32> = array
                .async_retrieve_chunk(&[0, 0], &async_res)
                .await
                .unwrap();
            assert_eq!(got, vec![0u32; 32 * 32]);
            assert!(store.stats().if_match_calls > 0);
            assert!(store.stats().get_calls > 0);

            reset_for_erase();
            assert!(
                array
                    .async_retrieve_chunk_if_exists::<Vec<u32>>(&[0, 0], &async_res)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(store.stats().if_match_calls > 0);
            assert!(store.stats().get_calls > 0);

            reset_for_erase();
            let got_sub: Vec<u32> = array
                .async_retrieve_partial_chunk(&[0, 0], &sub, &async_res)
                .await
                .unwrap();
            assert_eq!(got_sub, vec![0u32; 16 * 16]);
            assert!(store.stats().if_match_calls > 0);
            assert!(store.stats().get_calls > 0);
        });
    }
}
