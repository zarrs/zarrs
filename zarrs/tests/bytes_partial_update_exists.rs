#![allow(missing_docs)]

//! Partial bytes updates through handles that report existence but not size.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use zarrs::array::codec::{
    BytesCodec, CodecChain, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits,
};
use zarrs::array::{ArraySubset, FillValue, Resources, data_type};
use zarrs::storage::byte_range::{ByteRangeIterator, extract_byte_ranges};
use zarrs::storage::{OffsetBytesIterator, StorageError};
use zarrs_codec::plan::{ByteSource, PartialEncodeRequest, PartialWriteMode, PlanIndexer, Task};
use zarrs_codec::{ArrayBytes, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes};

const SHAPE: [u64; 2] = [2, 4];
const FILL: u16 = 7;

/// A handle with existence queries and partial writes, but the default unsupported `size`.
#[derive(Default)]
struct ExistsHandle {
    data: Mutex<Option<Vec<u8>>>,
    exists_calls: AtomicUsize,
    whole_writes: AtomicUsize,
    partial_writes: AtomicUsize,
}

impl ExistsHandle {
    fn exists(&self) -> bool {
        self.exists_calls.fetch_add(1, Ordering::Relaxed);
        self.data.lock().unwrap().is_some()
    }

    fn read(
        &self,
        decoded_regions: ByteRangeIterator,
    ) -> Result<Option<Vec<CowBytes<'static>>>, StorageError> {
        let data = self.data.lock().unwrap();
        let Some(data) = data.as_ref() else {
            return Ok(None);
        };
        Ok(Some(
            extract_byte_ranges(data, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    fn write_partial(&self, offset_values: OffsetBytesIterator<CowBytes<'_>>) {
        self.partial_writes.fetch_add(1, Ordering::Relaxed);
        let mut data = self.data.lock().unwrap();
        let output = data.get_or_insert_with(Vec::new);
        for (offset, value) in offset_values {
            let offset = usize::try_from(offset).unwrap();
            let end = offset + value.len();
            if output.len() < end {
                output.resize(end, 0);
            }
            output[offset..end].copy_from_slice(&value);
        }
    }

    fn write(&self, bytes: CowBytes<'_>) {
        self.whole_writes.fetch_add(1, Ordering::Relaxed);
        *self.data.lock().unwrap() = Some(bytes.into_vec());
    }

    fn elements(&self) -> Option<Vec<u16>> {
        self.data.lock().unwrap().as_ref().map(|data| {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect()
        })
    }
}

impl SyncBytesPartialDecoderTraits for ExistsHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(ExistsHandle::exists(self))
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        Ok(self.read(decoded_regions)?)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

impl SyncBytesPartialEncoderTraits for ExistsHandle {
    fn encode(
        &self,
        bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), CodecError> {
        self.write(bytes);
        Ok(())
    }

    fn partial_encode_many(
        &self,
        offset_values: OffsetBytesIterator<CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), CodecError> {
        self.write_partial(offset_values);
        Ok(())
    }

    fn erase(&self) -> Result<(), CodecError> {
        *self.data.lock().unwrap() = None;
        Ok(())
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl zarrs::array::codec::AsyncBytesPartialDecoderTraits for ExistsHandle {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(ExistsHandle::exists(self))
    }

    fn size_held(&self) -> usize {
        0
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        Ok(self.read(decoded_regions)?)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl zarrs::array::codec::AsyncBytesPartialEncoderTraits for ExistsHandle {
    async fn encode(
        &self,
        bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), CodecError> {
        self.write(bytes);
        Ok(())
    }

    async fn partial_encode_many<'a>(
        &'a self,
        offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), CodecError> {
        self.write_partial(offset_values);
        Ok(())
    }

    async fn erase(&self) -> Result<(), CodecError> {
        *self.data.lock().unwrap() = None;
        Ok(())
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }
}

fn shape() -> Vec<NonZeroU64> {
    SHAPE.map(|s| NonZeroU64::new(s).unwrap()).to_vec()
}

fn codec() -> Arc<dyn ArrayToBytesCodecTraits> {
    CodecChain::new(vec![], Arc::new(BytesCodec::little()), vec![])
        .with_context(
            data_type::uint16(),
            Some(FillValue::from(FILL)),
            &zarrs_codec::CodecSpecificOptions::default(),
        )
        .unwrap()
}

fn uint16_bytes(elements: &[u16]) -> ArrayBytes<'static> {
    ArrayBytes::new_flen(
        elements
            .iter()
            .flat_map(|e| e.to_ne_bytes())
            .collect::<Vec<_>>(),
    )
}

/// The first write to a missing chunk fills the rest with the fill value.
const FIRST: ([std::ops::Range<u64>; 2], [u16; 2], [u16; 8]) = (
    [0..1, 1..3],
    [1, 2],
    [FILL, 1, 2, FILL, FILL, FILL, FILL, FILL],
);

/// The second write to the present chunk keeps its untouched bytes.
const SECOND: ([std::ops::Range<u64>; 2], [u16; 2], [u16; 8]) =
    ([1..2, 2..4], [3, 4], [FILL, 1, 2, FILL, FILL, FILL, 3, 4]);

fn plan(ranges: &[std::ops::Range<u64>], values: &[u16], options: &CodecOptions) -> Task<'static> {
    codec()
        .plan_partial_encode(
            ByteSource::external(),
            &shape(),
            PartialEncodeRequest {
                indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(ranges)),
                bytes: uint16_bytes(values),
                mode: PartialWriteMode::PartialAllowed,
                state: None,
            },
            options,
        )
        .unwrap()
}

#[test]
fn sync_partial_update_without_size() {
    let handle = Arc::new(ExistsHandle::default());
    let options = CodecOptions::default();
    let resources = Resources::default();
    for (i, (ranges, values, expected)) in [FIRST, SECOND].into_iter().enumerate() {
        zarrs::array::codec::driver::drive_write(
            plan(&ranges, &values, &options),
            &*handle,
            &options,
            &resources,
        )
        .unwrap();
        assert_eq!(handle.elements().unwrap(), expected);
        assert_eq!(handle.exists_calls.load(Ordering::Relaxed), i + 1);
    }
    assert_eq!(handle.whole_writes.load(Ordering::Relaxed), 1);
    assert_eq!(handle.partial_writes.load(Ordering::Relaxed), 1);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_partial_update_without_size() {
    let handle = Arc::new(ExistsHandle::default());
    let options = CodecOptions::default();
    let resources = Resources::default();
    for (i, (ranges, values, expected)) in [FIRST, SECOND].into_iter().enumerate() {
        zarrs::array::codec::driver::async_drive_write(
            plan(&ranges, &values, &options),
            &*handle,
            &options,
            &resources,
        )
        .await
        .unwrap();
        assert_eq!(handle.elements().unwrap(), expected);
        assert_eq!(handle.exists_calls.load(Ordering::Relaxed), i + 1);
    }
    assert_eq!(handle.whole_writes.load(Ordering::Relaxed), 1);
    assert_eq!(handle.partial_writes.load(Ordering::Relaxed), 1);
}

#[test]
fn empty_update_skips_storage() {
    let handle = ExistsHandle::default();
    let options = CodecOptions::default();
    zarrs::array::codec::driver::drive_write(
        plan(&[0..0, 0..4], &[], &options),
        &handle,
        &options,
        &Resources::default(),
    )
    .unwrap();
    assert_eq!(handle.exists_calls.load(Ordering::Relaxed), 0);
    assert!(handle.elements().is_none());
}
