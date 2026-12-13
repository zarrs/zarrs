#![allow(missing_docs)]

//! Empty selections of `optional` chunks with defined and undefined fill values.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use zarrs::array::codec::array_to_bytes::optional::OptionalCodec;
use zarrs::array::codec::driver::drive;
use zarrs::array::codec::plan::{
    ByteSource, DecodeRequest, PlanIndexer, RangeDecoder, TaskTarget, TaskValue,
};
use zarrs::array::codec::{BytesCodec, CodecChain, PackBitsCodec, SyncBytesPartialDecoderTraits};
use zarrs::array::{ArraySubset, FillValue, Resources, data_type};
use zarrs::storage::StorageError;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator, extract_byte_ranges};
use zarrs_codec::{
    ArrayBytes, ArrayBytesMask, ArrayToBytesCodecTraits, BytesRepresentation, CodecError,
    CodecOptions, ComputeResources, CowBytes,
};

const SHAPE: [u64; 2] = [2, 2];

/// A handle counting each kind of request.
#[derive(Default)]
struct CountingHandle {
    data: Option<Vec<u8>>,
    exists: AtomicUsize,
    sizes: AtomicUsize,
    reads: AtomicUsize,
}

impl CountingHandle {
    fn new(data: Option<Vec<u8>>) -> Self {
        Self {
            data,
            ..Self::default()
        }
    }

    /// The `(exists, size, read)` call counts.
    fn calls(&self) -> (usize, usize, usize) {
        (
            self.exists.load(Ordering::Relaxed),
            self.sizes.load(Ordering::Relaxed),
            self.reads.load(Ordering::Relaxed),
        )
    }
}

impl SyncBytesPartialDecoderTraits for CountingHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        self.exists.fetch_add(1, Ordering::Relaxed);
        Ok(self.data.is_some())
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        self.sizes.fetch_add(1, Ordering::Relaxed);
        Ok(self.data.as_ref().map(|data| data.len() as u64))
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
        self.reads.fetch_add(1, Ordering::Relaxed);
        let Some(data) = self.data.as_ref() else {
            return Ok(None);
        };
        Ok(Some(
            extract_byte_ranges(data, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// A range decoder over unencoded bytes.
#[derive(Debug)]
struct PlainRangeDecoder;

impl RangeDecoder for PlainRangeDecoder {
    fn decoded_len(&self, encoded: &[u8]) -> Result<u64, CodecError> {
        Ok(encoded.len() as u64)
    }

    fn decode_ranges(
        &self,
        encoded: &[u8],
        ranges: &[ByteRange],
    ) -> Result<smallvec::SmallVec<[CowBytes<'static>; 1]>, CodecError> {
        Ok(extract_byte_ranges(encoded, ranges.iter().copied())
            .map_err(|_| CodecError::Other("invalid range".to_string()))?
            .into_iter()
            .map(CowBytes::from)
            .collect())
    }
}

fn shape() -> Vec<NonZeroU64> {
    SHAPE.map(|s| NonZeroU64::new(s).unwrap()).to_vec()
}

fn codec(fill_value: Option<FillValue>) -> Arc<dyn ArrayToBytesCodecTraits> {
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
    CodecChain::new(
        vec![],
        Arc::new(OptionalCodec::new(mask_codecs, data_codecs)),
        vec![],
    )
    .with_context(
        data_type::uint16().to_optional(),
        fill_value,
        &zarrs_codec::CodecSpecificOptions::default(),
    )
    .unwrap()
}

/// An encoded chunk with two present elements.
fn encoded() -> Vec<u8> {
    let data: Vec<u8> = [1u16, 0, 0, 4]
        .iter()
        .flat_map(|e| e.to_ne_bytes())
        .collect();
    let bytes = ArrayBytes::new_flen(data)
        .with_optional_mask(ArrayBytesMask::new(vec![1, 0, 0, 1]).unwrap());
    codec(None)
        .encode(
            bytes,
            &shape(),
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap()
        .into_vec()
}

fn empty_subset() -> ArraySubset {
    ArraySubset::new_with_ranges(&[1..1, 0..2])
}

fn empty_result() -> ArrayBytes<'static> {
    ArrayBytes::new_flen(Vec::new()).with_optional_mask(ArrayBytesMask::new(Vec::new()).unwrap())
}

fn is_undefined_fill_value(err: &impl std::fmt::Display) -> bool {
    err.to_string() == CodecError::UndefinedFillValue.to_string()
}

/// Plan an empty selection over `source` and drive it with `handle`.
fn decode_empty(
    fill_value: Option<FillValue>,
    source: ByteSource<'static>,
    handle: &CountingHandle,
) -> Result<ArrayBytes<'static>, CodecError> {
    let task = codec(fill_value).plan_decode(
        source,
        &shape(),
        DecodeRequest {
            indexer: PlanIndexer::Subset(empty_subset()),
            target: TaskTarget::Value,
        },
        &CodecOptions::default(),
    )?;
    match drive(
        task,
        handle,
        &CodecOptions::default(),
        &Resources::default(),
    )? {
        TaskValue::Array(bytes) => Ok(bytes),
        _ => panic!("expected an array"),
    }
}

#[test]
fn empty_selection_of_external_chunk() {
    for fill_value in [Some(FillValue::new_optional_null()), None] {
        let defined = fill_value.is_some();
        for present in [true, false] {
            let handle = CountingHandle::new(present.then(encoded));
            let result = decode_empty(fill_value.clone(), ByteSource::external(), &handle);
            if defined || present {
                assert_eq!(result.unwrap(), empty_result());
            } else {
                assert!(is_undefined_fill_value(&result.unwrap_err()));
            }
            // Only an undefined fill value queries existence, and nothing reads or sizes the chunk.
            let expected_exists = usize::from(!defined);
            assert_eq!(
                handle.calls(),
                (expected_exists, 0, 0),
                "{defined} {present}"
            );
        }
    }
}

#[test]
fn empty_selection_of_inline_sources_needs_no_io() {
    let range_decoded = || {
        ByteSource::range_decoded(
            CowBytes::from(encoded()),
            Arc::new(PlainRangeDecoder),
            BytesRepresentation::UnboundedSize,
        )
        .unwrap()
    };
    for fill_value in [Some(FillValue::new_optional_null()), None] {
        let defined = fill_value.is_some();
        for (source, present) in [
            (ByteSource::memory(CowBytes::from(encoded())), true),
            (range_decoded(), true),
            (ByteSource::missing(), false),
        ] {
            let handle = CountingHandle::new(None);
            let result = decode_empty(fill_value.clone(), source, &handle);
            if defined || present {
                assert_eq!(result.unwrap(), empty_result());
            } else {
                assert!(is_undefined_fill_value(&result.unwrap_err()));
            }
            assert_eq!(handle.calls(), (0, 0, 0));
        }
    }
}

#[test]
fn empty_selection_of_prepared_chunk_needs_no_extra_io() {
    let options = CodecOptions::default();
    let resources = Resources::default();
    for fill_value in [Some(FillValue::new_optional_null()), None] {
        let defined = fill_value.is_some();
        for present in [true, false] {
            let handle = Arc::new(CountingHandle::new(present.then(encoded)));
            let prepare = codec(fill_value.clone())
                .prepare_decode(ByteSource::external(), &shape(), &options)
                .unwrap();
            let TaskValue::Prepared(decoder) = drive(
                zarrs_codec::plan::Task::ready(prepare.into_outcome()),
                &*handle,
                &options,
                &resources,
            )
            .unwrap() else {
                panic!("expected a prepared decoder")
            };
            let prepared = handle.calls();
            let result = decoder
                .plan_decode(
                    DecodeRequest {
                        indexer: PlanIndexer::Subset(empty_subset()),
                        target: TaskTarget::Value,
                    },
                    &options,
                )
                .and_then(
                    |task| match drive(task, &*handle, &options, &resources).unwrap() {
                        TaskValue::Array(bytes) => Ok(bytes),
                        _ => panic!("expected an array"),
                    },
                );
            if defined || present {
                assert_eq!(result.unwrap(), empty_result());
            } else {
                assert!(is_undefined_fill_value(&result.unwrap_err()));
            }
            assert_eq!(handle.calls(), prepared, "{defined} {present}");
        }
    }
}
