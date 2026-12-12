//! Sans-I/O [`RangeDecoder`] for the `blosc` codec.

use std::sync::{Arc, LazyLock};

use smallvec::SmallVec;
use zarrs_codec::plan::RangeDecoder;
use zarrs_codec::{CodecError, CowBytes};
use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};

use super::{
    blosc_decompress_bytes, blosc_decompress_bytes_partial, blosc_typesize, blosc_validate,
};

/// Decodes byte ranges of a Blosc-compressed buffer using `blosc_getitem` for aligned ranges,
/// falling back to full decompression for unaligned ranges.
#[derive(Debug)]
pub(super) struct BloscRangeDecoder;

static BLOSC_RANGE_DECODER: LazyLock<Arc<BloscRangeDecoder>> =
    LazyLock::new(|| Arc::new(BloscRangeDecoder));

/// Return a shared [`RangeDecoder`] instance for Blosc buffers.
pub(super) fn blosc_range_decoder() -> Arc<dyn RangeDecoder> {
    Arc::clone(&BLOSC_RANGE_DECODER) as Arc<dyn RangeDecoder>
}

impl RangeDecoder for BloscRangeDecoder {
    fn decoded_len(&self, encoded: &[u8]) -> Result<u64, CodecError> {
        let nbytes = blosc_validate(encoded)
            .ok_or_else(|| CodecError::from("blosc encoded value is invalid"))?;
        Ok(nbytes as u64)
    }

    fn decode_ranges(
        &self,
        encoded: &[u8],
        ranges: &[ByteRange],
    ) -> Result<SmallVec<[CowBytes<'static>; 1]>, CodecError> {
        let nbytes = blosc_validate(encoded)
            .ok_or_else(|| CodecError::from("blosc encoded value is invalid"))?;
        let typesize = blosc_typesize(encoded)
            .ok_or_else(|| CodecError::from("blosc encoded value is invalid"))?;
        let blosc_error = |err: super::BloscError| CodecError::from(err.to_string());
        let mut decoded_value: Option<Vec<u8>> = None;
        let mut out = SmallVec::with_capacity(ranges.len());
        for &byte_range in ranges {
            let range = byte_range
                .checked_range_usize(nbytes)
                .ok_or_else(|| InvalidByteRangeError::new(byte_range, nbytes as u64))?;
            if range.is_empty() {
                // `blosc_getitem` fails to retrieve zero items.
                out.push(CowBytes::from(Vec::new()));
            } else if range.start.is_multiple_of(typesize) && range.end.is_multiple_of(typesize) {
                let decoded =
                    blosc_decompress_bytes_partial(encoded, range.start, range.len(), typesize)
                        .map_err(blosc_error)?;
                out.push(CowBytes::from(decoded));
            } else {
                if decoded_value.is_none() {
                    decoded_value =
                        Some(blosc_decompress_bytes(encoded, nbytes, 1).map_err(blosc_error)?);
                }
                let decoded_value = decoded_value.as_ref().expect("decoded above");
                out.push(CowBytes::from(decoded_value[range].to_vec()));
            }
        }
        Ok(out)
    }
}
