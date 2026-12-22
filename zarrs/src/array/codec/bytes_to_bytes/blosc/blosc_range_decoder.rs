//! Sans-I/O [`RangeDecoder`] for the `blosc` codec.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use smallvec::SmallVec;
use zarrs_codec::plan::RangeDecoder;
use zarrs_codec::{CodecError, CowBytes};
use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};

use super::blosc_impl::blosc_blocksize;
use super::{
    blosc_decompress_bytes, blosc_decompress_bytes_partial, blosc_typesize, blosc_validate,
};

/// Consecutive byte ranges that are decompressed together.
#[derive(Debug, PartialEq, Eq)]
struct RangeGroup {
    /// The span of the ranges.
    span: Range<usize>,
    /// The number of ranges.
    num_ranges: usize,
}

/// Group consecutive non-empty `ranges` so that no block is decompressed more than once if they are ascending.
///
/// `blosc_getitem` decompresses every block it touches, so a range joins the group before it if it starts in a block that the group already decompresses.
/// Empty ranges form their own groups.
fn group_ranges(ranges: &[Range<usize>], blocksize: NonZeroUsize) -> SmallVec<[RangeGroup; 1]> {
    let mut groups: SmallVec<[RangeGroup; 1]> = SmallVec::new();
    for range in ranges {
        if let Some(RangeGroup { span, num_ranges }) = groups.last_mut()
            && !range.is_empty()
            && span.start < span.end
            && range.start >= span.start
            && range.start / blocksize <= (span.end - 1) / blocksize
        {
            span.end = span.end.max(range.end);
            *num_ranges += 1;
        } else {
            groups.push(RangeGroup {
                span: range.clone(),
                num_ranges: 1,
            });
        }
    }
    groups
}

/// Return the number of blocks touched by `range`.
fn num_blocks(range: &Range<usize>, blocksize: NonZeroUsize) -> usize {
    if range.is_empty() {
        0
    } else {
        (range.end - 1) / blocksize - range.start / blocksize + 1
    }
}

/// Decodes byte ranges of a Blosc-compressed buffer using `blosc_getitem` for aligned ranges,
/// falling back to full decompression for unaligned ranges or if every block would be decompressed.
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

        let ranges = ranges
            .iter()
            .map(|&byte_range| {
                byte_range
                    .checked_range_usize(nbytes)
                    .ok_or_else(|| InvalidByteRangeError::new(byte_range, nbytes as u64))
            })
            .collect::<Result<SmallVec<[Range<usize>; 1]>, _>>()?;
        if ranges.iter().all(Range::is_empty) {
            // `blosc_getitem` fails to retrieve zero items.
            return Ok(ranges.iter().map(|_| CowBytes::new()).collect());
        }

        let blocksize = blosc_blocksize(encoded)
            .ok_or_else(|| CodecError::from("blosc encoded value is invalid"))?;
        let groups = group_ranges(&ranges, blocksize);
        let aligned = ranges.iter().all(|range| {
            range.start.is_multiple_of(typesize) && range.end.is_multiple_of(typesize)
        });
        let num_blocks_grouped = groups.iter().fold(0usize, |sum, group| {
            sum.saturating_add(num_blocks(&group.span, blocksize))
        });
        if !aligned || num_blocks_grouped >= nbytes.div_ceil(blocksize.get()) {
            let decoded =
                CowBytes::from(blosc_decompress_bytes(encoded, nbytes, 1).map_err(blosc_error)?);
            // `checked_range_usize` keeps the ranges within the `nbytes` decoded.
            return Ok(ranges
                .into_iter()
                .map(|range| decoded.slice(range))
                .collect());
        }

        let mut out = SmallVec::with_capacity(ranges.len());
        let mut ranges = ranges.into_iter();
        for RangeGroup { span, num_ranges } in groups {
            let decoded = if span.is_empty() {
                CowBytes::new()
            } else {
                CowBytes::from(
                    blosc_decompress_bytes_partial(encoded, span.start, span.len(), typesize)
                        .map_err(blosc_error)?,
                )
            };
            // The span of a group contains each of its ranges.
            out.extend(
                ranges
                    .by_ref()
                    .take(num_ranges)
                    .map(|range| decoded.slice(range.start - span.start..range.end - span.start)),
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_ranges_decompresses_each_block_once() {
        let blocksize = NonZeroUsize::new(100).unwrap();
        let group = |span, num_ranges| RangeGroup { span, num_ranges };
        for (ranges, expected) in [
            // In the same block, and into the next
            (
                vec![0..4, 40..44, 96..104, 180..184],
                vec![group(0..184, 4)],
            ),
            // In different blocks
            (
                vec![0..4, 100..104, 350..354],
                vec![group(0..4, 1), group(100..104, 1), group(350..354, 1)],
            ),
            // Overlapping and contained
            (vec![0..50, 10..20, 40..60], vec![group(0..60, 3)]),
            // Descending and empty
            (
                vec![40..44, 0..4, 8..8, 12..16],
                vec![
                    group(40..44, 1),
                    group(0..4, 1),
                    group(8..8, 1),
                    group(12..16, 1),
                ],
            ),
        ] {
            assert_eq!(group_ranges(&ranges, blocksize).as_slice(), expected);
        }
        assert_eq!(num_blocks(&(0..100), blocksize), 1);
        assert_eq!(num_blocks(&(99..101), blocksize), 2);
        assert_eq!(num_blocks(&(100..100), blocksize), 0);
    }
}
