//! Byte ranges for the [`zarrs`](https://docs.rs/zarrs/latest/zarrs/index.html) crate.
//!
//! A [`ByteRange`] represents a byte range relative to the start or end of a byte sequence.
//! A byte range has an offset and optional length, which if omitted means to read all remaining bytes.
//!
//! [`extract_byte_ranges`] is a convenience function for extracting byte ranges from a slice of bytes.
//!
//! ## Licence
//! `zarrs_byte_range` is licensed under either of
//!  - the Apache License, Version 2.0 [LICENSE-APACHE](https://docs.rs/crate/zarrs_byte_range/latest/source/LICENCE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0> or
//!  - the MIT license [LICENSE-MIT](https://docs.rs/crate/zarrs_byte_range/latest/source/LICENCE-MIT) or <http://opensource.org/licenses/MIT>, at your option.
//!
//! Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

use std::io::{Read, Seek, SeekFrom};
use std::ops::{
    Bound, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
};

use thiserror::Error;

/// A byte offset.
pub type ByteOffset = u64;

/// A byte length.
pub type ByteLength = u64;

/// A byte range.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ByteRange {
    /// A byte range from the start.
    ///
    /// If the byte length is [`None`], reads to the end of the value.
    FromStart(ByteOffset, Option<ByteLength>),
    /// A suffix byte range.
    Suffix(ByteLength),
}

impl Ord for ByteRange {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::FromStart(offset1, length1), Self::FromStart(offset2, length2)) => {
                offset1.cmp(offset2).then_with(|| length1.cmp(length2))
            }
            (Self::FromStart(_, _), Self::Suffix(_)) => std::cmp::Ordering::Less,
            (Self::Suffix(_), Self::FromStart(_, _)) => std::cmp::Ordering::Greater,
            (Self::Suffix(length1), Self::Suffix(length2)) => length1.cmp(length2),
        }
    }
}

impl PartialOrd for ByteRange {
    fn partial_cmp(&self, other: &ByteRange) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

macro_rules! impl_from_rangebounds {
    ($($t:ty),*) => {
        $(
            impl From<$t> for ByteRange {
                fn from(range: $t) -> Self {
                    Self::new(range)
                }
            }
        )*
    };
}

impl_from_rangebounds!(
    Range<u64>,
    RangeFrom<u64>,
    RangeFull,
    RangeTo<u64>,
    RangeInclusive<u64>,
    RangeToInclusive<u64>
);

impl ByteRange {
    /// Create a new byte range from a [`RangeBounds<u64>`].
    pub fn new(bounds: impl RangeBounds<u64>) -> Self {
        match (bounds.start_bound(), bounds.end_bound()) {
            (Bound::Included(start), Bound::Included(end)) => {
                Self::FromStart(*start, Some(end - start + 1))
            }
            (Bound::Included(start), Bound::Excluded(end)) => {
                Self::FromStart(*start, Some(end - start))
            }
            (Bound::Included(start), Bound::Unbounded) => Self::FromStart(*start, None),
            (Bound::Excluded(start), Bound::Included(end)) => {
                Self::FromStart(start + 1, Some(end - start))
            }
            (Bound::Excluded(start), Bound::Excluded(end)) => {
                Self::FromStart(start + 1, Some(end - start - 1))
            }
            (Bound::Excluded(start), Bound::Unbounded) => Self::FromStart(start + 1, None),
            (Bound::Unbounded, Bound::Included(length)) => Self::FromStart(0, Some(length + 1)),
            (Bound::Unbounded, Bound::Excluded(length)) => Self::FromStart(0, Some(*length)),
            // (Bound::Unbounded, Bound::Included(length)) => Self::Suffix(length + 1), // opendal style
            // (Bound::Unbounded, Bound::Excluded(length)) => Self::Suffix(*length), // opendal style
            (Bound::Unbounded, Bound::Unbounded) => Self::FromStart(0, None),
        }
    }

    /// Return the start of a byte range. `size` is the size of the entire bytes.
    #[must_use]
    pub fn start(&self, size: u64) -> u64 {
        match self {
            Self::FromStart(offset, _) => *offset,
            Self::Suffix(length) => size - *length,
        }
    }

    /// Return the exclusive end of a byte range. `size` is the size of the entire bytes.
    #[must_use]
    pub fn end(&self, size: u64) -> u64 {
        match self {
            Self::FromStart(offset, length) => {
                length.as_ref().map_or(size, |length| offset + length)
            }
            Self::Suffix(_) => size,
        }
    }

    /// Return the length of a byte range. `size` is the size of the entire bytes.
    #[must_use]
    pub fn length(&self, size: u64) -> u64 {
        match self {
            Self::FromStart(offset, None) => size - offset,
            Self::FromStart(_, Some(length)) | Self::Suffix(length) => *length,
        }
    }

    /// Convert the byte range to a [`Range<u64>`].
    #[must_use]
    pub fn to_range(&self, size: u64) -> Range<u64> {
        self.start(size)..self.end(size)
    }

    /// Convert the byte range to a [`Range<usize>`].
    ///
    /// # Panics
    ///
    /// Panics if the byte range exceeds [`usize::MAX`].
    #[must_use]
    pub fn to_range_usize(&self, size: u64) -> core::ops::Range<usize> {
        self.start(size).try_into().unwrap()..self.end(size).try_into().unwrap()
    }

    /// Convert the byte range to a [`Range<u64>`] of bytes of length `size`.
    ///
    /// Returns [`None`] if the byte range is not within the bytes, or its end overflows.
    #[must_use]
    pub fn checked_range(&self, size: u64) -> Option<Range<u64>> {
        match *self {
            Self::FromStart(offset, None) => (offset <= size).then_some(offset..size),
            Self::FromStart(offset, Some(length)) => offset
                .checked_add(length)
                .filter(|&end| end <= size)
                .map(|end| offset..end),
            Self::Suffix(length) => size.checked_sub(length).map(|start| start..size),
        }
    }

    /// Convert the byte range to a [`Range<usize>`] of bytes of length `size`, for indexing a slice of `size` bytes.
    ///
    /// Returns [`None`] if the byte range is not within the bytes, or its end overflows.
    #[must_use]
    pub fn checked_range_usize(&self, size: usize) -> Option<Range<usize>> {
        // Cannot truncate: the range is within `size`
        #[allow(clippy::cast_possible_truncation)]
        self.checked_range(size as u64)
            .map(|range| range.start as usize..range.end as usize)
    }

    /// Return the exclusive end of a bounded [`FromStart`](Self::FromStart) range, checking for overflow.
    ///
    /// Returns [`None`] for unbounded [`FromStart`](Self::FromStart) ranges, [`Suffix`](Self::Suffix) ranges,
    /// or when `offset + length` overflows [`u64`].
    #[must_use]
    pub fn checked_end(&self) -> Option<u64> {
        match *self {
            Self::FromStart(offset, Some(length)) => offset.checked_add(length),
            Self::FromStart(_, None) | Self::Suffix(_) => None,
        }
    }

    /// Returns `true` if this range is a bounded [`FromStart`](Self::FromStart) range (`FromStart(_, Some(_))`).
    #[must_use]
    pub const fn is_bounded(&self) -> bool {
        matches!(self, Self::FromStart(_, Some(_)))
    }
}

impl std::fmt::Display for ByteRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        match self {
            Self::FromStart(offset, length) => write!(
                f,
                "{}..{}",
                if offset == &0 {
                    String::new()
                } else {
                    offset.to_string()
                },
                length.map_or(String::new(), |length| {
                    (u128::from(*offset) + u128::from(length)).to_string()
                })
            ),
            Self::Suffix(length) => write!(f, "-{length}.."),
        }
    }
}

/// An invalid byte range error.
#[derive(Copy, Clone, Debug, Error)]
#[error("invalid byte range {0} for bytes of length {1}")]
pub struct InvalidByteRangeError(ByteRange, u64);

impl InvalidByteRangeError {
    /// Create a new [`InvalidByteRangeError`].
    #[must_use]
    pub fn new(byte_range: ByteRange, bytes_len: u64) -> Self {
        Self(byte_range, bytes_len)
    }
}

/// Extract byte ranges from bytes.
///
/// # Errors
/// Returns [`InvalidByteRangeError`] if any bytes are requested beyond the end of `bytes`.
pub fn extract_byte_ranges<R: Into<ByteRange>>(
    bytes: &[u8],
    byte_ranges: impl Iterator<Item = R>,
) -> Result<Vec<Vec<u8>>, InvalidByteRangeError> {
    let mut output = Vec::with_capacity(byte_ranges.size_hint().0);
    for byte_range in byte_ranges {
        let byte_range: ByteRange = byte_range.into();
        let range = byte_range
            .checked_range_usize(bytes.len())
            .ok_or(InvalidByteRangeError(byte_range, bytes.len() as u64))?;
        output.push(bytes[range].to_vec());
    }
    Ok(output)
}

/// Extract byte ranges from bytes and concatenate.
///
/// # Errors
/// Returns [`InvalidByteRangeError`] if any bytes are requested beyond the end of `bytes`.
///
/// # Panics
/// Panics if the length of the concatenated byte ranges exceeds [`usize::MAX`].
pub fn extract_byte_ranges_concat<R: Into<ByteRange>>(
    bytes: &[u8],
    byte_ranges: impl Iterator<Item = R>,
) -> Result<Vec<u8>, InvalidByteRangeError> {
    // Collecting into a `Result` would not reserve from the size hint
    let mut ranges = Vec::with_capacity(byte_ranges.size_hint().0);
    for byte_range in byte_ranges {
        let byte_range: ByteRange = byte_range.into();
        ranges.push(
            byte_range
                .checked_range_usize(bytes.len())
                .ok_or(InvalidByteRangeError(byte_range, bytes.len() as u64))?,
        );
    }
    let out_size = ranges
        .iter()
        .try_fold(0usize, |size, range| size.checked_add(range.len()))
        .expect("the concatenated byte ranges exceed usize::MAX");
    if out_size == 0 {
        return Ok(vec![]);
    }
    let mut out = Vec::with_capacity(out_size);
    for range in ranges {
        out.extend_from_slice(&bytes[range]);
    }
    Ok(out)
}

/// Extract byte ranges from bytes implementing [`Read`] and [`Seek`].
///
/// # Errors
///
/// Returns a [`std::io::Error`] if there is an error reading or seeking from `bytes`.
/// This can occur if the byte range is out-of-bounds of the `bytes`.
///
/// # Panics
///
/// Panics if a byte has length exceeding [`usize::MAX`].
pub fn extract_byte_ranges_read_seek<T: Read + Seek>(
    mut bytes: T,
    byte_ranges: impl Iterator<Item = ByteRange>,
) -> std::io::Result<Vec<Vec<u8>>> {
    let len: u64 = bytes.seek(SeekFrom::End(0))?;
    let mut output = Vec::with_capacity(byte_ranges.size_hint().0);
    for byte_range in byte_ranges {
        let data: Vec<u8> = match byte_range {
            ByteRange::FromStart(offset, None) => {
                bytes.seek(SeekFrom::Start(offset))?;
                let length = usize::try_from(len).unwrap();
                let mut data = vec![0; length];
                bytes.read_exact(&mut data)?;
                data
            }
            ByteRange::FromStart(offset, Some(length)) => {
                bytes.seek(SeekFrom::Start(offset))?;
                let length = usize::try_from(length).unwrap();
                let mut data = vec![0; length];
                bytes.read_exact(&mut data)?;
                data
            }
            ByteRange::Suffix(length) => {
                bytes.seek(SeekFrom::End(-i64::try_from(length).unwrap()))?;
                let length = usize::try_from(length).unwrap();
                let mut data = vec![0; length];
                bytes.read_exact(&mut data)?;
                data
            }
        };
        output.push(data);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_ranges() {
        let byte_range = ByteRange::FromStart(1, None);
        assert_eq!(byte_range.to_range(10), 1..10);
        assert_eq!(byte_range.length(10), 9);

        let byte_range = ByteRange::Suffix(1);
        assert_eq!(byte_range.to_range(10), 9..10);
        assert_eq!(byte_range.length(10), 1);

        let byte_range = ByteRange::FromStart(1, Some(5));
        assert_eq!(byte_range.to_range(10), 1..6);
        assert_eq!(byte_range.to_range_usize(10), 1..6);
        assert_eq!(byte_range.length(10), 5);

        assert_eq!(
            ByteRange::FromStart(1, Some(5)).checked_range(6),
            Some(1..6)
        );
        assert_eq!(ByteRange::FromStart(1, Some(5)).checked_range(2), None);
        assert_eq!(ByteRange::FromStart(6, None).checked_range(6), Some(6..6));
        assert_eq!(ByteRange::FromStart(7, None).checked_range(6), None);
        assert_eq!(
            ByteRange::FromStart(u64::MAX, Some(2)).checked_range(6),
            None
        );
        assert_eq!(ByteRange::Suffix(5).checked_range(6), Some(1..6));
        assert_eq!(ByteRange::Suffix(5).checked_range(2), None);
        assert_eq!(ByteRange::Suffix(5).checked_range_usize(6), Some(1..6));

        assert!(extract_byte_ranges(
            &[1, 2, 3],
            Box::new(vec![ByteRange::FromStart(1, Some(2))].into_iter())
        )
        .is_ok());
        let bytes = extract_byte_ranges(
            &[1, 2, 3],
            Box::new(vec![ByteRange::FromStart(1, Some(4))].into_iter()),
        );
        assert!(bytes.is_err());
        assert_eq!(
            bytes.unwrap_err().to_string(),
            "invalid byte range 1..5 for bytes of length 3"
        );
    }

    #[test]
    fn extraction_empty_and_early_error() {
        assert_eq!(
            extract_byte_ranges(&[], std::iter::empty::<ByteRange>()).unwrap(),
            Vec::<Vec<u8>>::new()
        );
        assert_eq!(
            extract_byte_ranges_read_seek(std::io::Cursor::new([]), std::iter::empty()).unwrap(),
            Vec::<Vec<u8>>::new()
        );

        for invalid in [ByteRange::FromStart(2, Some(1)), ByteRange::Suffix(3)] {
            let ranges = [ByteRange::FromStart(0, Some(1)), invalid];
            let mut visited = 0;
            let iter = ranges.into_iter().chain(std::iter::once_with(|| {
                panic!("must stop at the first invalid range")
            }));
            let error = extract_byte_ranges(&[42, 43], iter.inspect(|_| visited += 1)).unwrap_err();
            assert_eq!(error.0, invalid);
            assert_eq!(visited, 2);

            let iter = ranges.into_iter().chain(std::iter::once_with(|| {
                panic!("must stop at the first read/seek error")
            }));
            assert!(extract_byte_ranges_read_seek(std::io::Cursor::new([42, 43]), iter).is_err());
        }
    }

    #[test]
    fn byte_range_rangebounds() {
        assert_eq!(ByteRange::FromStart(0, None), ByteRange::from(..));
        assert_eq!(ByteRange::FromStart(1, None), ByteRange::from(1..));
        assert_eq!(ByteRange::FromStart(0, Some(2)), ByteRange::from(0..2));
        assert_eq!(ByteRange::FromStart(1, Some(2)), ByteRange::from(1..3));
        assert_eq!(ByteRange::FromStart(0, Some(3)), ByteRange::from(..3));
        // assert_eq!(ByteRange::Suffix(3), ByteRange::from(..3)); // opendal style
    }

    #[test]
    fn byte_range_display() {
        assert_eq!(format!("{}", ByteRange::FromStart(0, None)), "..");
        assert_eq!(format!("{}", ByteRange::FromStart(5, None)), "5..");
        assert_eq!(format!("{}", ByteRange::FromStart(5, Some(2))), "5..7");
        assert_eq!(
            ByteRange::FromStart(u64::MAX, Some(2)).to_string(),
            "18446744073709551615..18446744073709551617"
        );
        assert_eq!(
            ByteRange::FromStart(u64::MAX, Some(u64::MAX)).to_string(),
            "18446744073709551615..36893488147419103230"
        );
        assert_eq!(format!("{}", ByteRange::Suffix(2)), "-2..");
    }

    #[test]
    fn test_extract_byte_ranges_read_seek() {
        let data: Vec<u8> = (0..10).collect();
        let mut read = std::io::Cursor::new(data);
        let byte_ranges = vec![
            ByteRange::FromStart(3, Some(3)),
            ByteRange::FromStart(4, Some(1)),
            ByteRange::FromStart(1, Some(1)),
            ByteRange::Suffix(5),
        ];
        let out = extract_byte_ranges_read_seek(&mut read, &mut byte_ranges.into_iter()).unwrap();
        assert_eq!(
            out,
            vec![vec![3, 4, 5], vec![4], vec![1], vec![5, 6, 7, 8, 9]]
        );
    }

    #[test]
    fn byte_range_checked_end_and_is_bounded() {
        assert_eq!(ByteRange::FromStart(3, Some(5)).checked_end(), Some(8));
        assert_eq!(
            ByteRange::FromStart(u64::MAX, Some(0)).checked_end(),
            Some(u64::MAX)
        );
        assert_eq!(ByteRange::FromStart(u64::MAX, Some(1)).checked_end(), None);
        assert_eq!(ByteRange::FromStart(3, None).checked_end(), None);
        assert_eq!(ByteRange::Suffix(5).checked_end(), None);

        assert!(ByteRange::FromStart(0, Some(0)).is_bounded());
        assert!(ByteRange::FromStart(3, Some(5)).is_bounded());
        assert!(!ByteRange::FromStart(3, None).is_bounded());
        assert!(!ByteRange::Suffix(5).is_bounded());
    }
}
