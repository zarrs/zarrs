//! Byte ranges.
//!
//! A [`ByteRange`] represents a byte range relative to the start or end of a byte sequence.
//! A byte range has an offset and optional length, which if omitted means to read all remaining bytes.
//!
//! [`extract_byte_ranges`] is a convenience function for extracting byte ranges from a slice of bytes.
//!
//! Byte range types and extraction utilities are re-exported from [`zarrs_byte_range`].

pub use zarrs_byte_range::*;

use crate::MaybeSend;

/// This trait combines [`Iterator<Item = ByteRange>`] and [`MaybeSend`],
/// as they cannot be combined together directly in function signatures.
pub trait MaybeSendByteRangeIterator: Iterator<Item = ByteRange> + MaybeSend {}

impl<T> MaybeSendByteRangeIterator for T where T: Iterator<Item = ByteRange> + MaybeSend {}

/// A [`ByteRange`] iterator.
pub type ByteRangeIterator<'a> = Box<dyn MaybeSendByteRangeIterator + 'a>;
