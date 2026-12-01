//! Byte sources of planned tasks and their window algebra.

use std::sync::Arc;

use maybe_send_sync::{MaybeSend, MaybeSync};
use smallvec::SmallVec;
use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};

use super::task::Reads;
use crate::{BytesRepresentation, CodecError, CowBytes};

/// Decodes byte ranges of the decoded bytes of an in-memory encoded buffer without decoding all of it.
///
/// For example, `blosc` can decode whole items of a compressed buffer via `blosc_getitem`.
pub trait RangeDecoder: core::fmt::Debug + MaybeSend + MaybeSync {
    /// Return the total decoded byte length of `encoded`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `encoded` is invalid.
    fn decoded_len(&self, encoded: &[u8]) -> Result<u64, CodecError>;

    /// Decode `ranges` of the decoded bytes of `encoded`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `encoded` is invalid or any range is out of bounds.
    fn decode_ranges(
        &self,
        encoded: &[u8],
        ranges: &[ByteRange],
    ) -> Result<SmallVec<[CowBytes<'static>; 1]>, CodecError>;
}

/// Inspectable root kind of a [`ByteSource`] for built-in and external drivers.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ByteSourceKind {
    /// Bytes reside in external storage addressed by the driver.
    External,
    /// Bytes are already in memory; reads are zero-copy slices.
    Memory,
    /// Compressed/encoded bytes are in memory and sliced on demand via a [`RangeDecoder`].
    RangeDecoded,
    /// Object is known to be absent; reads yield [`Reads::Missing`] without external I/O.
    Missing,
}

#[derive(Debug)]
struct RangeDecodedRoot<'a> {
    encoded: CowBytes<'a>,
    decoder: Arc<dyn RangeDecoder>,
}

/// Internal representation of a [`ByteSource`].
///
/// External windows compose in closed form and never expose excluded bytes; in-memory sources
/// slice their [`CowBytes`] window eagerly in O(1) without copying.
#[derive(Clone, Debug)]
enum SourceInner<'a> {
    /// External storage object of unknown length without its first `prefix` and last `suffix` bytes.
    ExternalOpen { prefix: u64, suffix: u64 },
    /// External storage object restricted to `[offset, offset + len)`, followed by `tail` excluded
    /// bytes so truncated objects fail rather than exposing stripped bytes.
    ///
    /// Invariant: `offset + len + tail` does not overflow `u64`.
    ExternalKnown { offset: u64, len: u64, tail: u64 },
    /// Bytes already resident in memory; reads return zero-copy slices.
    Memory(CowBytes<'a>),
    /// Encoded bytes in memory decoded on demand over `[offset, offset + len)` via a [`RangeDecoder`].
    RangeDecoded {
        root: Arc<RangeDecodedRoot<'a>>,
        offset: u64,
        len: u64,
    },
    /// Object is known to be absent; reads yield [`Reads::Missing`] without external I/O.
    Missing,
}

/// A logical byte range resolved to a root read, with exact-length validation and zero-copy trimming.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ResolvedRange {
    range: ByteRange,
    drop_head: u64,
    drop_tail: u64,
}

impl ResolvedRange {
    /// Return the external [`ByteRange`] to fetch from the underlying root source.
    #[must_use]
    pub const fn external_range(&self) -> ByteRange {
        self.range
    }

    /// Validate that `raw` satisfies the resolved byte range length and trim any stripped framing bytes zero-copy.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `raw` does not match the expected bounded/suffix length,
    /// or is shorter than the required stripped prefix and suffix bytes.
    pub fn finish<'a>(&self, mut raw: CowBytes<'a>) -> Result<CowBytes<'a>, CodecError> {
        let len = raw.len() as u64;
        let min_drop = self.drop_head.checked_add(self.drop_tail).ok_or_else(|| {
            CodecError::Other("byte source trim length overflows u64".to_string())
        })?;
        match self.range {
            ByteRange::FromStart(_, Some(expected)) | ByteRange::Suffix(expected) => {
                if len != expected {
                    return Err(CodecError::Other(format!(
                        "expected {expected} bytes when reading byte range {}, got {len}",
                        self.range
                    )));
                }
            }
            ByteRange::FromStart(_, None) => {
                if len < min_drop {
                    return Err(CodecError::Other(format!(
                        "expected at least {min_drop} bytes when reading byte range {}, got {len}",
                        self.range
                    )));
                }
            }
        }
        let end = len.checked_sub(self.drop_tail).ok_or_else(|| {
            CodecError::Other(format!(
                "byte range {} returned {len} bytes, fewer than {} trailing bytes",
                self.range, self.drop_tail
            ))
        })?;
        if end < self.drop_head {
            return Err(CodecError::Other(format!(
                "byte range {} returned {len} bytes, fewer than {} trimmed bytes",
                self.range, min_drop
            )));
        }
        let start = usize::try_from(self.drop_head).unwrap();
        let end = usize::try_from(end).unwrap();
        if start > 0 {
            raw = raw.slice(start..end);
        } else if end < raw.len() {
            raw.truncate(end);
        }
        Ok(raw)
    }
}

/// A window over an external or in-memory byte stream.
///
/// Cheap to clone: in-memory buffers share reference counts (`CowBytes`) and external windows are plain `u64` bounds.
#[derive(Clone, Debug)]
pub struct ByteSource<'a>(SourceInner<'a>);

impl<'a> ByteSource<'a> {
    /// Construct a byte source representing all bytes of an external storage object.
    #[must_use]
    pub const fn external() -> Self {
        Self(SourceInner::ExternalOpen {
            prefix: 0,
            suffix: 0,
        })
    }

    /// Construct a byte source backed by bytes already in memory.
    ///
    /// Reads against this source return zero-copy slices and require no external I/O.
    #[must_use]
    pub const fn memory(bytes: CowBytes<'a>) -> Self {
        Self(SourceInner::Memory(bytes))
    }

    /// Construct a byte source known to be absent.
    ///
    /// Reads against this source return [`Reads::Missing`] with no external I/O.
    #[must_use]
    pub const fn missing() -> Self {
        Self(SourceInner::Missing)
    }

    /// Construct a byte source backed by encoded bytes in memory decoded on demand via `decoder`.
    ///
    /// Validates that the decoded length reported by `decoder` is compatible with
    /// `decoded_representation`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `encoded` is invalid or its decoded length does not match
    /// `decoded_representation`.
    pub fn range_decoded(
        encoded: CowBytes<'a>,
        decoder: Arc<dyn RangeDecoder>,
        decoded_representation: BytesRepresentation,
    ) -> Result<Self, CodecError> {
        let len = decoder.decoded_len(&encoded)?;
        let valid = match decoded_representation {
            BytesRepresentation::FixedSize(size) => len == size,
            BytesRepresentation::BoundedSize(size) => len <= size,
            BytesRepresentation::UnboundedSize => true,
        };
        if !valid {
            return Err(CodecError::Other(format!(
                "the decoded length {len} is incompatible with the decoded representation {decoded_representation}"
            )));
        }
        Ok(Self(SourceInner::RangeDecoded {
            root: Arc::new(RangeDecodedRoot { encoded, decoder }),
            offset: 0,
            len,
        }))
    }

    /// Return the root kind of this source.
    #[must_use]
    pub const fn kind(&self) -> ByteSourceKind {
        match self.0 {
            SourceInner::ExternalOpen { .. } | SourceInner::ExternalKnown { .. } => {
                ByteSourceKind::External
            }
            SourceInner::Memory(_) => ByteSourceKind::Memory,
            SourceInner::RangeDecoded { .. } => ByteSourceKind::RangeDecoded,
            SourceInner::Missing => ByteSourceKind::Missing,
        }
    }

    /// Returns `true` if this source is an unwindowed external storage object with no stripped
    /// prefix or suffix bytes.
    #[must_use]
    pub const fn is_untransformed_external(&self) -> bool {
        matches!(
            self.0,
            SourceInner::ExternalOpen {
                prefix: 0,
                suffix: 0
            }
        )
    }

    /// Returns `true` if reads of this source require external I/O.
    #[must_use]
    pub const fn is_external(&self) -> bool {
        matches!(self.kind(), ByteSourceKind::External)
    }

    /// Return the total length of this window if already known without external I/O.
    #[must_use]
    pub fn known_len(&self) -> Option<u64> {
        match &self.0 {
            SourceInner::ExternalOpen { .. } | SourceInner::Missing => None,
            SourceInner::ExternalKnown { len, .. } | SourceInner::RangeDecoded { len, .. } => {
                Some(*len)
            }
            SourceInner::Memory(bytes) => Some(bytes.len() as u64),
        }
    }

    /// Return the approximate number of bytes retained in memory by this source.
    #[must_use]
    pub fn size_held(&self) -> usize {
        match &self.0 {
            SourceInner::ExternalOpen { .. }
            | SourceInner::ExternalKnown { .. }
            | SourceInner::Missing => 0,
            SourceInner::Memory(bytes) => bytes.len(),
            SourceInner::RangeDecoded { root, .. } => root.encoded.len(),
        }
    }

    /// Return the underlying in-memory bytes if [`kind`](Self::kind) is [`ByteSourceKind::Memory`].
    #[must_use]
    pub const fn as_memory(&self) -> Option<&CowBytes<'a>> {
        match &self.0 {
            SourceInner::Memory(bytes) => Some(bytes),
            SourceInner::ExternalOpen { .. }
            | SourceInner::ExternalKnown { .. }
            | SourceInner::RangeDecoded { .. }
            | SourceInner::Missing => None,
        }
    }

    /// Return a window over `[offset, offset + len)` of this source.
    ///
    /// For in-memory sources, slicing is O(1) and zero-copy.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidByteRangeError`] if `offset + len` overflows `u64`, exceeds a
    /// known window length, or overflows the root external address space.
    pub fn interval(&self, offset: u64, len: u64) -> Result<Self, CodecError> {
        let invalid = |size| {
            CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                ByteRange::FromStart(offset, Some(len)),
                size,
            ))
        };
        match &self.0 {
            SourceInner::ExternalOpen { prefix, suffix } => {
                let new_offset = prefix
                    .checked_add(offset)
                    .ok_or_else(|| invalid(u64::MAX))?;
                let end = new_offset
                    .checked_add(len)
                    .ok_or_else(|| invalid(u64::MAX))?;
                end.checked_add(*suffix).ok_or_else(|| invalid(u64::MAX))?;
                Ok(Self(SourceInner::ExternalKnown {
                    offset: new_offset,
                    len,
                    tail: *suffix,
                }))
            }
            SourceInner::ExternalKnown {
                offset: wo,
                len: wl,
                tail,
            } => {
                let end = offset.checked_add(len).ok_or_else(|| invalid(*wl))?;
                if end > *wl {
                    return Err(invalid(*wl));
                }
                Ok(Self(SourceInner::ExternalKnown {
                    // Cannot overflow: `offset + len <= *wl` and `wo + wl + tail <= u64::MAX`.
                    offset: wo + offset,
                    len,
                    tail: *tail,
                }))
            }
            SourceInner::Memory(bytes) => {
                let total = bytes.len() as u64;
                let end = offset.checked_add(len).ok_or_else(|| invalid(total))?;
                if end > total {
                    return Err(invalid(total));
                }
                let start = usize::try_from(offset).map_err(|_| invalid(total))?;
                let end = usize::try_from(end).map_err(|_| invalid(total))?;
                let sliced = match bytes {
                    CowBytes::Borrowed(b) => CowBytes::Borrowed(&b[start..end]),
                    CowBytes::Shared(b) => CowBytes::Shared(b.slice(start..end)),
                };
                Ok(Self(SourceInner::Memory(sliced)))
            }
            SourceInner::RangeDecoded {
                root,
                offset: wo,
                len: wl,
            } => {
                let end = offset.checked_add(len).ok_or_else(|| invalid(*wl))?;
                if end > *wl {
                    return Err(invalid(*wl));
                }
                Ok(Self(SourceInner::RangeDecoded {
                    root: Arc::clone(root),
                    offset: wo + offset,
                    len,
                }))
            }
            SourceInner::Missing => Ok(Self(SourceInner::Missing)),
        }
    }

    /// Return a view of this source excluding its first `prefix` and last `suffix` bytes.
    ///
    /// For external sources of unknown length, reads through the stripped source still fetch and
    /// drop the excluded framing bytes so truncated objects return an error instead of silently
    /// exposing stripped bytes.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidByteRangeError`] if a known source length is smaller than
    /// `prefix + suffix` or if the stripped bounds overflow `u64`.
    pub fn strip(&self, prefix: u64, suffix: u64) -> Result<Self, CodecError> {
        let invalid = |size| {
            CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                ByteRange::FromStart(prefix, None),
                size,
            ))
        };
        match &self.0 {
            SourceInner::ExternalOpen {
                prefix: wp,
                suffix: ws,
            } => {
                let new_prefix = wp.checked_add(prefix).ok_or_else(|| invalid(u64::MAX))?;
                let new_suffix = ws.checked_add(suffix).ok_or_else(|| invalid(u64::MAX))?;
                Ok(Self(SourceInner::ExternalOpen {
                    prefix: new_prefix,
                    suffix: new_suffix,
                }))
            }
            SourceInner::ExternalKnown { offset, len, tail } => {
                let stripped_len = prefix
                    .checked_add(suffix)
                    .and_then(|strip| len.checked_sub(strip))
                    .ok_or_else(|| invalid(*len))?;
                Ok(Self(SourceInner::ExternalKnown {
                    // Cannot overflow: `prefix + suffix <= len` and `offset + len + tail <= u64::MAX`,
                    // so `(offset + prefix) + (len - prefix - suffix) + (tail + suffix) == offset + len + tail`.
                    offset: offset + prefix,
                    len: stripped_len,
                    tail: tail + suffix,
                }))
            }
            SourceInner::Memory(bytes) => {
                let len = bytes.len() as u64;
                let stripped_len = prefix
                    .checked_add(suffix)
                    .and_then(|strip| len.checked_sub(strip))
                    .ok_or_else(|| invalid(len))?;
                let start = usize::try_from(prefix).unwrap();
                let end = usize::try_from(prefix + stripped_len).unwrap();
                let sliced = match bytes {
                    CowBytes::Borrowed(b) => CowBytes::Borrowed(&b[start..end]),
                    CowBytes::Shared(b) => CowBytes::Shared(b.slice(start..end)),
                };
                Ok(Self(SourceInner::Memory(sliced)))
            }
            SourceInner::RangeDecoded { root, offset, len } => {
                let stripped_len = prefix
                    .checked_add(suffix)
                    .and_then(|strip| len.checked_sub(strip))
                    .ok_or_else(|| invalid(*len))?;
                Ok(Self(SourceInner::RangeDecoded {
                    root: Arc::clone(root),
                    offset: offset + prefix,
                    len: stripped_len,
                }))
            }
            SourceInner::Missing => Ok(Self(SourceInner::Missing)),
        }
    }

    /// Resolve a logical [`ByteRange`] in this window into a root [`ResolvedRange`].
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidByteRangeError`] if `range` exceeds a known window length
    /// or overflows `u64` in the root address space.
    pub fn resolve_range(&self, range: ByteRange) -> Result<ResolvedRange, CodecError> {
        match &self.0 {
            SourceInner::ExternalKnown { offset, len, tail } => {
                let within = range.checked_range(*len).ok_or_else(|| {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, *len))
                })?;
                Ok(ResolvedRange {
                    // Invariant: `offset + len + tail` does not overflow u64.
                    range: ByteRange::FromStart(
                        offset + within.start,
                        Some((within.end - within.start) + tail),
                    ),
                    drop_head: 0,
                    drop_tail: *tail,
                })
            }
            SourceInner::Memory(bytes) => {
                let len = bytes.len() as u64;
                let within = range.checked_range(len).ok_or_else(|| {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, len))
                })?;
                Ok(ResolvedRange {
                    range: ByteRange::FromStart(within.start, Some(within.end - within.start)),
                    drop_head: 0,
                    drop_tail: 0,
                })
            }
            SourceInner::Missing => Err(CodecError::Other(
                "cannot resolve a byte range on a missing byte source".to_string(),
            )),
            SourceInner::RangeDecoded { offset, len, .. } => {
                let within = range.checked_range(*len).ok_or_else(|| {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, *len))
                })?;
                Ok(ResolvedRange {
                    range: ByteRange::FromStart(
                        offset + within.start,
                        Some(within.end - within.start),
                    ),
                    drop_head: 0,
                    drop_tail: 0,
                })
            }
            SourceInner::ExternalOpen { prefix, suffix } => {
                let invalid = || {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, u64::MAX))
                };
                match range {
                    ByteRange::FromStart(start, None) => Ok(ResolvedRange {
                        range: ByteRange::FromStart(
                            prefix.checked_add(start).ok_or_else(invalid)?,
                            None,
                        ),
                        drop_head: 0,
                        drop_tail: *suffix,
                    }),
                    ByteRange::FromStart(start, Some(length)) => {
                        let start = prefix.checked_add(start).ok_or_else(invalid)?;
                        let length = length
                            .checked_add(*suffix)
                            .filter(|&length| start.checked_add(length).is_some())
                            .ok_or_else(invalid)?;
                        Ok(ResolvedRange {
                            range: ByteRange::FromStart(start, Some(length)),
                            drop_head: 0,
                            drop_tail: *suffix,
                        })
                    }
                    ByteRange::Suffix(length) => {
                        let total = prefix
                            .checked_add(length)
                            .and_then(|v| v.checked_add(*suffix))
                            .ok_or_else(invalid)?;
                        Ok(ResolvedRange {
                            range: ByteRange::Suffix(total),
                            drop_head: *prefix,
                            drop_tail: *suffix,
                        })
                    }
                }
            }
        }
    }

    /// Translate the root external object's `root_size` into this window's logical byte length.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidByteRangeError`] if `root_size` is smaller than required by
    /// this window's stripped framing or interval bounds.
    pub fn resolve_total_size(&self, root_size: u64) -> Result<u64, CodecError> {
        match &self.0 {
            SourceInner::ExternalOpen { prefix, suffix } => {
                let strip = prefix.checked_add(*suffix).ok_or_else(|| {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                        ByteRange::FromStart(*prefix, None),
                        root_size,
                    ))
                })?;
                root_size.checked_sub(strip).ok_or_else(|| {
                    CodecError::InvalidByteRangeError(InvalidByteRangeError::new(
                        ByteRange::FromStart(*prefix, None),
                        root_size,
                    ))
                })
            }
            SourceInner::ExternalKnown { offset, len, tail } => {
                // Invariant: `offset + len + tail` does not overflow u64.
                let min_root = offset + len + tail;
                if root_size < min_root {
                    return Err(CodecError::InvalidByteRangeError(
                        InvalidByteRangeError::new(
                            ByteRange::FromStart(*offset, Some(*len + *tail)),
                            root_size,
                        ),
                    ));
                }
                Ok(*len)
            }
            SourceInner::Memory(bytes) => Ok(bytes.len() as u64),
            SourceInner::RangeDecoded { len, .. } => Ok(*len),
            SourceInner::Missing => Err(CodecError::Other(
                "cannot resolve total size on a missing byte source".to_string(),
            )),
        }
    }

    /// Service `ranges` completely in memory without external I/O.
    ///
    /// Valid when [`kind`](Self::kind) is not [`ByteSourceKind::External`]. When
    /// `need_total_size` is `true`, populates [`Reads::Present::total_size`] with this window's
    /// logical byte length.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if this source is external or any range is out of bounds.
    pub fn read_inline(
        &self,
        ranges: &[ByteRange],
        need_total_size: bool,
    ) -> Result<Reads<'a>, CodecError> {
        match &self.0 {
            SourceInner::ExternalOpen { .. } | SourceInner::ExternalKnown { .. } => Err(
                CodecError::Other("cannot read an external byte source inline".to_string()),
            ),
            SourceInner::Missing => Ok(Reads::Missing),
            SourceInner::Memory(bytes) => {
                let len = bytes.len() as u64;
                let mut slices = SmallVec::with_capacity(ranges.len());
                for &range in ranges {
                    let within = range.checked_range(len).ok_or_else(|| {
                        CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, len))
                    })?;
                    let start = usize::try_from(within.start).unwrap();
                    let end = usize::try_from(within.end).unwrap();
                    let slice = match bytes {
                        CowBytes::Borrowed(b) => CowBytes::Borrowed(&b[start..end]),
                        CowBytes::Shared(b) => CowBytes::Shared(b.slice(start..end)),
                    };
                    slices.push(slice);
                }
                Ok(Reads::present_with_size(
                    slices,
                    need_total_size.then_some(len),
                ))
            }
            SourceInner::RangeDecoded { root, offset, len } => {
                if ranges.is_empty() {
                    return Ok(Reads::present_with_size(
                        SmallVec::new(),
                        need_total_size.then_some(*len),
                    ));
                }
                let mut root_ranges: SmallVec<[ByteRange; 1]> =
                    SmallVec::with_capacity(ranges.len());
                let mut expected_lens: SmallVec<[u64; 1]> = SmallVec::with_capacity(ranges.len());
                for &range in ranges {
                    let within = range.checked_range(*len).ok_or_else(|| {
                        CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, *len))
                    })?;
                    let sub_len = within.end - within.start;
                    root_ranges.push(ByteRange::FromStart(offset + within.start, Some(sub_len)));
                    expected_lens.push(sub_len);
                }
                let decoded = root.decoder.decode_ranges(&root.encoded, &root_ranges)?;
                if decoded.len() != ranges.len() {
                    return Err(CodecError::Other(format!(
                        "range decoder returned {} slices, expected {}",
                        decoded.len(),
                        ranges.len()
                    )));
                }
                for (slice, expected) in std::iter::zip(&decoded, expected_lens) {
                    if slice.len() as u64 != expected {
                        return Err(CodecError::Other(format!(
                            "range decoder returned {} bytes, expected {expected}",
                            slice.len()
                        )));
                    }
                }
                let slices: SmallVec<[CowBytes<'a>; 1]> = decoded
                    .into_iter()
                    .map(|b| match b {
                        CowBytes::Borrowed(s) => CowBytes::Borrowed(s),
                        CowBytes::Shared(s) => CowBytes::Shared(s),
                    })
                    .collect();
                Ok(Reads::present_with_size(
                    slices,
                    need_total_size.then_some(*len),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_source_resolves_and_finishes() {
        let src = ByteSource::external();
        assert_eq!(src.kind(), ByteSourceKind::External);
        assert!(src.is_external());
        assert_eq!(src.known_len(), None);
        assert_eq!(src.size_held(), 0);
        assert!(
            src.read_inline(&[ByteRange::FromStart(0, None)], false)
                .is_err()
        );

        let r = src.resolve_range(ByteRange::FromStart(4, Some(8))).unwrap();
        assert_eq!(r.external_range(), ByteRange::FromStart(4, Some(8)));
        let data = CowBytes::from(vec![1u8; 8]);
        assert_eq!(r.finish(data).unwrap().len(), 8);

        // Wrong length fails cleanly without panicking.
        let short = CowBytes::from(vec![1u8; 7]);
        assert!(r.finish(short).is_err());

        let suffix = src.resolve_range(ByteRange::Suffix(3)).unwrap();
        assert_eq!(suffix.external_range(), ByteRange::Suffix(3));
        assert_eq!(
            suffix.finish(CowBytes::from(vec![9u8; 3])).unwrap().len(),
            3
        );
        assert!(suffix.finish(CowBytes::from(vec![9u8; 2])).is_err());

        let all = src.resolve_range(ByteRange::FromStart(0, None)).unwrap();
        assert_eq!(all.external_range(), ByteRange::FromStart(0, None));
        assert_eq!(all.finish(CowBytes::from(vec![])).unwrap().len(), 0);
    }

    #[test]
    fn memory_source_reads_zero_copy_slices() {
        let raw: Vec<u8> = (0u8..16).collect();
        let borrowed = ByteSource::memory(CowBytes::Borrowed(&raw));
        assert_eq!(borrowed.kind(), ByteSourceKind::Memory);
        assert!(!borrowed.is_external());
        assert_eq!(borrowed.known_len(), Some(16));
        assert_eq!(borrowed.size_held(), 16);

        let Reads::Present { slices, total_size } = borrowed
            .read_inline(
                &[
                    ByteRange::FromStart(2, Some(4)),
                    ByteRange::Suffix(3),
                    ByteRange::FromStart(12, None),
                ],
                true,
            )
            .unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(total_size, Some(16));
        assert_eq!(slices.len(), 3);
        assert!(matches!(slices[0], CowBytes::Borrowed(_)));
        assert_eq!(slices[0].as_ptr(), raw[2..].as_ptr());
        assert_eq!(slices[0].as_ref(), &[2, 3, 4, 5]);
        assert_eq!(slices[1].as_ref(), &[13, 14, 15]);
        assert_eq!(slices[2].as_ref(), &[12, 13, 14, 15]);

        // Out-of-bounds reads fail cleanly.
        assert!(
            borrowed
                .read_inline(&[ByteRange::FromStart(15, Some(2))], false)
                .is_err()
        );
        assert!(
            borrowed
                .read_inline(&[ByteRange::Suffix(17)], false)
                .is_err()
        );

        // Shared `bytes::Bytes` stays zero-copy sliced.
        let shared = bytes::Bytes::from(raw.clone());
        let src = ByteSource::memory(CowBytes::Shared(shared.clone()));
        let Reads::Present { slices, total_size } = src
            .read_inline(&[ByteRange::FromStart(5, Some(3))], false)
            .unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(total_size, None);
        assert!(matches!(slices[0], CowBytes::Shared(_)));
        assert_eq!(slices[0].as_ptr(), shared[5..].as_ptr());
        assert_eq!(slices[0].as_ref(), &[5, 6, 7]);
    }

    #[test]
    fn external_resolve_rejects_overflow() {
        let src = ByteSource::external();
        assert!(
            src.resolve_range(ByteRange::FromStart(u64::MAX, Some(1)))
                .is_err()
        );
    }

    #[test]
    fn finish_trims_zero_copy() {
        let rr = ResolvedRange {
            range: ByteRange::FromStart(0, Some(10)),
            drop_head: 2,
            drop_tail: 3,
        };
        let raw = vec![0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let trimmed = rr.finish(CowBytes::Borrowed(&raw)).unwrap();
        assert_eq!(trimmed.as_ref(), &[2, 3, 4, 5, 6]);
        assert!(matches!(trimmed, CowBytes::Borrowed(_)));
        assert_eq!(trimmed.as_ptr(), raw[2..].as_ptr());

        // Open range shorter than drop_head + drop_tail returns Err.
        let rr_open = ResolvedRange {
            range: ByteRange::FromStart(0, None),
            drop_head: 2,
            drop_tail: 3,
        };
        assert!(rr_open.finish(CowBytes::from(vec![0u8; 4])).is_err());
        assert!(
            rr_open
                .finish(CowBytes::from(vec![0u8; 5]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn strip_external_and_memory_validates_bounds_and_overflow() {
        // Memory strip slices zero-copy and rejects lengths < prefix + suffix.
        let raw: Vec<u8> = (0u8..10).collect();
        let mem = ByteSource::memory(CowBytes::Borrowed(&raw));
        let stripped = mem.strip(2, 3).unwrap();
        assert_eq!(stripped.known_len(), Some(5));
        assert_eq!(stripped.size_held(), 5);
        let Reads::Present { slices, total_size } = stripped
            .read_inline(&[ByteRange::FromStart(0, None), ByteRange::Suffix(2)], true)
            .unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(total_size, Some(5));
        assert_eq!(slices[0].as_ref(), &[2, 3, 4, 5, 6]);
        assert_eq!(slices[0].as_ptr(), raw[2..].as_ptr());
        assert_eq!(slices[1].as_ref(), &[5, 6]);
        // Exact full strip -> empty slice is valid; 1 byte more fails without underflow.
        assert_eq!(mem.strip(4, 6).unwrap().known_len(), Some(0));
        assert!(mem.strip(4, 7).is_err());
        assert!(mem.strip(u64::MAX, 1).is_err());

        // External strip resolves ranges so truncated objects fail in finish.
        let ext = ByteSource::external().strip(2, 4).unwrap();
        let r_all = ext.resolve_range(ByteRange::FromStart(0, None)).unwrap();
        assert_eq!(r_all.external_range(), ByteRange::FromStart(2, None));
        assert!(r_all.finish(CowBytes::from(vec![0u8; 3])).is_err());
        assert!(
            r_all
                .finish(CowBytes::from(vec![0u8; 4]))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            r_all
                .finish(CowBytes::from(vec![10, 11, 12, 13, 14, 15]))
                .unwrap()
                .as_ref(),
            &[10, 11]
        );

        let r_mid = ext.resolve_range(ByteRange::FromStart(1, Some(3))).unwrap();
        assert_eq!(r_mid.external_range(), ByteRange::FromStart(3, Some(7)));
        assert!(r_mid.finish(CowBytes::from(vec![0u8; 6])).is_err());
        assert_eq!(
            r_mid
                .finish(CowBytes::from(vec![3, 4, 5, 6, 7, 8, 9]))
                .unwrap()
                .as_ref(),
            &[3, 4, 5]
        );

        let r_suf = ext.resolve_range(ByteRange::Suffix(2)).unwrap();
        assert_eq!(r_suf.external_range(), ByteRange::Suffix(8));
        assert!(r_suf.finish(CowBytes::from(vec![0u8; 7])).is_err());
        assert_eq!(
            r_suf
                .finish(CowBytes::from(vec![0, 1, 2, 3, 4, 5, 6, 7]))
                .unwrap()
                .as_ref(),
            &[2, 3]
        );

        // Overflow rejection on external strip and resolve.
        assert!(ext.strip(u64::MAX, 0).is_err());
        assert!(ext.strip(0, u64::MAX).is_err());
        assert!(
            ext.resolve_range(ByteRange::FromStart(u64::MAX, None))
                .is_err()
        );
        assert!(ext.resolve_range(ByteRange::Suffix(u64::MAX)).is_err());
    }

    #[derive(Debug)]
    struct FakeRangeDecoder {
        decoded_len: u64,
        output_len: Option<usize>,
    }

    impl RangeDecoder for FakeRangeDecoder {
        fn decoded_len(&self, _encoded: &[u8]) -> Result<u64, CodecError> {
            Ok(self.decoded_len)
        }

        fn decode_ranges(
            &self,
            _encoded: &[u8],
            ranges: &[ByteRange],
        ) -> Result<SmallVec<[CowBytes<'static>; 1]>, CodecError> {
            let mut out = SmallVec::with_capacity(ranges.len());
            for &range in ranges {
                let len = self.output_len.unwrap_or_else(|| {
                    let r = range.checked_range(self.decoded_len).unwrap();
                    usize::try_from(r.end - r.start).unwrap()
                });
                let start_byte = match range {
                    ByteRange::FromStart(s, _) => s as u8,
                    ByteRange::Suffix(_) => 0,
                };
                out.push(CowBytes::from(
                    (0..len)
                        .map(|i| start_byte.wrapping_add(i as u8))
                        .collect::<Vec<_>>(),
                ));
            }
            Ok(out)
        }
    }

    #[test]
    fn range_decoded_sources_validate_lengths_and_strip() {
        let dec = |decoded_len, output_len| -> Arc<dyn RangeDecoder> {
            Arc::new(FakeRangeDecoder {
                decoded_len,
                output_len,
            })
        };
        let encoded = CowBytes::from(vec![1u8; 5]);

        assert!(
            ByteSource::range_decoded(
                encoded.clone(),
                dec(15, None),
                BytesRepresentation::FixedSize(16)
            )
            .is_err()
        );
        assert!(
            ByteSource::range_decoded(
                encoded.clone(),
                dec(17, None),
                BytesRepresentation::BoundedSize(16)
            )
            .is_err()
        );

        let src = ByteSource::range_decoded(
            encoded.clone(),
            dec(16, None),
            BytesRepresentation::FixedSize(16),
        )
        .unwrap();
        assert_eq!(src.kind(), ByteSourceKind::RangeDecoded);
        assert!(!src.is_external());
        assert_eq!(src.known_len(), Some(16));
        assert_eq!(src.size_held(), 5);

        let stripped = src.strip(2, 4).unwrap();
        assert_eq!(stripped.known_len(), Some(10));
        assert_eq!(stripped.size_held(), 5);
        let Reads::Present { slices, total_size } = stripped
            .read_inline(
                &[ByteRange::FromStart(1, Some(3)), ByteRange::Suffix(2)],
                true,
            )
            .unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(total_size, Some(10));
        assert_eq!(slices[0].as_ref(), &[3, 4, 5]);
        assert_eq!(slices[1].as_ref(), &[10, 11]);
        assert!(
            stripped
                .read_inline(&[ByteRange::FromStart(9, Some(2))], false)
                .is_err()
        );
        assert!(src.strip(10, 7).is_err());

        let bad = ByteSource::range_decoded(
            encoded,
            dec(16, Some(1)),
            BytesRepresentation::FixedSize(16),
        )
        .unwrap();
        assert!(
            bad.read_inline(&[ByteRange::FromStart(0, Some(3))], false)
                .is_err()
        );
    }

    #[test]
    fn interval_across_all_source_kinds_and_strip_composition() {
        // 1. ExternalOpen -> ExternalKnown -> nested interval -> strip
        let ext = ByteSource::external().strip(2, 4).unwrap();
        let win = ext.interval(10, 20).unwrap();
        assert_eq!(win.kind(), ByteSourceKind::External);
        assert!(win.is_external());
        assert_eq!(win.known_len(), Some(20));
        assert_eq!(win.size_held(), 0);
        // Logical [3..8) -> root [2 + 10 + 3, len = 5 + 4 tail)
        let r = win.resolve_range(ByteRange::FromStart(3, Some(5))).unwrap();
        assert_eq!(r.external_range(), ByteRange::FromStart(15, Some(9)));
        let finished = r
            .finish(CowBytes::from(vec![0, 1, 2, 3, 4, 90, 91, 92, 93]))
            .unwrap();
        assert_eq!(finished.as_ref(), &[0, 1, 2, 3, 4]);
        // Suffix(3) inside known window [0..20) -> logical [17..20) -> root [29, len = 3 + 4)
        let r_suf = win.resolve_range(ByteRange::Suffix(3)).unwrap();
        assert_eq!(r_suf.external_range(), ByteRange::FromStart(29, Some(7)));

        // Nested interval + strip on ExternalKnown preserves tail and catches truncation
        let sub = win.interval(4, 12).unwrap();
        assert_eq!(sub.known_len(), Some(12));
        let sub_stripped = sub.strip(1, 3).unwrap();
        assert_eq!(sub_stripped.known_len(), Some(8));
        // Logical whole [0..8): offset = 2 + 10 + 4 + 1 = 17, tail = 4 + 3 = 7, fetch len = 8 + 7 = 15
        let r_whole = sub_stripped
            .resolve_range(ByteRange::FromStart(0, None))
            .unwrap();
        assert_eq!(r_whole.external_range(), ByteRange::FromStart(17, Some(15)));
        // Truncated response (missing 1 byte of stripped suffix) fails
        assert!(r_whole.finish(CowBytes::from(vec![0u8; 14])).is_err());
        let ok = r_whole
            .finish(CowBytes::from((0u8..15).collect::<Vec<_>>()))
            .unwrap();
        assert_eq!(ok.as_ref(), &[0, 1, 2, 3, 4, 5, 6, 7]);

        // Zero-length interval succeeds
        let empty = win.interval(20, 0).unwrap();
        assert_eq!(empty.known_len(), Some(0));
        let r_empty = empty.resolve_range(ByteRange::FromStart(0, None)).unwrap();
        assert_eq!(r_empty.external_range(), ByteRange::FromStart(32, Some(4)));
        assert_eq!(
            r_empty.finish(CowBytes::from(vec![0u8; 4])).unwrap().len(),
            0
        );

        // OOB and overflow errors on external sources
        assert!(win.interval(15, 6).is_err());
        assert!(win.interval(u64::MAX, 1).is_err());
        assert!(ext.interval(u64::MAX - 5, 4).is_err());
        assert!(ext.interval(0, u64::MAX - 5).is_err());
        assert!(sub.strip(7, 6).is_err());

        // 2. Memory: zero-copy slicing for Borrowed and Shared
        let backing = vec![10u8, 11, 12, 13, 14, 15, 16, 17];
        let mem_b = ByteSource::memory(CowBytes::Borrowed(&backing));
        let mem_sub = mem_b.interval(2, 4).unwrap();
        assert_eq!(mem_sub.known_len(), Some(4));
        assert_eq!(mem_sub.size_held(), 4);
        assert_eq!(mem_sub.as_memory().unwrap().as_ref(), &[12, 13, 14, 15]);
        assert_eq!(
            mem_sub.as_memory().unwrap().as_ptr(),
            backing[2..6].as_ptr()
        );
        assert!(mem_sub.interval(3, 2).is_err());

        let mem_s = ByteSource::memory(CowBytes::from(backing.clone()));
        let mem_s_sub = mem_s.interval(1, 3).unwrap();
        assert_eq!(mem_s_sub.as_memory().unwrap().as_ref(), &[11, 12, 13]);
        assert_eq!(
            mem_s_sub.as_memory().unwrap().as_ptr(),
            mem_s.as_memory().unwrap()[1..4].as_ptr()
        );

        // 3. RangeDecoded interval + nested interval
        let rd = ByteSource::range_decoded(
            CowBytes::from(vec![1u8; 5]),
            Arc::new(FakeRangeDecoder {
                decoded_len: 32,
                output_len: None,
            }),
            BytesRepresentation::FixedSize(32),
        )
        .unwrap();
        let rd_sub = rd.interval(6, 10).unwrap().interval(2, 4).unwrap();
        assert_eq!(rd_sub.known_len(), Some(4));
        assert!(rd_sub.as_memory().is_none());
        let Reads::Present { slices, .. } = rd_sub
            .read_inline(&[ByteRange::FromStart(0, None)], false)
            .unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(slices[0].as_ref(), &[8, 9, 10, 11]);
        assert!(rd_sub.interval(3, 2).is_err());

        // 4. Untransformed external classification and total-size resolution
        assert!(ByteSource::external().is_untransformed_external());
        assert!(!ext.is_untransformed_external());
        assert!(!win.is_untransformed_external());
        assert!(!mem_b.is_untransformed_external());
        assert!(!rd.is_untransformed_external());

        assert_eq!(ByteSource::external().resolve_total_size(100).unwrap(), 100);
        assert_eq!(ext.resolve_total_size(100).unwrap(), 94);
        assert_eq!(ext.resolve_total_size(6).unwrap(), 0);
        assert!(ext.resolve_total_size(5).is_err());
        // `win` is `ext.interval(10, 20)` -> offset=12, len=20, tail=4 -> min_root=36.
        assert_eq!(win.resolve_total_size(36).unwrap(), 20);
        assert_eq!(win.resolve_total_size(100).unwrap(), 20);
        assert!(win.resolve_total_size(35).is_err());
        assert_eq!(mem_sub.resolve_total_size(0).unwrap(), 4);
        assert_eq!(rd_sub.resolve_total_size(0).unwrap(), 4);

        // 5. Missing source
        let missing = ByteSource::missing();
        assert_eq!(missing.kind(), ByteSourceKind::Missing);
        assert!(!missing.is_external());
        assert_eq!(missing.known_len(), None);
        assert_eq!(missing.size_held(), 0);
        assert!(missing.as_memory().is_none());
        assert_eq!(
            missing.interval(0, 10).unwrap().kind(),
            ByteSourceKind::Missing
        );
        assert_eq!(missing.strip(2, 4).unwrap().kind(), ByteSourceKind::Missing);
        assert!(matches!(
            missing
                .read_inline(&[ByteRange::FromStart(0, None)], true)
                .unwrap(),
            Reads::Missing
        ));
    }
}
