//! Byte sources of planned tasks and their window algebra.

use std::marker::PhantomData;

use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};

use crate::{CodecError, CowBytes};

/// Inspectable root kind of a [`ByteSource`] for built-in and external drivers.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ByteSourceKind {
    /// Bytes reside in external storage addressed by the driver.
    External,
}

/// A window over a root byte source.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Window {
    /// The root without its first `prefix` and last `suffix` bytes, where the root length is unknown.
    Open { prefix: u64, suffix: u64 },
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

/// A window over an external (or, in later extensions, in-memory) byte stream.
///
/// Cheap to clone: windows are represented as plain `u64` bounds.
#[derive(Clone, Debug)]
pub struct ByteSource<'a> {
    window: Window,
    _marker: PhantomData<&'a [u8]>,
}

impl ByteSource<'_> {
    /// Construct a byte source representing all bytes of an external storage object.
    #[must_use]
    pub const fn external() -> Self {
        Self {
            window: Window::Open {
                prefix: 0,
                suffix: 0,
            },
            _marker: PhantomData,
        }
    }

    /// Return the root kind of this source.
    #[must_use]
    pub const fn kind(&self) -> ByteSourceKind {
        ByteSourceKind::External
    }

    /// Returns `true` if reads of this source require external I/O.
    #[must_use]
    pub const fn is_external(&self) -> bool {
        matches!(self.kind(), ByteSourceKind::External)
    }

    /// Return the approximate number of bytes retained in memory by this source.
    #[must_use]
    pub const fn size_held(&self) -> usize {
        0
    }

    /// Resolve a logical [`ByteRange`] in this window into an external [`ResolvedRange`].
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidByteRangeError`] if the range overflows `u64` in the root address space.
    pub fn resolve_range(&self, range: ByteRange) -> Result<ResolvedRange, CodecError> {
        let Window::Open { prefix, suffix } = self.window;
        let invalid =
            || CodecError::InvalidByteRangeError(InvalidByteRangeError::new(range, u64::MAX));
        match range {
            ByteRange::FromStart(start, None) => Ok(ResolvedRange {
                range: ByteRange::FromStart(prefix.checked_add(start).ok_or_else(invalid)?, None),
                drop_head: 0,
                drop_tail: suffix,
            }),
            ByteRange::FromStart(start, Some(length)) => {
                let start = prefix.checked_add(start).ok_or_else(invalid)?;
                let length = length
                    .checked_add(suffix)
                    .filter(|&length| start.checked_add(length).is_some())
                    .ok_or_else(invalid)?;
                Ok(ResolvedRange {
                    range: ByteRange::FromStart(start, Some(length)),
                    drop_head: 0,
                    drop_tail: suffix,
                })
            }
            ByteRange::Suffix(length) => {
                let total = prefix
                    .checked_add(length)
                    .and_then(|v| v.checked_add(suffix))
                    .ok_or_else(invalid)?;
                Ok(ResolvedRange {
                    range: ByteRange::Suffix(total),
                    drop_head: prefix,
                    drop_tail: suffix,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_source_resolve_and_finish() {
        let src = ByteSource::external();
        assert_eq!(src.kind(), ByteSourceKind::External);
        assert!(src.is_external());

        let r = src.resolve_range(ByteRange::FromStart(4, Some(3))).unwrap();
        assert_eq!(r.external_range(), ByteRange::FromStart(4, Some(3)));
        assert_eq!(
            r.finish(CowBytes::Borrowed(&[1, 2, 3])).unwrap().as_ref(),
            &[1, 2, 3]
        );
        // Short or long reads fail cleanly
        assert!(r.finish(CowBytes::Borrowed(&[1, 2])).is_err());
        assert!(r.finish(CowBytes::Borrowed(&[1, 2, 3, 4])).is_err());

        let unbounded = src.resolve_range(ByteRange::FromStart(2, None)).unwrap();
        assert_eq!(unbounded.external_range(), ByteRange::FromStart(2, None));
        assert_eq!(
            unbounded
                .finish(CowBytes::Borrowed(&[9, 8]))
                .unwrap()
                .as_ref(),
            &[9, 8]
        );

        let suffix = src.resolve_range(ByteRange::Suffix(2)).unwrap();
        assert_eq!(suffix.external_range(), ByteRange::Suffix(2));
        assert_eq!(
            suffix.finish(CowBytes::Borrowed(&[7, 6])).unwrap().as_ref(),
            &[7, 6]
        );
        assert!(suffix.finish(CowBytes::Borrowed(&[7])).is_err());
    }

    #[test]
    fn external_source_rejects_overflow() {
        let src = ByteSource::external();
        assert!(matches!(
            src.resolve_range(ByteRange::FromStart(u64::MAX, Some(1))),
            Err(CodecError::InvalidByteRangeError(_))
        ));
        assert!(matches!(
            src.resolve_range(ByteRange::FromStart(1, Some(u64::MAX))),
            Err(CodecError::InvalidByteRangeError(_))
        ));
        assert!(
            src.resolve_range(ByteRange::FromStart(u64::MAX, Some(0)))
                .is_ok()
        );
    }
}
