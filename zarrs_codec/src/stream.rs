//! Encoded byte payloads.

use bytes::Bytes;

use crate::CowBytes;

/// A zero-copy encoded byte payload.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum BytePayload<'a> {
    /// A single contiguous buffer.
    Single(CowBytes<'a>),
    // TODO: vectored writes for sharding (avoid concatenating subchunks).
    // /// A sequence of non-contiguous buffers written in order.
    // Vectored(Vec<CowBytes<'a>>),
}

impl Default for BytePayload<'_> {
    #[inline]
    fn default() -> Self {
        Self::Single(CowBytes::new())
    }
}

impl<'a> BytePayload<'a> {
    /// Return the total length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(bytes) => bytes.len(),
        }
    }

    /// Return `true` if the payload contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Single(bytes) => bytes.is_empty(),
        }
    }

    /// Convert into a `'static` payload, copying only borrowed slices.
    #[must_use]
    pub fn into_static(self) -> BytePayload<'static> {
        match self {
            Self::Single(bytes) => BytePayload::Single(bytes.into_static()),
        }
    }

    /// Iterate over non-empty contiguous byte slices without copying.
    pub fn slices(&self) -> impl Iterator<Item = &[u8]> {
        let parts = match self {
            Self::Single(bytes) => std::slice::from_ref(bytes),
        };
        parts
            .iter()
            .map(CowBytes::as_slice)
            .filter(|s| !s.is_empty())
    }

    /// Convert into a single contiguous [`CowBytes`] without copying.
    #[must_use]
    pub fn into_contiguous(self) -> CowBytes<'a> {
        match self {
            Self::Single(bytes) => bytes,
        }
    }
}

impl<'a> From<CowBytes<'a>> for BytePayload<'a> {
    #[inline]
    fn from(bytes: CowBytes<'a>) -> Self {
        Self::Single(bytes)
    }
}

impl From<Vec<u8>> for BytePayload<'static> {
    #[inline]
    fn from(bytes: Vec<u8>) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

impl From<Bytes> for BytePayload<'static> {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

impl<'a> From<&'a [u8]> for BytePayload<'a> {
    #[inline]
    fn from(bytes: &'a [u8]) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_payload_operations() {
        let single = BytePayload::from(&b"abc"[..]);
        assert_eq!(single.len(), 3);
        assert!(!single.is_empty());
        assert_eq!(single.slices().collect::<Vec<_>>(), vec![b"abc"]);
        assert_eq!(single.clone().into_contiguous().as_slice(), b"abc");

        let empty = BytePayload::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(empty.slices().next().is_none());
    }
}
