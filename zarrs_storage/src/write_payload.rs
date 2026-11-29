//! Non-contiguous write payloads for zero-copy vectored writes.

use bytes::{Bytes, BytesMut};
use cowbytes::CowBytes;

/// A zero-copy write payload: either a single contiguous buffer or a list of non-contiguous parts.
///
/// Maps directly to vectored filesystem writes (`writev`) and multi-buffer object store payloads
/// without concatenation copies.
#[derive(Clone, Debug)]
pub enum WritePayload<'a> {
    /// A single contiguous buffer.
    Single(CowBytes<'a>),
    /// A sequence of non-contiguous buffers written in order.
    Vectored(Vec<CowBytes<'a>>),
}

impl Default for WritePayload<'_> {
    #[inline]
    fn default() -> Self {
        Self::Single(CowBytes::new())
    }
}

impl<'a> WritePayload<'a> {
    /// Return the total length in bytes across all parts.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(bytes) => bytes.len(),
            Self::Vectored(parts) => parts
                .iter()
                .map(CowBytes::len)
                .fold(0usize, usize::saturating_add),
        }
    }

    /// Return `true` if the payload contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Single(bytes) => bytes.is_empty(),
            Self::Vectored(parts) => parts.iter().all(CowBytes::is_empty),
        }
    }

    /// Convert into a `'static` payload, copying only borrowed slices.
    #[must_use]
    pub fn into_static(self) -> WritePayload<'static> {
        match self {
            Self::Single(bytes) => WritePayload::Single(bytes.into_static()),
            Self::Vectored(parts) => {
                WritePayload::Vectored(parts.into_iter().map(CowBytes::into_static).collect())
            }
        }
    }

    /// Iterate over non-empty contiguous byte slices without copying.
    pub fn slices(&self) -> impl Iterator<Item = &[u8]> {
        let parts = match self {
            Self::Single(bytes) => std::slice::from_ref(bytes),
            Self::Vectored(parts) => parts.as_slice(),
        };
        parts
            .iter()
            .map(CowBytes::as_slice)
            .filter(|s| !s.is_empty())
    }

    /// Convert into a single contiguous [`CowBytes`], copying only if `Vectored` has more than one non-empty part.
    #[must_use]
    pub fn into_contiguous(self) -> CowBytes<'a> {
        match self {
            Self::Single(bytes) => bytes,
            Self::Vectored(mut parts) => {
                parts.retain(|p| !p.is_empty());
                match parts.len() {
                    0 => CowBytes::new(),
                    1 => parts.into_iter().next().unwrap_or_default(),
                    _ => {
                        let total_len = parts
                            .iter()
                            .map(CowBytes::len)
                            .fold(0usize, usize::saturating_add);
                        let mut buf = BytesMut::with_capacity(total_len);
                        for part in parts {
                            buf.extend_from_slice(&part);
                        }
                        CowBytes::Shared(buf.freeze())
                    }
                }
            }
        }
    }
}

impl<'a> From<CowBytes<'a>> for WritePayload<'a> {
    #[inline]
    fn from(bytes: CowBytes<'a>) -> Self {
        Self::Single(bytes)
    }
}

impl From<Vec<u8>> for WritePayload<'static> {
    #[inline]
    fn from(bytes: Vec<u8>) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

impl From<Bytes> for WritePayload<'static> {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

impl<'a> From<&'a [u8]> for WritePayload<'a> {
    #[inline]
    fn from(bytes: &'a [u8]) -> Self {
        Self::Single(CowBytes::from(bytes))
    }
}

impl<'a> From<Vec<CowBytes<'a>>> for WritePayload<'a> {
    #[inline]
    fn from(parts: Vec<CowBytes<'a>>) -> Self {
        Self::Vectored(parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_payload_single_and_vectored() {
        let single = WritePayload::from(&b"hello"[..]);
        assert_eq!(single.len(), 5);
        assert!(!single.is_empty());
        assert_eq!(single.slices().collect::<Vec<_>>(), vec![b"hello"]);
        assert_eq!(single.clone().into_contiguous().as_slice(), b"hello");

        let empty = WritePayload::default();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(empty.slices().next().is_none());

        let borrowed = [3u8, 4];
        let vectored = WritePayload::Vectored(vec![
            CowBytes::from(vec![0u8, 1]),
            CowBytes::new(),
            CowBytes::from(Bytes::from_static(&[2])),
            CowBytes::from(&borrowed[..]),
        ]);
        assert_eq!(vectored.len(), 5);
        assert!(!vectored.is_empty());
        assert_eq!(
            vectored.slices().collect::<Vec<_>>(),
            vec![&[0u8, 1][..], &[2][..], &[3, 4][..]]
        );
        assert_eq!(
            vectored.clone().into_contiguous().as_slice(),
            &[0, 1, 2, 3, 4]
        );
        let static_payload: WritePayload<'static> = vectored.into_static();
        assert_eq!(
            static_payload.into_contiguous().as_slice(),
            &[0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn write_payload_into_contiguous_zero_copy_for_single_non_empty_part() {
        let shared = Bytes::from(vec![10u8, 20, 30]);
        let ptr = shared.as_ptr();
        let payload = WritePayload::Vectored(vec![
            CowBytes::new(),
            CowBytes::from(shared),
            CowBytes::new(),
        ]);
        let contiguous = payload.into_contiguous();
        assert_eq!(contiguous.as_ptr(), ptr);
        assert_eq!(contiguous.as_slice(), &[10, 20, 30]);

        let all_empty = WritePayload::Vectored(vec![CowBytes::new(), CowBytes::new()]);
        assert!(all_empty.is_empty());
        assert!(all_empty.into_contiguous().is_empty());
    }
}
