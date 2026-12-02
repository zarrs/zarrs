//! Pure sans-I/O streaming and incremental encoding contracts.

use bytes::{Bytes, BytesMut};
use maybe_send_sync::{MaybeSend, MaybeSync};
use zarrs_chunk_grid::{ArrayIndices, ArraySubset};
use zarrs_metadata::ChunkShape;

use crate::plan::EncodedSubchunk;
use crate::{ArrayBytes, CodecError, ComputeResources, CowBytes, RecommendedConcurrency};

/// A zero-copy byte payload: either a single contiguous buffer or a list of non-contiguous parts.
#[derive(Clone, Debug)]
pub enum BytePayload<'a> {
    /// A single contiguous buffer.
    Single(CowBytes<'a>),
    /// A sequence of non-contiguous buffers written in order.
    Vectored(Vec<CowBytes<'a>>),
}

impl Default for BytePayload<'_> {
    #[inline]
    fn default() -> Self {
        Self::Single(CowBytes::new())
    }
}

impl<'a> BytePayload<'a> {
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
    pub fn into_static(self) -> BytePayload<'static> {
        match self {
            Self::Single(bytes) => BytePayload::Single(bytes.into_static()),
            Self::Vectored(parts) => {
                BytePayload::Vectored(parts.into_iter().map(CowBytes::into_static).collect())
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

    /// Convert into a single contiguous [`CowBytes`], copying only if `Vectored` has more than one
    /// non-empty part.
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

impl<'a> From<Vec<CowBytes<'a>>> for BytePayload<'a> {
    #[inline]
    fn from(parts: Vec<CowBytes<'a>>) -> Self {
        Self::Vectored(parts)
    }
}

/// Patch capability visible to a codec when creating a streaming or incremental encoder.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub enum PatchSupport {
    /// Patching already-written bytes is not supported.
    #[default]
    Unsupported,
    /// Patching is supported within the first `u64` bytes written.
    Prefix(u64),
    /// Patching is supported at any offset within the bytes already written.
    Anywhere,
}

impl PatchSupport {
    /// Return `true` if a patch of `len` bytes starting at `offset` is allowed.
    #[must_use]
    pub fn supports_range(self, offset: u64, len: u64) -> bool {
        match self {
            Self::Unsupported => false,
            Self::Prefix(max_prefix) => {
                offset.checked_add(len).is_some_and(|end| end <= max_prefix)
            }
            Self::Anywhere => offset.checked_add(len).is_some(),
        }
    }
}

/// Multipart streaming capabilities visible to a codec.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct StreamCapabilities {
    /// Whether and where already-written bytes can be patched before commit.
    pub patch: PatchSupport,
}

impl StreamCapabilities {
    /// Set the patch capability.
    #[must_use]
    pub const fn with_patch(mut self, patch: PatchSupport) -> Self {
        self.patch = patch;
        self
    }
}

/// Finalization output emitted by an [`IncrementalEncoder`] after all parts have been appended.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct StreamEnd<'a> {
    /// Optional trailing bytes to append before commit (e.g. a trailing shard index).
    pub suffix: Option<BytePayload<'a>>,
    /// Optional `(offset, bytes)` patches applied before commit (e.g. a leading shard index at
    /// offset 0).
    pub patches: Vec<(u64, CowBytes<'a>)>,
    /// If `true`, abort any open stream and erase any existing stored chunk instead of committing.
    pub erase_instead: bool,
}

impl<'a> StreamEnd<'a> {
    /// Return a [`StreamEnd`] requesting that any open stream be aborted and the key erased.
    #[must_use]
    pub fn erase() -> Self {
        Self {
            suffix: None,
            patches: Vec::new(),
            erase_instead: true,
        }
    }

    /// Set the trailing suffix payload.
    #[must_use]
    pub fn with_suffix(mut self, suffix: Option<BytePayload<'a>>) -> Self {
        self.suffix = suffix;
        self
    }

    /// Set the offset patches to apply before commit.
    #[must_use]
    pub fn with_patches(mut self, patches: Vec<(u64, CowBytes<'a>)>) -> Self {
        self.patches = patches;
        self
    }

    /// Set whether to erase the stored chunk instead of committing.
    #[must_use]
    pub const fn with_erase_instead(mut self, erase_instead: bool) -> Self {
        self.erase_instead = erase_instead;
        self
    }
}

/// One subchunk in a codec's streaming write schedule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedSubchunk {
    /// Subchunk indices within the chunk's subchunk grid.
    pub indices: ArrayIndices,
    /// Subset within the chunk covered by this subchunk, clipped to the chunk shape.
    pub subset: ArraySubset,
}

/// Subchunk write schedule exposed by an [`IncrementalEncoder`] for whole-chunk streaming.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubchunkPlan {
    /// Subchunks ordered according to the codec's configured write order.
    pub subchunks: Vec<PlannedSubchunk>,
    /// Whether encoded subchunks must be appended in [`subchunks`](Self::subchunks) order.
    pub ordered: bool,
}

impl SubchunkPlan {
    /// Create a new [`SubchunkPlan`].
    #[must_use]
    pub fn new(subchunks: Vec<PlannedSubchunk>, ordered: bool) -> Self {
        Self { subchunks, ordered }
    }
}

/// Pure sans-I/O stateful incremental encoder for a subchunking or container codec.
///
/// Holds only compact container metadata/index state and performs zero storage I/O.
/// Pure subchunk encoding (`&self`) is separated from index recording (`&mut self`) so callers can
/// encode batches of subchunks in parallel without holding a mutable lock.
pub trait IncrementalEncoder: core::fmt::Debug + MaybeSend + MaybeSync {
    /// Optional initial bytes to write when opening the multipart writer (e.g. a reserved header).
    fn prefix(&self) -> Option<BytePayload<'static>> {
        None
    }

    /// Required byte alignment for each appended subchunk (`1` = unaligned).
    fn part_alignment(&self) -> u64 {
        1
    }

    /// Return the shape of the subchunk at `subchunk_indices`, clipped to the chunk shape.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `subchunk_indices` has the wrong dimensionality or is out of
    /// bounds.
    fn subchunk_shape(&self, subchunk_indices: &[u64]) -> Result<ChunkShape, CodecError>;

    /// Return the subchunk write schedule for streaming a whole chunk, if supported.
    fn subchunk_plan(&self) -> Option<SubchunkPlan> {
        None
    }

    /// Return the recommended inner compute concurrency for encoding a single subchunk.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if concurrency cannot be computed.
    fn recommended_subchunk_concurrency(&self) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    /// Purely encode one subchunk at `subchunk_indices` without mutating encoder state.
    ///
    /// Returns `Ok(None)` if the subchunk is omitted (e.g. composed entirely of the fill value).
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `subchunk_indices` is invalid, `bytes` does not match the
    /// subchunk representation, or inner encoding fails.
    fn encode_subchunk(
        &self,
        subchunk_indices: &[u64],
        bytes: ArrayBytes<'_>,
        resources: &ComputeResources,
    ) -> Result<Option<BytePayload<'static>>, CodecError>;

    /// Validate a pre-encoded subchunk before appending its raw bytes at `subchunk_indices`.
    ///
    /// Codecs whose subchunk payload format is private rather than exposed as standalone
    /// [`EncodedSubchunk`] values leave the default implementation, which returns
    /// [`CodecError::UnsupportedEncodedSubchunk`].
    ///
    /// # Errors
    /// Returns [`CodecError::UnsupportedEncodedSubchunk`] if pre-encoded subchunk passthrough is
    /// unsupported, or a [`CodecError`] if `subchunk_indices` is invalid or already recorded,
    /// `encoded.shape()` does not match the expected encoded subchunk shape, or `encoded.bytes()`
    /// violates the subchunk codec's encoded representation.
    #[allow(unused_variables)]
    fn validate_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        encoded: &EncodedSubchunk,
    ) -> Result<(), CodecError> {
        Err(CodecError::UnsupportedEncodedSubchunk)
    }

    /// Record a subchunk in the in-memory container index.
    ///
    /// Pass `Some((offset, byte_len))` for an appended subchunk, or `None` for an omitted
    /// (all-fill-value) subchunk.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `subchunk_indices` is out of bounds or already recorded, or if
    /// `span` overflows or overlaps a reserved prefix.
    fn record_subchunk(
        &mut self,
        subchunk_indices: &[u64],
        span: Option<(u64, u64)>,
    ) -> Result<(), CodecError>;

    /// Finalize container metadata/index and produce [`StreamEnd`].
    ///
    /// # Errors
    /// Returns a [`CodecError`] if finalizing or encoding container metadata fails.
    fn finish(
        self: Box<Self>,
        resources: &ComputeResources,
    ) -> Result<StreamEnd<'static>, CodecError>;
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

        let borrowed = [3u8, 4];
        let vectored = BytePayload::Vectored(vec![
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
        let static_payload = vectored.into_static();
        assert_eq!(
            static_payload.into_contiguous().as_slice(),
            &[0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn patch_support_supports_range() {
        assert!(!PatchSupport::Unsupported.supports_range(0, 0));
        assert!(!PatchSupport::Unsupported.supports_range(0, 4));

        let prefix = PatchSupport::Prefix(64);
        assert!(prefix.supports_range(0, 64));
        assert!(prefix.supports_range(16, 48));
        assert!(!prefix.supports_range(0, 65));
        assert!(!prefix.supports_range(u64::MAX, 1));

        assert!(PatchSupport::Anywhere.supports_range(1024, 64));
        assert!(!PatchSupport::Anywhere.supports_range(u64::MAX, 1));
    }

    #[test]
    fn stream_capabilities_and_end() {
        let caps = StreamCapabilities::default().with_patch(PatchSupport::Prefix(128));
        assert_eq!(caps.patch, PatchSupport::Prefix(128));

        let end = StreamEnd::erase();
        assert!(end.erase_instead);
        assert!(end.suffix.is_none());
        assert!(end.patches.is_empty());

        let end = StreamEnd::default()
            .with_suffix(Some(BytePayload::from(vec![1u8, 2])))
            .with_patches(vec![(0, CowBytes::from(vec![3u8]))])
            .with_erase_instead(false);
        assert!(!end.erase_instead);
        assert_eq!(end.suffix.unwrap().len(), 2);
        assert_eq!(end.patches.len(), 1);
    }
}
