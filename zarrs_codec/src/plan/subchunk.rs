//! Planned retrieval and location of encoded subchunks.

use std::num::NonZeroU64;
use std::sync::Arc;

use bytes::Bytes;
use zarrs_byte_range::ByteRange;
use zarrs_chunk_grid::ArrayIndices;
use zarrs_metadata::ChunkShape;

use super::{ByteSource, Outcome, Reads, Task, TaskValue};
use crate::{ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes};

/// The encoded bytes of a subchunk and its shape in the encoded domain of the subchunk codec.
///
/// Decode [`bytes`](Self::bytes) with the subchunk codec at the level the subchunk was retrieved
/// from ([`ArrayToBytesCodecSubchunkingTraits::subchunk_codec_at_level`](crate::ArrayToBytesCodecSubchunkingTraits::subchunk_codec_at_level)),
/// passing [`shape`](Self::shape), or decode directly into the array domain with
/// [`ArrayToBytesCodecSubchunkingTraits::decode_subchunk`](crate::ArrayToBytesCodecSubchunkingTraits::decode_subchunk).
///
/// The bytes are in the *encoded domain* of the codec that created the subchunk, which is not
/// necessarily the domain of the array they were retrieved from. If the array has array-to-array
/// codecs, decoding with the raw subchunk codec yields array bytes that those codecs have yet to
/// decode:
/// - the values are in the data type of the subchunk codec, which may differ from the data type of
///   the array (e.g. with a `cast_value` codec), and
/// - the elements are ordered by [`shape`](Self::shape), which may differ in extent or
///   dimensionality from the shape of the subchunk in the array's subchunk grid (e.g. with a
///   `transpose`, `reshape`, or `squeeze` codec).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedSubchunk {
    bytes: Bytes,
    shape: ChunkShape,
}

impl EncodedSubchunk {
    /// Create a new [`EncodedSubchunk`].
    ///
    /// `shape` must be the shape of the subchunk in the encoded domain of the codec that created
    /// it.
    #[must_use]
    pub fn new(bytes: Bytes, shape: ChunkShape) -> Self {
        Self { bytes, shape }
    }

    /// Return the encoded bytes of the subchunk.
    #[must_use]
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Return the shape of the subchunk in the encoded domain of its subchunk codec.
    #[must_use]
    pub fn shape(&self) -> &[NonZeroU64] {
        &self.shape
    }

    /// Consume this [`EncodedSubchunk`] and return its encoded bytes.
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.bytes
    }

    /// Consume this [`EncodedSubchunk`] and return its encoded bytes and shape.
    #[must_use]
    pub fn into_parts(self) -> (Bytes, ChunkShape) {
        (self.bytes, self.shape)
    }
}

/// The location of an encoded subchunk within the encoded bytes of a chunk.
///
/// Returned in [`TaskValue::SubchunkLocation`] by
/// [`ArrayToBytesCodecTraits::plan_locate_subchunk`].
#[derive(Debug)]
pub struct SubchunkLocation<'a> {
    /// The byte source covering the encoded bytes of the subchunk.
    pub source: ByteSource<'a>,
    /// The shape of the subchunk in the encoded domain of its subchunk codec.
    pub shape: ChunkShape,
    /// The coordinates of the located element relative to the subchunk (in the encoded domain).
    pub element_indices: ArrayIndices,
}

/// Convert a [`CowBytes`] into an owned [`Bytes`] without copying when already shared.
#[inline]
pub(crate) fn cow_bytes_into_bytes(bytes: CowBytes<'_>) -> Bytes {
    match bytes {
        CowBytes::Shared(bytes) => bytes,
        CowBytes::Borrowed(slice) => Bytes::copy_from_slice(slice),
    }
}

/// Plan retrieving the encoded subchunk at `level` that contains `element_indices` of a chunk of
/// `shape` encoded with `codec`.
///
/// The subchunk is located via [`ArrayToBytesCodecTraits::plan_locate_subchunk`], reading only the
/// metadata/indexes along the way, and then its encoded bytes are read from the located
/// [`ByteSource`].
///
/// The task yields [`TaskValue::EncodedSubchunk`], carrying [`None`] if the chunk or subchunk is
/// not stored.
///
/// # Errors
/// Returns [`CodecError::UnsupportedEncodedSubchunk`] if `codec` does not support encoded
/// subchunks at `level`, or a [`CodecError`] if `element_indices` are out of bounds of `shape`.
pub fn plan_retrieve_encoded_subchunk<'a>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'a>,
    shape: &[NonZeroU64],
    level: usize,
    element_indices: &[u64],
    options: &CodecOptions,
) -> Result<Task<'a>, CodecError> {
    let locate = codec.plan_locate_subchunk(source, shape, level, element_indices, options)?;
    Ok(locate.then(|value, _ctx| {
        let TaskValue::SubchunkLocation(location) = value else {
            return Err(CodecError::Other(format!(
                "plan_locate_subchunk returned unexpected value: {value:?}"
            )));
        };
        let Some(location) = location else {
            return Ok(Outcome::Value(TaskValue::EncodedSubchunk(None)));
        };
        let SubchunkLocation {
            source,
            shape,
            element_indices: _,
        } = *location;
        Ok(Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, _ctx| {
                let subchunk = match reads {
                    Reads::Missing => None,
                    Reads::Present { mut slices, .. } => slices
                        .pop()
                        .map(|bytes| EncodedSubchunk::new(cow_bytes_into_bytes(bytes), shape)),
                };
                Ok(Outcome::Value(TaskValue::EncodedSubchunk(subchunk)))
            },
        )
        .into_outcome())
    }))
}
