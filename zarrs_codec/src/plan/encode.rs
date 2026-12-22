//! Planned partial encoding protocol types and whole-chunk read-modify-write helpers.

use std::any::Any;
use std::num::NonZeroU64;
use std::sync::Arc;

use maybe_send_sync::{MaybeSend, MaybeSync};
use smallvec::SmallVec;
use zarrs_byte_range::ByteRange;
use zarrs_chunk_grid::Indexer;
use zarrs_metadata::ChunkShape;

use super::decode::PlanIndexer;
use super::prepare::PreparedDecoder;
use super::source::ByteSource;
use super::task::{Outcome, Task, TaskValue};
use crate::stream::BytePayload;
use crate::{
    ArrayBytes, ArrayToBytesCodec, ArrayToBytesCodecTraits, CodecError, CodecOptions,
    ComputeResources, CowBytes, update_array_bytes,
};

/// A storage mutation emitted by a planned write task.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum WriteOp<'a> {
    /// Replace the entire stored value (supports zero-copy vectored payloads).
    Set(BytePayload<'a>),
    /// Apply in-place partial updates `(offset, bytes)`.
    SetPartial(Vec<(u64, CowBytes<'a>)>),
    /// Erase the stored value.
    Erase,
}

/// Whether the target storage handle supports in-place partial byte updates.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PartialWriteMode {
    /// Store does not support in-place `set_partial`; the codec must emit [`WriteOp::Set`] or
    /// [`WriteOp::Erase`].
    FullOnly,
    /// Store supports in-place [`WriteOp::SetPartial`].
    PartialAllowed,
    /// Do not emit [`Outcome::Write`]; yield the complete encoded chunk as
    /// [`TaskValue::Payload`] or [`TaskValue::None`] when the chunk should be omitted.
    ///
    /// Used by composite codecs such as nested sharding to compose inner partial encodes in memory
    /// without decoding untouched inner subchunks.
    /// Such codecs should disable [`CodecOptions::store_empty_chunks`] if empty inner chunks are to be omitted.
    ReturnBytes,
}

impl PartialWriteMode {
    /// Returns `true` if a chunk consisting solely of the fill value should be omitted rather than stored.
    #[must_use]
    pub fn omit_empty(self, options: &CodecOptions) -> bool {
        !options.store_empty_chunks()
    }

    /// The mode for a whole-chunk rewrite: [`ReturnBytes`](Self::ReturnBytes) or [`FullOnly`](Self::FullOnly).
    #[must_use]
    pub fn whole(self) -> Self {
        if self == Self::ReturnBytes {
            Self::ReturnBytes
        } else {
            Self::FullOnly
        }
    }

    /// The outcome of omitting a chunk.
    ///
    /// This is [`Outcome::done`] in [`ReturnBytes`](Self::ReturnBytes) mode, otherwise [`WriteOp::Erase`] followed by the value from `then`.
    #[must_use]
    pub fn erased<'a>(self, then: impl FnOnce() -> TaskValue<'a>) -> Outcome<'a> {
        if self == Self::ReturnBytes {
            Outcome::done()
        } else {
            Outcome::write([WriteOp::Erase], then())
        }
    }

    /// The outcome of storing the complete encoded chunk `payload`.
    ///
    /// This is [`TaskValue::Payload`] in [`ReturnBytes`](Self::ReturnBytes) mode, otherwise [`WriteOp::Set`] followed by the value from `then`.
    #[must_use]
    pub fn encoded<'a>(
        self,
        payload: BytePayload<'a>,
        then: impl FnOnce() -> TaskValue<'a>,
    ) -> Outcome<'a> {
        if self == Self::ReturnBytes {
            Outcome::Value(TaskValue::Payload(payload))
        } else {
            Outcome::write([WriteOp::Set(payload)], then())
        }
    }
}

/// Codec-private state persisted across sequential partial encodes on a single handle
/// (e.g. a cached shard index and known stored byte length).
pub trait PartialEncodeStateTraits: core::fmt::Debug + MaybeSend + MaybeSync + 'static {
    /// Approximate bytes retained in memory by this state.
    fn size_held(&self) -> usize {
        0
    }

    /// Return a reusable [`PreparedDecoder`] view over this state, if available.
    ///
    /// When provided, reads and `local_subchunk_grids` through a partial encoder reuse cached
    /// metadata without re-reading it from storage.
    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        None
    }
}

trait ErasedEncodeState: core::fmt::Debug + MaybeSend + MaybeSync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
    fn size_held(&self) -> usize;
    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>>;
}

impl<T: PartialEncodeStateTraits> ErasedEncodeState for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn size_held(&self) -> usize {
        PartialEncodeStateTraits::size_held(self)
    }

    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        PartialEncodeStateTraits::prepared_decoder(self)
    }
}

/// Opaque reusable state persisted across sequential partial encodes on a single handle.
#[derive(Debug)]
pub struct PartialEncodeState(Box<dyn ErasedEncodeState>);

impl PartialEncodeState {
    /// Wrap codec-specific state into a [`PartialEncodeState`].
    #[must_use]
    pub fn new<T: PartialEncodeStateTraits>(state: T) -> Self {
        Self(Box::new(state))
    }

    /// Return whether the underlying concrete state has type `T`.
    #[must_use]
    pub fn is<T: 'static>(&self) -> bool {
        self.0.as_any().is::<T>()
    }

    /// Borrow the underlying concrete state if it has type `T`.
    #[must_use]
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.0.as_any().downcast_ref()
    }

    /// Mutably borrow the underlying concrete state if it has type `T`.
    #[must_use]
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.0.as_any_mut().downcast_mut()
    }

    /// Take ownership of the underlying concrete state if it has type `T`.
    #[must_use]
    pub fn downcast<T: 'static>(self) -> Option<Box<T>> {
        self.0.into_any().downcast::<T>().ok()
    }

    /// Return the approximate number of bytes retained in memory by this state.
    #[must_use]
    pub fn size_held(&self) -> usize {
        self.0.size_held()
    }

    /// Return a reusable [`PreparedDecoder`] view over this state, if available.
    #[must_use]
    pub fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        self.0.prepared_decoder()
    }
}

/// A planned request to partially encode elements of a chunk.
#[derive(Debug)]
pub struct PartialEncodeRequest<'a> {
    /// Which elements of the chunk to update.
    pub indexer: PlanIndexer<'a>,
    /// Replacement element values ordered according to `indexer`.
    pub bytes: ArrayBytes<'a>,
    /// Optional state persisted from a previous partial encode on the same handle.
    pub state: Option<PartialEncodeState>,
    /// Whether the target storage handle supports in-place partial writes.
    pub mode: PartialWriteMode,
}

/// How an array-to-array codec maps a partial encode request onto its encoded (inner) array.
#[derive(Debug)]
pub enum ArrayToArrayEncodePlan<'a> {
    /// Safe default: read and decode the entire chunk, update the selected elements, and re-encode
    /// the whole chunk.
    Unmapped(PlanIndexer<'a>),
    /// Forward the mapped element selection and unchanged element bytes directly to the inner codec.
    PassThrough(PlanIndexer<'a>),
    /// Run this codec's [`ArrayToArrayCodecTraits::encode`](crate::ArrayToArrayCodecTraits::encode)
    /// on the update bytes with `fragment_shape`, then forward the encoded bytes with
    /// `encoded_indexer` to the inner codec.
    Transform {
        /// Element selection in the encoded array.
        encoded_indexer: PlanIndexer<'a>,
        /// Decoded shape of the fragment to pass to `encode`.
        fragment_shape: ChunkShape,
    },
}

/// Plan a partial encode request for an elementwise fixed-size array-to-array codec whose encoded
/// elements depend only on the corresponding decoded elements at the same coordinates.
///
/// Validates `indexer` against `shape`, returning [`ArrayToArrayEncodePlan::Transform`] with 1D
/// fragment shape `[num_elements]` for non-empty selections and
/// [`ArrayToArrayEncodePlan::PassThrough`] for empty selections.
///
/// # Errors
/// Returns a [`CodecError`] if `indexer` is invalid for `shape`.
pub fn plan_elementwise_encode_request<'a>(
    shape: &[NonZeroU64],
    indexer: PlanIndexer<'a>,
) -> Result<ArrayToArrayEncodePlan<'a>, CodecError> {
    indexer.validate(shape)?;
    let Some(num_elements) = NonZeroU64::new(indexer.as_indexer().len()) else {
        return Ok(ArrayToArrayEncodePlan::PassThrough(indexer));
    };
    Ok(ArrayToArrayEncodePlan::Transform {
        encoded_indexer: indexer,
        fragment_shape: vec![num_elements],
    })
}

/// Decode the `encoded` chunk of `shape` with `codec` (or construct the fill value if [`None`]),
/// and update the elements selected by `indexer` to `bytes`.
///
/// # Errors
/// Returns a [`CodecError`] if decoding fails or `indexer`/`bytes` are incompatible with `shape`
/// and `codec`.
pub fn decode_and_update<'a>(
    codec: &dyn ArrayToBytesCodecTraits,
    encoded: Option<CowBytes<'_>>,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    bytes: &ArrayBytes<'_>,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<ArrayBytes<'a>, CodecError> {
    let num_elements = shape
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
        .ok_or("chunk element count overflows u64")?;
    let chunk = match encoded {
        Some(encoded) => {
            let decoded = codec.decode(encoded, shape, options, resources)?;
            decoded.validate(num_elements, codec.data_type())?;
            decoded
        }
        None => {
            let fill_value = codec.fill_value().ok_or(CodecError::UndefinedFillValue)?;
            ArrayBytes::new_fill_value(codec.data_type(), num_elements, fill_value)?
        }
    };
    let updated = update_array_bytes(
        chunk,
        bytemuck::must_cast_slice(shape),
        indexer,
        bytes,
        codec.data_type(),
    )?;
    Ok(updated.into_owned())
}

/// Encode `bytes` for a chunk of `shape` and emit [`WriteOp::Set`] (or [`TaskValue::Payload`] when
/// `mode` is [`PartialWriteMode::ReturnBytes`]), or emit [`WriteOp::Erase`] (or [`Outcome::done`]
/// in [`PartialWriteMode::ReturnBytes`]) if `bytes` consists solely of the fill value and empty
/// chunks are omitted.
///
/// # Errors
/// Returns a [`CodecError`] if encoding fails.
pub fn encode_or_erase<'a>(
    codec: &dyn ArrayToBytesCodecTraits,
    bytes: ArrayBytes<'a>,
    shape: &[NonZeroU64],
    mode: PartialWriteMode,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<Outcome<'a>, CodecError> {
    if mode.omit_empty(options)
        && codec
            .fill_value()
            .is_some_and(|fill| bytes.is_fill_value(fill))
    {
        return Ok(mode.erased(|| TaskValue::None));
    }
    let encoded = codec.encode(bytes, shape, options, resources)?;
    Ok(mode.encoded(BytePayload::Single(encoded), || TaskValue::None))
}

/// Default partial encode plan: whole-chunk read-modify-write, skipping the read when
/// `request.indexer` covers the entire chunk.
///
/// Erases the chunk when the resulting chunk consists solely of the fill value and
/// `!options.store_empty_chunks()` (or omits it as [`TaskValue::None`] in
/// [`PartialWriteMode::ReturnBytes`]).
///
/// # Errors
/// Returns a [`CodecError`] if `request.indexer` or `request.bytes` is invalid for `shape` and
/// `codec`.
pub fn plan_partial_encode_whole<'a>(
    codec: ArrayToBytesCodec,
    source: ByteSource<'a>,
    shape: &[NonZeroU64],
    request: PartialEncodeRequest<'a>,
    options: &CodecOptions,
) -> Result<Task<'a>, CodecError> {
    request.indexer.validate(shape)?;
    request
        .bytes
        .validate(request.indexer.as_indexer().len(), codec.data_type())?;

    let whole = request.indexer.is_whole(shape);
    let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
    let options = *options;
    let mode = request.mode;
    if whole {
        let bytes = request.bytes;
        return Ok(Task::compute(move |ctx| {
            encode_or_erase(
                &*codec,
                bytes,
                &shape_small,
                mode,
                &options,
                ctx.resources(),
            )
        }));
    }

    let PartialEncodeRequest { indexer, bytes, .. } = request;
    Ok(Task::read(
        source,
        [ByteRange::FromStart(0, None)],
        move |reads, ctx| {
            let encoded = reads.into_single()?;
            let updated = decode_and_update(
                &*codec,
                encoded,
                &shape_small,
                indexer.as_indexer(),
                &bytes,
                &options,
                ctx.resources(),
            )?;
            encode_or_erase(
                &*codec,
                updated,
                &shape_small,
                mode,
                &options,
                ctx.resources(),
            )
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Eq, PartialEq)]
    struct DummyState(u64);

    impl PartialEncodeStateTraits for DummyState {
        fn size_held(&self) -> usize {
            size_of::<u64>()
        }
    }

    #[test]
    fn partial_encode_state_downcast_and_size() {
        let mut state = PartialEncodeState::new(DummyState(42));
        assert_eq!(state.size_held(), size_of::<u64>());
        assert!(state.prepared_decoder().is_none());
        assert!(state.is::<DummyState>());
        assert!(!state.is::<u32>());
        assert_eq!(state.downcast_ref::<DummyState>(), Some(&DummyState(42)));
        assert_eq!(state.downcast_ref::<u32>(), None);

        state.downcast_mut::<DummyState>().unwrap().0 = 99;
        let boxed = state.downcast::<DummyState>().unwrap();
        assert_eq!(*boxed, DummyState(99));

        assert!(
            PartialEncodeState::new(DummyState(1))
                .downcast::<u32>()
                .is_none()
        );
    }
}
