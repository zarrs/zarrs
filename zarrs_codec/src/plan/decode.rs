//! Decode requests, indexers, targets, and whole-chunk planned decoding helpers.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::Arc;

use smallvec::SmallVec;
use zarrs_byte_range::ByteRange;
use zarrs_chunk_grid::{ArraySubset, Indexer, IndexerError};
use zarrs_data_type::{DataType, FillValue};

use super::source::ByteSource;
use super::target::{OwnedFixedTarget, SubdividedTarget};
use super::task::{Outcome, Task, TaskValue};
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodec, ArrayToBytesCodecDecodeIntoExt,
    ArrayToBytesCodecTraits, BytesDecodeInput, CodecError, CodecOptions, ComputeResources,
    InvalidNumberOfElementsError, copy_fill_value_into, decode_into_array_bytes_target,
};

/// The elements selected by a planned decode request.
#[derive(Clone)]
pub enum PlanIndexer<'a> {
    /// A borrowed indexer.
    Borrowed(&'a dyn Indexer),
    /// An owned [`ArraySubset`].
    Subset(ArraySubset),
    /// A shared dynamic indexer.
    Shared(Arc<dyn Indexer>),
}

impl std::fmt::Debug for PlanIndexer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanIndexer")
            .field("output_shape", &self.as_indexer().output_shape())
            .finish_non_exhaustive()
    }
}

impl<'a> PlanIndexer<'a> {
    /// Return a reference to the underlying [`Indexer`].
    #[must_use]
    pub fn as_indexer(&self) -> &(dyn Indexer + 'a) {
        match self {
            Self::Borrowed(indexer) => *indexer,
            Self::Subset(subset) => subset,
            Self::Shared(indexer) => indexer.as_ref(),
        }
    }

    /// Returns `true` if this indexer selects every element of a chunk with `shape` in C order.
    #[must_use]
    pub fn is_whole(&self, shape: &[NonZeroU64]) -> bool {
        is_whole_chunk(self.as_indexer(), shape)
    }

    /// Validate that this indexer is compatible with and in bounds of a chunk with `shape`.
    ///
    /// # Errors
    /// Returns [`IndexerError`] if dimensionality mismatches or any index is out of bounds.
    pub fn validate(&self, shape: &[NonZeroU64]) -> Result<(), IndexerError> {
        let shape_u64 = bytemuck::must_cast_slice(shape);
        match self {
            Self::Subset(subset) if subset.covers_array(shape_u64) => Ok(()),
            _ => self.as_indexer().validate(shape_u64),
        }
    }
}

impl<'a> Deref for PlanIndexer<'a> {
    type Target = dyn Indexer + 'a;

    fn deref(&self) -> &Self::Target {
        self.as_indexer()
    }
}

impl From<ArraySubset> for PlanIndexer<'_> {
    fn from(subset: ArraySubset) -> Self {
        Self::Subset(subset)
    }
}

impl<'a> From<&'a dyn Indexer> for PlanIndexer<'a> {
    fn from(indexer: &'a dyn Indexer) -> Self {
        Self::Borrowed(indexer)
    }
}

impl From<Arc<dyn Indexer>> for PlanIndexer<'_> {
    fn from(indexer: Arc<dyn Indexer>) -> Self {
        Self::Shared(indexer)
    }
}

/// Where a planned decode task places its decoded elements.
#[allow(clippy::large_enum_variant)] // Avoid a per-decode heap allocation for direct target decodes.
pub enum TaskTarget<'a> {
    /// Decode directly into a preallocated borrowed fixed or optional-fixed output target.
    Into(ArrayBytesTarget<'a>),
    /// Decode directly into a preallocated `'static` owned fixed or optional-fixed output target.
    Owned(OwnedFixedTarget),
    /// Return the decoded elements as [`TaskValue::Array`].
    Value,
}

impl std::fmt::Debug for TaskTarget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Into(target) => f.debug_tuple("Into").field(&target.shape()).finish(),
            Self::Owned(target) => f.debug_tuple("Owned").field(&target.shape()).finish(),
            Self::Value => f.write_str("Value"),
        }
    }
}

impl<'a> TaskTarget<'a> {
    /// Return a shared reference to the underlying [`ArrayBytesTarget`] if this target is
    /// [`Into`](Self::Into) or [`Owned`](Self::Owned).
    #[must_use]
    pub fn as_target(&self) -> Option<&ArrayBytesTarget<'_>> {
        match self {
            Self::Into(target) => Some(target),
            Self::Owned(target) => Some(target.target()),
            Self::Value => None,
        }
    }

    /// Invoke `f` on a mutable reference to the underlying [`ArrayBytesTarget`] if this target is
    /// [`Into`](Self::Into) or [`Owned`](Self::Owned).
    pub fn with_target_mut<R>(
        &mut self,
        f: impl FnOnce(&mut ArrayBytesTarget<'_>) -> R,
    ) -> Option<R> {
        match self {
            Self::Into(target) => Some(f(target)),
            Self::Owned(target) => Some(target.with_stored_target(f)),
            Self::Value => None,
        }
    }

    /// Return the number of elements covered by this target, or [`None`] for [`Value`](Self::Value).
    #[must_use]
    pub fn num_elements(&self) -> Option<u64> {
        self.as_target().map(ArrayBytesTarget::num_elements)
    }

    /// Return the shape of this target, or [`None`] for [`Value`](Self::Value).
    #[must_use]
    pub fn shape(&self) -> Option<&[u64]> {
        self.as_target().map(ArrayBytesTarget::shape)
    }

    /// Permute this target's axes in place if it is [`Into`](Self::Into) or [`Owned`](Self::Owned).
    pub fn permute_axes_in_place(&mut self, order: &[usize]) -> bool {
        self.with_target_mut(|t| t.permute_axes_in_place(order))
            .unwrap_or(false)
    }

    /// Reshape this target in place if it is [`Into`](Self::Into) or [`Owned`](Self::Owned).
    pub fn reshape_in_place(&mut self, shape: &[u64]) -> bool {
        self.with_target_mut(|t| t.reshape_in_place(shape))
            .unwrap_or(false)
    }

    /// Subdivide this target into a take-once [`SubdividedTarget`] of `len` slots, returning `None`
    /// for [`Value`](Self::Value).
    ///
    /// Slot `index` covers `subsets(index)`, which is called when the slot is taken.
    ///
    /// For [`Owned`](Self::Owned), preserves ownership of the backing [`OwnedOutput`](super::OwnedOutput)
    /// allocation so views taken via [`SubdividedTarget::take_target`] remain valid even if the
    /// parent target is dropped.
    ///
    /// # Safety
    /// See [`SubdividedTarget::new`].
    pub unsafe fn into_subdivided<F>(self, len: usize, subsets: F) -> Option<SubdividedTarget<'a>>
    where
        F: Fn(usize) -> Option<ArraySubset> + Send + Sync + 'a,
    {
        match self {
            // SAFETY: the caller upholds the contract of `SubdividedTarget::new`.
            Self::Into(target) => Some(unsafe { SubdividedTarget::new(target, len, subsets) }),
            // SAFETY: as above.
            Self::Owned(target) => Some(unsafe { target.into_subdivided(len, subsets) }),
            Self::Value => None,
        }
    }
}

/// A planned request to decode selected elements of a chunk.
#[derive(Debug)]
pub struct DecodeRequest<'a> {
    /// Which elements of the chunk to decode.
    pub indexer: PlanIndexer<'a>,
    /// Where to place the decoded elements.
    pub target: TaskTarget<'a>,
}

/// Returns `true` if `indexer` selects every element of a chunk with `shape` in C order.
#[must_use]
pub fn is_whole_chunk(indexer: &dyn Indexer, shape: &[NonZeroU64]) -> bool {
    indexer.covers_array(bytemuck::must_cast_slice(shape))
}

/// Place decoded `bytes` into `target` (either copying into a preallocated target or returning
/// [`TaskValue::Array`]).
///
/// # Errors
/// Returns a [`CodecError`] if `bytes` is incompatible with `target`.
pub fn place_decoded<'a>(
    bytes: ArrayBytes<'a>,
    mut target: TaskTarget<'a>,
) -> Result<Outcome<'a>, CodecError> {
    if let Some(res) = target
        .with_target_mut(|t| crate::array_bytes::decode_into_array_bytes_target_layout(&bytes, t))
    {
        res?;
        Ok(Outcome::done())
    } else {
        Ok(Outcome::Value(TaskValue::Array(bytes)))
    }
}

/// Place the `request` selection of `decoded`, a whole chunk of `shape`, into the request target (or return it as [`TaskValue::Array`]).
///
/// # Errors
/// Returns a [`CodecError`] if the target element count or data type does not match the request, or if extraction fails.
pub(crate) fn place_from_decoded<'a>(
    decoded: Cow<'_, ArrayBytes<'a>>,
    shape: &[NonZeroU64],
    data_type: &DataType,
    request: DecodeRequest<'a>,
) -> Result<Outcome<'a>, CodecError> {
    let whole = request.indexer.is_whole(shape);
    let DecodeRequest {
        indexer,
        mut target,
    } = request;
    let indexer = indexer.as_indexer();
    let shape_u64 = bytemuck::must_cast_slice(shape);
    if let Some(res) = target.with_target_mut(|target| -> Result<(), CodecError> {
        if target.num_elements() != indexer.len() {
            return Err(
                InvalidNumberOfElementsError::new(target.num_elements(), indexer.len()).into(),
            );
        }
        target.check_data_type(data_type)?;
        if whole {
            decode_into_array_bytes_target(data_type, &decoded, target)
        } else if let Some(subset) = indexer.as_array_subset() {
            let runs = subset.contiguous_linearised_indices(shape_u64)?;
            decoded.extract_runs_into(&runs, target)
        } else {
            let extracted = decoded.extract_array_subset(indexer, shape_u64, data_type)?;
            decode_into_array_bytes_target(data_type, &extracted, target)
        }
    }) {
        res?;
        Ok(Outcome::done())
    } else if whole {
        Ok(Outcome::Value(TaskValue::Array(decoded.into_owned())))
    } else {
        Ok(Outcome::Value(TaskValue::Array(
            decoded
                .extract_array_subset(indexer, shape_u64, data_type)?
                .into_owned(),
        )))
    }
}

/// Place the fill value for `request` (either filling a target or returning [`TaskValue::Array`]).
///
/// # Errors
/// Returns a [`CodecError`] if `fill_value` is incompatible with `data_type` or if `request.target`
/// has a different element count than `request.indexer`.
pub fn place_fill_value<'a>(
    data_type: &DataType,
    fill_value: &FillValue,
    mut request: DecodeRequest<'a>,
) -> Result<Outcome<'a>, CodecError> {
    let expected = request.indexer.as_indexer().len();
    if let Some(res) = request.target.with_target_mut(|target| {
        if target.num_elements() != expected {
            return Err(InvalidNumberOfElementsError::new(target.num_elements(), expected).into());
        }
        copy_fill_value_into(data_type, fill_value, target)
    }) {
        res?;
        Ok(Outcome::done())
    } else {
        Ok(Outcome::Value(TaskValue::Array(
            ArrayBytes::new_fill_value(data_type, expected, fill_value)?,
        )))
    }
}

/// Decode `request` from the whole-chunk `encoded` input (or the fill value if `encoded` is [`None`]).
///
/// Whole-chunk requests with [`TaskTarget::Into`] or [`TaskTarget::Owned`] decode directly into
/// the target via [`ArrayToBytesCodecDecodeIntoExt::decode_into`].
/// Subset requests copy runs directly into the target without an intermediate extracted buffer.
///
/// # Errors
/// Returns a [`CodecError`] if decoding, fill value placement, or extraction fails.
pub fn decode_whole<'a>(
    codec: &dyn ArrayToBytesCodecTraits,
    encoded: Option<BytesDecodeInput<'a>>,
    shape: &[NonZeroU64],
    request: DecodeRequest<'a>,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<Outcome<'a>, CodecError> {
    let data_type = codec.data_type();
    let Some(encoded) = encoded else {
        let fill_value = codec.fill_value().ok_or(CodecError::UndefinedFillValue)?;
        return place_fill_value(data_type, fill_value, request);
    };

    if request.indexer.is_whole(shape) && request.target.as_target().is_some() {
        let DecodeRequest {
            indexer,
            mut target,
        } = request;
        let num_elements = indexer.as_indexer().len();
        target
            .with_target_mut(|target| -> Result<(), CodecError> {
                if target.num_elements() != num_elements {
                    return Err(InvalidNumberOfElementsError::new(
                        target.num_elements(),
                        num_elements,
                    )
                    .into());
                }
                target.check_data_type(data_type)?;
                codec.decode_into(encoded, shape, target, options, resources)
            })
            .transpose()?;
        return Ok(Outcome::done());
    }
    let decoded = codec.decode(
        encoded.into_bytes(options, resources)?,
        shape,
        options,
        resources,
    )?;
    place_from_decoded(Cow::Owned(decoded), shape, data_type, request)
}

/// Default decode plan: read the entire `source`, decode the whole chunk, and extract `request`.
///
/// If the source does not exist, produces the fill value for the requested elements.
///
/// # Errors
/// Returns a [`CodecError`] if `request.indexer` is incompatible with `shape`.
pub fn plan_decode_whole<'a>(
    codec: ArrayToBytesCodec,
    source: ByteSource<'a>,
    shape: &[NonZeroU64],
    request: DecodeRequest<'a>,
    options: &CodecOptions,
) -> Result<Task<'a>, CodecError> {
    request.indexer.validate(shape)?;
    let shape: SmallVec<[NonZeroU64; 4]> = shape.into();
    let options = *options;
    Ok(Task::read(
        source,
        [ByteRange::FromStart(0, None)],
        move |reads, ctx| {
            let encoded = reads.into_single()?.map(BytesDecodeInput::Bytes);
            decode_whole(&*codec, encoded, &shape, request, &options, ctx.resources())
        },
    ))
}
