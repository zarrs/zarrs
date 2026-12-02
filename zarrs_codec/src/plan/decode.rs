//! Decode requests, indexers, targets, and whole-chunk planned decoding helpers.

use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::Arc;

use maybe_send_sync::MaybeSend;
use smallvec::SmallVec;
use zarrs_byte_range::ByteRange;
use zarrs_chunk_grid::{ArraySubset, Indexer, IndexerError};
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::ChunkShape;

use super::source::ByteSource;
use super::target::{OwnedFixedTarget, SubdividedTarget};
use super::task::{ComputeCtx, Outcome, Reads, StepHint, Task, TaskValue};
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodecTraits, BytesDecodeInput, CodecError,
    CodecOptions, ComputeResources, InvalidNumberOfElementsError, copy_fill_value_into,
    decode_into_array_bytes_target,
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
    pub fn as_target(&self) -> Option<&ArrayBytesTarget<'a>> {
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
            Self::Owned(target) => Some(f(target.target_mut())),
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

    /// Subdivide this target into a take-once [`SubdividedTarget`], returning `Ok(None)` for
    /// [`Value`](Self::Value).
    ///
    /// For [`Owned`](Self::Owned), preserves ownership of the backing [`OwnedOutput`](super::OwnedOutput)
    /// allocation so views taken via [`SubdividedTarget::take_target`] remain valid even if the
    /// parent target is dropped.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if any `Some(subset)` has incompatible dimensionality with, or is
    /// out-of-bounds of, this target.
    ///
    /// # Safety
    /// All `Some(subset)` items yielded by `subsets` must be pairwise disjoint within this target,
    /// and no other views aliasing this target's elements may be accessed concurrently while the
    /// returned [`SubdividedTarget`] or any target taken from it is in use.
    pub unsafe fn into_subdivided<I>(
        self,
        subsets: I,
    ) -> Result<Option<SubdividedTarget<'a>>, CodecError>
    where
        I: IntoIterator<Item = Option<ArraySubset>>,
        I::IntoIter: ExactSizeIterator,
    {
        match self {
            Self::Into(target) => Ok(Some(unsafe { SubdividedTarget::new(target, subsets) }?)),
            Self::Owned(target) => Ok(Some(unsafe { target.into_subdivided(subsets) }?)),
            Self::Value => Ok(None),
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

/// Object-safe wrapper around a post-decode closure for [`ArrayToArrayDecodePlan::Mapped`].
trait MappedDecodeFnBox<'a>: MaybeSend {
    fn call(
        self: Box<Self>,
        encoded: ArrayBytes<'a>,
        options: &CodecOptions,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError>;
}

impl<'a, F> MappedDecodeFnBox<'a> for F
where
    F: FnOnce(ArrayBytes<'a>, &CodecOptions, &ComputeCtx) -> Result<Outcome<'a>, CodecError>
        + MaybeSend
        + 'a,
{
    fn call(
        self: Box<Self>,
        encoded: ArrayBytes<'a>,
        options: &CodecOptions,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        (*self)(encoded, options, ctx)
    }
}

/// Post-decode transformation for [`ArrayToArrayDecodePlan::Mapped`].
pub struct MappedDecodeFn<'a>(Box<dyn MappedDecodeFnBox<'a> + 'a>);

impl std::fmt::Debug for MappedDecodeFn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MappedDecodeFn(..)")
    }
}

impl<'a> MappedDecodeFn<'a> {
    /// Wrap a post-decode closure.
    #[must_use]
    pub fn new(
        f: impl FnOnce(ArrayBytes<'a>, &CodecOptions, &ComputeCtx) -> Result<Outcome<'a>, CodecError>
        + MaybeSend
        + 'a,
    ) -> Self {
        Self(Box::new(f))
    }

    /// Invoke the post-decode transformation on the inner codec's decoded `encoded` array bytes.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the transformation fails.
    pub fn call(
        self,
        encoded: ArrayBytes<'a>,
        options: &CodecOptions,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        self.0.call(encoded, options, ctx)
    }
}

/// How an array-to-array codec maps a partial decode request onto its encoded (inner) array.
#[derive(Debug)]
pub enum ArrayToArrayDecodePlan<'a> {
    /// Safe default: decode the entire encoded chunk, run this codec's full decode, and extract `request`.
    Whole(DecodeRequest<'a>),
    /// Forward the mapped request directly to the inner codec with zero post-step.
    PassThrough(DecodeRequest<'a>),
    /// Fetch `encoded_indexer` as a value from the inner codec, then run this codec's `decode` /
    /// `decode_into` with `decoded_shape` into `target`.
    Subarray {
        /// Element selection in the encoded array.
        encoded_indexer: PlanIndexer<'a>,
        /// Decoded shape of the subarray corresponding to `encoded_indexer`.
        decoded_shape: ChunkShape,
        /// Destination for the decoded subarray.
        target: TaskTarget<'a>,
    },
    /// Fetch `encoded_indexer` as a value from the inner codec, then run a custom post-decode step.
    Mapped {
        /// Element selection in the encoded array.
        encoded_indexer: PlanIndexer<'a>,
        /// Post-decode step producing the final [`Outcome`].
        decode: MappedDecodeFn<'a>,
    },
}

impl<'a> ArrayToArrayDecodePlan<'a> {
    /// Construct [`ArrayToArrayDecodePlan::Mapped`] from `encoded_indexer` and a post-decode closure.
    #[must_use]
    pub fn mapped(
        encoded_indexer: PlanIndexer<'a>,
        decode: impl FnOnce(
            ArrayBytes<'a>,
            &CodecOptions,
            &ComputeCtx,
        ) -> Result<Outcome<'a>, CodecError>
        + MaybeSend
        + 'a,
    ) -> Self {
        Self::Mapped {
            encoded_indexer,
            decode: MappedDecodeFn::new(decode),
        }
    }
}

/// Plan a partial decode request for an elementwise fixed-size array-to-array codec whose decoded
/// elements depend only on the corresponding encoded elements at the same coordinates.
///
/// Validates `request.indexer` against `shape` and target element count, returning
/// [`ArrayToArrayDecodePlan::Subarray`] with 1D shape `[num_elements]` for non-empty selections
/// and a mapped empty output for empty selections (preserving missing-chunk checks).
///
/// # Errors
/// Returns a [`CodecError`] if `request.indexer` is invalid for `shape` or `request.target` has
/// a mismatched element count.
pub fn plan_elementwise_decode_request<'a>(
    shape: &[NonZeroU64],
    request: DecodeRequest<'a>,
) -> Result<ArrayToArrayDecodePlan<'a>, CodecError> {
    request.indexer.validate(shape)?;
    let num_elements = request.indexer.as_indexer().len();
    if let Some(target_len) = request.target.num_elements()
        && target_len != num_elements
    {
        return Err(InvalidNumberOfElementsError::new(target_len, num_elements).into());
    }
    let Some(num_elements_nz) = NonZeroU64::new(num_elements) else {
        let DecodeRequest {
            indexer,
            mut target,
        } = request;
        return Ok(ArrayToArrayDecodePlan::mapped(
            indexer,
            move |_encoded, _options, _ctx| {
                let empty = ArrayBytes::new_flen(Vec::new());
                if let Some(res) =
                    target.with_target_mut(|t| decode_into_array_bytes_target(&empty, t))
                {
                    res?;
                    Ok(Outcome::done())
                } else {
                    Ok(Outcome::Value(TaskValue::Array(empty)))
                }
            },
        ));
    };
    Ok(ArrayToArrayDecodePlan::Subarray {
        encoded_indexer: request.indexer,
        decoded_shape: vec![num_elements_nz],
        target: request.target,
    })
}

/// Returns `true` if `indexer` selects every element of a chunk with `shape` in C order.
#[must_use]
pub fn is_whole_chunk(indexer: &dyn Indexer, shape: &[NonZeroU64]) -> bool {
    indexer.covers_array(bytemuck::must_cast_slice(shape))
}

/// Estimate the compute [`StepHint`] for decoding a whole chunk of `shape` through `codec`.
#[must_use]
pub fn whole_chunk_hint(codec: &dyn ArrayToBytesCodecTraits, shape: &[NonZeroU64]) -> StepHint {
    let num_elements = shape
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
        .unwrap_or(u64::MAX);
    let mut dt = codec.data_type();
    let mut mask_bytes = 0u64;
    while let Some(inner) = dt.optional_inner() {
        mask_bytes += 1;
        dt = inner;
    }
    let elem_size = dt.as_fixed().map_or(1, |f| f.size() as u64) + mask_bytes;
    StepHint {
        compute_bytes: num_elements.saturating_mul(elem_size),
    }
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
    if let Some(res) = target.with_target_mut(|t| decode_into_array_bytes_target(&bytes, t)) {
        res?;
        Ok(Outcome::done())
    } else {
        Ok(Outcome::Value(TaskValue::Array(bytes)))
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
/// the target via [`ArrayToBytesCodecTraits::decode_into`]. Subset requests copy runs directly
/// into the target without an intermediate extracted buffer.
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

    let whole = request.indexer.is_whole(shape);
    let DecodeRequest {
        indexer,
        mut target,
    } = request;
    let indexer = indexer.as_indexer();
    let shape_u64 = bytemuck::must_cast_slice(shape);
    if target.as_target().is_some() {
        target
            .with_target_mut(|target| -> Result<(), CodecError> {
                if target.num_elements() != indexer.len() {
                    return Err(InvalidNumberOfElementsError::new(
                        target.num_elements(),
                        indexer.len(),
                    )
                    .into());
                }
                if whole {
                    codec.decode_into(encoded, shape, target, options, resources)?;
                } else {
                    let decoded = codec.decode(
                        encoded.into_bytes(options, resources)?,
                        shape,
                        options,
                        resources,
                    )?;
                    if let Some(subset) = indexer.as_array_subset() {
                        let runs = subset.contiguous_linearised_indices(shape_u64)?;
                        decoded.extract_runs_into(&runs, target)?;
                    } else {
                        let extracted =
                            decoded.extract_array_subset(indexer, shape_u64, data_type)?;
                        decode_into_array_bytes_target(&extracted, target)?;
                    }
                }
                Ok(())
            })
            .transpose()?;
        Ok(Outcome::done())
    } else {
        let decoded = codec.decode(
            encoded.into_bytes(options, resources)?,
            shape,
            options,
            resources,
        )?;
        let bytes = if whole {
            decoded
        } else {
            decoded
                .extract_array_subset(indexer, shape_u64, data_type)?
                .into_owned()
        };
        Ok(Outcome::Value(TaskValue::Array(bytes)))
    }
}

/// Default decode plan: read the entire `source`, decode the whole chunk, and extract `request`.
///
/// If the source does not exist, produces the fill value for the requested elements.
///
/// # Errors
/// Returns a [`CodecError`] if `request.indexer` is incompatible with `shape`.
pub fn plan_decode_whole<'a>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'a>,
    shape: &[NonZeroU64],
    request: DecodeRequest<'a>,
    options: &CodecOptions,
) -> Result<Task<'a>, CodecError> {
    request.indexer.validate(shape)?;
    let hint = whole_chunk_hint(&*codec, shape);
    let shape: SmallVec<[NonZeroU64; 4]> = shape.into();
    let options = *options;
    Ok(Task::read(
        source,
        [ByteRange::FromStart(0, None)],
        move |reads, ctx| {
            let encoded = match reads {
                Reads::Missing => None,
                Reads::Present { mut slices, .. } => {
                    let bytes = slices.pop().ok_or_else(|| {
                        CodecError::Other(
                            "driver supplied empty reads for whole-chunk decode".to_string(),
                        )
                    })?;
                    Some(BytesDecodeInput::Bytes(bytes))
                }
            };
            decode_whole(&*codec, encoded, &shape, request, &options, ctx.resources())
        },
    )
    .with_hint(hint))
}
