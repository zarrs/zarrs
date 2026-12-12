use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::{ArrayIndices, ArraySubset, ChunkGrid, ChunkGridCreateError};
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::ChunkShape;

use crate::codec_partial_default::ArrayToArrayCodecPartialDefault;
use crate::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ChunkGridDecoded, ChunkGridDecodedRef,
    ChunkGridEncoded, ChunkGridEncodedRef, CodecCreateError, CodecError, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, Resources, SyncArrayPartialDecoder,
    SyncArrayPartialEncoder,
};
#[cfg(feature = "async")]
use crate::{AsyncArrayPartialDecoder, AsyncArrayPartialEncoder};

/// A shared array-to-array codec awaiting its data type and fill value.
pub type UnboundArrayToArrayCodec = Arc<dyn UnboundArrayToArrayCodecTraits>;

/// A shared array-to-array codec bound to a data type and fill value.
pub type ArrayToArrayCodec = Arc<dyn ArrayToArrayCodecTraits>;

/// Geometry traits for an array-to-array codec bound to a data type and fill value.
///
/// This trait maps shapes, element indices, subsets, and chunk grids between the decoded and
/// encoded representations of an array-to-array codec without encoding or decoding array data:
/// - **Shape mapping**: [`encoded_shape`](Self::encoded_shape) maps a decoded chunk shape to its encoded shape.
/// - **Coordinate mappings** operate on a single chunk of `decoded_shape`:
///   [`encoded_element_indices`](Self::encoded_element_indices) and
///   [`encoded_subset`](Self::encoded_subset) map element indices and
///   exact rectangular subsets from the decoded chunk to the encoded chunk.
/// - **Whole-array grid mappings** ([`encoded_chunk_grid`](Self::encoded_chunk_grid),
///   [`decoded_subchunk_grid`](Self::decoded_subchunk_grid)) propagate chunk and subchunk grids
///   across the full array when possible, or fall back to [`ChunkGridDecoded::ChunkLocal`] or
///   [`ChunkGridDecoded::None`].
/// - **Chunk-local grid mappings**
///   ([`decoded_local_subchunk_grid`](Self::decoded_local_subchunk_grid),
///   [`decoded_local_subchunk_grids`](Self::decoded_local_subchunk_grids)) map subchunk grids of
///   a single encoded chunk back to the decoded chunk.
///
/// Propagating subchunk grids and addressing subchunks through a codec chain are consumers of these mappings.
///
/// Implement [`ArrayToArrayCodecGeometryIdentityTraits`] instead of this trait when the codec
/// preserves chunk shape and element ordering.
pub trait ArrayToArrayCodecGeometryTraits: ArrayCodecTraits {
    /// Returns the shape of the encoded chunk for a given decoded chunk shape.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the `decoded_shape` is not supported by this codec.
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError>;

    /// Map element `decoded_element_indices` in a decoded chunk of `decoded_shape` to their indices in the encoded chunk.
    ///
    /// Returns [`None`] if the codec does not map individual elements (e.g. `numcodecs.packbits`).
    /// Implementations can use [`validate_chunk_element_indices`] to bounds-check `decoded_element_indices`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `decoded_shape` is invalid or `decoded_element_indices` are out of bounds of `decoded_shape`.
    fn encoded_element_indices(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, CodecError>;

    /// Map `decoded_subset` of a decoded chunk of `decoded_shape` to the subset of the encoded chunk containing the exact same elements.
    ///
    /// Returns [`None`] if the elements of `decoded_subset` do not form an axis-aligned rectangular
    /// subset in the encoded chunk, or if the codec does not map individual elements.
    /// Implementations can use [`validate_chunk_subset`] to validate `decoded_subset`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `decoded_shape` is invalid or `decoded_subset` is empty or out of bounds of `decoded_shape`.
    fn encoded_subset(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<Option<ArraySubset>, CodecError>;

    /// Map a chunk grid from the decoded representation to the encoded representation.
    ///
    /// [`ChunkGridEncoded::ChunkLocal`] indicates that the codec can
    /// propagate a concrete grid for each chunk at runtime, but no global
    /// encoded grid exists. A codec must not map `ChunkLocal` back to `Array`.
    ///
    /// # Errors
    /// Returns a [`ChunkGridCreateError`] if the decoded chunk grid is not supported by this codec.
    fn encoded_chunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError>;

    /// Map a subchunk grid from the encoded representation to the decoded representation.
    ///
    /// Returns [`ChunkGridDecoded::None`] if this codec cannot preserve or transform the subchunk grid.
    ///
    /// # Errors
    /// Returns a [`ChunkGridCreateError`] if the decoded chunk grid or encoded subchunk grid is not supported by this codec.
    fn decoded_subchunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
        encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError>;

    /// Map a chunk-local `encoded_subchunk_grid` of the encoded chunk back to a decoded chunk of `decoded_shape`.
    ///
    /// Returns [`None`] if `encoded_subchunk_grid` cannot be represented as a chunk grid in the decoded chunk.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `decoded_shape` is invalid or `encoded_subchunk_grid` is incompatible with the encoded chunk.
    fn decoded_local_subchunk_grid(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError>;

    /// Map each level of a chunk-local subchunk grid hierarchy from the encoded chunk back to a decoded chunk of `decoded_shape`.
    ///
    /// Applies [`decoded_local_subchunk_grid`](Self::decoded_local_subchunk_grid) to each resolved level, preserving [`None`] entries.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `decoded_shape` is invalid or any grid is incompatible with the encoded chunk.
    fn decoded_local_subchunk_grids(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_subchunk_grids: Vec<Option<ChunkGrid>>,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        encoded_subchunk_grids
            .into_iter()
            .map(|grid| {
                grid.map_or(Ok(None), |grid| {
                    self.decoded_local_subchunk_grid(decoded_shape, &grid)
                })
            })
            .collect()
    }
}

/// Check that `element_indices` are in bounds of a chunk of `shape`.
///
/// # Errors
/// Returns a [`CodecError`] if `element_indices` have a different dimensionality to `shape` or are out of bounds.
pub fn validate_chunk_element_indices(
    shape: &[NonZeroU64],
    element_indices: &[u64],
) -> Result<(), CodecError> {
    if element_indices.len() == shape.len()
        && std::iter::zip(element_indices, shape).all(|(&index, length)| index < length.get())
    {
        Ok(())
    } else {
        Err(CodecError::Other(format!(
            "element indices {element_indices:?} are out of bounds of a chunk with shape {shape:?}"
        )))
    }
}

/// Check that `subset` is nonempty and in bounds of a chunk of `shape`.
///
/// # Errors
/// Returns a [`CodecError`] if `subset` is empty, has a different dimensionality to `shape`, or is out of bounds.
pub fn validate_chunk_subset(shape: &[NonZeroU64], subset: &ArraySubset) -> Result<(), CodecError> {
    if !subset.is_empty() && subset.inbounds_shape(bytemuck::must_cast_slice(shape)) {
        Ok(())
    } else {
        Err(CodecError::Other(format!(
            "subset {subset:?} is empty or out of bounds of a chunk with shape {shape:?}"
        )))
    }
}

/// Marker trait for array-to-array codecs with identity geometry mappings.
///
/// This implements [`ArrayToArrayCodecGeometryTraits`] with mappings that leave chunk shapes, chunk grids,
/// element indices, and subsets unchanged.
/// Implement this trait only when the codec preserves element ordering and chunk shape.
pub trait ArrayToArrayCodecGeometryIdentityTraits {}

impl<T> ArrayToArrayCodecGeometryTraits for T
where
    T: ArrayCodecTraits + ArrayToArrayCodecGeometryIdentityTraits + ?Sized,
{
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        Ok(decoded_shape.to_vec())
    }

    fn encoded_element_indices(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, CodecError> {
        validate_chunk_element_indices(decoded_shape, decoded_element_indices)?;
        Ok(Some(decoded_element_indices.into()))
    }

    fn encoded_subset(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<Option<ArraySubset>, CodecError> {
        validate_chunk_subset(decoded_shape, decoded_subset)?;
        Ok(Some(decoded_subset.clone()))
    }

    fn encoded_chunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError> {
        Ok(decoded_chunk_grid.into())
    }

    fn decoded_subchunk_grid(
        &self,
        _decoded_chunk_grid: ChunkGridDecodedRef<'_>,
        encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        Ok(encoded_subchunk_grid.into())
    }

    fn decoded_local_subchunk_grid(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError> {
        if encoded_subchunk_grid.array_shape()
            != bytemuck::must_cast_slice::<NonZeroU64, u64>(decoded_shape)
        {
            return Err(CodecError::Other(format!(
                "encoded subchunk grid array shape {:?} does not match encoded chunk shape {decoded_shape:?}",
                encoded_subchunk_grid.array_shape()
            )));
        }
        Ok(Some(encoded_subchunk_grid.clone()))
    }
}

/// Traits for array to array codecs.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait UnboundArrayToArrayCodecTraits: CodecTraits + core::fmt::Debug {
    /// Return a dynamic version of the codec.
    fn into_dyn(self: Arc<Self>) -> UnboundArrayToArrayCodec;

    /// Bind this codec to a decoded data type, fill value, and codec-specific options.
    ///
    /// Binding eagerly validates and derives the encoded context.
    /// A codec may read its own options type from `codec_specific_options`, and must bind any codecs it contains with the same `codec_specific_options`.
    ///
    /// A `fill_value` of [`None`] means the fill value is undefined (e.g. within the `data_codecs` of an `optional` codec with a `null` fill value).
    /// A codec must then bind the codecs that follow it with an undefined fill value, rather than one derived from a placeholder.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the `data_type` or `fill_value` is not supported by this codec.
    /// Codecs whose encoded representation depends on the fill value must return an error if it is undefined.
    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<ArrayToArrayCodec, CodecCreateError>;
}

/// Runtime traits for an array-to-array codec bound to a data type and fill value.
#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
pub trait ArrayToArrayCodecTraits: ArrayToArrayCodecGeometryTraits + core::fmt::Debug {
    /// Return a dynamic version of the bound codec.
    fn into_dyn(self: Arc<Self>) -> ArrayToArrayCodec;

    /// Return the encoded data type.
    fn encoded_data_type(&self) -> &DataType;

    /// Return the encoded fill value, or [`None`] if it is undefined.
    fn encoded_fill_value(&self) -> Option<&FillValue>;

    /// Map a partial decode granularity from the encoded representation to the decoded representation.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the decoded shape or encoded granularity is not supported by this codec.
    fn partial_decode_granularity(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_granularity: &[NonZeroU64],
    ) -> Result<ChunkShape, CodecError> {
        let encoded_shape = self.encoded_shape(decoded_shape)?;
        if encoded_shape == decoded_shape {
            Ok(encoded_granularity.to_vec())
        } else {
            Ok(decoded_shape.to_vec())
        }
    }

    /// Encode a chunk with the supplied compute resources.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or `bytes` is incompatible with the decoded representation.
    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError>;

    /// Decode a chunk with the supplied compute resources.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or the decoded output is incompatible with the decoded representation.
    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError>;

    /// Return the direct decoder of this codec if it initialises decode targets itself.
    ///
    /// The default implementation returns [`None`].
    /// A codec chain then decodes targets with a copy (see [`ArrayToArrayCodecDecodeIntoExt::decode_into`]) and ignores [`ArrayToArrayCodecDirectDecodeTraits::encoded_target`].
    /// Implement [`ArrayToArrayCodecDirectDecodeTraits`] and return `Some(self)` to decode directly into targets.
    fn as_direct_decoder(&self) -> Option<&dyn ArrayToArrayCodecDirectDecodeTraits> {
        None
    }

    #[doc(hidden)]
    fn plans_partial_decode(&self) -> bool {
        false
    }

    /// Whether decoding the encoded fill value reproduces the decoded fill value exactly.
    fn preserves_fill_value(&self) -> bool {
        false
    }

    /// Returns whether this codec can map partial decode requests onto its encoded array without
    /// decoding the entire chunk.
    ///
    /// Defaults to `false`.
    fn supports_partial_decode(&self) -> bool {
        false
    }

    /// Map a partial decode `request` for chunks of decoded `shape` onto the encoded array.
    ///
    /// The default implementation returns [`crate::plan::ArrayToArrayDecodePlan::Whole`], causing the chain to
    /// decode the whole encoded chunk before extracting the requested elements.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `request` is incompatible with `shape` or mapping fails.
    fn plan_decode_request<'a>(
        &self,
        shape: &[NonZeroU64],
        request: crate::plan::DecodeRequest<'a>,
    ) -> Result<crate::plan::ArrayToArrayDecodePlan<'a>, CodecError> {
        let _ = shape;
        Ok(crate::plan::ArrayToArrayDecodePlan::Whole(request))
    }

    /// Return the partial encoder of this codec if it maps partial encodes onto its encoded array.
    ///
    /// The default implementation returns [`None`], so a codec chain reads, updates and rewrites whole chunks.
    /// Implement [`ArrayToArrayCodecPartialEncodeTraits`] and return `Some(self)` to encode chunks partially.
    fn as_partial_encoder(&self) -> Option<&dyn ArrayToArrayCodecPartialEncodeTraits> {
        None
    }
    /// Initialise a partial decoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    fn partial_decoder(
        self: Arc<Self>,
        input_handle: SyncArrayPartialDecoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<SyncArrayPartialDecoder, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToArrayCodecPartialDefault::new(
            input_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    #[cfg(feature = "async")]
    /// Initialise an asynchronous partial decoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: AsyncArrayPartialDecoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialDecoder, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToArrayCodecPartialDefault::new(
            input_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    /// Initialise a partial encoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: SyncArrayPartialEncoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<SyncArrayPartialEncoder, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToArrayCodecPartialDefault::new(
            input_output_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }

    #[cfg(feature = "async")]
    /// Initialise an asynchronous partial encoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if initialisation fails.
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: AsyncArrayPartialEncoder,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<AsyncArrayPartialEncoder, CodecError> {
        _ = options;
        _ = resources;
        Ok(Arc::new(ArrayToArrayCodecPartialDefault::new(
            input_output_handle,
            shape.to_vec(),
            self.data_type().clone(),
            self.fill_value().cloned(),
            self.into_dyn(),
        )))
    }
}

/// Partial encoding of an array-to-array codec without reading and rewriting the entire chunk.
///
/// Return a codec from [`ArrayToArrayCodecTraits::as_partial_encoder`] to use it.
pub trait ArrayToArrayCodecPartialEncodeTraits: ArrayToArrayCodecTraits {
    /// Map a partial encode `indexer` for chunks of decoded `shape` onto the encoded array.
    ///
    /// Return [`ArrayToArrayEncodePlan::Unmapped`](crate::plan::ArrayToArrayEncodePlan::Unmapped) to read, update and rewrite the chunk from this codec inward.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `indexer` is incompatible with `shape` or mapping fails.
    fn plan_partial_encode_request<'a>(
        &self,
        shape: &[NonZeroU64],
        indexer: crate::plan::PlanIndexer<'a>,
    ) -> Result<crate::plan::ArrayToArrayEncodePlan<'a>, CodecError>;
}

/// Direct decoding of an array-to-array codec into a preallocated target.
///
/// Return a codec from [`ArrayToArrayCodecTraits::as_direct_decoder`] to use it.
/// The default [`decode_into_direct`](Self::decode_into_direct) decodes with [`ArrayToArrayCodecTraits::decode`] and a checked copy, which meets the contract below for any codec.
/// A codec that only reorders or relabels elements on decode can keep it and implement [`encoded_target`](Self::encoded_target) instead.
/// Decode with [`ArrayToArrayCodecDecodeIntoExt::decode_into`], which falls back to [`ArrayToArrayCodecTraits::decode`] and a copy for codecs without a direct decoder.
///
/// # Safety
/// Callers may assume that a target is initialised when any of the following succeed, so an implementation must:
/// - never write uninitialised values to a target, and write only mask bytes with the representation defined by [`ArrayBytesMask`](crate::ArrayBytesMask);
/// - initialise every element of `target` (the data and every optional mask) before [`decode_into_direct`](Self::decode_into_direct) returns `Ok`;
/// - return from [`encoded_target`](Self::encoded_target) a target that addresses exactly the elements of `target`, so that initialising it initialises `target`;
/// - for a [`Mapped`](crate::plan::ArrayToArrayDecodePlan::Mapped) or [`Subarray`](crate::plan::ArrayToArrayDecodePlan::Subarray) plan from [`plan_decode_request`](ArrayToArrayCodecTraits::plan_decode_request) of a request with a [`TaskTarget::Into`](crate::plan::TaskTarget::Into) or [`TaskTarget::Owned`](crate::plan::TaskTarget::Owned) target:
///   initialise every element of that target when the mapped decode, or [`decode_into_direct`](Self::decode_into_direct) of the subarray into its `target`, succeeds.
///   A [`PassThrough`](crate::plan::ArrayToArrayDecodePlan::PassThrough) or [`Whole`](crate::plan::ArrayToArrayDecodePlan::Whole) plan must carry that target unchanged.
pub unsafe trait ArrayToArrayCodecDirectDecodeTraits: ArrayToArrayCodecTraits {
    /// Decode `bytes`, the encoded representation of a chunk with the decoded `shape`, into `target`, which may be uninitialised.
    ///
    /// `target` has the decoded `shape`.
    ///
    /// # Errors
    /// Returns [`CodecError`] if a codec fails or `bytes` is incompatible with the encoded representation or `target`.
    /// `target` may have been partially written.
    fn decode_into_direct(
        &self,
        bytes: ArrayBytes<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        // This meets the trait's safety contract for any codec: `decode` returns safe `ArrayBytes`,
        // and the checked copy initialises every element of `target` with valid masks or returns an error.
        decode_and_copy(self, bytes, shape, target, options, resources)
    }

    /// Return a target for the encoded representation that places each element where [`decode`](ArrayToArrayCodecTraits::decode) would place it in `target`.
    ///
    /// A codec that does not change the bytes of elements on decode, and only reorders or relabels them (e.g. `reshape` or `transpose`), can express its decode as a view transform of the target (see [`ArrayBytesTarget::reshaped`] and [`ArrayBytesTarget::permuted_axes`]).
    /// A codec chain then decodes the encoded representation directly into the returned target, skipping this codec's [`decode`](ArrayToArrayCodecTraits::decode).
    ///
    /// `target` has the `decoded_shape`, and the returned target must have the encoded shape and the encoded data type.
    /// Returns [`None`] if decoding changes the bytes of elements or the transform is not expressible for `target`, which is the default.
    fn encoded_target<'t>(
        &self,
        decoded_shape: &[NonZeroU64],
        target: &'t mut ArrayBytesTarget<'_>,
    ) -> Option<ArrayBytesTarget<'t>> {
        _ = decoded_shape;
        _ = target;
        None
    }
}

/// Decode `bytes` with `codec` and copy the decoded elements into `target`.
pub(crate) fn decode_and_copy<C: ArrayToArrayCodecTraits + ?Sized>(
    codec: &C,
    bytes: ArrayBytes<'_>,
    shape: &[NonZeroU64],
    target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<(), CodecError> {
    let decoded = codec.decode(bytes, shape, options, resources)?;
    crate::decode_into_array_bytes_target(codec.data_type(), &decoded, target)
}

/// Decoding of an array-to-array codec into a preallocated target.
///
/// This is implemented for every [`ArrayToArrayCodecTraits`] and cannot be overridden, so unsafe code can rely on it.
pub trait ArrayToArrayCodecDecodeIntoExt: ArrayToArrayCodecTraits {
    /// Decode `bytes` into `target` with [`ArrayToArrayCodecDirectDecodeTraits::decode_into_direct`], or with [`ArrayToArrayCodecTraits::decode`] and a copy if the codec has no direct decoder.
    ///
    /// Every element of `target` is initialised on success.
    ///
    /// # Errors
    /// Returns [`CodecError`] if decoding fails (see [`ArrayToArrayCodecDirectDecodeTraits::decode_into_direct`]).
    fn decode_into(
        &self,
        bytes: ArrayBytes<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError>;
}

impl<T: ArrayToArrayCodecTraits + ?Sized> ArrayToArrayCodecDecodeIntoExt for T {
    fn decode_into(
        &self,
        bytes: ArrayBytes<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        if let Some(codec) = self.as_direct_decoder() {
            codec.decode_into_direct(bytes, shape, target, options, resources)
        } else {
            decode_and_copy(self, bytes, shape, target, options, resources)
        }
    }
}
