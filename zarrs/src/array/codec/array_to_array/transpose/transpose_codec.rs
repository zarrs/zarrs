use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_plugin::ZarrVersion;

use super::{
    TransposeCodecConfiguration, TransposeOrder, apply_permutation, get_transposed_array_subset,
    inverse_permutation, permute,
};
use crate::array::chunk_grid::{ChunkEdgeLengths, RectilinearChunkGrid};
use crate::array::{
    ArrayBytes, ArrayIndices, ArraySubset, ChunkGrid, ChunkShape, DataType, FillValue,
};
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodecTraits, ChunkGridDecoded,
    ChunkGridDecodedRef, ChunkGridEncoded, ChunkGridEncodedRef, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency, Resources,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits, UnboundArrayToArrayCodecTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits};
use zarrs_metadata::Configuration;
use zarrs_metadata_ext::codec::transpose::TransposeCodecConfigurationV1;

/// A Transpose codec implementation.
#[derive(Clone, Debug)]
pub struct TransposeCodec {
    pub(crate) order: TransposeOrder,
}

/// A Transpose codec implementation bound to a data type and fill value.
#[derive(Clone, Debug)]
pub(super) struct TransposeCodecBound {
    order: TransposeOrder,
    data_type: DataType,
    fill_value: Option<FillValue>,
}

impl TransposeCodec {
    /// Create a new transpose codec from configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CodecCreateError`] if there is a configuration issue.
    pub fn new_with_configuration(
        configuration: &TransposeCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            TransposeCodecConfiguration::V1(configuration) => {
                Ok(Self::new(configuration.order.clone()))
            }
            _ => Err(CodecCreateError::Other(
                "this transpose codec configuration variant is unsupported".to_string(),
            )),
        }
    }

    /// Create a new transpose codec.
    #[must_use]
    pub const fn new(order: TransposeOrder) -> Self {
        Self { order }
    }
}

impl TransposeCodecBound {
    /// Validate the shape and data type for this codec.
    fn validate(&self, shape: &[NonZeroU64]) -> Result<(), CodecError> {
        if self.order.0.len() != shape.len() {
            return Err(CodecError::Other(
                "Length of transpose codec `order` does not match array dimensionality".to_string(),
            ));
        }
        Ok(())
    }
}

impl CodecTraits for TransposeCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let configuration = TransposeCodecConfiguration::V1(TransposeCodecConfigurationV1 {
            order: self.order.clone(),
        });
        Ok(Some(configuration.into()))
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: true,
        }
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl UnboundArrayToArrayCodecTraits for TransposeCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self as Arc<dyn UnboundArrayToArrayCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        Ok(Arc::new(TransposeCodecBound {
            order: self.order.clone(),
            data_type,
            fill_value,
        }))
    }
}

impl ArrayCodecTraits for TransposeCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        // TODO: This could be increased, need to implement `transpose_array` without ndarray
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl zarrs_codec::ArrayToArrayCodecGeometryTraits for TransposeCodecBound {
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        if self.order.0.len() != decoded_shape.len() {
            return Err(CodecError::Other(
                "Length of transpose codec `order` does not match array dimensionality".to_string(),
            ));
        }
        Ok(permute(decoded_shape, &self.order.0).expect("matching dimensionality"))
    }

    fn encoded_chunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError> {
        let ChunkGridDecodedRef::Array(decoded_chunk_grid) = decoded_chunk_grid else {
            return Ok(decoded_chunk_grid.into());
        };
        let Some(array_shape) = permute(decoded_chunk_grid.array_shape(), &self.order.0) else {
            return Err(ChunkGridCreateError::new(
                "Length of transpose codec `order` does not match chunk grid dimensionality",
            ));
        };
        let mut chunk_shapes = Vec::with_capacity(self.order.0.len());
        for &dimension in &self.order.0 {
            let edge_lengths = decoded_chunk_grid.chunk_edge_lengths(dimension)?;
            chunk_shapes.push(ChunkEdgeLengths::encode(&edge_lengths));
        }

        Ok(ChunkGridEncoded::Array(Arc::new(
            RectilinearChunkGrid::new(array_shape, &chunk_shapes)?,
        )))
    }

    fn decoded_subchunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
        encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        let ChunkGridEncodedRef::Array(encoded_subchunk_grid) = encoded_subchunk_grid else {
            return Ok(encoded_subchunk_grid.into());
        };
        let ChunkGridDecodedRef::Array(decoded_chunk_grid) = decoded_chunk_grid else {
            return Ok(ChunkGridDecoded::None);
        };
        if self.order.0.len() != decoded_chunk_grid.dimensionality() {
            return Err(ChunkGridCreateError::new(
                "Length of transpose codec `order` does not match `decoded_chunk_grid` dimensionality",
            ));
        }
        Ok(ChunkGridDecoded::Array(untranspose_subchunk_grid(
            decoded_chunk_grid.array_shape().to_vec(),
            &inverse_permutation(&self.order.0),
            encoded_subchunk_grid,
        )?))
    }

    fn encoded_element_indices(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, CodecError> {
        zarrs_codec::validate_chunk_element_indices(decoded_shape, decoded_element_indices)?;
        self.validate(decoded_shape)?;
        Ok(Some(
            permute(decoded_element_indices, &self.order.0).expect("matching dimensionality"),
        ))
    }

    fn decoded_local_subchunk_grid(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError> {
        let encoded_shape = self.encoded_shape(decoded_shape)?;
        if encoded_subchunk_grid.array_shape()
            != bytemuck::must_cast_slice::<NonZeroU64, u64>(&encoded_shape)
        {
            return Err(CodecError::from(
                "encoded subchunk grid has an incompatible chunk shape",
            ));
        }
        untranspose_subchunk_grid(
            bytemuck::must_cast_slice(decoded_shape).to_vec(),
            &inverse_permutation(&self.order.0),
            encoded_subchunk_grid,
        )
        .map(Some)
        .map_err(|err| CodecError::Other(err.to_string()))
    }

    fn encoded_subset(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<Option<ArraySubset>, CodecError> {
        zarrs_codec::validate_chunk_subset(decoded_shape, decoded_subset)?;
        self.validate(decoded_shape)?;
        get_transposed_array_subset(&self.order.0, decoded_shape, decoded_subset).map(Some)
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToArrayCodecTraits for TransposeCodecBound {
    fn as_direct_decoder(&self) -> Option<&dyn zarrs_codec::ArrayToArrayCodecDirectDecodeTraits> {
        Some(self)
    }

    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self as Arc<dyn ArrayToArrayCodecTraits>
    }

    fn encoded_data_type(&self) -> &DataType {
        &self.data_type
    }

    fn encoded_fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.validate(shape)?;

        // Encode: apply the transpose order to the decoded shape
        let shape_u64 = bytemuck::must_cast_slice(shape);
        apply_permutation(&bytes, shape_u64, &self.order.0, &self.data_type)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.validate(shape)?;

        // Decode: apply the inverse permutation to the encoded (transposed) shape
        let shape_u64 = bytemuck::must_cast_slice(shape);
        let transposed_shape: ArrayIndices = permute(shape_u64, &self.order.0).expect("validated");
        apply_permutation(
            &bytes,
            &transposed_shape,
            &inverse_permutation(&self.order.0),
            &self.data_type,
        )
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(
            super::transpose_codec_partial::TransposeCodecPartial::new(
                self.clone(),
                input_handle,
                shape,
                &self.data_type,
                self.order.0.clone(),
            ),
        ))
    }

    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn SyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(
            super::transpose_codec_partial::TransposeCodecPartial::new(
                self.clone(),
                input_output_handle,
                shape,
                &self.data_type,
                self.order.0.clone(),
            ),
        ))
    }

    #[cfg(feature = "async")]
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(
            super::transpose_codec_partial::TransposeCodecPartial::new(
                self.clone(),
                input_handle,
                shape,
                &self.data_type,
                self.order.0.clone(),
            ),
        ))
    }

    #[cfg(feature = "async")]
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn AsyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(
            super::transpose_codec_partial::TransposeCodecPartial::new(
                self.clone(),
                input_output_handle,
                shape,
                &self.data_type,
                self.order.0.clone(),
            ),
        ))
    }
}

// SAFETY: `encoded_target` permutes the axes of `target`, so it addresses exactly the same data and mask elements.
unsafe impl zarrs_codec::ArrayToArrayCodecDirectDecodeTraits for TransposeCodecBound {
    fn encoded_target<'t>(
        &self,
        decoded_shape: &[NonZeroU64],
        target: &'t mut ArrayBytesTarget<'_>,
    ) -> Option<ArrayBytesTarget<'t>> {
        // Encoded dimension `i` is decoded dimension `order[i]`
        if self.order.0.len() != decoded_shape.len() {
            return None;
        }
        target.permuted_axes(&self.order.0)
    }
}

/// Map the edge lengths of `encoded_subchunk_grid` through `order_inverse` to a grid over `array_shape`.
fn untranspose_subchunk_grid(
    array_shape: Vec<u64>,
    order_inverse: &[usize],
    encoded_subchunk_grid: &ChunkGrid,
) -> Result<ChunkGrid, ChunkGridCreateError> {
    if order_inverse.len() != array_shape.len() {
        return Err(ChunkGridCreateError::new(
            "Length of transpose codec `order` does not match array dimensionality",
        ));
    }
    if order_inverse.len() != encoded_subchunk_grid.dimensionality() {
        return Err(ChunkGridCreateError::new(
            "Length of transpose codec `order` does not match `encoded_subchunk_grid` dimensionality",
        ));
    }
    let chunk_shapes = order_inverse
        .iter()
        .map(|&encoded_dim| {
            let edge_lengths = encoded_subchunk_grid.chunk_edge_lengths(encoded_dim)?;
            Ok(ChunkEdgeLengths::encode(&edge_lengths))
        })
        .collect::<Result<Vec<_>, ChunkGridCreateError>>()?;
    Ok(Arc::new(RectilinearChunkGrid::new(
        array_shape,
        &chunk_shapes,
    )?))
}
