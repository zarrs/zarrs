use std::sync::Arc;
use zarrs_codec::ArrayToArrayCodecDirectDecodeTraits;

use zarrs_plugin::ZarrVersion;

use super::{
    BitroundCodecConfiguration, BitroundCodecConfigurationV1, BitroundDataTypeExt,
    BitroundDataTypeTraits, BitroundDataTypeTraitsArc, bitround_codec_partial,
};
use crate::array::{DataType, FillValue};
use std::num::NonZeroU64;
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodecGeometryIdentityTraits,
    ArrayToArrayCodecTraits, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, Resources, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, UnboundArrayToArrayCodecTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits};
use zarrs_metadata::Configuration;

/// A `bitround` codec implementation.
#[derive(Clone, Debug, Default)]
pub struct BitroundCodec {
    keepbits: u32,
}

/// A `bitround` codec implementation.
#[derive(Clone, Debug)]
struct BitroundCodecBound {
    keepbits: u32,
    data_type: DataType,
    /// The `bitround` codec support of `data_type`.
    bitround: BitroundDataTypeTraitsArc,
    fill_value: Option<FillValue>,
    encoded_fill_value: Option<FillValue>,
}

impl BitroundCodec {
    /// Create a new `bitround` codec.
    ///
    /// `keepbits` is the number of bits to round to in the floating point mantissa.
    #[must_use]
    pub const fn new(keepbits: u32) -> Self {
        Self { keepbits }
    }

    /// Create a new `bitround` codec from a configuration.
    ///
    /// # Errors
    /// Returns an error if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &BitroundCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            BitroundCodecConfiguration::V1(configuration) => Ok(Self {
                keepbits: configuration.keepbits,
            }),
            _ => Err(CodecCreateError::Other(
                "this bitround codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl CodecTraits for BitroundCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        if options.codec_store_metadata_if_encode_only() {
            let configuration = BitroundCodecConfiguration::V1(BitroundCodecConfigurationV1 {
                keepbits: self.keepbits,
            });
            Ok(Some(configuration.into()))
        } else {
            Ok(None)
        }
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

fn encode_fill_value(
    fill_value: &FillValue,
    data_type: &DataType,
    bitround: &dyn BitroundDataTypeTraits,
    keepbits: u32,
) -> Result<FillValue, CodecCreateError> {
    let mut fill_value_bytes = ArrayBytes::new_fill_value(data_type, 1, fill_value)?
        .into_fixed()
        .map_err(CodecCreateError::other)?
        .to_vec();
    bitround.round(&mut fill_value_bytes, keepbits);
    Ok(FillValue::new(fill_value_bytes))
}

impl UnboundArrayToArrayCodecTraits for BitroundCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self as Arc<dyn UnboundArrayToArrayCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        let bitround = data_type.codec_bitround_arc()?;
        let encoded_fill_value = fill_value
            .as_ref()
            .map(|fill_value| encode_fill_value(fill_value, &data_type, &*bitround, self.keepbits))
            .transpose()?;
        Ok(Arc::new(BitroundCodecBound {
            keepbits: self.keepbits,
            data_type,
            bitround,
            fill_value,
            encoded_fill_value,
        }))
    }
}

impl ArrayCodecTraits for BitroundCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Return the decoded data type bound to this codec.
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// Return the decoded fill value bound to this codec.
    fn fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        // TODO: bitround is well suited to multithread, when is it optimal to kick in?
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToArrayCodecGeometryIdentityTraits for BitroundCodecBound {}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToArrayCodecTraits for BitroundCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self as Arc<dyn ArrayToArrayCodecTraits>
    }

    fn encoded_data_type(&self) -> &DataType {
        &self.data_type
    }

    fn encoded_fill_value(&self) -> Option<&FillValue> {
        self.encoded_fill_value.as_ref()
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let mut bytes = bytes.into_fixed()?;
        bytes.with_mut(|bytes| self.bitround.round(bytes, self.keepbits));
        Ok(ArrayBytes::from(bytes))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(bytes)
    }

    fn as_direct_decoder(&self) -> Option<&dyn ArrayToArrayCodecDirectDecodeTraits> {
        Some(self)
    }

    fn preserves_fill_value(&self) -> bool {
        self.encoded_fill_value == self.fill_value
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn plan_decode_request<'a>(
        &self,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::DecodeRequest<'a>,
    ) -> Result<zarrs_codec::plan::ArrayToArrayDecodePlan<'a>, CodecError> {
        request.indexer.validate(shape)?;
        Ok(zarrs_codec::plan::ArrayToArrayDecodePlan::PassThrough(
            request,
        ))
    }

    fn as_partial_encoder(&self) -> Option<&dyn zarrs_codec::ArrayToArrayCodecPartialEncodeTraits> {
        Some(self)
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(bitround_codec_partial::BitroundCodecPartial::new(
            input_handle,
            shape,
            &self.data_type,
            self.fill_value.as_ref(),
            self.encoded_fill_value.as_ref(),
            self.bitround.clone(),
            self.keepbits,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(bitround_codec_partial::BitroundCodecPartial::new(
            input_handle,
            shape,
            &self.data_type,
            self.fill_value.as_ref(),
            self.encoded_fill_value.as_ref(),
            self.bitround.clone(),
            self.keepbits,
        )))
    }

    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn SyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(bitround_codec_partial::BitroundCodecPartial::new(
            input_output_handle,
            shape,
            &self.data_type,
            self.fill_value.as_ref(),
            self.encoded_fill_value.as_ref(),
            self.bitround.clone(),
            self.keepbits,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn AsyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(bitround_codec_partial::BitroundCodecPartial::new(
            input_output_handle,
            shape,
            &self.data_type,
            self.fill_value.as_ref(),
            self.encoded_fill_value.as_ref(),
            self.bitround.clone(),
            self.keepbits,
        )))
    }
}

// SAFETY: `encoded_target` is `target` itself, since decoding is the identity.
unsafe impl zarrs_codec::ArrayToArrayCodecDirectDecodeTraits for BitroundCodecBound {
    fn encoded_target<'t>(
        &self,
        _decoded_shape: &[NonZeroU64],
        target: &'t mut ArrayBytesTarget<'_>,
    ) -> Option<ArrayBytesTarget<'t>> {
        // Decoding is the identity
        Some(target.reborrow())
    }
}
impl zarrs_codec::ArrayToArrayCodecPartialEncodeTraits for BitroundCodecBound {
    fn plan_partial_encode_request<'a>(
        &self,
        shape: &[NonZeroU64],
        indexer: zarrs_codec::plan::PlanIndexer<'a>,
    ) -> Result<zarrs_codec::plan::ArrayToArrayEncodePlan<'a>, CodecError> {
        zarrs_codec::plan::plan_elementwise_encode_request(shape, indexer)
    }
}
