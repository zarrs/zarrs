#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]

use std::mem::size_of;
use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs_codec::{
    ArrayToBytesCodec, ArrayToBytesCodecDirectDecodeTraits, ArrayToBytesCodecDirectDecoder,
};

use zarrs_data_type::FillValue;
use zarrs_plugin::ZarrVersion;

use super::{OptionalCodecConfiguration, OptionalCodecConfigurationV1};
use crate::array::array_bytes_internal::offsets_from_usize;
use crate::array::codec::{CodecChain, CodecChainBound};
use crate::array::{
    ArrayBytes, ArrayBytesOffsets, BytesRepresentation, ChunkShapeTraits, CowBytes, DataType,
};
use zarrs_codec::{
    ArrayBytesMask, ArrayCodecTraits, ArrayToBytesCodecTraits, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
    UnboundArrayToBytesCodecTraits,
};
use zarrs_metadata::Configuration;

/// An `optional` codec implementation.
#[derive(Debug, Clone)]
pub struct OptionalCodec {
    mask_codecs: Arc<CodecChain>,
    data_codecs: Arc<CodecChain>,
}

/// An `optional` codec implementation bound to a data type and fill value.
#[derive(Debug, Clone)]
pub(super) struct OptionalCodecBound {
    pub(super) mask_codecs: Arc<CodecChainBound>,
    pub(super) data_codecs: Arc<CodecChainBound>,
    pub(super) data_type: DataType,
    pub(super) fill_value: Option<FillValue>,
}

impl OptionalCodec {
    /// Create a new `optional` codec.
    #[must_use]
    pub fn new(mask_codecs: Arc<CodecChain>, data_codecs: Arc<CodecChain>) -> Self {
        Self {
            mask_codecs,
            data_codecs,
        }
    }

    /// Create a new `optional` codec from configuration.
    ///
    /// # Errors
    /// Returns an error if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &OptionalCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            OptionalCodecConfiguration::V1(configuration) => {
                let mask_codecs = Arc::new(CodecChain::from_metadata(&configuration.mask_codecs)?);
                let data_codecs = Arc::new(CodecChain::from_metadata(&configuration.data_codecs)?);
                Ok(Self::new(mask_codecs, data_codecs))
            }
            _ => Err(CodecCreateError::Other(
                "this optional codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl OptionalCodecBound {
    /// Recursively extract sparse data from dense data based on a validity mask.
    /// This supports arbitrarily nested optional types.
    fn extract_sparse_data<'a>(
        dense_data: &'a ArrayBytes<'a>,
        mask: &[u8],
        inner_type: &DataType,
    ) -> Result<ArrayBytes<'static>, CodecError> {
        match (dense_data, inner_type) {
            (ArrayBytes::Fixed(bytes), DataType::Fixed(fixed)) => {
                // Fixed-length: Extract only valid elements based on mask
                let inner_size = fixed.size();
                let mut sparse_bytes = Vec::new();
                for (i, &mask_byte) in mask.iter().enumerate() {
                    if mask_byte != 0 {
                        let start = i * inner_size;
                        let end = start + inner_size;
                        sparse_bytes.extend_from_slice(&bytes[start..end]);
                    }
                }
                Ok(ArrayBytes::new_flen(sparse_bytes))
            }
            (ArrayBytes::Variable(vlen_bytes), DataType::Variable(_)) => {
                let bytes = vlen_bytes.bytes();
                let offsets = vlen_bytes.offsets();

                // Variable-length: Extract only valid elements based on mask
                let mut sparse_bytes = Vec::new();
                let mut sparse_offsets = Vec::new();
                sparse_offsets.push(0);

                for (i, &mask_byte) in mask.iter().enumerate() {
                    if mask_byte != 0 {
                        sparse_bytes.extend_from_slice(&bytes[offsets.element_range(i)]);
                        sparse_offsets.push(sparse_bytes.len());
                    }
                }

                let sparse_offsets = offsets_from_usize(sparse_offsets)?;
                Ok(unsafe { ArrayBytes::new_vlen_unchecked(sparse_bytes, sparse_offsets) })
            }
            (ArrayBytes::Optional(optional_bytes), DataType::Optional(inner_opt)) => {
                // Nested optional: Extract valid elements from both outer and inner masks
                // Only elements where outer mask is valid should be included
                // For those elements, preserve their inner mask values

                // Extract the sparse inner mask (only for valid outer elements)
                let mut sparse_inner_mask = Vec::new();
                for (i, &mask_byte) in mask.iter().enumerate() {
                    if mask_byte != 0 {
                        sparse_inner_mask.push(optional_bytes.mask()[i]);
                    }
                }
                // SAFETY: selection preserves the source mask's values
                let sparse_inner_mask = unsafe { ArrayBytesMask::new_unchecked(sparse_inner_mask) };

                // Recursively extract sparse data from the inner data
                let sparse_inner_data =
                    Self::extract_sparse_data(optional_bytes.data(), mask, inner_opt.data_type())?;

                Ok(sparse_inner_data.with_optional_mask(sparse_inner_mask))
            }
            _ => Err(CodecError::Other(
                "optional data type and byte layouts differ".to_string(),
            )),
        }
    }

    /// Recursively expand sparse data to dense format based on a validity mask.
    /// This supports arbitrarily nested optional types and is the inverse of `extract_sparse_data`.
    pub(super) fn expand_to_dense(
        sparse_data: ArrayBytes<'_>,
        mask: &[u8],
        inner_type: &DataType,
    ) -> Result<ArrayBytes<'static>, CodecError> {
        match (sparse_data, inner_type) {
            (ArrayBytes::Fixed(sparse_bytes), DataType::Fixed(fixed)) => {
                // Fixed-length: Create dense array with placeholders for invalid elements
                let inner_size = fixed.size();
                let num_elements = mask.len();
                let mut dense_bytes = vec![0u8; num_elements * inner_size];
                let mut sparse_idx = 0;

                for (i, &mask_byte) in mask.iter().enumerate() {
                    if mask_byte != 0 {
                        // Copy valid element from sparse data
                        let dense_start = i * inner_size;
                        let dense_end = dense_start + inner_size;
                        let sparse_start = sparse_idx * inner_size;
                        let sparse_end = sparse_start + inner_size;
                        dense_bytes[dense_start..dense_end]
                            .copy_from_slice(&sparse_bytes[sparse_start..sparse_end]);
                        sparse_idx += 1;
                    }
                    // Invalid elements remain as zero placeholders
                }

                Ok(ArrayBytes::new_flen(dense_bytes))
            }
            (ArrayBytes::Variable(vlen_bytes), DataType::Variable(_)) => {
                let sparse_bytes = vlen_bytes.bytes();
                let sparse_offsets = vlen_bytes.offsets();

                // Variable-length: Create dense array with placeholders for invalid elements
                let num_elements = mask.len();
                let mut dense_bytes = Vec::new();
                let mut dense_offsets = Vec::with_capacity(num_elements + 1);
                dense_offsets.push(0);

                let mut sparse_idx = 0;

                for &mask_byte in mask {
                    if mask_byte != 0 {
                        // Copy valid element from sparse data
                        dense_bytes.extend_from_slice(
                            &sparse_bytes[sparse_offsets.element_range(sparse_idx)],
                        );
                        sparse_idx += 1;
                    }
                    // For invalid elements, just add current offset (empty element)
                    dense_offsets.push(dense_bytes.len());
                }

                let dense_offsets = offsets_from_usize(dense_offsets)?;
                Ok(unsafe { ArrayBytes::new_vlen_unchecked(dense_bytes, dense_offsets) })
            }
            (ArrayBytes::Optional(sparse_optional_bytes), DataType::Optional(inner_opt)) => {
                // Nested optional: Expand the inner data and then expand the inner mask

                // Destructure to get owned data and mask
                let (sparse_inner_data, sparse_inner_mask) = sparse_optional_bytes.into_parts();

                // Recursively expand the inner data
                let dense_inner_data =
                    Self::expand_to_dense(*sparse_inner_data, mask, inner_opt.data_type())?;

                // Expand the sparse inner mask to dense format
                let num_elements = mask.len();
                let mut dense_inner_mask = vec![0u8; num_elements];
                let mut sparse_idx = 0;

                for (i, &mask_byte) in mask.iter().enumerate() {
                    if mask_byte != 0 {
                        dense_inner_mask[i] = sparse_inner_mask[sparse_idx];
                        sparse_idx += 1;
                    }
                    // Invalid elements have mask value 0
                }
                // SAFETY: null entries remain zero; present entries copy the source mask
                let dense_inner_mask = unsafe { ArrayBytesMask::new_unchecked(dense_inner_mask) };

                Ok(dense_inner_data.with_optional_mask(dense_inner_mask))
            }
            _ => Err(CodecError::Other(
                "optional data type and byte layouts differ".to_string(),
            )),
        }
    }

    /// Create dense placeholders for an all-null chunk.
    pub(super) fn create_null_dense_data(
        num_elements: usize,
        inner_type: &DataType,
    ) -> Result<ArrayBytes<'static>, CodecError> {
        match inner_type {
            DataType::Optional(inner_opt) => {
                let inner_data = Self::create_null_dense_data(num_elements, inner_opt.data_type())?;
                Ok(inner_data.with_optional_mask(vec![false; num_elements]))
            }
            DataType::Fixed(fixed) => {
                let len = num_elements
                    .checked_mul(fixed.size())
                    .ok_or("optional data byte length overflows usize")?;
                if len > isize::MAX as usize {
                    return Err("optional data byte length exceeds isize::MAX".into());
                }
                Ok(ArrayBytes::new_flen(vec![0u8; len]))
            }
            DataType::Variable(_) => {
                let len = num_elements
                    .checked_add(1)
                    .filter(|&len| len <= isize::MAX as usize / size_of::<u32>())
                    .ok_or("optional data offset buffer exceeds isize::MAX bytes")?;
                // SAFETY: len is nonzero and every offset is zero.
                let offsets = unsafe { ArrayBytesOffsets::new_unchecked(vec![0u32; len]) };
                Ok(ArrayBytes::new_vlen(vec![], offsets)?)
            }
            _ => Err("unsupported optional payload layout".into()),
        }
    }
}

impl CodecTraits for OptionalCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let configuration = OptionalCodecConfiguration::V1(OptionalCodecConfigurationV1 {
            mask_codecs: self.mask_codecs.try_metadata(options)?,
            data_codecs: self.data_codecs.try_metadata(options)?,
        });
        Ok(Some(configuration.into()))
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        // For now, disable partial decoding
        PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl UnboundArrayToBytesCodecTraits for OptionalCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        let DataType::Optional(inner_type) = &data_type else {
            return Err(CodecCreateError::Other(
                "optional codec requires an optional data type".to_string(),
            ));
        };
        if let Some(fill_value) = &fill_value
            && data_type.metadata_fill_value(fill_value).is_err()
        {
            return Err(CodecCreateError::Other(format!(
                "the optional codec requires a fill value of [0] (null) or a fill value of the inner data type followed by 1, got {fill_value} for data type `{}`",
                data_type.name_v3().unwrap_or_default()
            )));
        }
        // See "Data Codecs Fill Value" in the module docs
        let inner_fill_value = fill_value.as_ref().and_then(|fill_value| {
            if !inner_type.is_fill_value_null(fill_value) {
                Some(FillValue::new(
                    inner_type.fill_value_inner_bytes(fill_value).to_vec(),
                ))
            } else if inner_type.data_type().is_optional() {
                Some(FillValue::new_optional_null())
            } else {
                None
            }
        });
        Ok(Arc::new(OptionalCodecBound {
            mask_codecs: self.mask_codecs.with_context(
                crate::array::data_type::bool(),
                Some(FillValue::from(false)),
                codec_specific_options,
            )?,
            data_codecs: self.data_codecs.with_context(
                inner_type.data_type().clone(),
                inner_fill_value,
                codec_specific_options,
            )?,
            data_type,
            fill_value,
        }))
    }
}

impl ArrayCodecTraits for OptionalCodecBound {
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
        // Sequential processing for now
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for OptionalCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let header_size = super::optional_planner::HEADER_SIZE;

        // Compute mask representation: bool array with same shape
        let mask_bytes_repr = self.mask_codecs.clone().encoded_representation(shape)?;

        // Compute data representation: inner type array with same shape (worst case: all elements valid)
        let data_bytes_repr = self.data_codecs.clone().encoded_representation(shape)?;

        // Combine sizes: if either is unbounded, result is unbounded
        match (mask_bytes_repr.size(), data_bytes_repr.size()) {
            (Some(mask_size), Some(data_size)) => {
                // Use checked arithmetic to avoid overflow
                header_size
                    .checked_add(mask_size)
                    .and_then(|s| s.checked_add(data_size))
                    .map_or(Ok(BytesRepresentation::UnboundedSize), |total| {
                        Ok(BytesRepresentation::BoundedSize(total))
                    })
            }
            _ => Ok(BytesRepresentation::UnboundedSize),
        }
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        bytes.validate(shape.num_elements_u64(), &self.data_type)?;
        let (dense_data, mask) = bytes.into_optional()?.into_parts();

        let opt = self.data_type.as_optional().ok_or_else(|| {
            CodecError::Other("optional codec requires an optional data type".to_string())
        })?;

        // Encode mask
        let encoded_mask = self.mask_codecs.clone().encode(
            ArrayBytes::from(mask.as_ref()),
            shape,
            options,
            resources,
        )?;

        // Convert dense data to sparse data (extract only valid elements)
        // This supports arbitrarily nested optional types
        let sparse_data = Self::extract_sparse_data(&dense_data, &mask, opt.data_type())?;

        // Encode sparse data
        let num_valid = mask.num_present();
        let encoded_data = if num_valid > 0 {
            let data_shape = vec![std::num::NonZeroU64::try_from(num_valid as u64).unwrap()];
            self.data_codecs
                .clone()
                .encode(sparse_data, &data_shape, options, resources)?
        } else {
            CowBytes::from(vec![])
        };

        // Concatenate: [mask_len (u64) | data_len (u64) | mask | data]
        let mut result = Vec::new();
        result.extend_from_slice(&(encoded_mask.len() as u64).to_le_bytes());
        result.extend_from_slice(&(encoded_data.len() as u64).to_le_bytes());
        result.extend_from_slice(&encoded_mask);
        result.extend_from_slice(&encoded_data);

        Ok(CowBytes::from(result))
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let (mask_len, _data_len) =
            super::optional_planner::parse_header(&bytes, Some(bytes.len() as u64))?;
        let header_len = super::optional_planner::HEADER_SIZE as usize;
        let mask_end = header_len + usize::try_from(mask_len).unwrap();
        let encoded_mask = &bytes[header_len..mask_end];
        let encoded_data = &bytes[mask_end..];

        // Decode mask
        let decoded_mask =
            self.mask_codecs
                .clone()
                .decode(encoded_mask.into(), shape, options, resources)?;
        let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?.into_static())?;
        let valid_count = mask.num_present();

        // Decode data
        let opt = self.data_type.as_optional().ok_or_else(|| {
            CodecError::Other("optional codec requires an optional data type".to_string())
        })?;

        // Decode sparse data (only valid elements)
        let dense_data = if valid_count > 0 {
            let sparse_data = {
                let data_shape = vec![std::num::NonZeroU64::try_from(valid_count as u64).unwrap()];
                self.data_codecs
                    .clone()
                    .decode(encoded_data.into(), &data_shape, options, resources)?
                    .into_owned()
            };

            // Expand sparse data to dense format (supports nested optional types)
            Self::expand_to_dense(sparse_data, &mask, opt.data_type())?
        } else {
            Self::create_null_dense_data(mask.len(), opt.data_type())?
        };

        // Return ArrayBytes with mask and dense data
        Ok(dense_data.with_optional_mask(mask))
    }

    fn as_direct_decoder(&self) -> Option<&dyn ArrayToBytesCodecDirectDecodeTraits> {
        Some(self)
    }

    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<ArrayToBytesCodecDirectDecoder, ArrayToBytesCodec> {
        Ok(self)
    }

    fn plan_decode<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        self.plan_decode_optional(source, shape, request, options)
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::PrepareDecode, CodecError> {
        self.prepare_decode_optional(source, shape, options)
    }

    fn supports_partial_decode(&self) -> bool {
        self.data_codecs.supports_partial_decode()
    }
}
unsafe impl ArrayToBytesCodecDirectDecodeTraits for OptionalCodecBound {
    fn decode_into_direct(
        &self,
        input: zarrs_codec::BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut zarrs_codec::ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        let bytes = input.into_bytes(options, resources)?;
        let decoded = self.decode(bytes, shape, options, resources)?;
        zarrs_codec::decode_into_array_bytes_target(self.data_type(), &decoded, output_target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{ArrayBytes, ChunkShapeTraits, DataType, data_type};
    use zarrs_codec::{CodecOptions, CodecTraits, UnboundArrayToBytesCodecTraits};

    #[test]
    fn codec_optional_decode_all_null_strings() {
        let data_type = data_type::string().to_optional();
        let codec = crate::array::codec::default_array_to_bytes_codec(&data_type)
            .with_context(
                data_type.clone(),
                Some(FillValue::from("fill").into_optional()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let shape = [NonZeroU64::new(3).unwrap()];
        let input =
            ArrayBytes::new_fill_value(&data_type, 3, &FillValue::new_optional_null()).unwrap();
        let options = CodecOptions::default();
        let resources = ComputeResources::default();

        let encoded = codec.encode(input, &shape, &options, &resources).unwrap();
        let decoded = codec.decode(encoded, &shape, &options, &resources).unwrap();
        let (data, mask) = decoded.into_optional().unwrap().into_parts();
        let data = data.into_variable().unwrap();
        assert_eq!(mask.as_ref(), &[0; 3]);
        assert!(data.bytes().is_empty());
        assert!(data.offsets().iter().eq([0; 4]));
    }

    #[test]
    fn all_null_dense_data_rejects_unrepresentable_size() {
        let num_elements = isize::MAX as usize / size_of::<u16>() + 1;
        assert!(
            OptionalCodecBound::create_null_dense_data(num_elements, &data_type::uint16()).is_err()
        );
    }

    #[test]
    fn codec_optional_malformed_fill_value() {
        let bind = |data_type: &DataType, fill_value: Vec<u8>| {
            let inner = data_type.as_optional().unwrap().data_type();
            let data_codecs =
                if crate::array::array_bytes_internal::optional_innermost(inner).is_fixed() {
                    build_codec_config_for_type(data_type)
                } else {
                    r#"[{"name": "vlen-utf8"}]"#.to_string()
                };
            let configuration: OptionalCodecConfiguration = serde_json::from_str(&format!(
                r#"{{"mask_codecs": [{{"name": "packbits"}}], "data_codecs": {data_codecs}}}"#
            ))
            .unwrap();
            Arc::new(OptionalCodec::new_with_configuration(&configuration).unwrap()).with_context(
                data_type.clone(),
                Some(FillValue::new(fill_value)),
                &CodecSpecificOptions::default(),
            )
        };
        let opt_u16 = data_type::uint16().to_optional();
        let opt_opt_u16 = opt_u16.clone().to_optional();
        let opt_string = data_type::string().to_optional();
        for (data_type, fill_value) in [
            (&opt_u16, vec![0]),
            (&opt_u16, vec![1, 2, 1]),
            (&opt_opt_u16, vec![0]),
            (&opt_opt_u16, vec![0, 1]),
            (&opt_opt_u16, vec![1, 2, 1, 1]),
            (&opt_string, vec![1]),
            (&opt_string, vec![b'a', 1]),
        ] {
            if let Err(err) = bind(data_type, fill_value.clone()) {
                panic!("{data_type:?} {fill_value:?}: {err}");
            }
        }
        for (data_type, fill_value) in [
            (&opt_u16, vec![]),
            (&opt_u16, vec![2]),
            (&opt_u16, vec![1, 2]),
            (&opt_u16, vec![1, 2, 3, 1]),
            (&opt_u16, vec![0, 0]),
            (&opt_u16, vec![1, 2, 2]),
            (&opt_opt_u16, vec![1, 2, 1]),
            (&opt_opt_u16, vec![1]),
            (&opt_string, vec![]),
        ] {
            let Err(err) = bind(data_type, fill_value.clone()) else {
                panic!("{fill_value:?}");
            };
            assert!(
                err.to_string().starts_with("the optional codec requires"),
                "{fill_value:?}: {err}"
            );
        }
    }

    #[test]
    fn codec_optional_configuration() {
        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                    "mask_codecs": [{"name": "packbits", "configuration": {}}],
                    "data_codecs": [{"name": "bytes", "configuration": {}}]
                }"#,
        )
        .unwrap();
        let codec = OptionalCodec::new_with_configuration(&codec_configuration).unwrap();
        let configuration = codec
            .configuration_v3(&CodecMetadataOptions::default())
            .unwrap();
        assert!(configuration.is_some());
    }

    /// Helper to build codec config recursively for nested optional types
    fn build_codec_config_for_type(data_type: &DataType) -> String {
        if let Some(opt) = data_type.as_optional() {
            if opt.data_type().is_optional() {
                // Nested optional - need another optional codec
                let inner_config = build_codec_config_for_type(opt.data_type());
                format!(
                    r#"[{{"name": "zarrs.optional", "configuration": {{
                        "mask_codecs": [{{"name": "packbits", "configuration": {{}}}}],
                        "data_codecs": {inner_config}
                    }}}}]"#
                )
            } else {
                build_codec_config_for_type(opt.data_type())
            }
        } else if data_type
            .as_fixed()
            .expect("expected fixed data type")
            .size()
            > 1
        {
            r#"[{"name": "bytes", "configuration": {"endian": "little"}}]"#.to_string()
        } else {
            r#"[{"name": "bytes", "configuration": {}}]"#.to_string()
        }
    }

    /// Helper to build nested `ArrayBytes` for testing
    fn build_nested_array_bytes(data_type: &DataType, num_elements: usize) -> ArrayBytes<'_> {
        if let Some(opt) = data_type.as_optional() {
            if opt.data_type().is_optional() {
                // Build nested optional structure
                let inner_array_bytes = build_nested_array_bytes(opt.data_type(), num_elements);

                // Create outer mask (every third element is invalid at this level)
                let outer_mask: Vec<bool> = (0..num_elements).map(|i| i % 3 != 0).collect();

                inner_array_bytes.with_optional_mask(outer_mask)
            } else {
                // Innermost optional level - create data and mask
                let inner_size = opt
                    .data_type()
                    .as_fixed()
                    .expect("expected fixed data type")
                    .size();
                let mut mask = Vec::new();
                let mut data = Vec::new();

                for i in 0..num_elements {
                    // Every third element is invalid
                    let is_valid = i % 3 != 0;
                    mask.push(is_valid);

                    // Add data for all elements (dense format)
                    for j in 0..inner_size {
                        if is_valid {
                            data.push((i + j) as u8);
                        } else {
                            // Placeholder for invalid elements
                            data.push(0u8);
                        }
                    }
                }

                ArrayBytes::new_flen(data).with_optional_mask(mask)
            }
        } else {
            // Non-optional type - shouldn't reach here in these tests
            panic!("Expected Optional data type");
        }
    }

    fn codec_optional_round_trip_impl(
        data_type: &DataType,
        fill_value: impl Into<FillValue>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::num::NonZeroU64;

        let chunk_shape = vec![NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let fill_value = fill_value.into();

        let num_elements = chunk_shape.num_elements_usize();

        // Build codec configuration recursively for nested optional types
        let data_codecs_config = build_codec_config_for_type(data_type);

        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(&format!(
            r#"{{
                    "mask_codecs": [{{"name": "packbits", "configuration": {{}}}}],
                    "data_codecs": {data_codecs_config}
                }}"#
        ))
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration)?)
            .with_context(
                data_type.clone(),
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )?;

        // Build nested ArrayBytes structure for input
        let input = build_nested_array_bytes(data_type, num_elements);

        let encoded = codec.encode(
            input,
            &chunk_shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )?;
        let decoded = codec.decode(
            encoded,
            &chunk_shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )?;

        // The codec now returns optional ArrayBytes
        assert!(matches!(decoded, ArrayBytes::Optional(..)));
        Ok(())
    }

    #[test]
    fn codec_optional_round_trip_u8_null() {
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional(),
            FillValue::from(None::<u8>), // null/missing value: [0]
        )
        .unwrap();
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional(),
            FillValue::new_optional_null(), // null/missing value: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_u8_nonnull() {
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional(),
            FillValue::from(Some(0u8)),
        )
        .unwrap();
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional(),
            FillValue::from(0u8).into_optional(),
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_i32() {
        codec_optional_round_trip_impl(
            &data_type::int32().to_optional(),
            FillValue::from(None::<i32>), // null/missing value: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_f32() {
        codec_optional_round_trip_impl(
            &data_type::float32().to_optional(),
            FillValue::from(None::<f32>), // null/missing value: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_2_level() {
        // Test Option<Option<u8>> with null fill value
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional().to_optional(),
            FillValue::from(None::<Option<u8>>), // null/missing value for outer optional: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_2_level_i32() {
        // Test Option<Option<i32>> with null fill value
        codec_optional_round_trip_impl(
            &data_type::int32().to_optional().to_optional(),
            FillValue::from(None::<Option<i32>>), // null/missing value for outer optional: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level() {
        // Test Option<Option<Option<u8>>> with null fill value
        codec_optional_round_trip_impl(
            &data_type::uint8().to_optional().to_optional().to_optional(),
            FillValue::from(None::<Option<Option<u8>>>), // null/missing value for outer optional: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level_f64_none() {
        // Test Option<Option<Option<f64>>> with null fill value
        codec_optional_round_trip_impl(
            &data_type::float64()
                .to_optional()
                .to_optional()
                .to_optional(),
            FillValue::from(None::<Option<Option<f64>>>), // null/missing value for outer optional: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level_f64_some_some_none() {
        codec_optional_round_trip_impl(
            &data_type::float64()
                .to_optional()
                .to_optional()
                .to_optional(),
            Some(Some(None::<f64>)),
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level_f64_some_some_none_alt() {
        codec_optional_round_trip_impl(
            &data_type::float64()
                .to_optional()
                .to_optional()
                .to_optional(),
            FillValue::new_optional_null()
                .into_optional()
                .into_optional(), // null/missing value for outer optional: [0]
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level_f64_some_none() {
        codec_optional_round_trip_impl(
            &data_type::float64()
                .to_optional()
                .to_optional()
                .to_optional(),
            Some(None::<Option<f64>>),
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_round_trip_nested_3_level_f64_some_some_some() {
        codec_optional_round_trip_impl(
            &data_type::float64()
                .to_optional()
                .to_optional()
                .to_optional(),
            Some(Some(Some(0.0f64))),
        )
        .unwrap();
    }

    #[test]
    fn codec_optional_nested_2_level_detailed() {
        use std::num::NonZeroU64;

        // Test Option<Option<u8>> with explicit mask construction
        let data_type: DataType = data_type::uint8().to_optional().to_optional();
        let fill_value = FillValue::from(None::<Option<u8>>);
        let chunk_shape = vec![NonZeroU64::new(8).unwrap()];

        // Create test data:
        // Element 0: Some(Some(10))  - outer valid=1, inner valid=1, data=10
        // Element 1: Some(None)      - outer valid=1, inner valid=0, data=0 (placeholder)
        // Element 2: None            - outer valid=0, inner valid=0 (placeholder), data=0
        // Element 3: Some(Some(30))  - outer valid=1, inner valid=1, data=30
        // Element 4: None            - outer valid=0, inner valid=0, data=0
        // Element 5: Some(Some(50))  - outer valid=1, inner valid=1, data=50
        // Element 6: Some(None)      - outer valid=1, inner valid=0, data=0
        // Element 7: Some(Some(70))  - outer valid=1, inner valid=1, data=70

        let outer_mask = ArrayBytesMask::new(vec![1u8, 1, 0, 1, 0, 1, 1, 1]).unwrap();
        let inner_mask = ArrayBytesMask::new(vec![1u8, 0, 0, 1, 0, 1, 0, 1]).unwrap(); // Dense: one for each element
        let data = vec![10u8, 0, 0, 30, 0, 50, 0, 70]; // Dense: one for each element

        // Construct nested optional ArrayBytes
        let inner_optional = ArrayBytes::new_flen(data).with_optional_mask(inner_mask);
        let input = inner_optional.with_optional_mask(outer_mask);

        // For nested optional types, we need nested optional codecs
        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                "data_codecs": [{
                    "name": "zarrs.optional",
                    "configuration": {
                        "mask_codecs": [{"name": "packbits", "configuration": {}}],
                        "data_codecs": [{"name": "bytes", "configuration": {}}]
                    }
                }]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                input.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // Verify the decoded structure
        if let ArrayBytes::Optional(decoded_outer) = decoded {
            // Check outer mask
            assert_eq!(decoded_outer.mask().as_ref(), &[1u8, 1, 0, 1, 0, 1, 1, 1]);

            // Check inner optional structure
            if let ArrayBytes::Optional(decoded_inner) = decoded_outer.data() {
                assert_eq!(decoded_inner.mask().as_ref(), &[1u8, 0, 0, 1, 0, 1, 0, 1]);

                // Check data
                if let ArrayBytes::Fixed(decoded_data) = decoded_inner.data() {
                    assert_eq!(decoded_data.as_ref(), &[10u8, 0, 0, 30, 0, 50, 0, 70]);
                } else {
                    panic!("Expected Fixed ArrayBytes for innermost data");
                }
            } else {
                panic!("Expected Optional ArrayBytes for inner level");
            }
        } else {
            panic!("Expected Optional ArrayBytes for outer level");
        }
    }

    #[test]
    fn codec_optional_nested_2_level_with_inner_fill_value() {
        use std::num::NonZeroU64;

        // Test Option<u8> where the u8 has a non-zero fill value
        // This represents the outer optional wrapping a non-optional type
        let data_type: DataType = data_type::uint8().to_optional();
        let chunk_shape = vec![NonZeroU64::new(6).unwrap()];
        // Use a non-null fill value of 255 for missing elements
        let fill_value = FillValue::from(Some(255u8));

        // Create test data:
        // Element 0: Some(10)  - valid=1, data=10
        // Element 1: None      - valid=0, data=255 (fill value)
        // Element 2: Some(20)  - valid=1, data=20
        // Element 3: None      - valid=0, data=255
        // Element 4: Some(30)  - valid=1, data=30
        // Element 5: None      - valid=0, data=255

        let mask = ArrayBytesMask::new(vec![1u8, 0, 1, 0, 1, 0]).unwrap();
        let data = vec![10u8, 255, 20, 255, 30, 255];

        let input = ArrayBytes::new_flen(data).with_optional_mask(mask);

        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                "data_codecs": [{"name": "bytes", "configuration": {}}]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                input.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // Verify the decoded structure
        if let ArrayBytes::Optional(decoded_optional) = decoded {
            assert_eq!(decoded_optional.mask().as_ref(), &[1u8, 0, 1, 0, 1, 0]);
            if let ArrayBytes::Fixed(decoded_data) = decoded_optional.data() {
                // Note: The fill value is used as placeholders during encoding/decoding
                // but the exact values for invalid elements might be 0 from the sparse encoding
                // Let's verify valid elements are preserved
                let data_slice = decoded_data.as_ref();
                let mask_slice = decoded_optional.mask().as_ref();
                assert_eq!(data_slice[0], 10u8); // valid element
                assert_eq!(data_slice[2], 20u8); // valid element
                assert_eq!(data_slice[4], 30u8); // valid element
                // Invalid elements (indices 1, 3, 5) can be 0 or fill value depending on implementation
                assert_eq!(mask_slice[1], 0u8); // invalid
                assert_eq!(mask_slice[3], 0u8); // invalid
                assert_eq!(mask_slice[5], 0u8); // invalid
            } else {
                panic!("Expected Fixed ArrayBytes");
            }
        } else {
            panic!("Expected Optional ArrayBytes");
        }
    }

    #[test]
    fn codec_optional_nested_3_level_detailed() {
        use std::num::NonZeroU64;

        // Test Option<Option<Option<u16>>> with explicit mask construction
        let data_type: DataType = data_type::uint16()
            .to_optional()
            .to_optional()
            .to_optional();
        let chunk_shape = vec![NonZeroU64::new(6).unwrap()];
        let fill_value = FillValue::from(None::<Option<Option<u16>>>);

        // Create test data with 3 levels:
        // Element 0: Some(Some(Some(100)))  - outer=1, middle=1, inner=1, data=100
        // Element 1: Some(Some(None))       - outer=1, middle=1, inner=0, data=0
        // Element 2: Some(None)             - outer=1, middle=0, inner=0, data=0
        // Element 3: None                   - outer=0, middle=0, inner=0, data=0
        // Element 4: Some(Some(Some(400)))  - outer=1, middle=1, inner=1, data=400
        // Element 5: Some(Some(Some(500)))  - outer=1, middle=1, inner=1, data=500

        let outer_mask = ArrayBytesMask::new(vec![1u8, 1, 1, 0, 1, 1]).unwrap();
        let middle_mask = ArrayBytesMask::new(vec![1u8, 1, 0, 0, 1, 1]).unwrap();
        let inner_mask = ArrayBytesMask::new(vec![1u8, 0, 0, 0, 1, 1]).unwrap();
        // Data is u16, so 2 bytes per element, little-endian
        let data = vec![
            100u8, 0, // 100
            0, 0, // placeholder
            0, 0, // placeholder
            0, 0, // placeholder
            144, 1, // 400
            244, 1, // 500
        ];

        // Construct 3-level nested optional ArrayBytes
        let innermost = ArrayBytes::new_flen(data).with_optional_mask(inner_mask);
        let middle = innermost.with_optional_mask(middle_mask);
        let input = middle.with_optional_mask(outer_mask);

        // For 3-level nested optional types, we need 3 nested optional codecs
        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                "data_codecs": [{
                    "name": "zarrs.optional",
                    "configuration": {
                        "mask_codecs": [{"name": "packbits", "configuration": {}}],
                        "data_codecs": [{
                            "name": "zarrs.optional",
                            "configuration": {
                                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                                "data_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
                            }
                        }]
                    }
                }]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                input.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // Verify the 3-level nested structure
        if let ArrayBytes::Optional(level2) = decoded {
            assert_eq!(level2.mask().as_ref(), &[1u8, 1, 1, 0, 1, 1]);

            if let ArrayBytes::Optional(level1) = level2.data() {
                assert_eq!(level1.mask().as_ref(), &[1u8, 1, 0, 0, 1, 1]);

                if let ArrayBytes::Optional(level0) = level1.data() {
                    assert_eq!(level0.mask().as_ref(), &[1u8, 0, 0, 0, 1, 1]);

                    if let ArrayBytes::Fixed(data_decoded) = level0.data() {
                        assert_eq!(
                            data_decoded.as_ref(),
                            &[100u8, 0, 0, 0, 0, 0, 0, 0, 144, 1, 244, 1]
                        );
                    } else {
                        panic!("Expected Fixed ArrayBytes for innermost data");
                    }
                } else {
                    panic!("Expected Optional ArrayBytes for level 1");
                }
            } else {
                panic!("Expected Optional ArrayBytes for level 2");
            }
        } else {
            panic!("Expected Optional ArrayBytes for outer level");
        }
    }

    #[test]
    fn codec_optional_some_nan_fill_value() {
        use std::num::NonZeroU64;

        // Test Option<f32> with a specific fill value (e.g., NaN)
        let data_type: DataType = data_type::float32().to_optional();
        let chunk_shape = vec![NonZeroU64::new(5).unwrap()];
        let fill_value = FillValue::from(Some(f32::NAN));

        // Create test data with some valid and some invalid f32 values
        let mask = ArrayBytesMask::new(vec![1u8, 0, 1, 1, 0]).unwrap();
        let data = [
            1.5f32.to_le_bytes(),
            [0u8; 4], // placeholder
            2.5f32.to_le_bytes(),
            3.5f32.to_le_bytes(),
            [0u8; 4], // placeholder
        ]
        .concat();

        let input = ArrayBytes::new_flen(data).with_optional_mask(mask);

        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                "data_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                input.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // Verify the decoded structure
        if let ArrayBytes::Optional(decoded_optional) = decoded {
            assert_eq!(decoded_optional.mask().as_ref(), &[1u8, 0, 1, 1, 0]);
            if let ArrayBytes::Fixed(decoded_data) = decoded_optional.data() {
                let data_slice = decoded_data.as_ref();
                // Check valid elements
                assert_eq!(
                    f32::from_le_bytes([
                        data_slice[0],
                        data_slice[1],
                        data_slice[2],
                        data_slice[3]
                    ]),
                    1.5f32
                );
                assert_eq!(
                    f32::from_le_bytes([
                        data_slice[8],
                        data_slice[9],
                        data_slice[10],
                        data_slice[11]
                    ]),
                    2.5f32
                );
                assert_eq!(
                    f32::from_le_bytes([
                        data_slice[12],
                        data_slice[13],
                        data_slice[14],
                        data_slice[15]
                    ]),
                    3.5f32
                );
            } else {
                panic!("Expected Fixed ArrayBytes");
            }
        } else {
            panic!("Expected Optional ArrayBytes");
        }
    }

    #[test]
    fn codec_optional_encode_rejects_malformed_mask() {
        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "packbits", "configuration": {}}],
                "data_codecs": [{"name": "bytes", "configuration": {}}]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type::uint8().to_optional(),
                Some(FillValue::from(None::<u8>)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let shape = [NonZeroU64::new(3).unwrap()];
        let input = ArrayBytes::new_flen(vec![1u8, 2, 3]).with_optional_mask(vec![true, false]);
        assert!(
            codec
                .encode(
                    input,
                    &shape,
                    &CodecOptions::default(),
                    &ComputeResources::default()
                )
                .is_err()
        );
    }

    #[test]
    fn codec_optional_decode_rejects_nonbinary_mask() {
        let codec_configuration: OptionalCodecConfiguration = serde_json::from_str(
            r#"{
                "mask_codecs": [{"name": "bytes", "configuration": {}}],
                "data_codecs": [{"name": "bytes", "configuration": {}}]
            }"#,
        )
        .unwrap();
        let codec = Arc::new(OptionalCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type::uint8().to_optional(),
                Some(FillValue::from(None::<u8>)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let shape = [NonZeroU64::new(3).unwrap()];
        let encoded = |mask: [u8; 3]| {
            let data = [10u8, 20];
            [&3u64.to_le_bytes()[..], &2u64.to_le_bytes(), &mask, &data].concat()
        };
        assert!(
            codec
                .decode(
                    encoded([1, 1, 0]).into(),
                    &shape,
                    &CodecOptions::default(),
                    &ComputeResources::default()
                )
                .is_ok()
        );
        // A 2 (but not the 1s) sums to the number of data elements, which only the mask check rejects
        for mask in [[2, 0, 0], [0, 0, 2], [1, 2, 0]] {
            assert!(matches!(
                codec.decode(
                    encoded(mask).into(),
                    &shape,
                    &CodecOptions::default(),
                    &ComputeResources::default()
                ),
                Err(CodecError::ArrayBytesMaskCreate(_))
            ));
        }
    }
}
