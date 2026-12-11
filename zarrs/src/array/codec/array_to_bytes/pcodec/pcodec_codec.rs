use std::mem::MaybeUninit;
use std::sync::Arc;
use zarrs_codec::{
    ArrayBytesTarget, BytesDecodeInput, InvalidBytesLengthError, decode_into_array_bytes_target,
};

use pco::standalone::guarantee::file_size;
use pco::{ChunkConfig, DeltaSpec, ModeSpec, PagingSpec};
use zarrs_plugin::ZarrVersion;

use super::{
    PcodecCodecConfiguration, PcodecCodecConfigurationV1, PcodecCompressionLevel,
    PcodecDataTypeExt, PcodecDeltaEncodingOrder, PcodecElementType,
};
use crate::array::{
    ChunkShapeTraits, DataType, FillValue, convert_from_bytes_slice, transmute_to_bytes_vec,
};
use std::num::NonZeroU64;
use zarrs_codec::{
    ArrayBytes, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation, CodecCreateError,
    CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits,
    ComputeResources, CowBytes, PartialDecoderCapability, PartialEncoderCapability,
    RecommendedConcurrency, UnboundArrayToBytesCodecTraits,
};
use zarrs_metadata::Configuration;
use zarrs_metadata_ext::codec::pcodec::{
    PcodecDeltaSpecConfiguration, PcodecModeSpecConfiguration, PcodecPagingSpecConfiguration,
};

/// A `pcodec` codec implementation.
#[derive(Debug, Clone)]
pub struct PcodecCodec {
    chunk_config: ChunkConfig,
}

/// A `pcodec` codec implementation bound to a data type and fill value.
#[derive(Debug, Clone)]
struct PcodecCodecBound {
    chunk_config: ChunkConfig,
    element_type: PcodecElementType,
    elements_per_element: usize,
    data_type: DataType,
    fill_value: Option<FillValue>,
}

fn mode_spec_config_to_pco(mode_spec: PcodecModeSpecConfiguration) -> ModeSpec {
    match mode_spec {
        PcodecModeSpecConfiguration::Auto => ModeSpec::Auto,
        PcodecModeSpecConfiguration::Classic => ModeSpec::Classic,
    }
}

fn mode_spec_pco_to_config(mode_spec: &ModeSpec) -> PcodecModeSpecConfiguration {
    #[allow(clippy::wildcard_enum_match_arm)]
    match mode_spec {
        ModeSpec::Auto => PcodecModeSpecConfiguration::Auto,
        ModeSpec::Classic => PcodecModeSpecConfiguration::Classic,
        _ => unreachable!("Mode spec is not supported"),
    }
}

fn configuration_to_chunk_config(configuration: &PcodecCodecConfigurationV1) -> ChunkConfig {
    let mode_spec = mode_spec_config_to_pco(configuration.mode_spec);
    let delta_spec = match configuration.delta_spec {
        PcodecDeltaSpecConfiguration::Auto => DeltaSpec::Auto,
        PcodecDeltaSpecConfiguration::None => DeltaSpec::NoOp,
        PcodecDeltaSpecConfiguration::TryConsecutive => DeltaSpec::TryConsecutive(
            configuration
                .delta_encoding_order
                .map_or(0, |o| o.as_usize()),
        ),
        PcodecDeltaSpecConfiguration::TryLookback => DeltaSpec::TryLookback,
    };
    let paging_spec = match configuration.paging_spec {
        PcodecPagingSpecConfiguration::EqualPagesUpTo => {
            PagingSpec::EqualPagesUpTo(configuration.equal_pages_up_to)
        }
    };
    ChunkConfig::default()
        .with_compression_level(configuration.level.as_usize())
        .with_mode_spec(mode_spec)
        .with_delta_spec(delta_spec)
        .with_paging_spec(paging_spec)
}

impl PcodecCodec {
    /// Create a new `pcodec` codec from configuration.
    ///
    /// # Errors
    /// Returns an error if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &PcodecCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            PcodecCodecConfiguration::V1(configuration) => {
                let chunk_config = configuration_to_chunk_config(configuration);
                Ok(Self { chunk_config })
            }
            PcodecCodecConfiguration::Legacy(configuration) => {
                let chunk_config = configuration_to_chunk_config(&configuration.to_v1());
                Ok(Self { chunk_config })
            }
            _ => Err(CodecCreateError::Other(
                "this pcodec codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl CodecTraits for PcodecCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let mode_spec = mode_spec_pco_to_config(&self.chunk_config.mode_spec);
        let (delta_spec, delta_encoding_order) = match self.chunk_config.delta_spec {
            DeltaSpec::Auto => (PcodecDeltaSpecConfiguration::Auto, None),
            DeltaSpec::NoOp => (PcodecDeltaSpecConfiguration::None, None),
            DeltaSpec::TryConsecutive(delta_encoding_order) => (
                PcodecDeltaSpecConfiguration::TryConsecutive,
                Some(PcodecDeltaEncodingOrder::try_from(delta_encoding_order).expect("valid")),
            ),
            DeltaSpec::TryLookback => (PcodecDeltaSpecConfiguration::TryLookback, None),
            DeltaSpec::TryConv1(_) | _ => unreachable!("not reachable by any constructor"),
        };
        let (paging_spec, equal_pages_up_to) = match self.chunk_config.paging_spec {
            PagingSpec::EqualPagesUpTo(equal_pages_up_to) => (
                PcodecPagingSpecConfiguration::EqualPagesUpTo,
                equal_pages_up_to,
            ),
            PagingSpec::Exact(_) | _ => unreachable!("not reachable by any constructor"),
        };

        let configuration = PcodecCodecConfiguration::V1(PcodecCodecConfigurationV1 {
            level: PcodecCompressionLevel::try_from(self.chunk_config.compression_level)
                .expect("validated on creation"),
            mode_spec,
            delta_spec,
            paging_spec,
            delta_encoding_order,
            equal_pages_up_to,
        });

        Ok(Some(configuration.into()))
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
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

impl UnboundArrayToBytesCodecTraits for PcodecCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        let pcodec = data_type.codec_pcodec()?;
        let element_type = pcodec.pcodec_element_type();
        let elements_per_element = pcodec.pcodec_elements_per_element();
        Ok(Arc::new(PcodecCodecBound {
            chunk_config: self.chunk_config.clone(),
            element_type,
            elements_per_element,
            data_type,
            fill_value,
        }))
    }
}

impl PcodecCodecBound {
    /// Decompress `bytes` into `output`, which may be uninitialised.
    ///
    /// Returns `false` without writing to `output` if `output` cannot be decompressed into, which is the case if `output` is not aligned to the element type or is not the number of elements of `shape`.
    ///
    /// # Errors
    /// Returns an [`InvalidBytesLengthError`] if the number of decompressed elements does not fill `output`.
    /// This is reported rather than decoding `bytes` again, since that cannot succeed.
    /// If there are more decompressed elements than `output` holds, the reported length is one element more than the length of `output`.
    fn decompress_into(
        &self,
        bytes: &[u8],
        shape: &[NonZeroU64],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<bool, CodecError> {
        // An element count that overflows is not the length of `output`
        let Some(num_elements) = shape
            .iter()
            .try_fold(self.elements_per_element, |count, d| {
                count.checked_mul(usize::try_from(d.get()).ok()?)
            })
        else {
            return Ok(false);
        };
        match self.element_type {
            PcodecElementType::U16 => decompress_into_as::<u16>(bytes, num_elements, output),
            PcodecElementType::U32 => decompress_into_as::<u32>(bytes, num_elements, output),
            PcodecElementType::U64 => decompress_into_as::<u64>(bytes, num_elements, output),
            PcodecElementType::I16 => decompress_into_as::<i16>(bytes, num_elements, output),
            PcodecElementType::I32 => decompress_into_as::<i32>(bytes, num_elements, output),
            PcodecElementType::I64 => decompress_into_as::<i64>(bytes, num_elements, output),
            PcodecElementType::F16 => decompress_into_as::<half::f16>(bytes, num_elements, output),
            PcodecElementType::F32 => decompress_into_as::<f32>(bytes, num_elements, output),
            PcodecElementType::F64 => decompress_into_as::<f64>(bytes, num_elements, output),
        }
    }
}

/// Decompress `bytes` into `output` as `num_elements` elements of type `T`.
///
/// Returns `false` without writing to `output` if `output` is not aligned to `T` or is not `num_elements` elements long.
///
/// # Errors
/// Returns an [`InvalidBytesLengthError`] if the number of decompressed elements does not fill `output`.
/// If there are more decompressed elements than `output` holds, the reported length is one element more than the length of `output`.
fn decompress_into_as<T: pco::data_types::Number>(
    bytes: &[u8],
    num_elements: usize,
    output: &mut [MaybeUninit<u8>],
) -> Result<bool, CodecError> {
    let output_len = output.len();
    if !output.as_ptr().cast::<T>().is_aligned()
        || num_elements.checked_mul(size_of::<T>()) != Some(output_len)
    {
        return Ok(false);
    }
    // SAFETY: `output` is aligned to `T` and holds `num_elements` elements, and any bytes are a valid `MaybeUninit<T>`.
    let elements = unsafe {
        std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<MaybeUninit<T>>(), num_elements)
    };
    let progress = pco::standalone::simple_decompress_into_uninit(bytes, elements)
        .map_err(|err| CodecError::Other(err.to_string()))?;
    if progress.finished && progress.n_processed == num_elements {
        // pco initialised the `n_processed` elements, which are all of `output`.
        Ok(true)
    } else {
        let decoded_elements = if progress.finished {
            progress.n_processed
        } else {
            num_elements.saturating_add(1)
        };
        Err(InvalidBytesLengthError::new(
            decoded_elements.saturating_mul(size_of::<T>()),
            output_len,
        )
        .into())
    }
}

impl ArrayCodecTraits for PcodecCodecBound {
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
        // pcodec does not support parallel decode
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for PcodecCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let bytes = bytes.into_fixed()?;
        macro_rules! pcodec_encode {
            ( $t:ty ) => {
                pco::standalone::simple_compress(
                    &convert_from_bytes_slice::<$t>(&bytes),
                    &self.chunk_config,
                )
                .map(CowBytes::from)
                .map_err(|err| CodecError::Other(err.to_string()))
            };
        }

        match self.element_type {
            PcodecElementType::U16 => pcodec_encode!(u16),
            PcodecElementType::U32 => pcodec_encode!(u32),
            PcodecElementType::U64 => pcodec_encode!(u64),
            PcodecElementType::I16 => pcodec_encode!(i16),
            PcodecElementType::I32 => pcodec_encode!(i32),
            PcodecElementType::I64 => pcodec_encode!(i64),
            PcodecElementType::F16 => pcodec_encode!(half::f16),
            PcodecElementType::F32 => pcodec_encode!(f32),
            PcodecElementType::F64 => pcodec_encode!(f64),
        }
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        macro_rules! pcodec_decode {
            ( $t:ty ) => {
                pco::standalone::simple_decompress(&bytes)
                    .map(|bytes| CowBytes::from(transmute_to_bytes_vec::<$t>(bytes)))
                    .map_err(|err| CodecError::Other(err.to_string()))
            };
        }

        let bytes = match self.element_type {
            PcodecElementType::U16 => pcodec_decode!(u16),
            PcodecElementType::U32 => pcodec_decode!(u32),
            PcodecElementType::U64 => pcodec_decode!(u64),
            PcodecElementType::I16 => pcodec_decode!(i16),
            PcodecElementType::I32 => pcodec_decode!(i32),
            PcodecElementType::I64 => pcodec_decode!(i64),
            PcodecElementType::F16 => pcodec_decode!(half::f16),
            PcodecElementType::F32 => pcodec_decode!(f32),
            PcodecElementType::F64 => pcodec_decode!(f64),
        }?;
        Ok(ArrayBytes::from(bytes))
    }

    fn as_direct_decoder(&self) -> Option<&dyn zarrs_codec::ArrayToBytesCodecDirectDecodeTraits> {
        Some(self)
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let num_elements = shape.num_elements_usize() * self.elements_per_element;

        let size = match self.element_type {
            PcodecElementType::U16 | PcodecElementType::I16 | PcodecElementType::F16 => {
                file_size::<u16>(num_elements, &self.chunk_config.paging_spec)
                    .map_err(|err| CodecError::from(err.to_string()))?
            }
            PcodecElementType::U32 | PcodecElementType::I32 | PcodecElementType::F32 => {
                file_size::<u32>(num_elements, &self.chunk_config.paging_spec)
                    .map_err(|err| CodecError::from(err.to_string()))?
            }
            PcodecElementType::U64 | PcodecElementType::I64 | PcodecElementType::F64 => {
                file_size::<u64>(num_elements, &self.chunk_config.paging_spec)
                    .map_err(|err| CodecError::from(err.to_string()))?
            }
        };
        Ok(BytesRepresentation::BoundedSize(
            u64::try_from(size).unwrap(),
        ))
    }
}

// SAFETY: `decode_into_direct` initialises a contiguous target with `decompress_into` (see its SAFETY comment), or copies decoded elements with `decode_into_array_bytes_target`.
unsafe impl zarrs_codec::ArrayToBytesCodecDirectDecodeTraits for PcodecCodecBound {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        let bytes = input.into_bytes(options, resources)?;
        // Decompress directly into an output that is one contiguous region
        // SAFETY: `decompress_into` only writes initialised bytes, and initialises all of `output` if it returns `true`.
        if let ArrayBytesTarget::Fixed(output) = output_target
            && let Some(output) = unsafe { output.as_mut_slice() }
            && self.decompress_into(&bytes, shape, output)?
        {
            return Ok(());
        }

        let bytes = self.decode(bytes, shape, options, resources)?;
        decode_into_array_bytes_target(self.data_type(), &bytes, output_target)
    }
}
