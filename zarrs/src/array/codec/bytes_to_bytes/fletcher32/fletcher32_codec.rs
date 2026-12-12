use std::sync::Arc;

use num::Integer;
use zarrs_plugin::ZarrVersion;

use super::{CHECKSUM_SIZE, Fletcher32CodecConfiguration, Fletcher32CodecConfigurationV1};
use crate::array::codec::bytes_to_bytes::checksum_partial_decoder::ChecksumPartialDecoder;
use crate::array::codec::bytes_to_bytes::into_owned_with_spare_capacity;
use crate::array::codec::bytes_to_bytes::strip_suffix_partial_decoder::StripSuffixPartialDecoder;
use crate::array::{BytesRepresentation, CowBytes};
#[cfg(feature = "async")]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{
    BytesToBytesCodecTraits, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions,
    CodecTraits, ComputeResources, PartialDecoderCapability, PartialEncoderCapability,
    RecommendedConcurrency, Resources, SyncBytesPartialDecoderTraits,
};
use zarrs_metadata::Configuration;

/// A `fletcher32` codec implementation.
#[derive(Clone, Debug, Default)]
pub struct Fletcher32Codec;

impl Fletcher32Codec {
    /// Create a new `fletcher32` codec.
    #[must_use]
    pub const fn new() -> Self {
        Self {}
    }

    /// Create a new `fletcher32` codec.
    #[must_use]
    pub const fn new_with_configuration(_configuration: &Fletcher32CodecConfiguration) -> Self {
        Self {}
    }
}

impl CodecTraits for Fletcher32Codec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let configuration = Fletcher32CodecConfiguration::V1(Fletcher32CodecConfigurationV1 {});
        Ok(Some(configuration.into()))
    }

    fn partial_decoder_capability(&self, options: &CodecOptions) -> PartialDecoderCapability {
        // An unvalidated partial read strips the checksum, reading only the requested bytes.
        let partial = !options.validate_checksums().validate_partial_read();
        PartialDecoderCapability {
            partial_read: partial,
            partial_decode: partial,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

/// HDF5 Fletcher32.
///
/// Based on <https://github.com/Unidata/netcdf-c/blob/main/plugins/H5checksum.c#L109>, as in `numcodecs`.
pub(super) fn h5_checksum_fletcher32(data: &[u8]) -> u32 {
    let mut len = data.len() / 2;
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;

    // Compute checksum for pairs of bytes
    let mut data_idx = 0;
    while len > 0 {
        let tlen = len.min(360);
        len -= tlen;
        for _ in 0..tlen {
            sum1 += u32::from((u16::from(data[data_idx]) << 8u16) | u16::from(data[data_idx + 1]));
            data_idx += 2;
            sum2 += sum1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }

    // Check for odd # of bytes
    if data.len().is_odd() {
        sum1 += u32::from(u16::from(data[data_idx]) << 8);
        sum2 += sum1;
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }

    // Second reduction step to reduce sums to 16 bits
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);

    (sum2 << 16) | sum1
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl BytesToBytesCodecTraits for Fletcher32Codec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self as Arc<dyn BytesToBytesCodecTraits>
    }

    fn recommended_concurrency(
        &self,
        _decoded_representation: &BytesRepresentation,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    fn encode<'a>(
        &self,
        decoded_value: CowBytes<'a>,
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let checksum = h5_checksum_fletcher32(&decoded_value).to_le_bytes();
        let mut encoded_value = into_owned_with_spare_capacity(decoded_value, CHECKSUM_SIZE);
        encoded_value.extend_from_slice(&checksum);
        Ok(CowBytes::from(encoded_value))
    }

    fn decode<'a>(
        &self,
        encoded_value: CowBytes<'a>,
        _decoded_representation: &BytesRepresentation,
        options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        if encoded_value.len() >= CHECKSUM_SIZE {
            if options.validate_checksums().validate_whole_chunk() {
                let decoded_value = &encoded_value[..encoded_value.len() - CHECKSUM_SIZE];
                let checksum = h5_checksum_fletcher32(decoded_value).to_le_bytes();
                let checksum_stored: [u8; CHECKSUM_SIZE] = encoded_value
                    [encoded_value.len() - CHECKSUM_SIZE..]
                    .try_into()
                    .unwrap();
                // NON-CONFORMANT: zarrs 0.19 to 0.23 omitted the last byte of data with an odd length from the checksum, read for backwards compatibility
                let legacy_checksum = || {
                    h5_checksum_fletcher32(&decoded_value[..decoded_value.len() - 1]).to_le_bytes()
                };
                if checksum != checksum_stored
                    && !(decoded_value.len().is_odd() && legacy_checksum() == checksum_stored)
                {
                    return Err(CodecError::InvalidChecksum);
                }
            }

            let data_len = encoded_value.len() - CHECKSUM_SIZE;
            Ok(encoded_value.slice(0..data_len))
        } else {
            Err(CodecError::Other(
                "fletcher32 decoder expects a 32 bit input".to_string(),
            ))
        }
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncBytesPartialDecoderTraits>, CodecError> {
        let checked: Arc<dyn SyncBytesPartialDecoderTraits> =
            Arc::new(zarrs_codec::CodecPartialDefault::new_bytes(
                input_handle.clone(),
                *decoded_representation,
                self.into_dyn(),
            ));
        let unchecked: Arc<dyn SyncBytesPartialDecoderTraits> =
            Arc::new(StripSuffixPartialDecoder::new(input_handle, CHECKSUM_SIZE));
        Ok(Arc::new(ChecksumPartialDecoder::new(
            checked,
            unchecked,
            decoded_representation,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncBytesPartialDecoderTraits>, CodecError> {
        let checked: Arc<dyn AsyncBytesPartialDecoderTraits> =
            Arc::new(zarrs_codec::CodecPartialDefault::new_bytes(
                input_handle.clone(),
                *decoded_representation,
                self.into_dyn(),
            ));
        let unchecked: Arc<dyn AsyncBytesPartialDecoderTraits> =
            Arc::new(StripSuffixPartialDecoder::new(input_handle, CHECKSUM_SIZE));
        Ok(Arc::new(ChecksumPartialDecoder::new(
            checked,
            unchecked,
            decoded_representation,
        )))
    }

    fn encoded_representation(
        &self,
        decoded_representation: &BytesRepresentation,
    ) -> BytesRepresentation {
        match decoded_representation {
            BytesRepresentation::FixedSize(size) => {
                BytesRepresentation::FixedSize(size + CHECKSUM_SIZE as u64)
            }
            BytesRepresentation::BoundedSize(size) => {
                BytesRepresentation::BoundedSize(size + CHECKSUM_SIZE as u64)
            }
            BytesRepresentation::UnboundedSize => BytesRepresentation::UnboundedSize,
        }
    }
}
