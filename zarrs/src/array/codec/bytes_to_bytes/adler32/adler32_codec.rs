use std::sync::Arc;

use zarrs_codec::CodecCreateError;
use zarrs_plugin::ZarrVersion;

use super::{Adler32CodecConfiguration, Adler32CodecConfigurationV1, CHECKSUM_SIZE};
use crate::array::codec::bytes_to_bytes::checksum_partial_decoder::ChecksumPartialDecoder;
use crate::array::codec::bytes_to_bytes::into_owned_with_spare_capacity;
use crate::array::codec::bytes_to_bytes::strip_prefix_partial_decoder::StripPrefixPartialDecoder;
use crate::array::codec::bytes_to_bytes::strip_suffix_partial_decoder::StripSuffixPartialDecoder;
use crate::array::{BytesRepresentation, CowBytes};
#[cfg(feature = "async")]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{
    BytesToBytesCodecTraits, CodecError, CodecMetadataOptions, CodecOptions, CodecTraits,
    ComputeResources, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
    Resources, SyncBytesPartialDecoderTraits,
};
use zarrs_metadata::Configuration;
use zarrs_metadata_ext::codec::adler32::Adler32CodecConfigurationChecksumLocation;

/// A `adler32` codec implementation.
#[derive(Clone, Debug, Default)]
pub struct Adler32Codec {
    location: Adler32CodecConfigurationChecksumLocation,
}

impl Adler32Codec {
    /// Create a new `adler32` codec.
    #[must_use]
    pub const fn new(location: Adler32CodecConfigurationChecksumLocation) -> Self {
        Self { location }
    }

    /// Create a new `adler32` codec.
    ///
    /// # Errors
    /// Returns [`CodecCreateError`] if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &Adler32CodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            Adler32CodecConfiguration::V1(configuration) => Ok(Self {
                location: configuration.location,
            }),
            _ => Err(CodecCreateError::Other(
                "this adler32 codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl CodecTraits for Adler32Codec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let configuration = Adler32CodecConfiguration::V1(Adler32CodecConfigurationV1 {
            location: self.location,
        });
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

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl BytesToBytesCodecTraits for Adler32Codec {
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
        let mut adler = simd_adler32::Adler32::new();
        adler.write(&decoded_value);
        let checksum = adler.finish().to_le_bytes();

        let encoded_value = match self.location {
            Adler32CodecConfigurationChecksumLocation::Start => {
                let mut encoded_value =
                    into_owned_with_spare_capacity(decoded_value, CHECKSUM_SIZE);
                let data_len = encoded_value.len();
                encoded_value.resize(data_len + CHECKSUM_SIZE, 0);
                encoded_value.copy_within(..data_len, CHECKSUM_SIZE);
                encoded_value[..CHECKSUM_SIZE].copy_from_slice(&checksum);
                encoded_value
            }
            Adler32CodecConfigurationChecksumLocation::End => {
                let mut encoded_value =
                    into_owned_with_spare_capacity(decoded_value, CHECKSUM_SIZE);
                encoded_value.extend_from_slice(&checksum);
                encoded_value
            }
        };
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
            let (decoded_value, checksum) = match self.location {
                Adler32CodecConfigurationChecksumLocation::Start => {
                    let checksum: [u8; CHECKSUM_SIZE] =
                        encoded_value[..CHECKSUM_SIZE].try_into().unwrap();
                    let data_len = encoded_value.len() - CHECKSUM_SIZE;
                    (
                        encoded_value.slice(CHECKSUM_SIZE..CHECKSUM_SIZE + data_len),
                        checksum,
                    )
                }
                Adler32CodecConfigurationChecksumLocation::End => {
                    let checksum_start = encoded_value.len() - CHECKSUM_SIZE;
                    let checksum: [u8; CHECKSUM_SIZE] =
                        encoded_value[checksum_start..].try_into().unwrap();
                    (encoded_value.slice(0..checksum_start), checksum)
                }
            };

            if options.validate_checksums().validate_whole_chunk() {
                let mut adler = simd_adler32::Adler32::new();
                adler.write(&decoded_value);
                if adler.finish().to_le_bytes() != checksum {
                    return Err(CodecError::InvalidChecksum);
                }
            }

            Ok(decoded_value)
        } else {
            Err(CodecError::Other(
                "adler32 decoder expects a 32 bit input".to_string(),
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
                self.clone().into_dyn(),
            ));
        let unchecked: Arc<dyn SyncBytesPartialDecoderTraits> = match self.location {
            Adler32CodecConfigurationChecksumLocation::Start => {
                Arc::new(StripPrefixPartialDecoder::new(input_handle, CHECKSUM_SIZE))
            }
            Adler32CodecConfigurationChecksumLocation::End => {
                Arc::new(StripSuffixPartialDecoder::new(input_handle, CHECKSUM_SIZE))
            }
        };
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
                self.clone().into_dyn(),
            ));
        let unchecked: Arc<dyn AsyncBytesPartialDecoderTraits> = match self.location {
            Adler32CodecConfigurationChecksumLocation::Start => {
                Arc::new(StripPrefixPartialDecoder::new(input_handle, CHECKSUM_SIZE))
            }
            Adler32CodecConfigurationChecksumLocation::End => {
                Arc::new(StripSuffixPartialDecoder::new(input_handle, CHECKSUM_SIZE))
            }
        };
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
