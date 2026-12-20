//! The `adler32` bytes to bytes codec (Experimental).
//!
//! <div class="warning">
//! This codec is experimental and may be incompatible with other Zarr V3 implementations.
//! </div>
//!
//! Appends an adler32 checksum of the input bytestream.
//!
//! This codec requires the `adler32` feature, which is disabled by default.
//!
//! ### Compatible Implementations
//! This codec is fully compatible with the `numcodecs.adler32` codec in `zarr-python`.
//!
//! ### Specification
//! - <https://github.com/zarr-developers/zarr-extensions/tree/numcodecs/codecs/numcodecs.adler32>
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `numcodecs.adler32`
//!
//! ### Codec `id` Aliases (Zarr V2)
//! - `adler32`
//!
//! ### Codec `configuration` Example - [`Adler32CodecConfiguration`]:
//! ```rust
//! # let JSON = r#"
//! {}
//! # "#;
//! # use zarrs::metadata_ext::codec::adler32::Adler32CodecConfiguration;
//! # serde_json::from_str::<Adler32CodecConfiguration>(JSON).unwrap();
//! ```

mod adler32_codec;

use std::sync::Arc;

pub use adler32_codec::Adler32Codec;
use zarrs_metadata::v2::MetadataV2;
use zarrs_metadata::v3::MetadataV3;

use zarrs_codec::{Codec, CodecPluginV2, CodecPluginV3, CodecTraitsV2, CodecTraitsV3};
pub use zarrs_metadata_ext::codec::adler32::{
    Adler32CodecConfiguration, Adler32CodecConfigurationV1,
};

zarrs_plugin::impl_extension_aliases!(Adler32Codec,
    v3: "numcodecs.adler32", [],
    v2: "adler32"
);

// Register the V3 codec.
inventory::submit! {
    CodecPluginV3::new::<Adler32Codec>()
}
// Register the V2 codec.
inventory::submit! {
    CodecPluginV2::new::<Adler32Codec>()
}

impl CodecTraitsV3 for Adler32Codec {
    fn create(metadata: &MetadataV3) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration = metadata.to_typed_configuration()?;
        let codec = Arc::new(Adler32Codec::new_with_configuration(&configuration)?);
        Ok(Codec::BytesToBytes(codec))
    }
}

impl CodecTraitsV2 for Adler32Codec {
    fn create(metadata: &MetadataV2) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration: Adler32CodecConfiguration = metadata.to_typed_configuration()?;
        let codec = Arc::new(Adler32Codec::new_with_configuration(&configuration)?);
        Ok(Codec::BytesToBytes(codec))
    }
}

const CHECKSUM_SIZE: usize = size_of::<u32>();

#[cfg(test)]
mod tests {
    use crate::array::Resources;
    use std::sync::Arc;
    use zarrs_codec::{ComputeResources, CowBytes};

    use super::*;
    use crate::array::BytesRepresentation;
    use zarrs_codec::{BytesToBytesCodecTraits, CodecMetadataOptions, CodecOptions, CodecTraits};

    const JSON1: &str = r"{}";
    const JSON2: &str = r#"{"location":"start"}"#;
    const JSON3: &str = r#"{"location":"end"}"#;

    #[test]
    fn codec_adler32_configuration_none() {
        let codec_configuration: Adler32CodecConfiguration = serde_json::from_str(r"{}").unwrap();
        let codec = Adler32Codec::new_with_configuration(&codec_configuration).unwrap();
        let configuration = codec
            .configuration_v3(&CodecMetadataOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(serde_json::to_string(&configuration).unwrap(), r"{}");
    }

    #[test]
    fn codec_adler32() {
        let elements: Vec<u8> = (0..6).collect();
        let bytes = elements;
        let bytes_representation = BytesRepresentation::FixedSize(bytes.len() as u64);

        for json in [JSON1, JSON2, JSON3] {
            let codec_configuration: Adler32CodecConfiguration =
                serde_json::from_str(json).unwrap();
            let codec = Adler32Codec::new_with_configuration(&codec_configuration).unwrap();

            let encoded = codec
                .encode(
                    CowBytes::Borrowed(&bytes),
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();
            let decoded = codec
                .decode(
                    encoded.clone(),
                    &bytes_representation,
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();
            assert_eq!(bytes, decoded.to_vec());

            // Check that the checksum is correct
            let checksum: &[u8; 4] = if json.contains("end") {
                &encoded[encoded.len() - size_of::<u32>()..]
                    .try_into()
                    .unwrap()
            } else {
                &encoded[..size_of::<u32>()].try_into().unwrap()
            };
            println!("checksum {checksum:?}");
            assert_eq!(checksum, &[16, 0, 41, 0]);
        }
    }

    #[test]
    fn codec_adler32_partial_decode() {
        let elements: Vec<u8> = (0..32).collect();
        let bytes = elements;
        let shape = [std::num::NonZeroU64::new(bytes.len() as u64).unwrap()];

        for json in [JSON1, JSON2, JSON3] {
            let codec_configuration: Adler32CodecConfiguration =
                serde_json::from_str(json).unwrap();
            let codec =
                Arc::new(Adler32Codec::new_with_configuration(&codec_configuration).unwrap());

            let encoded = codec
                .encode(
                    CowBytes::from(bytes.clone()),
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();
            let decoded_region = crate::array::ArraySubset::new_with_ranges(&[3..5]);
            let decoded_len = usize::try_from(shape[0].get()).unwrap();
            let mut corrupt = encoded.to_vec();
            if let zarrs_codec::SourceStep::Strip { prefix: 0, .. } = codec.source_step() {
                *corrupt.last_mut().unwrap() ^= 1;
            } else {
                corrupt[0] ^= 1;
            }
            let input_handle = Arc::new(encoded);
            let partial_decoder = crate::array::codec::test_helpers::b2b_partial_decoder(
                codec.clone(),
                crate::array::data_type::uint8(),
                Some(crate::array::FillValue::from(0u8)),
                input_handle,
                &shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
            // `Always` validates the checksum when the partial decoder is created, so it holds the decoded chunk.
            assert_eq!(partial_decoder.size_held(), decoded_len);
            let decoded_partial_chunk = partial_decoder
                .partial_decode(
                    &decoded_region,
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(decoded_partial_chunk.as_ref(), &[3, 4]);

            let partial_decode = |input: Vec<u8>, validate: zarrs_codec::ValidateChecksums| {
                let options = CodecOptions::default().with_validate_checksums(validate);
                crate::array::codec::test_helpers::b2b_partial_decoder(
                    codec.clone(),
                    crate::array::data_type::uint8(),
                    Some(crate::array::FillValue::from(0u8)),
                    Arc::new(CowBytes::from(input)),
                    &shape,
                    &options,
                    &Resources::default(),
                )
                .and_then(|decoder| {
                    decoder
                        .partial_decode(&decoded_region, &options, &Resources::default())
                        .map(|_| ())
                })
            };
            for validate in [
                zarrs_codec::ValidateChecksums::Always,
                zarrs_codec::ValidateChecksums::WholeChunks,
                zarrs_codec::ValidateChecksums::Never,
            ] {
                // Corrupt chunk shorter than checksum size fails cleanly without underflow.
                for short_len in 0..4usize {
                    assert!(
                        partial_decode(vec![0u8; short_len], validate).is_err(),
                        "{short_len} {validate:?}"
                    );
                }
                // Only `Always` validates the checksum on a partial read.
                assert_eq!(
                    partial_decode(corrupt.clone(), validate).is_err(),
                    validate == zarrs_codec::ValidateChecksums::Always,
                    "{validate:?}"
                );
            }
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_adler32_async_partial_decode() {
        let elements: Vec<u8> = (0..32).collect();
        let bytes = elements;
        let shape = [std::num::NonZeroU64::new(bytes.len() as u64).unwrap()];

        for json in [JSON1, JSON2, JSON3] {
            let codec_configuration: Adler32CodecConfiguration =
                serde_json::from_str(json).unwrap();
            let codec =
                Arc::new(Adler32Codec::new_with_configuration(&codec_configuration).unwrap());

            let encoded = codec
                .encode(
                    CowBytes::from(bytes.clone()),
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();
            let decoded_region = crate::array::ArraySubset::new_with_ranges(&[3..5]);
            let input_handle = Arc::new(encoded);
            let partial_decoder = crate::array::codec::test_helpers::b2b_async_partial_decoder(
                codec,
                crate::array::data_type::uint8(),
                Some(crate::array::FillValue::from(0u8)),
                input_handle,
                &shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap();
            let decoded_partial_chunk = partial_decoder
                .partial_decode(
                    &decoded_region,
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(decoded_partial_chunk.as_ref(), &[3, 4]);
        }
    }
}
