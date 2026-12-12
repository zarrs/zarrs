//! The `blosc` bytes to bytes codec (Core).
//!
//! It uses the [blosc](https://www.blosc.org/) container format.
//!
//! ### Compatible Implementations
//! This is a core codec and should be compatible with all Zarr V3 implementations that support it.
//!
//! ### Specification
//! - <https://zarr-specs.readthedocs.io/en/latest/v3/codecs/blosc/index.html>
//! - <https://github.com/zarr-developers/zarr-extensions/tree/main/codecs/blosc>
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `blosc`
//!
//! ### Codec `id` Aliases (Zarr V2)
//! - `blosc`
//!
//! `zarrs` automatically converts Zarr V2 `blosc` metadata (without a `typesize` field) to Zarr V3.
//!
//! ### Codec `configuration` Example - [`BloscCodecConfiguration`]:
//! ```rust
//! # let JSON = r#"
//! {
//!     "cname": "lz4",
//!     "clevel": 1,
//!     "shuffle": "shuffle",
//!     "typesize": 4,
//!     "blocksize": 0
//! }
//! # "#;
//! # use zarrs::metadata_ext::codec::blosc::BloscCodecConfiguration;
//! # serde_json::from_str::<BloscCodecConfiguration>(JSON).unwrap();
//! ```

// NOTE: Zarr implementations MAY provide users an option to choose a shuffle mode automatically based on the typesize or other information, but MUST record in the metadata the mode that is chosen.
// TODO: Need to validate blosc typesize matches element size and also that endianness is specified if typesize > 1
mod blosc_codec;
mod blosc_partial_decoder;
mod blosc_range_decoder;

#[cfg(not(target_arch = "wasm32"))]
#[path = "blosc/blosc_via_blosc_src.rs"]
mod blosc_impl;

#[cfg(target_arch = "wasm32")]
#[path = "blosc/blosc_via_blusc.rs"]
mod blosc_impl;

pub use blosc_codec::BloscCodec;
pub use blosc_impl::{
    BloscCodecConfiguration, BloscCodecConfigurationNumcodecs, BloscCodecConfigurationV1,
    BloscCompressionLevel, BloscCompressor, BloscError, BloscShuffleMode,
    BloscShuffleModeNumcodecs, blosc_compress_bytes, blosc_decompress_bytes,
    blosc_decompress_bytes_partial, blosc_nbytes, blosc_typesize, blosc_validate,
};
use zarrs_codec::{CodecPluginV2, CodecPluginV3};

zarrs_plugin::impl_extension_aliases!(BloscCodec, v3: "blosc", v2: "blosc");

// Register the V3 codec.
inventory::submit! {
    CodecPluginV3::new::<BloscCodec>()
}

// Register the V2 codec.
inventory::submit! {
    CodecPluginV2::new::<BloscCodec>()
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use crate::array::Resources;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use zarrs_codec::{ComputeResources, CowBytes};

    use super::*;
    use crate::array::{ArraySubset, BytesRepresentation, ChunkShapeTraits, data_type};
    use zarrs_codec::{BytesToBytesCodecTraits, CodecError, CodecOptions};
    use zarrs_storage::byte_range::ByteRange;

    const JSON_VALID1: &str = r#"
{
    "cname": "lz4",
    "clevel": 5,
    "shuffle": "shuffle",
    "typesize": 2,
    "blocksize": 0
}"#;

    const JSON_VALID2: &str = r#"
{
    "cname": "lz4",
    "clevel": 4,
    "shuffle": "bitshuffle",
    "typesize": 2,
    "blocksize": 0
}"#;

    const JSON_VALID3: &str = r#"
{
    "cname": "lz4",
    "clevel": 4,
    "shuffle": "noshuffle",
    "blocksize": 0
}"#;

    const JSON_INVALID1: &str = r#"
{
    "cname": "lz4",
    "clevel": 4,
    "shuffle": "bitshuffle",
    "typesize": 0,
    "blocksize": 0
}"#;

    fn codec_blosc_round_trip(json: &str) {
        let elements: Vec<u16> = (0..32).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes_representation = BytesRepresentation::FixedSize(bytes.len() as u64);

        let codec_configuration: BloscCodecConfiguration = serde_json::from_str(json).unwrap();
        let codec = BloscCodec::new_with_configuration(&codec_configuration).unwrap();

        let encoded = codec
            .encode(
                CowBytes::Borrowed(&bytes),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &bytes_representation,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(bytes, decoded.to_vec());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_round_trip1() {
        codec_blosc_round_trip(JSON_VALID1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_round_trip2() {
        codec_blosc_round_trip(JSON_VALID2);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_round_trip3() {
        codec_blosc_round_trip(JSON_VALID3);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_round_trip_snappy() {
        let json = r#"
{
    "cname": "snappy",
    "clevel": 4,
    "shuffle": "noshuffle",
    "blocksize": 0
}"#;
        codec_blosc_round_trip(json);
    }

    #[test]
    #[should_panic(expected = "typesize is a positive integer required if shuffling is enabled")]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_invalid_typesize_with_shuffling() {
        codec_blosc_round_trip(JSON_INVALID1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_partial_decode() {
        let shape = vec![NonZeroU64::new(2).unwrap(); 3];
        let data_type = data_type::uint16();

        let elements: Vec<u16> = (0..shape.num_elements_usize() as u16).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);

        let codec_configuration: BloscCodecConfiguration =
            serde_json::from_str(JSON_VALID2).unwrap();
        let codec = Arc::new(BloscCodec::new_with_configuration(&codec_configuration).unwrap());

        let decoded_len = bytes.len();
        let encoded = codec
            .encode(
                CowBytes::from(bytes),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::b2b_partial_decoder(
            codec,
            data_type,
            Some(crate::array::FillValue::from(0u16)),
            input_handle,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(partial_decoder.size_held(), decoded_len);
        let decoded = partial_decoder
            .partial_decode(
                &decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap()
            .into_fixed()
            .unwrap();

        let decoded: Vec<u16> = decoded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();

        let answer: Vec<u16> = vec![2, 6];
        assert_eq!(answer, decoded);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_partial_decode_unaligned() {
        // The decoded size (21) is not a multiple of the typesize (4)
        let bytes: Vec<u8> = (0..21).collect();
        let bytes_representation = BytesRepresentation::FixedSize(bytes.len() as u64);
        let codec_configuration: BloscCodecConfiguration = serde_json::from_str(
            JSON_VALID1
                .replace(r#""typesize": 2"#, r#""typesize": 4"#)
                .as_str(),
        )
        .unwrap();
        let codec = Arc::new(BloscCodec::new_with_configuration(&codec_configuration).unwrap());
        let encoded = codec
            .encode(
                CowBytes::from(bytes.clone()),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let partial_decoder = codec
            .partial_decoder(
                Arc::new(encoded),
                &bytes_representation,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        let decoded_regions = [
            ByteRange::FromStart(0, None),
            ByteRange::FromStart(4, Some(8)),
            ByteRange::FromStart(1, Some(6)),
            ByteRange::Suffix(5),
            // Empty byte ranges aligned to the typesize
            ByteRange::FromStart(0, Some(0)),
            ByteRange::FromStart(8, Some(0)),
        ];
        let decoded = partial_decoder
            .partial_decode_many(
                Box::new(decoded_regions.into_iter()),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(decoded[0].as_slice(), &bytes);
        assert_eq!(decoded[1].as_slice(), &bytes[4..12]);
        assert_eq!(decoded[2].as_slice(), &bytes[1..7]);
        assert_eq!(decoded[3].as_slice(), &bytes[16..]);
        assert!(decoded[4].is_empty());
        assert!(decoded[5].is_empty());

        // Byte ranges beyond the decoded size are an error
        for byte_range in [
            ByteRange::FromStart(18, Some(5)),
            ByteRange::FromStart(16, Some(8)),
            ByteRange::FromStart(22, None),
            ByteRange::Suffix(22),
            ByteRange::FromStart(1, Some(u64::MAX)),
        ] {
            assert!(matches!(
                partial_decoder.partial_decode(
                    byte_range,
                    &CodecOptions::default(),
                    &Resources::default()
                ),
                Err(CodecError::InvalidByteRangeError(_))
            ));
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_planned_decode_unaligned() {
        // The decoded size (21) is not a multiple of the typesize (4)
        let bytes: Vec<u8> = (0..21).collect();
        let bytes_representation = BytesRepresentation::FixedSize(bytes.len() as u64);
        let codec_configuration: BloscCodecConfiguration = serde_json::from_str(
            JSON_VALID1
                .replace(r#""typesize": 2"#, r#""typesize": 4"#)
                .as_str(),
        )
        .unwrap();
        let codec = Arc::new(BloscCodec::new_with_configuration(&codec_configuration).unwrap());
        let encoded = codec
            .encode(
                CowBytes::from(bytes.clone()),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let source = zarrs_codec::plan::ByteSource::range_decoded(
            encoded,
            blosc_range_decoder::blosc_range_decoder(),
            bytes_representation,
        )
        .unwrap();
        let decoded_regions = [
            ByteRange::FromStart(0, None),
            ByteRange::FromStart(4, Some(8)),
            ByteRange::FromStart(1, Some(6)),
            ByteRange::Suffix(5),
            // Empty byte ranges aligned to the typesize
            ByteRange::FromStart(0, Some(0)),
            ByteRange::FromStart(8, Some(0)),
        ];
        let zarrs_codec::plan::Reads::Present {
            slices: decoded, ..
        } = source.read_inline(&decoded_regions, false).unwrap()
        else {
            panic!("expected Present");
        };
        assert_eq!(decoded[0].as_ref(), &bytes);
        assert_eq!(decoded[1].as_ref(), &bytes[4..12]);
        assert_eq!(decoded[2].as_ref(), &bytes[1..7]);
        assert_eq!(decoded[3].as_ref(), &bytes[16..]);
        assert!(decoded[4].is_empty());
        assert!(decoded[5].is_empty());

        // Byte ranges beyond the decoded size are an error
        for byte_range in [
            ByteRange::FromStart(18, Some(5)),
            ByteRange::FromStart(16, Some(8)),
            ByteRange::FromStart(22, None),
            ByteRange::Suffix(22),
            ByteRange::FromStart(1, Some(u64::MAX)),
        ] {
            assert!(matches!(
                source.read_inline(&[byte_range], false),
                Err(CodecError::InvalidByteRangeError(_))
            ));
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_decompress_length_mismatch() {
        let bytes: Vec<u8> = (0..32).collect();
        let codec_configuration: BloscCodecConfiguration =
            serde_json::from_str(JSON_VALID1).unwrap();
        let codec = BloscCodec::new_with_configuration(&codec_configuration).unwrap();
        let encoded = codec
            .encode(
                CowBytes::from(bytes.clone()),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        assert_eq!(blosc_decompress_bytes(&encoded, 32, 1).unwrap(), bytes);
        assert_eq!(
            blosc_decompress_bytes_partial(&encoded, 4, 6, 2).unwrap(),
            &bytes[4..10]
        );

        // Fewer bytes are decompressed than requested
        assert!(blosc_decompress_bytes(&encoded, 33, 1).is_err());
        assert!(blosc_decompress_bytes_partial(&encoded, 4, 7, 2).is_err());
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    #[cfg_attr(miri, ignore)]
    async fn codec_blosc_async_partial_decode() {
        let shape = vec![NonZeroU64::new(2).unwrap(); 3];
        let data_type = data_type::uint16();

        let elements: Vec<u16> = (0..shape.num_elements_usize() as u16).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);

        let codec_configuration: BloscCodecConfiguration =
            serde_json::from_str(JSON_VALID2).unwrap();
        let codec = Arc::new(BloscCodec::new_with_configuration(&codec_configuration).unwrap());

        let encoded = codec
            .encode(
                CowBytes::from(bytes),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::b2b_async_partial_decoder(
            codec,
            data_type,
            Some(crate::array::FillValue::from(0u16)),
            input_handle,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap();
        let decoded = partial_decoder
            .partial_decode(
                &decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap()
            .into_fixed()
            .unwrap();

        let decoded: Vec<u16> = decoded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();

        let answer: Vec<u16> = vec![2, 6];
        assert_eq!(answer, decoded);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn codec_blosc_decode_into() {
        let codec_configuration: BloscCodecConfiguration =
            serde_json::from_str(JSON_VALID1).unwrap();
        let codec = BloscCodec::new_with_configuration(&codec_configuration).unwrap();
        crate::array::codec::bytes_to_bytes::check_bytes_decode_into(
            &codec,
            &crate::array::transmute_to_bytes_vec((0..4096u16).collect::<Vec<_>>()),
            1,
            // Bytes that are not a blosc buffer
            |_| vec![vec![0u8; 64]],
        );
    }
}
