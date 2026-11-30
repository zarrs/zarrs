//! The `pcodec` array to bytes codec (Experimental).
//!
//! <div class="warning">
//! This codec is experimental and may be incompatible with other Zarr V3 implementations.
//! </div>
//!
//! [Pcodec](https://github.com/mwlon/pcodec) (or Pco, pronounced "pico") losslessly compresses and decompresses numerical sequences with high compression ratio and fast speed.
//!
//! This codec requires the `pcodec` feature, which is disabled by default.
//!
//! ### Compatible Implementations:
//! This codec is fully compatible with the `numcodecs.pcodec` codec in `zarr-python`.
//!
//! ### Specification
//! - <https://github.com/zarr-developers/zarr-extensions/tree/numcodecs/codecs/numcodecs.pcodec>
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `numcodecs.pcodec`
//! - `https://codec.zarrs.dev/array_to_bytes/pcodec` (written by `zarrs` 0.13 to 0.19)
//! - `pcodec` (unregistered, written by `zarrs` 0.11 and 0.12)
//!
//! ### Codec `id` Aliases (Zarr V2)
//! - `pcodec`
//!
//! ### Codec `configuration` Example - [`PcodecCodecConfiguration`]:
//! ```rust
//! # let JSON = r#"
//! {
//!     "level": 5,
//!     "mode_spec": "auto",
//!     "delta_spec": "auto",
//!     "paging_spec": "equal_pages_up_to",
//!     "delta_encoding_order": null,
//!     "equal_pages_up_to": 262144
//! }
//! # "#;
//! # use zarrs::metadata_ext::codec::pcodec::PcodecCodecConfiguration;
//! # serde_json::from_str::<PcodecCodecConfiguration>(JSON).unwrap();
//! ```

mod pcodec_codec;

use std::sync::Arc;

pub use pcodec_codec::PcodecCodec;
use zarrs_metadata::v2::MetadataV2;
use zarrs_metadata::v3::MetadataV3;

use zarrs_codec::{Codec, CodecPluginV2, CodecPluginV3, CodecTraitsV2, CodecTraitsV3};
pub use zarrs_metadata_ext::codec::pcodec::{
    PcodecCodecConfiguration, PcodecCodecConfigurationLegacy, PcodecCodecConfigurationV1,
    PcodecCompressionLevel, PcodecDeltaEncodingOrder,
};

zarrs_plugin::impl_extension_aliases!(PcodecCodec,
    v3: "numcodecs.pcodec", [
        // Written by zarrs 0.13 to 0.19
        "https://codec.zarrs.dev/array_to_bytes/pcodec",
        // UNREGISTERED: A name written by zarrs 0.11 and 0.12, read for backwards compatibility
        "pcodec",
    ],
    v2: "pcodec"
);

// Register the V3 codec.
inventory::submit! {
    CodecPluginV3::new::<PcodecCodec>()
}
// Register the V2 codec.
inventory::submit! {
    CodecPluginV2::new::<PcodecCodec>()
}

impl CodecTraitsV3 for PcodecCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration = metadata.to_typed_configuration()?;
        let codec = Arc::new(PcodecCodec::new_with_configuration(&configuration)?);
        Ok(Codec::ArrayToBytes(codec))
    }
}

impl CodecTraitsV2 for PcodecCodec {
    fn create(metadata: &MetadataV2) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration: PcodecCodecConfiguration = metadata.to_typed_configuration()?;
        let codec = Arc::new(PcodecCodec::new_with_configuration(&configuration)?);
        Ok(Codec::ArrayToBytes(codec))
    }
}

// Re-export the trait and macro from zarrs_data_type
pub use zarrs_data_type::codec_traits::pcodec::{
    PcodecDataTypeExt, PcodecDataTypePlugin, PcodecDataTypeTraits, PcodecElementType,
    impl_pcodec_data_type_traits,
};

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use crate::array::Resources;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use super::super::decode_into_test_util::decode_into_view;
    use super::*;
    use crate::array::{
        ArrayBytes, ArraySubset, ChunkShape, ChunkShapeTraits, CowBytes, DataType, FillValue,
        data_type, transmute_to_bytes_vec,
    };
    use zarrs_codec::{
        CodecOptions, CodecSpecificOptions, ComputeResources, UnboundArrayToBytesCodecTraits,
    };

    const JSON_VALID: &str = r#"{
        "level": 8,
        "delta_encoding_order": 2,
        "mode_spec": "auto",
        "equal_pages_up_to": 262144
    }"#;

    #[test]
    fn codec_pcodec_legacy_metadata() {
        for (name, configuration) in [
            // zarrs 0.11 and 0.12
            (
                "pcodec",
                serde_json::json!({"level": 8, "delta_encoding_order": null, "int_mult_spec": true, "float_mult_spec": true, "max_page_n": 262_144}),
            ),
            // zarrs 0.15
            (
                "https://codec.zarrs.dev/array_to_bytes/pcodec",
                serde_json::json!({"level": 8, "delta_encoding_order": null, "mode_spec": "auto", "max_page_n": 262_144}),
            ),
        ] {
            let metadata =
                MetadataV3::new_with_serializable_configuration(name.to_string(), &configuration)
                    .unwrap();
            let codec = Codec::from_metadata(&metadata).unwrap();
            assert!(matches!(codec, Codec::ArrayToBytes(_)));
        }
    }

    #[test]
    fn codec_pcodec_configuration() {
        let codec_configuration: PcodecCodecConfiguration =
            serde_json::from_str(JSON_VALID).unwrap();
        let _ = PcodecCodec::new_with_configuration(&codec_configuration);
    }

    fn codec_pcodec_round_trip_impl(
        codec: &PcodecCodec,
        data_type: DataType,
        fill_value: impl Into<FillValue>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let chunk_shape = vec![NonZeroU64::new(10).unwrap(), NonZeroU64::new(10).unwrap()];
        let fill_value = fill_value.into();
        let size = chunk_shape.num_elements_usize()
            * data_type
                .as_fixed()
                .expect("expected fixed data type")
                .size();
        let bytes: Vec<u8> = (0..size).map(|s| s as u8).collect();
        let bytes: ArrayBytes = bytes.into();

        let codec = Arc::new(codec.clone()).with_context(
            data_type,
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )?;
        let max_encoded_size = codec.encoded_representation(chunk_shape.as_slice())?;
        let encoded = codec.encode(
            bytes.clone(),
            chunk_shape.as_slice(),
            &CodecOptions::default(),
            &ComputeResources::default(),
        )?;
        assert!((encoded.len() as u64) <= max_encoded_size.size().unwrap());
        let decoded = codec
            .decode(
                encoded,
                chunk_shape.as_slice(),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(bytes, decoded);
        Ok(())
    }

    #[test]
    fn codec_pcodec_round_trip_u16() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::uint16(),
            0u16,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_u32() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::uint32(),
            0u32,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_u64() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::uint64(),
            0u64,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_i16() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::int16(),
            0i16,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_i32() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::int32(),
            0i32,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_i64() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::int64(),
            0i64,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_f16() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::float16(),
            half::f16::from_f32(0.0),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_f32() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::float32(),
            0f32,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_f64() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::float64(),
            0f64,
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_complex_float16() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::complex_float16(),
            num::complex::Complex::<half::f16>::new(
                half::f16::from_f32(0f32),
                half::f16::from_f32(0f32),
            ),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_complex_float32() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::complex_float32(),
            num::complex::Complex::<f32>::new(0f32, 0f32),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_complex_float64() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::complex_float64(),
            num::complex::Complex::<f64>::new(0f64, 0f64),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_complex64() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::complex64(),
            num::complex::Complex32::new(0f32, 0f32),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_complex128() {
        codec_pcodec_round_trip_impl(
            &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
            data_type::complex128(),
            num::complex::Complex64::new(0f64, 0f64),
        )
        .unwrap();
    }

    #[test]
    fn codec_pcodec_round_trip_u8() {
        assert!(
            codec_pcodec_round_trip_impl(
                &PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                    .unwrap(),
                data_type::uint8(),
                0u8,
            )
            .is_err()
        );
    }

    #[test]
    fn codec_pcodec_partial_decode() {
        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint32();
        let fill_value = FillValue::from(0u32);
        let elements: Vec<u32> = (0..chunk_shape.num_elements_usize() as u32).collect();
        let bytes = transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        let unbound_codec = Arc::new(
            PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
        );
        let codec = unbound_codec
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..3, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::unbound_a2b_partial_decoder(
            unbound_codec,
            data_type,
            Some(fill_value),
            input_handle,
            &chunk_shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(partial_decoder.size_held(), bytes.size()); // codec chain caches decoded pcodec bytes
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                &decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();

        let decoded_partial_chunk: Vec<u8> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<1>()
            .0
            .iter()
            .map(|b| u8::from_ne_bytes(*b))
            .collect();
        let answer: Vec<u32> = vec![4, 8];
        assert_eq!(transmute_to_bytes_vec(answer), decoded_partial_chunk);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_pcodec_async_partial_decode() {
        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint32();
        let fill_value = FillValue::from(0u32);
        let elements: Vec<u32> = (0..chunk_shape.num_elements_usize() as u32).collect();
        let bytes = transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        let unbound_codec = Arc::new(
            PcodecCodec::new_with_configuration(&serde_json::from_str(JSON_VALID).unwrap())
                .unwrap(),
        );
        let codec = unbound_codec
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..3, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::unbound_a2b_async_partial_decoder(
            unbound_codec,
            data_type,
            Some(fill_value),
            input_handle,
            &chunk_shape,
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
            .unwrap();

        let decoded_partial_chunk: Vec<u8> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<1>()
            .0
            .iter()
            .map(|b| u8::from_ne_bytes(*b))
            .collect();
        let answer: Vec<u32> = vec![4, 8];
        assert_eq!(transmute_to_bytes_vec(answer), decoded_partial_chunk);
    }

    /// `decode_into` decompresses into an output that is one contiguous region and is aligned to
    /// the element type, and otherwise decodes and copies. Both match `decode`.
    #[test]
    fn codec_pcodec_decode_into() -> Result<(), Box<dyn std::error::Error>> {
        let chunk_shape = vec![NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let configuration = serde_json::from_str(JSON_VALID).unwrap();
        let codec = PcodecCodec::new_with_configuration(&configuration).unwrap();
        let cases: Vec<(DataType, FillValue)> = vec![
            (data_type::uint16(), FillValue::from(0u16)),
            (data_type::int64(), FillValue::from(0i64)),
            (
                data_type::float16(),
                FillValue::from(half::f16::from_f32(0.0)),
            ),
            (data_type::float32(), FillValue::from(0f32)),
            (
                data_type::complex64(),
                FillValue::from(num::complex::Complex32::new(0.0, 0.0)),
            ),
        ];
        for (data_type, fill_value) in cases {
            let element_size = data_type
                .as_fixed()
                .expect("expected fixed data type")
                .size();
            let bytes: Vec<u8> = (0..16 * element_size)
                .map(|i| u8::try_from(i * 7 % 256).unwrap())
                .collect();
            let codec = Arc::new(codec.clone()).with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )?;
            let encoded = codec.encode(
                bytes.clone().into(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )?;
            let decoded = codec
                .decode(
                    encoded.clone(),
                    &chunk_shape,
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )?
                .into_fixed()?
                .to_vec();
            assert_eq!(decoded, bytes);

            // One contiguous region, aligned and not aligned to the element type
            for offset in [0, 1] {
                let output = decode_into_view(
                    &codec,
                    &encoded,
                    &chunk_shape,
                    [4, 4],
                    4,
                    offset,
                    element_size,
                );
                assert_eq!(output?, decoded);
            }

            // Four contiguous regions, with the rest of the output unchanged
            let output =
                decode_into_view(&codec, &encoded, &chunk_shape, [4, 4], 8, 0, element_size)?;
            let row = 4 * element_size;
            for (output_row, decoded_row) in
                std::iter::zip(output.chunks_exact(2 * row), decoded.chunks_exact(row))
            {
                assert_eq!(&output_row[..row], decoded_row);
                assert!(output_row[row..].iter().all(|byte| *byte == 0xFF));
            }

            // Truncated encoded bytes, and an output with fewer and more elements than the chunk
            let truncated = CowBytes::from(encoded[..encoded.len() / 2].to_vec());
            assert!(
                decode_into_view(&codec, &truncated, &chunk_shape, [4, 4], 4, 0, element_size)
                    .is_err()
            );
            assert!(
                decode_into_view(&codec, &encoded, &chunk_shape, [4, 2], 2, 0, element_size)
                    .is_err()
            );
            assert!(
                decode_into_view(&codec, &encoded, &chunk_shape, [4, 8], 8, 0, element_size)
                    .is_err()
            );

            // A stream with fewer and more elements than the output is an error
            for (stream_bytes, stream_columns) in [
                (bytes[..8 * element_size].to_vec(), 2),
                ([&bytes[..], &bytes[..]].concat(), 8),
            ] {
                let stream_shape = vec![
                    NonZeroU64::new(4).unwrap(),
                    NonZeroU64::new(stream_columns).unwrap(),
                ];
                let stream = codec.encode(
                    stream_bytes.into(),
                    &stream_shape,
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )?;
                assert!(matches!(
                    decode_into_view(&codec, &stream, &chunk_shape, [4, 4], 4, 0, element_size),
                    Err(zarrs_codec::CodecError::UnexpectedChunkDecodedSize(_))
                ));
            }
        }
        Ok(())
    }
}
