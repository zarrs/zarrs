//! The `test_unbounded` bytes to bytes codec.
//!
//! This is used in tests to validate behaviour for codecs with an unbounded encoded size.

mod test_unbounded_codec;
mod test_unbounded_partial_decoder;

pub use test_unbounded_codec::TestUnboundedCodec;

#[cfg(test)]
mod tests {
    use crate::array::Resources;
    use std::sync::Arc;
    use zarrs_codec::{ComputeResources, CowBytes};

    use super::*;
    use crate::array::BytesRepresentation;
    use zarrs_codec::{BytesToBytesCodecTraits, CodecOptions};

    #[test]
    fn codec_test_unbounded_round_trip1() {
        let elements: Vec<u16> = (0..32).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes_representation = BytesRepresentation::FixedSize(bytes.len() as u64);

        let codec: TestUnboundedCodec = TestUnboundedCodec::new();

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
    fn codec_test_unbounded_partial_decode() {
        let elements: Vec<u16> = (0..8).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let decoded_len = bytes.len();
        let shape = [std::num::NonZeroU64::new(8).unwrap()];

        let codec = Arc::new(TestUnboundedCodec::new());

        let encoded = codec
            .encode(
                CowBytes::from(bytes),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_indices: Vec<Vec<u64>> = vec![vec![2], vec![3], vec![5]];

        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::b2b_partial_decoder(
            codec,
            crate::array::data_type::uint16(),
            Some(crate::array::FillValue::from(0u16)),
            input_handle,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(partial_decoder.size_held(), decoded_len); // codec chain caches decoded test_unbounded bytes
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                &decoded_indices,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap()
            .into_fixed()
            .unwrap();

        let decoded_partial_chunk: Vec<u16> = decoded_partial_chunk
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        let answer: Vec<u16> = vec![2, 3, 5];
        assert_eq!(answer, decoded_partial_chunk);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_test_unbounded_async_partial_decode() {
        use zarrs_codec::CodecOptions;

        let elements: Vec<u16> = (0..8).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let shape = [std::num::NonZeroU64::new(8).unwrap()];

        let codec = Arc::new(TestUnboundedCodec::new());

        let encoded = codec
            .encode(
                CowBytes::from(bytes),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_indices: Vec<Vec<u64>> = vec![vec![2], vec![3], vec![5]];

        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::b2b_async_partial_decoder(
            codec,
            crate::array::data_type::uint16(),
            Some(crate::array::FillValue::from(0u16)),
            input_handle,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap();
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                &decoded_indices,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap()
            .into_fixed()
            .unwrap();

        let decoded_partial_chunk: Vec<u16> = decoded_partial_chunk
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        let answer: Vec<u16> = vec![2, 3, 5];
        assert_eq!(answer, decoded_partial_chunk);
    }
}
