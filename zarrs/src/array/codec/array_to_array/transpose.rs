//! The `transpose` array to array codec (Core).
//!
//! Permutes the dimensions of arrays.
//!
//! ### Compatible Implementations
//! This is a core codec and should be compatible with all Zarr V3 implementations that support it.
//!
//! ### Specification
//! - <https://zarr-specs.readthedocs.io/en/latest/v3/codecs/transpose/index.html>
//! - <https://github.com/zarr-developers/zarr-extensions/tree/main/codecs/transpose>
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `transpose`
//!
//! ### Codec `id` Aliases (Zarr V2)
//! None
//!
//! ### Codec `configuration` Example - [`TransposeCodecConfiguration`]:
//! ```rust
//! # let JSON = r#"
//! {
//!     "order": [2, 1, 0]
//! }
//! # "#;
//! # use zarrs::metadata_ext::codec::transpose::TransposeCodecConfiguration;
//! # let configuration: TransposeCodecConfiguration = serde_json::from_str(JSON).unwrap();
//! ```
//!
//! ### Subchunking
//!
//! A codec chain maps the decoded chunk grid through `transpose` before asking
//! a downstream codec, such as `sharding`, for its subchunks. The sharding
//! chunk shape is expressed in the transposed representation. On decode,
//! `transpose` applies the inverse permutation to the subchunk grid:
//!
//! ```text
//! decoded chunk [2, 3]           encoded chunk [3, 2]
//! +-----------+                  +-------+
//! | a  b  c   | -- transpose --> | a  d  |
//! | d  e  f   |    order [1, 0]  | b  e  |
//! +-----------+    (encode)      | c  f  |
//!                                +-------+
//!                                   | sharding codec
//!                                   | chunk_shape: [1, 2]
//!                                   | (encode)
//!                                   v
//! decoded subchunks [2, 1]       encoded subchunks [1, 2]
//! +---+---+---+                  +-------+
//! | a | b | c | <- transpose --  | a  d  |
//! | d | e | f |    order [1, 0]  +-------+
//! +---+---+---+    (decode)      | b  e  |
//!                                +-------+
//!                                | c  f  |
//!                                +-------+
//! ```
//!
//! Every rectilinear edge-length sequence is preserved, including varying
//! edges; this codec neither splits nor combines spans. The permutation length
//! must match both grids' dimensionality. The mapped grid is rectilinear, so a
//! non-rectilinear grid cannot retain topology not represented by independent
//! per-axis edge lengths. If an earlier codec has already made the grid
//! chunk-local, transpose preserves that capability and applies the
//! permutation when each concrete chunk grid is resolved.

mod transpose_codec;
mod transpose_codec_partial;

use std::num::NonZeroU64;
use std::sync::Arc;

pub use transpose_codec::TransposeCodec;
use zarrs_metadata::v3::MetadataV3;

use crate::array::array_bytes_internal::offsets_from_usize;
use crate::array::{
    ArrayBytes, ArrayIndices, ArraySubset, ArraySubsetTraits, CowBytes, DataType, Indexer,
    IndexerError,
};
use zarrs_codec::{
    ArrayBytesMask, ArrayBytesOffsets, Codec, CodecError, CodecPluginV3, CodecTraitsV3,
};
pub use zarrs_metadata_ext::codec::transpose::{
    TransposeCodecConfiguration, TransposeCodecConfigurationV1, TransposeOrder, TransposeOrderError,
};

zarrs_plugin::impl_extension_aliases!(TransposeCodec, v3: "transpose");

// Register the V3 codec.
inventory::submit! {
    CodecPluginV3::new::<TransposeCodec>()
}

impl CodecTraitsV3 for TransposeCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration: TransposeCodecConfiguration = metadata.to_typed_configuration()?;
        let codec = Arc::new(TransposeCodec::new_with_configuration(&configuration)?);
        Ok(Codec::ArrayToArray(codec))
    }
}

/// Compute the inverse permutation order.
///
/// For a permutation `p`, returns the inverse permutation `p_inv` such that
/// `p_inv[p[i]] = i` for all `i`.
pub(crate) fn inverse_permutation(order: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; order.len()];
    for (i, &val) in order.iter().enumerate() {
        inverse[val] = i;
    }
    inverse
}

fn transpose_array(
    transpose_order: &[usize],
    untransposed_shape: &[u64],
    bytes_per_element: usize,
    data: &[u8],
) -> Result<Vec<u8>, ndarray::ShapeError> {
    // Create an array view of the data
    let mut shape_n = Vec::with_capacity(untransposed_shape.len() + 1);
    for size in untransposed_shape {
        shape_n.push(usize::try_from(*size).unwrap());
    }
    shape_n.push(bytes_per_element);
    let array = ndarray::ArrayViewD::<u8>::from_shape(shape_n, data)?;

    // Transpose the data
    let array_transposed = array.permuted_axes(transpose_order);
    if array_transposed.is_standard_layout() {
        Ok(array_transposed.to_owned().into_raw_vec_and_offset().0)
    } else {
        Ok(array_transposed
            .as_standard_layout()
            .into_owned()
            .into_raw_vec_and_offset()
            .0)
    }
}

fn permute<T: Copy, C: FromIterator<T>>(v: &[T], order: &[usize]) -> Option<C> {
    (v.len() == order.len()).then(|| order.iter().map(|&axis| v[axis]).collect())
}

fn transpose_vlen<'a>(
    bytes: &CowBytes,
    offsets: &ArrayBytesOffsets,
    shape: &[usize],
    order: Vec<usize>,
) -> ArrayBytes<'a> {
    debug_assert_eq!(shape.len(), order.len());

    // Get the transposed element indices
    let ndarray_indices =
        ndarray::ArrayD::from_shape_vec(shape, (0..shape.iter().product()).collect()).unwrap();
    let ndarray_indices_transposed = ndarray_indices.permuted_axes(order);

    // Collect the new bytes/offsets
    let mut bytes_new = Vec::with_capacity(bytes.len());
    let mut offsets_new = Vec::with_capacity(offsets.len());
    for idx in &ndarray_indices_transposed {
        offsets_new.push(bytes_new.len());
        bytes_new.extend_from_slice(&bytes[offsets.element_range(*idx)]);
    }
    offsets_new.push(bytes_new.len());
    let offsets_new = offsets_from_usize(offsets_new).unwrap();
    unsafe {
        // SAFETY: The last offset is equal to the length of the bytes
        ArrayBytes::new_vlen_unchecked(bytes_new, offsets_new)
    }
}

fn get_transposed_array_subset(
    order: &[usize],
    shape: &[NonZeroU64],
    decoded_region: &dyn ArraySubsetTraits,
) -> Result<ArraySubset, CodecError> {
    decoded_region.validate(bytemuck::must_cast_slice(shape))?;

    let start: ArrayIndices =
        permute(&decoded_region.start(), order).expect("matching dimensionality");
    let size: ArrayIndices =
        permute(&decoded_region.shape(), order).expect("matching dimensionality");
    let ranges = start.iter().zip(size).map(|(&st, si)| st..(st + si));
    Ok(ArraySubset::from(ranges))
}

fn get_transposed_indexer(
    order: &[usize],
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
) -> Result<impl Indexer + use<>, CodecError> {
    // Permuting an out-of-bounds index yields an index that is out-of-bounds of the permuted
    // shape, but it is reported in encoded coordinates. Validate here for a useful error.
    indexer.validate(bytemuck::must_cast_slice(shape))?;

    Ok(indexer
        .iter_indices()
        .map(|indices| {
            permute::<_, ArrayIndices>(&indices, order).expect("matching dimensionality")
        })
        .collect::<Vec<_>>())
}

/// Apply a transpose permutation to array bytes.
///
/// # Arguments
/// * `bytes` - The input array bytes to transpose
/// * `input_shape` - The shape of the input array
/// * `permutation` - The permutation order to apply
/// * `data_type` - The data type of the array elements
///
/// The output shape will be `permute(input_shape, permutation)`.
pub(crate) fn apply_permutation<'a>(
    bytes: &ArrayBytes<'a>,
    input_shape: &[u64],
    permutation: &[usize],
    data_type: &DataType,
) -> Result<ArrayBytes<'a>, CodecError> {
    if input_shape.len() != permutation.len() {
        return Err(IndexerError::new_incompatible_dimensionality(
            input_shape.len(),
            permutation.len(),
        )
        .into());
    }

    let num_elements = input_shape.iter().product();
    bytes.validate(num_elements, data_type)?;

    match (bytes, data_type) {
        (ArrayBytes::Variable(vlen_bytes), DataType::Variable(_)) => {
            let bytes = vlen_bytes.bytes();
            let offsets = vlen_bytes.offsets();
            let shape: Vec<usize> = input_shape
                .iter()
                .map(|s| usize::try_from(*s).unwrap())
                .collect();
            Ok(transpose_vlen(bytes, offsets, &shape, permutation.to_vec()))
        }
        (ArrayBytes::Fixed(bytes), DataType::Fixed(fixed)) => {
            // For fixed-size types, add an extra dimension for the element bytes
            let mut order_with_bytes = permutation.to_vec();
            order_with_bytes.push(permutation.len());
            let bytes = transpose_array(&order_with_bytes, input_shape, fixed.size(), bytes)
                .map_err(|_| CodecError::Other("transpose_array error".to_string()))?;
            Ok(ArrayBytes::from(bytes))
        }
        (ArrayBytes::Optional(optional_bytes), DataType::Optional(optional)) => {
            let inner_data_type = optional.data_type();
            let data = apply_permutation(
                optional_bytes.data(),
                input_shape,
                permutation,
                inner_data_type,
            )?;
            let mut order_with_bytes = permutation.to_vec();
            order_with_bytes.push(permutation.len());
            let mask = transpose_array(&order_with_bytes, input_shape, 1, optional_bytes.mask())
                .map_err(|_| CodecError::Other("transpose_array error".to_string()))?;
            // SAFETY: permutation preserves the source mask's values
            let mask = unsafe { ArrayBytesMask::new_unchecked(mask) };
            Ok(data.with_optional_mask(mask))
        }
        (_, _) => Err(CodecError::Other(
            "dev error: transpose data type mismatch".to_string(),
        )),
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use crate::array::Resources;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use super::*;
    use crate::array::{ArrayBytes, ArraySubset, ChunkShapeTraits, DataType, FillValue, data_type};
    use zarrs_codec::{
        CodecOptions, CodecSpecificOptions, ComputeResources, UnboundArrayToArrayCodecTraits,
    };

    fn codec_transpose_round_trip_impl(
        json: &str,
        data_type: DataType,
        fill_value: impl Into<FillValue>,
    ) {
        let shape = vec![
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(3).unwrap(),
        ];
        let fill_value = fill_value.into();
        let size = shape.num_elements_usize()
            * data_type
                .as_fixed()
                .expect("expected fixed data type")
                .size();
        let bytes: Vec<u8> = (0..size).map(|s| s as u8).collect();
        let bytes: ArrayBytes = bytes.into();

        let configuration: TransposeCodecConfiguration = serde_json::from_str(json).unwrap();
        let codec = Arc::new(TransposeCodec::new_with_configuration(&configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes.clone(),
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(bytes, decoded);
    }

    #[test]
    fn codec_transpose_round_trip_array1() {
        const JSON: &str = r#"{
            "order": [0, 2, 1]
        }"#;
        codec_transpose_round_trip_impl(JSON, data_type::uint8(), 0u8);
    }

    #[test]
    fn codec_transpose_round_trip_array2() {
        const JSON: &str = r#"{
            "order": [2, 1, 0]
        }"#;
        codec_transpose_round_trip_impl(JSON, data_type::uint16(), 0u16);
    }

    #[test]
    fn codec_transpose_round_trip_vlen_string() {
        use crate::array::Element;

        // Create a 2x3 array of strings
        let shape = vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(3).unwrap()];
        let data_type = data_type::string();
        let fill_value = FillValue::from("");

        // Create test data: 6 strings in row-major order
        let strings: Vec<&str> = vec!["s00", "s01a", "s02ab", "s10abc", "s11abcd", "s12abcde"];
        let bytes = Element::into_array_bytes(&data_type::string(), strings).unwrap();

        // Create transpose codec with order [1, 0] (swap axes)
        let codec = Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap()))
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes.clone(),
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        assert_eq!(bytes, decoded);
    }

    #[test]
    fn apply_permutation_optional() {
        // Shape [2, 3], row-major: [[0, 1, 2], [3, 4, 5]], elements 1 and 5 are null
        let data = ArrayBytes::new_flen((0u8..6).collect::<Vec<u8>>());
        let mask = vec![true, false, true, true, true, false];
        let original = data.with_optional_mask(mask);
        let data_type = data_type::uint8().to_optional();

        let encoded = apply_permutation(&original, &[2, 3], &[1, 0], &data_type).unwrap();
        let ArrayBytes::Optional(encoded_optional) = &encoded else {
            panic!("expected optional bytes");
        };
        assert_eq!(
            encoded_optional.data(),
            &ArrayBytes::new_flen(vec![0u8, 3, 1, 4, 2, 5])
        );
        assert_eq!(encoded_optional.mask().as_ref(), &[1u8, 1, 0, 1, 1, 0]);

        let decoded = apply_permutation(&encoded, &[3, 2], &[1, 0], &data_type).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn codec_transpose_round_trip_optional_string() {
        use crate::array::Element;

        let shape = vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(3).unwrap()];
        let data_type = data_type::string().to_optional();
        let elements: Vec<Option<&str>> = vec![
            Some("a"),
            None,
            Some("ccc"),
            Some("dddd"),
            None,
            Some("ffffff"),
        ];
        let bytes = Element::into_array_bytes(&data_type, elements).unwrap();

        let codec = Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap()))
            .with_context(
                data_type,
                Some(FillValue::new_optional_null()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let encoded = codec
            .encode(
                bytes.clone(),
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded = codec
            .decode(
                encoded,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(bytes, decoded);
    }

    #[test]
    fn apply_permutation_vlen_string() {
        use crate::array::Element;

        // Test apply_permutation with vlen data (used by partial encode/decode)
        // This tests a non-square shape to catch shape mismatch bugs
        // Original shape: 2x3, Transposed shape: 3x2
        let order = TransposeOrder::new(&[1, 0]).unwrap();

        // Create test data: 6 strings in row-major order for shape [2, 3]
        // [[s00, s01, s02], [s10, s11, s12]]
        let strings: Vec<&str> = vec!["s00", "s01a", "s02ab", "s10abc", "s11abcd", "s12abcde"];
        let original = Element::into_array_bytes(&data_type::string(), strings).unwrap();

        // Encode: apply transpose order [1, 0] to get shape [3, 2]
        // Transposed should be: [[s00, s10], [s01, s11], [s02, s12]]
        let transposed_strings: Vec<&str> =
            vec!["s00", "s10abc", "s01a", "s11abcd", "s02ab", "s12abcde"];
        let expected_transposed =
            Element::into_array_bytes(&data_type::string(), transposed_strings).unwrap();

        // Test encoding (forward permutation)
        let encoded =
            apply_permutation(&original, &[2, 3], &order.0, &data_type::string()).unwrap();
        assert_eq!(encoded, expected_transposed);

        // Test decoding (inverse permutation)
        // Inverse of [1, 0] is [1, 0]
        let order_decode = [1, 0];
        let decoded =
            apply_permutation(&encoded, &[3, 2], &order_decode, &data_type::string()).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn codec_transpose_plan_decode_into_owned_target() {
        use crate::array::codec::{BytesCodec, CodecChain, driver};
        use zarrs_codec::ArrayToBytesCodecTraits;
        use zarrs_codec::plan::{ByteSource, DecodeRequest, OwnedOutput, PlanIndexer, TaskTarget};

        let shape = [NonZeroU64::new(3).unwrap(), NonZeroU64::new(4).unwrap()];
        let elements: Vec<u16> = (0..12).collect();
        let chain = CodecChain::new(
            vec![Arc::new(TransposeCodec::new(
                TransposeOrder::new(&[1, 0]).unwrap(),
            ))],
            Arc::new(BytesCodec::default()),
            vec![],
        )
        .with_context(
            data_type::uint16(),
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
        let encoded = chain
            .encode(
                crate::array::transmute_to_bytes_vec(elements).into(),
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // The transpose permutes the owned target in place before the bytes codec decodes into it.
        let (owned, target) = OwnedOutput::new(&data_type::uint16(), &[2, 3])
            .unwrap()
            .unwrap();
        let task = chain
            .plan_decode(
                ByteSource::memory(encoded),
                &shape,
                DecodeRequest {
                    indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[0..2, 1..4])),
                    target: TaskTarget::Owned(target),
                },
                &CodecOptions::default(),
            )
            .unwrap();
        // The source is in memory, so the handle is never read.
        let handle: Vec<u8> = Vec::new();
        driver::drive(
            task,
            &handle,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        let bytes = owned.into_array_bytes().unwrap();
        assert_eq!(
            crate::array::convert_from_bytes_slice::<u16>(&bytes.into_fixed().unwrap()),
            [1, 2, 3, 5, 6, 7]
        );
    }

    #[test]
    fn codec_transpose_partial_decode() {
        let codec = Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap()));

        let elements: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let shape = vec![NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let data_type = data_type::float32();
        let fill_value = FillValue::from(0.0f32);
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        let unbound_codec = codec;
        let codec = unbound_codec
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let encoded = codec
            .encode(
                bytes,
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let input_handle = Arc::new(encoded.into_fixed().unwrap());
        let partial_decoder = crate::array::codec::test_helpers::a2a_partial_decoder(
            unbound_codec,
            data_type,
            Some(fill_value),
            input_handle.clone(),
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(partial_decoder.size_held(), input_handle.len()); // transpose partial decoder does not hold bytes
        let decoded_regions = [
            ArraySubset::new_with_ranges(&[0..4, 0..4]),
            ArraySubset::new_with_ranges(&[1..3, 1..4]),
            ArraySubset::new_with_ranges(&[2..4, 0..2]),
        ];
        let answer: &[Vec<f32>] = &[
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ],
            vec![5.0, 6.0, 7.0, 9.0, 10.0, 11.0],
            vec![8.0, 9.0, 12.0, 13.0],
        ];
        for (decoded_region, expected) in decoded_regions.into_iter().zip(answer.iter()) {
            let decoded_partial_chunk = partial_decoder
                .partial_decode(
                    &decoded_region,
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap();
            let decoded_partial_chunk = crate::array::convert_from_bytes_slice::<f32>(
                &decoded_partial_chunk.into_fixed().unwrap(),
            );
            assert_eq!(expected, &decoded_partial_chunk);
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_transpose_async_partial_decode() {
        let elements: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let shape = vec![NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let data_type = data_type::float32();
        let fill_value = FillValue::from(0.0f32);
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();
        let unbound_codec = Arc::new(TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap()));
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
                &shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let input_handle = Arc::new(encoded.into_fixed().unwrap());
        let partial_decoder = crate::array::codec::test_helpers::a2a_async_partial_decoder(
            unbound_codec,
            data_type,
            Some(fill_value),
            input_handle,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap();
        let decoded_regions = [
            ArraySubset::new_with_ranges(&[0..4, 0..4]),
            ArraySubset::new_with_ranges(&[1..3, 1..4]),
            ArraySubset::new_with_ranges(&[2..4, 0..2]),
        ];
        let answer: &[Vec<f32>] = &[
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ],
            vec![5.0, 6.0, 7.0, 9.0, 10.0, 11.0],
            vec![8.0, 9.0, 12.0, 13.0],
        ];
        for (decoded_region, answer) in decoded_regions.into_iter().zip(answer.iter()) {
            let decoded_partial_chunk = partial_decoder
                .partial_decode(
                    &decoded_region,
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .unwrap();
            let decoded_partial_chunk = crate::array::convert_from_bytes_slice::<f32>(
                &decoded_partial_chunk.into_fixed().unwrap(),
            );
            assert_eq!(answer, &decoded_partial_chunk);
        }
    }
}
