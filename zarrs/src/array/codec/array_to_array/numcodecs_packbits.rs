//! The `numcodecs.packbits` array to array codec.
//!
//! Packs `bool` elements into a one-dimensional `uint8` array, eight to a byte, as in `numcodecs.PackBits`.
//! Later array-to-array codecs and the array-to-bytes codec operate on the packed `uint8` array.
//!
//! Each byte is filled from its most significant bit, as in `numpy.packbits`, and is preceded by a byte holding the number of padding bits in the last byte.
//! This is the `first_byte` padding encoding of the [`packbits`](crate::array::codec::array_to_bytes::packbits) codec, but that fills each byte from its least significant bit.
//!
//! This is a legacy codec for migrating Zarr V2 data to Zarr V3. Prefer the `packbits` codec for new data.
//! See <https://github.com/zarr-developers/zarr-extensions/issues/85>.
//!
//! ### Compatible Implementations
//! This codec is compatible with the `numcodecs.packbits` codec in `zarr-python`.
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `numcodecs.packbits`
//!
//! ### Codec `id` Aliases (Zarr V2)
//! - `packbits`
//!
//! ### Codec `configuration` Example
//! This codec has no configuration. An `id` of `packbits` written by older Python is accepted.
//! ```json
//! {}
//! ```

use crate::array::codec::array_to_bytes::packbits::PackedRanges;
use std::ops::Range;
use zarrs_chunk_grid::{Indexer, IndexerError, IndexerIterator};
use zarrs_codec::ArrayToArrayCodecDirectDecodeTraits;
mod numcodecs_packbits_partial;

use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs_chunk_grid::{ArrayIndices, ArraySubset, ChunkGrid};

use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToArrayCodecGeometryTraits,
    ArrayToArrayCodecTraits, ArrayToBytesCodecDecodeIntoExt as _, ArrayToBytesCodecTraits,
    BytesDecodeInput, ChunkGridDecoded, ChunkGridDecodedRef, ChunkGridEncoded, ChunkGridEncodedRef,
    Codec, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions, CodecPluginV2,
    CodecPluginV3, CodecSpecificOptions, CodecTraits, CodecTraitsV2, CodecTraitsV3,
    ComputeResources, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
    Resources, SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits,
    UnboundArrayToArrayCodecTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits};
use zarrs_metadata::Configuration;
use zarrs_metadata::v2::MetadataV2;
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::ZarrVersion;

use numcodecs_packbits_partial::{NumcodecsPackBitsPartial, NumcodecsPackBitsPartialDecoder};

use crate::array::codec::array_to_bytes::packbits::{
    PackBitsBitOrder, PackBitsCodec, PackBitsCodecBound,
};
use crate::array::data_type::{self, BoolDataType};
use crate::array::{ChunkShape, DataType, FillValue};
use zarrs_metadata_ext::codec::packbits::PackBitsPaddingEncoding;

/// A `numcodecs.packbits` codec implementation.
#[derive(Debug, Clone, Default)]
pub struct NumcodecsPackBitsCodec;

impl NumcodecsPackBitsCodec {
    /// Create a new `numcodecs.packbits` codec.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

zarrs_plugin::impl_extension_aliases!(NumcodecsPackBitsCodec, v3: "numcodecs.packbits", v2: "packbits");

inventory::submit! {
    CodecPluginV3::new::<NumcodecsPackBitsCodec>()
}
inventory::submit! {
    CodecPluginV2::new::<NumcodecsPackBitsCodec>()
}

impl CodecTraitsV3 for NumcodecsPackBitsCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, CodecCreateError> {
        if metadata.configuration().is_some_and(|configuration| {
            configuration
                .iter()
                .any(|(key, value)| key != "id" || value.as_str() != Some("packbits"))
        }) {
            return Err(CodecCreateError::Other(
                "the numcodecs packbits codec has no configuration other than an optional id of packbits"
                    .to_string(),
            ));
        }
        Ok(Codec::ArrayToArray(Arc::new(Self)))
    }
}

impl CodecTraitsV2 for NumcodecsPackBitsCodec {
    fn create(metadata: &MetadataV2) -> Result<Codec, CodecCreateError> {
        if !metadata.configuration().is_empty() {
            return Err(CodecCreateError::Other(
                "the numcodecs packbits codec has no configuration".to_string(),
            ));
        }
        Ok(Codec::ArrayToArray(Arc::new(Self)))
    }
}

impl CodecTraits for NumcodecsPackBitsCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(Some(Configuration::default()))
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl UnboundArrayToArrayCodecTraits for NumcodecsPackBitsCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        if !data_type.is::<BoolDataType>() {
            return Err(CodecCreateError::UnsupportedDataType(
                data_type,
                "numcodecs.packbits".to_string(),
            ));
        }
        // The packed bytes of elements that are all the fill value, so that the encoded fill value of a missing chunk
        // unpacks to the fill value without checking whether the chunk exists
        let encoded_fill_value = fill_value.as_ref().map(|fill_value| {
            FillValue::from(if fill_value.as_ne_bytes() == [0] {
                0u8
            } else {
                u8::MAX
            })
        });
        let packbits = PackBitsCodec::new(PackBitsPaddingEncoding::FirstByte, None, None)?.bind(
            data_type,
            fill_value,
            PackBitsBitOrder::MsbFirst,
        )?;
        Ok(Arc::new(NumcodecsPackBitsCodecBound {
            packbits: Arc::new(packbits),
            encoded_data_type: data_type::uint8(),
            encoded_fill_value,
        }))
    }
}

/// A `numcodecs.packbits` codec implementation bound to a data type and fill value.
#[derive(Debug)]
struct NumcodecsPackBitsCodecBound {
    packbits: Arc<PackBitsCodecBound>,
    encoded_data_type: DataType,
    encoded_fill_value: Option<FillValue>,
}

impl NumcodecsPackBitsCodecBound {
    /// Adapt `input_handle` to the packed `uint8` array of an array with `shape` to bytes.
    fn packed_handle<T: ?Sized>(
        &self,
        input_handle: Arc<T>,
        shape: &[NonZeroU64],
    ) -> Result<Arc<NumcodecsPackBitsPartial<T>>, CodecError> {
        Ok(Arc::new(NumcodecsPackBitsPartial::new(
            input_handle,
            self.packbits.encoded_size(shape)?,
        )))
    }
}

impl ArrayCodecTraits for NumcodecsPackBitsCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        self.packbits.data_type()
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.packbits.fill_value()
    }

    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        self.packbits.recommended_concurrency(shape)
    }
}

impl ArrayToArrayCodecGeometryTraits for NumcodecsPackBitsCodecBound {
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        let size = self.packbits.encoded_size(decoded_shape)?;
        Ok(vec![
            NonZeroU64::new(size).expect("packed elements are at least one byte"),
        ])
    }

    // Packed elements are not aligned to the encoded bytes, so no element, subset, or grid mappings exist
    fn encoded_element_indices(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<ArrayIndices>, CodecError> {
        zarrs_codec::validate_chunk_element_indices(decoded_shape, decoded_element_indices)?;
        Ok(None)
    }

    fn encoded_subset(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<Option<ArraySubset>, CodecError> {
        zarrs_codec::validate_chunk_subset(decoded_shape, decoded_subset)?;
        Ok(None)
    }

    fn encoded_chunk_grid(
        &self,
        _decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError> {
        Ok(ChunkGridEncoded::ChunkLocal)
    }

    fn decoded_subchunk_grid(
        &self,
        _decoded_chunk_grid: ChunkGridDecodedRef<'_>,
        _encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        Ok(ChunkGridDecoded::None)
    }

    fn decoded_local_subchunk_grid(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError> {
        let encoded_shape = self.encoded_shape(decoded_shape)?;
        if encoded_subchunk_grid.array_shape()
            != bytemuck::must_cast_slice::<NonZeroU64, u64>(&encoded_shape)
        {
            return Err(CodecError::Other(format!(
                "encoded subchunk grid array shape {:?} does not match encoded chunk shape {encoded_shape:?}",
                encoded_subchunk_grid.array_shape()
            )));
        }
        Ok(None)
    }
}
/// Index the packed bytes in request order, including any repeated bytes.
struct PackedByteRanges {
    packed: Arc<PackedRanges>,
    len: u64,
    end: u64,
}

impl PackedByteRanges {
    fn new(packed: Arc<PackedRanges>) -> Result<Self, CodecError> {
        let mut len = 0u64;
        let mut end = 0;
        for range in &packed.byte_ranges {
            len = range
                .end
                .checked_sub(range.start)
                .and_then(|range_len| len.checked_add(range_len))
                .ok_or("invalid packed byte range length")?;
            end = end.max(range.end);
        }
        Ok(Self { packed, len, end })
    }

    fn ranges(&self) -> impl Iterator<Item = Range<u64>> + use<> {
        let packed = Arc::clone(&self.packed);
        (0..packed.byte_ranges.len()).filter_map(move |i| packed.byte_ranges.get(i).cloned())
    }
}

impl Indexer for PackedByteRanges {
    fn dimensionality(&self) -> usize {
        1
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.len]
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        let [size] = array_shape else {
            return Err(IndexerError::new_incompatible_dimensionality(
                1,
                array_shape.len(),
            ));
        };
        if self.end > *size {
            return Err(IndexerError::new_oob(vec![self.end], array_shape.to_vec()));
        }
        Ok(())
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        Box::new(
            self.ranges()
                .flatten()
                .map(|i| ArrayIndices::from([i].as_slice())),
        )
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        self.validate(array_shape)?;
        Ok(Box::new(self.ranges().flatten()))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        self.validate(array_shape)?;
        // The constructor checks that each range is ordered.
        Ok(Box::new(
            self.ranges()
                .map(|range| (range.start, range.end - range.start)),
        ))
    }

    fn iter_contiguous_byte_ranges(
        &self,
        array_shape: &[u64],
        element_size: usize,
    ) -> Result<Box<dyn IndexerIterator<Item = Range<u64>>>, IndexerError> {
        self.validate(array_shape)?;
        let element_size = element_size as u64;
        if self.end.checked_mul(element_size).is_none() {
            return Err(IndexerError::new_oob(vec![self.end], array_shape.to_vec()));
        }
        // The checked upper endpoint bounds the scaled endpoints of every range.
        Ok(Box::new(self.ranges().map(move |range| {
            range.start * element_size..range.end * element_size
        })))
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToArrayCodecTraits for NumcodecsPackBitsCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn encoded_data_type(&self) -> &DataType {
        &self.encoded_data_type
    }

    fn encoded_fill_value(&self) -> Option<&FillValue> {
        self.encoded_fill_value.as_ref()
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.packbits
            .encode(bytes, shape, options, resources)
            .map(ArrayBytes::Fixed)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.packbits
            .decode(bytes.into_fixed()?, shape, options, resources)
    }

    fn as_direct_decoder(&self) -> Option<&dyn ArrayToArrayCodecDirectDecodeTraits> {
        Some(self)
    }

    fn preserves_fill_value(&self) -> bool {
        true
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn plan_decode_request<'a>(
        &self,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::DecodeRequest<'a>,
    ) -> Result<zarrs_codec::plan::ArrayToArrayDecodePlan<'a>, CodecError> {
        use zarrs_codec::plan::{ArrayToArrayDecodePlan, PlanIndexer, place_decoded};

        request.indexer.validate(shape)?;
        let num_elements = request.indexer.as_indexer().len();
        if let Some(target_num_elements) = request.target.num_elements()
            && target_num_elements != num_elements
        {
            return Err(zarrs_codec::InvalidNumberOfElementsError::new(
                target_num_elements,
                num_elements,
            )
            .into());
        }
        let packed_ranges = Arc::new(
            self.packbits
                .packed_bit_and_byte_ranges(shape, request.indexer.as_indexer())?,
        );
        let encoded_indexer = match packed_ranges.byte_ranges.as_slice() {
            [] => PlanIndexer::Subset(ArraySubset::new_empty(1)),
            [range] => {
                PlanIndexer::Subset(ArraySubset::new_with_ranges(std::slice::from_ref(range)))
            }
            _ => PlanIndexer::Shared(Arc::new(PackedByteRanges::new(packed_ranges.clone())?)),
        };
        let packbits = Arc::clone(&self.packbits);
        let target = request.target;
        Ok(ArrayToArrayDecodePlan::mapped(
            encoded_indexer,
            move |encoded_bytes, _options, _ctx| {
                let packed = encoded_bytes.into_fixed()?;
                let decoded = packbits.unpack_packed_runs(&packed, &packed_ranges, num_elements)?;
                place_decoded(decoded, target)
            },
        ))
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        let packed_handle = self.packed_handle(input_handle.clone(), shape)?;
        let inner =
            self.packbits
                .clone()
                .partial_decoder(packed_handle, shape, options, resources)?;
        Ok(Arc::new(NumcodecsPackBitsPartialDecoder::new(
            input_handle,
            shape.to_vec(),
            self,
            inner,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        let packed_handle = self.packed_handle(input_handle.clone(), shape)?;
        let inner = self
            .packbits
            .clone()
            .async_partial_decoder(packed_handle, shape, options, resources)
            .await?;
        Ok(Arc::new(NumcodecsPackBitsPartialDecoder::new(
            input_handle,
            shape.to_vec(),
            self,
            inner,
        )))
    }

    fn partial_encoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        let input_handle = self.packed_handle(input_handle, shape)?;
        self.packbits
            .clone()
            .partial_encoder(input_handle, shape, options, resources)
    }

    #[cfg(feature = "async")]
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        let input_handle = self.packed_handle(input_handle, shape)?;
        self.packbits
            .clone()
            .async_partial_encoder(input_handle, shape, options, resources)
            .await
    }
}

// SAFETY: `decode_into_direct` decodes with the trusted `packbits` array-to-bytes codec.
unsafe impl zarrs_codec::ArrayToArrayCodecDirectDecodeTraits for NumcodecsPackBitsCodecBound {
    fn decode_into_direct(
        &self,
        bytes: ArrayBytes<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        self.packbits.decode_into(
            BytesDecodeInput::from(bytes.into_fixed()?),
            shape,
            target,
            options,
            resources,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::array::ArrayIndices;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use zarrs_codec::{
        Codec, CodecCreateError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions,
        ComputeResources, CowBytes, Resources, SyncBytesPartialDecoderTraits,
        UnboundArrayToArrayCodecTraits,
    };
    use zarrs_metadata::v2::MetadataV2;
    use zarrs_metadata::v3::MetadataV3;
    use zarrs_plugin::ExtensionName;

    use super::NumcodecsPackBitsCodec;
    use crate::array::element::{Element, ElementOwned};
    use crate::array::{ArraySubset, FillValue, data_type};

    /// Bytes are filled from the most significant bit, as in `numcodecs.PackBits`.
    #[test]
    fn codec_numcodecs_packbits_bit_order() -> Result<(), Box<dyn std::error::Error>> {
        let options = CodecOptions::default();
        let codec = Arc::new(NumcodecsPackBitsCodec::new()).with_context(
            data_type::bool(),
            Some(FillValue::from(false)),
            &CodecSpecificOptions::default(),
        )?;
        let shape = [NonZeroU64::new(4).unwrap()];
        let elements = vec![true, false, false, true];
        let bytes = bool::to_array_bytes(&data_type::bool(), &elements)?;
        let encoded = codec.encode(
            bytes.clone(),
            &shape,
            &options,
            &ComputeResources::default(),
        )?;
        // The `numcodecs.PackBits` docstring example
        assert_eq!(encoded.clone().into_fixed()?.as_slice(), [4, 0b1001_0000]);
        assert_eq!(
            codec.decode(encoded, &shape, &options, &ComputeResources::default())?,
            bytes
        );
        Ok(())
    }

    #[test]
    fn codec_numcodecs_packbits_v2() -> Result<(), Box<dyn std::error::Error>> {
        let metadata: MetadataV2 = serde_json::from_str(r#"{"id":"packbits"}"#)?;
        let Codec::ArrayToArray(codec) = Codec::from_metadata(&metadata)? else {
            panic!("expected an array to array codec");
        };
        let options = CodecMetadataOptions::default();
        assert_eq!(codec.name_v2().as_deref(), Some("packbits"));
        assert!(codec.configuration_v2(&options)?.unwrap().is_empty());
        assert_eq!(codec.name_v3().as_deref(), Some("numcodecs.packbits"));
        assert!(codec.configuration_v3(&options)?.unwrap().is_empty());
        let bound = codec.with_context(
            data_type::bool(),
            Some(FillValue::from(false)),
            &CodecSpecificOptions::default(),
        )?;
        assert_eq!(bound.encoded_data_type(), &data_type::uint8());

        for data_type in [data_type::uint8(), data_type::int16(), data_type::float32()] {
            let result = codec.with_context(
                data_type.clone(),
                Some(FillValue::from(false)),
                &CodecSpecificOptions::default(),
            );
            assert!(matches!(
                result,
                Err(CodecCreateError::UnsupportedDataType(rejected, _)) if rejected == data_type
            ));
        }

        for json in [
            r#"{"id":"packbits","first_bit":0}"#,
            r#"{"id":"packbits","last_bit":0}"#,
            r#"{"id":"packbits","padding_encoding":"first_byte"}"#,
            r#"{"id":"packbits","unknown":false}"#,
        ] {
            let invalid_metadata: MetadataV2 = serde_json::from_str(json)?;
            assert!(Codec::from_metadata(&invalid_metadata).is_err());
        }
        Ok(())
    }

    /// Filters after the Zarr V2 `packbits` filter operate on the packed `uint8` array, as in numcodecs.
    #[test]
    fn codec_numcodecs_packbits_v2_later_filters() -> Result<(), Box<dyn std::error::Error>> {
        use crate::array::{Array, ArrayMetadata};
        use zarrs_metadata::v2::ArrayMetadataV2;
        use zarrs_storage::store::MemoryStore;
        use zarrs_storage::{StoreKey, SyncReadableStorageTraits};

        let metadata: ArrayMetadataV2 = serde_json::from_value(serde_json::json!({
            "zarr_format": 2,
            "shape": [10],
            "chunks": [10],
            "dtype": "|b1",
            "fill_value": false,
            "order": "C",
            "compressor": null,
            "filters": [
                {"id": "packbits"},
                {"id": "fixedscaleoffset", "offset": 0, "scale": 2, "dtype": "|u1", "astype": "|u1"},
            ],
        }))?;
        let elements = vec![
            false, false, true, true, false, false, false, true, false, false,
        ];
        // `numpy.packbits` with the number of padding bits first, then scaled by 2
        let expected: &[u8] = &[6 * 2, 0b0011_0001 * 2, 0];

        let metadata_v3 = crate::convert::array_metadata_v2_to_v3(&metadata)?;
        let names: Vec<_> = metadata_v3.codecs.iter().map(MetadataV3::name).collect();
        assert_eq!(
            names,
            ["numcodecs.packbits", "numcodecs.fixedscaleoffset", "bytes"]
        );

        for metadata in [ArrayMetadata::V2(metadata), ArrayMetadata::V3(metadata_v3)] {
            let store = Arc::new(MemoryStore::new());
            let array = Array::new_with_metadata(store.clone(), "/", metadata)?;
            array.store_array_subset(
                &array.subset_all(),
                elements.clone(),
                &Resources::default(),
            )?;
            assert_eq!(store.get(&StoreKey::new("0")?)?.unwrap(), expected);
            assert_eq!(
                array.retrieve_array_subset::<Vec<bool>>(
                    &array.subset_all(),
                    &Resources::default()
                )?,
                elements
            );
            assert_eq!(
                array.retrieve_array_subset::<Vec<bool>>(
                    &ArraySubset::new_with_ranges(&[2..9]),
                    &Resources::default()
                )?,
                elements[2..9]
            );
        }
        Ok(())
    }

    #[test]
    fn codec_numcodecs_packbits_v3() -> Result<(), Box<dyn std::error::Error>> {
        for json in [
            r#"{"name":"numcodecs.packbits"}"#,
            r#"{"name":"numcodecs.packbits","configuration":{}}"#,
            r#"{"name":"numcodecs.packbits","configuration":{"id":"packbits"}}"#,
        ] {
            let metadata: MetadataV3 = serde_json::from_str(json)?;
            let Codec::ArrayToArray(codec) = Codec::from_metadata(&metadata)? else {
                panic!("expected an array to array codec");
            };
            let options = CodecMetadataOptions::default();
            assert_eq!(codec.name_v3().as_deref(), Some("numcodecs.packbits"));
            assert!(codec.configuration_v3(&options)?.unwrap().is_empty());
            assert_eq!(codec.name_v2().as_deref(), Some("packbits"));
            assert!(codec.configuration_v2(&options)?.unwrap().is_empty());
            let bound = codec.with_context(
                data_type::bool(),
                Some(FillValue::from(false)),
                &CodecSpecificOptions::default(),
            )?;
            assert_eq!(bound.encoded_data_type(), &data_type::uint8());
            for (elements, packed) in [(1, 2), (8, 2), (20, 4)] {
                let shape = [NonZeroU64::new(elements).unwrap()];
                assert_eq!(
                    bound.encoded_shape(&shape)?,
                    [NonZeroU64::new(packed).unwrap()]
                );
            }
            let overflowing_shape = [NonZeroU64::new(u64::MAX).unwrap(); 2];
            assert!(bound.encoded_shape(&overflowing_shape).is_err());
            for data_type in [data_type::uint8(), data_type::int16(), data_type::float32()] {
                assert!(matches!(
                    codec.with_context(
                        data_type.clone(),
                        Some(FillValue::from(false)),
                        &CodecSpecificOptions::default(),
                    ),
                    Err(CodecCreateError::UnsupportedDataType(rejected, _)) if rejected == data_type
                ));
            }
        }
        for configuration in [
            serde_json::json!({"first_bit": 0}),
            serde_json::json!({"padding_encoding": "first_byte"}),
            serde_json::json!({"id": "other"}),
        ] {
            let metadata: MetadataV3 = serde_json::from_value(serde_json::json!({
                "name": "numcodecs.packbits",
                "configuration": configuration,
            }))?;
            assert!(Codec::from_metadata(&metadata).is_err());
        }
        Ok(())
    }

    /// Counts the calls to [`SyncBytesPartialDecoderTraits::partial_decode_many`] and [`SyncBytesPartialDecoderTraits::exists`].
    struct CountingPartialDecoder(
        CowBytes<'static>,
        std::sync::atomic::AtomicUsize,
        std::sync::atomic::AtomicUsize,
    );

    impl SyncBytesPartialDecoderTraits for CountingPartialDecoder {
        fn exists(&self) -> Result<bool, zarrs_storage::StorageError> {
            self.2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(true)
        }

        fn size_held(&self) -> usize {
            0
        }

        fn partial_decode_many(
            &self,
            decoded_regions: zarrs_storage::byte_range::ByteRangeIterator,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'_>>>, zarrs_codec::CodecError> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0
                .partial_decode_many(decoded_regions, options, resources)
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    /// A partial read of separate rows of `numcodecs.packbits` retrieves the packed bytes together,
    /// without checking that the chunk exists.
    #[test]
    fn codec_numcodecs_packbits_partial_decode_batched() -> Result<(), Box<dyn std::error::Error>> {
        let options = CodecOptions::default();
        let shape = [NonZeroU64::new(8).unwrap(), NonZeroU64::new(9).unwrap()];
        let Codec::ArrayToArray(unbound_codec) =
            Codec::from_metadata(&MetadataV3::new("numcodecs.packbits"))?
        else {
            panic!("expected an array to array codec");
        };
        let codec = unbound_codec.with_context(
            data_type::bool(),
            Some(FillValue::from(false)),
            &CodecSpecificOptions::default(),
        )?;
        let elements: Vec<bool> = (0..72).map(|i| i * 7 % 11 < 4).collect();
        let encoded = codec
            .encode(
                bool::to_array_bytes(&data_type::bool(), &elements)?,
                &shape,
                &options,
                &ComputeResources::default(),
            )?
            .into_fixed()?
            .into_static();
        let input = Arc::new(CountingPartialDecoder(encoded, 0.into(), 0.into()));
        {
            use zarrs_codec::ArrayToBytesCodecTraits;
            use zarrs_codec::plan::{
                ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue,
            };
            let chain = crate::array::codec::CodecChain::new(
                vec![unbound_codec.clone()],
                Arc::new(crate::array::codec::BytesCodec::default()),
                vec![],
            )
            .with_context(
                data_type::bool(),
                Some(false.into()),
                &Default::default(),
            )?;
            let coordinates = [[5u64, 4], [2, 1], [5, 4], [5, 5], [1, 0]];
            let indices =
                coordinates.map(|index| crate::array::ArrayIndices::from(index.as_slice()));
            let task = chain.plan_decode(
                ByteSource::external(),
                &shape,
                DecodeRequest {
                    indexer: PlanIndexer::Borrowed(&indices),
                    target: TaskTarget::Value,
                },
                &options,
            )?;
            let handle = CountingPartialDecoder(input.0.clone(), 0.into(), 0.into());
            let TaskValue::Array(bytes) =
                crate::array::codec::driver::drive(task, &handle, &options, &Resources::default())?
            else {
                panic!("expected decoded values")
            };
            assert_eq!(
                bool::from_array_bytes(&data_type::bool(), bytes)?,
                coordinates.map(|[r, c]| elements[(9 * r + c) as usize])
            );
            assert_eq!(handle.1.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(handle.2.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
        let partial_decoder = crate::array::codec::test_helpers::a2a_partial_decoder(
            unbound_codec,
            data_type::bool(),
            Some(FillValue::from(false)),
            input.clone(),
            &shape,
            &options,
            &Resources::default(),
        )?;
        let decoded = partial_decoder.partial_decode(
            &ArraySubset::new_with_ranges(&[2..6, 1..5]),
            &options,
            &Resources::default(),
        )?;
        let expected: Vec<bool> = (2..6)
            .flat_map(|i| elements[i * 9 + 1..i * 9 + 5].iter().copied())
            .collect();
        assert_eq!(
            bool::from_array_bytes(&data_type::bool(), decoded)?,
            expected
        );
        assert_eq!(input.1.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(input.2.load(std::sync::atomic::Ordering::Relaxed), 0);
        Ok(())
    }
}
