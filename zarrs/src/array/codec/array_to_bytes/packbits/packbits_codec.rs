use smallvec::SmallVec;
use std::sync::Arc;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PrepareDecode, Reads, SourceDecoder, Task, place_decoded,
    place_fill_value, plan_decode_whole,
};
use zarrs_codec::{
    ArrayToBytesCodec, ArrayToBytesCodecDirectDecodeTraits, ArrayToBytesCodecDirectDecoder,
};
use zarrs_storage::byte_range::ByteRange;

use zarrs_plugin::{ExtensionAliasesV3, ZarrVersion};

use super::packbits_partial_decoder::PackBitsPartialDecoder;
use super::{
    PackBitsBitOrder, PackBitsCodecConfiguration, PackBitsCodecConfigurationV1, PackBitsLayout,
    pack, pack_bits_components, unpack, unpack_to_vec,
};
use crate::array::{ArrayBytes, BytesRepresentation, CowBytes, DataType, FillValue};
use std::num::NonZeroU64;
use std::ops::Range;
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions,
    CodecTraits, ComputeResources, InvalidBytesLengthError, InvalidNumberOfElementsError,
    PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency, Resources,
    SyncArrayPartialDecoderTraits, SyncBytesPartialDecoderTraits, UnboundArrayToBytesCodecTraits,
    decode_into_array_bytes_target,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncBytesPartialDecoderTraits};
use zarrs_metadata::Configuration;
use zarrs_metadata_ext::codec::packbits::PackBitsPaddingEncoding;

use super::{PackBitsDataTypeExt, PackBitsDataTypeTraitsArc};

/// A `packbits` codec implementation.
#[derive(Debug, Clone)]
pub struct PackBitsCodec {
    padding_encoding: PackBitsPaddingEncoding,
    first_bit: Option<u64>,
    last_bit: Option<u64>,
}

/// A `packbits` codec implementation bound to a data type and fill value.
#[derive(Clone, Debug)]
pub(crate) struct PackBitsCodecBound {
    pub(super) padding_encoding: PackBitsPaddingEncoding,
    pub(super) layout: PackBitsLayout,
    /// The `packbits` codec support of `data_type` if decoded bytes are converted to and from the byte order of `layout` with the `bytes` codec.
    pub(super) convert_bytes: Option<PackBitsDataTypeTraitsArc>,
    /// The number of packed bits of an element.
    pub(super) element_size_bits: u64,
    pub(super) data_type: DataType,
    pub(super) data_type_size: usize,
    pub(super) fill_value: Option<FillValue>,
}

impl Default for PackBitsCodec {
    fn default() -> Self {
        Self::new(PackBitsPaddingEncoding::default(), None, None)
            .expect("this configuration is supported")
    }
}

fn padding_bits(packed_bits: u64) -> u8 {
    let rem = (packed_bits % 8) as u8;
    if rem == 0 { 0 } else { 8 - rem }
}

/// The sizes of the packed elements of an array, which are checked for overflow.
pub(super) struct PackBitsSizes {
    /// The number of elements in the decoded array.
    pub(super) num_elements: u64,
    /// The size of the decoded elements in bytes.
    pub(super) decoded_bytes: u64,
    /// The size of the encoded bytes, including the padding encoding byte.
    pub(super) encoded_bytes: usize,
    /// The range of the packed elements in the encoded bytes.
    pub(super) packed: Range<usize>,
    /// The index and value of the padding encoding byte in the encoded bytes, if any.
    pub(super) padding_byte: Option<(usize, u8)>,
}

impl PackBitsSizes {
    /// Check the padding encoding byte of the encoded bytes.
    ///
    /// # Errors
    /// Returns an error if `byte` is not the expected padding encoding byte.
    pub(super) fn check_padding_byte(&self, byte: u8) -> Result<(), CodecError> {
        match self.padding_byte {
            Some((_, expected)) if byte != expected => Err(CodecError::Other(format!(
                "the packbits padding encoding byte is {byte}, expected {expected}"
            ))),
            _ => Ok(()),
        }
    }
}

impl PackBitsCodec {
    /// Create a new `packbits` codec.
    ///
    /// # Errors
    /// Returns an error if the parameters are invalid or unsupported.
    /// `last_bit` must not be less than `first_bit`.
    pub fn new(
        padding_encoding: PackBitsPaddingEncoding,
        first_bit: Option<u64>,
        last_bit: Option<u64>,
    ) -> Result<Self, CodecCreateError> {
        if let (Some(first_bit), Some(last_bit)) = (first_bit, last_bit)
            && last_bit < first_bit
        {
            return Err(CodecCreateError::from(
                "packbits codec `last_bit` is less than `first_bit`",
            ));
        }

        Ok(Self {
            padding_encoding,
            first_bit,
            last_bit,
        })
    }

    /// Create a new `packbits` codec from configuration.
    ///
    /// # Errors
    /// Returns an error if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &PackBitsCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            PackBitsCodecConfiguration::V1(configuration) => Self::new(
                configuration.padding_encoding.unwrap_or_default(),
                configuration.first_bit,
                configuration.last_bit,
            ),
            _ => Err(CodecCreateError::Other(
                "this packbits codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl CodecTraits for PackBitsCodec {
    fn configuration(
        &self,
        version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        if version == ZarrVersion::V2 {
            return Ok(None);
        }
        let configuration = PackBitsCodecConfiguration::V1(PackBitsCodecConfigurationV1 {
            padding_encoding: Some(self.padding_encoding),
            first_bit: self.first_bit,
            last_bit: self.last_bit,
        });
        Ok(Some(configuration.into()))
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

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl UnboundArrayToBytesCodecTraits for PackBitsCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        let bound = self.bind(
            data_type.clone(),
            fill_value.clone(),
            PackBitsBitOrder::LsbFirst,
        )?;
        // A data type supporting `packbits` need not support `bytes`, so keep the packbits codec if binding fails.
        if self.padding_encoding == PackBitsPaddingEncoding::None
            && bound.layout.first_bit == 0
            && Some(bound.element_size_bits) == (bound.data_type_size as u64).checked_mul(8)
            && let Ok(codec) =
                crate::array::codec::BytesCodec::new(Some(zarrs_metadata::Endianness::Little))
                    .with_context(data_type, fill_value, codec_specific_options)
        {
            return Ok(codec);
        }
        Ok(Arc::new(bound))
    }
}
/// Bit ranges and corresponding packed byte ranges for a partial `packbits` selection.
pub(crate) struct PackedRanges {
    pub(crate) bit_ranges: Vec<Range<u64>>,
    pub(crate) byte_ranges: Vec<Range<u64>>,
}

impl PackBitsCodecBound {
    /// Convert a bit range into its packed byte range offset by `packed_start`.
    fn bit_range_to_packed_bytes(
        packed_start: u64,
        bit_range: &Range<u64>,
    ) -> Result<Range<u64>, CodecError> {
        if bit_range.end < bit_range.start {
            return Err(CodecError::Other("invalid inverted bit range".to_string()));
        }
        let start = packed_start
            .checked_add(bit_range.start / 8)
            .ok_or("packbits byte range start overflows u64")?;
        let end = packed_start
            .checked_add(bit_range.end.div_ceil(8))
            .ok_or("packbits byte range end overflows u64")?;
        Ok(start..end)
    }

    /// Unpack a sequence of `(packed_slice, run_elements, bit_offset)` runs into `decoded_len`
    /// output bytes.
    fn unpack_runs<'a, 'b>(
        &self,
        decoded_len: usize,
        runs: impl IntoIterator<Item = Result<(&'b [u8], usize, u8), CodecError>>,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let mut bytes_dec: Vec<u8> = Vec::with_capacity(decoded_len);
        let mut bytes_dec_remaining = &mut bytes_dec.spare_capacity_mut()[..decoded_len];
        for run in runs {
            let (packed_elements, run_elements, bit_offset) = run?;
            let byte_len = run_elements
                .checked_mul(self.data_type_size)
                .ok_or("the packbits byte ranges exceed the decoded elements")?;
            let (bytes_dec_range, remaining) = std::mem::take(&mut bytes_dec_remaining)
                .split_at_mut_checked(byte_len)
                .ok_or("the packbits byte ranges exceed the decoded elements")?;
            bytes_dec_remaining = remaining;
            unpack(self.layout, packed_elements, bit_offset, bytes_dec_range);
        }
        if !bytes_dec_remaining.is_empty() {
            return Err("the packbits byte ranges do not cover the decoded elements".into());
        }
        // SAFETY: `unpack` initialised consecutive ranges of the first `decoded_len <= capacity`
        // elements up to the empty remainder.
        unsafe { bytes_dec.set_len(decoded_len) };
        Ok(ArrayBytes::Fixed(self.components_to_bytes(bytes_dec)?))
    }

    /// Compute the contiguous bit ranges and corresponding packed byte ranges for a validated `indexer`.
    pub(crate) fn packed_bit_and_byte_ranges(
        &self,
        shape: &[NonZeroU64],
        indexer: &dyn zarrs_chunk_grid::Indexer,
    ) -> Result<PackedRanges, CodecError> {
        let sizes = self.sizes(shape)?;
        let element_size_bits_usize = usize::try_from(self.element_size_bits).unwrap();
        let bit_ranges: Vec<Range<u64>> = indexer
            .iter_contiguous_byte_ranges(bytemuck::must_cast_slice(shape), element_size_bits_usize)?
            .collect();
        let packed_start = sizes.packed.start as u64;
        let byte_ranges = bit_ranges
            .iter()
            .map(|bit_range| Self::bit_range_to_packed_bytes(packed_start, bit_range))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PackedRanges {
            bit_ranges,
            byte_ranges,
        })
    }

    /// Unpack concatenated packed bytes matching `packed_ranges` into `num_elements` elements.
    pub(crate) fn unpack_packed_runs<'a>(
        &self,
        packed_concat: &[u8],
        packed_ranges: &PackedRanges,
        num_elements: u64,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let decoded_len_u64 = num_elements
            .checked_mul(self.data_type_size as u64)
            .ok_or("the decoded selection size in bytes overflows u64")?;
        let decoded_len = usize::try_from(decoded_len_u64)
            .map_err(|_| CodecError::from("the decoded selection size in bytes overflows usize"))?;
        let expected_packed_total: u64 = packed_ranges
            .byte_ranges
            .iter()
            .try_fold(0u64, |acc, r| {
                r.end
                    .checked_sub(r.start)
                    .and_then(|len| acc.checked_add(len))
            })
            .ok_or("the packbits packed byte length overflows u64")?;
        let expected_packed_total = usize::try_from(expected_packed_total)
            .map_err(|_| CodecError::from("the packbits packed byte length overflows usize"))?;
        if packed_concat.len() != expected_packed_total {
            return Err(
                InvalidBytesLengthError::new(packed_concat.len(), expected_packed_total).into(),
            );
        }
        let mut packed_offset = 0usize;
        self.unpack_runs(
            decoded_len,
            std::iter::zip(&packed_ranges.bit_ranges, &packed_ranges.byte_ranges).map(
                |(bit_range, byte_range)| {
                    let packed_len_u64 =
                        byte_range
                            .end
                            .checked_sub(byte_range.start)
                            .ok_or_else(|| {
                                CodecError::Other("invalid inverted byte range".to_string())
                            })?;
                    let packed_len = usize::try_from(packed_len_u64).unwrap();
                    let packed_elements = &packed_concat[packed_offset..packed_offset + packed_len];
                    packed_offset += packed_len;
                    let bit_len = bit_range.end.checked_sub(bit_range.start).ok_or_else(|| {
                        CodecError::Other("invalid inverted bit range".to_string())
                    })?;
                    let run_elements = usize::try_from(bit_len / self.element_size_bits).unwrap();
                    let bit_offset = (bit_range.start % 8) as u8;
                    Ok((packed_elements, run_elements, bit_offset))
                },
            ),
        )
    }
}

impl PackBitsCodec {
    /// Bind the codec to a data type and fill value.
    ///
    /// `packbits` fills bytes in [`PackBitsBitOrder::LsbFirst`] order, and `numcodecs.packbits` in [`PackBitsBitOrder::MsbFirst`] order.
    ///
    /// # Errors
    /// Returns an error if the data type is unsupported or incompatible with the configuration.
    pub(crate) fn bind(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        bit_order: PackBitsBitOrder,
    ) -> Result<PackBitsCodecBound, CodecCreateError> {
        let DataType::Fixed(fixed) = &data_type else {
            return Err(CodecCreateError::UnsupportedDataType(
                data_type,
                Self::aliases_v3().default_name.to_string(),
            ));
        };
        let data_type_size = fixed.size();
        let components = pack_bits_components(&data_type)?;
        if components.component_size_bits > 64 {
            return Err(CodecCreateError::Other(
                "packbits codec data type components must not exceed 64 bits".to_string(),
            ));
        }
        let first_bit = self.first_bit.unwrap_or(0);
        let last_bit = self.last_bit.unwrap_or(components.component_size_bits - 1);

        if last_bit < first_bit {
            return Err(CodecCreateError::Other(
                "packbits codec `last_bit` is less than `first_bit`".to_string(),
            ));
        }
        if last_bit >= components.component_size_bits {
            return Err(CodecCreateError::Other(
                "packbits codec `last_bit` is outside the data type component".to_string(),
            ));
        }

        // Components are packed contiguously from the decoded bytes
        if Some(data_type_size as u64)
            != components
                .num_components
                .checked_mul(components.component_size_bits.div_ceil(8))
        {
            return Err(CodecCreateError::Other(
                "packbits codec data type size does not match its components".to_string(),
            ));
        }
        let element_size_bits = (last_bit - first_bit + 1)
            .checked_mul(components.num_components)
            .ok_or_else(|| {
                CodecCreateError::Other("the packed element size in bits overflows u64".to_string())
            })?;

        let convert_bytes = if components.convert_bytes {
            Some(data_type.codec_packbits_arc()?)
        } else {
            None
        };
        Ok(PackBitsCodecBound {
            padding_encoding: self.padding_encoding,
            layout: PackBitsLayout::new(components, first_bit, last_bit, bit_order),
            convert_bytes,
            element_size_bits,
            data_type,
            data_type_size,
            fill_value,
        })
    }
}

impl PackBitsCodecBound {
    /// Returns the sizes of an array with `shape`.
    ///
    /// # Errors
    /// Returns an error if a size overflows.
    pub(super) fn sizes(&self, shape: &[NonZeroU64]) -> Result<PackBitsSizes, CodecError> {
        let data_type_size_dec = self.data_type_size;
        let num_elements = shape
            .iter()
            .try_fold(1u64, |count, d| count.checked_mul(d.get()))
            .ok_or("the decoded chunk element count overflows u64")?;
        let decoded_bytes = num_elements
            .checked_mul(data_type_size_dec as u64)
            .ok_or("the decoded chunk size in bytes overflows u64")?;
        let packed_bits = num_elements
            .checked_mul(self.element_size_bits)
            .ok_or("the packed chunk size in bits overflows u64")?;
        let packed_bytes = usize::try_from(packed_bits.div_ceil(8))
            .map_err(|_| CodecError::from("the packed chunk size in bytes overflows usize"))?;
        let padding_bits = padding_bits(packed_bits);
        let (packed_start, padding_byte) = match self.padding_encoding {
            PackBitsPaddingEncoding::None => (0, None),
            PackBitsPaddingEncoding::FirstByte => (1, Some((0, padding_bits))),
            PackBitsPaddingEncoding::LastByte => (0, Some((packed_bytes, padding_bits))),
        };
        let encoded_bytes = packed_bytes
            .checked_add(usize::from(padding_byte.is_some()))
            .ok_or("the encoded chunk size in bytes overflows usize")?;
        Ok(PackBitsSizes {
            num_elements,
            decoded_bytes,
            encoded_bytes,
            packed: packed_start..packed_start + packed_bytes,
            padding_byte,
        })
    }

    /// Convert decoded bytes to the byte order of the packed components, if they differ.
    ///
    /// # Errors
    /// Returns an error if the endianness of the components is invalid for the data type.
    pub(super) fn bytes_to_components<'a>(
        &self,
        bytes: CowBytes<'a>,
    ) -> Result<CowBytes<'a>, CodecError> {
        match &self.convert_bytes {
            Some(packbits) => Ok(packbits.encode(bytes, Some(self.layout.endianness))?),
            None => Ok(bytes),
        }
    }

    /// Convert unpacked components to decoded bytes, if they differ.
    ///
    /// # Errors
    /// Returns an error if the endianness of the components is invalid for the data type.
    pub(super) fn components_to_bytes(
        &self,
        components: Vec<u8>,
    ) -> Result<CowBytes<'static>, CodecError> {
        let components = CowBytes::from(components);
        match &self.convert_bytes {
            Some(packbits) => Ok(packbits.decode(components, Some(self.layout.endianness))?),
            None => Ok(components),
        }
    }

    /// Returns the size in bytes of an encoded array with `shape`.
    ///
    /// # Errors
    /// Returns an error if a size overflows.
    pub(crate) fn encoded_size(&self, shape: &[NonZeroU64]) -> Result<u64, CodecError> {
        Ok(self.sizes(shape)?.encoded_bytes as u64)
    }
}

impl ArrayCodecTraits for PackBitsCodecBound {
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
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToBytesCodecTraits for PackBitsCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::FixedSize(self.encoded_size(shape)?))
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let sizes = self.sizes(shape)?;

        // Input checks
        let bytes = bytes.into_fixed()?;
        if bytes.len() as u64 != sizes.decoded_bytes {
            return Err(InvalidBytesLengthError::new(
                bytes.len(),
                usize::try_from(sizes.decoded_bytes).map_err(|_| {
                    CodecError::from("the decoded chunk size in bytes overflows usize")
                })?,
            )
            .into());
        }

        let bytes = self.bytes_to_components(bytes)?;
        let mut bytes_enc = Vec::with_capacity(sizes.encoded_bytes);
        let bytes_enc_uninit = &mut bytes_enc.spare_capacity_mut()[..sizes.encoded_bytes];
        if let Some((index, padding_bits)) = sizes.padding_byte {
            bytes_enc_uninit[index].write(padding_bits);
        }
        pack(
            self.layout,
            &bytes,
            &mut bytes_enc_uninit[sizes.packed.clone()],
        );
        // SAFETY: `pack` initialised the packed elements, and the padding encoding byte (if any) was written.
        // These are all of the first `sizes.encoded_bytes <= capacity` elements.
        unsafe { bytes_enc.set_len(sizes.encoded_bytes) };

        Ok(CowBytes::from(bytes_enc))
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let sizes = self.sizes(shape)?;

        // Input checks
        if bytes.len() != sizes.encoded_bytes {
            return Err(InvalidBytesLengthError::new(bytes.len(), sizes.encoded_bytes).into());
        }
        if let Some((index, _)) = sizes.padding_byte {
            sizes.check_padding_byte(bytes[index])?;
        }
        let packed_elements = &bytes[sizes.packed];

        let decoded_bytes = usize::try_from(sizes.decoded_bytes)
            .map_err(|_| CodecError::from("the decoded chunk size in bytes overflows usize"))?;
        let bytes_dec = unpack_to_vec(self.layout, packed_elements, 0, decoded_bytes);

        Ok(ArrayBytes::Fixed(self.components_to_bytes(bytes_dec)?))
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
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if request.indexer.is_whole(shape) {
            return plan_decode_whole(self, source, shape, request, options);
        }
        request.indexer.validate(shape)?;
        let num_elements = request.indexer.as_indexer().len();
        if let Some(target_num_elements) = request.target.num_elements()
            && target_num_elements != num_elements
        {
            return Err(
                InvalidNumberOfElementsError::new(target_num_elements, num_elements).into(),
            );
        }
        if num_elements == 0 {
            if let Some(fill_value) = &self.fill_value {
                return Ok(Task::ready(place_fill_value(
                    &self.data_type,
                    fill_value,
                    request,
                )?));
            }
            return Ok(Task::exists(source, move |reads, _| {
                if matches!(reads, Reads::Missing) {
                    return Err(CodecError::UndefinedFillValue);
                }
                place_decoded(ArrayBytes::new_flen(Vec::new()), request.target)
            }));
        }

        let sizes = self.sizes(shape)?;
        let element_size_bits = self.element_size_bits;
        let element_size_bits_usize = usize::try_from(element_size_bits).unwrap();
        let packed_start = sizes.packed.start as u64;
        let decoded_len_u64 = num_elements
            .checked_mul(self.data_type_size as u64)
            .ok_or("the decoded selection size in bytes overflows u64")?;
        let decoded_len = usize::try_from(decoded_len_u64)
            .map_err(|_| CodecError::from("the decoded selection size in bytes overflows usize"))?;

        // In-memory fast path: unpack directly from the resident buffer without allocating
        // intermediate byte range or slice vectors.
        if let Some(mem) = source.as_memory() {
            let mem_bytes = mem.as_ref();
            let bit_ranges = request.indexer.as_indexer().iter_contiguous_byte_ranges(
                bytemuck::must_cast_slice(shape),
                element_size_bits_usize,
            )?;
            let decoded = self.unpack_runs(
                decoded_len,
                bit_ranges.map(|bit_range| {
                    let byte_range = Self::bit_range_to_packed_bytes(packed_start, &bit_range)?;
                    let start_usize = usize::try_from(byte_range.start)
                        .map_err(|_| "packbits byte range overflows usize")?;
                    let end_usize = usize::try_from(byte_range.end)
                        .map_err(|_| "packbits byte range overflows usize")?;
                    let packed_elements =
                        mem_bytes.get(start_usize..end_usize).ok_or_else(|| {
                            InvalidBytesLengthError::new(
                                mem_bytes.len().saturating_sub(start_usize),
                                end_usize.saturating_sub(start_usize),
                            )
                        })?;
                    let bit_len = bit_range.end.checked_sub(bit_range.start).ok_or_else(|| {
                        CodecError::Other("invalid inverted bit range".to_string())
                    })?;
                    let run_elements = usize::try_from(bit_len / element_size_bits).unwrap();
                    let bit_offset = (bit_range.start % 8) as u8;
                    Ok((packed_elements, run_elements, bit_offset))
                }),
            )?;
            return Ok(Task::ready(place_decoded(decoded, request.target)?));
        }

        let bit_ranges_iter = request.indexer.as_indexer().iter_contiguous_byte_ranges(
            bytemuck::must_cast_slice(shape),
            element_size_bits_usize,
        )?;
        let cap = bit_ranges_iter.size_hint().0;
        let byte_aligned = element_size_bits.is_multiple_of(8);
        let mut byte_ranges: SmallVec<[ByteRange; 1]> = SmallVec::with_capacity(cap);
        let mut bit_ranges: Vec<Range<u64>> = if byte_aligned {
            Vec::new()
        } else {
            Vec::with_capacity(cap)
        };
        for bit_range in bit_ranges_iter {
            let byte_range = Self::bit_range_to_packed_bytes(packed_start, &bit_range)?;
            let byte_len = byte_range
                .end
                .checked_sub(byte_range.start)
                .ok_or_else(|| CodecError::Other("invalid inverted byte range".to_string()))?;
            byte_ranges.push(ByteRange::FromStart(byte_range.start, Some(byte_len)));
            if !byte_aligned {
                bit_ranges.push(bit_range);
            }
        }
        let expected_slices = byte_ranges.len();

        Ok(Task::read(source, byte_ranges, move |reads, _ctx| {
            let Reads::Present { slices, .. } = reads else {
                let fill_value = self
                    .fill_value
                    .as_ref()
                    .ok_or(CodecError::UndefinedFillValue)?;
                return place_fill_value(&self.data_type, fill_value, request);
            };
            if slices.len() != expected_slices {
                return Err(CodecError::Other(format!(
                    "expected {expected_slices} byte ranges from the packbits codec input, got {}",
                    slices.len()
                )));
            }
            let decoded = if byte_aligned {
                let element_size_bytes = usize::try_from(element_size_bits / 8).unwrap();
                self.unpack_runs(
                    decoded_len,
                    slices.iter().map(|packed_elements| {
                        if !packed_elements.len().is_multiple_of(element_size_bytes) {
                            return Err(InvalidBytesLengthError::new(
                                packed_elements.len(),
                                packed_elements.len().next_multiple_of(element_size_bytes),
                            )
                            .into());
                        }
                        let run_elements = packed_elements.len() / element_size_bytes;
                        Ok((packed_elements.as_ref(), run_elements, 0))
                    }),
                )?
            } else {
                self.unpack_runs(
                    decoded_len,
                    std::iter::zip(&slices, &bit_ranges).map(|(packed_elements, bit_range)| {
                        let expected_packed_len_u64 = bit_range
                            .end
                            .div_ceil(8)
                            .checked_sub(bit_range.start / 8)
                            .ok_or_else(|| {
                                CodecError::Other("invalid inverted bit range".to_string())
                            })?;
                        let expected_packed_len = usize::try_from(expected_packed_len_u64).unwrap();
                        if packed_elements.len() != expected_packed_len {
                            return Err(InvalidBytesLengthError::new(
                                packed_elements.len(),
                                expected_packed_len,
                            )
                            .into());
                        }
                        let bit_len =
                            bit_range.end.checked_sub(bit_range.start).ok_or_else(|| {
                                CodecError::Other("invalid inverted bit range".to_string())
                            })?;
                        let run_elements = usize::try_from(bit_len / element_size_bits).unwrap();
                        let bit_offset = (bit_range.start % 8) as u8;
                        Ok((packed_elements.as_ref(), run_elements, bit_offset))
                    }),
                )?
            };
            place_decoded(decoded, request.target)
        }))
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        Ok(PrepareDecode::Ready(Arc::new(SourceDecoder::new(
            self, source, shape,
        ))))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(PackBitsPartialDecoder::new(
            input_handle,
            shape.to_vec(),
            self,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(PackBitsPartialDecoder::new(
            input_handle,
            shape.to_vec(),
            self,
        )))
    }
}

// SAFETY: `decode_into_direct` unpacks every region of a target from the packed bits of its elements, after checking the element count, or copies decoded elements with `decode_into_array_bytes_target`.
unsafe impl zarrs_codec::ArrayToBytesCodecDirectDecodeTraits for PackBitsCodecBound {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        /// The fewest elements in a region of the target to unpack into directly, which is slower per region than unpacking all elements and copying them.
        const MIN_REGION_ELEMENTS: usize = 1024;
        // Only components of one byte of one packed bit (e.g. `bool`) are unpacked directly, as copying is a small part of unpacking other components
        let bytes = input.into_bytes(options, resources)?;
        let (data_type_size, view) = match (&self.data_type, &mut *output_target) {
            (DataType::Fixed(fixed), ArrayBytesTarget::Fixed(view))
                if self.layout.is_one_bit_bytes()
                    && self.convert_bytes.is_none()
                    && view.data_type_size() == fixed.size()
                    && (view.num_contiguous_elements() >= MIN_REGION_ELEMENTS
                        || view.num_contiguous_elements() as u64 == view.num_elements()) =>
            {
                (fixed.size(), view)
            }
            _ => {
                let decoded = self.decode(bytes, shape, options, resources)?;
                return decode_into_array_bytes_target(self.data_type(), &decoded, output_target);
            }
        };
        let sizes = self.sizes(shape)?;

        // Input checks
        if bytes.len() != sizes.encoded_bytes {
            return Err(InvalidBytesLengthError::new(bytes.len(), sizes.encoded_bytes).into());
        }
        if let Some((index, _)) = sizes.padding_byte {
            sizes.check_padding_byte(bytes[index])?;
        }
        if view.num_elements() != sizes.num_elements {
            return Err(
                InvalidNumberOfElementsError::new(view.num_elements(), sizes.num_elements).into(),
            );
        }
        let packed_elements = &bytes[sizes.packed];

        let mut element = 0u64;
        // SAFETY: each region is unpacked from the packed bits of its elements, which initialises it.
        // The decoded components are the decoded bytes, as `convert_bytes` is false.
        unsafe {
            view.for_each_region_mut(|region| {
                let bit = element * self.element_size_bits;
                let byte = usize::try_from(bit / 8).unwrap();
                unpack(
                    self.layout,
                    &packed_elements[byte..],
                    (bit % 8) as u8,
                    region,
                );
                element += (region.len() / data_type_size) as u64;
                Ok::<_, CodecError>(())
            })
        }
    }
}
