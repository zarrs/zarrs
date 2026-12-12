// Note: No validation that this codec is created *without* a specified endianness for multi-byte data types.

use smallvec::SmallVec;
use std::sync::Arc;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, Outcome, PartialEncodeRequest, PartialWriteMode, Reads, Task,
    TaskTarget, TaskValue, WriteOp, place_decoded, place_fill_value, plan_decode_whole,
    plan_partial_encode_whole,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayBytesFixedDisjointView, ArrayToBytesCodec, ArrayToBytesCodecDirectDecodeTraits,
    ArrayToBytesCodecDirectDecoder, ExpectedFixedLengthBytesError, InvalidNumberOfElementsError,
};
use zarrs_storage::byte_range::ByteRange;

use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions,
    CodecTraits, ComputeResources, InvalidBytesLengthError, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, Resources, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits,
    UnboundArrayToBytesCodecTraits, decode_into_array_bytes_target,
};
use zarrs_plugin::{ExtensionAliasesV3, ZarrVersion};

use super::{
    BytesCodecConfiguration, BytesCodecConfigurationV1, BytesDataTypeExt, BytesDataTypeTraitsArc,
    Endianness, bytes_codec_partial,
};
use crate::array::{ArrayBytes, BytesRepresentation, CowBytes, DataType, FillValue};
use std::num::NonZeroU64;

#[cfg(feature = "async")]
use zarrs_codec::{
    AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoderTraits,
    AsyncBytesPartialEncoderTraits,
};
use zarrs_metadata::Configuration;

/// A `bytes` codec implementation.
#[derive(Debug, Clone)]
pub struct BytesCodec {
    endian: Option<Endianness>,
}

/// A `bytes` codec implementation bound to a data type and fill value.
#[derive(Clone, Debug)]
struct BytesCodecBound {
    endian: Option<Endianness>,
    mode: DecodeMode,
    data_type: DataType,
    data_type_size: usize,
    /// The `bytes` codec support of `data_type`.
    bytes: BytesDataTypeTraitsArc,
    fill_value: Option<FillValue>,
}

impl Default for BytesCodec {
    fn default() -> Self {
        Self::new(Some(Endianness::native()))
    }
}

impl BytesCodec {
    /// Create a new `bytes` codec.
    ///
    /// `endian` is optional because an 8-bit type has no endianness.
    #[must_use]
    pub const fn new(endian: Option<Endianness>) -> Self {
        Self { endian }
    }

    /// Create a new `bytes` codec for little endian data.
    #[must_use]
    pub const fn little() -> Self {
        Self::new(Some(Endianness::Little))
    }

    /// Create a new `bytes` codec for big endian data.
    #[must_use]
    pub const fn big() -> Self {
        Self::new(Some(Endianness::Big))
    }

    /// Create a new `bytes` codec from configuration.
    ///
    /// # Errors
    /// Returns an error if the configuration is not supported.
    pub fn new_with_configuration(
        configuration: &BytesCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            BytesCodecConfiguration::V1(configuration) => Ok(Self::new(configuration.endian)),
            _ => Err(CodecCreateError::Other(
                "this bytes codec configuration variant is unsupported".to_string(),
            )),
        }
    }
}

impl CodecTraits for BytesCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        let configuration = BytesCodecConfiguration::V1(BytesCodecConfigurationV1 {
            endian: self.endian,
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
            partial_encode: true,
        }
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl UnboundArrayToBytesCodecTraits for BytesCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        let DataType::Fixed(fixed) = &data_type else {
            return Err(CodecCreateError::UnsupportedDataType(
                data_type,
                Self::aliases_v3().default_name.to_string(),
            ));
        };
        let data_type_size = fixed.size();
        let bytes = data_type.codec_bytes_arc()?;
        let mode = if bytes.is_decode_passthrough(self.endian) {
            DecodeMode::Passthrough
        } else if {
            // Decode one element to check the endianness before a decoder writes to an output.
            matches!(
                bytes.decode_in_place(&mut vec![0; data_type_size], self.endian),
                Some(Ok(()))
            )
        } {
            DecodeMode::InPlace
        } else {
            DecodeMode::Decode
        };
        Ok(Arc::new(BytesCodecBound {
            endian: self.endian,
            mode,
            data_type,
            data_type_size,
            bytes,
            fill_value,
        }))
    }
}

/// Return the decoded element count and size in bytes of a chunk with `shape`.
fn decoded_size(data_type_size: usize, shape: &[NonZeroU64]) -> Result<(u64, u64), CodecError> {
    let num_elements = shape
        .iter()
        .try_fold(1u64, |count, d| count.checked_mul(d.get()))
        .ok_or("the decoded chunk element count overflows u64")?;
    let num_bytes = num_elements
        .checked_mul(data_type_size as u64)
        .ok_or("the decoded chunk size in bytes overflows u64")?;
    Ok((num_elements, num_bytes))
}

/// Return the decoded element count and size in bytes of a chunk with `shape`, with the size checked to fit a `usize`.
pub(super) fn decoded_len(
    data_type_size: usize,
    shape: &[NonZeroU64],
) -> Result<(u64, usize), CodecError> {
    let (num_elements, num_bytes) = decoded_size(data_type_size, shape)?;
    let len = usize::try_from(num_bytes)
        .map_err(|_| CodecError::from("the decoded chunk size in bytes overflows usize"))?;
    Ok((num_elements, len))
}
/// Planned byte-range fetch strategy for a non-empty partial decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannedRanges {
    /// A single contiguous byte range covering exactly the requested elements.
    Single(ByteRange),
    /// One bounding byte range `(min_start, span)` covering scattered element ranges.
    Bounding { min_start: u64, span: u64 },
    /// Read each contiguous byte range from the indexer individually.
    Individual,
}

/// Choose between a single contiguous range, one bounding range, or individual indexer ranges.
///
/// Estimates the range count `n` and bounding byte `span` from `indexer` without allocating a range vector.
/// Returns `PlannedRanges::Bounding` when `n > 1 && n > (span / 4096).max(16)`.
fn plan_ranges_for_indexer(
    indexer: &dyn zarrs_chunk_grid::Indexer,
    shape: &[u64],
    data_type_size: usize,
    num_elements: u64,
) -> Result<PlannedRanges, CodecError> {
    if data_type_size == 0 {
        return Ok(PlannedRanges::Individual);
    }
    let elem_size = data_type_size as u64;
    if let Some(subset) = indexer.as_array_subset() {
        let sub_start = subset.start();
        let sub_shape = subset.shape();
        let mut contiguous = true;
        let mut n = 1u64;
        for (&start, &sub_len, &dim) in itertools::izip!(
            sub_start.iter().rev(),
            sub_shape.iter().rev(),
            shape.iter().rev(),
        ) {
            if contiguous {
                contiguous = start == 0 && sub_len == dim;
            } else {
                n = n.saturating_mul(sub_len);
            }
        }
        if n == 1 {
            let mut first_elem = 0u64;
            for (&dim, &start) in std::iter::zip(shape, sub_start.iter()) {
                first_elem = first_elem
                    .checked_mul(dim)
                    .and_then(|v| v.checked_add(start))
                    .ok_or("byte range offset overflows u64")?;
            }
            let min_start = first_elem
                .checked_mul(elem_size)
                .ok_or("byte range offset overflows u64")?;
            let len_bytes = num_elements
                .checked_mul(elem_size)
                .ok_or("byte range length overflows u64")?;
            return Ok(PlannedRanges::Single(ByteRange::FromStart(
                min_start,
                Some(len_bytes),
            )));
        }
        if n <= 16 {
            return Ok(PlannedRanges::Individual);
        }
        let mut first_elem = 0u64;
        let mut last_elem = 0u64;
        for (&dim, &start, &sub_len) in itertools::izip!(shape, sub_start.iter(), sub_shape.iter())
        {
            first_elem = first_elem
                .checked_mul(dim)
                .and_then(|v| v.checked_add(start))
                .ok_or("byte range offset overflows u64")?;
            let end_inclusive = start
                .checked_add(sub_len)
                .and_then(|v| v.checked_sub(1))
                .ok_or("byte range offset overflows u64")?;
            last_elem = last_elem
                .checked_mul(dim)
                .and_then(|v| v.checked_add(end_inclusive))
                .ok_or("byte range offset overflows u64")?;
        }
        let min_start = first_elem
            .checked_mul(elem_size)
            .ok_or("byte range offset overflows u64")?;
        let max_end = last_elem
            .checked_add(1)
            .and_then(|v| v.checked_mul(elem_size))
            .ok_or("byte range offset overflows u64")?;
        let Some(span) = max_end.checked_sub(min_start) else {
            return Ok(PlannedRanges::Individual);
        };
        if span <= usize::MAX as u64 && n > (span / 4096).max(16) {
            return Ok(PlannedRanges::Bounding { min_start, span });
        }
        return Ok(PlannedRanges::Individual);
    }

    if num_elements <= 16 {
        return Ok(PlannedRanges::Individual);
    }
    let mut n = 0u64;
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    for range in indexer.iter_contiguous_byte_ranges(shape, data_type_size)? {
        if range.start < range.end {
            n += 1;
            min_start = min_start.min(range.start);
            max_end = max_end.max(range.end);
        }
    }
    if n <= 16 {
        return Ok(PlannedRanges::Individual);
    }
    let Some(span) = max_end.checked_sub(min_start) else {
        return Ok(PlannedRanges::Individual);
    };
    if span <= usize::MAX as u64 && n > (span / 4096).max(16) {
        Ok(PlannedRanges::Bounding { min_start, span })
    } else {
        Ok(PlannedRanges::Individual)
    }
}

/// The minimum region length in bytes of a strided output to decode each region once it is copied, rather than decoding the whole input into a temporary buffer.
const FUSED_DECODE_MIN_REGION_LEN: usize = 256;

/// How the `bytes` codec decodes encoded elements, determined when it is bound to a data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeMode {
    /// The encoded elements are the decoded elements.
    Passthrough,
    /// The encoded elements are decoded in place with `BytesDataTypeTraits::decode_in_place`.
    InPlace,
    /// The encoded elements are decoded with `BytesDataTypeTraits::decode`.
    Decode,
}

impl BytesCodecBound {
    /// Decode the encoded elements `bytes` in place.
    fn decode_in_place(&self, bytes: &mut [u8]) -> Result<(), CodecError> {
        Ok(self
            .bytes
            .decode_in_place(bytes, self.endian)
            .ok_or("the data type does not support decoding in place")??)
    }
    /// Extract `range` relative to `min_start` from `raw`, returning `None` if out of bounds.
    #[inline(always)]
    fn slice_relative_range(
        raw: &[u8],
        min_start: u64,
        range: std::ops::Range<u64>,
    ) -> Option<&[u8]> {
        let rel_start = usize::try_from(range.start.checked_sub(min_start)?).ok()?;
        let rel_end = usize::try_from(range.end.checked_sub(min_start)?).ok()?;
        raw.get(rel_start..rel_end)
    }

    /// Copy `slices` directly into `view` region-by-region, decoding each region in place when needed.
    fn decode_slices_into_view(
        &self,
        slices: &[CowBytes<'_>],
        expected_len: usize,
        view: &mut ArrayBytesFixedDisjointView<'_>,
    ) -> Result<(), CodecError> {
        if view.data_type_size() != self.data_type_size {
            return Err(
                InvalidBytesLengthError::new(self.data_type_size, view.data_type_size()).into(),
            );
        }
        let view_len = view
            .num_elements()
            .checked_mul(self.data_type_size as u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                CodecError::Other("output view byte length overflows usize".to_string())
            })?;
        let total_len = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or_else(|| CodecError::Other("decoded byte length overflows usize".to_string()))?;
        if total_len != expected_len {
            return Err(InvalidBytesLengthError::new(total_len, expected_len).into());
        }
        if total_len != view_len {
            return Err(InvalidBytesLengthError::new(total_len, view_len).into());
        }
        let mut slice_idx = 0usize;
        let mut slice_offset = 0usize;
        // SAFETY: `total_len == expected_len == view_len == view.num_elements() * data_type_size`
        // was just verified, and every byte of every region is initialized from `slices` before
        // reading or returning `Ok`.
        unsafe {
            view.for_each_region_mut(|dst| -> Result<(), CodecError> {
                let mut written = 0usize;
                while written < dst.len() {
                    let src = loop {
                        let slice = slices
                            .get(slice_idx)
                            .ok_or_else(|| {
                                CodecError::Other(
                                    "decoded byte slices exhausted before filling output view"
                                        .to_string(),
                                )
                            })?
                            .as_ref();
                        if slice_offset < slice.len() {
                            break slice;
                        }
                        slice_idx += 1;
                        slice_offset = 0;
                    };
                    let take = (src.len() - slice_offset).min(dst.len() - written);
                    crate::write_copy_of_slice(
                        &mut dst[written..written + take],
                        &src[slice_offset..slice_offset + take],
                    );
                    written += take;
                    slice_offset += take;
                }
                if self.mode == DecodeMode::InPlace {
                    // SAFETY: every byte in `dst` was just initialized above.
                    let init = crate::slice_assume_init_mut(dst);
                    self.decode_in_place(init)?;
                }
                Ok(())
            })
        }
    }

    /// Extract selected byte ranges (relative to `min_start`) from a single bounding `raw` slice
    /// directly into `view` region-by-region, decoding in place when needed.
    fn decode_bounding_into_view(
        &self,
        raw: &[u8],
        min_start: u64,
        mut ranges: impl Iterator<Item = std::ops::Range<u64>>,
        view: &mut ArrayBytesFixedDisjointView<'_>,
    ) -> Result<(), CodecError> {
        if view.data_type_size() != self.data_type_size {
            return Err(
                InvalidBytesLengthError::new(self.data_type_size, view.data_type_size()).into(),
            );
        }
        let mut current: &[u8] = &[];
        let mut offset = 0usize;
        // SAFETY: `for_each_region_mut` only returns `Ok` after every byte of every region `dst`
        // has been initialized by `write_copy_of_slice`; running out of `ranges` or hitting an
        // out-of-bounds range returns `Err` immediately before any uninitialized bytes are read.
        unsafe {
            view.for_each_region_mut(|dst| -> Result<(), CodecError> {
                let mut written = 0usize;
                while written < dst.len() {
                    while offset == current.len() {
                        let range = ranges.next().ok_or_else(|| {
                            CodecError::Other(
                                "bounding range extraction ran out of byte ranges".to_string(),
                            )
                        })?;
                        current = Self::slice_relative_range(raw, min_start, range)
                            .ok_or("bounding range out of bounds")?;
                        offset = 0;
                    }
                    let take = (current.len() - offset).min(dst.len() - written);
                    crate::write_copy_of_slice(
                        &mut dst[written..written + take],
                        &current[offset..offset + take],
                    );
                    written += take;
                    offset += take;
                }
                if self.mode == DecodeMode::InPlace {
                    // SAFETY: every byte in `dst` was just initialized above.
                    let init = crate::slice_assume_init_mut(dst);
                    self.decode_in_place(init)?;
                }
                Ok(())
            })
        }
    }

    /// Decode concatenated `bytes` either directly into `target` or as a `TaskValue::Array`.
    fn finish_decode_bytes<'a>(
        &self,
        bytes: CowBytes<'a>,
        num_elements_nz: NonZeroU64,
        mut target: TaskTarget<'a>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Outcome<'a>, CodecError> {
        if target.as_target().is_none() {
            return Ok(Outcome::Value(TaskValue::Array(self.decode(
                bytes,
                &[num_elements_nz],
                options,
                resources,
            )?)));
        }
        if let Some(res) = target.with_target_mut(|target| {
            self.decode_into_direct(
                BytesDecodeInput::Bytes(bytes),
                &[num_elements_nz],
                target,
                options,
                resources,
            )
        }) {
            res?;
        }
        Ok(Outcome::done())
    }
}

impl ArrayCodecTraits for BytesCodecBound {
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
        // TODO: Recomment > 1 if endianness needs changing and input is sufficiently large
        // if let Some(endian) = &self.endian {
        //     if !endian.is_native() {
        //         FIXME: Support parallel
        //         let min_elements_per_thread = 32768; // 32^3
        //         let num_elements = shape.iter().map(|d| d.get()).product::<u64>();
        //         unsafe {
        //             NonZeroU64::new_unchecked(
        //                 num_elements.div_ceil(min_elements_per_thread),
        //             )
        //         }
        //     }
        // }
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

#[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
impl ArrayToBytesCodecTraits for BytesCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        let (_, size) = decoded_size(self.data_type_size, shape)?;
        Ok(BytesRepresentation::FixedSize(size))
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let (num_elements, _) = decoded_len(self.data_type_size, shape)?;
        bytes.validate(num_elements, &self.data_type)?;
        let bytes = bytes.into_fixed()?;

        Ok(self.bytes.encode(bytes, self.endian)?)
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let (num_elements, _) = decoded_len(self.data_type_size, shape)?;
        let bytes = if self.mode == DecodeMode::Passthrough {
            bytes
        } else {
            self.bytes.decode(bytes, self.endian)?
        };
        let bytes_decoded = ArrayBytes::Fixed(bytes);

        bytes_decoded.validate(num_elements, &self.data_type)?;

        Ok(bytes_decoded)
    }

    fn as_direct_decoder(&self) -> Option<&dyn ArrayToBytesCodecDirectDecodeTraits> {
        Some(self)
    }
    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<ArrayToBytesCodecDirectDecoder, ArrayToBytesCodec> {
        Ok(self)
    }

    fn is_decode_passthrough(&self, _shape: &[NonZeroU64]) -> Result<bool, CodecError> {
        Ok(self.mode == DecodeMode::Passthrough)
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
        let indexer = request.indexer.as_indexer();
        let num_elements = indexer.len();
        if let Some(target_num_elements) = request.target.num_elements()
            && target_num_elements != num_elements
        {
            return Err(
                InvalidNumberOfElementsError::new(target_num_elements, num_elements).into(),
            );
        }

        let Some(num_elements_nz) = NonZeroU64::new(num_elements) else {
            if let Some(fill_value) = &self.fill_value {
                return Ok(Task::ready(place_fill_value(
                    &self.data_type,
                    fill_value,
                    request,
                )?));
            }
            // Undefined fill value: check existence to still detect whether the chunk is missing.
            return Ok(Task::exists(source, move |reads, _| {
                if matches!(reads, Reads::Missing) {
                    return Err(CodecError::UndefinedFillValue);
                }
                place_decoded(ArrayBytes::new_flen(Vec::new()), request.target)
            }));
        };

        let num_bytes = num_elements
            .checked_mul(self.data_type_size as u64)
            .ok_or("the decoded selection size in bytes overflows u64")?;
        let expected_len = usize::try_from(num_bytes)
            .map_err(|_| CodecError::from("the decoded selection size in bytes overflows usize"))?;
        let shape_u64 = bytemuck::must_cast_slice(shape);
        if let Some(raw) = source.as_memory()
            && self.mode != DecodeMode::Decode
        {
            let mut ranges = indexer.iter_contiguous_byte_ranges(shape_u64, self.data_type_size)?;
            let slice_range = |range: std::ops::Range<u64>| -> Result<(usize, usize), CodecError> {
                let raw_len = raw.len() as u64;
                let invalid = || {
                    CodecError::InvalidByteRangeError(
                        zarrs_storage::byte_range::InvalidByteRangeError::new(
                            ByteRange::new(range.clone()),
                            raw_len,
                        ),
                    )
                };
                let start = usize::try_from(range.start).map_err(|_| invalid())?;
                let end = usize::try_from(range.end)
                    .ok()
                    .filter(|&e| e >= start && e <= raw.len())
                    .ok_or_else(invalid)?;
                Ok((start, end))
            };
            let mut target = request.target;
            if target.as_target().is_some() {
                target
                    .with_target_mut(|target| {
                        let ArrayBytesTarget::Fixed(view) = target else {
                            return Err(ExpectedFixedLengthBytesError.into());
                        };
                        self.decode_bounding_into_view(raw, 0, ranges, view)
                    })
                    .transpose()?;
                return Ok(Task::done());
            }
            if self.mode == DecodeMode::Passthrough
                && let Some(first) = ranges.next()
            {
                let (s0, e0) = slice_range(first)?;
                if let Some(second) = ranges.next() {
                    let (s1, e1) = slice_range(second)?;
                    let mut buf = Vec::with_capacity(expected_len);
                    buf.extend_from_slice(&raw[s0..e0]);
                    buf.extend_from_slice(&raw[s1..e1]);
                    for range in ranges {
                        let (s, e) = slice_range(range)?;
                        buf.extend_from_slice(&raw[s..e]);
                    }
                    if buf.len() != expected_len {
                        return Err(InvalidBytesLengthError::new(buf.len(), expected_len).into());
                    }
                    return Ok(Task::value(TaskValue::Array(ArrayBytes::new_flen(buf))));
                }
                if e0 - s0 != expected_len {
                    return Err(InvalidBytesLengthError::new(e0 - s0, expected_len).into());
                }
                // `slice_range` keeps the range within `raw`.
                return Ok(Task::value(TaskValue::Array(ArrayBytes::Fixed(
                    raw.slice(s0..e0),
                ))));
            }
            let mut buf = Vec::with_capacity(expected_len);
            for range in ranges {
                let (s, e) = slice_range(range)?;
                buf.extend_from_slice(&raw[s..e]);
            }
            if buf.len() != expected_len {
                return Err(InvalidBytesLengthError::new(buf.len(), expected_len).into());
            }
            if self.mode == DecodeMode::InPlace {
                self.decode_in_place(&mut buf)?;
            }
            return Ok(Task::value(TaskValue::Array(ArrayBytes::new_flen(buf))));
        }
        let ranges =
            match plan_ranges_for_indexer(indexer, shape_u64, self.data_type_size, num_elements)? {
                PlannedRanges::Single(range) => smallvec::smallvec![range],
                PlannedRanges::Bounding { min_start, span } => {
                    let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
                    let options = *options;
                    return Ok(Task::read(
                        source,
                        [ByteRange::FromStart(min_start, Some(span))],
                        move |reads, ctx| {
                            let Some(raw) = reads.into_single()? else {
                                let fill_value = self
                                    .fill_value
                                    .as_ref()
                                    .ok_or(CodecError::UndefinedFillValue)?;
                                return place_fill_value(&self.data_type, fill_value, request);
                            };
                            let shape_u64 = bytemuck::must_cast_slice(&shape_small);
                            let ranges = request
                                .indexer
                                .as_indexer()
                                .iter_contiguous_byte_ranges(shape_u64, self.data_type_size)?;
                            let mut target = request.target;
                            if self.mode != DecodeMode::Decode && target.as_target().is_some() {
                                target
                                    .with_target_mut(|target| {
                                        let ArrayBytesTarget::Fixed(view) = target else {
                                            return Err(ExpectedFixedLengthBytesError.into());
                                        };
                                        self.decode_bounding_into_view(
                                            &raw, min_start, ranges, view,
                                        )
                                    })
                                    .transpose()?;
                                return Ok(Outcome::done());
                            }
                            let mut buf = Vec::with_capacity(expected_len);
                            for range in ranges {
                                let slice = Self::slice_relative_range(&raw, min_start, range)
                                    .ok_or("bounding range out of bounds")?;
                                buf.extend_from_slice(slice);
                            }
                            self.finish_decode_bytes(
                                CowBytes::from(buf),
                                num_elements_nz,
                                target,
                                &options,
                                ctx.resources(),
                            )
                        },
                    ));
                }
                PlannedRanges::Individual => indexer
                    .iter_contiguous_byte_ranges(shape_u64, self.data_type_size)?
                    .map(ByteRange::new)
                    .collect(),
            };
        let options = *options;
        Ok(Task::read(source, ranges, move |reads, ctx| {
            let Reads::Present { mut slices, .. } = reads else {
                let fill_value = self
                    .fill_value
                    .as_ref()
                    .ok_or(CodecError::UndefinedFillValue)?;
                return place_fill_value(&self.data_type, fill_value, request);
            };
            let mut target = request.target;
            // Multi-range decode directly into a fixed target view avoids an intermediate concatenation buffer.
            if slices.len() > 1
                && self.mode != DecodeMode::Decode
                && let Some(res) = target.with_target_mut(|target| {
                    let ArrayBytesTarget::Fixed(view) = target else {
                        return Err(ExpectedFixedLengthBytesError.into());
                    };
                    self.decode_slices_into_view(&slices, expected_len, view)
                })
            {
                res?;
                return Ok(Outcome::done());
            }
            let bytes = if slices.len() == 1 {
                slices.pop().expect("checked single slice")
            } else {
                let mut buf = Vec::with_capacity(expected_len);
                for slice in &slices {
                    buf.extend_from_slice(slice);
                }
                CowBytes::from(buf)
            };
            self.finish_decode_bytes(bytes, num_elements_nz, target, &options, ctx.resources())
        }))
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::PrepareDecode, CodecError> {
        Ok(zarrs_codec::plan::PrepareDecode::Ready(Arc::new(
            zarrs_codec::plan::SourceDecoder::new(self, source, shape),
        )))
    }

    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if request.mode != PartialWriteMode::PartialAllowed {
            return plan_partial_encode_whole(self, source, shape, request, options);
        }

        request.indexer.validate(shape)?;
        let num_elements = request.indexer.as_indexer().len();
        request.bytes.validate(num_elements, &self.data_type)?;

        if num_elements == 0 {
            return Ok(Task::done());
        }

        if request.indexer.is_whole(shape) {
            if request.mode.omit_empty(options)
                && self
                    .fill_value
                    .as_ref()
                    .is_some_and(|fv| request.bytes.is_fill_value(fv))
            {
                return Ok(Task::ready(Outcome::write_op(WriteOp::Erase)));
            }
            let encoded = self
                .bytes
                .encode(request.bytes.into_fixed()?, self.endian)?;
            return Ok(Task::ready(Outcome::write_op(WriteOp::Set(
                BytePayload::Single(encoded),
            ))));
        }

        let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
        let omit_empty = request.mode.omit_empty(options);
        let PartialEncodeRequest { indexer, bytes, .. } = request;
        Ok(Task::exists(source, move |reads, _ctx| match reads {
            Reads::Present { .. } => {
                let encoded = self.bytes.encode(bytes.into_fixed()?, self.endian)?;
                let shape_u64 = bytemuck::must_cast_slice(&shape_small);
                let byte_ranges = indexer
                    .as_indexer()
                    .iter_contiguous_byte_ranges(shape_u64, self.data_type_size)?;
                let mut offset_in = 0usize;
                let mut offset_bytes = Vec::with_capacity(byte_ranges.size_hint().0);
                for range_out in byte_ranges {
                    let range_len =
                        range_out.end.checked_sub(range_out.start).ok_or_else(|| {
                            CodecError::Other("invalid inverted byte range".to_string())
                        })?;
                    let len = usize::try_from(range_len).map_err(|_| {
                        CodecError::Other("byte range length overflows usize".to_string())
                    })?;
                    let offset_end = offset_in
                        .checked_add(len)
                        .filter(|&end| end <= encoded.len())
                        .ok_or_else(|| {
                            CodecError::Other(
                                "byte ranges exceed the encoded partial update".to_string(),
                            )
                        })?;
                    offset_bytes.push((range_out.start, encoded.slice(offset_in..offset_end)));
                    offset_in = offset_end;
                }
                Ok(Outcome::write_op(WriteOp::SetPartial(offset_bytes)))
            }
            Reads::Missing => {
                let fill_value = self
                    .fill_value
                    .as_ref()
                    .ok_or(CodecError::UndefinedFillValue)?;
                if omit_empty && bytes.is_fill_value(fill_value) {
                    return Ok(Outcome::done());
                }
                let (chunk_elements, _) = decoded_len(self.data_type_size, &shape_small)?;
                let chunk_bytes =
                    ArrayBytes::new_fill_value(&self.data_type, chunk_elements, fill_value)?;
                let shape_u64 = bytemuck::must_cast_slice(&shape_small);
                let updated = zarrs_codec::update_array_bytes(
                    chunk_bytes,
                    shape_u64,
                    indexer.as_indexer(),
                    &bytes,
                    &self.data_type,
                )?;
                let encoded = self.bytes.encode(updated.into_fixed()?, self.endian)?;
                Ok(Outcome::write_op(WriteOp::Set(BytePayload::Single(
                    encoded,
                ))))
            }
        }))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(bytes_codec_partial::BytesCodecPartial::new(
            input_handle,
            shape,
            &self.data_type,
            self.data_type_size,
            self.bytes.clone(),
            self.fill_value.as_ref(),
            self.endian,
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
        Ok(Arc::new(bytes_codec_partial::BytesCodecPartial::new(
            input_handle,
            shape,
            &self.data_type,
            self.data_type_size,
            self.bytes.clone(),
            self.fill_value.as_ref(),
            self.endian,
        )))
    }

    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn SyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(bytes_codec_partial::BytesCodecPartial::new(
            input_output_handle,
            shape,
            &self.data_type,
            self.data_type_size,
            self.bytes.clone(),
            self.fill_value.as_ref(),
            self.endian,
        )))
    }

    #[cfg(feature = "async")]
    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn AsyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        Ok(Arc::new(bytes_codec_partial::BytesCodecPartial::new(
            input_output_handle,
            shape,
            &self.data_type,
            self.data_type_size,
            self.bytes.clone(),
            self.fill_value.as_ref(),
            self.endian,
        )))
    }
}

// SAFETY: `decode_into_direct` writes every byte of a fixed target from decoded bytes of its length, which it checks, or copies decoded elements with `decode_into_array_bytes_target`.
unsafe impl zarrs_codec::ArrayToBytesCodecDirectDecodeTraits for BytesCodecBound {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        if let ArrayBytesTarget::Fixed(output) = output_target {
            let (num_elements, expected_len) = decoded_len(self.data_type_size, shape)?;
            if output.num_elements() != num_elements {
                return Err("the decoded element count does not match the output target".into());
            }
            // Place a contiguous output directly, then decode it in place if required.
            // SAFETY: `dst` is only written with initialised bytes, and all of it is written before returning `Ok`.
            if self.mode != DecodeMode::Decode
                && let Some(dst) = unsafe { output.as_mut_slice() }
                && dst.len() == expected_len
            {
                let dst = match input {
                    BytesDecodeInput::Deferred(source)
                        if source.decoded_representation()
                            == &BytesRepresentation::FixedSize(expected_len as u64) =>
                    {
                        source.decode_into(dst, options, resources)?;
                        // SAFETY: a successful `decode_into` initialises all of `dst`.
                        unsafe { crate::slice_assume_init_mut(dst) }
                    }
                    input @ (BytesDecodeInput::Bytes(_) | BytesDecodeInput::Deferred(_)) => {
                        let bytes = input.into_bytes(options, resources)?;
                        if bytes.len() != expected_len {
                            return Err(
                                InvalidBytesLengthError::new(bytes.len(), expected_len).into()
                            );
                        }
                        crate::write_copy_of_slice(dst, &bytes)
                    }
                };
                if self.mode == DecodeMode::InPlace {
                    self.decode_in_place(dst)?;
                }
                return Ok(());
            }

            let bytes = input.into_bytes(options, resources)?;
            if bytes.len() != expected_len {
                return Err(InvalidBytesLengthError::new(bytes.len(), expected_len).into());
            }
            let bytes = match self.mode {
                DecodeMode::Passthrough => bytes,
                DecodeMode::InPlace => {
                    // Uniquely owned bytes are decoded in place without allocating, then copied.
                    let bytes = match bytes {
                        CowBytes::Shared(shared) => match shared.try_into_mut() {
                            Ok(mut owned) => {
                                self.decode_in_place(&mut owned)?;
                                return Ok(output.copy_from_slice(&owned)?);
                            }
                            Err(shared) => CowBytes::Shared(shared),
                        },
                        bytes @ CowBytes::Borrowed(_) => bytes,
                    };
                    // Otherwise, decoding requires a copy. Decode each region once it is copied
                    // into the output, unless the regions are too small for that to be faster.
                    if output.contiguous_bytes_len() >= FUSED_DECODE_MIN_REGION_LEN {
                        let mut result = Some(Ok(()));
                        output.copy_from_slice_with(&bytes, |region| {
                            if matches!(result, Some(Ok(()))) {
                                result = self.bytes.decode_in_place(region, self.endian);
                            }
                        })?;
                        return Ok(
                            result.ok_or("the data type does not support decoding in place")??
                        );
                    }
                    self.bytes.decode(bytes, self.endian)?
                }
                DecodeMode::Decode => self.bytes.decode(bytes, self.endian)?,
            };
            return Ok(output.copy_from_slice(&bytes)?);
        }

        let bytes = input.into_bytes(options, resources)?;
        let decoded = self.decode(bytes, shape, options, resources)?;
        decode_into_array_bytes_target(self.data_type(), &decoded, output_target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{ArrayBytesFixedDisjointView, ArraySubset, Resources, data_type};
    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs_codec::ArrayToBytesCodecDecodeIntoExt as _;
    fn decode_into_view(
        codec: &Arc<dyn ArrayToBytesCodecTraits>,
        input: BytesDecodeInput<'_>,
        chunk_shape: &[NonZeroU64],
        array_shape: &[u64],
    ) -> (Vec<u16>, Result<(), CodecError>) {
        let num_elements = usize::try_from(array_shape.iter().product::<u64>()).unwrap();
        let mut output = vec![0u16; num_elements];
        let result = {
            let view = unsafe {
                // SAFETY: the only view of output, used synchronously.
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(bytemuck::cast_slice_mut::<u16, u8>(&mut output)),
                    size_of::<u16>(),
                    array_shape,
                    ArraySubset::new_with_shape(bytemuck::must_cast_slice::<_, u64>(chunk_shape)),
                )
            }
            .unwrap();
            codec.decode_into(
                input,
                chunk_shape,
                &mut view.into(),
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
        };
        (output, result)
    }

    #[test]
    fn decode_into_endianness_and_noncontiguous_views() {
        let values = [1u16, 2, 3, 4];
        let shape = [NonZeroU64::new(2).unwrap(); 2];
        for (endian, encoded) in [
            (Endianness::Little, values.map(u16::to_le_bytes).concat()),
            (Endianness::Big, values.map(u16::to_be_bytes).concat()),
        ] {
            let codec = BytesCodec::new(Some(endian))
                .with_context(
                    data_type::uint16(),
                    Some(FillValue::from(0u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            for (array_shape, expected) in [
                ([2, 2], values.to_vec()),
                ([2, 4], vec![1, 2, 0, 0, 3, 4, 0, 0]),
            ] {
                let (output, result) = decode_into_view(
                    &codec,
                    CowBytes::from(encoded.as_slice()).into(),
                    &shape,
                    &array_shape,
                );
                result.unwrap();
                assert_eq!(output, expected);

                let (output, result) = decode_into_view(
                    &codec,
                    CowBytes::from(&encoded[1..]).into(),
                    &shape,
                    &array_shape,
                );
                assert!(result.is_err());
                assert!(output.iter().all(|&value| value == 0));
            }
        }
        let codec = BytesCodec::new(None)
            .with_context(
                data_type::uint16(),
                Some(FillValue::from(0u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        for array_shape in [[2, 2], [2, 4]] {
            let (output, result) = decode_into_view(
                &codec,
                CowBytes::from(&[1; 8][..]).into(),
                &shape,
                &array_shape,
            );
            assert!(result.is_err());
            assert!(output.iter().all(|&value| value == 0));
        }
    }

    #[test]
    fn decode_into_strided_regions_around_fused_threshold() {
        let element_size = size_of::<u16>();
        for endian in [Endianness::Little, Endianness::Big] {
            let codec = BytesCodec::new(Some(endian))
                .with_context(
                    data_type::uint16(),
                    Some(FillValue::from(0u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            let threshold = FUSED_DECODE_MIN_REGION_LEN / element_size;
            for width in [1, threshold - 1, threshold, threshold + 72] {
                let values: Vec<u16> = (0..4 * width)
                    .map(|i| u16::try_from(i * 257 % 65_536).unwrap())
                    .collect();
                let encoded: Vec<u8> = values
                    .iter()
                    .flat_map(|value| match endian {
                        Endianness::Little => value.to_le_bytes(),
                        Endianness::Big => value.to_be_bytes(),
                    })
                    .collect();
                let width_u64 = u64::try_from(width).unwrap();
                let chunk_shape = [
                    NonZeroU64::new(4).unwrap(),
                    NonZeroU64::new(width_u64).unwrap(),
                ];
                let mut expected = vec![0u16; 4 * 2 * width];
                for (row, values) in values.chunks_exact(width).enumerate() {
                    expected[row * 2 * width..][..width].copy_from_slice(values);
                }
                let shared = CowBytes::from(encoded.clone());
                let inputs = [
                    ("borrowed", CowBytes::from(encoded.as_slice())),
                    ("shared", shared.clone()),
                    ("owned", CowBytes::from(encoded.clone())),
                ];
                for (name, input) in inputs {
                    let (output, result) =
                        decode_into_view(&codec, input.into(), &chunk_shape, &[4, 2 * width_u64]);
                    result.unwrap();
                    assert_eq!(output, expected, "{endian:?} {width} {name}");
                }
                // Decoding shared bytes must not modify them in place
                assert_eq!(*shared, *encoded);
            }
        }
    }

    #[test]
    fn decoded_size_overflow() {
        let codec = BytesCodec::default()
            .with_context(
                data_type::uint16(),
                Some(FillValue::from(0u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let options = CodecOptions::default();
        for shape in [
            vec![NonZeroU64::new(u64::MAX).unwrap()],
            vec![NonZeroU64::new(1 << 32).unwrap(); 2],
        ] {
            assert!(codec.encoded_representation(&shape).is_err());
            assert!(
                codec
                    .encode(
                        ArrayBytes::new_flen(vec![0; 2]),
                        &shape,
                        &options,
                        &ComputeResources::default()
                    )
                    .is_err()
            );
            assert!(
                codec
                    .decode(
                        CowBytes::from(&[0; 2][..]),
                        &shape,
                        &options,
                        &ComputeResources::default()
                    )
                    .is_err()
            );
        }
    }

    #[test]
    fn decode_passthrough() {
        let shape = [NonZeroU64::new(1).unwrap()];
        let options = CodecSpecificOptions::default();
        assert!(
            BytesCodec::new(None)
                .with_context(data_type::uint8(), Some(FillValue::from(0u8)), &options)
                .unwrap()
                .is_decode_passthrough(&shape)
                .unwrap()
        );
        assert!(
            BytesCodec::new(Some(Endianness::native()))
                .with_context(data_type::uint16(), Some(FillValue::from(0u16)), &options)
                .unwrap()
                .is_decode_passthrough(&shape)
                .unwrap()
        );
        let non_native = if Endianness::native() == Endianness::Little {
            Endianness::Big
        } else {
            Endianness::Little
        };
        assert!(
            !BytesCodec::new(Some(non_native))
                .with_context(data_type::uint16(), Some(FillValue::from(0u16)), &options)
                .unwrap()
                .is_decode_passthrough(&shape)
                .unwrap()
        );
        assert!(
            BytesCodec::new(None)
                .with_context(
                    data_type::uint8().to_optional(),
                    Some(FillValue::from(0u8).into_optional()),
                    &options
                )
                .is_err()
        );
        assert!(
            BytesCodec::new(None)
                .with_context(
                    data_type::bytes(),
                    Some(FillValue::from(Vec::<u8>::new())),
                    &options
                )
                .is_err()
        );
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn decode_deferred_zstd_input() {
        use zarrs_codec::{BytesDecodeSource, BytesToBytesCodecTraits};

        let values = [1u16, 2, 3, 4];
        let shape = [NonZeroU64::new(2).unwrap(); 2];
        let producer = crate::array::codec::ZstdCodec::new(1, false);
        let options = CodecOptions::default();
        for endian in [Endianness::Little, Endianness::Big] {
            let codec = BytesCodec::new(Some(endian))
                .with_context(
                    data_type::uint16(),
                    Some(FillValue::from(0u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            let encoded = if endian == Endianness::Little {
                values.map(u16::to_le_bytes).concat()
            } else {
                values.map(u16::to_be_bytes).concat()
            };
            let compressed = producer
                .encode(encoded.into(), &options, &ComputeResources::default())
                .unwrap();
            for representation in [
                BytesRepresentation::FixedSize(8),
                BytesRepresentation::BoundedSize(8),
            ] {
                let input = BytesDecodeInput::Deferred(BytesDecodeSource::new(
                    &producer,
                    compressed.clone(),
                    representation,
                ));
                let (output, result) = decode_into_view(&codec, input, &shape, &[2, 2]);
                result.unwrap();
                assert_eq!(output, values);
            }
        }
    }
    #[test]
    fn plan_ranges_heuristics() {
        // Single-element and single-run subsets resolve directly to one exact byte range.
        let single = ArraySubset::new_with_start_shape(vec![3, 2], vec![1, 1]).unwrap();
        assert_eq!(
            plan_ranges_for_indexer(&single, &[32, 8], 4, 1).unwrap(),
            PlannedRanges::Single(ByteRange::FromStart((3 * 8 + 2) * 4, Some(4)))
        );
        let row_slice = ArraySubset::new_with_start_shape(vec![1, 0], vec![2, 8]).unwrap();
        assert_eq!(
            plan_ranges_for_indexer(&row_slice, &[32, 8], 4, 16).unwrap(),
            PlannedRanges::Single(ByteRange::FromStart(8 * 4, Some(16 * 4)))
        );

        // Scattered subset with span < 4096 and n = 20 > 16 coalesces into one bounding range.
        let small_span = ArraySubset::new_with_start_shape(vec![2, 1], vec![20, 1]).unwrap();
        let expected_start = (2 * 8 + 1) * 4;
        let expected_end = ((21 * 8 + 1) + 1) * 4;
        assert_eq!(
            plan_ranges_for_indexer(&small_span, &[32, 8], 4, 20).unwrap(),
            PlannedRanges::Bounding {
                min_start: expected_start,
                span: expected_end - expected_start,
            }
        );

        // Exactly n = 16 does not coalesce (threshold is strictly > 16).
        let threshold_16 = ArraySubset::new_with_start_shape(vec![0, 1], vec![16, 1]).unwrap();
        assert_eq!(
            plan_ranges_for_indexer(&threshold_16, &[32, 8], 4, 16).unwrap(),
            PlannedRanges::Individual
        );

        // Large span (> 4096): 32 rows × 1024-byte row stride => span ≈ 31 KiB, span/4096 = 7, n = 32 > 16 => coalesces.
        let large_span_dense = ArraySubset::new_with_start_shape(vec![0, 0], vec![32, 1]).unwrap();
        assert!(matches!(
            plan_ranges_for_indexer(&large_span_dense, &[64, 256], 4, 32).unwrap(),
            PlannedRanges::Bounding { min_start: 0, .. }
        ));

        // Large span with huge stride: 20 rows × 64 KiB stride => span ≈ 1.2 MiB, span/4096 ≈ 304 >= 20 => individual.
        let large_span_sparse = ArraySubset::new_with_start_shape(vec![0, 0], vec![20, 1]).unwrap();
        assert_eq!(
            plan_ranges_for_indexer(&large_span_sparse, &[32, 16384], 4, 20).unwrap(),
            PlannedRanges::Individual
        );

        // Generic non-monotonic coordinate indexer with n = 18 > 16 and small span coalesces.
        let coords: Vec<Vec<u64>> = (0..18).rev().map(|r| vec![r, r % 2]).collect();
        let planned = plan_ranges_for_indexer(&coords, &[20, 4], 2, 18).unwrap();
        assert!(matches!(planned, PlannedRanges::Bounding { .. }));
    }

    #[test]
    fn plan_decode_bounding_range_sync_and_into() {
        use zarrs_codec::plan::{DecodeRequest, PlanIndexer, ReadIntent, TaskStep, TaskTarget};

        let shape = [NonZeroU64::new(24).unwrap(), NonZeroU64::new(4).unwrap()];
        let values: Vec<u16> = (0u16..96).collect();
        let non_native = if Endianness::native() == Endianness::Little {
            Endianness::Big
        } else {
            Endianness::Little
        };

        for endian in [Endianness::native(), non_native] {
            let codec = BytesCodec::new(Some(endian))
                .with_context(
                    data_type::uint16(),
                    Some(FillValue::from(0xAA55u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            let encoded = codec
                .encode(
                    ArrayBytes::from(bytemuck::cast_slice::<u16, u8>(&values).to_vec()),
                    &shape,
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();

            // 20 scattered non-monotonic coordinates => triggers bounding range read.
            let coords: Vec<Vec<u64>> =
                (0u64..20).rev().map(|r| vec![r + 2, (r * 3) % 4]).collect();
            let expected: Vec<u16> = coords
                .iter()
                .map(|c| values[usize::try_from(c[0] * 4 + c[1]).unwrap()])
                .collect();

            // Verify the task emits a single bounding byte range.
            let task = codec
                .clone()
                .plan_decode(
                    ByteSource::external(),
                    &shape,
                    DecodeRequest {
                        indexer: PlanIndexer::Borrowed(&coords),
                        target: TaskTarget::Value,
                    },
                    &CodecOptions::default(),
                )
                .unwrap();
            let TaskStep::Deferred(deferred) = task.into_step() else {
                panic!("expected deferred read task");
            };
            let ReadIntent::Ranges(ranges) = deferred.intent() else {
                panic!("expected range read intent");
            };
            assert_eq!(ranges.len(), 1, "scattered ranges should coalesce to 1");

            // Drive TaskTarget::Value against present bytes.
            let handle: Arc<dyn crate::array::codec::SyncBytesPartialDecoderTraits> =
                Arc::new(encoded.to_vec());
            let task = codec
                .clone()
                .plan_decode(
                    ByteSource::external(),
                    &shape,
                    DecodeRequest {
                        indexer: PlanIndexer::Borrowed(&coords),
                        target: TaskTarget::Value,
                    },
                    &CodecOptions::default(),
                )
                .unwrap();
            let TaskValue::Array(decoded) = crate::array::codec::driver::drive(
                task,
                &*handle,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap() else {
                panic!("expected array value");
            };
            assert_eq!(
                bytemuck::cast_slice::<u8, u16>(&decoded.into_fixed().unwrap()),
                expected.as_slice()
            );

            // Drive TaskTarget::Into directly into a strided output view.
            let mut out = vec![0u16; 40];
            {
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        UnsafeCellSlice::new(bytemuck::cast_slice_mut::<u16, u8>(&mut out)),
                        size_of::<u16>(),
                        &[20, 2],
                        ArraySubset::new_with_start_shape(vec![0, 1], vec![20, 1]).unwrap(),
                    )
                    .unwrap()
                };
                let task = codec
                    .clone()
                    .plan_decode(
                        ByteSource::external(),
                        &shape,
                        DecodeRequest {
                            indexer: PlanIndexer::Borrowed(&coords),
                            target: TaskTarget::Into(ArrayBytesTarget::Fixed(view)),
                        },
                        &CodecOptions::default(),
                    )
                    .unwrap();
                crate::array::codec::driver::drive(
                    task,
                    &*handle,
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap();
            }
            for (i, &val) in expected.iter().enumerate() {
                assert_eq!(out[i * 2], 0);
                assert_eq!(out[i * 2 + 1], val);
            }

            // Missing chunk produces fill value via the bounding range path.
            let missing: Arc<dyn crate::array::codec::SyncBytesPartialDecoderTraits> =
                Arc::new(std::sync::Mutex::new(None::<Vec<u8>>));
            let task = codec
                .plan_decode(
                    ByteSource::external(),
                    &shape,
                    DecodeRequest {
                        indexer: PlanIndexer::Borrowed(&coords),
                        target: TaskTarget::Value,
                    },
                    &CodecOptions::default(),
                )
                .unwrap();
            let TaskValue::Array(decoded) = crate::array::codec::driver::drive(
                task,
                &*missing,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap() else {
                panic!("expected array value");
            };
            assert_eq!(
                bytemuck::cast_slice::<u8, u16>(&decoded.into_fixed().unwrap()),
                vec![0xAA55u16; 20].as_slice()
            );
        }
    }

    #[test]
    fn in_memory_plan_decode_validates_decoded_byte_length() {
        use std::ops::Range;
        use zarrs_chunk_grid::{ArrayIndices, Indexer, IndexerError, IndexerIterator};
        use zarrs_codec::UnboundArrayToBytesCodecTraits;
        use zarrs_codec::plan::PlanIndexer;

        struct ShortRangesIndexer {
            ranges: Vec<Range<u64>>,
            reported_len: u64,
        }

        impl Indexer for ShortRangesIndexer {
            fn dimensionality(&self) -> usize {
                1
            }

            fn len(&self) -> u64 {
                self.reported_len
            }

            fn output_shape(&self) -> Vec<u64> {
                vec![self.reported_len]
            }

            fn validate(&self, _array_shape: &[u64]) -> Result<(), IndexerError> {
                Ok(())
            }

            fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
                Box::new(std::iter::empty())
            }

            fn iter_linearised_indices(
                &self,
                _array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
                Ok(Box::new(std::iter::empty()))
            }

            fn iter_contiguous_linearised_indices(
                &self,
                _array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
                Ok(Box::new(std::iter::empty()))
            }

            fn iter_contiguous_byte_ranges(
                &self,
                _array_shape: &[u64],
                _element_size: usize,
            ) -> Result<Box<dyn IndexerIterator<Item = Range<u64>>>, IndexerError> {
                Ok(Box::new(self.ranges.clone().into_iter()))
            }
        }

        let shape = [NonZeroU64::new(4).unwrap()];
        let raw = vec![0u8; 8];
        for endian in [Endianness::Little, Endianness::Big] {
            let codec = BytesCodec::new(Some(endian))
                .with_context(
                    crate::array::data_type::uint16(),
                    Some(FillValue::from(0u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            for ranges in [vec![0..2], vec![0..2, 4..6], vec![]] {
                let indexer = ShortRangesIndexer {
                    ranges,
                    reported_len: 3,
                };
                let err = codec
                    .clone()
                    .plan_decode(
                        ByteSource::memory(CowBytes::Borrowed(&raw)),
                        &shape,
                        DecodeRequest {
                            indexer: PlanIndexer::Borrowed(&indexer),
                            target: TaskTarget::Value,
                        },
                        &CodecOptions::default(),
                    )
                    .unwrap_err();
                assert!(matches!(err, CodecError::UnexpectedChunkDecodedSize(_)));
            }
        }
    }
}
