use std::sync::Arc;
use zarrs_codec::Resources;

#[cfg(feature = "async")]
use async_generic::async_generic;
use std::num::NonZeroU64;
use std::ops::Range;

use super::packbits_codec::PackBitsCodecBound;
use super::unpack;
use crate::array::{ArrayBytes, ChunkShape, CowBytes, DataType};
use zarrs_codec::{
    ArrayPartialDecoderNoSubchunkingTraits, CodecError, CodecOptions, InvalidBytesLengthError,
    SyncArrayPartialDecoderTraits, SyncBytesPartialDecoderTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncBytesPartialDecoderTraits};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRange;

/// Retrieve the packed bytes of `bit_ranges` from packed elements starting at `packed_start`.
///
/// Returns [`None`] if the encoded bytes do not exist.
///
/// # Errors
/// Returns an error if the bytes cannot be retrieved, or a byte range has an unexpected length.
#[cfg_attr(feature = "async", async_generic(
    async_signature(
    input_handle: &'a (impl AsyncBytesPartialDecoderTraits + ?Sized),
    bit_ranges: &'a [Range<u64>],
    packed_start: u64,
    options: &CodecOptions,
    resources: &Resources,
)))]
fn retrieve_packed<'a>(
    input_handle: &'a (impl SyncBytesPartialDecoderTraits + ?Sized),
    bit_ranges: &'a [Range<u64>],
    packed_start: u64,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
    let byte_range = |bit_range: &Range<u64>| bit_range.start / 8..bit_range.end.div_ceil(8);
    let byte_ranges = bit_ranges.iter().map(move |bit_range| {
        let byte_range = byte_range(bit_range);
        ByteRange::new(packed_start + byte_range.start..packed_start + byte_range.end)
    });

    #[cfg(feature = "async")]
    let encoded_bytes = if _async {
        input_handle
            .partial_decode_many(Box::new(byte_ranges), options, resources)
            .await
    } else {
        input_handle.partial_decode_many(Box::new(byte_ranges), options, resources)
    }?;
    #[cfg(not(feature = "async"))]
    let encoded_bytes =
        input_handle.partial_decode_many(Box::new(byte_ranges), options, resources)?;

    let Some(encoded_bytes) = encoded_bytes else {
        return Ok(None);
    };
    if encoded_bytes.len() != bit_ranges.len() {
        return Err(CodecError::Other(format!(
            "expected {} byte ranges from the packbits codec input, got {}",
            bit_ranges.len(),
            encoded_bytes.len()
        )));
    }
    for (packed_elements, bit_range) in encoded_bytes.iter().zip(bit_ranges) {
        let expected_len = byte_range(bit_range);
        let expected_len = expected_len
            .end
            .checked_sub(expected_len.start)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| {
                CodecError::Other("invalid packbits byte range: start exceeds end".to_string())
            })?;
        if packed_elements.len() != expected_len {
            return Err(InvalidBytesLengthError::new(packed_elements.len(), expected_len).into());
        }
    }
    Ok(Some(encoded_bytes))
}

#[cfg_attr(feature = "async", async_generic(
    async_signature(
    input_handle: &(impl AsyncBytesPartialDecoderTraits + ?Sized),
    shape: &[NonZeroU64],
    codec: &PackBitsCodecBound,
    indexer: &dyn crate::array::Indexer,
    options: &CodecOptions,
    resources: &Resources,
)))]
fn partial_decode<'a>(
    input_handle: &(impl SyncBytesPartialDecoderTraits + ?Sized),
    shape: &[NonZeroU64],
    codec: &PackBitsCodecBound,
    indexer: &dyn crate::array::Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'a>, CodecError> {
    let PackBitsCodecBound {
        layout,
        element_size_bits,
        data_type,
        data_type_size,
        fill_value,
        ..
    } = codec;
    let element_size_bits = *element_size_bits;
    let data_type_size_dec = *data_type_size;
    let sizes = codec.sizes(shape)?;

    let element_size_bits_usize = usize::try_from(element_size_bits).unwrap();

    // Get the bit ranges that map to the elements
    let bit_ranges = indexer
        .iter_contiguous_byte_ranges(bytemuck::must_cast_slice(shape), element_size_bits_usize)?
        .collect::<Vec<_>>();
    for bit_range in &bit_ranges {
        if bit_range.start > bit_range.end {
            return Err(CodecError::Other(
                "invalid packbits bit range: start exceeds end".to_string(),
            ));
        }
    }

    // The padding encoding byte and encoded length are only checked when decoding, as checking them here
    // would add byte ranges to every partial decode.
    let packed_start = sizes.packed.start as u64;

    // Retrieve those bytes
    #[cfg(feature = "async")]
    let encoded_bytes = if _async {
        retrieve_packed_async(input_handle, &bit_ranges, packed_start, options, resources).await
    } else {
        retrieve_packed(input_handle, &bit_ranges, packed_start, options, resources)
    }?;
    #[cfg(not(feature = "async"))]
    let encoded_bytes =
        retrieve_packed(input_handle, &bit_ranges, packed_start, options, resources)?;

    let Some(encoded_bytes) = encoded_bytes else {
        let fill_value = fill_value.as_ref().ok_or(CodecError::UndefinedFillValue)?;
        return Ok(ArrayBytes::new_fill_value(
            data_type,
            indexer.len(),
            fill_value,
        )?);
    };

    // Convert to elements
    let decoded_len = usize::try_from(indexer.len() * data_type_size_dec as u64).unwrap();
    let mut bytes_dec: Vec<u8> = Vec::with_capacity(decoded_len);
    let mut bytes_dec_remaining = &mut bytes_dec.spare_capacity_mut()[..decoded_len];
    for (packed_elements, bit_range) in encoded_bytes.into_iter().zip(&bit_ranges) {
        let num_elements = bit_range.end.checked_sub(bit_range.start).ok_or_else(|| {
            CodecError::Other("invalid packbits bit range: start exceeds end".to_string())
        })? / element_size_bits;
        let (bytes_dec_range, remaining) = std::mem::take(&mut bytes_dec_remaining)
            .split_at_mut_checked(usize::try_from(num_elements).unwrap() * data_type_size_dec)
            .ok_or("the packbits byte ranges exceed the decoded elements")?;
        bytes_dec_remaining = remaining;
        // The packed elements start part way through the first byte
        let bit_offset = (bit_range.start % 8) as u8;
        unpack(*layout, &packed_elements, bit_offset, bytes_dec_range);
    }
    if !bytes_dec_remaining.is_empty() {
        return Err("the packbits byte ranges do not cover the decoded elements".into());
    }
    // SAFETY: `unpack` initialised consecutive ranges of the first `decoded_len <= capacity` elements,
    // up to the empty remainder.
    unsafe { bytes_dec.set_len(decoded_len) };
    let decoded_bytes = ArrayBytes::Fixed(codec.components_to_bytes(bytes_dec)?);
    Ok(decoded_bytes)
}

/// Partial decoder for the `packbits` codec.
pub(crate) struct PackBitsPartialDecoder<T: ?Sized> {
    input_handle: Arc<T>,
    shape: ChunkShape,
    codec: Arc<PackBitsCodecBound>,
}

impl<T: ?Sized> PackBitsPartialDecoder<T> {
    /// Create a new partial decoder for the `packbits` codec.
    pub(crate) fn new(
        input_handle: Arc<T>,
        shape: ChunkShape,
        codec: Arc<PackBitsCodecBound>,
    ) -> Self {
        Self {
            input_handle,
            shape,
            codec,
        }
    }
}

/// The `packbits` codec encodes a chunk as a whole, so it has no subchunks.
impl<T: ?Sized> ArrayPartialDecoderNoSubchunkingTraits for PackBitsPartialDecoder<T> {}

impl<T: SyncBytesPartialDecoderTraits + ?Sized + 'static> SyncArrayPartialDecoderTraits
    for PackBitsPartialDecoder<T>
{
    fn data_type(&self) -> &DataType {
        &self.codec.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists()
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
    }

    fn partial_decode(
        &self,
        indexer: &dyn crate::array::Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        partial_decode(
            &*self.input_handle,
            &self.shape,
            &self.codec,
            indexer,
            options,
            resources,
        )
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncArrayPartialDecoderTraits
    for PackBitsPartialDecoder<T>
{
    fn data_type(&self) -> &DataType {
        &self.codec.data_type
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn crate::array::Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        partial_decode_async(
            &*self.input_handle,
            &self.shape,
            &self.codec,
            indexer,
            options,
            resources,
        )
        .await
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}
