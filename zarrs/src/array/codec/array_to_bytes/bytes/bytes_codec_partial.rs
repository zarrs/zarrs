use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs_codec::CowBytes;

use super::bytes_codec::decoded_len;
use super::{BytesDataTypeTraitsArc, Endianness};
use crate::array::{ArrayBytes, DataType, FillValue, IndexerError, update_array_bytes};
use zarrs_codec::{
    ArrayPartialDecoderNoSubchunkingTraits, CodecError, CodecOptions, Resources,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits, SyncBytesPartialDecoderTraits,
    SyncBytesPartialEncoderTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{
    AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoderTraits,
    AsyncBytesPartialEncoderTraits,
};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRange;

/// Partial decoder for the `bytes` codec.
pub(crate) struct BytesCodecPartial<T: ?Sized> {
    input_output_handle: Arc<T>,
    shape: Vec<NonZeroU64>,
    data_type: DataType,
    data_type_size: usize,
    /// The `bytes` codec support of `data_type`.
    bytes: BytesDataTypeTraitsArc,
    fill_value: Option<FillValue>,
    endian: Option<Endianness>,
}

impl<T: ?Sized> BytesCodecPartial<T> {
    /// Create a new partial decoder for the `bytes` codec.
    pub(crate) fn new(
        input_output_handle: Arc<T>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        data_type_size: usize,
        bytes: BytesDataTypeTraitsArc,
        fill_value: Option<&FillValue>,
        endian: Option<Endianness>,
    ) -> Self {
        Self {
            input_output_handle,
            shape: shape.to_vec(),
            data_type: data_type.clone(),
            data_type_size,
            bytes,
            fill_value: fill_value.cloned(),
            endian,
        }
    }

    /// Return the fill value.
    ///
    /// # Errors
    /// Returns [`CodecError::UndefinedFillValue`] if the fill value is undefined.
    fn fill_value(&self) -> Result<&FillValue, CodecError> {
        self.fill_value
            .as_ref()
            .ok_or(CodecError::UndefinedFillValue)
    }

    /// Returns true if `bytes` is entirely the fill value and the chunk can be omitted.
    ///
    /// Always false if the fill value is undefined.
    fn is_omittable(&self, bytes: &ArrayBytes<'_>, options: &CodecOptions) -> bool {
        !options.store_empty_chunks()
            && self
                .fill_value
                .as_ref()
                .is_some_and(|fill_value| bytes.is_fill_value(fill_value))
    }

    /// Decode bytes, applying endianness conversion if required.
    fn decode_bytes<'a>(&self, bytes: CowBytes<'a>) -> Result<CowBytes<'a>, CodecError> {
        Ok(self.bytes.decode(bytes, self.endian)?)
    }

    /// Encode bytes, applying endianness conversion if required.
    fn encode_bytes<'a>(&self, bytes: CowBytes<'a>) -> Result<CowBytes<'a>, CodecError> {
        Ok(self.bytes.encode(bytes, self.endian)?)
    }

    /// Validate the indexer's dimensionality against the chunk shape.
    fn validate_indexer_dimensionality(
        &self,
        indexer: &dyn crate::array::Indexer,
    ) -> Result<(), CodecError> {
        if indexer.dimensionality() != self.shape.len() {
            return Err(IndexerError::new_incompatible_dimensionality(
                indexer.dimensionality(),
                self.shape.len(),
            )
            .into());
        }

        Ok(())
    }

    /// Pair the `encoded` elements at `indexer` with their byte offsets, for writing in place into an existing chunk.
    fn offset_bytes_in_place<'b>(
        &self,
        indexer: &dyn crate::array::Indexer,
        encoded: &'b [u8],
    ) -> Result<Vec<(u64, CowBytes<'b>)>, CodecError> {
        let chunk_shape = bytemuck::must_cast_slice(&self.shape);
        let byte_ranges = indexer.iter_contiguous_byte_ranges(chunk_shape, self.data_type_size)?;
        let mut offset_in = 0usize;
        let mut offset_bytes = Vec::with_capacity(byte_ranges.size_hint().0);
        for range_out in byte_ranges {
            let len = range_out
                .end
                .checked_sub(range_out.start)
                .and_then(|len| usize::try_from(len).ok())
                .ok_or_else(|| {
                    CodecError::Other("invalid byte range in bytes partial encode".to_string())
                })?;
            let offset_end = offset_in
                .checked_add(len)
                .filter(|&end| end <= encoded.len())
                .ok_or_else(|| {
                    CodecError::Other("byte ranges exceed the encoded partial update".to_string())
                })?;
            offset_bytes.push((
                range_out.start,
                CowBytes::from(&encoded[offset_in..offset_end]),
            ));
            offset_in = offset_end;
        }
        Ok(offset_bytes)
    }

    /// Encode a missing chunk initialised with the fill value and updated with `bytes` at `indexer`.
    fn encode_missing<'a>(
        &self,
        indexer: &dyn crate::array::Indexer,
        bytes: &ArrayBytes<'_>,
    ) -> Result<CowBytes<'a>, CodecError> {
        let (num_elements, _) = decoded_len(self.data_type_size, &self.shape)?;
        let chunk_bytes =
            ArrayBytes::new_fill_value(&self.data_type, num_elements, self.fill_value()?)?;
        let chunk_shape = bytemuck::must_cast_slice(&self.shape);
        let chunk_bytes =
            update_array_bytes(chunk_bytes, chunk_shape, indexer, bytes, &self.data_type)?;
        let chunk_bytes = chunk_bytes.into_fixed().expect("fixed data type");
        self.encode_bytes(chunk_bytes)
    }
}

/// The `bytes` codec encodes a chunk as a whole, so it has no subchunks.
impl<T: ?Sized> ArrayPartialDecoderNoSubchunkingTraits for BytesCodecPartial<T> {}

impl<T: ?Sized> SyncArrayPartialDecoderTraits for BytesCodecPartial<T>
where
    T: SyncBytesPartialDecoderTraits,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        self.input_output_handle.exists()
    }

    fn size_held(&self) -> usize {
        self.input_output_handle.size_held()
    }

    fn partial_decode(
        &self,
        indexer: &dyn crate::array::Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        self.validate_indexer_dimensionality(indexer)?;

        let chunk_shape = bytemuck::must_cast_slice(&self.shape);
        // Get byte ranges
        let byte_ranges = indexer
            .iter_contiguous_byte_ranges(chunk_shape, self.data_type_size)?
            .map(ByteRange::new);

        // Decode
        let decoded = self.input_output_handle.partial_decode_many(
            Box::new(byte_ranges),
            options,
            resources,
        )?;

        let decoded = if let Some(decoded) = decoded {
            ArrayBytes::from(self.decode_bytes(CowBytes::from(decoded.concat()))?)
        } else {
            ArrayBytes::new_fill_value(&self.data_type, indexer.len(), self.fill_value()?)?
        };

        decoded.validate(indexer.len(), &self.data_type)?;
        Ok(decoded)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_output_handle.supports_partial_decode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: ?Sized> AsyncArrayPartialDecoderTraits for BytesCodecPartial<T>
where
    T: AsyncBytesPartialDecoderTraits,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        self.input_output_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_output_handle.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn crate::array::Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.validate_indexer_dimensionality(indexer)?;

        let chunk_shape = bytemuck::must_cast_slice(&self.shape);

        // Get byte ranges
        let byte_ranges = indexer
            .iter_contiguous_byte_ranges(chunk_shape, self.data_type_size)?
            .map(ByteRange::new);

        // Decode
        let decoded = self
            .input_output_handle
            .partial_decode_many(Box::new(byte_ranges), options, resources)
            .await?;

        let decoded = if let Some(decoded) = decoded {
            ArrayBytes::from(self.decode_bytes(CowBytes::from(decoded.concat()))?)
        } else {
            ArrayBytes::new_fill_value(&self.data_type, indexer.len(), self.fill_value()?)?
        };

        decoded.validate(indexer.len(), &self.data_type)?;
        Ok(decoded)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_output_handle.supports_partial_decode()
    }
}

impl<T: ?Sized> SyncArrayPartialEncoderTraits for BytesCodecPartial<T>
where
    T: SyncBytesPartialEncoderTraits,
{
    fn erase(&self) -> Result<(), CodecError> {
        self.input_output_handle.erase()
    }

    fn partial_encode(
        &self,
        indexer: &dyn crate::array::Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        self.validate_indexer_dimensionality(indexer)?;
        bytes.validate(indexer.len(), &self.data_type)?;

        // An update of the entire chunk replaces it, so the existing chunk is not read.
        // It is erased if it is entirely the fill value, as with other partial encoders.
        let chunk_shape = bytemuck::must_cast_slice(&self.shape);
        if indexer.covers_array(chunk_shape) {
            if self.is_omittable(bytes, options) {
                return self.input_output_handle.erase();
            }
            let chunk_bytes = self.encode_bytes(bytes.clone().into_fixed()?)?;
            return self
                .input_output_handle
                .encode(chunk_bytes, options, resources);
        }

        // Only the written elements are encoded, so an existing chunk is never read.
        // A chunk left holding only the fill value is therefore not erased.
        if self.input_output_handle.exists()? {
            let encoded = self.encode_bytes(bytes.clone().into_fixed()?)?;
            let offset_bytes = self.offset_bytes_in_place(indexer, &encoded)?;
            self.input_output_handle.partial_encode_many(
                Box::new(offset_bytes.into_iter()),
                options,
                resources,
            )
        } else if self.is_omittable(bytes, options) {
            Ok(())
        } else {
            let chunk_bytes = self.encode_missing(indexer, bytes)?;
            self.input_output_handle
                .encode(chunk_bytes, options, resources)
        }
    }

    fn supports_partial_encode(&self) -> bool {
        self.input_output_handle.supports_partial_encode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: ?Sized> AsyncArrayPartialEncoderTraits for BytesCodecPartial<T>
where
    T: AsyncBytesPartialEncoderTraits,
{
    async fn erase(&self) -> Result<(), CodecError> {
        self.input_output_handle.erase().await
    }

    async fn partial_encode(
        &self,
        indexer: &dyn crate::array::Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        self.validate_indexer_dimensionality(indexer)?;
        bytes.validate(indexer.len(), &self.data_type)?;

        // An update of the entire chunk replaces it, so the existing chunk is not read.
        // It is erased if it is entirely the fill value, as with other partial encoders.
        let chunk_shape = bytemuck::must_cast_slice(&self.shape);
        if indexer.covers_array(chunk_shape) {
            if self.is_omittable(bytes, options) {
                return self.input_output_handle.erase().await;
            }
            let chunk_bytes = self.encode_bytes(bytes.clone().into_fixed()?)?;
            return self
                .input_output_handle
                .encode(chunk_bytes, options, resources)
                .await;
        }

        // Only the written elements are encoded, so an existing chunk is never read.
        // A chunk left holding only the fill value is therefore not erased.
        if self.input_output_handle.exists().await? {
            let encoded = self.encode_bytes(bytes.clone().into_fixed()?)?;
            let offset_bytes = self.offset_bytes_in_place(indexer, &encoded)?;
            self.input_output_handle
                .partial_encode_many(Box::new(offset_bytes.into_iter()), options, resources)
                .await
        } else if self.is_omittable(bytes, options) {
            Ok(())
        } else {
            let chunk_bytes = self.encode_missing(indexer, bytes)?;
            self.input_output_handle
                .encode(chunk_bytes, options, resources)
                .await
        }
    }

    fn supports_partial_encode(&self) -> bool {
        self.input_output_handle.supports_partial_encode()
    }
}
