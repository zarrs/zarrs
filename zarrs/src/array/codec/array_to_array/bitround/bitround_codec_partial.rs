use std::num::NonZeroU64;
use std::sync::Arc;

use super::BitroundDataTypeTraitsArc;
use crate::array::{ChunkShape, DataType, FillValue};
use zarrs_codec::{
    ArrayBytes, CodecError, CodecOptions, Resources, SyncArrayPartialDecoderSubchunkingTraits,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoderTraits,
};
use zarrs_storage::StorageError;

/// Generic partial codec for the bitround codec.
pub(crate) struct BitroundCodecPartial<T: ?Sized> {
    input_output_handle: Arc<T>,
    shape: ChunkShape,
    data_type: DataType,
    fill_value: Option<FillValue>,
    fill_value_differs: bool,
    /// The `bitround` codec support of `data_type`.
    bitround: BitroundDataTypeTraitsArc,
    keepbits: u32,
}

impl<T: ?Sized> BitroundCodecPartial<T> {
    /// Create a new [`BitroundCodecPartial`].
    pub(crate) fn new(
        input_output_handle: Arc<T>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: Option<&FillValue>,
        encoded_fill_value: Option<&FillValue>,
        bitround: BitroundDataTypeTraitsArc,
        keepbits: u32,
    ) -> Self {
        Self {
            input_output_handle,
            shape: shape.to_vec(),
            data_type: data_type.clone(),
            fill_value: fill_value.cloned(),
            fill_value_differs: fill_value != encoded_fill_value,
            bitround,
            keepbits,
        }
    }

    fn inner_encode_options(&self, bytes: &ArrayBytes<'_>, options: &CodecOptions) -> CodecOptions {
        if !options.store_empty_chunks()
            && self
                .fill_value
                .as_ref()
                .is_some_and(|fv| !bytes.is_fill_value(fv))
        {
            options.with_store_empty_chunks(true)
        } else {
            *options
        }
    }
}

impl<T: ?Sized> SyncArrayPartialDecoderSubchunkingTraits for BitroundCodecPartial<T>
where
    T: SyncArrayPartialDecoderSubchunkingTraits,
{
    fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<zarrs_chunk_grid::ChunkGrid>>, CodecError> {
        self.input_output_handle
            .local_subchunk_grids(options, resources)
    }
}

impl<T: ?Sized> SyncArrayPartialDecoderTraits for BitroundCodecPartial<T>
where
    T: SyncArrayPartialDecoderTraits,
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
        if self.fill_value_differs && !self.input_output_handle.exists()? {
            indexer.validate(bytemuck::must_cast_slice(&self.shape))?;
            let fill_value = self
                .fill_value
                .as_ref()
                .ok_or(CodecError::UndefinedFillValue)?;
            return Ok(ArrayBytes::new_fill_value(
                &self.data_type,
                indexer.len(),
                fill_value,
            )?);
        }
        // Bitround codec does pass-through decoding
        self.input_output_handle
            .partial_decode(indexer, options, resources)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_output_handle.supports_partial_decode()
    }
}

impl<T: ?Sized> SyncArrayPartialEncoderTraits for BitroundCodecPartial<T>
where
    T: SyncArrayPartialEncoderTraits,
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
        if !options.store_empty_chunks()
            && let Some(fill_value) = &self.fill_value
            && bytes.is_fill_value(fill_value)
        {
            if indexer.covers_array(bytemuck::must_cast_slice(&self.shape)) {
                return self.input_output_handle.erase();
            }
            if !self.input_output_handle.exists()? {
                return Ok(());
            }
        }
        // For bitround codec, we need to apply the rounding to the input bytes before encoding
        let inner_options = self.inner_encode_options(bytes, options);
        let mut bytes_copy = bytes.clone().into_fixed()?;
        bytes_copy.with_mut(|bytes| self.bitround.round(bytes, self.keepbits));
        let rounded_bytes = ArrayBytes::from(bytes_copy);

        self.input_output_handle
            .partial_encode(indexer, &rounded_bytes, &inner_options, resources)
    }

    fn supports_partial_encode(&self) -> bool {
        self.input_output_handle.supports_partial_encode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: ?Sized> AsyncArrayPartialDecoderSubchunkingTraits for BitroundCodecPartial<T>
where
    T: AsyncArrayPartialDecoderSubchunkingTraits,
{
    async fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<zarrs_chunk_grid::ChunkGrid>>, CodecError> {
        self.input_output_handle
            .local_subchunk_grids(options, resources)
            .await
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: ?Sized> AsyncArrayPartialDecoderTraits for BitroundCodecPartial<T>
where
    T: AsyncArrayPartialDecoderTraits,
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
        if self.fill_value_differs && !self.input_output_handle.exists().await? {
            indexer.validate(bytemuck::must_cast_slice(&self.shape))?;
            let fill_value = self
                .fill_value
                .as_ref()
                .ok_or(CodecError::UndefinedFillValue)?;
            return Ok(ArrayBytes::new_fill_value(
                &self.data_type,
                indexer.len(),
                fill_value,
            )?);
        }
        // Bitround codec does pass-through decoding
        self.input_output_handle
            .partial_decode(indexer, options, resources)
            .await
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_output_handle.supports_partial_decode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: ?Sized> AsyncArrayPartialEncoderTraits for BitroundCodecPartial<T>
where
    T: AsyncArrayPartialEncoderTraits,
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
        if !options.store_empty_chunks()
            && let Some(fill_value) = &self.fill_value
            && bytes.is_fill_value(fill_value)
        {
            if indexer.covers_array(bytemuck::must_cast_slice(&self.shape)) {
                return self.input_output_handle.erase().await;
            }
            if !self.input_output_handle.exists().await? {
                return Ok(());
            }
        }
        // For bitround codec, we need to apply the rounding to the input bytes before encoding
        let inner_options = self.inner_encode_options(bytes, options);
        let mut bytes_copy = bytes.clone().into_fixed()?;
        bytes_copy.with_mut(|bytes| self.bitround.round(bytes, self.keepbits));
        let rounded_bytes = ArrayBytes::from(bytes_copy);

        self.input_output_handle
            .partial_encode(indexer, &rounded_bytes, &inner_options, resources)
            .await
    }

    fn supports_partial_encode(&self) -> bool {
        self.input_output_handle.supports_partial_encode()
    }
}
