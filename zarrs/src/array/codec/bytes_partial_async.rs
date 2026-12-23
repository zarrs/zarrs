use std::any::Any;
use std::sync::Arc;

use zarrs_plugin::{MaybeSend, MaybeSync};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::{
    AsyncReadableStorageTraits, AsyncReadableWritableStorageTraits, OffsetBytesIterator,
    PartialValues, StorageError, StoreKey,
};

use super::bytes_partial_sync::extract_partial_values;
use zarrs_codec::CowBytes;

/// A shared asynchronous partial bytes decoder.
pub type AsyncBytesPartialDecoder = Arc<dyn AsyncBytesPartialDecoderTraits>;

/// Asynchronous partial bytes decoder traits.
#[maybe_send_sync::async_trait]
pub trait AsyncBytesPartialDecoderTraits: Any + MaybeSend + MaybeSync {
    /// Returns whether the chunk exists.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    async fn exists(&self) -> Result<bool, StorageError>;

    /// Returns the total size in bytes of the chunk, or [`None`] if it does not exist.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or size queries are unsupported.
    async fn size(&self) -> Result<Option<u64>, StorageError> {
        if self.exists().await? {
            Err(StorageError::Unsupported(
                "size queries are not supported by this bytes partial decoder".to_string(),
            ))
        } else {
            Ok(None)
        }
    }

    /// Returns the size of chunk bytes held by the partial decoder.
    ///
    /// Intended for use by size-constrained partial decoder caches.
    fn size_held(&self) -> usize;

    /// Decode all bytes.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    async fn decode<'a>(&'a self) -> Result<Option<CowBytes<'a>>, StorageError> {
        self.partial_decode(ByteRange::FromStart(0, None)).await
    }

    /// Partially decode a byte range.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or the byte range is invalid.
    async fn partial_decode<'a>(
        &'a self,
        decoded_region: ByteRange,
    ) -> Result<Option<CowBytes<'a>>, StorageError> {
        Ok(self
            .partial_decode_many(Box::new([decoded_region].into_iter()))
            .await?
            .map(|mut partial| partial.values.pop().expect("single byte range")))
    }

    /// Partially decode byte ranges.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// Set [`PartialValues::size`] if the size of the chunk is known without an extra request, so that callers need not call [`size`](Self::size).
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or a byte range is invalid.
    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
    ) -> Result<Option<PartialValues<Vec<CowBytes<'a>>>>, StorageError>;

    /// Returns whether this decoder supports partial decoding.
    ///
    /// If this returns `true`, the decoder can efficiently handle partial decoding operations.
    /// If this returns `false`, partial decoding will fall back to a full decode operation.
    fn supports_partial_decode(&self) -> bool;
}

/// A shared asynchronous partial bytes encoder.
pub type AsyncBytesPartialEncoder = Arc<dyn AsyncBytesPartialEncoderTraits>;

/// Asynchronous partial bytes encoder traits.
#[maybe_send_sync::async_trait]
pub trait AsyncBytesPartialEncoderTraits:
    AsyncBytesPartialDecoderTraits + Any + MaybeSend + MaybeSync
{
    /// Encode the entire chunk, replacing any existing chunk.
    ///
    /// Unlike [`erase`](Self::erase) followed by [`partial_encode`](Self::partial_encode) at offset 0, this leaves no bytes of the existing chunk beyond `bytes`, and does not remove the existing chunk if it fails before writing.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn encode(&self, bytes: CowBytes<'_>) -> Result<(), StorageError>;

    /// Partially encode a chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or the byte range is invalid.
    async fn partial_encode(&self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.partial_encode_many(Box::new([(offset, bytes)].into_iter()))
            .await
    }

    /// Partially encode a chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or a byte range is invalid.
    async fn partial_encode_many<'a>(
        &'a self,
        offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
    ) -> Result<(), StorageError>;

    /// Erase the chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn erase(&self) -> Result<(), StorageError>;

    /// Returns whether this encoder supports partial encoding.
    ///
    /// If this returns `true`, the encoder can efficiently handle partial encoding operations.
    /// If this returns `false`, partial encoding will fall back to a full decode and encode operation.
    fn supports_partial_encode(&self) -> bool;
}

#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for CowBytes<'static> {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(Some(self.as_ref().len() as u64))
    }

    fn size_held(&self) -> usize {
        self.as_ref().len()
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
    ) -> Result<Option<PartialValues<Vec<CowBytes<'a>>>>, StorageError> {
        Ok(Some(extract_partial_values(self, decoded_regions)?))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for Vec<u8> {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(Some(self.len() as u64))
    }

    fn size_held(&self) -> usize {
        self.len()
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
    ) -> Result<Option<PartialValues<Vec<CowBytes<'a>>>>, StorageError> {
        Ok(Some(extract_partial_values(self, decoded_regions)?))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[maybe_send_sync::async_trait]
impl<TStorage: AsyncReadableStorageTraits + 'static> AsyncBytesPartialDecoderTraits
    for (TStorage, StoreKey)
{
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(self.0.size_key(&self.1).await?.is_some())
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        self.0.size_key(&self.1).await
    }

    fn size_held(&self) -> usize {
        0
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
    ) -> Result<Option<PartialValues<Vec<CowBytes<'a>>>>, StorageError> {
        let partial = self.0.get_partial_many(&self.1, decoded_regions).await?;
        Ok(if let Some(mut partial) = partial {
            use futures::StreamExt;
            let mut outputs = Vec::with_capacity(partial.values.size_hint().0);
            while let Some(bytes) = partial.values.next().await {
                outputs.push(CowBytes::from(bytes?));
            }
            Some(PartialValues::new(outputs).with_size(partial.size))
        } else {
            None
        })
    }

    fn supports_partial_decode(&self) -> bool {
        self.0.supports_get_partial()
    }
}

#[maybe_send_sync::async_trait]
impl<TStorage: AsyncReadableWritableStorageTraits + 'static> AsyncBytesPartialEncoderTraits
    for (TStorage, StoreKey)
{
    async fn encode(&self, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.0.set(&self.1, bytes).await
    }

    async fn partial_encode_many<'a>(
        &'a self,
        offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
    ) -> Result<(), StorageError> {
        let offset_values = offset_values
            .into_iter()
            .map(|(offset, bytes)| (offset, bytes.into_static()));
        self.0
            .set_partial_many(&self.1, Box::new(offset_values))
            .await
    }

    async fn erase(&self) -> Result<(), StorageError> {
        self.0.erase(&self.1).await
    }

    fn supports_partial_encode(&self) -> bool {
        self.0.supports_set_partial()
    }
}
