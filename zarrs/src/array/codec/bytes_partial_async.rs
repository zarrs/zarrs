use std::any::Any;

use zarrs_plugin::{MaybeSend, MaybeSync};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator, extract_byte_ranges};
use zarrs_storage::{
    AsyncReadableStorageTraits, AsyncReadableWritableStorageTraits, OffsetBytesIterator,
    PartialReadMeta, PartialReadOptions, ReadHints, StorageError, StoreKey, WritePayload,
};

use crate::array::Resources;
use zarrs_codec::{CodecOptions, CowBytes};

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

    /// Partially decode a byte range.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or the byte range is invalid.
    async fn partial_decode<'a>(
        &'a self,
        decoded_region: ByteRange,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'a>>, StorageError> {
        Ok(self
            .partial_decode_many(Box::new([decoded_region].into_iter()), options, resources)
            .await?
            .map(|mut v| v.pop().expect("single byte range")))
    }

    /// Partially decode byte ranges.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or a byte range is invalid.
    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError>;

    /// Partially decode byte ranges and return any zero-extra-I/O metadata (such as total size or
    /// object version) supplied by the underlying store.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails, a byte range is invalid, or
    /// conditional options are unsupported or fail.
    async fn partial_decode_many_with_meta<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'a>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by this bytes partial decoder"
                    .to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)
            .await?
            .map(|slices| (slices, PartialReadMeta::default())))
    }

    /// Decode all bytes.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    async fn decode<'a>(
        &'a self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'a>>, StorageError> {
        self.partial_decode(ByteRange::FromStart(0, None), options, resources)
            .await
    }

    /// Returns whether this decoder supports partial decoding.
    ///
    /// If this returns `true`, the decoder can efficiently handle partial decoding operations.
    /// If this returns `false`, partial decoding will fall back to a full decode operation.
    fn supports_partial_decode(&self) -> bool;

    /// Returns read capability and optimization hints for this decoder.
    fn read_hints(&self) -> ReadHints {
        ReadHints::default().with_supports_get_partial(self.supports_partial_decode())
    }
}

/// Asynchronous partial bytes encoder traits.
#[maybe_send_sync::async_trait]
pub trait AsyncBytesPartialEncoderTraits:
    AsyncBytesPartialDecoderTraits + Any + MaybeSend + MaybeSync
{
    /// Erase the chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn erase(&self) -> Result<(), StorageError>;

    /// Encode the entire chunk, replacing any existing chunk.
    ///
    /// Unlike [`erase`](Self::erase) followed by [`partial_encode`](Self::partial_encode) at offset 0, this leaves no bytes of the existing chunk beyond `bytes`, and does not remove the existing chunk if it fails before writing.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn encode(
        &self,
        bytes: CowBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError>;

    /// Encode the entire chunk from a contiguous or vectored [`WritePayload`], replacing any
    /// existing chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    async fn encode_payload(
        &self,
        payload: WritePayload<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError> {
        self.encode(payload.into_contiguous(), options, resources)
            .await
    }

    /// Partially encode a chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or the byte range is invalid.
    async fn partial_encode(
        &self,
        offset: u64,
        bytes: CowBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError> {
        self.partial_encode_many(Box::new([(offset, bytes)].into_iter()), options, resources)
            .await
    }

    /// Partially encode a chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or a byte range is invalid.
    async fn partial_encode_many<'a>(
        &'a self,
        offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError>;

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
        decoded_regions: ByteRangeIterator<'a>,
        _parallel: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        Ok(Some(
            extract_byte_ranges(self, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    async fn partial_decode_many_with_meta<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'a>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by in-memory buffers".to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)
            .await?
            .map(|slices| {
                (
                    slices,
                    PartialReadMeta::default().with_total_size(Some(self.as_ref().len() as u64)),
                )
            }))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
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
        decoded_regions: ByteRangeIterator<'a>,
        _parallel: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        Ok(Some(
            extract_byte_ranges(self, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    async fn partial_decode_many_with_meta<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'a>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by in-memory buffers".to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)
            .await?
            .map(|slices| {
                (
                    slices,
                    PartialReadMeta::default().with_total_size(Some(self.len() as u64)),
                )
            }))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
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
        decoded_regions: ByteRangeIterator<'a>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        let bytes = self.0.get_partial_many(&self.1, decoded_regions).await?;
        Ok(if let Some(mut bytes) = bytes {
            use futures::StreamExt;
            let mut outputs = Vec::with_capacity(bytes.size_hint().0);
            while let Some(bytes) = bytes.next().await {
                outputs.push(CowBytes::from(bytes?));
            }
            Some(outputs)
        } else {
            None
        })
    }

    async fn partial_decode_many_with_meta<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        _options: &CodecOptions,
        _resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'a>>, PartialReadMeta)>, StorageError> {
        let result = self
            .0
            .get_partial_many_with_meta(&self.1, decoded_regions, read_options)
            .await?;
        if let Some((mut bytes, meta)) = result {
            use futures::StreamExt;
            let mut outputs = Vec::with_capacity(bytes.size_hint().0);
            while let Some(bytes) = bytes.next().await {
                outputs.push(CowBytes::from(bytes?));
            }
            Ok(Some((outputs, meta)))
        } else if read_options.if_match.is_some() {
            Err(StorageError::PreconditionFailed(self.1.clone()))
        } else {
            Ok(None)
        }
    }

    fn supports_partial_decode(&self) -> bool {
        self.0.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.0.read_hints()
    }
}

#[maybe_send_sync::async_trait]
impl<TStorage: AsyncReadableWritableStorageTraits + 'static> AsyncBytesPartialEncoderTraits
    for (TStorage, StoreKey)
{
    async fn erase(&self) -> Result<(), StorageError> {
        self.0.erase(&self.1).await
    }

    async fn encode(
        &self,
        bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        self.0.set(&self.1, bytes).await
    }

    async fn encode_payload(
        &self,
        payload: WritePayload<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        self.0.set_payload(&self.1, payload).await
    }

    async fn partial_encode_many<'a>(
        &'a self,
        offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        let offset_values = offset_values
            .into_iter()
            .map(|(offset, bytes)| (offset, bytes.into_static()));
        self.0
            .set_partial_many(&self.1, Box::new(offset_values))
            .await
    }

    fn supports_partial_encode(&self) -> bool {
        self.0.supports_set_partial()
    }
}
