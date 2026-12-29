//! A cache for partial decoders.

#[cfg(feature = "async")]
use crate::AsyncBytesPartialDecoderTraits;
use crate::{CodecError, CodecOptions, CowBytes, Resources, SyncBytesPartialDecoderTraits};
use zarrs_byte_range::{ByteRange, InvalidByteRangeError};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRangeIterator;

/// A cache for a [`SyncBytesPartialDecoderTraits`] partial decoder.
pub(crate) struct BytesPartialDecoderCache {
    cache: Option<CowBytes<'static>>,
}

impl BytesPartialDecoderCache {
    /// Create a new partial decoder cache.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if caching fails.
    pub(crate) fn new(
        input_handle: &dyn SyncBytesPartialDecoderTraits,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecError> {
        let cache = input_handle
            .partial_decode(ByteRange::FromStart(0, None), options, resources)?
            .map(CowBytes::into_static);
        Ok(Self { cache })
    }

    #[cfg(feature = "async")]
    /// Create a new asynchronous partial decoder cache.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if caching fails.
    pub(crate) async fn async_new(
        input_handle: &dyn AsyncBytesPartialDecoderTraits,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<BytesPartialDecoderCache, CodecError> {
        let cache = input_handle
            .partial_decode(ByteRange::FromStart(0, None), options, resources)
            .await?
            .map(CowBytes::into_static);
        Ok(Self { cache })
    }
}

impl SyncBytesPartialDecoderTraits for BytesPartialDecoderCache {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(self.cache.is_some())
    }

    fn size_held(&self) -> usize {
        self.cache.as_ref().map_or(0, CowBytes::len)
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        let Some(bytes) = &self.cache else {
            return Ok(None);
        };
        let regions = decoded_regions
            .map(|region| {
                let range = region
                    .checked_range_usize(bytes.len())
                    .ok_or_else(|| InvalidByteRangeError::new(region, bytes.len() as u64))?;
                Ok(bytes.slice(range))
            })
            .collect::<Result<Vec<_>, CodecError>>()?;
        Ok(Some(regions))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for BytesPartialDecoderCache {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(self.cache.is_some())
    }

    fn size_held(&self) -> usize {
        self.cache.as_ref().map_or(0, CowBytes::len)
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        SyncBytesPartialDecoderTraits::partial_decode_many(
            self,
            decoded_regions,
            options,
            resources,
        )
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}
