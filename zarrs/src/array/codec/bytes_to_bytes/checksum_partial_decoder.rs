use std::sync::Arc;

use ambisync::ambisync;

#[ambisync]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{CodecError, CodecOptions, CowBytes, Resources};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRangeIterator;

/// Select the validating or range-only decoder using the options of each read.
pub(super) struct ChecksumPartialDecoder<T: ?Sized> {
    checked: Arc<T>,
    unchecked: Arc<T>,
}

impl<T: ?Sized> ChecksumPartialDecoder<T> {
    pub(super) fn new(checked: Arc<T>, unchecked: Arc<T>) -> Self {
        Self { checked, unchecked }
    }

    fn decoder(&self, options: &CodecOptions) -> &T {
        if options.validate_checksums().validate_partial_read() {
            &self.checked
        } else {
            &self.unchecked
        }
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncBytesPartialDecoderTraits
    for ChecksumPartialDecoder<T>
{
    async fn exists(&self) -> Result<bool, StorageError> {
        self.unchecked.exists().await
    }

    fn size_held(&self) -> usize {
        // Both decoders refer to the same input, without holding decoded bytes.
        self.unchecked.size_held()
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        self.decoder(options)
            .partial_decode_many(decoded_regions, options, resources)
            .await
    }

    fn supports_partial_decode(&self) -> bool {
        // Validation reads the entire encoded chunk.
        false
    }
}
