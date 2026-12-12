use std::sync::Arc;

#[cfg(feature = "async")]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{
    BytesRepresentation, CodecError, CodecOptions, CowBytes, Resources,
    SyncBytesPartialDecoderTraits,
};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};

/// Select the validating or range-only decoder using the options of each read.
pub(super) struct ChecksumPartialDecoder<T: ?Sized> {
    checked: Arc<T>,
    unchecked: Arc<T>,
    /// The size of the decoded bytes, if it is fixed.
    decoded_size: Option<u64>,
}

impl<T: ?Sized> ChecksumPartialDecoder<T> {
    pub(super) fn new(
        checked: Arc<T>,
        unchecked: Arc<T>,
        decoded_representation: &BytesRepresentation,
    ) -> Self {
        let decoded_size = match decoded_representation {
            BytesRepresentation::FixedSize(size) => Some(*size),
            BytesRepresentation::BoundedSize(_) | BytesRepresentation::UnboundedSize => None,
        };
        Self {
            checked,
            unchecked,
            decoded_size,
        }
    }

    /// Return whether `region` covers all of the decoded bytes.
    fn is_whole_chunk(&self, region: &ByteRange) -> bool {
        match (region, self.decoded_size) {
            (ByteRange::FromStart(0, None), _) => true,
            (ByteRange::FromStart(0, Some(length)) | ByteRange::Suffix(length), Some(size)) => {
                *length == size
            }
            _ => false,
        }
    }

    /// Select the decoder for `decoded_regions`, returning them unconsumed.
    ///
    /// A region covering all of the decoded bytes is a whole-chunk decode.
    /// This includes a cache that another codec forces, and a read of a whole subchunk of a shard.
    fn decoder<'a>(
        &self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
    ) -> (&T, ByteRangeIterator<'a>) {
        let validate = options.validate_checksums();
        if validate.validate_partial_read() {
            (&self.checked, decoded_regions)
        } else if validate.validate_whole_chunk() {
            let decoded_regions: Vec<ByteRange> = decoded_regions.collect();
            let whole_chunk = decoded_regions
                .iter()
                .any(|region| self.is_whole_chunk(region));
            let decoder = if whole_chunk {
                &self.checked
            } else {
                &self.unchecked
            };
            (decoder, Box::new(decoded_regions.into_iter()))
        } else {
            (&self.unchecked, decoded_regions)
        }
    }
}

impl<T: SyncBytesPartialDecoderTraits + ?Sized + 'static> SyncBytesPartialDecoderTraits
    for ChecksumPartialDecoder<T>
{
    fn exists(&self) -> Result<bool, StorageError> {
        self.unchecked.exists()
    }

    fn size_held(&self) -> usize {
        // Both decoders refer to the same input, without holding decoded bytes.
        self.unchecked.size_held()
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        let (decoder, decoded_regions) = self.decoder(decoded_regions, options);
        decoder.partial_decode_many(decoded_regions, options, resources)
    }

    fn supports_partial_decode(&self) -> bool {
        // Validation reads the entire encoded chunk.
        false
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncBytesPartialDecoderTraits
    for ChecksumPartialDecoder<T>
{
    async fn exists(&self) -> Result<bool, StorageError> {
        self.unchecked.exists().await
    }

    fn size_held(&self) -> usize {
        self.unchecked.size_held()
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        let (decoder, decoded_regions) = self.decoder(decoded_regions, options);
        decoder
            .partial_decode_many(decoded_regions, options, resources)
            .await
    }

    fn supports_partial_decode(&self) -> bool {
        false
    }
}
