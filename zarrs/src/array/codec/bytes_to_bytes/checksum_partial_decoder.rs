use std::sync::Arc;

use ambisync::ambisync;

#[ambisync]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{
    ByteIntervalPartialDecoder, BytesRepresentation, BytesToBytesCodecTraits, CodecError,
    CodecOptions, CodecPartialDefault, CowBytes, PartialDecoderCapability, Resources,
};

use super::strip_prefix_partial_decoder::StripPrefixPartialDecoder;
use super::strip_suffix_partial_decoder::StripSuffixPartialDecoder;
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};

/// Return the partial decoder capability of a checksum codec.
///
/// An unvalidated partial read strips the checksum, reading only the requested bytes.
pub(super) fn checksum_partial_decoder_capability(
    options: &CodecOptions,
) -> PartialDecoderCapability {
    let partial = !options.validate_checksums().validate_partial_read();
    PartialDecoderCapability {
        partial_read: partial,
        partial_decode: partial,
    }
}

/// The location of the checksum in the encoded bytes.
#[derive(Clone, Copy, Debug)]
pub(super) enum ChecksumLocation {
    /// The checksum precedes the decoded bytes.
    #[cfg_attr(
        not(any(feature = "adler32", feature = "crc32c")),
        expect(
            dead_code,
            reason = "only adler32 and crc32c checksums can precede the decoded bytes"
        )
    )]
    Start,
    /// The checksum follows the decoded bytes.
    End,
}

/// Return the size of the decoded bytes, if it is fixed.
fn decoded_size(decoded_representation: &BytesRepresentation) -> Option<u64> {
    match decoded_representation {
        BytesRepresentation::FixedSize(size) => Some(*size),
        BytesRepresentation::BoundedSize(_) | BytesRepresentation::UnboundedSize => None,
    }
}

/// Create the partial decoder of a checksum `codec`.
///
/// Reads that the options of each read require to be validated decode the whole chunk with `codec`.
/// Other reads strip the checksum, reading only the requested bytes.
#[ambisync]
pub(super) fn async_checksum_partial_decoder(
    codec: Arc<dyn BytesToBytesCodecTraits>,
    input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
    decoded_representation: &BytesRepresentation,
    location: ChecksumLocation,
    checksum_size: usize,
) -> Arc<dyn AsyncBytesPartialDecoderTraits> {
    let checked: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(
        CodecPartialDefault::new_bytes(input_handle.clone(), *decoded_representation, codec),
    );
    let decoded_size = decoded_size(decoded_representation);
    let unchecked: Arc<dyn AsyncBytesPartialDecoderTraits> = match (location, decoded_size) {
        (ChecksumLocation::Start, Some(size)) => Arc::new(ByteIntervalPartialDecoder::new(
            input_handle,
            checksum_size as u64,
            size,
        )),
        (ChecksumLocation::End, Some(size)) => {
            Arc::new(ByteIntervalPartialDecoder::new(input_handle, 0, size))
        }
        (ChecksumLocation::Start, None) => {
            Arc::new(StripPrefixPartialDecoder::new(input_handle, checksum_size))
        }
        (ChecksumLocation::End, None) => {
            Arc::new(StripSuffixPartialDecoder::new(input_handle, checksum_size))
        }
    };
    Arc::new(ChecksumPartialDecoder::new(checked, unchecked))
}

/// Select the validating or range-only decoder using the options of each read.
struct ChecksumPartialDecoder<T: ?Sized> {
    checked: Arc<T>,
    unchecked: Arc<T>,
}

impl<T: ?Sized> ChecksumPartialDecoder<T> {
    fn new(checked: Arc<T>, unchecked: Arc<T>) -> Self {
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

    async fn partial_decode<'a>(
        &'a self,
        decoded_region: ByteRange,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        self.decoder(options)
            .partial_decode(decoded_region, options, resources)
            .await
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
