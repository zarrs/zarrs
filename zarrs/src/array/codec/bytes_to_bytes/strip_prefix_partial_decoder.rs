use std::sync::Arc;

use bytes::Buf;

use ambisync::ambisync;

use crate::array::CowBytes;
#[ambisync]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{CodecError, CodecOptions, Resources, map_byte_ranges};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};

/// Partial decoder for stripping a prefix (e.g. checksum).
pub(crate) struct StripPrefixPartialDecoder<T: ?Sized> {
    input_handle: Arc<T>,
    prefix_size: usize,
}

impl<T: ?Sized> StripPrefixPartialDecoder<T> {
    /// Create a new "strip prefix" partial decoder.
    pub(crate) fn new(input_handle: Arc<T>, prefix_size: usize) -> Self {
        Self {
            input_handle,
            prefix_size,
        }
    }

    /// Map a decoded byte range to the encoded bytes, offsetting start ranges past the prefix and extending suffix ranges so they cannot read into the prefix.
    fn encoded_region(&self, decoded_region: ByteRange) -> Result<ByteRange, CodecError> {
        let prefix = self.prefix_size as u64;
        match decoded_region {
            ByteRange::FromStart(offset, length) => offset
                .checked_add(prefix)
                .filter(|&offset| length.is_none_or(|length| offset.checked_add(length).is_some()))
                .map(|offset| ByteRange::FromStart(offset, length))
                .ok_or_else(|| {
                    CodecError::Other(format!(
                        "byte range {decoded_region} overflows past the prefix"
                    ))
                }),
            ByteRange::Suffix(length) => length
                .checked_add(prefix)
                .map(ByteRange::Suffix)
                .ok_or_else(|| {
                    CodecError::Other(format!(
                        "byte range {decoded_region} overflows past the prefix"
                    ))
                }),
        }
    }

    /// Strip the leading prefix bytes in place from the encoded bytes of a decoded suffix of `length` bytes.
    ///
    /// The bytes must be exactly `length` bytes after the prefix.
    /// An input that clamps an out-of-bounds range (e.g. an HTTP store) returns fewer bytes, and stripping those would drop decoded bytes.
    fn strip_prefix(&self, bytes: &mut CowBytes<'_>, length: u64) -> Result<(), CodecError> {
        if bytes
            .len()
            .checked_sub(self.prefix_size)
            .map(|len| len as u64)
            != Some(length)
        {
            return Err(CodecError::Other(format!(
                "expected {length} bytes after the {} byte prefix, got {} encoded bytes",
                self.prefix_size,
                bytes.len()
            )));
        }
        // The bytes are at least `prefix_size` long, so `advance` cannot panic.
        bytes.advance(self.prefix_size);
        Ok(())
    }

    /// Strip the leading prefix bytes in place for every `(index, length)` of a decoded suffix range.
    fn strip_suffix_prefixes<'a>(
        &self,
        mut results: Vec<CowBytes<'a>>,
        suffixes: &[(usize, u64)],
    ) -> Result<Vec<CowBytes<'a>>, CodecError> {
        let results_len = results.len();
        for &(index, length) in suffixes {
            let slot = results.get_mut(index).ok_or_else(|| {
                CodecError::Other(format!(
                    "expected byte range index {index} from the input, got {results_len} ranges",
                ))
            })?;
            self.strip_prefix(slot, length)?;
        }
        Ok(results)
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncBytesPartialDecoderTraits
    for StripPrefixPartialDecoder<T>
{
    async fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        decoded_region: ByteRange,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        let encoded_region = self.encoded_region(decoded_region)?;
        let Some(mut bytes) = self
            .input_handle
            .partial_decode(encoded_region, options, resources)
            .await?
        else {
            return Ok(None);
        };
        if let ByteRange::Suffix(length) = decoded_region {
            self.strip_prefix(&mut bytes, length)?;
        }
        Ok(Some(bytes))
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        let mut suffixes = Vec::new();
        let mut index = 0usize;
        let encoded_regions = map_byte_ranges(decoded_regions, |region| {
            if let ByteRange::Suffix(length) = region {
                suffixes.push((index, length));
            }
            index += 1;
            self.encoded_region(region)
        })?;
        let Some(results) = self
            .input_handle
            .partial_decode_many(encoded_regions, options, resources)
            .await?
        else {
            return Ok(None);
        };
        self.strip_suffix_prefixes(results, &suffixes).map(Some)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENCODED: [u8; 8] = [98, 99, 0, 1, 2, 3, 4, 5];
    const PREFIX_SIZE: usize = 2;

    #[ambisync]
    async fn async_decode(byte_range: ByteRange) -> Vec<u8> {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripPrefixPartialDecoder::new(input, PREFIX_SIZE);
        decoder
            .partial_decode(byte_range, &CodecOptions::default(), &Resources::default())
            .await
            .unwrap()
            .unwrap()
            .to_vec()
    }

    #[ambisync::test]
    async fn async_strip_prefix_partial_decoder() {
        assert_eq!(
            async_decode(ByteRange::FromStart(0, None)).await,
            vec![0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            async_decode(ByteRange::FromStart(2, None)).await,
            vec![2, 3, 4, 5]
        );
        assert_eq!(
            async_decode(ByteRange::FromStart(1, Some(2))).await,
            vec![1, 2]
        );
        assert_eq!(async_decode(ByteRange::Suffix(0)).await, Vec::<u8>::new());
        assert_eq!(async_decode(ByteRange::Suffix(2)).await, vec![4, 5]);
        assert_eq!(
            async_decode(ByteRange::Suffix(6)).await,
            vec![0, 1, 2, 3, 4, 5]
        );

        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripPrefixPartialDecoder::new(input, PREFIX_SIZE);
        let many = decoder
            .partial_decode_many(
                Box::new(
                    [
                        ByteRange::FromStart(1, Some(2)),
                        ByteRange::Suffix(2),
                        ByteRange::FromStart(2, None),
                        ByteRange::Suffix(6),
                        ByteRange::FromStart(0, Some(1)),
                    ]
                    .into_iter(),
                ),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            many.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            vec![
                &[1, 2][..],
                &[4, 5][..],
                &[2, 3, 4, 5][..],
                &[0, 1, 2, 3, 4, 5][..],
                &[0][..],
            ]
        );
    }

    #[test]
    fn strip_prefix_invalid_missing_input() {
        let input = Arc::new(std::sync::Mutex::new(None));
        let decoder = StripPrefixPartialDecoder::new(input, PREFIX_SIZE);
        let ranges = [
            ByteRange::FromStart(0, Some(1)),
            ByteRange::Suffix(u64::MAX),
        ];
        assert!(
            decoder
                .partial_decode_many(
                    Box::new(ranges.into_iter()),
                    &CodecOptions::default(),
                    &Resources::default()
                )
                .is_err()
        );
    }

    #[ambisync::test]
    async fn async_strip_prefix_overflowing_range() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(vec![0u8; 8]);
        let decoder = StripPrefixPartialDecoder::new(input, 4);
        for range in [
            ByteRange::FromStart(u64::MAX, Some(1)),
            ByteRange::FromStart(u64::MAX - 4, Some(1)),
            ByteRange::FromStart(u64::MAX - 4, Some(8)),
            ByteRange::Suffix(u64::MAX),
        ] {
            // The end is checked before the request, rather than relying on the input to reject it
            assert!(decoder.encoded_region(range).is_err(), "{range:?}");
            assert!(
                decoder
                    .partial_decode(range, &CodecOptions::default(), &Resources::default())
                    .await
                    .is_err(),
                "{range:?}"
            );
        }
    }

    #[ambisync::test]
    async fn async_strip_prefix_rejects_prefix_reads_and_truncated_input() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripPrefixPartialDecoder::new(input, PREFIX_SIZE);
        for range in [
            ByteRange::Suffix(7),
            ByteRange::Suffix(8),
            ByteRange::FromStart(6, Some(1)),
            ByteRange::FromStart(7, None),
        ] {
            assert!(
                decoder
                    .partial_decode(range, &CodecOptions::default(), &Resources::default())
                    .await
                    .is_err(),
                "{range:?}"
            );
        }

        let truncated: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(vec![98u8]);
        let truncated_decoder = StripPrefixPartialDecoder::new(truncated, PREFIX_SIZE);
        for range in [
            ByteRange::FromStart(0, Some(0)),
            ByteRange::FromStart(0, Some(1)),
            ByteRange::FromStart(0, None),
            ByteRange::Suffix(0),
            ByteRange::Suffix(1),
        ] {
            assert!(
                truncated_decoder
                    .partial_decode(range, &CodecOptions::default(), &Resources::default())
                    .await
                    .is_err(),
                "{range:?}"
            );
        }
    }

    /// An input that clamps out-of-bounds ranges to the input, as HTTP range requests do.
    struct ClampingInput(Vec<u8>);

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncBytesPartialDecoderTraits for ClampingInput {
        async fn exists(&self) -> Result<bool, StorageError> {
            Ok(true)
        }
        fn size_held(&self) -> usize {
            0
        }
        async fn partial_decode_many<'a>(
            &'a self,
            decoded_regions: ByteRangeIterator<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
            let size = self.0.len() as u64;
            let clamped: Vec<ByteRange> = decoded_regions
                .map(|range| {
                    let (start, end) = match range {
                        ByteRange::FromStart(offset, None) => (offset, size),
                        ByteRange::FromStart(offset, Some(length)) => {
                            (offset, offset.saturating_add(length))
                        }
                        ByteRange::Suffix(length) => (size.saturating_sub(length), size),
                    };
                    let start = start.min(size);
                    ByteRange::FromStart(start, Some(end.min(size) - start))
                })
                .collect();
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &self.0,
                Box::new(clamped.into_iter()),
                options,
                resources,
            )
            .await
        }
        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    /// A clamped out-of-bounds suffix read is an error rather than stripping decoded bytes.
    #[ambisync::test]
    async fn async_strip_prefix_rejects_clamped_input() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> =
            Arc::new(ClampingInput(ENCODED.to_vec()));
        let decoder = StripPrefixPartialDecoder::new(input, PREFIX_SIZE);
        let options = CodecOptions::default();
        let resources = Resources::default();
        assert_eq!(
            decoder
                .partial_decode(ByteRange::Suffix(6), &options, &resources)
                .await
                .unwrap()
                .unwrap()
                .as_ref(),
            &[0, 1, 2, 3, 4, 5]
        );
        assert!(
            decoder
                .partial_decode(ByteRange::Suffix(7), &options, &resources)
                .await
                .is_err()
        );
        assert!(
            decoder
                .partial_decode_many(
                    Box::new([ByteRange::Suffix(2), ByteRange::Suffix(7)].into_iter()),
                    &options,
                    &resources,
                )
                .await
                .is_err()
        );
    }
}
