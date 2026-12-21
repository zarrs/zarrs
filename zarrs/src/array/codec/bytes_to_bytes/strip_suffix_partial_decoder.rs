use std::sync::Arc;

use ambisync::ambisync;

use crate::array::CowBytes;
#[ambisync]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::{CodecError, CodecOptions, Resources, map_byte_ranges};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};

/// Map a byte range of the decoded bytes to a byte range of the encoded bytes including the trailing suffix.
///
/// Extending bounded ranges by `suffix_size` ensures out-of-bounds ranges cannot read into the suffix,
/// so every returned slice has its trailing `suffix_size` bytes stripped.
fn encoded_region(decoded_region: ByteRange, suffix_size: usize) -> Result<ByteRange, CodecError> {
    let suffix = suffix_size as u64;
    match decoded_region {
        ByteRange::FromStart(offset, Some(length)) => length
            .checked_add(suffix)
            .filter(|&encoded_length| offset.checked_add(encoded_length).is_some())
            .map(|encoded_length| ByteRange::FromStart(offset, Some(encoded_length)))
            .ok_or_else(|| {
                CodecError::Other(format!(
                    "byte range {decoded_region} overflows past the suffix"
                ))
            }),
        ByteRange::FromStart(_, None) => Ok(decoded_region),
        ByteRange::Suffix(length) => length
            .checked_add(suffix)
            .map(ByteRange::Suffix)
            .ok_or_else(|| {
                CodecError::Other(format!(
                    "byte range {decoded_region} overflows past the suffix"
                ))
            }),
    }
}

/// The length of the bytes an input returns for an encoded byte range, if bounded.
fn bounded_length(encoded_region: ByteRange) -> Option<u64> {
    match encoded_region {
        ByteRange::FromStart(_, length) => length,
        ByteRange::Suffix(length) => Some(length),
    }
}

/// Partial decoder for stripping a suffix (e.g. checksum).
pub(crate) struct StripSuffixPartialDecoder<T: ?Sized> {
    input_handle: Arc<T>,
    suffix_size: usize,
}

impl<T: ?Sized> StripSuffixPartialDecoder<T> {
    /// Create a new "strip suffix" partial decoder.
    pub(crate) fn new(input_handle: Arc<T>, suffix_size: usize) -> Self {
        Self {
            input_handle,
            suffix_size,
        }
    }

    /// Strip the trailing suffix bytes from an encoded slice in place.
    ///
    /// The bytes of a bounded encoded region must be exactly `encoded_length` long.
    /// An input that clamps an out-of-bounds range (e.g. an HTTP store) returns fewer bytes, and stripping those would drop decoded bytes.
    fn strip_suffix(
        &self,
        bytes: &mut CowBytes<'_>,
        encoded_length: Option<u64>,
    ) -> Result<(), CodecError> {
        if let Some(encoded_length) = encoded_length
            && bytes.len() as u64 != encoded_length
        {
            return Err(CodecError::Other(format!(
                "expected {encoded_length} encoded bytes including the {} byte suffix, got {}",
                self.suffix_size,
                bytes.len()
            )));
        }
        let length = bytes.len().checked_sub(self.suffix_size).ok_or_else(|| {
            CodecError::Other("the encoded bytes are shorter than the suffix".into())
        })?;
        bytes.truncate(length);
        Ok(())
    }

    /// Strip the trailing suffix bytes from every returned slice in place, given the length of each bounded encoded region.
    fn strip_suffixes<'a>(
        &self,
        mut results: Vec<CowBytes<'a>>,
        encoded_lengths: &[Option<u64>],
    ) -> Result<Vec<CowBytes<'a>>, CodecError> {
        if results.len() != encoded_lengths.len() {
            return Err(CodecError::Other(format!(
                "expected {} byte ranges from the input, got {}",
                encoded_lengths.len(),
                results.len()
            )));
        }
        for (bytes, &encoded_length) in results.iter_mut().zip(encoded_lengths) {
            self.strip_suffix(bytes, encoded_length)?;
        }
        Ok(results)
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncBytesPartialDecoderTraits
    for StripSuffixPartialDecoder<T>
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
        let encoded_region = encoded_region(decoded_region, self.suffix_size)?;
        let Some(mut bytes) = self
            .input_handle
            .partial_decode(encoded_region, options, resources)
            .await?
        else {
            return Ok(None);
        };
        self.strip_suffix(&mut bytes, bounded_length(encoded_region))?;
        Ok(Some(bytes))
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: ByteRangeIterator<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        let mut decoded_regions = decoded_regions.peekable();
        if decoded_regions.peek().is_none() {
            return Ok(Some(Vec::new()));
        }
        let mut encoded_lengths = Vec::with_capacity(decoded_regions.size_hint().0);
        let encoded_regions = map_byte_ranges(decoded_regions, |region| {
            let encoded_region = encoded_region(region, self.suffix_size)?;
            encoded_lengths.push(bounded_length(encoded_region));
            Ok::<_, CodecError>(encoded_region)
        })?;
        let Some(results) = self
            .input_handle
            .partial_decode_many(encoded_regions, options, resources)
            .await?
        else {
            return Ok(None);
        };
        self.strip_suffixes(results, &encoded_lengths).map(Some)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENCODED: [u8; 8] = [0, 1, 2, 3, 4, 5, 98, 99];
    const SUFFIX_SIZE: usize = 2;

    #[ambisync]
    async fn async_decode(byte_range: ByteRange) -> Vec<u8> {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        decoder
            .partial_decode(byte_range, &CodecOptions::default(), &Resources::default())
            .await
            .unwrap()
            .unwrap()
            .to_vec()
    }

    #[ambisync::test]
    async fn async_strip_suffix_partial_decoder() {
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
        assert_eq!(async_decode(ByteRange::Suffix(2)).await, vec![4, 5]);
        assert_eq!(
            async_decode(ByteRange::Suffix(6)).await,
            vec![0, 1, 2, 3, 4, 5]
        );
    }

    #[ambisync::test]
    async fn async_strip_suffix_overflowing_range() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        for range in [
            ByteRange::Suffix(u64::MAX),
            ByteRange::FromStart(u64::MAX, Some(1)),
            ByteRange::FromStart(1, Some(u64::MAX)),
        ] {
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
    async fn async_strip_suffix_rejects_suffix_reads_and_truncated_input() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        assert_eq!(
            async_decode(ByteRange::FromStart(6, Some(0))).await,
            Vec::<u8>::new()
        );
        for range in [
            ByteRange::FromStart(5, Some(2)),
            ByteRange::FromStart(6, Some(2)),
            ByteRange::FromStart(7, Some(0)),
            ByteRange::FromStart(7, None),
            ByteRange::Suffix(7),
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
        let truncated_decoder = StripSuffixPartialDecoder::new(truncated, SUFFIX_SIZE);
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

    #[test]
    fn strip_suffix_empty_and_missing() {
        let input = Arc::new(std::sync::Mutex::new(None));
        let decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        let options = CodecOptions::default();
        assert_eq!(
            decoder
                .partial_decode_many(
                    Box::new(std::iter::empty()),
                    &options,
                    &Resources::default()
                )
                .unwrap()
                .unwrap()
                .len(),
            0
        );
        let ranges = [ByteRange::FromStart(0, Some(1)), ByteRange::Suffix(2)];
        assert!(
            decoder
                .partial_decode_many(
                    Box::new(ranges.into_iter()),
                    &options,
                    &Resources::default()
                )
                .unwrap()
                .is_none()
        );

        // An invalid range is an error even if the input is missing
        let ranges = [
            ByteRange::FromStart(0, Some(1)),
            ByteRange::Suffix(u64::MAX),
        ];
        assert!(
            decoder
                .partial_decode_many(
                    Box::new(ranges.into_iter()),
                    &options,
                    &Resources::default()
                )
                .is_err()
        );
    }

    /// An input that counts its requests.
    struct CountingInput {
        data: Vec<u8>,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncBytesPartialDecoderTraits for CountingInput {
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
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &self.data,
                decoded_regions,
                options,
                resources,
            )
            .await
        }
        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    const SINGLE_REQUEST_RANGES: [ByteRange; 3] = [
        ByteRange::FromStart(1, Some(2)),
        ByteRange::Suffix(2),
        ByteRange::FromStart(2, None),
    ];
    const SINGLE_REQUEST_DECODED: [&[u8]; 3] = [&[1, 2], &[4, 5], &[2, 3, 4, 5]];

    fn counting_input() -> Arc<CountingInput> {
        Arc::new(CountingInput {
            data: ENCODED.to_vec(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Every region is read with one request, so a store can coalesce them.
    #[ambisync::test]
    async fn async_strip_suffix_single_request() {
        let input = counting_input();
        let decoder = StripSuffixPartialDecoder::new(input.clone(), SUFFIX_SIZE);
        let decoded = AsyncBytesPartialDecoderTraits::partial_decode_many(
            &decoder,
            Box::new(SINGLE_REQUEST_RANGES.into_iter()),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            decoded.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            SINGLE_REQUEST_DECODED
        );
        assert_eq!(input.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// An invalid region is returned before any request.
    #[ambisync::test]
    async fn async_strip_suffix_invalid_before_request() {
        let input = counting_input();
        let decoder = StripSuffixPartialDecoder::new(input.clone(), SUFFIX_SIZE);
        let ranges = [
            ByteRange::FromStart(1, Some(2)),
            ByteRange::Suffix(u64::MAX),
        ];
        assert!(
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &decoder,
                Box::new(ranges.into_iter()),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .is_err()
        );
        assert_eq!(input.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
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

    /// A clamped out-of-bounds read is an error rather than stripping decoded bytes.
    #[ambisync::test]
    async fn async_strip_suffix_rejects_clamped_input() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> =
            Arc::new(ClampingInput(ENCODED.to_vec()));
        let decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        let options = CodecOptions::default();
        let resources = Resources::default();
        let decoded = decoder
            .partial_decode_many(
                Box::new(SINGLE_REQUEST_RANGES.into_iter()),
                &options,
                &resources,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            decoded.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            SINGLE_REQUEST_DECODED
        );
        for range in [ByteRange::FromStart(5, Some(2)), ByteRange::Suffix(7)] {
            assert!(
                decoder
                    .partial_decode(range, &options, &resources)
                    .await
                    .is_err(),
                "{range:?}"
            );
            assert!(
                decoder
                    .partial_decode_many(
                        Box::new([ByteRange::FromStart(1, Some(2)), range].into_iter()),
                        &options,
                        &resources,
                    )
                    .await
                    .is_err(),
                "{range:?}"
            );
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn zero_concurrency_strip_suffix_partial_decoder() {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = Arc::new(ENCODED.to_vec());
        let partial_decoder = StripSuffixPartialDecoder::new(input, SUFFIX_SIZE);
        let options = CodecOptions::default();
        let resources = Resources::default().with_compute_target(0);
        let ranges = [
            ByteRange::Suffix(2),
            ByteRange::FromStart(2, None),
            ByteRange::FromStart(1, Some(2)),
        ];
        let decoded = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            partial_decoder.partial_decode_many(Box::new(ranges.into_iter()), &options, &resources),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(
            decoded
                .iter()
                .map(std::convert::AsRef::as_ref)
                .collect::<Vec<_>>(),
            vec![&[4, 5][..], &[2, 3, 4, 5][..], &[1, 2][..]]
        );
    }
}
