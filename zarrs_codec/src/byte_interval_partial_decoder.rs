use std::sync::Arc;

use zarrs_byte_range::{ByteLength, ByteOffset, ByteRange, InvalidByteRangeError};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRangeIterator;

use ambisync::ambisync;

use crate::{CodecError, CodecOptions, CowBytes, Resources, map_byte_ranges};

#[ambisync]
use crate::AsyncBytesPartialDecoderTraits;

/// Map a byte range within the interval `byte_offset..byte_offset + byte_length` to a byte range of the whole input.
///
/// Returns an [`InvalidByteRangeError`] if the byte range is not within the interval, or the interval end overflows.
fn interval_byte_range(
    byte_range: ByteRange,
    byte_offset: ByteOffset,
    byte_length: ByteLength,
) -> Result<ByteRange, InvalidByteRangeError> {
    byte_offset
        .checked_add(byte_length)
        .and_then(|_| byte_range.checked_range(byte_length))
        .map(|range| ByteRange::FromStart(byte_offset + range.start, Some(range.end - range.start)))
        .ok_or_else(|| InvalidByteRangeError::new(byte_range, byte_length))
}

/// A partial decoder for a byte interval of a [`SyncBytesPartialDecoderTraits`] or
/// `AsyncBytesPartialDecoderTraits` partial decoder.
///
/// Modifies byte range requests to a specific byte interval in an inner bytes partial decoder.
/// Requests outside of the interval return a [`CodecError::InvalidByteRangeError`].
pub struct ByteIntervalPartialDecoder<T: ?Sized> {
    input_handle: Arc<T>,
    byte_offset: ByteOffset,
    byte_length: ByteLength,
}

impl<T: ?Sized> ByteIntervalPartialDecoder<T> {
    /// Create a new byte interval partial decoder.
    pub fn new(input_handle: Arc<T>, byte_offset: ByteOffset, byte_length: ByteLength) -> Self {
        Self {
            input_handle,
            byte_offset,
            byte_length,
        }
    }
}

#[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncBytesPartialDecoderTraits
    for ByteIntervalPartialDecoder<T>
{
    async fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
    }

    async fn partial_decode<'a>(
        &'a self,
        byte_range: ByteRange,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        let byte_range = interval_byte_range(byte_range, self.byte_offset, self.byte_length)?;
        self.input_handle
            .partial_decode(byte_range, options, resources)
            .await
    }

    async fn partial_decode_many<'a>(
        &'a self,
        byte_ranges: ByteRangeIterator<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        let byte_ranges = map_byte_ranges(byte_ranges, |byte_range| {
            interval_byte_range(byte_range, self.byte_offset, self.byte_length)
        })?;
        self.input_handle
            .partial_decode_many(byte_ranges, options, resources)
            .await
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[ambisync]
    async fn async_decode(byte_range: ByteRange) -> Vec<u8> {
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> =
            Arc::new((0..10u8).collect::<Vec<u8>>());
        let decoder = ByteIntervalPartialDecoder::new(input, 2, 5);
        decoder
            .partial_decode(byte_range, &CodecOptions::default(), &Resources::default())
            .await
            .unwrap()
            .unwrap()
            .to_vec()
    }

    #[ambisync::test]
    async fn async_byte_interval_partial_decoder() {
        assert_eq!(
            async_decode(ByteRange::FromStart(0, None)).await,
            vec![2, 3, 4, 5, 6]
        );
        assert_eq!(
            async_decode(ByteRange::FromStart(1, None)).await,
            vec![3, 4, 5, 6]
        );
        assert_eq!(
            async_decode(ByteRange::FromStart(1, Some(2))).await,
            vec![3, 4]
        );
        assert_eq!(async_decode(ByteRange::Suffix(2)).await, vec![5, 6]);
        assert_eq!(
            async_decode(ByteRange::FromStart(5, None)).await,
            Vec::<u8>::new()
        );
    }

    #[test]
    fn byte_interval_partial_decoder_out_of_bounds() {
        let input: Arc<dyn SyncBytesPartialDecoderTraits> =
            Arc::new((0..10u8).collect::<Vec<u8>>());
        let options = CodecOptions::default();
        let decoder = ByteIntervalPartialDecoder::new(input.clone(), 2, 5);
        for byte_range in [
            ByteRange::FromStart(6, None),
            ByteRange::FromStart(4, Some(2)),
            ByteRange::FromStart(u64::MAX, Some(1)),
            ByteRange::Suffix(6),
        ] {
            assert!(matches!(
                decoder.partial_decode(byte_range, &options, &Resources::default()),
                Err(CodecError::InvalidByteRangeError(_))
            ));
        }

        // The interval end overflows
        let decoder = ByteIntervalPartialDecoder::new(input, u64::MAX - 1, 2);
        for byte_range in [
            ByteRange::FromStart(0, Some(1)),
            ByteRange::FromStart(1, None),
            ByteRange::Suffix(1),
        ] {
            assert!(matches!(
                decoder.partial_decode(byte_range, &options, &Resources::default()),
                Err(CodecError::InvalidByteRangeError(_))
            ));
        }
    }

    /// An input that records the byte ranges it reads and their `size_hint`.
    struct RecordingInput {
        data: Vec<u8>,
        byte_ranges: std::sync::Mutex<Vec<ByteRange>>,
        last_size_hint: std::sync::Mutex<Option<(usize, Option<usize>)>>,
    }

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncBytesPartialDecoderTraits for RecordingInput {
        async fn exists(&self) -> Result<bool, StorageError> {
            Ok(true)
        }

        fn size_held(&self) -> usize {
            0
        }

        async fn partial_decode_many<'a>(
            &'a self,
            byte_ranges: ByteRangeIterator<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
            *self.last_size_hint.lock().unwrap() = Some(byte_ranges.size_hint());
            let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
            self.byte_ranges.lock().unwrap().extend(&byte_ranges);
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &self.data,
                Box::new(byte_ranges.into_iter()),
                options,
                resources,
            )
            .await
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    /// An input with no value, which returns before reading any byte ranges.
    struct MissingInput;

    #[ambisync(async(flavor = async_trait(path = maybe_send_sync::async_trait)))]
    impl AsyncBytesPartialDecoderTraits for MissingInput {
        async fn exists(&self) -> Result<bool, StorageError> {
            Ok(false)
        }

        fn size_held(&self) -> usize {
            0
        }

        async fn partial_decode_many<'a>(
            &'a self,
            _byte_ranges: ByteRangeIterator<'_>,
            _options: &CodecOptions,
            _resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
            Ok(None)
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    #[ambisync::test]
    async fn async_byte_interval_partial_decoder_invalid_missing_input() {
        let decoder = ByteIntervalPartialDecoder::new(Arc::new(MissingInput), 2, 5);
        for n in [1, 8] {
            let byte_ranges = vec![ByteRange::FromStart(6, None); n];
            assert!(matches!(
                AsyncBytesPartialDecoderTraits::partial_decode_many(
                    &decoder,
                    Box::new(byte_ranges.into_iter()),
                    &CodecOptions::default(),
                    &Resources::default()
                )
                .await,
                Err(CodecError::InvalidByteRangeError(_))
            ));
        }
    }

    #[ambisync::test]
    async fn async_byte_interval_partial_decoder_invalid_after_valid() {
        let input = Arc::new(RecordingInput {
            data: (0..10u8).collect(),
            byte_ranges: std::sync::Mutex::new(Vec::new()),
            last_size_hint: std::sync::Mutex::new(None),
        });
        let decoder = ByteIntervalPartialDecoder::new(input.clone(), 2, 5);
        let byte_ranges = [
            ByteRange::FromStart(0, Some(1)),
            ByteRange::Suffix(2),
            ByteRange::FromStart(6, None),
            ByteRange::FromStart(1, Some(1)),
        ];
        assert!(matches!(
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &decoder,
                Box::new(byte_ranges.into_iter()),
                &CodecOptions::default(),
                &Resources::default()
            )
            .await,
            Err(CodecError::InvalidByteRangeError(_))
        ));
        assert!(input.byte_ranges.lock().unwrap().is_empty());
    }

    #[ambisync::test]
    async fn async_byte_interval_partial_decoder_exact_size_hint() {
        let input = Arc::new(RecordingInput {
            data: (0..10u8).collect(),
            byte_ranges: std::sync::Mutex::new(Vec::new()),
            last_size_hint: std::sync::Mutex::new(None),
        });
        let decoder = ByteIntervalPartialDecoder::new(input.clone(), 2, 5);
        let byte_ranges = [ByteRange::FromStart(0, Some(1)); 8];
        let decoded = AsyncBytesPartialDecoderTraits::partial_decode_many(
            &decoder,
            Box::new(byte_ranges.into_iter()),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(decoded.len(), 8);
        assert_eq!(*input.last_size_hint.lock().unwrap(), Some((8, Some(8))));

        let decoded = AsyncBytesPartialDecoderTraits::partial_decode_many(
            &decoder,
            Box::new(byte_ranges.into_iter().take(3)),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(*input.last_size_hint.lock().unwrap(), Some((3, Some(3))));

        input.byte_ranges.lock().unwrap().clear();
        let mut invalid_ranges = [ByteRange::FromStart(0, Some(1)); 8];
        invalid_ranges[6] = ByteRange::FromStart(6, None);
        assert!(matches!(
            AsyncBytesPartialDecoderTraits::partial_decode_many(
                &decoder,
                Box::new(invalid_ranges.into_iter()),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await,
            Err(CodecError::InvalidByteRangeError(_))
        ));
        assert!(input.byte_ranges.lock().unwrap().is_empty());
    }
}
