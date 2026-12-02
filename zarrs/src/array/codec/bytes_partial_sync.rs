use std::any::Any;
use std::sync::Mutex;

use zarrs_plugin::{MaybeSend, MaybeSync};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator, extract_byte_ranges};
use zarrs_storage::{
    OffsetBytesIterator, PartialReadMeta, PartialReadOptions, ReadHints, StorageError, StoreKey,
    SyncReadableStorageTraits, SyncReadableWritableStorageTraits, WritePayload,
};

use crate::array::Resources;
use zarrs_codec::{CodecOptions, CowBytes};

/// Partial bytes decoder traits.
pub trait SyncBytesPartialDecoderTraits: Any + MaybeSend + MaybeSync {
    /// Returns whether the chunk exists.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    fn exists(&self) -> Result<bool, StorageError>;

    /// Returns the total size in bytes of the chunk, or [`None`] if it does not exist.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or size queries are unsupported.
    fn size(&self) -> Result<Option<u64>, StorageError> {
        if self.exists()? {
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
    fn partial_decode(
        &self,
        decoded_region: ByteRange,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'_>>, StorageError> {
        Ok(self
            .partial_decode_many(Box::new([decoded_region].into_iter()), options, resources)?
            .map(|mut v| v.pop().expect("single byte range")))
    }

    /// Partially decode byte ranges.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails or a byte range is invalid.
    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError>;

    /// Partially decode byte ranges and return any zero-extra-I/O metadata (such as total size or
    /// object version) supplied by the underlying store.
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails, a byte range is invalid, or
    /// conditional options are unsupported or fail.
    fn partial_decode_many_with_meta(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by this bytes partial decoder"
                    .to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)?
            .map(|slices| (slices, PartialReadMeta::default())))
    }

    /// Decode all bytes.
    ///
    /// Returns [`None`] if partial decoding of the input handle returns [`None`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if a storage operation fails.
    fn decode(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'_>>, StorageError> {
        self.partial_decode(ByteRange::FromStart(0, None), options, resources)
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

/// Partial bytes encoder traits.
pub trait SyncBytesPartialEncoderTraits:
    SyncBytesPartialDecoderTraits + Any + MaybeSend + MaybeSync
{
    /// Erase the chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    fn erase(&self) -> Result<(), StorageError>;

    /// Encode the entire chunk, replacing any existing chunk.
    ///
    /// Unlike [`erase`](Self::erase) followed by [`partial_encode`](Self::partial_encode) at offset 0, this leaves no bytes of the existing chunk beyond `bytes`, and does not remove the existing chunk if it fails before writing.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error.
    fn encode(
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
    fn encode_payload(
        &self,
        payload: WritePayload<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError> {
        self.encode(payload.into_contiguous(), options, resources)
    }

    /// Partially encode a chunk.
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or the byte range is invalid.
    fn partial_encode(
        &self,
        offset: u64,
        bytes: CowBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError> {
        self.partial_encode_many(Box::new([(offset, bytes)].into_iter()), options, resources)
    }

    /// Partially encode a chunk from an [`OffsetBytesIterator`].
    ///
    /// # Errors
    /// Returns [`StorageError`] if there is an underlying store error or a byte range is invalid.
    fn partial_encode_many(
        &self,
        offset_values: OffsetBytesIterator<CowBytes<'_>>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), StorageError>;

    /// Returns whether this encoder supports partial encoding.
    ///
    /// If this returns `true`, the encoder can efficiently handle partial encoding operations.
    /// If this returns `false`, partial encoding will fall back to a full decode and encode operation.
    fn supports_partial_encode(&self) -> bool;
}

impl SyncBytesPartialDecoderTraits for CowBytes<'static> {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(Some(self.as_ref().len() as u64))
    }

    fn size_held(&self) -> usize {
        self.as_ref().len()
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _parallel: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        Ok(Some(
            extract_byte_ranges(self, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    fn partial_decode_many_with_meta(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by in-memory buffers".to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)?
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

impl SyncBytesPartialDecoderTraits for Vec<u8> {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(Some(self.len() as u64))
    }

    fn size_held(&self) -> usize {
        self.len()
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _parallel: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        Ok(Some(
            extract_byte_ranges(self, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect(),
        ))
    }

    fn partial_decode_many_with_meta(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by in-memory buffers".to_string(),
            ));
        }
        Ok(self
            .partial_decode_many(decoded_regions, options, resources)?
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

impl SyncBytesPartialDecoderTraits for Mutex<Option<Vec<u8>>> {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(self.lock().unwrap().is_some())
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(self.lock().unwrap().as_ref().map(|v| v.len() as u64))
    }

    fn size_held(&self) -> usize {
        self.lock().unwrap().as_ref().map_or(0, Vec::len)
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        if let Some(input) = self.lock().unwrap().as_ref() {
            Ok(Some(
                extract_byte_ranges(input, decoded_regions)?
                    .into_iter()
                    .map(CowBytes::from)
                    .collect(),
            ))
        } else {
            Ok(None)
        }
    }

    fn partial_decode_many_with_meta(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
        if read_options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads are not supported by in-memory buffers".to_string(),
            ));
        }
        if let Some(input) = self.lock().unwrap().as_ref() {
            let slices = extract_byte_ranges(input, decoded_regions)?
                .into_iter()
                .map(CowBytes::from)
                .collect();
            let meta = PartialReadMeta::default().with_total_size(Some(input.len() as u64));
            Ok(Some((slices, meta)))
        } else {
            Ok(None)
        }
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

impl SyncBytesPartialEncoderTraits for Mutex<Option<Vec<u8>>> {
    fn erase(&self) -> Result<(), StorageError> {
        *self.lock().unwrap() = None;
        Ok(())
    }

    fn encode(
        &self,
        bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        *self.lock().unwrap() = Some(bytes.into_vec());
        Ok(())
    }

    fn encode_payload(
        &self,
        payload: WritePayload<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        let vec = match payload {
            WritePayload::Single(bytes) => bytes.into_vec(),
            WritePayload::Vectored(parts) => {
                let total = parts
                    .iter()
                    .map(CowBytes::len)
                    .fold(0usize, usize::saturating_add);
                let mut out = Vec::with_capacity(total);
                for part in parts {
                    out.extend_from_slice(&part);
                }
                out
            }
        };
        *self.lock().unwrap() = Some(vec);
        Ok(())
    }

    fn partial_encode_many(
        &self,
        offset_values: OffsetBytesIterator<CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        let mut v = self.lock().unwrap();
        let mut output = v.as_ref().cloned().unwrap_or_default();

        for (offset, value) in offset_values {
            let offset = usize::try_from(offset)
                .map_err(|_| StorageError::Other("partial encode offset overflows usize".into()))?;
            let end = offset
                .checked_add(value.len())
                .ok_or_else(|| StorageError::Other("partial encode end overflows usize".into()))?;
            if output.len() < end {
                output.resize(end, 0);
            }
            output[offset..end].copy_from_slice(&value);
        }
        *v = Some(output);
        Ok(())
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }
}

impl<TStorage: SyncReadableStorageTraits + 'static> SyncBytesPartialDecoderTraits
    for (TStorage, StoreKey)
{
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(self.0.size_key(&self.1)?.is_some())
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        self.0.size_key(&self.1)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        let results = self.0.get_partial_many(&self.1, decoded_regions)?;
        if let Some(results) = results {
            let mut outputs = Vec::with_capacity(results.size_hint().0);
            for bytes in results {
                outputs.push(CowBytes::from(bytes?));
            }
            Ok(Some(outputs))
        } else {
            Ok(None)
        }
    }

    fn partial_decode_many_with_meta(
        &self,
        decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
        read_options: &PartialReadOptions<'_>,
    ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
        let results = self
            .0
            .get_partial_many_with_meta(&self.1, decoded_regions, read_options)?;
        if let Some((results, meta)) = results {
            let mut outputs = Vec::with_capacity(results.size_hint().0);
            for bytes in results {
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

impl<Tstorage: SyncReadableWritableStorageTraits + 'static> SyncBytesPartialEncoderTraits
    for (Tstorage, StoreKey)
{
    fn erase(&self) -> Result<(), StorageError> {
        self.0.erase(&self.1)
    }

    fn encode(
        &self,
        bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        self.0.set(&self.1, bytes)
    }

    fn encode_payload(
        &self,
        payload: WritePayload<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        self.0.set_payload(&self.1, payload)
    }

    fn partial_encode_many(
        &self,
        offset_values: OffsetBytesIterator<CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        let offset_values = offset_values
            .into_iter()
            .map(|(offset, bytes)| (offset, bytes.into_static()));
        self.0.set_partial_many(&self.1, Box::new(offset_values))
    }

    fn supports_partial_encode(&self) -> bool {
        self.0.supports_set_partial()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `encode` replaces a longer existing chunk entirely, leaving none of its bytes.
    #[test]
    fn mutex_option_vec_encode_replaces() {
        let encoder = Mutex::new(Some((0u8..10).collect::<Vec<u8>>()));
        let options = CodecOptions::default();
        encoder
            .encode(CowBytes::from(vec![7, 8]), &options, &Resources::default())
            .unwrap();
        assert_eq!(*encoder.lock().unwrap(), Some(vec![7, 8]));

        // Unlike a partial encode at offset 0, which keeps the tail
        encoder
            .encode(
                CowBytes::from(vec![1, 2, 3]),
                &options,
                &Resources::default(),
            )
            .unwrap();
        encoder
            .partial_encode(0, CowBytes::from(vec![9]), &options, &Resources::default())
            .unwrap();
        assert_eq!(*encoder.lock().unwrap(), Some(vec![9, 2, 3]));
    }

    /// `encode` replaces a longer existing value in storage with a single `set`.
    #[test]
    fn storage_encode_replaces() {
        use std::sync::Arc;
        use zarrs_storage::SyncWritableStorageTraits;
        use zarrs_storage::store::MemoryStore;

        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("c").unwrap();
        store
            .set(&key, CowBytes::from((0u8..10).collect::<Vec<u8>>()))
            .unwrap();
        let encoder = (store.clone(), key.clone());
        encoder
            .encode(
                CowBytes::from(vec![7, 8]),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        assert_eq!(store.get(&key).unwrap().unwrap(), [7, 8].as_slice());
    }

    #[test]
    fn mutex_option_vec_partial_decode() {
        let decoder = Mutex::new(Some((0u8..10).collect::<Vec<u8>>()));
        let options = CodecOptions::default();
        let decode =
            |byte_range| decoder.partial_decode(byte_range, &options, &Resources::default());

        assert_eq!(
            decode(ByteRange::FromStart(2, Some(3))).unwrap().unwrap(),
            [2, 3, 4]
        );
        assert_eq!(decode(ByteRange::Suffix(2)).unwrap().unwrap(), [8, 9]);
        assert!(
            decode(ByteRange::FromStart(10, None))
                .unwrap()
                .unwrap()
                .is_empty()
        );
        for invalid in [
            ByteRange::Suffix(20),
            ByteRange::FromStart(15, None),
            ByteRange::FromStart(8, Some(3)),
            ByteRange::FromStart(1, Some(u64::MAX)),
        ] {
            assert!(decode(invalid).is_err(), "{invalid:?}");
        }
    }
}
