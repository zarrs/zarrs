#![allow(missing_docs)]

//! Baseline tests for cached reads across cache types, out-of-bounds subset validation, and
//! non-subset custom indexers.

use std::fmt::Debug;
use std::sync::Arc;

use zarrs::array::cache::{
    SyncChunkCacheDecoded, SyncChunkCacheEncoded, SyncChunkCachePartialDecoder,
    SyncChunkCacheTraits, SyncChunkCacheType,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayCached, ArrayError, ArrayIndices, ArraySubset, DataType, Element,
    ElementOwned, FillValue, Indexer, IndexerError, data_type,
};
use zarrs_chunk_grid::IndexerIterator;
use zarrs_codec::Resources;
use zarrs_storage::store::MemoryStore;

const SHAPE: [u64; 2] = [7, 9];
const CHUNK_SHAPE: [u64; 2] = [4, 4];

fn builder(data_type: DataType, fill_value: impl Into<FillValue>) -> ArrayBuilder {
    ArrayBuilder::new(
        SHAPE.to_vec(),
        CHUNK_SHAPE.to_vec(),
        data_type,
        fill_value.into(),
    )
}

fn build(builder: &ArrayBuilder) -> Array<MemoryStore> {
    builder
        .build(Arc::new(MemoryStore::default()), "/array")
        .unwrap()
}

fn u16_builders() -> Vec<(&'static str, ArrayBuilder)> {
    #[allow(unused_mut)]
    let mut builders = vec![("uncompressed", builder(data_type::uint16(), 0u16))];

    #[cfg(feature = "zstd")]
    {
        let mut b = builder(data_type::uint16(), 0u16);
        b.bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::ZstdCodec::new(
            1, false,
        ))]);
        builders.push(("zstd", b));
    }

    #[cfg(feature = "transpose")]
    {
        let mut b = builder(data_type::uint16(), 0u16);
        b.array_to_array_codecs(vec![Arc::new(zarrs::array::codec::TransposeCodec::new(
            zarrs::array::codec::TransposeOrder::new(&[1, 0]).unwrap(),
        ))]);
        builders.push(("transpose", b));
    }

    #[cfg(feature = "sharding")]
    {
        let mut b = builder(data_type::uint16(), 0u16);
        b.subchunk_shape(vec![2, 2]);
        builders.push(("sharded", b));
    }

    builders
}

fn check_cached_reads<T, C>(
    cache_name: &str,
    name: &str,
    array: &Array<MemoryStore>,
    cache: C,
    elements: &[T],
) where
    T: Element + ElementOwned + Clone + PartialEq + Debug,
    C: SyncChunkCacheTraits,
    C::Value: SyncChunkCacheType,
{
    let resources = Resources::default();
    let all = ArraySubset::new_with_shape(SHAPE);
    array
        .store_array_subset(&all, elements.to_vec(), &resources)
        .unwrap();
    let cached = ArrayCached::new(array.clone(), cache);

    for subset in [
        all.clone(),
        ArraySubset::new_with_ranges(&[1..6, 2..8]),
        ArraySubset::new_with_ranges(&[4..8, 4..8]),
        ArraySubset::new_with_ranges(&[1..3, 5..8]),
    ] {
        let expected: Vec<T> = array.retrieve_array_subset(&subset, &resources).unwrap();
        // Retrieve twice to cover both cache fill and cache hit paths.
        for pass in 0..2 {
            let actual: Vec<T> = cached.retrieve_array_subset(&subset, &resources).unwrap();
            assert_eq!(actual, expected, "{cache_name} {name} pass={pass} {subset}");
        }
    }

    for chunk_indices in [[0, 0], [1, 2]] {
        let expected: Vec<T> = array.retrieve_chunk(&chunk_indices, &resources).unwrap();
        let actual: Vec<T> = cached.retrieve_chunk(&chunk_indices, &resources).unwrap();
        assert_eq!(
            actual, expected,
            "{cache_name} {name} chunk {chunk_indices:?}"
        );
        let actual_if_exists: Option<Vec<T>> = cached
            .retrieve_chunk_if_exists(&chunk_indices, &resources)
            .unwrap();
        assert_eq!(
            actual_if_exists,
            Some(expected),
            "{cache_name} {name} chunk_if_exists {chunk_indices:?}"
        );
    }

    for partial in [
        ArraySubset::new_with_ranges(&[1..4, 0..3]),
        ArraySubset::new_with_ranges(&[0..4, 0..4]),
    ] {
        let expected: Vec<T> = array
            .retrieve_partial_chunk(&[0, 1], &partial, &resources)
            .unwrap();
        let actual: Vec<T> = cached
            .retrieve_partial_chunk(&[0, 1], &partial, &resources)
            .unwrap();
        assert_eq!(actual, expected, "{cache_name} {name} partial {partial}");
    }

    // Missing chunk fill-value path (chunk, partial chunk, and multi-chunk subset)
    cached.erase_chunk(&[1, 1]).unwrap();
    assert_eq!(
        cached
            .retrieve_chunk_if_exists::<Vec<T>>(&[1, 1], &resources)
            .unwrap(),
        None,
        "{cache_name} {name} missing chunk_if_exists"
    );
    let expected: Vec<T> = array.retrieve_chunk(&[1, 1], &resources).unwrap();
    assert_eq!(
        cached
            .retrieve_chunk::<Vec<T>>(&[1, 1], &resources)
            .unwrap(),
        expected,
        "{cache_name} {name} missing chunk"
    );
    let partial = ArraySubset::new_with_ranges(&[1..3, 0..3]);
    let expected: Vec<T> = array
        .retrieve_partial_chunk(&[1, 1], &partial, &resources)
        .unwrap();
    assert_eq!(
        cached
            .retrieve_partial_chunk::<Vec<T>>(&[1, 1], &partial, &resources)
            .unwrap(),
        expected,
        "{cache_name} {name} missing partial chunk"
    );
    let expected: Vec<T> = array.retrieve_array_subset(&all, &resources).unwrap();
    assert_eq!(
        cached
            .retrieve_array_subset::<Vec<T>>(&all, &resources)
            .unwrap(),
        expected,
        "{cache_name} {name} missing subset"
    );
}

#[test]
fn cached_reads_match_uncached() {
    let u16_elements: Vec<u16> = (0..63u16).map(|i| i * 3 + 1).collect();
    let optional_elements: Vec<Option<u16>> =
        (0..63u16).map(|i| (i % 4 != 0).then_some(i * 3)).collect();
    let string_elements: Vec<String> = (0..63).map(|i| "s".repeat(i % 5)).collect();

    for (name, b) in u16_builders() {
        check_cached_reads(
            "decoded",
            name,
            &build(&b),
            SyncChunkCacheDecoded::new_chunk_limit(4),
            &u16_elements,
        );
        check_cached_reads(
            "encoded",
            name,
            &build(&b),
            SyncChunkCacheEncoded::new_chunk_limit(4),
            &u16_elements,
        );
        check_cached_reads(
            "partial_decoder",
            name,
            &build(&b),
            SyncChunkCachePartialDecoder::new_chunk_limit(4),
            &u16_elements,
        );
    }

    let opt_builder = builder(
        data_type::uint16().to_optional(),
        FillValue::new_optional_null(),
    );
    check_cached_reads(
        "decoded",
        "optional",
        &build(&opt_builder),
        SyncChunkCacheDecoded::new_chunk_limit(4),
        &optional_elements,
    );
    check_cached_reads(
        "encoded",
        "optional",
        &build(&opt_builder),
        SyncChunkCacheEncoded::new_chunk_limit(4),
        &optional_elements,
    );
    check_cached_reads(
        "partial_decoder",
        "optional",
        &build(&opt_builder),
        SyncChunkCachePartialDecoder::new_chunk_limit(4),
        &optional_elements,
    );

    let str_builder = builder(data_type::string(), "");
    check_cached_reads(
        "decoded",
        "string",
        &build(&str_builder),
        SyncChunkCacheDecoded::new_chunk_limit(4),
        &string_elements,
    );
    check_cached_reads(
        "encoded",
        "string",
        &build(&str_builder),
        SyncChunkCacheEncoded::new_chunk_limit(4),
        &string_elements,
    );
    check_cached_reads(
        "partial_decoder",
        "string",
        &build(&str_builder),
        SyncChunkCachePartialDecoder::new_chunk_limit(4),
        &string_elements,
    );
}

/// An array subset that is not exposed via `as_array_subset()`, like a custom indexer.
struct OpaqueSubset(ArraySubset);

impl Indexer for OpaqueSubset {
    fn dimensionality(&self) -> usize {
        Indexer::dimensionality(&self.0)
    }

    fn len(&self) -> u64 {
        Indexer::len(&self.0)
    }

    fn output_shape(&self) -> Vec<u64> {
        Indexer::output_shape(&self.0)
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        Indexer::validate(&self.0, array_shape)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        Indexer::iter_indices(&self.0)
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        Indexer::iter_linearised_indices(&self.0, array_shape)
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        Indexer::iter_contiguous_linearised_indices(&self.0, array_shape)
    }
}

#[test]
fn opaque_indexer_partial_chunk_roundtrip() {
    let resources = Resources::default();
    let array = build(&builder(data_type::uint16(), 0u16));
    let cached = ArrayCached::new(array.clone(), SyncChunkCacheDecoded::new_chunk_limit(4));
    let subset = ArraySubset::new_with_ranges(&[1..3, 0..3]);
    let indexer = OpaqueSubset(subset.clone());
    assert_eq!(indexer.output_shape(), [2, 3]);

    let written: Vec<u16> = (1..=6).collect();
    array
        .store_partial_chunk(&[0, 0], &indexer, written.clone(), &resources)
        .unwrap();
    let stored: Vec<u16> = array
        .retrieve_partial_chunk(&[0, 0], &subset, &resources)
        .unwrap();
    assert_eq!(stored, written);
    let read: Vec<u16> = array
        .retrieve_partial_chunk(&[0, 0], &indexer, &resources)
        .unwrap();
    assert_eq!(read, written);
    let read: Vec<u16> = cached
        .retrieve_partial_chunk(&[0, 0], &indexer, &resources)
        .unwrap();
    assert_eq!(read, written);
}

/// Out-of-bounds subsets with huge element counts are rejected before any output is allocated.
#[test]
fn retrieve_out_of_bounds_rejected_before_allocation() {
    let resources = Resources::default();
    let array = build(&builder(data_type::uint16(), 0u16));
    let cached = ArrayCached::new(array.clone(), SyncChunkCacheDecoded::new_chunk_limit(4));

    // 2^64 elements
    let partial_oob = ArraySubset::new_with_ranges(&[0..1 << 32, 0..1 << 32]);
    assert!(matches!(
        array.retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &partial_oob, &resources),
        Err(ArrayError::InvalidArraySubset(..))
    ));
    assert!(matches!(
        cached.retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &partial_oob, &resources),
        Err(ArrayError::InvalidArraySubset(..))
    ));

    // Wrong dimensionality with huge element count
    let subset_oob = ArraySubset::new_with_ranges(&[0..1 << 32, 0..1 << 32, 0..2]);
    assert!(matches!(
        array.retrieve_array_subset::<Vec<u16>>(&subset_oob, &resources),
        Err(ArrayError::InvalidArraySubset(..))
    ));
    assert!(matches!(
        cached.retrieve_array_subset::<Vec<u16>>(&subset_oob, &resources),
        Err(ArrayError::InvalidArraySubset(..))
    ));
}

#[cfg(feature = "async")]
mod async_tests {
    use super::*;
    use zarrs::array::cache::{
        AsyncChunkCacheDecoded, AsyncChunkCacheEncoded, AsyncChunkCachePartialDecoder,
        AsyncChunkCacheTraits, AsyncChunkCacheType,
    };
    use zarrs_storage::store::MemoryStore;

    async fn check_async_cached_reads<T, C>(
        cache_name: &str,
        name: &str,
        builder: &ArrayBuilder,
        cache: C,
        elements: &[T],
    ) where
        T: Element + ElementOwned + Clone + PartialEq + Debug + Send + Sync,
        C: AsyncChunkCacheTraits,
        C::Value: AsyncChunkCacheType,
    {
        let resources = Resources::default();
        let array = builder
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();
        let all = ArraySubset::new_with_shape(SHAPE);
        array
            .async_store_array_subset(&all, elements.to_vec(), &resources)
            .await
            .unwrap();
        let cached = ArrayCached::new(array.clone(), cache);

        for subset in [
            all.clone(),
            ArraySubset::new_with_ranges(&[1..6, 2..8]),
            ArraySubset::new_with_ranges(&[4..8, 4..8]),
            ArraySubset::new_with_ranges(&[1..3, 5..8]),
        ] {
            let expected: Vec<T> = array
                .async_retrieve_array_subset(&subset, &resources)
                .await
                .unwrap();
            for pass in 0..2 {
                let actual: Vec<T> = cached
                    .async_retrieve_array_subset(&subset, &resources)
                    .await
                    .unwrap();
                assert_eq!(actual, expected, "{cache_name} {name} pass={pass} {subset}");
            }
        }

        for chunk_indices in [[0, 0], [1, 2]] {
            let expected: Vec<T> = array
                .async_retrieve_chunk(&chunk_indices, &resources)
                .await
                .unwrap();
            let actual: Vec<T> = cached
                .async_retrieve_chunk(&chunk_indices, &resources)
                .await
                .unwrap();
            assert_eq!(
                actual, expected,
                "{cache_name} {name} chunk {chunk_indices:?}"
            );
            let actual_if_exists: Option<Vec<T>> = cached
                .async_retrieve_chunk_if_exists(&chunk_indices, &resources)
                .await
                .unwrap();
            assert_eq!(
                actual_if_exists,
                Some(expected),
                "{cache_name} {name} chunk_if_exists {chunk_indices:?}"
            );
        }

        for partial in [
            ArraySubset::new_with_ranges(&[1..4, 0..3]),
            ArraySubset::new_with_ranges(&[0..4, 0..4]),
        ] {
            let expected: Vec<T> = array
                .async_retrieve_partial_chunk(&[0, 1], &partial, &resources)
                .await
                .unwrap();
            let actual: Vec<T> = cached
                .async_retrieve_partial_chunk(&[0, 1], &partial, &resources)
                .await
                .unwrap();
            assert_eq!(actual, expected, "{cache_name} {name} partial {partial}");
        }

        // Missing chunk fill-value path
        cached.async_erase_chunk(&[1, 1]).await.unwrap();
        assert_eq!(
            cached
                .async_retrieve_chunk_if_exists::<Vec<T>>(&[1, 1], &resources)
                .await
                .unwrap(),
            None,
            "{cache_name} {name} missing chunk_if_exists"
        );
        let expected: Vec<T> = array
            .async_retrieve_chunk(&[1, 1], &resources)
            .await
            .unwrap();
        assert_eq!(
            cached
                .async_retrieve_chunk::<Vec<T>>(&[1, 1], &resources)
                .await
                .unwrap(),
            expected,
            "{cache_name} {name} missing chunk"
        );
    }

    #[tokio::test]
    async fn async_cached_reads_match_uncached() {
        let u16_elements: Vec<u16> = (0..63u16).map(|i| i * 3 + 1).collect();
        let optional_elements: Vec<Option<u16>> =
            (0..63u16).map(|i| (i % 4 != 0).then_some(i * 3)).collect();
        let string_elements: Vec<String> = (0..63).map(|i| "s".repeat(i % 5)).collect();

        for (name, b) in u16_builders() {
            check_async_cached_reads(
                "decoded",
                name,
                &b,
                AsyncChunkCacheDecoded::new_chunk_limit(4),
                &u16_elements,
            )
            .await;
            check_async_cached_reads(
                "encoded",
                name,
                &b,
                AsyncChunkCacheEncoded::new_chunk_limit(4),
                &u16_elements,
            )
            .await;
            check_async_cached_reads(
                "partial_decoder",
                name,
                &b,
                AsyncChunkCachePartialDecoder::new_chunk_limit(4),
                &u16_elements,
            )
            .await;
        }

        let opt_builder = builder(
            data_type::uint16().to_optional(),
            FillValue::new_optional_null(),
        );
        check_async_cached_reads(
            "encoded",
            "optional",
            &opt_builder,
            AsyncChunkCacheEncoded::new_chunk_limit(4),
            &optional_elements,
        )
        .await;
        check_async_cached_reads(
            "partial_decoder",
            "optional",
            &opt_builder,
            AsyncChunkCachePartialDecoder::new_chunk_limit(4),
            &optional_elements,
        )
        .await;

        let str_builder = builder(data_type::string(), "");
        check_async_cached_reads(
            "encoded",
            "string",
            &str_builder,
            AsyncChunkCacheEncoded::new_chunk_limit(4),
            &string_elements,
        )
        .await;
        check_async_cached_reads(
            "partial_decoder",
            "string",
            &str_builder,
            AsyncChunkCachePartialDecoder::new_chunk_limit(4),
            &string_elements,
        )
        .await;
    }

    #[tokio::test]
    async fn async_retrieve_out_of_bounds_rejected_before_allocation() {
        let resources = Resources::default();
        let array = builder(data_type::uint16(), 0u16)
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();
        let cached = ArrayCached::new(array.clone(), AsyncChunkCacheDecoded::new_chunk_limit(4));

        let partial_oob = ArraySubset::new_with_ranges(&[0..1 << 32, 0..1 << 32]);
        assert!(matches!(
            array
                .async_retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &partial_oob, &resources)
                .await,
            Err(ArrayError::InvalidArraySubset(..))
        ));
        assert!(matches!(
            cached
                .async_retrieve_partial_chunk::<Vec<u16>>(&[0, 0], &partial_oob, &resources)
                .await,
            Err(ArrayError::InvalidArraySubset(..))
        ));

        let subset_oob = ArraySubset::new_with_ranges(&[0..1 << 32, 0..1 << 32, 0..2]);
        assert!(matches!(
            array
                .async_retrieve_array_subset::<Vec<u16>>(&subset_oob, &resources)
                .await,
            Err(ArrayError::InvalidArraySubset(..))
        ));
        assert!(matches!(
            cached
                .async_retrieve_array_subset::<Vec<u16>>(&subset_oob, &resources)
                .await,
            Err(ArrayError::InvalidArraySubset(..))
        ));
    }
}

mod invalid_partial_decode_validation {
    use std::borrow::Cow;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use zarrs::array::cache::{SyncChunkCacheEncoded, SyncChunkCachePartialDecoder};
    use zarrs::array::{
        ArrayBuilder, ArrayBytes, ArrayCached, ArrayError, ArraySubset, DataType, data_type,
    };
    use zarrs_codec::{
        ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation, CodecCreateError,
        CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits,
        ComputeResources, CowBytes, PartialDecoderCapability, PartialEncoderCapability, Resources,
        SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
        SyncBytesPartialDecoderTraits, UnboundArrayToBytesCodecTraits,
    };
    #[cfg(feature = "async")]
    use zarrs_codec::{
        AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
        AsyncBytesPartialDecoderTraits,
    };
    use zarrs_data_type::FillValue;
    use zarrs_metadata::Configuration;
    use zarrs_plugin::{ExtensionName, ZarrVersion};
    use zarrs_storage::StorageError;
    use zarrs_storage::store::MemoryStore;

    /// Custom array-to-bytes codec whose partial decoder returns truncated bytes.
    #[derive(Debug)]
    struct TruncatingPartialCodec;

    #[derive(Debug)]
    struct TruncatingPartialCodecBound {
        data_type: DataType,
        fill_value: FillValue,
    }

    struct TruncatingPartialDecoder {
        data_type: DataType,
    }

    impl ExtensionName for TruncatingPartialCodec {
        fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
            Some(Cow::Borrowed("test.truncating_partial"))
        }
    }

    impl ExtensionName for TruncatingPartialCodecBound {
        fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
            Some(Cow::Borrowed("test.truncating_partial"))
        }
    }

    impl CodecTraits for TruncatingPartialCodec {
        fn configuration(
            &self,
            _: ZarrVersion,
            _: &CodecMetadataOptions,
        ) -> Result<Option<Configuration>, CodecCreateError> {
            Ok(Some(Configuration::default()))
        }

        fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
            PartialDecoderCapability {
                partial_read: true,
                partial_decode: true,
            }
        }

        fn partial_encoder_capability(&self) -> PartialEncoderCapability {
            PartialEncoderCapability {
                partial_encode: false,
            }
        }
    }

    impl CodecTraits for TruncatingPartialCodecBound {
        fn configuration(
            &self,
            _: ZarrVersion,
            _: &CodecMetadataOptions,
        ) -> Result<Option<Configuration>, CodecCreateError> {
            Ok(Some(Configuration::default()))
        }

        fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
            PartialDecoderCapability {
                partial_read: true,
                partial_decode: true,
            }
        }

        fn partial_encoder_capability(&self) -> PartialEncoderCapability {
            PartialEncoderCapability {
                partial_encode: false,
            }
        }
    }

    impl ArrayCodecTraits for TruncatingPartialCodecBound {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn fill_value(&self) -> Option<&FillValue> {
            Some(&self.fill_value)
        }

        fn recommended_concurrency(
            &self,
            _: &[NonZeroU64],
        ) -> Result<zarrs_codec::RecommendedConcurrency, CodecError> {
            Ok(zarrs_codec::RecommendedConcurrency::new_maximum(1))
        }
    }

    #[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
    impl UnboundArrayToBytesCodecTraits for TruncatingPartialCodec {
        fn into_dyn(self: Arc<Self>) -> zarrs_codec::UnboundArrayToBytesCodec {
            self
        }

        fn with_context(
            &self,
            data_type: DataType,
            fill_value: Option<FillValue>,
            _: &CodecSpecificOptions,
        ) -> Result<zarrs_codec::ArrayToBytesCodec, CodecCreateError> {
            Ok(Arc::new(TruncatingPartialCodecBound {
                data_type,
                fill_value: fill_value.unwrap(),
            }))
        }
    }

    impl SyncArrayPartialDecoderSubchunkingTraits for TruncatingPartialDecoder {
        fn local_subchunk_grids(
            &self,
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<Vec<Option<zarrs::array::ChunkGrid>>, CodecError> {
            Ok(Vec::new())
        }
    }

    impl SyncArrayPartialDecoderTraits for TruncatingPartialDecoder {
        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn exists(&self) -> Result<bool, StorageError> {
            Ok(true)
        }

        fn size_held(&self) -> usize {
            0
        }

        fn partial_decode(
            &self,
            _: &dyn zarrs::array::Indexer,
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<ArrayBytes<'_>, CodecError> {
            // Return 1 byte regardless of requested element count (invalid for uint16).
            Ok(ArrayBytes::new_flen(vec![0u8; 1]))
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncArrayPartialDecoderSubchunkingTraits for TruncatingPartialDecoder {
        async fn local_subchunk_grids(
            &self,
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<Vec<Option<zarrs::array::ChunkGrid>>, CodecError> {
            Ok(Vec::new())
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncArrayPartialDecoderTraits for TruncatingPartialDecoder {
        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        async fn exists(&self) -> Result<bool, StorageError> {
            Ok(true)
        }

        fn size_held(&self) -> usize {
            0
        }

        async fn partial_decode<'a>(
            &'a self,
            _: &dyn zarrs::array::Indexer,
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(ArrayBytes::new_flen(vec![0u8; 1]))
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    #[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
    impl ArrayToBytesCodecTraits for TruncatingPartialCodecBound {
        fn into_dyn(self: Arc<Self>) -> zarrs_codec::ArrayToBytesCodec {
            self
        }

        fn encoded_representation(
            &self,
            shape: &[NonZeroU64],
        ) -> Result<BytesRepresentation, CodecError> {
            let n: u64 = shape.iter().map(|v| v.get()).product();
            Ok(BytesRepresentation::FixedSize(n * 2))
        }

        fn encode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            _: &[NonZeroU64],
            _: &CodecOptions,
            _: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            Ok(bytes.into_fixed()?)
        }

        fn decode<'a>(
            &self,
            bytes: CowBytes<'a>,
            _: &[NonZeroU64],
            _: &CodecOptions,
            _: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(ArrayBytes::Fixed(bytes))
        }

        fn partial_decoder(
            self: Arc<Self>,
            _: Arc<dyn SyncBytesPartialDecoderTraits>,
            _: &[NonZeroU64],
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
            Ok(Arc::new(TruncatingPartialDecoder {
                data_type: self.data_type.clone(),
            }))
        }

        #[cfg(feature = "async")]
        async fn async_partial_decoder(
            self: Arc<Self>,
            _: Arc<dyn AsyncBytesPartialDecoderTraits>,
            _: &[NonZeroU64],
            _: &CodecOptions,
            _: &Resources,
        ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
            Ok(Arc::new(TruncatingPartialDecoder {
                data_type: self.data_type.clone(),
            }))
        }
    }

    #[test]
    fn cached_partial_decode_validates_decoded_bytes() {
        let resources = Resources::default();
        let store = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(vec![4], vec![4], data_type::uint16(), 0u16)
            .array_to_bytes_codec(Arc::new(TruncatingPartialCodec))
            .build(store, "/array")
            .unwrap();
        array
            .store_chunk(&[0], vec![1u16, 2, 3, 4], &resources)
            .unwrap();

        let subset = ArraySubset::new_with_ranges(&[0..2]);
        assert!(matches!(
            array.retrieve_partial_chunk::<ArrayBytes>(&[0], &subset, &resources),
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));

        let cached_encoded =
            ArrayCached::new(array.clone(), SyncChunkCacheEncoded::new_chunk_limit(4));
        assert!(matches!(
            cached_encoded.retrieve_partial_chunk::<ArrayBytes>(&[0], &subset, &resources),
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));

        let cached_pd = ArrayCached::new(
            array.clone(),
            SyncChunkCachePartialDecoder::new_chunk_limit(4),
        );
        assert!(matches!(
            cached_pd.retrieve_partial_chunk::<ArrayBytes>(&[0], &subset, &resources),
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));
        assert!(matches!(
            cached_pd.retrieve_chunk_if_exists::<ArrayBytes>(&[0], &resources),
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_cached_partial_decode_validates_decoded_bytes() {
        use zarrs::array::cache::{AsyncChunkCacheEncoded, AsyncChunkCachePartialDecoder};

        let resources = Resources::default();
        let store = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(vec![4], vec![4], data_type::uint16(), 0u16)
            .array_to_bytes_codec(Arc::new(TruncatingPartialCodec))
            .build(store, "/array")
            .unwrap();
        array
            .async_store_chunk(&[0], vec![1u16, 2, 3, 4], &resources)
            .await
            .unwrap();

        let subset = ArraySubset::new_with_ranges(&[0..2]);
        let cached_encoded =
            ArrayCached::new(array.clone(), AsyncChunkCacheEncoded::new_chunk_limit(4));
        assert!(matches!(
            cached_encoded
                .async_retrieve_partial_chunk::<ArrayBytes>(&[0], &subset, &resources)
                .await,
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));

        let cached_pd = ArrayCached::new(
            array.clone(),
            AsyncChunkCachePartialDecoder::new_chunk_limit(4),
        );
        assert!(matches!(
            cached_pd
                .async_retrieve_partial_chunk::<ArrayBytes>(&[0], &subset, &resources)
                .await,
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));
        assert!(matches!(
            cached_pd
                .async_retrieve_chunk_if_exists::<ArrayBytes>(&[0], &resources)
                .await,
            Err(ArrayError::CodecError(
                CodecError::UnexpectedChunkDecodedSize(..)
            ))
        ));
    }
}
