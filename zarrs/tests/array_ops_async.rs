#![allow(missing_docs, clippy::cast_possible_truncation)]
#![cfg(feature = "async")]

use std::error::Error;
use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs::array::Resources;

use zarrs::array::cache::{AsyncChunkCacheDecoded, AsyncChunkCachePartialDecoder, SubchunkCache};
use zarrs::array::codec::array_to_bytes::sharding::{
    ShardingCodecBound, ShardingCodecBuilder, ShardingPartialDecoder,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCached,
    ArrayMetadataOptions, ArraySubset, AsyncArrayReadOps, AsyncArrayUpdateOps, CodecOptions,
    FillValue, data_type,
};
use zarrs::config::MetadataEraseVersion;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::{AsyncReadableStorageTraits, StorageHandle};

type AsyncStore = zarrs_storage::store::MemoryStore;
type TestResult = Result<(), Box<dyn Error>>;

const fn nz(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

fn fixed_fixture() -> Array<AsyncStore> {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let mut builder = ArrayBuilder::new(vec![5, 5], vec![3, 3], data_type::uint8(), 0u8);
    builder.subchunk_shape(vec![1, 1]);
    builder.build(store, "/array").unwrap()
}

async fn populate<A: AsyncArrayUpdateOps>(array: &A) -> TestResult {
    array
        .async_store_chunk(
            &[0, 0],
            &[1u8, 2, 3, 6, 7, 8, 11, 12, 13],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_chunk(
            &[0, 1],
            &[4u8, 5, 0, 9, 10, 0, 14, 15, 0],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_chunks(
            &ArraySubset::new_with_ranges(&[1..2, 0..2]),
            &[
                16u8, 17, 18, 19, 20, 0, 21, 22, 23, 24, 25, 0, 0, 0, 0, 0, 0, 0,
            ],
            &Resources::default(),
        )
        .await?;
    Ok(())
}

async fn retrieve_into<A: AsyncArrayReadOps>(
    array: &A,
    subset: &ArraySubset,
    chunk_indices: Option<&[u64]>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let shape = subset.shape().to_vec();
    let mut output = vec![0; subset.num_elements_usize()];
    {
        let output_slice = unsafe_cell_slice::UnsafeCellSlice::new(&mut output);
        let full_subset = ArraySubset::new_with_shape(shape.clone());
        let view = unsafe {
            // SAFETY: this is the only view over output and covers it exactly.
            ArrayBytesFixedDisjointView::new(output_slice, 1, &shape, full_subset)?
        };
        let mut target = ArrayBytesTarget::Fixed(view);
        if let Some(chunk_indices) = chunk_indices {
            array
                .async_retrieve_partial_chunk_into(
                    chunk_indices,
                    subset,
                    &mut target,
                    &Resources::default(),
                )
                .await?;
        } else {
            array
                .async_retrieve_array_subset_into(subset, &mut target, &Resources::default())
                .await?;
        }
    }
    Ok(output)
}

async fn retrieve_chunk_into<A: AsyncArrayReadOps>(
    array: &A,
    chunk_indices: &[u64],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let shape = array.chunk_shape(chunk_indices)?;
    let shape = shape.iter().map(|size| size.get()).collect::<Vec<_>>();
    let mut output = vec![0; shape.iter().product::<u64>() as usize];
    {
        let output_slice = unsafe_cell_slice::UnsafeCellSlice::new(&mut output);
        let full_subset = ArraySubset::new_with_shape(shape.clone());
        let view = unsafe {
            // SAFETY: this is the only view over output and covers it exactly.
            ArrayBytesFixedDisjointView::new(output_slice, 1, &shape, full_subset)?
        };
        array
            .async_retrieve_chunk_into(
                chunk_indices,
                &mut ArrayBytesTarget::Fixed(view),
                &Resources::default(),
            )
            .await?;
    }
    Ok(output)
}

#[allow(clippy::too_many_lines)]
async fn exercise_async_read_ops<A: AsyncArrayUpdateOps>(array: &A) -> TestResult {
    populate(array).await?;
    let chunk_subset = ArraySubset::new_with_ranges(&[1..3, 1..3]);
    let chunks = ArraySubset::new_with_ranges(&[0..1, 0..2]);
    let array_subset = ArraySubset::new_with_ranges(&[1..4, 1..4]);

    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<u8>>(&[0, 0], &Resources::default())
            .await?,
        [1, 2, 3, 6, 7, 8, 11, 12, 13]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<u8>>(&[0, 1], &Resources::default())
            .await?,
        [4, 5, 0, 9, 10, 0, 14, 15, 0]
    );
    assert_eq!(
        retrieve_chunk_into(array, &[0, 0]).await?,
        [1, 2, 3, 6, 7, 8, 11, 12, 13]
    );
    assert_eq!(
        array
            .async_retrieve_chunk_if_exists::<Vec<u8>>(&[1, 0], &Resources::default())
            .await?,
        Some(vec![16, 17, 18, 21, 22, 23, 0, 0, 0])
    );
    array.async_erase_chunk(&[1, 1]).await?;
    assert_eq!(
        retrieve_chunk_into(array, &[1, 1]).await?,
        [0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        array
            .async_retrieve_chunk_if_exists::<Vec<u8>>(&[1, 1], &Resources::default())
            .await?,
        None
    );
    assert_eq!(
        array
            .async_retrieve_partial_chunk::<Vec<u8>>(&[0, 0], &chunk_subset, &Resources::default())
            .await?,
        [7, 8, 12, 13]
    );
    assert_eq!(
        array
            .async_retrieve_partial_chunk::<Vec<u8>>(&[0, 0], &chunk_subset, &Resources::default())
            .await?,
        [7, 8, 12, 13]
    );
    assert_eq!(
        retrieve_into(array, &chunk_subset, Some(&[0, 0])).await?,
        [7, 8, 12, 13]
    );
    assert_eq!(
        array
            .async_retrieve_chunks::<Vec<u8>>(&chunks, &Resources::default())
            .await?,
        [1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 0, 11, 12, 13, 14, 15, 0]
    );
    assert_eq!(
        array
            .async_retrieve_chunks::<Vec<u8>>(&chunks, &Resources::default())
            .await?,
        [1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 0, 11, 12, 13, 14, 15, 0]
    );
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<u8>>(&array_subset, &Resources::default())
            .await?,
        [7, 8, 9, 12, 13, 14, 17, 18, 0]
    );
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<u8>>(&array_subset, &Resources::default())
            .await?,
        [7, 8, 9, 12, 13, 14, 17, 18, 0]
    );
    assert_eq!(
        retrieve_into(array, &array_subset, None).await?,
        [7, 8, 9, 12, 13, 14, 17, 18, 0]
    );
    assert_eq!(
        retrieve_into(array, &array_subset, None).await?,
        [7, 8, 9, 12, 13, 14, 17, 18, 0]
    );
    assert_eq!(
        array
            .async_retrieve_subchunk::<Vec<u8>>(&[1, 1], &Resources::default())
            .await?,
        [7]
    );
    assert_eq!(
        array
            .async_retrieve_subchunks::<Vec<u8>>(
                &ArraySubset::new_with_ranges(&[1..3, 1..3]),
                &Resources::default()
            )
            .await?,
        [7, 8, 12, 13]
    );
    assert!(array.async_retrieve_encoded_chunk(&[0, 0]).await?.is_some());
    assert_eq!(
        array
            .async_retrieve_encoded_chunks(&chunks, &Resources::default())
            .await?
            .len(),
        chunks.num_elements_usize()
    );
    assert_eq!(
        array
            .async_retrieve_encoded_chunks(&chunks, &Resources::default().with_compute_target(0))
            .await?
            .len(),
        chunks.num_elements_usize()
    );
    let decoder = array
        .async_partial_decoder(&[0, 0], &Resources::default())
        .await?;
    assert!(decoder.exists().await?);
    assert_eq!(
        decoder
            .partial_decode(
                &chunk_subset,
                &CodecOptions::default(),
                &Resources::default()
            )
            .await?
            .into_fixed()?
            .as_ref(),
        &[7, 8, 12, 13]
    );
    assert!(
        array
            .async_partial_decoder(&[0, 0], &Resources::default())
            .await?
            .exists()
            .await?
    );
    Ok(())
}

async fn sharding_partial_decoder<A: AsyncArrayReadOps>(
    array: &A,
) -> Result<ShardingPartialDecoder<dyn zarrs::array::AsyncBytesPartialDecoderTraits>, Box<dyn Error>>
where
    A::Storage: AsyncReadableStorageTraits + 'static,
{
    let codecs_bound = array.codecs_bound();
    let sharding_codec = codecs_bound
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<ShardingCodecBound>()
        .ok_or("array-to-bytes codec is not sharding")?;
    let storage_handle = Arc::new(StorageHandle::new(array.storage()));
    let storage_transformer = array
        .storage_transformers()
        .create_async_readable_transformer(storage_handle)
        .await?;
    let input_handle: Arc<dyn zarrs::array::AsyncBytesPartialDecoderTraits> =
        Arc::new((storage_transformer, array.chunk_key(&[0, 0]).unwrap()));

    Ok(ShardingPartialDecoder::async_new(
        input_handle,
        &array.chunk_shape(&[0, 0])?,
        sharding_codec.subchunk_shape().clone(),
        sharding_codec.inner_codecs().clone(),
        sharding_codec.index_codecs(),
        sharding_codec.index_location(),
        array.codec_options(),
        &Resources::default(),
        sharding_codec.options().clone(),
    )
    .await?)
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn sharding_partial_decoder_retrieve_subchunk_encoded() -> TestResult {
    let array = fixed_fixture();
    populate(&array).await?;

    let decoder = sharding_partial_decoder(&array).await?;

    assert!(
        decoder
            .async_retrieve_subchunk_encoded(&[1, 1], array.codec_options(), &Resources::default())
            .await?
            .is_some()
    );
    assert!(
        decoder
            .async_retrieve_subchunk_encoded(&[3, 3], array.codec_options(), &Resources::default())
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn sharding_partial_decoder_retrieve_subchunk_encoded_missing() -> TestResult {
    let array = fixed_fixture();

    let decoder = sharding_partial_decoder(&array).await?;
    assert_eq!(
        decoder
            .async_retrieve_subchunk_encoded(&[0, 0], array.codec_options(), &Resources::default())
            .await?,
        None
    );

    array
        .async_store_chunk(
            &[0, 0],
            &[1u8, 0, 0, 0, 0, 0, 0, 0, 0],
            &Resources::default(),
        )
        .await?;
    let decoder = sharding_partial_decoder(&array).await?;
    assert_eq!(
        decoder
            .async_retrieve_subchunk_encoded(&[0, 1], array.codec_options(), &Resources::default())
            .await?,
        None
    );
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn store_empty_subchunks() -> TestResult {
    let res = Resources::default();
    for store_empty in [false, true] {
        let array = fixed_fixture().with_codec_options(
            CodecOptions::default()
                .with_experimental_partial_encoding(true)
                .with_store_empty_chunks(store_empty),
        );
        array
            .async_store_chunk(&[0, 0], &[1u8, 1, 0, 0, 0, 0, 0, 0, 0], &res)
            .await?;
        let decoder = sharding_partial_decoder(&array).await?;
        assert_eq!(decoder.subchunk_byte_range(&[0, 2])?.is_some(), store_empty);

        array
            .async_store_array_subset(&[0..1, 1..2], &[0u8], &res)
            .await?;
        let decoder = sharding_partial_decoder(&array).await?;
        assert_eq!(decoder.subchunk_byte_range(&[0, 1])?.is_some(), store_empty);
        assert!(decoder.subchunk_byte_range(&[0, 0])?.is_some());
    }
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn partial_encode_variable_fill_value() -> TestResult {
    for partial_encoding in [true, false] {
        for store_empty_chunks in [false, true] {
            let options = CodecOptions::default()
                .with_experimental_partial_encoding(partial_encoding)
                .with_store_empty_chunks(store_empty_chunks);
            let array = ArrayBuilder::new(vec![8], vec![4], data_type::string(), "ab")
                .subchunk_shape(vec![1])
                .build(Arc::new(AsyncStore::new()), "/array")?
                .with_codec_options(options);
            let subset = ArraySubset::new_with_ranges(&[0..2]);

            // Concatenated bytes match the fill, but the individual strings do not.
            array
                .async_store_partial_chunk(&[0], &subset, &["a", "b"], &Resources::default())
                .await?;
            assert!(array.async_retrieve_encoded_chunk(&[0]).await?.is_some());
            assert_eq!(
                array
                    .async_retrieve_chunk::<Vec<String>>(&[0], &Resources::default())
                    .await?,
                ["a", "b", "ab", "ab"]
            );

            // Actual fill strings still read back correctly and leave missing shards
            // missing when empty chunks are disabled.
            array
                .async_store_partial_chunk(&[1], &subset, &["ab", "ab"], &Resources::default())
                .await?;
            assert_eq!(
                array.async_retrieve_encoded_chunk(&[1]).await?.is_some(),
                store_empty_chunks
            );
            assert_eq!(
                array
                    .async_retrieve_chunk::<Vec<String>>(&[1], &Resources::default())
                    .await?,
                ["ab"; 4]
            );
        }
    }
    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn partial_encode_fill_value() -> TestResult {
    for partial_encoding in [false, true] {
        let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            AsyncStore::new(),
        )));
        let options = CodecOptions::default().with_experimental_partial_encoding(partial_encoding);
        let array = ArrayBuilder::new(vec![12], vec![4], data_type::uint16(), 0u16)
            .bytes_to_bytes_codecs(vec![])
            .build(store.clone(), "/array")?
            .with_codec_options(options);
        let array_store_empty = array.with_codec_options(options.with_store_empty_chunks(true));
        let subset = |range| ArraySubset::new_with_ranges(&[range]);

        // Writing only the fill value does not store a missing chunk
        array
            .async_store_partial_chunk(&[0], &subset(0..1), &[0u16], &Resources::default())
            .await?;
        assert!(array.async_retrieve_encoded_chunk(&[0]).await?.is_none());

        // An empty write does not store a missing chunk, even if empty chunks are stored
        array_store_empty
            .async_store_partial_chunk(&[0], &subset(0..0), &[0u16; 0], &Resources::default())
            .await?;
        assert!(array.async_retrieve_encoded_chunk(&[0]).await?.is_none());

        // Writing only the fill value stores a missing chunk if empty chunks are stored
        array_store_empty
            .async_store_partial_chunk(&[0], &subset(0..1), &[0u16], &Resources::default())
            .await?;
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<u16>>(&[0], &Resources::default())
                .await?,
            [0, 0, 0, 0]
        );

        // A partial write of other values stores a missing chunk
        array
            .async_store_partial_chunk(&[1], &subset(0..3), &[1u16, 0, 5], &Resources::default())
            .await?;
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<u16>>(&[1], &Resources::default())
                .await?,
            [1, 0, 5, 0]
        );

        // An out-of-bounds write of only the fill value to a missing chunk is an error
        let out_of_bounds: Vec<Vec<u64>> = vec![vec![4]];
        assert!(
            array
                .async_store_partial_chunk(&[2], &out_of_bounds, &[0u16], &Resources::default())
                .await
                .is_err()
        );

        if partial_encoding {
            // Writing the fill value into an existing chunk writes it in place without reading the chunk
            store.reset();
            for range in [0..1, 2..3] {
                array
                    .async_store_partial_chunk(&[1], &subset(range), &[0u16], &Resources::default())
                    .await?;
            }
            assert_eq!(store.reads(), 0);
            assert_eq!(store.bytes_written(), 4);
            assert_eq!(store.keys_erased(), 0);
            assert_eq!(
                array
                    .async_retrieve_chunk::<Vec<u16>>(&[1], &Resources::default())
                    .await?,
                [0, 0, 0, 0]
            );
        }
    }
    Ok(())
}

/// Optional bytes of `len` elements with a short and a long all-null mask.
fn malformed_optional_bytes(len: usize) -> [ArrayBytes<'static>; 2] {
    [len - 1, len + 1].map(|mask_len| {
        ArrayBytes::new_flen(vec![0; len]).with_optional_mask(vec![false; mask_len])
    })
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn optional_malformed_masks_are_rejected() -> TestResult {
    for partial_encoding in [false, true] {
        let array = ArrayBuilder::new(
            vec![8],
            vec![4],
            data_type::uint8().to_optional(),
            FillValue::from(None::<u8>),
        )
        .build(Arc::new(AsyncStore::new()), "/array")?
        .with_codec_options(
            CodecOptions::default().with_experimental_partial_encoding(partial_encoding),
        );
        array
            .async_store_chunk(
                &[0],
                &[Some(1u8), None, Some(3), Some(4)],
                &Resources::default(),
            )
            .await?;
        let existing = array.async_retrieve_encoded_chunk(&[0]).await?;
        assert!(existing.is_some());

        for bytes in malformed_optional_bytes(4) {
            assert!(
                array
                    .async_store_chunk(&[0], bytes.clone(), &Resources::default())
                    .await
                    .is_err()
            );
            assert!(
                array
                    .async_store_chunk(&[1], bytes, &Resources::default())
                    .await
                    .is_err()
            );
            assert_eq!(array.async_retrieve_encoded_chunk(&[0]).await?, existing);
            assert!(array.async_retrieve_encoded_chunk(&[1]).await?.is_none());
        }
        for bytes in malformed_optional_bytes(3) {
            let subset = |range| ArraySubset::new_with_ranges(&[range]);
            assert!(
                array
                    .async_store_array_subset(&subset(1..4), bytes.clone(), &Resources::default())
                    .await
                    .is_err()
            );
            assert!(
                array
                    .async_store_array_subset(&subset(5..8), bytes, &Resources::default())
                    .await
                    .is_err()
            );
            assert_eq!(array.async_retrieve_encoded_chunk(&[0]).await?, existing);
            assert!(array.async_retrieve_encoded_chunk(&[1]).await?.is_none());
        }
    }
    Ok(())
}

async fn exercise_async_write_update_ops<A: AsyncArrayUpdateOps>(array: &A) -> TestResult {
    array.async_store_metadata().await?;
    array
        .with_metadata_options(ArrayMetadataOptions::default())
        .async_store_metadata()
        .await?;
    array.async_erase_metadata().await?;
    array.async_store_metadata().await?;
    array
        .with_metadata_erase_version(MetadataEraseVersion::All)
        .async_erase_metadata()
        .await?;
    array.async_store_metadata().await?;

    array
        .async_store_chunk(&[0, 0], &[1u8; 9], &Resources::default())
        .await?;
    array
        .async_store_chunk(&[0, 1], &[2u8; 9], &Resources::default())
        .await?;
    array
        .async_store_chunks(
            &ArraySubset::new_with_ranges(&[1..2, 0..2]),
            &[3u8; 18],
            &Resources::default(),
        )
        .await?;

    array
        .async_store_partial_chunk(
            &[0, 0],
            &ArraySubset::new_with_ranges(&[1..2, 1..3]),
            &[4u8, 5],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_partial_chunk(
            &[0, 0],
            &ArraySubset::new_with_ranges(&[2..3, 0..1]),
            &[6u8],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_array_subset(
            &ArraySubset::new_with_ranges(&[0..1, 0..2]),
            &[7u8, 8],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_array_subset(
            &ArraySubset::new_with_ranges(&[4..5, 4..5]),
            &[9u8],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_readable()
            .async_retrieve_chunk::<Vec<u8>>(&[1, 1], &Resources::default())
            .await?,
        [3, 3, 3, 3, 9, 3, 3, 3, 3]
    );

    let partial_encoder = array
        .async_partial_encoder(&[0, 0], &Resources::default())
        .await?;
    let _ = partial_encoder.supports_partial_encode();
    partial_encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..1, 2..3]),
            &vec![10u8].into(),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<u8>>(&[0, 0], &Resources::default())
            .await?[2],
        10
    );

    let encoded = array.async_retrieve_encoded_chunk(&[0, 0]).await?.unwrap();
    unsafe {
        // SAFETY: bytes were produced by the same array and chunk configuration.
        array
            .async_store_encoded_chunk(&[0, 1], encoded.into())
            .await?;
    }
    let _ = array
        .async_compact_chunk(&[0, 0], &Resources::default())
        .await?;
    array.async_erase_chunk(&[0, 1]).await?;
    assert!(
        array
            .async_retrieve_chunk_if_exists::<Vec<u8>>(&[0, 1], &Resources::default())
            .await?
            .is_none()
    );
    array
        .async_erase_chunks(
            &ArraySubset::new_with_ranges(&[1..2, 0..2]),
            &Resources::default(),
        )
        .await?;
    assert!(
        array
            .async_retrieve_chunk_if_exists::<Vec<u8>>(&[1, 0], &Resources::default())
            .await?
            .is_none()
    );
    Ok(())
}

async fn exercise_variable_length_ops<A: AsyncArrayUpdateOps>(array: &A) -> TestResult {
    array
        .async_store_chunk(&[0, 0], &["a", "bb", "ccc", "dddd"], &Resources::default())
        .await?;
    array
        .async_store_chunk(
            &[0, 1],
            &["eeeee", "ffffff", "ggggggg", "hhhhhhhh"],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<String>>(
                &ArraySubset::new_with_ranges(&[1..3, 1..3]),
                &Resources::default()
            )
            .await?,
        ["dddd", "ggggggg", "", ""]
    );
    array
        .async_store_array_subset(
            &ArraySubset::new_with_ranges(&[1..3, 1..3]),
            &["updated", "values", "across", "chunks"],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<String>>(
                &ArraySubset::new_with_ranges(&[1..3, 1..3]),
                &Resources::default()
            )
            .await?,
        ["updated", "values", "across", "chunks"]
    );
    Ok(())
}

async fn exercise_optional_ops<A: AsyncArrayUpdateOps>(array: &A) -> TestResult {
    array
        .async_store_chunk(
            &[0, 0],
            &[Some(1u8), None, Some(3), Some(4)],
            &Resources::default(),
        )
        .await?;
    array
        .async_store_chunk(
            &[0, 1],
            &[None, Some(6u8), None, Some(8)],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<Option<u8>>>(
                &ArraySubset::new_with_ranges(&[0..2, 1..3]),
                &Resources::default()
            )
            .await?,
        [None, None, Some(4), None]
    );
    array
        .async_store_array_subset(
            &ArraySubset::new_with_ranges(&[0..2, 1..3]),
            &[Some(9u8), None, None, Some(10)],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<Option<u8>>>(
                &ArraySubset::new_with_ranges(&[0..2, 1..3]),
                &Resources::default()
            )
            .await?,
        [Some(9), None, None, Some(10)]
    );
    Ok(())
}

#[tokio::test]
async fn array_implements_complete_async_operation_suite() -> TestResult {
    let array = fixed_fixture();
    exercise_async_read_ops(&array).await?;
    exercise_async_write_update_ops(&array).await
}

#[tokio::test]
async fn array_subchunk_cached_implements_complete_async_operation_suite() -> TestResult {
    let cached = ArrayCached::new(
        fixed_fixture(),
        SubchunkCache::new(
            0,
            AsyncChunkCacheDecoded::new_chunk_limit(16),
            AsyncChunkCachePartialDecoder::new_chunk_limit(4),
        ),
    );
    exercise_async_read_ops(&cached).await?;
    exercise_async_write_update_ops(&cached).await
}

#[tokio::test]
async fn array_supports_async_variable_length_operation_suite() -> TestResult {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let array = ArrayBuilder::new(vec![4, 4], vec![2, 2], data_type::string(), "")
        .build(store, "/array")?;
    exercise_variable_length_ops(&array).await
}

#[tokio::test]
async fn array_supports_async_optional_operation_suite() -> TestResult {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let array = ArrayBuilder::new(
        vec![4, 4],
        vec![2, 2],
        data_type::uint8().to_optional(),
        FillValue::from(None::<u8>),
    )
    .build(store, "/array")?;
    exercise_optional_ops(&array).await
}

#[tokio::test]
async fn array_supports_async_nested_subchunk_grid_levels() -> TestResult {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let data_type = data_type::uint16();
    let inner = ShardingCodecBuilder::new(vec![nz(2), nz(2)], &data_type).build_arc();
    let mut outer = ShardingCodecBuilder::new(vec![nz(4), nz(4)], &data_type);
    outer.array_to_bytes_codec(inner);
    let mut builder = ArrayBuilder::new(vec![8, 8], vec![8, 8], data_type, 0u16);
    builder.array_to_bytes_codec(outer.build_arc());
    let array = builder.build(store, "/nested")?;
    array
        .async_store_array_subset(
            &array.subset_all(),
            &(0..64).collect::<Vec<u16>>(),
            &Resources::default(),
        )
        .await?;

    assert_eq!(array.subchunk_grids().len(), 2);
    assert_eq!(array.subchunk_shape_at_level(1), Some(vec![nz(2), nz(2)]));
    assert_eq!(
        array
            .async_retrieve_subchunk_at_level::<Vec<u16>>(1, &[2, 3], &Resources::default())
            .await?,
        [38, 39, 46, 47]
    );
    assert_eq!(
        array
            .async_local_subchunk_grid_at_level(1, &[0, 0], &Resources::default())
            .await?
            .unwrap()
            .grid_shape(),
        &[4, 4]
    );

    Ok(())
}

#[tokio::test]
async fn zero_concurrency_retrieve_encoded_chunks() -> TestResult {
    let array = fixed_fixture();
    populate(&array).await?;
    let chunks = ArraySubset::new_with_ranges(&[0..2, 0..2]);
    let encoded = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        array.async_retrieve_encoded_chunks(&chunks, &Resources::default().with_compute_target(0)),
    )
    .await??;
    assert_eq!(encoded.len(), 4);
    assert!(encoded.iter().all(Option::is_some));
    let decoded: Vec<u8> = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        array.async_retrieve_array_subset(
            &array.subset_all(),
            &Resources::default().with_compute_target(0),
        ),
    )
    .await??;
    assert_eq!(decoded, (1..=25).collect::<Vec<u8>>());
    Ok(())
}

/// Chunk operations reject chunk indices with the wrong dimensionality rather than storing,
/// erasing, or retrieving a key that does not belong to the chunk grid.
#[tokio::test]
async fn async_chunk_ops_reject_incompatible_chunk_dimensionality() -> TestResult {
    use zarrs::array::ArrayError;
    use zarrs::storage::AsyncListableStorageTraits;

    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let array = ArrayBuilder::new(vec![4, 4], vec![2, 2], data_type::uint8(), 0u8)
        .build(store.clone(), "/array")?;
    let encoded = zarrs::array::CowBytes::from(vec![0u8; 4]);

    let is_invalid = |result: Result<_, ArrayError>| {
        matches!(result, Err(ArrayError::InvalidChunkGridIndicesError(_)))
    };
    for chunk_indices in [&[0][..], &[0, 0, 0]] {
        assert!(is_invalid(unsafe {
            array
                .async_store_encoded_chunk(chunk_indices, encoded.clone())
                .await
        }));
        assert!(is_invalid(array.async_erase_chunk(chunk_indices).await));
        assert!(is_invalid(
            array
                .async_retrieve_encoded_chunk(chunk_indices)
                .await
                .map(|_| ())
        ));
    }
    assert!(store.list().await?.is_empty());
    Ok(())
}
