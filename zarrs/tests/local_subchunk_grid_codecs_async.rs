#![allow(missing_docs)]
#![cfg(feature = "async")]

//! Asynchronous variant of `local_subchunk_grid_codecs.rs`, over the same scenarios.

use zarrs::array::Resources;
mod subchunk_grid_cases;

use std::error::Error;
use std::sync::Arc;

use subchunk_grid_cases::{Case, cases, plain_sharding};
#[cfg(feature = "cache")]
use zarrs::array::ArrayCached;
#[cfg(feature = "cache")]
use zarrs::array::cache::{
    AsyncChunkCacheDecoded, AsyncChunkCacheEncoded, AsyncChunkCachePartialDecoder,
    AsyncChunkCacheTraits,
};
use zarrs::array::{Array, ArrayBuilder, AsyncArrayPartialEncoderTraits, CodecOptions, data_type};
use zarrs_storage::store::MemoryStore;

type TestResult = Result<(), Box<dyn Error>>;

/// Build the array for `case` in a fresh store, with the chunk under test written.
async fn build(case: &Case) -> Result<Arc<Array<MemoryStore>>, Box<dyn Error>> {
    let store = Arc::new(MemoryStore::new());
    let array = case.builder().build_arc(store, "/array")?;
    array
        .async_store_chunk(
            &case.chunk_indices,
            case.zero_chunk_bytes(),
            &Resources::default(),
        )
        .await?;
    Ok(array)
}

#[tokio::test]
async fn async_local_subchunk_grid_propagates_through_partial_decoders() -> TestResult {
    for case in cases() {
        let array = build(&case).await?;
        let grid = array
            .async_local_subchunk_grid(&case.chunk_indices, &Resources::default())
            .await?;
        case.assert_local_grid(grid.as_ref());

        // There is only one level of subchunking, so the next level down is absent.
        assert!(
            array
                .async_local_subchunk_grid_at_level(1, &case.chunk_indices, &Resources::default())
                .await?
                .is_none(),
            "{}: expected no second subchunk level",
            case.name
        );

        // The partial decoder under test also has to report the decoded data type and existence.
        let partial_decoder = array
            .async_partial_decoder(&case.chunk_indices, &Resources::default())
            .await?;
        assert_eq!(
            partial_decoder.data_type(),
            &case.data_type,
            "{}",
            case.name
        );
        assert!(partial_decoder.exists().await?, "{}", case.name);
    }
    Ok(())
}

#[tokio::test]
async fn async_local_subchunk_grid_exposed_by_partial_encoders() -> TestResult {
    let case = plain_sharding();
    let array = build(&case).await?;

    let encoders: Vec<(&str, Arc<dyn AsyncArrayPartialEncoderTraits>)> = vec![
        (
            "sharding",
            array
                .async_partial_encoder(&case.chunk_indices, &Resources::default())
                .await?,
        ),
        #[cfg(feature = "cache")]
        (
            "cached",
            ArrayCached::new(
                array.clone(),
                AsyncChunkCachePartialDecoder::new_chunk_limit(1),
            )
            .async_partial_encoder(&case.chunk_indices, &Resources::default())
            .await?,
        ),
    ];
    for (name, encoder) in encoders {
        let grids = encoder
            .local_subchunk_grids(&CodecOptions::default(), &Resources::default())
            .await?;
        assert_eq!(grids.len(), 1, "{name}: one subchunk level");
        case.assert_local_grid(grids[0].as_ref());
        case.assert_local_grid(
            encoder
                .local_subchunk_grid(&CodecOptions::default(), &Resources::default())
                .await?
                .as_ref(),
        );
    }
    Ok(())
}

/// A cache only exposes subchunks if it caches something that can still resolve them.
#[cfg(feature = "cache")]
async fn check_cache<C: AsyncChunkCacheTraits + 'static>(
    case: &Case,
    array: &Arc<Array<MemoryStore>>,
    cache: C,
    expect_subchunks: bool,
) -> TestResult {
    let cached = ArrayCached::new(array.clone(), cache);
    let grid = cached
        .async_local_subchunk_grid(&case.chunk_indices, &Resources::default())
        .await?;
    if expect_subchunks {
        case.assert_local_grid(grid.as_ref());
    } else {
        assert!(grid.is_none());
    }
    Ok(())
}

#[cfg(feature = "cache")]
#[tokio::test]
async fn async_local_subchunk_grid_via_chunk_caches() -> TestResult {
    let case = plain_sharding();
    let array = build(&case).await?;

    // A partial decoder cache holds the decoder itself, and an encoded cache wraps a synchronous
    // decoder over the cached encoded chunk, so both keep subchunks visible. A decoded cache holds
    // decoded chunk bytes, which cannot resolve subchunks.
    check_cache(
        &case,
        &array,
        AsyncChunkCachePartialDecoder::new_chunk_limit(1),
        true,
    )
    .await?;
    check_cache(
        &case,
        &array,
        AsyncChunkCacheEncoded::new_chunk_limit(1),
        true,
    )
    .await?;
    check_cache(
        &case,
        &array,
        AsyncChunkCacheDecoded::new_chunk_limit(1),
        false,
    )
    .await
}

#[tokio::test]
async fn async_local_subchunk_grid_absent_with_array_partial_decoder_cache() -> TestResult {
    // `vlen-utf8` does not support partial decoding, so the codec chain inserts an
    // `ArrayPartialDecoderCache` at the top of the partial decoder chain.
    let store = Arc::new(MemoryStore::new());
    let array =
        ArrayBuilder::new(vec![4], vec![4], data_type::string(), "").build(store, "/array")?;
    array
        .async_store_chunk(&[0], vec!["a", "bb", "ccc", "dddd"], &Resources::default())
        .await?;

    let partial_decoder = array
        .async_partial_decoder(&[0], &Resources::default())
        .await?;
    assert!(partial_decoder.supports_partial_decode());
    assert!(
        partial_decoder
            .local_subchunk_grids(&CodecOptions::default(), &Resources::default())
            .await?
            .is_empty()
    );
    assert!(
        array
            .async_local_subchunk_grid(&[0], &Resources::default())
            .await?
            .is_none()
    );
    Ok(())
}

#[tokio::test]
async fn async_local_subchunk_grids_preserves_hierarchy_depth_with_numcodecs_packbits() -> TestResult
{
    use subchunk_grid_cases::nz;
    use zarrs::array::FillValue;
    use zarrs::array::codec::NumcodecsPackBitsCodec;
    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;

    let store = Arc::new(MemoryStore::new());
    let sharding = ShardingCodecBuilder::new(vec![nz(3)], &data_type::uint8()).build_arc();
    let mut builder = ArrayBuilder::new(
        vec![4, 4],
        vec![4, 4],
        data_type::bool(),
        FillValue::from(true),
    );
    builder.array_to_array_codecs(vec![Arc::new(NumcodecsPackBitsCodec)]);
    builder.array_to_bytes_codec(sharding);
    let array = builder.build(store, "/array")?;
    array
        .async_store_chunk(&[0, 0], vec![false; 16], &Resources::default())
        .await?;

    let partial_decoder = array
        .async_partial_decoder(&[0, 0], &Resources::default())
        .await?;
    let grids = partial_decoder
        .local_subchunk_grids(&CodecOptions::default(), &Resources::default())
        .await?;
    assert!(matches!(grids.as_slice(), [None]));
    assert!(
        array
            .async_local_subchunk_grid(&[0, 0], &Resources::default())
            .await?
            .is_none()
    );
    Ok(())
}
