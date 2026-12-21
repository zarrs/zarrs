#![allow(missing_docs)]

//! Chunk-local subchunk grid propagation through codec partial decoders/encoders.

use zarrs::array::Resources;
mod subchunk_grid_cases;

use std::error::Error;
use std::sync::Arc;

use subchunk_grid_cases::{Case, cases, plain_sharding};
use zarrs::array::cache::{
    SyncChunkCacheDecoded, SyncChunkCacheEncoded, SyncChunkCachePartialDecoder,
    SyncChunkCacheTraits,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayCached, CodecOptions, SyncArrayPartialEncoderTraits, data_type,
};
use zarrs::storage::store::MemoryStore;

type TestResult = Result<(), Box<dyn Error>>;

/// Build the array for `case` in a fresh store, with the chunk under test written.
fn build(case: &Case) -> Result<Arc<Array<MemoryStore>>, Box<dyn Error>> {
    let store = Arc::new(MemoryStore::default());
    let array = case.builder().build_arc(store, "/array")?;
    array.store_chunk(
        &case.chunk_indices,
        case.zero_chunk_bytes(),
        &Resources::default(),
    )?;
    Ok(array)
}

#[cfg(feature = "transpose")]
#[test]
fn chain_uses_the_forwarded_decoders_target_transform() -> TestResult {
    use subchunk_grid_cases::DefaultPartialTransposeCodec;
    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs::array::ArraySubset;
    use zarrs::array::codec::TransposeOrder;
    use zarrs_codec::ArrayBytesFixedDisjointView;

    let mut case = cases()
        .into_iter()
        .find(|case| case.name == "default_partial_transpose")
        .unwrap();
    let codec = Arc::new(DefaultPartialTransposeCodec::new(TransposeOrder::new(&[
        1, 0,
    ])?));
    case.codec = Some(codec.clone());
    let array = case.builder().build(Arc::new(MemoryStore::new()), "/")?;
    let resources = Resources::default();
    let count = case.chunk_shape.iter().product::<u64>();
    let values: Vec<u16> = (0..count).map(|i| u16::try_from(i).unwrap()).collect();
    array.store_chunk(&case.chunk_indices, values.as_slice(), &resources)?;
    codec.calls().take();
    let mut output = vec![0u16; values.len()];
    // SAFETY: the target has exclusive access to the entire output.
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(
            UnsafeCellSlice::new(bytemuck::cast_slice_mut::<_, u8>(&mut output)),
            2,
            &case.chunk_shape,
            ArraySubset::new_with_shape(case.chunk_shape.clone()),
        )?
    };
    array.retrieve_chunk_into(&case.chunk_indices, &mut view.into(), &resources)?;
    assert_eq!(output, values);
    let calls = codec.calls().take();
    assert!(
        calls.encoded_target >= 1,
        "target transform used: {calls:?}"
    );
    assert_eq!(calls.decode_into_direct, 0, "no direct decode: {calls:?}");
    assert_eq!(calls.decode, 0, "no decode-and-copy fallback: {calls:?}");
    Ok(())
}

#[test]
fn local_subchunk_grid_propagates_through_partial_decoders() -> TestResult {
    for case in cases() {
        let array = build(&case)?;
        let grid = array.local_subchunk_grid(&case.chunk_indices, &Resources::default())?;
        case.assert_local_grid(grid.as_ref());

        // There is only one level of subchunking, so the next level down is absent.
        assert!(
            array
                .local_subchunk_grid_at_level(1, &case.chunk_indices, &Resources::default())?
                .is_none(),
            "{}: expected no second subchunk level",
            case.name
        );

        // The partial decoder under test also has to report the decoded data type, and whether
        // the chunk it was created for exists.
        let written = array.partial_decoder(&case.chunk_indices, &Resources::default())?;
        assert_eq!(written.data_type(), &case.data_type, "{}", case.name);
        assert!(written.exists()?, "{}: written chunk exists", case.name);

        let unwritten = array.partial_decoder(&case.absent_chunk_indices, &Resources::default())?;
        assert_eq!(unwritten.data_type(), &case.data_type, "{}", case.name);
        assert!(
            !unwritten.exists()?,
            "{}: unwritten chunk does not exist",
            case.name
        );
    }
    Ok(())
}

#[test]
fn local_subchunk_grid_exposed_by_partial_encoders() -> TestResult {
    let case = plain_sharding();
    let array = build(&case)?;
    let cached = ArrayCached::new(
        array.clone(),
        SyncChunkCachePartialDecoder::new_chunk_limit(1),
    );

    let encoders: [(&str, Arc<dyn SyncArrayPartialEncoderTraits>); 2] = [
        (
            "sharding",
            array.partial_encoder(&case.chunk_indices, &Resources::default())?,
        ),
        (
            "cached",
            cached.partial_encoder(&case.chunk_indices, &Resources::default())?,
        ),
    ];
    for (name, encoder) in encoders {
        let grids =
            encoder.local_subchunk_grids(&CodecOptions::default(), &Resources::default())?;
        assert_eq!(grids.len(), 1, "{name}: one subchunk level");
        case.assert_local_grid(grids[0].as_ref());
        case.assert_local_grid(
            encoder
                .local_subchunk_grid(&CodecOptions::default(), &Resources::default())?
                .as_ref(),
        );
    }
    Ok(())
}

/// A cache only exposes subchunks if it caches something that can still resolve them.
fn check_cache<C: SyncChunkCacheTraits + 'static>(
    case: &Case,
    array: &Arc<Array<MemoryStore>>,
    cache: C,
    expect_subchunks: bool,
) -> TestResult {
    let cached = ArrayCached::new(array.clone(), cache);
    let grid = cached.local_subchunk_grid(&case.chunk_indices, &Resources::default())?;
    if expect_subchunks {
        case.assert_local_grid(grid.as_ref());
    } else {
        assert!(grid.is_none());
    }
    Ok(())
}

#[test]
fn local_subchunk_grid_via_chunk_caches() -> TestResult {
    let case = plain_sharding();
    let array = build(&case)?;

    // A partial decoder cache holds the decoder itself, and an encoded cache builds one over the
    // cached encoded chunk, so both keep subchunks visible. A decoded cache holds decoded chunk
    // bytes, which cannot resolve subchunks.
    check_cache(
        &case,
        &array,
        SyncChunkCachePartialDecoder::new_chunk_limit(1),
        true,
    )?;
    check_cache(
        &case,
        &array,
        SyncChunkCacheEncoded::new_chunk_limit(1),
        true,
    )?;
    check_cache(
        &case,
        &array,
        SyncChunkCacheDecoded::new_chunk_limit(1),
        false,
    )
}

#[test]
fn local_subchunk_grid_absent_with_array_partial_decoder_cache() -> TestResult {
    // `vlen-utf8` does not support partial decoding, so the codec chain inserts an
    // `ArrayPartialDecoderCache` at the top of the partial decoder chain.
    let store = Arc::new(MemoryStore::default());
    let array =
        ArrayBuilder::new(vec![4], vec![4], data_type::string(), "").build(store, "/array")?;
    array.store_chunk(&[0], vec!["a", "bb", "ccc", "dddd"], &Resources::default())?;

    let partial_decoder = array.partial_decoder(&[0], &Resources::default())?;
    assert!(partial_decoder.supports_partial_decode());
    assert!(
        partial_decoder
            .local_subchunk_grids(&CodecOptions::default(), &Resources::default())?
            .is_empty()
    );
    assert!(
        array
            .local_subchunk_grid(&[0], &Resources::default())?
            .is_none()
    );
    Ok(())
}

#[test]
fn local_subchunk_grids_preserves_hierarchy_depth_with_numcodecs_packbits() -> TestResult {
    use subchunk_grid_cases::nz;
    use zarrs::array::FillValue;
    use zarrs::array::codec::NumcodecsPackBitsCodec;
    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;

    let store = Arc::new(MemoryStore::default());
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
    array.store_chunk(&[0, 0], vec![false; 16], &Resources::default())?;

    let partial_decoder = array.partial_decoder(&[0, 0], &Resources::default())?;
    let grids =
        partial_decoder.local_subchunk_grids(&CodecOptions::default(), &Resources::default())?;
    assert!(matches!(grids.as_slice(), [None]));
    assert!(
        array
            .local_subchunk_grid(&[0, 0], &Resources::default())?
            .is_none()
    );
    Ok(())
}
