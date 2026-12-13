#![allow(missing_docs)]

//! Chunk-local subchunk grids of missing shards behind array-to-array codecs.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use zarrs::array::codec::{
    CodecChain, ShardingCodecBuilder, SyncPlannedArrayPartialEncoder, TransposeCodec,
    TransposeOrder,
};
use zarrs::array::{
    ArraySubset, FillValue, PlannedArrayPartialDecoder, Resources,
    SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, data_type,
};
use zarrs_chunk_grid::ChunkGrid;
use zarrs_codec::{ArrayBytes, ArrayToBytesCodecTraits, BytesToBytesCodec, CodecOptions};

/// The decoded shard shape; transposed to an encoded `[4, 6]` shard of `[2, 3]` subchunks.
const SHAPE: [u64; 2] = [6, 4];

type Geometry = Vec<Option<(Vec<u64>, Vec<u64>, Vec<Vec<NonZeroU64>>)>>;

fn geometry(grids: &[Option<ChunkGrid>]) -> Geometry {
    grids
        .iter()
        .map(|grid| {
            grid.as_ref().map(|grid| {
                let edges = (0..grid.dimensionality())
                    .map(|dim| grid.chunk_edge_lengths(dim).unwrap())
                    .collect();
                (
                    grid.array_shape().to_vec(),
                    grid.grid_shape().to_vec(),
                    edges,
                )
            })
        })
        .collect()
}

fn shape() -> Vec<NonZeroU64> {
    SHAPE.map(|s| NonZeroU64::new(s).unwrap()).to_vec()
}

fn chain(bytes_to_bytes: Vec<BytesToBytesCodec>) -> Arc<dyn ArrayToBytesCodecTraits> {
    let data_type = data_type::uint16();
    let subchunk_shape = [2, 3].map(|s| NonZeroU64::new(s).unwrap()).to_vec();
    CodecChain::new(
        vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))],
        ShardingCodecBuilder::new(subchunk_shape, &data_type).build_arc(),
        bytes_to_bytes,
    )
    .with_context(
        data_type,
        Some(FillValue::from(0u16)),
        &zarrs_codec::CodecSpecificOptions::default(),
    )
    .unwrap()
}

/// The subchunk grids of a decoder prepared over `handle`.
fn prepared_grids(
    codec: &Arc<dyn ArrayToBytesCodecTraits>,
    handle: &Arc<Mutex<Option<Vec<u8>>>>,
) -> Geometry {
    let decoder = PlannedArrayPartialDecoder::prepare_sync(
        codec.clone(),
        handle.clone(),
        &shape(),
        &CodecOptions::default(),
        &Resources::default(),
    )
    .unwrap();
    geometry(
        &decoder
            .local_subchunk_grids(&CodecOptions::default(), &Resources::default())
            .unwrap(),
    )
}

fn uint16_bytes(elements: &[u16]) -> ArrayBytes<'static> {
    ArrayBytes::new_flen(
        elements
            .iter()
            .flat_map(|e| e.to_ne_bytes())
            .collect::<Vec<_>>(),
    )
}

/// The decoded `[3, 2]` subchunk grid of the `[6, 4]` shard.
fn expected() -> Geometry {
    let nz = |s: u64| NonZeroU64::new(s).unwrap();
    vec![Some((
        vec![6, 4],
        vec![2, 2],
        vec![vec![nz(3), nz(3)], vec![nz(2), nz(2)]],
    ))]
}

#[test]
fn missing_shard_grids_match_written_shard_grids() {
    let codec = chain(vec![]);
    let options = CodecOptions::default();
    let resources = Resources::default();
    let handle = Arc::new(Mutex::new(None::<Vec<u8>>));

    // Ordinary preparation of a missing shard.
    assert_eq!(prepared_grids(&codec, &handle), expected());

    // The cached encode state of a shard that is written with only the fill value, so it is missing.
    let encoder = SyncPlannedArrayPartialEncoder::new(codec.clone(), handle.clone(), &shape());
    let subset = ArraySubset::new_with_ranges(&[1..4, 0..3]);
    encoder
        .partial_encode(&subset, &uint16_bytes(&[0; 9]), &options, &resources)
        .unwrap();
    assert!(handle.lock().unwrap().is_none());
    assert_eq!(
        geometry(&encoder.local_subchunk_grids(&options, &resources).unwrap()),
        expected()
    );
    // The missing shard decodes to the fill value.
    assert_eq!(
        encoder
            .partial_decode(&subset, &options, &resources)
            .unwrap(),
        uint16_bytes(&[0; 9])
    );

    // The cached encode state and ordinary preparation of a written shard.
    encoder
        .partial_encode(
            &subset,
            &uint16_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            &options,
            &resources,
        )
        .unwrap();
    assert!(handle.lock().unwrap().is_some());
    assert_eq!(
        geometry(&encoder.local_subchunk_grids(&options, &resources).unwrap()),
        expected()
    );
    assert_eq!(prepared_grids(&codec, &handle), expected());
}

#[cfg(feature = "gzip")]
#[test]
fn missing_materialized_shard_grids_match_written_shard_grids() {
    // The shard is read whole to decompress it, so a missing shard is found in the preparation.
    let codec = chain(vec![Arc::new(
        zarrs::array::codec::GzipCodec::new(5).unwrap(),
    )]);
    let handle = Arc::new(Mutex::new(None::<Vec<u8>>));
    assert_eq!(prepared_grids(&codec, &handle), expected());

    let elements: Vec<u16> = (0..24).collect();
    let encoded = codec
        .encode(
            uint16_bytes(&elements),
            &shape(),
            &CodecOptions::default(),
            &zarrs_codec::ComputeResources::default(),
        )
        .unwrap();
    *handle.lock().unwrap() = Some(encoded.into_vec());
    assert_eq!(prepared_grids(&codec, &handle), expected());
}
