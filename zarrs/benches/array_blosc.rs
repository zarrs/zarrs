//! Benchmark the `blosc` codec in various configurations.
#![allow(missing_docs)]

use std::sync::Arc;
use zarrs::array::Resources;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use zarrs::array::ArrayBytes;
use zarrs::array::codec::BloscCodec;
use zarrs::metadata_ext::codec::blosc::{BloscCompressionLevel, BloscCompressor, BloscShuffleMode};

fn array_blosc_write_all(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_blosc_write_all");
    for size in &[128u64, 256u64, 512u64] {
        let num_elements: u64 = size * size * size;
        group.throughput(Throughput::Bytes(num_elements));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            b.iter(|| {
                let store = zarrs::storage::store::MemoryStore::new();
                let array = zarrs::array::ArrayBuilder::new(
                    vec![size; 3],
                    vec![32; 3],
                    zarrs::array::data_type::uint8(),
                    0u8,
                )
                .bytes_to_bytes_codecs(vec![Arc::new(
                    BloscCodec::new(
                        BloscCompressor::BloscLZ,
                        BloscCompressionLevel::try_from(9).unwrap(),
                        None,
                        BloscShuffleMode::BitShuffle,
                        Some(2),
                    )
                    .unwrap(),
                )])
                .build(store.into(), "/")
                .unwrap();
                let data = vec![1u8; num_elements.try_into().unwrap()];
                let subset = zarrs::array::ArraySubset::new_with_shape(vec![size; 3]);
                array
                    .store_array_subset(&subset, &data, &Resources::default())
                    .unwrap();
            });
        });
    }
    group.finish();
}

fn array_blosc_read_all(c: &mut Criterion) {
    let mut group = c.benchmark_group("array_blosc_read_all");
    for size in &[128u64, 256u64, 512u64] {
        let num_elements: u64 = size * size * size;
        group.throughput(Throughput::Bytes(num_elements));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            // Write the data
            let store = zarrs::storage::store::MemoryStore::new();
            let array = zarrs::array::ArrayBuilder::new(
                vec![size; 3],
                vec![32; 3],
                zarrs::array::data_type::uint8(),
                0u8,
            )
            .bytes_to_bytes_codecs(vec![Arc::new(
                BloscCodec::new(
                    BloscCompressor::BloscLZ,
                    BloscCompressionLevel::try_from(9).unwrap(),
                    None,
                    BloscShuffleMode::BitShuffle,
                    Some(2),
                )
                .unwrap(),
            )])
            .build(store.into(), "/")
            .unwrap();
            let data = vec![1u8; num_elements.try_into().unwrap()];
            let subset = zarrs::array::ArraySubset::new_with_shape(vec![size; 3]);
            array
                .store_array_subset(&subset, &data, &Resources::default())
                .unwrap();

            // Benchmark reading the data
            b.iter(|| {
                let _bytes: ArrayBytes = array
                    .retrieve_array_subset(&subset, &Resources::default())
                    .unwrap();
            });
        });
    }
    group.finish();
}

/// Partial reads of one 1024 x 2048 `float32` chunk, of which each row spans less than one Blosc block.
fn array_blosc_partial_read(c: &mut Criterion) {
    use zarrs::array::{ArraySubset, CodecOptions};

    let mut group = c.benchmark_group("array_blosc_partial_read");
    let shape = vec![1024u64, 2048];
    let array = zarrs::array::ArrayBuilder::new(
        shape.clone(),
        shape.clone(),
        zarrs::array::data_type::float32(),
        0.0f32,
    )
    .bytes_to_bytes_codecs(vec![Arc::new(
        BloscCodec::new(
            BloscCompressor::Zstd,
            BloscCompressionLevel::try_from(5).unwrap(),
            None,
            BloscShuffleMode::Shuffle,
            Some(4),
        )
        .unwrap(),
    )])
    .build(Arc::new(zarrs::storage::store::MemoryStore::new()), "/")
    .unwrap();
    let data: Vec<f32> = (0..1024 * 2048).map(|i| (i / 7) as f32).collect();
    array
        .store_chunk(&[0, 0], data, &zarrs::array::Resources::default())
        .unwrap();
    let resources = zarrs::array::Resources::default();
    let decoder = array.partial_decoder(&[0, 0], &resources).unwrap();
    for (region, subset) in [
        ("element", ArraySubset::new_with_ranges(&[512..513, 7..8])),
        ("column", ArraySubset::new_with_ranges(&[0..1024, 7..8])),
        (
            "square",
            ArraySubset::new_with_ranges(&[400..500, 400..500]),
        ),
    ] {
        group.bench_function(BenchmarkId::new("one_shot", region), |b| {
            b.iter(|| {
                let _: zarrs::array::ArrayBytes = array
                    .retrieve_partial_chunk(&[0, 0], &subset, &resources)
                    .unwrap();
            });
        });
        group.bench_function(BenchmarkId::new("partial_decoder", region), |b| {
            b.iter(|| {
                decoder
                    .partial_decode(&subset, &CodecOptions::default(), &resources)
                    .unwrap()
                    .into_owned()
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    array_blosc_write_all,
    array_blosc_read_all,
    array_blosc_partial_read
);
criterion_main!(benches);
