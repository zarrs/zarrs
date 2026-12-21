//! Compare full-grid and bounded scans of the same sparse filesystem array.
//!
//! The benchmark parameter is the percentage of stored chunks in a 20 × 20 × 10 grid.
//! Run with `cargo bench -p zarrs --bench sparse_array_read`.
//! Each layer has one known rectangle of stored chunks. Both scans visit the stored
//! chunks in the same order. Setup and verification are outside the timed loop.

use std::sync::Arc;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use zarrs::array::{ArrayBuilder, ArraySubset, Resources, data_type};
use zarrs::filesystem::SyncFilesystemStore;

/// Move the rectangle within a 20 × 20 chunk grid from one layer to the next.
fn layers(rows: u64, cols: u64) -> Vec<ArraySubset> {
    (0..10)
        .map(|z| {
            let y = (3 * z) % (21 - rows);
            let x = (7 * z) % (21 - cols);
            ArraySubset::from([y..y + rows, x..x + cols, z..z + 1])
        })
        .collect()
}

fn sparse_array_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse_array_read");
    let resources = Resources::default();
    let full = layers(20, 20);
    for (percent, rows, cols) in [(0, 0, 0), (1, 2, 2), (5, 4, 5), (50, 10, 20), (100, 20, 20)] {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(SyncFilesystemStore::new(dir.path()).unwrap());
        let array = ArrayBuilder::new(vec![320, 320, 10], vec![16, 16, 1], data_type::uint8(), 0u8)
            .bytes_to_bytes_codecs(vec![])
            .build(store, "/layer")
            .unwrap();
        array.store_metadata().unwrap();

        let bounds = layers(rows, cols);
        let mut expected = Vec::new();
        for layer in &bounds {
            for index in layer.indices() {
                let value = u8::try_from(index.iter().sum::<u64>() + 1).unwrap();
                let chunk = vec![value; 16 * 16];
                array
                    .store_chunk(&index, chunk.as_slice(), &resources)
                    .unwrap();
                expected.push((index, chunk));
            }
        }
        assert_eq!(expected.len(), 40 * percent);

        let scan = |layers: &[ArraySubset]| {
            let mut stored = Vec::with_capacity(expected.len());
            for layer in layers {
                for index in layer.indices() {
                    if let Some(chunk) = array
                        .retrieve_chunk_if_exists::<Vec<u8>>(&index, &resources)
                        .unwrap()
                    {
                        stored.push((index, chunk));
                    }
                }
            }
            stored
        };
        for (name, regions) in [("full", &full), ("bounded", &bounds)] {
            assert_eq!(scan(regions), expected);
            group.bench_function(BenchmarkId::new(name, percent), |b| {
                b.iter(|| scan(regions));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, sparse_array_read);
criterion_main!(benches);
