//! Read only the parts of a sparse array where the writer could have stored chunks.
//!
//! Each missing chunk can still cost a filesystem lookup. If the application knows
//! the extent of each layer, visit just the chunks intersecting those extents.
//! The bounds must cover every stored chunk for the version being read, including
//! any explicitly stored fill chunks. Update them with the data or scan the full
//! grid if that guarantee is unavailable.

use std::error::Error;
use std::sync::Arc;

use zarrs::array::{ArrayBuilder, ArraySubset, Resources, data_type};
use zarrs::filesystem::SyncFilesystemStore;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;

fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
        SyncFilesystemStore::new(dir.path())?,
    )));
    let resources = Resources::default();
    let array = ArrayBuilder::new(vec![80, 80, 2], vec![4, 4, 1], data_type::uint8(), 0u8)
        .build(store.clone(), "/")?;
    array.store_metadata()?;
    array.store_chunk(&[1, 2, 0], &[1u8; 16], &resources)?;
    array.store_chunk(&[2, 3, 0], &[2u8; 16], &resources)?;
    array.store_chunk(&[9, 7, 1], &[3u8; 16], &resources)?;

    // Application-provided bounds in element coordinates, one per layer.
    let extents = [
        ArraySubset::from([4..12, 8..16, 0..1]),
        ArraySubset::from([36..40, 28..32, 1..2]),
    ];
    let scan = |regions: &[ArraySubset]| -> Result<_, Box<dyn Error>> {
        store.reset();
        let mut stored = Vec::new();
        for region in regions {
            let chunks = array
                .chunks_in_array_subset(region)?
                .ok_or("cannot determine intersecting chunks")?;
            for index in chunks.indices() {
                // A bounding box can still contain holes. Propagate read errors.
                if let Some(chunk) =
                    array.retrieve_chunk_if_exists::<Vec<u8>>(&index, &resources)?
                {
                    stored.push((index, chunk));
                }
            }
        }
        Ok((stored, store.reads()))
    };

    let (stored, reads) = scan(&extents)?;

    // Verify against a full scan for this small example.
    let (all, full_reads) = scan(&[
        ArraySubset::from([0..80, 0..80, 0..1]),
        ArraySubset::from([0..80, 0..80, 1..2]),
    ])?;
    println!(
        "Found {} stored chunks in {reads} lookups (full scan: {full_reads})",
        stored.len()
    );
    assert_eq!(stored, all);
    assert_eq!(stored.len(), 3);
    assert_eq!((reads, full_reads), (5, 800));
    Ok(())
}

#[test]
fn bounded_scan_matches_full_scan() -> Result<(), Box<dyn Error>> {
    main()
}
