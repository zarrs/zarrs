//! Partial encodes that leave fewer encoded subchunks must not shrink a shard below its existing length.
//!
//! A shard is never truncated by a partial encode, so a shard with a trailing index that ended before the existing shard would leave the old index as the suffix that readers decode.
#![allow(missing_docs)]

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::ShardingCodecBuilder;
use zarrs::array::{Array, ArrayBuilder, ArrayBytes, ArraySubset, Resources, data_type};
use zarrs::metadata_ext::codec::sharding::ShardingIndexLocation;
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{
    CowBytes, OffsetBytesIterator, PartialValues, StorageError, StoreKey, StorePrefix,
    SyncMaybePartialValues, SyncReadableStorageTraits, SyncWritableStorageTraits,
};
use zarrs_codec::{CodecOptions, UnboundArrayToBytesCodecTraits};
use zarrs_filesystem::FilesystemStore;

/// A [`MemoryStore`] that does not report the size of a value with partial reads.
struct UnreportedSizeStore(MemoryStore);

impl SyncReadableStorageTraits for UnreportedSizeStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
        let partial = SyncReadableStorageTraits::get_partial_many(&self.0, key, byte_ranges)?;
        Ok(partial.map(|partial| PartialValues::new(partial.values)))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        SyncReadableStorageTraits::size_key(&self.0, key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl SyncWritableStorageTraits for UnreportedSizeStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set(&self.0, key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        SyncWritableStorageTraits::set_partial_many(&self.0, key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase(&self.0, key)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        SyncWritableStorageTraits::erase_prefix(&self.0, prefix)
    }

    fn flush(&self) -> Result<(), StorageError> {
        SyncWritableStorageTraits::flush(&self.0)
    }

    fn supports_set_partial(&self) -> bool {
        true
    }
}

/// Arrays of one shard with three subchunks of two elements, optionally followed by a `crc32c` codec.
fn arrays<TStorage: ?Sized>(
    store: &Arc<TStorage>,
) -> Vec<(ShardingIndexLocation, bool, Array<TStorage>)> {
    let mut arrays = vec![];
    #[cfg(feature = "crc32c")]
    let crc32c_variants: &[bool] = &[false, true];
    #[cfg(not(feature = "crc32c"))]
    let crc32c_variants: &[bool] = &[false];

    for location in [ShardingIndexLocation::Start, ShardingIndexLocation::End] {
        for &crc32c in crc32c_variants {
            let codec: Arc<dyn UnboundArrayToBytesCodecTraits> =
                ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap()], &data_type::uint8())
                    .index_location(location)
                    .build_arc();
            let mut builder = ArrayBuilder::new(vec![6], vec![6], data_type::uint8(), 0u8);
            builder.array_to_bytes_codec(codec);
            #[cfg(feature = "crc32c")]
            if crc32c {
                builder
                    .bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::Crc32cCodec::new())]);
            }
            let path = format!("/{location:?}_{crc32c}");
            arrays.push((
                location,
                crc32c,
                builder.build(store.clone(), &path).unwrap(),
            ));
        }
    }
    arrays
}

/// Fill all subchunks, then empty the last subchunk and then the middle subchunk.
fn updates() -> [(ArraySubset, Vec<u8>); 3] {
    [
        (
            ArraySubset::new_with_ranges(&[0..6]),
            vec![1, 2, 3, 4, 5, 6],
        ),
        (ArraySubset::new_with_ranges(&[4..6]), vec![0, 0]),
        (ArraySubset::new_with_ranges(&[2..4]), vec![0, 0]),
    ]
}

const EXPECTED: [u8; 6] = [1, 2, 0, 0, 0, 0];

/// `reports_size` is whether `store` reports the size of a value with partial reads.
fn run_shrinking_matrix_sync<TStorage>(store_name: &str, store: Arc<TStorage>, reports_size: bool)
where
    TStorage: zarrs::storage::SyncReadableWritableStorageTraits + 'static,
{
    let perf = Arc::new(PerformanceMetricsStorageAdapter::new(store));
    for (location, crc32c, array) in arrays(&perf) {
        for reuse_encoder in [false, true] {
            array.erase_chunk(&[0]).unwrap();
            perf.reset();
            let mut encoder = array.partial_encoder(&[0], &Resources::default()).unwrap();
            for (subset, bytes) in updates() {
                if !reuse_encoder {
                    encoder = array.partial_encoder(&[0], &Resources::default()).unwrap();
                }
                encoder
                    .partial_encode(
                        &subset,
                        &ArrayBytes::new_flen(bytes),
                        &CodecOptions::default(),
                        &Resources::default(),
                    )
                    .unwrap();
            }
            // Fresh encoders of a trailing-index shard need the size of an existing shard, which they
            // only query if the suffix read of the index does not report it.
            let expected_size_queries = if location == ShardingIndexLocation::End
                && !crc32c
                && !reuse_encoder
                && !reports_size
            {
                updates().len() - 1
            } else {
                0
            };
            assert_eq!(
                perf.size_queries(),
                expected_size_queries,
                "{store_name} {location:?} crc32c={crc32c} reuse={reuse_encoder}: unexpected size queries"
            );
            assert_eq!(
                array
                    .retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                    .unwrap_or_else(|err| {
                        panic!("{store_name} {location:?} {crc32c} {reuse_encoder}: {err}")
                    }),
                EXPECTED,
                "{store_name} {location:?} {crc32c} {reuse_encoder}"
            );
        }
    }
}

#[test]
#[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
fn partial_encode_shrinking_shard_memory() {
    run_shrinking_matrix_sync("memory", Arc::new(MemoryStore::new()), true);
}

#[test]
#[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
fn partial_encode_shrinking_shard_unreported_size() {
    let store = Arc::new(UnreportedSizeStore(MemoryStore::new()));
    run_shrinking_matrix_sync("unreported size", store, false);
}

#[test]
#[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
fn partial_encode_shrinking_shard_filesystem() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    run_shrinking_matrix_sync("filesystem", store, true);
}

#[cfg(feature = "async")]
mod r#async {
    use super::*;
    use zarrs::storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use zarrs::storage::{
        AsyncMaybePartialValues, AsyncReadableStorageTraits, AsyncWritableStorageTraits,
    };

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for UnreportedSizeStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
            let partial =
                AsyncReadableStorageTraits::get_partial_many(&self.0, key, byte_ranges).await?;
            Ok(partial.map(|partial| PartialValues::new(partial.values)))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            AsyncReadableStorageTraits::size_key(&self.0, key).await
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for UnreportedSizeStore {
        async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::set(&self.0, key, value).await
        }

        async fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::set_partial_many(&self.0, key, offset_values).await
        }

        async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase(&self.0, key).await
        }

        async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase_prefix(&self.0, prefix).await
        }

        async fn flush(&self) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::flush(&self.0).await
        }

        fn supports_set_partial(&self) -> bool {
            true
        }
    }

    struct TokioSpawnBlocking;

    impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
        async fn spawn_blocking<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            tokio::task::spawn_blocking(f).await.unwrap()
        }
    }

    async fn run_shrinking_matrix_async<TStorage>(
        store_name: &str,
        store: Arc<TStorage>,
        reports_size: bool,
    ) where
        TStorage: zarrs::storage::AsyncReadableWritableStorageTraits + 'static,
    {
        let perf = Arc::new(PerformanceMetricsStorageAdapter::new(store));
        for (location, crc32c, array) in arrays(&perf) {
            for reuse_encoder in [false, true] {
                array.async_erase_chunk(&[0]).await.unwrap();
                perf.reset();
                let mut encoder = array
                    .async_partial_encoder(&[0], &Resources::default())
                    .await
                    .unwrap();
                for (subset, bytes) in updates() {
                    if !reuse_encoder {
                        encoder = array
                            .async_partial_encoder(&[0], &Resources::default())
                            .await
                            .unwrap();
                    }
                    encoder
                        .partial_encode(
                            &subset,
                            &ArrayBytes::new_flen(bytes),
                            &CodecOptions::default(),
                            &Resources::default(),
                        )
                        .await
                        .unwrap();
                }
                // Fresh encoders of a trailing-index shard need the size of an existing shard, which they
                // only query if the suffix read of the index does not report it.
                let expected_size_queries = if location == ShardingIndexLocation::End
                    && !crc32c
                    && !reuse_encoder
                    && !reports_size
                {
                    updates().len() - 1
                } else {
                    0
                };
                assert_eq!(
                    perf.size_queries(),
                    expected_size_queries,
                    "{store_name} {location:?} crc32c={crc32c} reuse={reuse_encoder}: unexpected size queries"
                );
                assert_eq!(
                    array
                        .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                        .await
                        .unwrap_or_else(|err| {
                            panic!("{store_name} {location:?} {crc32c} {reuse_encoder}: {err}")
                        }),
                    EXPECTED,
                    "{store_name} {location:?} {crc32c} {reuse_encoder}"
                );
            }
        }
    }

    #[tokio::test]
    #[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
    async fn async_partial_encode_shrinking_shard_memory() {
        run_shrinking_matrix_async("memory", Arc::new(MemoryStore::new()), true).await;
    }

    #[tokio::test]
    #[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
    async fn async_partial_encode_shrinking_shard_unreported_size() {
        let store = Arc::new(UnreportedSizeStore(MemoryStore::new()));
        run_shrinking_matrix_async("unreported size", store, false).await;
    }

    #[tokio::test]
    #[ignore = "partial encoding can leave a shrunk shard unreadable"] // FIXME
    async fn async_partial_encode_shrinking_shard_filesystem() {
        let dir = tempfile::tempdir().unwrap();
        let fs = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let store = Arc::new(SyncToAsyncStorageAdapter::new(fs, TokioSpawnBlocking));
        run_shrinking_matrix_async("filesystem", store, true).await;
    }

    #[cfg(feature = "crc32c")]
    #[tokio::test]
    #[ignore = "partial encoding reads the shard more than once"] // FIXME
    async fn async_partial_encode_crc32c_reads() {
        let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            MemoryStore::new(),
        )));
        for (location, crc32c, array) in arrays(&store) {
            if !crc32c {
                continue;
            }
            let [(subset, bytes), ..] = updates();
            array
                .async_partial_encoder(&[0], &Resources::default())
                .await
                .unwrap()
                .partial_encode(
                    &subset,
                    &ArrayBytes::new_flen(bytes),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .unwrap();

            store.reset();
            array
                .async_partial_encoder(&[0], &Resources::default())
                .await
                .unwrap()
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[3..4]),
                    &ArrayBytes::new_flen(vec![9]),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .unwrap();
            assert_eq!(store.reads(), 1, "{location:?}: {} reads", store.reads());
            assert_eq!(store.size_queries(), 0, "{location:?}");
            assert_eq!(
                array
                    .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                    .await
                    .unwrap(),
                [1, 2, 3, 9, 5, 6],
                "{location:?}"
            );

            // Overwriting every subchunk reads nothing when replacing the whole chunk.
            store.reset();
            array
                .async_partial_encoder(&[0], &Resources::default())
                .await
                .unwrap()
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[0..6]),
                    &ArrayBytes::new_flen(vec![6, 5, 4, 3, 2, 1]),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .await
                .unwrap();
            assert_eq!(store.reads(), 0, "{location:?}");
            assert_eq!(store.size_queries(), 0, "{location:?}");
            assert_eq!(
                array
                    .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                    .await
                    .unwrap(),
                [6, 5, 4, 3, 2, 1],
                "{location:?}"
            );
        }
    }
}

/// A partial encode behind `crc32c` replaces the shard in a single read (and zero reads when
/// overwriting the whole shard), without querying its size.
#[cfg(feature = "crc32c")]
#[test]
#[ignore = "partial encoding reads the shard more than once"] // FIXME
fn partial_encode_crc32c_reads() {
    let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
        MemoryStore::new(),
    )));
    for (location, crc32c, array) in arrays(&store) {
        if !crc32c {
            continue;
        }
        let [(subset, bytes), ..] = updates();
        array
            .partial_encoder(&[0], &Resources::default())
            .unwrap()
            .partial_encode(
                &subset,
                &ArrayBytes::new_flen(bytes),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();

        // Update the middle subchunk, which straddles the update, and keep the others.
        store.reset();
        array
            .partial_encoder(&[0], &Resources::default())
            .unwrap()
            .partial_encode(
                &ArraySubset::new_with_ranges(&[3..4]),
                &ArrayBytes::new_flen(vec![9]),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        assert_eq!(store.reads(), 1, "{location:?}: {} reads", store.reads());
        assert_eq!(store.size_queries(), 0, "{location:?}");
        assert_eq!(
            array
                .retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .unwrap(),
            [1, 2, 3, 9, 5, 6],
            "{location:?}"
        );

        // Overwriting every subchunk reads nothing when replacing the whole chunk.
        store.reset();
        array
            .partial_encoder(&[0], &Resources::default())
            .unwrap()
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..6]),
                &ArrayBytes::new_flen(vec![6, 5, 4, 3, 2, 1]),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        assert_eq!(store.reads(), 0, "{location:?}");
        assert_eq!(store.size_queries(), 0, "{location:?}");
        assert_eq!(
            array
                .retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                .unwrap(),
            [6, 5, 4, 3, 2, 1],
            "{location:?}"
        );
    }
}
