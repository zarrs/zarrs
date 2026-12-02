//! Chunk caching.
//!
//! `zarrs` supports the following types of chunk caches:
//! - [`ChunkCacheTypeDecoded`]: caches decoded chunks.
//!   - Preferred where decoding is expensive and memory is abundant.
//! - [`ChunkCacheTypeEncoded`]: caches encoded chunks.
//!   - Preferred where decoding is cheap and memory is scarce, provided that data is well compressed/sparse.
//! - [`SyncChunkCacheTypePartialDecoder`]: caches partial decoders.
#![cfg_attr(
    feature = "async",
    doc = "  - The asynchronous counterpart is [`AsyncChunkCacheTypePartialDecoder`]."
)]
//!   - Preferred where chunks are repeatedly *partially retrieved*.
//!   - Useful for retrieval of subchunks from sharded arrays, as the partial decoder caches shard indexes (but **not** subchunks).
//!   - Memory usage of this cache is highly dependent on the array codecs and whether the codec chain ([`Array::codecs`](super::Array::codecs)) ends up decoding entire chunks or caching intermediate representations during partial decoding.
//!
//! `zarrs` implements the chunk cache [`SyncChunkCache`], with an alias per chunk cache type:
//!  - [`SyncChunkCacheDecoded`]: a decoded chunk cache.
//!  - [`SyncChunkCacheEncoded`]: an encoded chunk cache.
//!  - [`SyncChunkCachePartialDecoder`]: a partial decoder chunk cache.
//!
//! Each holds a fixed number of chunks ([`SyncChunkCache::new_chunk_limit`]) or a fixed size in bytes
//! ([`SyncChunkCache::new_size_limit`]).
//!
//! `zarrs` consumers can create custom cache policies by implementing the [`SyncChunkCacheTraits`] trait.
//! Use a cache with [`ArrayCached`](super::ArrayCached) to perform cached array operations.
//! [`ArrayCached`](super::ArrayCached) accepts any [`SyncArrayCache`], which every [`SyncChunkCacheTraits`] is.
//!
//! With the `async` feature, [`ArrayCached`](super::ArrayCached) also supports asynchronous array
//! operations, which need an `AsyncChunkCacheTraits` rather than a [`SyncChunkCacheTraits`].
//! The `AsyncChunkCache` cache is the asynchronous counterpart of the cache above, with an
//! `AsyncChunkCache{Encoded,Decoded,PartialDecoder}` alias per chunk type.
//!
//! All of the above caches coalesce concurrent retrievals of an uncached chunk, so that a chunk is
//! fetched once no matter how many callers request it. If that retrieval fails, every waiting caller
//! gets its error, and a later retrieval retries it. A caller on a `rayon` worker thread instead retrieves the chunk
//! uncached if its thread is already retrieving a chunk of the same cache, or after waiting 1 s, as waiting on
//! another retrieval from inside the thread pool can deadlock it.
//!
//! Chunk caching is likely to be effective for remote stores where redundant retrievals are costly.
//! Chunk caching may not outperform disk caching with a filesystem store.
//! The above caches use internal locking to support multithreading, which has a performance overhead.
//! **Prefer not to use a chunk cache if chunks are not accessed repeatedly**.
//! Aside from [`SyncChunkCacheTypePartialDecoder`]-based caches, caches do not use partial decoders and any intersected chunk is fully retrieved if not present in the cache.
//!
//! For many access patterns, chunk caching may reduce performance.
//! **Benchmark your algorithm/data.**
//!
//! # Subchunk caches
//!
//! [`SubchunkCache`] layers a cache of individual subchunks over one of the chunk caches above, which serves the
//! subchunks it does not hold. The subchunk cache is a decoded chunk cache keyed by subchunk indices (e.g. a
//! [`SyncChunkCacheDecoded`]), so repeated small reads of large shards decode and hold only the subchunks they
//! touch. Over a [`SyncChunkCachePartialDecoder`], which caches shard indexes, a subchunk miss reads and
//! decodes just that subchunk. With the `async` feature, [`SubchunkCache`] also supports asynchronous operations when
//! given an asynchronous decoded subchunk cache and an asynchronous chunk cache (or [`NoCache`]). See
//! [`SubchunkCache`] for the choice of chunk cache.

#[cfg(feature = "async")]
use std::future::Future;
#[cfg(feature = "async")]
use std::pin::Pin;
use std::sync::Arc;

use super::{ArrayBytes, ArrayError};
#[cfg(feature = "async")]
use crate::array::codec::AsyncArrayPartialDecoderTraits;
use crate::array::codec::SyncArrayPartialDecoderTraits;
use crate::array::{ArrayIndices, Indexer, Resources};
use zarrs_codec::CodecOptions;

use zarrs_storage::{Bytes, MaybeSend, MaybeSync};

mod array_cache;
mod chunk_cache;
mod chunk_cache_type;
mod subchunk_cache;
#[cfg(feature = "async")]
pub use array_cache::AsyncArrayCache;
#[cfg(feature = "async")]
pub(crate) use array_cache::AsyncCachedArray;
pub use array_cache::SyncArrayCache;
pub(crate) use array_cache::{CachedArrayMeta, SyncCachedArray};
pub use chunk_cache::*;
#[cfg(feature = "async")]
pub(crate) use chunk_cache_type::{
    async_retrieve_chunk_overlap_bytes, async_retrieve_chunk_overlap_into,
};
pub(crate) use chunk_cache_type::{retrieve_chunk_overlap_bytes, retrieve_chunk_overlap_into};
pub use subchunk_cache::{NoCache, SubchunkCache};

/// The chunk type of an encoded chunk cache.
pub type ChunkCacheTypeEncoded = Option<Bytes>;

/// The chunk type of a decoded chunk cache.
pub type ChunkCacheTypeDecoded = Option<Arc<ArrayBytes<'static>>>;

/// The chunk type of a partial decoder chunk cache.
pub type SyncChunkCacheTypePartialDecoder = Arc<dyn SyncArrayPartialDecoderTraits>;

/// The chunk type of an asynchronous partial decoder chunk cache.
#[cfg(feature = "async")]
pub type AsyncChunkCacheTypePartialDecoder = Arc<dyn AsyncArrayPartialDecoderTraits>;

/// A chunk cache type ([`ChunkCacheTypeEncoded`], [`ChunkCacheTypeDecoded`], [`SyncChunkCacheTypePartialDecoder`], or `AsyncChunkCacheTypePartialDecoder`).
///
/// Retrieval is provided by the [`SyncChunkCacheType`] and `AsyncChunkCacheType` subtraits.
pub trait ChunkCacheType:
    chunk_cache_type_sealed::Sealed + MaybeSend + MaybeSync + Clone + 'static
{
    /// The size of the chunk in bytes.
    fn size(&self) -> usize;
}

/// A chunk cache type supporting synchronous retrieval.
///
/// This is implemented for [`ChunkCacheTypeEncoded`], [`ChunkCacheTypeDecoded`], and
/// [`SyncChunkCacheTypePartialDecoder`].
/// It is not implemented for `AsyncChunkCacheTypePartialDecoder`, which caches asynchronous
/// partial decoders that cannot operate over synchronous storage.
///
/// The retrieval operations themselves live on a sealed supertrait, and are internal to `zarrs`.
pub trait SyncChunkCacheType: ChunkCacheType + chunk_cache_type_sealed::SealedSync {}

impl<T: ChunkCacheType + chunk_cache_type_sealed::SealedSync> SyncChunkCacheType for T {}

/// A chunk cache type supporting asynchronous retrieval.
///
/// This is implemented for [`ChunkCacheTypeEncoded`], [`ChunkCacheTypeDecoded`], and
/// [`AsyncChunkCacheTypePartialDecoder`].
/// It is not implemented for [`SyncChunkCacheTypePartialDecoder`], which caches synchronous
/// partial decoders that cannot be created from asynchronous storage.
///
/// The retrieval operations themselves live on a sealed supertrait, and are internal to `zarrs`.
#[cfg(feature = "async")]
pub trait AsyncChunkCacheType: ChunkCacheType + chunk_cache_type_sealed::SealedAsync {}

#[cfg(feature = "async")]
impl<T: ChunkCacheType + chunk_cache_type_sealed::SealedAsync> AsyncChunkCacheType for T {}

mod chunk_cache_type_sealed {
    #[cfg(feature = "async")]
    use std::future::Future;
    use std::sync::Arc;

    use super::{
        ArrayBytes, ArrayError, ChunkCacheType, ChunkCacheTypeDecoded, ChunkCacheTypeEncoded,
        CodecOptions, Indexer, Resources, SyncArrayPartialDecoderTraits, SyncCachedArray,
        SyncChunkCacheTraits, SyncChunkCacheTypePartialDecoder,
    };
    #[cfg(feature = "async")]
    use super::{
        AsyncArrayPartialDecoderTraits, AsyncCachedArray, AsyncChunkCacheTraits,
        AsyncChunkCacheTypePartialDecoder, MaybeSend,
    };
    use zarrs_codec::ArrayBytesTarget;

    pub trait Sealed {}

    impl Sealed for ChunkCacheTypeEncoded {}
    impl Sealed for ChunkCacheTypeDecoded {}
    impl Sealed for SyncChunkCacheTypePartialDecoder {}
    #[cfg(feature = "async")]
    impl Sealed for AsyncChunkCacheTypePartialDecoder {}

    /// The synchronous retrieval operations of [`SyncChunkCacheType`](super::SyncChunkCacheType).
    ///
    /// This trait cannot be named outside of `zarrs`, which keeps its operations out of the public
    /// API while [`SyncChunkCacheType`](super::SyncChunkCacheType) remains usable as a public bound.
    pub trait SealedSync: ChunkCacheType {
        fn partial_decoder<C>(
            cache: &C,
            array: &dyn SyncCachedArray,
            chunk_indices: &[u64],
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, ArrayError>
        where
            C: SyncChunkCacheTraits<Value = Self> + ?Sized;

        fn retrieve_chunk_bytes_if_exists<C>(
            cache: &C,
            array: &dyn SyncCachedArray,
            chunk_indices: &[u64],
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Option<Arc<ArrayBytes<'static>>>, ArrayError>
        where
            C: SyncChunkCacheTraits<Value = Self> + ?Sized;

        fn retrieve_partial_chunk_bytes<C>(
            cache: &C,
            array: &dyn SyncCachedArray,
            chunk_indices: &[u64],
            indexer: &dyn Indexer,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<Arc<ArrayBytes<'static>>, ArrayError>
        where
            C: SyncChunkCacheTraits<Value = Self> + ?Sized;

        fn retrieve_chunk_into<C>(
            cache: &C,
            array: &dyn SyncCachedArray,
            chunk_indices: &[u64],
            output_target: &mut ArrayBytesTarget<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<(), ArrayError>
        where
            C: SyncChunkCacheTraits<Value = Self> + ?Sized;

        fn retrieve_partial_chunk_into<C>(
            cache: &C,
            array: &dyn SyncCachedArray,
            chunk_indices: &[u64],
            indexer: &dyn Indexer,
            output_target: &mut ArrayBytesTarget<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> Result<(), ArrayError>
        where
            C: SyncChunkCacheTraits<Value = Self> + ?Sized;
    }

    /// The asynchronous retrieval operations of [`AsyncChunkCacheType`](super::AsyncChunkCacheType).
    ///
    /// This trait cannot be named outside of `zarrs`, which keeps its operations out of the public
    /// API while [`AsyncChunkCacheType`](super::AsyncChunkCacheType) remains usable as a public
    /// bound.
    #[cfg(feature = "async")]
    pub trait SealedAsync: ChunkCacheType {
        fn async_partial_decoder<C>(
            cache: &C,
            array: &dyn AsyncCachedArray,
            chunk_indices: &[u64],
            options: &CodecOptions,
            resources: &Resources,
        ) -> impl Future<Output = Result<Arc<dyn AsyncArrayPartialDecoderTraits>, ArrayError>> + MaybeSend
        where
            C: AsyncChunkCacheTraits<Value = Self> + ?Sized;

        fn async_retrieve_chunk_bytes_if_exists<C>(
            cache: &C,
            array: &dyn AsyncCachedArray,
            chunk_indices: &[u64],
            options: &CodecOptions,
            resources: &Resources,
        ) -> impl Future<Output = Result<Option<Arc<ArrayBytes<'static>>>, ArrayError>> + MaybeSend
        where
            C: AsyncChunkCacheTraits<Value = Self> + ?Sized;

        fn async_retrieve_partial_chunk_bytes<C>(
            cache: &C,
            array: &dyn AsyncCachedArray,
            chunk_indices: &[u64],
            indexer: &dyn Indexer,
            options: &CodecOptions,
            resources: &Resources,
        ) -> impl Future<Output = Result<Arc<ArrayBytes<'static>>, ArrayError>> + MaybeSend
        where
            C: AsyncChunkCacheTraits<Value = Self> + ?Sized;

        fn async_retrieve_chunk_into<C>(
            cache: &C,
            array: &dyn AsyncCachedArray,
            chunk_indices: &[u64],
            output_target: &mut ArrayBytesTarget<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> impl Future<Output = Result<(), ArrayError>> + MaybeSend
        where
            C: AsyncChunkCacheTraits<Value = Self> + ?Sized;

        fn async_retrieve_partial_chunk_into<C>(
            cache: &C,
            array: &dyn AsyncCachedArray,
            chunk_indices: &[u64],
            indexer: &dyn Indexer,
            output_target: &mut ArrayBytesTarget<'_>,
            options: &CodecOptions,
            resources: &Resources,
        ) -> impl Future<Output = Result<(), ArrayError>> + MaybeSend
        where
            C: AsyncChunkCacheTraits<Value = Self> + ?Sized;
    }
}

#[cfg(feature = "async")]
pub(crate) use chunk_cache_type_sealed::SealedAsync;
pub(crate) use chunk_cache_type_sealed::SealedSync;

/// A chunk cache.
///
/// A chunk cache stores values by chunk indices. It is intentionally unaware of
/// arrays; [`ArrayCached`](super::ArrayCached) is the entry point for cached
/// array operations.
pub trait SyncChunkCacheTraits: MaybeSend + MaybeSync {
    /// The value stored for each chunk.
    ///
    /// The [`SyncChunkCacheType`] bound is what confines this trait to chunk types that support
    /// synchronous retrieval, so an unusable combination such as a
    /// [`SyncChunkCache`]`<AsyncChunkCacheTypePartialDecoder>` is rejected where it is
    /// written rather than at an unrelated retrieval call site.
    type Value: SyncChunkCacheType;

    /// Return a cached value or insert the value returned by `f`.
    ///
    /// Implementations should evaluate `f` at most once per uncached chunk where possible, so
    /// that concurrent retrievals of the same uncached chunk do not each decode it.
    ///
    /// # Errors
    /// Returns the [`ArrayError`] returned by `f`, which may be shared with the other callers
    /// awaiting the same value.
    fn try_get_or_insert_with(
        &self,
        chunk_indices: ArrayIndices,
        f: &mut dyn FnMut() -> Result<Self::Value, ArrayError>,
    ) -> Result<Self::Value, Arc<ArrayError>>;

    /// Return a cached value if present, without initialising a missing entry.
    ///
    /// Returns `None` if this cache does not support separate non-blocking lookup (the default),
    /// `Some(None)` on a cache miss, or `Some(Some(value))` on a cache hit.
    fn try_get(&self, _chunk_indices: &[u64]) -> Option<Option<Self::Value>> {
        None
    }

    /// Return cached values for `chunk_indices` without initialising missing entries.
    ///
    /// Returns `None` if this cache does not support separate non-blocking lookup.
    fn try_get_many(&self, chunk_indices: &[ArrayIndices]) -> Option<Vec<Option<Self::Value>>> {
        let mut results = Vec::with_capacity(chunk_indices.len());
        for indices in chunk_indices {
            results.push(self.try_get(indices)?);
        }
        Some(results)
    }

    /// Insert a value directly into the cache.
    fn insert(&self, chunk_indices: ArrayIndices, value: Self::Value) {
        let mut value = Some(value);
        let _ = self.try_get_or_insert_with(chunk_indices, &mut || {
            Ok(value
                .take()
                .expect("try_get_or_insert_with invokes closure at most once"))
        });
    }

    /// Insert multiple values into the cache.
    fn insert_many(&self, entries: Vec<(ArrayIndices, Self::Value)>) {
        for (chunk_indices, value) in entries {
            self.insert(chunk_indices, value);
        }
    }

    /// Invalidate all cached chunks, returning the number of chunks invalidated.
    fn invalidate(&self) -> usize;

    /// Invalidate a cached chunk, returning true if the chunk was cached.
    fn invalidate_chunk(&self, chunk_indices: &[u64]) -> bool;

    /// Invalidate cached chunks, returning the number of chunks invalidated.
    fn invalidate_chunks(&self, chunks: &dyn Indexer) -> usize {
        let mut invalidated = 0;
        for chunk_indices in chunks.iter_indices() {
            invalidated += usize::from(self.invalidate_chunk(&chunk_indices));
        }
        invalidated
    }

    /// Return the number of chunks in the cache.
    #[must_use]
    fn len(&self) -> usize;

    /// Return the size of the cached chunks in bytes, the sum of their [`ChunkCacheType::size`].
    #[must_use]
    fn size(&self) -> usize;

    /// Returns true if the cache is empty.
    #[must_use]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(feature = "async")]
maybe_send_sync::cfg_send! {
    /// A pinned, type-erased future used to initialise a missing entry in an [`AsyncChunkCacheTraits`].
    pub type AsyncChunkCacheInit<'a, V> =
        Pin<&'a mut (dyn Future<Output = Result<V, ArrayError>> + Send + 'a)>;
}

#[cfg(feature = "async")]
maybe_send_sync::cfg_not_send! {
    /// A pinned, type-erased future used to initialise a missing entry in an [`AsyncChunkCacheTraits`].
    pub type AsyncChunkCacheInit<'a, V> =
        Pin<&'a mut (dyn Future<Output = Result<V, ArrayError>> + 'a)>;
}

/// An asynchronous chunk cache.
///
/// This is the asynchronous counterpart of [`SyncChunkCacheTraits`], and is what
/// [`ArrayCached`](super::ArrayCached) asynchronous operations require. It is a separate trait
/// rather than a [`SyncChunkCacheTraits`] extension because an asynchronous cache is backed by storage
/// whose own operations are asynchronous, and so cannot implement the synchronous [`SyncChunkCacheTraits`]
/// methods.
///
/// A chunk cache stores values by chunk indices. It is intentionally unaware of
/// arrays; [`ArrayCached`](super::ArrayCached) is the entry point for cached
/// array operations.
#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
pub trait AsyncChunkCacheTraits: MaybeSend + MaybeSync {
    /// The value stored for each chunk.
    ///
    /// The [`AsyncChunkCacheType`] bound is what confines this trait to chunk types that support
    /// asynchronous retrieval, so an unusable combination such as an
    /// [`AsyncChunkCache`]`<`[`SyncChunkCacheTypePartialDecoder`]`>` is rejected where it
    /// is written rather than at an unrelated retrieval call site.
    type Value: AsyncChunkCacheType;

    /// Return a cached value or insert the value awaited from `init`.
    ///
    /// `init` is awaited only if the chunk is not cached. Implementations should await it at most
    /// once per uncached chunk where possible, so that concurrent retrievals of the same uncached
    /// chunk do not each fetch it.
    ///
    /// # Errors
    /// Returns the [`ArrayError`] returned by `init`, which may be shared with the other callers
    /// awaiting the same value.
    async fn try_get_or_insert_with(
        &self,
        chunk_indices: ArrayIndices,
        init: AsyncChunkCacheInit<'_, Self::Value>,
    ) -> Result<Self::Value, Arc<ArrayError>>;

    /// Return a cached value if present, without initialising a missing entry.
    ///
    /// Returns `None` if this cache does not support separate non-blocking lookup (the default),
    /// `Some(None)` on a cache miss, or `Some(Some(value))` on a cache hit.
    async fn try_get(&self, _chunk_indices: &[u64]) -> Option<Option<Self::Value>> {
        None
    }

    /// Return cached values for `chunk_indices` without initialising missing entries.
    ///
    /// Returns `None` if this cache does not support separate non-blocking lookup.
    async fn try_get_many(
        &self,
        chunk_indices: &[ArrayIndices],
    ) -> Option<Vec<Option<Self::Value>>> {
        let mut results = Vec::with_capacity(chunk_indices.len());
        for indices in chunk_indices {
            results.push(self.try_get(indices).await?);
        }
        Some(results)
    }

    /// Insert a value directly into the cache.
    async fn insert(&self, chunk_indices: ArrayIndices, value: Self::Value) {
        let init = async move { Ok(value) };
        let _ = self
            .try_get_or_insert_with(chunk_indices, std::pin::pin!(init))
            .await;
    }

    /// Insert multiple values into the cache.
    async fn insert_many(&self, entries: Vec<(ArrayIndices, Self::Value)>) {
        for (chunk_indices, value) in entries {
            self.insert(chunk_indices, value).await;
        }
    }

    /// Invalidate all cached chunks, returning the number of chunks invalidated.
    async fn invalidate(&self) -> usize;

    /// Invalidate a cached chunk, returning true if the chunk was cached.
    async fn invalidate_chunk(&self, chunk_indices: &[u64]) -> bool;

    /// Invalidate cached chunks, returning the number of chunks invalidated.
    async fn invalidate_chunks(&self, chunks: &dyn Indexer) -> usize {
        let mut invalidated = 0;
        for chunk_indices in chunks.iter_indices() {
            invalidated += usize::from(self.invalidate_chunk(&chunk_indices).await);
        }
        invalidated
    }

    /// Return the number of chunks in the cache.
    async fn len(&self) -> usize;

    /// Return the size of the cached chunks in bytes, the sum of their [`ChunkCacheType::size`].
    async fn size(&self) -> usize;

    /// Returns true if the cache is empty.
    async fn is_empty(&self) -> bool {
        self.len().await == 0
    }
}
