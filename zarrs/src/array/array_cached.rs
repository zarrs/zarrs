use std::sync::Arc;

#[cfg(feature = "async")]
use super::cache::AsyncArrayCache;
use super::cache::SyncArrayCache;
use super::{Array, Indexer};
use zarrs_codec::{CodecCreateError, CodecSpecificOptions};
use zarrs_storage::{MaybeSend, MaybeSync};

/// A cached array wrapper.
///
/// `ArrayCached` combines an [`Array`] with a cache. Read operations use
/// the cache, while write/update operations delegate to the inner array and
/// invalidate cached chunks that may have changed.
///
/// The cache is a [`SyncArrayCache`](super::cache::SyncArrayCache) for synchronous operations, such as any
/// [`SyncChunkCacheTraits`](super::cache::SyncChunkCacheTraits). The cache determines how it serves each retrieval and what each
/// write invalidates; a chunk cache invalidates whole chunks.
///
/// The cache belongs to this array. Clones and rebinds of an `ArrayCached` (e.g.
/// [`with_codec_specific_options`](ArrayCached::with_codec_specific_options)) share it, but no other array can, as a
/// cache is keyed by chunk indices alone. An `ArrayCached` takes its cache by value (or boxed), and an `Arc` of a cache
/// is not a cache:
///
#[cfg_attr(feature = "cache", doc = "```compile_fail")]
#[cfg_attr(not(feature = "cache"), doc = "```rust,ignore")]
/// # use std::sync::Arc;
/// # use zarrs::array::{ArrayBuilder, ArrayCached, Resources, data_type};
/// # use zarrs::array::cache::SyncChunkCacheDecoded;
/// # use zarrs_storage::store::MemoryStore;
/// let store = Arc::new(MemoryStore::new());
/// let builder = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8);
/// let array_a = builder.build_arc(store.clone(), "/a").unwrap();
/// let array_b = builder.build_arc(store, "/b").unwrap();
/// let cache = Arc::new(SyncChunkCacheDecoded::new_chunk_limit(2));
/// let cached_a = ArrayCached::new(array_a, cache.clone());
/// let cached_b = ArrayCached::new(array_b, cache);
/// // error: `retrieve_chunk` requires `Arc<SyncChunkCacheDecoded>: SyncArrayCache`, which is not satisfied
/// cached_b.retrieve_chunk::<Vec<u8>>(&[0], &Resources::default()).unwrap();
/// ```
///
/// ## Cache Behavior
///
/// ### Read Operations
///
/// Most read operations (`retrieve_*`) check the cache first and populate it on
/// a miss. The specific cache behavior depends on the cache type (encoded,
/// decoded, or partial decoder).
///
/// #### Encoded Chunk Retrieval
///
/// Methods that retrieve encoded chunk bytes (`retrieve_encoded_chunk`,
/// `retrieve_encoded_chunks`) bypass the cache and delegate directly to the
/// inner [`Array`].
///
/// ### Write Operations
///
/// Write operations delegate to the inner [`Array`] and invalidate cache entries, even if
/// they fail, as a failed write may have changed some chunks:
///
/// - `store_metadata` / `erase_metadata` — invalidates the entire cache.
/// - `store_chunk` / `erase_chunk` — invalidates the affected chunk.
/// - `store_chunks` / `erase_chunks` — invalidates the affected chunks.
/// - `store_encoded_chunk` — invalidates the affected chunk.
///
/// ### Update Operations
///
/// Update operations (partial writes) also delegate to the inner [`Array`], and
/// invalidate even if they fail:
///
/// - `store_partial_chunk` — invalidates the affected chunk.
/// - `store_array_subset` — invalidates all intersecting chunks, or the entire
///   cache if the affected chunks cannot be determined.
/// - `compact_chunk` — invalidates the chunk unless it succeeds without compacting it.
/// - `partial_encoder` — invalidates the affected chunk after each mutation
///   attempt.
///
/// After writing through the inner [`Array`] or another handle, invalidate what changed with
/// [`invalidate`](ArrayCached::invalidate), [`invalidate_chunk`](ArrayCached::invalidate_chunk), or
/// [`invalidate_chunks`](ArrayCached::invalidate_chunks), rather than through the cache itself, so that every layer
/// of a composed cache (e.g. a [`SubchunkCache`](super::cache::SubchunkCache)) is invalidated.
///
/// Invalidation makes a cache coherent with writes that *precede* the retrievals of
/// the chunks they invalidate. Concurrent reads and writes of the same chunk are not
/// supported, as for [`Array`] (see its *Parallel Writing* section): a read concurrent with a
/// write to its chunk, including through a partial decoder opened before the write, may
/// return pre-write data and leave it cached for later reads.
///
/// ## Asynchronous Operations
///
/// With the `async` feature, `ArrayCached` also supports the `async_` prefixed
/// operations, which require an `AsyncArrayCache`, such as any `AsyncChunkCacheTraits` — an
/// `AsyncChunkCache`, or a custom implementation.
/// A chunk cache implements either `SyncChunkCacheTraits` or `AsyncChunkCacheTraits`, so a given `ArrayCached`
/// supports one flavour of operation; a synchronous cache passed to an `async_` operation
/// is rejected at compile time:
///
#[cfg_attr(all(feature = "async", feature = "cache"), doc = "```compile_fail")]
#[cfg_attr(not(all(feature = "async", feature = "cache")), doc = "```rust,ignore")]
/// # use std::sync::Arc;
/// # use zarrs::array::{ArrayBuilder, ArrayCached, data_type};
/// # use zarrs::array::cache::SyncChunkCacheEncoded;
/// # use zarrs_storage::store::MemoryStore;
/// # async fn f() {
/// let store = Arc::new(MemoryStore::new());
/// let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8)
///     .build_arc(store, "/")
///     .unwrap();
/// let cached = ArrayCached::new(array, SyncChunkCacheEncoded::new_chunk_limit(2));
/// // error: the trait bound `SyncChunkCacheEncoded: AsyncArrayCache` is not satisfied
/// cached.async_retrieve_chunk::<Vec<u8>>(&[0]).await.unwrap();
/// # }
/// ```
///
/// Caches of synchronous partial decoders only support synchronous operations, and
/// caches of asynchronous partial decoders only support asynchronous operations
/// (see `SyncChunkCacheType` and `AsyncChunkCacheType` in
/// [`cache`](super::cache)).
#[derive(Debug)]
pub struct ArrayCached<TStorage: ?Sized, C: ?Sized> {
    array: Arc<Array<TStorage>>,
    cache: Arc<C>,
}

impl<TStorage: ?Sized, C: ?Sized> Clone for ArrayCached<TStorage, C> {
    fn clone(&self) -> Self {
        Self {
            array: self.array.clone(),
            cache: self.cache.clone(),
        }
    }
}

impl<TStorage: ?Sized, C> ArrayCached<TStorage, C> {
    /// Create a new cached array wrapper.
    ///
    /// `array` may be an [`Array`] or an `Arc<Array>`.
    #[must_use]
    pub fn new(array: impl Into<Arc<Array<TStorage>>>, cache: C) -> Self {
        Self {
            array: array.into(),
            cache: Arc::new(cache),
        }
    }
}

impl<TStorage: ?Sized, C: ?Sized> ArrayCached<TStorage, C> {
    /// Create a new cached array wrapper from a boxed cache, such as a `Box<dyn SyncArrayCache>`.
    #[must_use]
    pub fn new_boxed(array: impl Into<Arc<Array<TStorage>>>, cache: Box<C>) -> Self {
        Self {
            array: array.into(),
            cache: Arc::from(cache),
        }
    }

    /// Return the inner array.
    #[must_use]
    pub fn array(&self) -> &Arc<Array<TStorage>> {
        &self.array
    }

    /// Return the cache.
    #[must_use]
    pub fn cache(&self) -> &C {
        self.cache.as_ref()
    }

    /// Rebind the codec chain with codec-specific options.
    ///
    /// Refer to [`Array::with_codec_specific_options`] for details. The chunk cache is shared
    /// with the original.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the codec chain cannot be rebound.
    pub fn with_codec_specific_options(
        &self,
        opts: &CodecSpecificOptions,
    ) -> Result<Self, CodecCreateError> {
        let mut array = self.clone();
        Arc::make_mut(&mut array.array).set_codec_specific_options(opts)?;
        Ok(array)
    }

    /// Transform the inner array while retaining the cache.
    pub(crate) fn map_array(&self, f: impl FnOnce(&mut Array<TStorage>)) -> Self {
        let mut array = self.clone();
        f(Arc::make_mut(&mut array.array));
        array
    }

    /// Split into the inner array and the cache.
    #[must_use]
    pub fn into_inner(self) -> (Arc<Array<TStorage>>, Arc<C>) {
        (self.array, self.cache)
    }
}

impl<TStorage: ?Sized + MaybeSend + MaybeSync, C: SyncArrayCache + ?Sized>
    ArrayCached<TStorage, C>
{
    /// Invalidate everything cached for the array.
    ///
    /// Writes through `ArrayCached` invalidate what they change, so this is only needed after writes that bypass it.
    pub fn invalidate(&self) {
        self.cache.invalidate_cached_all(self.array.as_ref());
    }

    /// Invalidate everything cached for the chunk at `chunk_indices`.
    ///
    /// See [`ArrayCached::invalidate`].
    pub fn invalidate_chunk(&self, chunk_indices: &[u64]) {
        self.cache
            .invalidate_cached_chunk(self.array.as_ref(), chunk_indices);
    }

    /// Invalidate everything cached for the chunks of `chunks`.
    ///
    /// See [`ArrayCached::invalidate`].
    pub fn invalidate_chunks(&self, chunks: &dyn Indexer) {
        self.cache
            .invalidate_cached_chunks(self.array.as_ref(), chunks);
    }
}

#[cfg(feature = "async")]
impl<TStorage: ?Sized + MaybeSend + MaybeSync, C: AsyncArrayCache + ?Sized>
    ArrayCached<TStorage, C>
{
    /// Asynchronously invalidate everything cached for the array.
    ///
    /// See [`ArrayCached::invalidate`].
    pub async fn async_invalidate(&self) {
        self.cache
            .async_invalidate_cached_all(self.array.as_ref())
            .await;
    }

    /// Asynchronously invalidate everything cached for the chunk at `chunk_indices`.
    ///
    /// See [`ArrayCached::invalidate`].
    pub async fn async_invalidate_chunk(&self, chunk_indices: &[u64]) {
        self.cache
            .async_invalidate_cached_chunk(self.array.as_ref(), chunk_indices)
            .await;
    }

    /// Asynchronously invalidate everything cached for the chunks of `chunks`.
    ///
    /// See [`ArrayCached::invalidate`].
    pub async fn async_invalidate_chunks(&self, chunks: &dyn Indexer) {
        self.cache
            .async_invalidate_cached_chunks(self.array.as_ref(), chunks)
            .await;
    }
}
