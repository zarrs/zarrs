//! A storage adapter that stages writes in one store and applies them to another on flush.
//!
//! See [`DeferredWriteStorageAdapter`].

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[cfg(feature = "async")]
use futures::TryStreamExt;

use crate::byte_range::{ByteRange, ByteRangeIterator};
#[cfg(feature = "async")]
use crate::{
    AsyncBytesIterator, AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncMultipartWriter,
    AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use crate::{
    CowBytes, MaybeBytes, OffsetBytesIterator, PartialReadMeta, PartialReadOptions, ReadHints,
    StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix, StorePrefixes,
    SyncBytesIterator, SyncListableStorageTraits, SyncMaybeBytesIterator, SyncMultipartWriter,
    SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints, WritePayload,
};

/// The default number of keys an asynchronous flush copies at once.
const DEFAULT_FLUSH_CONCURRENCY: NonZeroUsize = NonZeroUsize::new(16).expect("16 is non-zero");

/// Writes staged since the last successful flush.
#[derive(Debug, Default)]
struct Pending {
    /// Keys written to `staging`.
    keys: HashSet<StoreKey>,
    /// Keys erased, which may still be in `target`.
    erased: HashSet<StoreKey>,
    /// Prefixes erased, which may still be in `target`. None is under another.
    erased_prefixes: Vec<StorePrefix>,
}

impl Pending {
    fn is_erased(&self, key: &StoreKey) -> bool {
        self.erased.contains(key) || self.erased_prefixes.iter().any(|p| key.has_prefix(p))
    }

    /// Whether `prefix` is under an erased prefix.
    fn is_prefix_erased(&self, prefix: &StorePrefix) -> bool {
        self.erased_prefixes
            .iter()
            .any(|p| prefix.as_str().starts_with(p.as_str()))
    }

    /// Whether an erased key or prefix is under `prefix`.
    fn has_erasures_under(&self, prefix: &StorePrefix) -> bool {
        self.erased.iter().any(|key| key.has_prefix(prefix))
            || self
                .erased_prefixes
                .iter()
                .any(|p| p.as_str().starts_with(prefix.as_str()))
    }

    fn set(&mut self, key: &StoreKey) {
        if !self.keys.contains(key) {
            self.keys.insert(key.clone());
        }
        self.erased.remove(key);
    }

    fn erase(&mut self, key: &StoreKey) {
        self.keys.remove(key);
        if !self.erased.contains(key) {
            self.erased.insert(key.clone());
        }
    }

    fn erase_prefix(&mut self, prefix: &StorePrefix) {
        self.keys.retain(|key| !key.has_prefix(prefix));
        self.erased.retain(|key| !key.has_prefix(prefix));
        if !self.is_prefix_erased(prefix) {
            self.erased_prefixes
                .retain(|p| !p.as_str().starts_with(prefix.as_str()));
            self.erased_prefixes.push(prefix.clone());
        }
    }

    fn route(&self, key: &StoreKey) -> Route {
        if self.keys.contains(key) {
            Route::Staging
        } else if self.is_erased(key) {
            Route::Erased
        } else {
            Route::Target
        }
    }

    /// Whether `key`, listed by `target`, is visible through the adapter.
    fn is_target_key_visible(&self, key: &StoreKey) -> bool {
        self.keys.contains(key) || !self.is_erased(key)
    }

    fn target_prefix_visibility(&self, prefix: &StorePrefix) -> PrefixVisibility {
        if self.is_prefix_erased(prefix) {
            // Any key staged under it is listed by `staging`.
            PrefixVisibility::Hidden
        } else if self.has_erasures_under(prefix) {
            PrefixVisibility::Check
        } else {
            PrefixVisibility::Visible
        }
    }

    /// Mark a snapshot as applied to `target`.
    fn applied(&mut self, snapshot: &Snapshot) {
        for key in &snapshot.keys {
            self.keys.remove(key);
        }
        for key in &snapshot.erased {
            self.erased.remove(key);
        }
        self.erased_prefixes
            .retain(|p| !snapshot.erased_prefixes.contains(p));
    }
}

/// The [`Pending`] writes that a flush applies.
struct Snapshot {
    keys: StoreKeys,
    erased: StoreKeys,
    erased_prefixes: StorePrefixes,
}

impl From<&Pending> for Snapshot {
    fn from(pending: &Pending) -> Self {
        Self {
            keys: pending.keys.iter().cloned().collect(),
            erased: pending.erased.iter().cloned().collect(),
            erased_prefixes: pending.erased_prefixes.clone(),
        }
    }
}

/// Where a read of a key goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    /// The key was written to `staging` since the last flush.
    ///
    /// If `staging` no longer holds it, a concurrent flush has copied it to `target`.
    Staging,
    /// The key was erased since the last flush.
    Erased,
    /// The key was not written since the last flush.
    Target,
}

/// Whether a prefix listed by `target` is visible through the adapter.
enum PrefixVisibility {
    Visible,
    Hidden,
    /// Visible if any of its keys in `target` is visible.
    Check,
}

fn lock(pending: &Mutex<Pending>) -> MutexGuard<'_, Pending> {
    // Each update leaves `Pending` consistent, so a poisoned lock is still usable.
    pending.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A storage adapter that stages writes in `staging` and applies them to `target` on `flush`.
///
/// Writes go to `staging`, and reads see them immediately.
/// [`flush`](SyncWritableStorageTraits::flush) applies them to `target` (erasures first, then the
/// staged values), flushes `target`, and then removes them from `staging`.
/// For example, a [`MemoryStore`](crate::store::MemoryStore) staging writes to an object store
/// turns many writes into a burst of concurrent uploads at each `flush`, and a value written
/// partially many times is uploaded once.
///
/// `staging` must hold nothing but the writes staged by this adapter, and need not be listable.
/// A partial write ([`set_partial_many`](SyncWritableStorageTraits::set_partial_many)) to a key
/// that is not staged first copies its whole value from `target` into `staging`.
/// Multipart writes go to `staging`, and [`write_hints`](SyncWritableStorageTraits::write_hints)
/// are those of `staging`.
///
/// Listing is supported when both stores are listable: it lists the keys of both, minus the
/// erased keys. [`size_prefix`](SyncListableStorageTraits::size_prefix) sums the size of every
/// listed key, so it is slow.
///
/// # Flush
/// `flush` must not overlap writes through the adapter, just as a key must not be written
/// concurrently with other reads or writes of it. Reads may overlap a `flush`, because a value
/// is copied to `target` before it is removed from `staging`.
///
/// If `flush` fails, every staged write is kept, and `flush` can be retried because each step
/// is idempotent. The adapter does not flush on [`Drop`].
///
/// Values reach `target` only on `flush`, so staged data is limited by `staging`'s capacity.
/// A buffered writer that flushes once the staged bytes pass a threshold would be a thin wrapper:
/// count the bytes passed to `set` and call `flush`.
#[derive(Debug)]
pub struct DeferredWriteStorageAdapter<TStaging: ?Sized, TTarget: ?Sized> {
    staging: Arc<TStaging>,
    target: Arc<TTarget>,
    pending: Arc<Mutex<Pending>>,
    flush_concurrency: NonZeroUsize,
}

impl<TStaging: ?Sized, TTarget: ?Sized> DeferredWriteStorageAdapter<TStaging, TTarget> {
    /// Create a new deferred write storage adapter that stages writes to `target` in `staging`.
    #[must_use]
    pub fn new(staging: Arc<TStaging>, target: Arc<TTarget>) -> Self {
        Self {
            staging,
            target,
            pending: Arc::default(),
            flush_concurrency: DEFAULT_FLUSH_CONCURRENCY,
        }
    }

    /// Set how many keys an asynchronous `flush` copies to `target` at once (default 16).
    ///
    /// A synchronous `flush` copies one key at a time.
    #[must_use]
    pub fn with_flush_concurrency(mut self, flush_concurrency: NonZeroUsize) -> Self {
        self.flush_concurrency = flush_concurrency;
        self
    }

    fn pending(&self) -> MutexGuard<'_, Pending> {
        lock(&self.pending)
    }

    fn route(&self, key: &StoreKey) -> Route {
        self.pending().route(key)
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot::from(&*self.pending())
    }

    /// Merge the keys listed by `staging` and `target`, sorted.
    fn merge_keys(&self, mut keys: StoreKeys, target_keys: StoreKeys) -> StoreKeys {
        {
            let pending = self.pending();
            keys.extend(
                target_keys
                    .into_iter()
                    .filter(|key| pending.is_target_key_visible(key)),
            );
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Split the prefixes listed by `target` that `staging` does not list into those visible
    /// and those that are visible only if one of their keys is.
    fn split_target_prefixes(
        &self,
        staging_prefixes: &[StorePrefix],
        target_prefixes: &[StorePrefix],
    ) -> (StorePrefixes, StorePrefixes) {
        let pending = self.pending();
        let mut visible = Vec::new();
        let mut check = Vec::new();
        for prefix in target_prefixes {
            if staging_prefixes.contains(prefix) {
                continue;
            }
            match pending.target_prefix_visibility(prefix) {
                PrefixVisibility::Visible => visible.push(prefix.clone()),
                PrefixVisibility::Hidden => {}
                PrefixVisibility::Check => check.push(prefix.clone()),
            }
        }
        (visible, check)
    }

    fn any_target_key_visible(&self, keys: &[StoreKey]) -> bool {
        let pending = self.pending();
        keys.iter().any(|key| pending.is_target_key_visible(key))
    }
}

/// Merge prefixes, sorted.
fn merge_prefixes(mut prefixes: StorePrefixes, visible: StorePrefixes) -> StorePrefixes {
    prefixes.extend(visible);
    prefixes.sort_unstable();
    prefixes.dedup();
    prefixes
}

/// A multipart writer to `staging` that records its key as staged once it finishes.
struct DeferredMultipartWriter<TWriter> {
    writer: TWriter,
    key: StoreKey,
    pending: Arc<Mutex<Pending>>,
}

impl SyncMultipartWriter for DeferredMultipartWriter<Box<dyn SyncMultipartWriter>> {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.writer.write(part)
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.writer.write_payload(payload)
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.writer.patch(offset, bytes)
    }

    fn finish(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            key,
            pending,
        } = *self;
        writer.finish()?;
        lock(&pending).set(&key);
        Ok(())
    }

    fn abort(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.abort()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncMultipartWriter for DeferredMultipartWriter<Box<dyn AsyncMultipartWriter>> {
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.writer.write(part).await
    }

    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        self.writer.write_payload(payload).await
    }

    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        self.writer.patch(offset, bytes).await
    }

    async fn finish(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            key,
            pending,
        } = *self;
        writer.finish().await?;
        lock(&pending).set(&key);
        Ok(())
    }

    async fn abort(self: Box<Self>) -> Result<(), StorageError> {
        self.writer.abort().await
    }
}

fn combine_read_hints(staging: ReadHints, target: ReadHints) -> ReadHints {
    target
        .with_supports_get_partial(staging.supports_get_partial && target.supports_get_partial)
        .with_reports_size_on_partial_read(
            staging.reports_size_on_partial_read && target.reports_size_on_partial_read,
        )
        .with_supports_conditional_read(
            staging.supports_conditional_read && target.supports_conditional_read,
        )
}

impl<TStaging, TTarget> SyncReadableStorageTraits for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + SyncReadableStorageTraits,
    TTarget: ?Sized + SyncReadableStorageTraits,
{
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.get(key)? {
                Some(value) => Ok(Some(value)),
                None => self.target.get(key),
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.get(key),
        }
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        match self.route(key) {
            Route::Staging => {
                let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
                match self
                    .staging
                    .get_partial_many(key, Box::new(byte_ranges.clone().into_iter()))?
                {
                    Some(values) => Ok(Some(values)),
                    None => self
                        .target
                        .get_partial_many(key, Box::new(byte_ranges.into_iter())),
                }
            }
            Route::Erased => Ok(None),
            Route::Target => self.target.get_partial_many(key, byte_ranges),
        }
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        match self.route(key) {
            Route::Staging => {
                let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
                match self.staging.get_partial_many_with_meta(
                    key,
                    Box::new(byte_ranges.clone().into_iter()),
                    options,
                )? {
                    Some(values) => Ok(Some(values)),
                    None => self.target.get_partial_many_with_meta(
                        key,
                        Box::new(byte_ranges.into_iter()),
                        options,
                    ),
                }
            }
            Route::Erased => Ok(None),
            Route::Target => self
                .target
                .get_partial_many_with_meta(key, byte_ranges, options),
        }
    }

    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.get_partial(key, byte_range)? {
                Some(value) => Ok(Some(value)),
                None => self.target.get_partial(key, byte_range),
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.get_partial(key, byte_range),
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.size_key(key)? {
                Some(size) => Ok(Some(size)),
                None => self.target.size_key(key),
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.size_key(key),
        }
    }

    fn supports_get_partial(&self) -> bool {
        self.staging.supports_get_partial() && self.target.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        combine_read_hints(self.staging.read_hints(), self.target.read_hints())
    }
}

impl<TStaging, TTarget> SyncListableStorageTraits for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + SyncReadableStorageTraits + SyncListableStorageTraits,
    TTarget: ?Sized + SyncReadableStorageTraits + SyncListableStorageTraits,
{
    fn list(&self) -> Result<StoreKeys, StorageError> {
        Ok(self.merge_keys(self.staging.list()?, self.target.list()?))
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        Ok(self.merge_keys(
            self.staging.list_prefix(prefix)?,
            self.target.list_prefix(prefix)?,
        ))
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let staging = self.staging.list_dir(prefix)?;
        let target = self.target.list_dir(prefix)?;
        let StoreKeysPrefixes {
            keys: staging_keys,
            prefixes: staging_prefixes,
        } = staging;
        let StoreKeysPrefixes {
            keys: target_keys,
            prefixes: target_prefixes,
        } = target;
        let keys = self.merge_keys(staging_keys, target_keys);
        let (mut visible, check) = self.split_target_prefixes(&staging_prefixes, &target_prefixes);
        for prefix in check {
            if self.any_target_key_visible(&self.target.list_prefix(&prefix)?) {
                visible.push(prefix);
            }
        }
        let prefixes = merge_prefixes(staging_prefixes, visible);
        Ok(StoreKeysPrefixes::new(keys, prefixes))
    }

    /// Sums [`size_key`](SyncReadableStorageTraits::size_key) over every listed key, so it is slow.
    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let mut size: u64 = 0;
        for key in self.list_prefix(prefix)? {
            size = size
                .checked_add(self.size_key(&key)?.unwrap_or_default())
                .ok_or_else(|| StorageError::Other("size overflow".to_string()))?;
        }
        Ok(size)
    }
}

impl<TStaging, TTarget> SyncWritableStorageTraits for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + SyncReadableStorageTraits + SyncWritableStorageTraits,
    TTarget: ?Sized + SyncReadableStorageTraits + SyncWritableStorageTraits,
{
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.staging.set(key, value)?;
        self.pending().set(key);
        Ok(())
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.staging.set_payload(key, value)?;
        self.pending().set(key);
        Ok(())
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        if self.route(key) == Route::Target {
            if let Some(value) = self.target.get(key)? {
                self.staging.set(key, value.into())?;
                self.pending().set(key);
            }
        }
        self.staging.set_partial_many(key, offset_values)?;
        self.pending().set(key);
        Ok(())
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.staging.erase(key)?;
        self.pending().erase(key);
        Ok(())
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.staging.erase_prefix(prefix)?;
        self.pending().erase_prefix(prefix);
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        self.staging.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.staging.write_hints()
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        let writer = self.staging.set_multipart(key)?;
        Ok(Box::new(DeferredMultipartWriter {
            writer,
            key: key.clone(),
            pending: Arc::clone(&self.pending),
        }))
    }

    /// Apply the staged writes to `target`, flush it, then remove them from `staging`.
    ///
    /// Copies one key at a time.
    fn flush(&self) -> Result<(), StorageError> {
        let snapshot = self.snapshot();
        for prefix in &snapshot.erased_prefixes {
            self.target.erase_prefix(prefix)?;
        }
        self.target.erase_many(&snapshot.erased)?;
        for key in &snapshot.keys {
            if let Some(value) = self.staging.get(key)? {
                self.target.set(key, value.into())?;
            }
        }
        self.target.flush()?;
        self.staging.erase_many(&snapshot.keys)?;
        self.pending().applied(&snapshot);
        Ok(())
    }
}

#[cfg(feature = "async")]
impl<TStaging, TTarget> DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + AsyncReadableStorageTraits,
    TTarget: ?Sized + AsyncWritableStorageTraits,
{
    async fn async_copy_to_target(&self, key: &StoreKey) -> Result<(), StorageError> {
        if let Some(value) = self.staging.get(key).await? {
            self.target.set(key, value.into()).await?;
        }
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStaging, TTarget> AsyncReadableStorageTraits
    for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + AsyncReadableStorageTraits,
    TTarget: ?Sized + AsyncReadableStorageTraits,
{
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.get(key).await? {
                Some(value) => Ok(Some(value)),
                None => self.target.get(key).await,
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.get(key).await,
        }
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        match self.route(key) {
            Route::Staging => {
                let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
                match self
                    .staging
                    .get_partial_many(key, Box::new(byte_ranges.clone().into_iter()))
                    .await?
                {
                    Some(values) => Ok(Some(values)),
                    None => {
                        self.target
                            .get_partial_many(key, Box::new(byte_ranges.into_iter()))
                            .await
                    }
                }
            }
            Route::Erased => Ok(None),
            Route::Target => self.target.get_partial_many(key, byte_ranges).await,
        }
    }

    async fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        match self.route(key) {
            Route::Staging => {
                let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
                match self
                    .staging
                    .get_partial_many_with_meta(
                        key,
                        Box::new(byte_ranges.clone().into_iter()),
                        options,
                    )
                    .await?
                {
                    Some(values) => Ok(Some(values)),
                    None => {
                        self.target
                            .get_partial_many_with_meta(
                                key,
                                Box::new(byte_ranges.into_iter()),
                                options,
                            )
                            .await
                    }
                }
            }
            Route::Erased => Ok(None),
            Route::Target => {
                self.target
                    .get_partial_many_with_meta(key, byte_ranges, options)
                    .await
            }
        }
    }

    async fn get_partial<'a>(
        &'a self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.get_partial(key, byte_range).await? {
                Some(value) => Ok(Some(value)),
                None => self.target.get_partial(key, byte_range).await,
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.get_partial(key, byte_range).await,
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self.route(key) {
            Route::Staging => match self.staging.size_key(key).await? {
                Some(size) => Ok(Some(size)),
                None => self.target.size_key(key).await,
            },
            Route::Erased => Ok(None),
            Route::Target => self.target.size_key(key).await,
        }
    }

    fn supports_get_partial(&self) -> bool {
        self.staging.supports_get_partial() && self.target.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        combine_read_hints(self.staging.read_hints(), self.target.read_hints())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStaging, TTarget> AsyncListableStorageTraits
    for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + AsyncReadableStorageTraits + AsyncListableStorageTraits,
    TTarget: ?Sized + AsyncReadableStorageTraits + AsyncListableStorageTraits,
{
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        let (staging, target) = futures::try_join!(self.staging.list(), self.target.list())?;
        Ok(self.merge_keys(staging, target))
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let (staging, target) = futures::try_join!(
            self.staging.list_prefix(prefix),
            self.target.list_prefix(prefix)
        )?;
        Ok(self.merge_keys(staging, target))
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let (staging, target) =
            futures::try_join!(self.staging.list_dir(prefix), self.target.list_dir(prefix))?;
        let StoreKeysPrefixes {
            keys: staging_keys,
            prefixes: staging_prefixes,
        } = staging;
        let StoreKeysPrefixes {
            keys: target_keys,
            prefixes: target_prefixes,
        } = target;
        let keys = self.merge_keys(staging_keys, target_keys);
        let (mut visible, check) = self.split_target_prefixes(&staging_prefixes, &target_prefixes);
        for prefix in check {
            let keys = self.target.list_prefix(&prefix).await?;
            if self.any_target_key_visible(&keys) {
                visible.push(prefix);
            }
        }
        let prefixes = merge_prefixes(staging_prefixes, visible);
        Ok(StoreKeysPrefixes::new(keys, prefixes))
    }

    /// Sums [`size_key`](AsyncReadableStorageTraits::size_key) over every listed key, so it is slow.
    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let mut size: u64 = 0;
        for key in self.list_prefix(prefix).await? {
            size = size
                .checked_add(self.size_key(&key).await?.unwrap_or_default())
                .ok_or_else(|| StorageError::Other("size overflow".to_string()))?;
        }
        Ok(size)
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStaging, TTarget> AsyncWritableStorageTraits
    for DeferredWriteStorageAdapter<TStaging, TTarget>
where
    TStaging: ?Sized + AsyncReadableStorageTraits + AsyncWritableStorageTraits,
    TTarget: ?Sized + AsyncReadableStorageTraits + AsyncWritableStorageTraits,
{
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.staging.set(key, value).await?;
        self.pending().set(key);
        Ok(())
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        self.staging.set_payload(key, value).await?;
        self.pending().set(key);
        Ok(())
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        if self.route(key) == Route::Target {
            if let Some(value) = self.target.get(key).await? {
                self.staging.set(key, value.into()).await?;
                self.pending().set(key);
            }
        }
        self.staging.set_partial_many(key, offset_values).await?;
        self.pending().set(key);
        Ok(())
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.staging.erase(key).await?;
        self.pending().erase(key);
        Ok(())
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.staging.erase_prefix(prefix).await?;
        self.pending().erase_prefix(prefix);
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        self.staging.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.staging.write_hints()
    }

    async fn set_multipart(
        &self,
        key: &StoreKey,
    ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
        let writer = self.staging.set_multipart(key).await?;
        Ok(Box::new(DeferredMultipartWriter {
            writer,
            key: key.clone(),
            pending: Arc::clone(&self.pending),
        }))
    }

    /// Apply the staged writes to `target`, flush it, then remove them from `staging`.
    ///
    /// Copies up to [`with_flush_concurrency`](DeferredWriteStorageAdapter::with_flush_concurrency)
    /// keys at once.
    async fn flush(&self) -> Result<(), StorageError> {
        let snapshot = self.snapshot();
        futures::try_join!(
            futures::future::try_join_all(
                snapshot
                    .erased_prefixes
                    .iter()
                    .map(|prefix| self.target.erase_prefix(prefix)),
            ),
            self.target.erase_many(&snapshot.erased),
        )?;
        futures::stream::iter(snapshot.keys.iter().map(Ok))
            .try_for_each_concurrent(Some(self.flush_concurrency.get()), |key| {
                self.async_copy_to_target(key)
            })
            .await?;
        self.target.flush().await?;
        self.staging.erase_many(&snapshot.keys).await?;
        self.pending().applied(&snapshot);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::store::MemoryStore;
    use crate::store_test;

    /// A [`MemoryStore`] that counts sets and flushes, and can fail the next set.
    #[derive(Default)]
    struct Target {
        inner: MemoryStore,
        sets: AtomicUsize,
        flushes: AtomicUsize,
        fail_next_set: AtomicBool,
    }

    impl Target {
        fn check_set(&self) -> Result<(), StorageError> {
            self.sets.fetch_add(1, Ordering::SeqCst);
            if self.fail_next_set.swap(false, Ordering::SeqCst) {
                Err(StorageError::Other("injected failure".to_string()))
            } else {
                Ok(())
            }
        }
    }

    impl SyncReadableStorageTraits for Target {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            SyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges)
        }
        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(&self.inner, key)
        }
        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    impl SyncListableStorageTraits for Target {
        fn list(&self) -> Result<StoreKeys, StorageError> {
            SyncListableStorageTraits::list(&self.inner)
        }
        fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
            SyncListableStorageTraits::list_prefix(&self.inner, prefix)
        }
        fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            SyncListableStorageTraits::list_dir(&self.inner, prefix)
        }
        fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
            SyncListableStorageTraits::size_prefix(&self.inner, prefix)
        }
    }

    impl SyncWritableStorageTraits for Target {
        fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            self.check_set()?;
            SyncWritableStorageTraits::set(&self.inner, key, value)
        }
        fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            self.check_set()?;
            SyncWritableStorageTraits::set_partial_many(&self.inner, key, offset_values)
        }
        fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            SyncWritableStorageTraits::erase(&self.inner, key)
        }
        fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            SyncWritableStorageTraits::erase_prefix(&self.inner, prefix)
        }
        fn supports_set_partial(&self) -> bool {
            true
        }
        fn flush(&self) -> Result<(), StorageError> {
            self.flushes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for Target {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            AsyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges).await
        }
        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            AsyncReadableStorageTraits::size_key(&self.inner, key).await
        }
        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncListableStorageTraits for Target {
        async fn list(&self) -> Result<StoreKeys, StorageError> {
            AsyncListableStorageTraits::list(&self.inner).await
        }
        async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
            AsyncListableStorageTraits::list_prefix(&self.inner, prefix).await
        }
        async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            AsyncListableStorageTraits::list_dir(&self.inner, prefix).await
        }
        async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
            AsyncListableStorageTraits::size_prefix(&self.inner, prefix).await
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for Target {
        async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            self.check_set()?;
            AsyncWritableStorageTraits::set(&self.inner, key, value).await
        }
        async fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            self.check_set()?;
            AsyncWritableStorageTraits::set_partial_many(&self.inner, key, offset_values).await
        }
        async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase(&self.inner, key).await
        }
        async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            AsyncWritableStorageTraits::erase_prefix(&self.inner, prefix).await
        }
        fn supports_set_partial(&self) -> bool {
            true
        }
        async fn flush(&self) -> Result<(), StorageError> {
            self.flushes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    type Adapter = DeferredWriteStorageAdapter<MemoryStore, Target>;

    fn adapter() -> (Arc<MemoryStore>, Arc<Target>, Adapter) {
        let staging = Arc::new(MemoryStore::new());
        let target = Arc::new(Target::default());
        let adapter = DeferredWriteStorageAdapter::new(staging.clone(), target.clone());
        (staging, target, adapter)
    }

    fn key(key: &str) -> StoreKey {
        key.parse().unwrap()
    }

    #[test]
    fn deferred_write_store_test() -> Result<(), Box<dyn Error>> {
        let (staging, target, adapter) = adapter();
        store_test::store_write(&adapter)?;
        store_test::store_read(&adapter)?;
        store_test::store_list(&adapter)?;
        store_test::store_list_size(&adapter)?;
        assert_eq!(target.sets.load(Ordering::SeqCst), 0);
        assert!(SyncListableStorageTraits::list(&target.inner)?.is_empty());

        SyncWritableStorageTraits::flush(&adapter)?;
        assert_eq!(target.flushes.load(Ordering::SeqCst), 1);
        assert!(SyncListableStorageTraits::list(&*staging)?.is_empty());
        store_test::store_read(&target.inner)?;
        store_test::store_list(&target.inner)?;
        store_test::store_list_size(&target.inner)?;
        store_test::store_read(&adapter)?;
        store_test::store_list(&adapter)?;
        store_test::store_list_size(&adapter)?;
        // Rewriting through the adapter over a populated target (erase_prefix of the root first).
        store_test::store_write(&adapter)?;
        store_test::store_read(&adapter)?;
        store_test::store_list(&adapter)?;
        store_test::store_list_size(&adapter)?;
        SyncWritableStorageTraits::flush(&adapter)?;
        store_test::store_list(&target.inner)?;
        Ok(())
    }

    #[test]
    fn deferred_write_erasures() -> Result<(), Box<dyn Error>> {
        let (_staging, target, adapter) = adapter();
        for k in ["a", "p/x", "p/y", "q/z", "r/s"] {
            SyncWritableStorageTraits::set(&target.inner, &key(k), vec![0].into())?;
        }
        SyncWritableStorageTraits::erase(&adapter, &key("a"))?;
        SyncWritableStorageTraits::erase_prefix(&adapter, &"p/".parse()?)?;
        SyncWritableStorageTraits::set(&adapter, &key("p/y"), vec![1].into())?;
        SyncWritableStorageTraits::erase(&adapter, &key("q/z"))?;

        assert!(SyncReadableStorageTraits::get(&adapter, &key("a"))?.is_none());
        assert!(SyncReadableStorageTraits::get(&adapter, &key("p/x"))?.is_none());
        assert!(SyncReadableStorageTraits::size_key(&adapter, &key("q/z"))?.is_none());
        assert_eq!(
            SyncReadableStorageTraits::get(&adapter, &key("p/y"))?,
            Some(vec![1].into())
        );
        assert_eq!(
            SyncListableStorageTraits::list(&adapter)?,
            vec![key("p/y"), key("r/s")]
        );
        let list_dir = SyncListableStorageTraits::list_dir(&adapter, &StorePrefix::root())?;
        assert!(list_dir.keys().is_empty());
        assert_eq!(list_dir.prefixes(), &["p/".parse()?, "r/".parse()?]);
        assert_eq!(SyncListableStorageTraits::size(&adapter)?, 2);

        SyncWritableStorageTraits::flush(&adapter)?;
        assert_eq!(
            SyncListableStorageTraits::list(&target.inner)?,
            vec![key("p/y"), key("r/s")]
        );
        assert_eq!(
            SyncReadableStorageTraits::get(&target.inner, &key("p/y"))?,
            Some(vec![1].into())
        );
        Ok(())
    }

    #[test]
    fn deferred_write_partial_keeps_target_bytes() -> Result<(), Box<dyn Error>> {
        let (_staging, target, adapter) = adapter();
        SyncWritableStorageTraits::set(&target.inner, &key("k"), vec![1, 2, 3, 4].into())?;
        SyncWritableStorageTraits::set_partial(&adapter, &key("k"), 1, vec![9].into())?;
        SyncWritableStorageTraits::set_partial(&adapter, &key("k"), 4, vec![5].into())?;
        assert_eq!(
            SyncReadableStorageTraits::get(&adapter, &key("k"))?,
            Some(vec![1, 9, 3, 4, 5].into())
        );
        assert_eq!(
            SyncReadableStorageTraits::get(&target.inner, &key("k"))?,
            Some(vec![1, 2, 3, 4].into())
        );
        SyncWritableStorageTraits::flush(&adapter)?;
        assert_eq!(
            SyncReadableStorageTraits::get(&target.inner, &key("k"))?,
            Some(vec![1, 9, 3, 4, 5].into())
        );

        // A partial write after an erase does not see the erased value.
        SyncWritableStorageTraits::erase(&adapter, &key("k"))?;
        SyncWritableStorageTraits::set_partial(&adapter, &key("k"), 1, vec![7].into())?;
        assert_eq!(
            SyncReadableStorageTraits::get(&adapter, &key("k"))?,
            Some(vec![0, 7].into())
        );
        Ok(())
    }

    #[test]
    fn deferred_write_flush_retry() -> Result<(), Box<dyn Error>> {
        let (staging, target, adapter) = adapter();
        SyncWritableStorageTraits::set(&target.inner, &key("erased"), vec![0].into())?;
        SyncWritableStorageTraits::erase(&adapter, &key("erased"))?;
        SyncWritableStorageTraits::set(&adapter, &key("a"), vec![1].into())?;
        SyncWritableStorageTraits::set(&adapter, &key("b"), vec![2].into())?;
        target.fail_next_set.store(true, Ordering::SeqCst);
        assert!(SyncWritableStorageTraits::flush(&adapter).is_err());
        assert_eq!(target.flushes.load(Ordering::SeqCst), 0);
        assert_eq!(
            SyncListableStorageTraits::list(&*staging)?,
            vec![key("a"), key("b")]
        );
        assert_eq!(
            SyncListableStorageTraits::list(&adapter)?,
            vec![key("a"), key("b")]
        );

        SyncWritableStorageTraits::flush(&adapter)?;
        assert_eq!(target.flushes.load(Ordering::SeqCst), 1);
        assert!(SyncListableStorageTraits::list(&*staging)?.is_empty());
        assert_eq!(
            SyncListableStorageTraits::list(&target.inner)?,
            vec![key("a"), key("b")]
        );
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_deferred_write_store_test() -> Result<(), Box<dyn Error>> {
        let (staging, target, adapter) = adapter();
        let adapter = adapter.with_flush_concurrency(NonZeroUsize::new(2).unwrap());
        store_test::async_store_write(&adapter).await?;
        store_test::async_store_read(&adapter).await?;
        store_test::async_store_list(&adapter).await?;
        store_test::async_store_list_size(&adapter).await?;
        assert_eq!(target.sets.load(Ordering::SeqCst), 0);
        assert!(AsyncListableStorageTraits::list(&target.inner)
            .await?
            .is_empty());

        target.fail_next_set.store(true, Ordering::SeqCst);
        assert!(AsyncWritableStorageTraits::flush(&adapter).await.is_err());
        assert_eq!(target.flushes.load(Ordering::SeqCst), 0);
        store_test::async_store_read(&adapter).await?;
        store_test::async_store_list(&adapter).await?;

        AsyncWritableStorageTraits::flush(&adapter).await?;
        assert_eq!(target.flushes.load(Ordering::SeqCst), 1);
        assert!(AsyncListableStorageTraits::list(&*staging)
            .await?
            .is_empty());
        store_test::async_store_read(&target.inner).await?;
        store_test::async_store_list(&target.inner).await?;
        store_test::async_store_list_size(&target.inner).await?;
        store_test::async_store_read(&adapter).await?;
        store_test::async_store_list(&adapter).await?;
        store_test::async_store_list_size(&adapter).await?;
        Ok(())
    }
}
