//! A filesystem store for the [`zarrs`](https://docs.rs/zarrs/latest/zarrs/index.html) crate.
//!
//! This implementation is conformant with the filesystem store defined in the Zarr V3 specification: <https://zarr-specs.readthedocs.io/en/latest/v3/stores/filesystem/index.html>.
//!
//! ## Licence
//! `zarrs_filesystem` is licensed under either of
//! - the Apache License, Version 2.0 [LICENSE-APACHE](https://docs.rs/crate/zarrs_filesystem/latest/source/LICENCE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0> or
//! - the MIT license [LICENSE-MIT](https://docs.rs/crate/zarrs_filesystem/latest/source/LICENCE-MIT) or <http://opensource.org/licenses/MIT>, at your option.

use bytes::BytesMut;
use thiserror::Error;
use walkdir::WalkDir;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError};
use zarrs_storage::{
    Bytes, CowBytes, MaybeBytes, MultipartCapabilities, MultipartPatch, OffsetBytesIterator,
    PartialReadMeta, PartialReadOptions, ReadCoalescing, ReadHints, StorageError, StoreKey,
    StoreKeyError, StoreKeys, StoreKeysPrefixes, StorePrefix, StorePrefixes, SyncBytesIterator,
    SyncListableStorageTraits, SyncMaybeBytesIterator, SyncMultipartWriter,
    SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints, WritePayload,
};

#[cfg(target_os = "linux")]
mod direct_io;
mod flush;
mod multipart;
mod staging;
use flush::FlushState;
use lru::LruCache;
use multipart::{FilesystemMultipartWriter, MULTIPART_PREFERRED_PART_SIZE};
use positioned_io::{RandomAccessFile, ReadAt, WriteAt};
use staging::{is_staging_file, StagingFile};
use std::fs::OpenOptions;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(target_os = "linux")]
use direct_io::{MetadataExt, OpenOptionsExt, O_DIRECT};

// // Register the store.
// inventory::submit! {
//     ReadableStorePlugin::new("file", |uri| Ok(Arc::new(create_store_filesystem(uri)?)))
// }
// inventory::submit! {
//     WritableStorePlugin::new("file", |uri| Ok(Arc::new(create_store_filesystem(uri)?)))
// }
// inventory::submit! {
//     ListableStorePlugin::new("file", |uri| Ok(Arc::new(create_store_filesystem(uri)?)))
// }
// inventory::submit! {
//     ReadableWritableStorePlugin::new("file", |uri| Ok(Arc::new(create_store_filesystem(uri)?)))
// }

// #[allow(clippy::similar_names)]
// fn create_store_filesystem(uri: &str) -> Result<SyncFilesystemStore, StorePluginCreateError> {
//     let url = url::Url::parse(uri)?;
//     let path = std::path::PathBuf::from(url.path());
//     SyncFilesystemStore::new(path).map_err(|e| StorePluginCreateError::Other(e.to_string()))
// }

/// For `O_DIRECT`, we need a buffer that is aligned to the page size and is a
/// multiple of the page size.
fn bytes_aligned(size: usize) -> BytesMut {
    let align = page_size::get();
    let mut bytes = BytesMut::with_capacity(size + 2 * align);
    let offset = bytes.as_ptr().align_offset(align);
    bytes.split_off(offset)
}

/// What a [`SyncFilesystemStore`] write guarantees after a power failure or operating system crash.
///
/// A process crash never loses a write that has returned, whatever the mode.
///
/// The mode decides how much each write synchronises, and
/// [`flush`](SyncWritableStorageTraits::flush) synchronises the rest, so that writes share its
/// cost. Once `flush` returns, the writes before it are durable in every mode.
///
/// | Mode | Each write synchronises | `flush` synchronises | A power failure before `flush` leaves a recent write |
/// |---|---|---|---|
/// | [`None`](Self::None) | nothing | file data and directories | missing, empty or partly written |
/// | [`Ordered`](Self::Ordered) | file data | directories | old or new (with atomic writes); it may revert |
/// | [`Durable`](Self::Durable) | file data and directories | nothing | durable |
///
/// On Linux, `flush` calls `syncfs` on the filesystem holding the store, which is much faster
/// than synchronising each file. It also writes back any other dirty data on that filesystem, and
/// does not cover filesystems mounted within the store. Elsewhere, `flush` synchronises each file
/// and directory written since the last `flush`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WriteDurability {
    /// Do not synchronise writes; [`flush`](SyncWritableStorageTraits::flush) synchronises them.
    ///
    /// The default: writes share the cost of synchronisation at each `flush`.
    ///
    /// Fastest for many small writes because they stay in the OS page cache, but write-back
    /// errors are reported only by `flush`, and after a power failure before `flush` a recently
    /// written value may be missing, empty or partly written, even with atomic writes.
    #[default]
    None,
    /// Synchronise file data with [`std::fs::File::sync_data`] before returning or renaming into
    /// place; [`flush`](SyncWritableStorageTraits::flush) synchronises directories.
    ///
    /// Write-back errors are reported. With atomic writes, a key holds its old or its new value
    /// after a power failure, never a partly written one, but a write that has returned before
    /// `flush` may be lost because the directory entry is not synchronised.
    Ordered,
    /// As [`Ordered`](Self::Ordered), and also synchronise the directory holding the file after
    /// creating, renaming or erasing it, and the parent of each directory created or erased for it.
    ///
    /// A write or erase that has returned survives a power failure, so
    /// [`flush`](SyncWritableStorageTraits::flush) does nothing. Directories are not synchronised
    /// on non-Unix platforms.
    Durable,
}

impl WriteDurability {
    pub(crate) fn sync_file(self, file: &std::fs::File) -> std::io::Result<()> {
        match self {
            Self::None => Ok(()),
            Self::Ordered | Self::Durable => file.sync_data(),
        }
    }
}

/// An empty path (the parent of a relative single-component path) is the current directory.
fn dir_or_current(dir: &Path) -> &Path {
    if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    }
}

pub(crate) fn ignore_not_found(result: std::io::Result<()>) -> std::io::Result<()> {
    match result {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// The nearest existing ancestor of `path`, including `path` itself, or else the current directory.
fn existing_ancestor(path: &Path) -> &Path {
    path.ancestors()
        .map(dir_or_current)
        .find(|dir| dir.exists())
        .unwrap_or(Path::new("."))
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir_or_current(dir))?.sync_all()
}

#[cfg(not(unix))]
#[allow(clippy::unnecessary_wraps)]
fn sync_dir(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Prepare `flush` for a write to `path`, and create the missing parent directories of `path`.
///
/// The parent of each directory created is recorded with [`FlushState::dir_changed`] (and so
/// synchronised if [`WriteDurability::Durable`]). The caller records the directory holding `path`
/// with [`FlushState::file_written`] after it creates or renames the file.
pub(crate) fn create_parent_dirs(path: &Path, flush: &FlushState) -> std::io::Result<()> {
    flush.prepare()?;
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    if parent.exists() {
        return Ok(());
    }
    let existing_ancestor = flush.records_dirs().then(|| existing_ancestor(parent));
    std::fs::create_dir_all(parent)?;
    if let Some(existing_ancestor) = existing_ancestor {
        for dir in parent.ancestors().skip(1).map(dir_or_current) {
            flush.dir_changed(dir)?;
            if dir == existing_ancestor {
                break;
            }
        }
    }
    Ok(())
}

/// Which [`SyncFilesystemStore`] writes replace a value atomically.
///
/// An atomic write goes to a unique sibling temporary file `.<name>.<pid>.<counter>.zarrs.tmp`,
/// applies the configured [`WriteDurability`], and is renamed into place. A failed write leaves the
/// existing value intact and removes the temporary file. Temporary files are excluded from store
/// listings and size calculations.
///
/// An atomic write replaces the file at the key with a new file: a symbolic or hard link at the
/// key is replaced rather than written through, and the new file has the default permissions
/// (subject to the umask) rather than those of the file it replaces.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WriteAtomicity {
    /// Write in place.
    ///
    /// Fewest metadata operations (no rename), but a failed write or a crash can leave a partly
    /// written value.
    None,
    /// Replace whole values (`set`, `set_payload`, multipart writes) atomically.
    ///
    /// Partial writes ([`SyncWritableStorageTraits::set_partial_many`]) stay in place and
    /// non-atomic, so they cost only the bytes written.
    #[default]
    WholeValues,
    /// Costly: every partial write copies the whole value. Replace whole values atomically, and
    /// stage partial writes too: copy the existing value, patch the copy, and rename it into place.
    ///
    /// For example, appending 64 KiB to a 64 MiB value took 28–99 ms on ext4, against 0.01–1.4 ms
    /// in place. On Linux the copy stays in the kernel (`copy_file_range`), and shares the
    /// existing data on filesystems with reflinks (e.g. btrfs, XFS), so it costs about the bytes
    /// written there.
    All,
}

/// Options for use with [`SyncFilesystemStore`]
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct FilesystemStoreOptions {
    write_atomicity: WriteAtomicity,
    direct_io: bool,
    file_handle_cache_size: usize,
    write_durability: WriteDurability,
}

impl FilesystemStoreOptions {
    /// Set which writes replace a value atomically (default: [`WriteAtomicity::WholeValues`]).
    pub fn write_atomicity(&mut self, write_atomicity: WriteAtomicity) -> &mut Self {
        self.write_atomicity = write_atomicity;
        self
    }

    /// Set whether or not to enable direct I/O. Needs support from the
    /// operating system (currently only Linux) and file system.
    pub fn direct_io(&mut self, direct_io: bool) -> &mut Self {
        self.direct_io = direct_io;
        self
    }

    /// Set the write durability mode (default: [`WriteDurability::None`]).
    ///
    /// Controls which files and directories writes synchronise before returning success.
    pub fn write_durability(&mut self, write_durability: WriteDurability) -> &mut Self {
        self.write_durability = write_durability;
        self
    }

    /// Set the capacity of the file handle cache (default: 0, disabled).
    ///
    /// If nonzero, up to `file_handle_cache_size` files are kept open in a least-recently-used
    /// cache and reused across [partial read](SyncReadableStorageTraits::get_partial_many) calls,
    /// rather than each call opening and closing the file it reads from.
    /// This substantially reduces filesystem metadata operations (`open`/`stat`/`close`) when many
    /// byte ranges are read from the same files, such as partial reads of sharded arrays.
    /// It is particularly beneficial on network filesystems (e.g. Lustre, NFS), where each
    /// metadata operation is a server round trip.
    ///
    /// Cached file handles count towards the process open-file limit (e.g. `ulimit -n` on POSIX
    /// systems); choose a capacity comfortably below that limit.
    ///
    /// Cached handles are invalidated on writes and erases through this store, but not on external
    /// modification of the underlying files.
    /// A read that races a write of the same key (which this store does not support, see
    /// [`SyncFilesystemStore`]) may cache a handle for the pre-write file, which is then served to
    /// subsequent reads until it is evicted.
    /// This option has no effect on reads with [`direct_io`](Self::direct_io) enabled.
    pub fn file_handle_cache_size(&mut self, file_handle_cache_size: usize) -> &mut Self {
        self.file_handle_cache_size = file_handle_cache_size;
        self
    }
}

/// A cached open file handle and its size at open time.
#[derive(Debug)]
pub(crate) struct CachedFile {
    file: RandomAccessFile,
    size: u64,
}

pub(crate) type HandleCache = Mutex<LruCache<StoreKey, Arc<CachedFile>>>;

/// Evict the cached file handle for `key`, if any.
pub(crate) fn evict_handle(cache: &HandleCache, key: &StoreKey) {
    cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop(key);
}

/// A synchronous file system store.
///
/// See <https://zarr-specs.readthedocs.io/en/latest/v3/stores/filesystem/index.html>.
///
/// Operations on distinct keys may be performed concurrently. As with any `zarrs` store, it is the
/// responsibility of the consumer to ensure that a key is not written concurrently with any other
/// read or write of that key; the store performs no locking of its own.
///
/// By default, whole-value writes (`set`, `set_payload`) write to a unique sibling temporary file
/// and atomically rename it into place (configurable via [`FilesystemStoreOptions::write_atomicity`]),
/// and partial writes (`set_partial_many`) update the destination file in place and are
/// non-atomic.
///
/// By default, writes are not synchronised: call [`flush`](SyncWritableStorageTraits::flush) to
/// make the writes before it survive a power failure. [`WriteDurability`] can instead synchronise
/// each write before it returns (configurable via [`FilesystemStoreOptions::write_durability`]).
///
/// Prefix operations ([`erase_prefix`](SyncWritableStorageTraits::erase_prefix),
/// [`list_prefix`](SyncListableStorageTraits::list_prefix) and
/// [`list_dir`](SyncListableStorageTraits::list_dir)) must likewise not overlap operations on keys under
/// that prefix.
#[derive(Debug)]
pub struct SyncFilesystemStore {
    inner: Arc<StoreInner>,
    sort: bool,
}

/// The state of a [`SyncFilesystemStore`], shared with its staging files.
#[derive(Debug)]
pub(crate) struct StoreInner {
    base_path: PathBuf,
    options: FilesystemStoreOptions,
    handle_cache: Option<HandleCache>,
    flush: FlushState,
}

/// Alias for [`SyncFilesystemStore`].
pub type FilesystemStore = SyncFilesystemStore;

impl SyncFilesystemStore {
    /// Create a new file system store at a given `base_path`.
    ///
    /// # Errors
    /// Returns a [`FilesystemStoreCreateError`] if `base_path` is empty.
    pub fn new<P: AsRef<Path>>(base_path: P) -> Result<Self, FilesystemStoreCreateError> {
        Self::new_with_options(base_path, FilesystemStoreOptions::default())
    }

    /// Create a new file system store at a given `base_path` and `options`.
    ///
    /// # Errors
    /// Returns a [`FilesystemStoreCreateError`] if `base_path` is empty.
    pub fn new_with_options<P: AsRef<Path>>(
        base_path: P,
        options: FilesystemStoreOptions,
    ) -> Result<Self, FilesystemStoreCreateError> {
        let base_path = base_path.as_ref().to_path_buf();
        if base_path.to_str().is_none() {
            return Err(FilesystemStoreCreateError::InvalidBasePath(base_path));
        }
        let flush = FlushState::new(options.write_durability, &base_path);
        Ok(Self::from_parts(base_path, options, flush))
    }

    fn from_parts(base_path: PathBuf, options: FilesystemStoreOptions, flush: FlushState) -> Self {
        let handle_cache = NonZeroUsize::new(options.file_handle_cache_size)
            .map(|capacity| Mutex::new(LruCache::new(capacity)));
        Self {
            inner: Arc::new(StoreInner {
                base_path,
                options,
                handle_cache,
                flush,
            }),
            sort: false,
        }
    }

    /// Makes the store sort directories/files when walking.
    #[must_use]
    pub const fn sorted(mut self) -> Self {
        self.sort = true;
        self
    }

    /// Maps a [`StoreKey`] to a filesystem [`PathBuf`].
    #[must_use]
    pub fn key_to_fspath(&self, key: &StoreKey) -> PathBuf {
        let mut path = self.inner.base_path.clone();
        if !key.as_str().is_empty() {
            path.push(key.as_str().strip_prefix('/').unwrap_or(key.as_str()));
        }
        path
    }

    /// Maps a filesystem [`PathBuf`] to a [`StoreKey`].
    fn fspath_to_key(&self, path: &std::path::Path) -> Result<StoreKey, StoreKeyError> {
        let path = pathdiff::diff_paths(path, &self.inner.base_path)
            .ok_or_else(|| StoreKeyError::from(path.to_str().unwrap_or_default().to_string()))?;
        let path_str = path.to_string_lossy();
        #[cfg(target_os = "windows")]
        {
            StoreKey::new(path_str.replace('\\', "/"))
        }
        #[cfg(not(target_os = "windows"))]
        {
            StoreKey::new(path_str)
        }
    }

    /// Maps a store [`StorePrefix`] to a filesystem [`PathBuf`].
    #[must_use]
    pub fn prefix_to_fs_path(&self, prefix: &StorePrefix) -> PathBuf {
        let mut path = self.inner.base_path.clone();
        path.push(prefix.as_str());
        path
    }

    /// Open the file for `key`, or retrieve/populate the cached handle if the file handle cache is
    /// enabled.
    ///
    /// Returns [`None`] if the file does not exist.
    ///
    /// The cached handle records the file size at open time, so it is only valid while the file is
    /// not being written. Writes to `key` must not overlap a read of `key`: a read that races a
    /// write may cache a handle for the pre-write file, which is then served to subsequent reads
    /// until it is evicted.
    fn open_or_cached(&self, key: &StoreKey) -> Result<Option<Arc<CachedFile>>, StorageError> {
        if let Some(cache) = &self.inner.handle_cache {
            if let Some(handle) = cache.lock().unwrap().get(key) {
                return Ok(Some(handle.clone()));
            }
        }

        let file = match RandomAccessFile::open(self.key_to_fspath(key)) {
            Ok(file) => file,
            Err(err) => {
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Ok(None);
                }
                return Err(err.into());
            }
        };
        let size = positioned_io::Size::size(&file)?
            .ok_or_else(|| StorageError::Other("Could not determine file size".to_string()))?;
        let handle = Arc::new(CachedFile { file, size });

        if let Some(cache) = &self.inner.handle_cache {
            cache.lock().unwrap().put(key.clone(), handle.clone());
        }
        Ok(Some(handle))
    }

    /// Invalidate the cached file handle for `key`, if any.
    ///
    /// Must be called before mutating the file for `key`.
    fn invalidate_handle(&self, key: &StoreKey) {
        if let Some(cache) = &self.inner.handle_cache {
            evict_handle(cache, key);
        }
    }

    /// Invalidate all cached file handles.
    fn invalidate_all_handles(&self) {
        if let Some(cache) = &self.inner.handle_cache {
            cache.lock().unwrap().clear();
        }
    }

    fn write_payload_to_file(
        file: &mut std::fs::File,
        payload: &WritePayload<'_>,
        enable_direct: bool,
    ) -> std::io::Result<()> {
        if enable_direct {
            let total_len = payload.len();
            if let WritePayload::Single(bytes) = payload {
                let need_copy = bytes.as_ptr().align_offset(page_size::get()) != 0
                    || !bytes.len().is_multiple_of(page_size::get());
                if !need_copy {
                    file.write_all(bytes)?;
                    file.set_len(total_len as u64)?;
                    return Ok(());
                }
            }

            let mut buf = bytes_aligned(total_len);
            for slice in payload.slices() {
                buf.extend_from_slice(slice);
            }
            let pad_size = buf.len().next_multiple_of(page_size::get()) - buf.len();
            buf.extend(std::iter::repeat_n(0, pad_size));
            file.write_all(&buf)?;
            file.set_len(total_len as u64)?;
        } else {
            staging::write_payload_vectored(file, payload)?;
        }
        Ok(())
    }

    fn set_payload_impl(
        &self,
        key: &StoreKey,
        payload: &WritePayload<'_>,
    ) -> Result<(), StorageError> {
        let mut flags = OpenOptions::new();
        let enable_direct =
            cfg!(target_os = "linux") && self.inner.options.direct_io && !payload.is_empty();

        #[cfg(target_os = "linux")]
        if enable_direct {
            flags.custom_flags(O_DIRECT);
        }

        if self.inner.options.write_atomicity != WriteAtomicity::None {
            let mut staging = StagingFile::create(self, key, &mut flags)?;
            Self::write_payload_to_file(staging.file_mut(), payload, enable_direct)?;
            staging.commit()
        } else {
            self.write_in_place(key, flags.truncate(true), |file| {
                Self::write_payload_to_file(file, payload, enable_direct)
            })
        }
    }

    /// Open the file for `key` with `flags`, creating it and its parent directories, then
    /// `write` to it and apply the configured durability.
    fn write_in_place(
        &self,
        key: &StoreKey,
        flags: &mut OpenOptions,
        write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    ) -> Result<(), StorageError> {
        self.invalidate_handle(key);

        let key_path = self.key_to_fspath(key);
        create_parent_dirs(&key_path, &self.inner.flush)?;

        let mut file = flags.write(true).create(true).open(&key_path)?;
        write(&mut file)?;

        // Surface write-back errors according to the configured durability mode.
        self.inner.options.write_durability.sync_file(&file)?;
        self.inner.flush.file_written(&key_path)?;
        Ok(())
    }

    /// Write each value at its offset, in place: the rest of the file is kept, and the file
    /// grows (zero-filled) when a value ends beyond it. The file is never read back nor
    /// rewritten whole, so a partial write costs the bytes written, whatever the file size
    /// (e.g. appending an inner chunk to a shard with partial encoding).
    ///
    /// Always buffered: the direct I/O path of [`Self::write_payload_to_file`] truncates the file to the
    /// written length.
    fn set_partial_impl(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'_>,
    ) -> Result<(), StorageError> {
        if self.inner.options.write_atomicity == WriteAtomicity::All {
            return self.set_partial_staged(key, offset_values);
        }

        self.write_in_place(key, OpenOptions::new().truncate(false), |file| {
            for (offset, value) in offset_values {
                file.write_all_at(offset, &value)?;
            }
            Ok(())
        })
    }

    /// Copy the value to a staging file, write each value at its offset, and rename it into place.
    ///
    /// `std::io::copy` between files uses `copy_file_range` on Linux.
    fn set_partial_staged(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'_>,
    ) -> Result<(), StorageError> {
        let mut staging = StagingFile::create(self, key, &mut OpenOptions::new())?;
        match std::fs::File::open(staging.key_path()) {
            Ok(mut value) => {
                std::io::copy(&mut value, staging.file_mut())?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let file = staging.file_mut();
        for (offset, value) in offset_values {
            file.write_all_at(offset, &value)?;
        }
        staging.commit()
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_lines)]
    fn get_partial_many_direct_io<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<Option<(SyncBytesIterator<'a>, u64)>, StorageError> {
        use std::collections::BTreeMap;
        use std::os::unix::fs::FileExt;

        // Open the file
        let mut flags = OpenOptions::new();
        flags.read(true);
        flags.custom_flags(O_DIRECT);
        let file = match flags.open(self.key_to_fspath(key)) {
            Ok(file) => file,
            Err(err) => {
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Ok(None);
                }
                return Err(err.into());
            }
        };

        let file_size: u64 = file.metadata()?.size();
        let ps = page_size::get() as u64;

        // Find intersected pages of the valid byte ranges
        let byte_ranges = byte_ranges
            .map(|byte_range| byte_range.checked_range(file_size).ok_or(byte_range))
            .collect::<Vec<_>>();
        let intersected_pages_coalesced = direct_io::coalesce_byte_ranges_with_page_size(
            byte_ranges.iter().filter_map(|range| range.clone().ok()),
            ps,
        );

        // Read intersected pages
        let mut page_bytes = BTreeMap::new();
        for pages in intersected_pages_coalesced {
            let num_pages = pages.0.end - pages.0.start;
            let offset = pages.0.start * ps;
            let length = usize::try_from(num_pages * ps).unwrap();
            let mut buf = bytes_aligned(length);
            let bytes_read = {
                let buf = buf.spare_capacity_mut();
                let buf = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), length)
                };
                FileExt::read_at(&file, buf, offset as u64)?
            };
            unsafe {
                buf.set_len(bytes_read);
            }
            page_bytes.insert(offset, buf.freeze());
        }

        // Extract the requested byte ranges
        let out = byte_ranges
            .into_iter()
            .map(|range| {
                use std::ops::Bound;

                let range = range.map_err(|byte_range| {
                    zarrs_storage::byte_range::InvalidByteRangeError::new(byte_range, file_size)
                })?;
                let start = range.start;
                let length = usize::try_from(range.end - range.start).unwrap();

                // Find the first element in page_bytes that is >= start_page_aligned
                let (intersected_pages_start, bytes) = page_bytes
                    .range((Bound::Unbounded, Bound::Included(&start)))
                    .next_back()
                    .ok_or_else(|| {
                        StorageError::Other(format!(
                            "Could not find intersected pages for byte range {range:?}"
                        ))
                    })?;
                // TODO: use upper bound when btree_cursors stabilises
                // let (intersected_pages_start, bytes) = page_bytes
                //     .upper_bound(Bound::Included(&start))
                //     .peek_prev()
                //     .ok_or_else(|| {
                //         StorageError::Other(format!(
                //             "Could not find intersected pages for byte range {byte_range}"
                //         ))
                //     })?;

                let offset = usize::try_from(start - *intersected_pages_start).unwrap();
                Ok(bytes.slice(offset..offset + length))
            })
            .collect::<Vec<_>>();
        Ok(Some((Box::new(out.into_iter()), file_size)))
    }
}

/// Read `byte_range` of `file` of `file_size` bytes.
fn read_range(
    file: &RandomAccessFile,
    file_size: u64,
    byte_range: ByteRange,
) -> Result<Bytes, StorageError> {
    let range = byte_range
        .checked_range(file_size)
        .ok_or_else(|| StorageError::from(InvalidByteRangeError::new(byte_range, file_size)))?;
    let offset = range.start;
    let length = usize::try_from(range.end - range.start).unwrap();

    // Read at position
    let mut buffer = Vec::with_capacity(length);
    let spare = buffer.spare_capacity_mut();
    // SAFETY: We're reading into uninitialised memory, which is safe because
    // read_exact_at will fill all bytes or return an error
    let slice = unsafe { std::slice::from_raw_parts_mut(spare.as_mut_ptr().cast::<u8>(), length) };
    file.read_exact_at(offset, slice)?;
    // SAFETY: read_exact_at succeeded, so all bytes are now initialised
    unsafe {
        buffer.set_len(length);
    }
    Ok(Bytes::from(buffer))
}

impl SyncReadableStorageTraits for SyncFilesystemStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        Ok(self
            .get_partial_many_with_meta(key, byte_ranges, &PartialReadOptions::default())?
            .map(|(iter, _)| iter))
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        if options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads (if_match) are not supported by SyncFilesystemStore"
                    .to_string(),
            ));
        }

        #[cfg(target_os = "linux")]
        if self.inner.options.direct_io {
            return Ok(self.get_partial_many_direct_io(key, byte_ranges)?.map(
                |(iter, file_size)| {
                    (
                        iter,
                        PartialReadMeta::default().with_total_size(Some(file_size)),
                    )
                },
            ));
        }

        // Open the file (or reuse a cached handle)
        let Some(handle) = self.open_or_cached(key)? else {
            return Ok(None);
        };
        let file = &handle.file;
        let file_size = handle.size;

        let out = byte_ranges
            .map(|byte_range| read_range(file, file_size, byte_range))
            .collect::<Vec<_>>();

        Ok(Some((
            Box::new(out.into_iter()),
            PartialReadMeta::default().with_total_size(Some(file_size)),
        )))
    }

    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        #[cfg(target_os = "linux")]
        if self.inner.options.direct_io {
            return self
                .get_partial_many_direct_io(key, Box::new([byte_range].into_iter()))?
                .map(|(mut bytes, _)| bytes.next().expect("one byte range"))
                .transpose();
        }
        let Some(handle) = self.open_or_cached(key)? else {
            return Ok(None);
        };
        read_range(&handle.file, handle.size, byte_range).map(Some)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let key_path = self.key_to_fspath(key);
        Ok(std::fs::metadata(key_path)
            .ok()
            .map(|metadata| metadata.len()))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }

    fn read_hints(&self) -> ReadHints {
        ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_coalescing(Some(ReadCoalescing::new(4 * 1024, 1024 * 1024)))
    }
}

impl SyncWritableStorageTraits for SyncFilesystemStore {
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let payload = WritePayload::Single(value);
        self.set_payload_impl(key, &payload)
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.set_payload_impl(key, &value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.set_partial_impl(key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.invalidate_handle(key);

        self.inner.flush.prepare()?;
        let key_path = self.key_to_fspath(key);
        match std::fs::remove_file(&key_path) {
            Ok(()) => Ok(self.inner.flush.removed(&key_path)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.invalidate_all_handles();

        self.inner.flush.prepare()?;
        let prefix_path = self.prefix_to_fs_path(prefix);
        match std::fs::remove_dir_all(&prefix_path) {
            Ok(()) => Ok(self.inner.flush.removed(&prefix_path)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    fn supports_set_partial(&self) -> bool {
        true
    }

    fn write_hints(&self) -> WriteHints {
        let multipart = if self.inner.options.direct_io {
            MultipartCapabilities::default()
        } else {
            MultipartCapabilities::default()
                .with_supported(true)
                .with_patch(MultipartPatch::Anywhere)
                .with_min_part_size(0)
                .with_preferred_part_size(MULTIPART_PREFERRED_PART_SIZE)
        };
        WriteHints::default()
            .with_supports_set_partial(true)
            .with_atomic_replace(self.inner.options.write_atomicity != WriteAtomicity::None)
            .with_multipart(multipart)
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        if self.inner.options.direct_io {
            return Err(StorageError::Unsupported(
                "multipart writes are not supported with direct I/O".to_string(),
            ));
        }
        Ok(Box::new(FilesystemMultipartWriter::new(self, key)?))
    }

    fn flush(&self) -> Result<(), StorageError> {
        Ok(self.inner.flush.flush()?)
    }
}

fn is_value_file(entry: &walkdir::DirEntry) -> bool {
    !is_staging_file(entry.file_name()) && entry.path().is_file()
}

/// The total size of the value files under `dir`, with one `stat` per file.
fn size_of_files(dir: &Path) -> u64 {
    WalkDir::new(dir)
        .into_iter()
        .filter_map(std::result::Result::ok)
        .filter(|entry| !is_staging_file(entry.file_name()))
        .filter_map(|entry| std::fs::metadata(entry.path()).ok())
        .filter(std::fs::Metadata::is_file)
        .map(|metadata| metadata.len())
        .sum()
}

impl SyncListableStorageTraits for SyncFilesystemStore {
    fn list(&self) -> Result<StoreKeys, StorageError> {
        Ok(WalkDir::new(&self.inner.base_path)
            .sort_by_file_name()
            .into_iter()
            .filter_map(std::result::Result::ok)
            .filter(is_value_file)
            .filter_map(|v| self.fspath_to_key(v.path()).ok())
            .collect())
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        Ok(WalkDir::new(self.prefix_to_fs_path(prefix))
            .sort_by_file_name()
            .into_iter()
            .filter_map(std::result::Result::ok)
            .filter(is_value_file)
            .filter_map(|v| self.fspath_to_key(v.path()).ok())
            .collect())
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let prefix_path = self.prefix_to_fs_path(prefix);
        let mut keys: StoreKeys = vec![];
        let mut prefixes: StorePrefixes = vec![];
        let dir = std::fs::read_dir(prefix_path);
        if let Ok(dir) = dir {
            for entry in dir {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(err) => return Err(err.into()),
                };
                let fs_path = entry.path();
                let Some(file_name) = fs_path.file_name() else {
                    continue;
                };
                if is_staging_file(file_name) {
                    continue;
                }
                let Some(name_str) = file_name.to_str() else {
                    continue;
                };
                if fs_path.is_dir() {
                    prefixes.push(StorePrefix::new(
                        prefix.as_str().to_string() + name_str + "/",
                    )?);
                } else {
                    keys.push(StoreKey::new(prefix.as_str().to_owned() + name_str)?);
                }
            }
        }
        if self.sort {
            keys.sort();
            prefixes.sort();
        }

        Ok(StoreKeysPrefixes::new(keys, prefixes))
    }

    fn size(&self) -> Result<u64, StorageError> {
        Ok(size_of_files(&self.inner.base_path))
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        Ok(size_of_files(&self.prefix_to_fs_path(prefix)))
    }
}

/// A filesystem store creation error.
#[derive(Debug, Error)]
pub enum FilesystemStoreCreateError {
    /// An IO error.
    #[error(transparent)]
    IOError(#[from] std::io::Error),
    /// The path is not valid on this system.
    #[error("base path {0} is not valid")]
    InvalidBasePath(PathBuf),
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn tracked_flush() -> Result<(), Box<dyn Error>> {
        for durability in [WriteDurability::None, WriteDurability::Ordered] {
            for atomicity in [
                WriteAtomicity::None,
                WriteAtomicity::WholeValues,
                WriteAtomicity::All,
            ] {
                let path = tempfile::TempDir::new()?;
                let mut options = FilesystemStoreOptions::default();
                options
                    .write_atomicity(atomicity)
                    .write_durability(durability);
                let store = SyncFilesystemStore::from_parts(
                    path.path().to_path_buf(),
                    options,
                    FlushState::tracked(durability == WriteDurability::None),
                )
                .sorted();
                zarrs_storage::store_test::store_write(&store)?;
                store.set_partial(&StoreKey::new("a/b")?, 4, Bytes::from_static(b"").into())?;
                store.flush()?;
                zarrs_storage::store_test::store_read(&store)?;
                zarrs_storage::store_test::store_list(&store)?;
            }
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn tracked_flush_reports_sync_errors() -> Result<(), Box<dyn Error>> {
        let path = tempfile::TempDir::new()?;
        let mut options = FilesystemStoreOptions::default();
        options
            .write_atomicity(WriteAtomicity::None)
            .write_durability(WriteDurability::None);
        let store = SyncFilesystemStore::from_parts(
            path.path().to_path_buf(),
            options,
            FlushState::tracked(true),
        );
        // /dev/null accepts writes but rejects fsync.
        let key = StoreKey::new("null")?;
        std::os::unix::fs::symlink("/dev/null", store.key_to_fspath(&key))?;
        store.set(&key, Bytes::from_static(b"value").into())?;
        match store.flush() {
            Err(StorageError::IOError(err)) => assert_eq!(err.raw_os_error(), Some(libc::EINVAL)),
            result => panic!("expected a sync error, got {result:?}"),
        }
        // The failed paths are cleared.
        store.flush()?;
        Ok(())
    }
}
