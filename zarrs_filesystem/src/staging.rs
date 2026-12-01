//! Atomic staging files and vectored writes for [`SyncFilesystemStore`](crate::SyncFilesystemStore).

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, IoSlice, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use zarrs_storage::{StorageError, StoreKey, WritePayload};

use crate::flush::FlushState;
use crate::{
    create_parent_dirs, evict_handle, ignore_not_found, HandleCache, SyncFilesystemStore,
    WriteDurability,
};

/// The suffix of the temporary staging file used by atomic and multipart writes.
pub(crate) const STAGING_SUFFIX: &str = ".zarrs.tmp";

/// Returns `true` if `file_name` is a temporary staging file created by an atomic or multipart write.
pub(crate) fn is_staging_file(file_name: &std::ffi::OsStr) -> bool {
    file_name
        .to_str()
        .is_some_and(|name| name.starts_with('.') && name.ends_with(STAGING_SUFFIX))
}

/// Process-local monotonic counter to keep sibling staging filenames unique across concurrent writes.
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The longest prefix of the key's file name kept in a staging file name, so that
/// `.<prefix>.<pid>.<counter>.zarrs.tmp` fits in a 255-byte file name (pid ≤ 10 digits,
/// counter ≤ 20 digits). The pid and counter keep the name unique.
const MAX_STAGING_NAME_PREFIX: usize = 200;

/// Maximum number of `IoSlice` buffers submitted per `write_vectored` syscall.
const MAX_SLICES: usize = 64;

/// Write all of `slices` to `file` in order using vectored I/O.
pub(crate) fn write_all_vectored(
    file: &mut File,
    mut slices: &mut [IoSlice<'_>],
) -> std::io::Result<()> {
    while !slices.is_empty() {
        match file.write_vectored(slices) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(written) => IoSlice::advance_slices(&mut slices, written),
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Write a [`WritePayload`] to `file` using vectored I/O when non-contiguous.
pub(crate) fn write_payload_vectored(
    file: &mut File,
    payload: &WritePayload<'_>,
) -> std::io::Result<()> {
    match payload {
        WritePayload::Single(bytes) => file.write_all(bytes),
        WritePayload::Vectored(_) => {
            let mut io_slices = [IoSlice::new(&[]); MAX_SLICES];
            let mut slices = payload.slices().peekable();
            while slices.peek().is_some() {
                let mut count = 0;
                for (slot, slice) in io_slices.iter_mut().zip(slices.by_ref()) {
                    *slot = IoSlice::new(slice);
                    count += 1;
                }
                write_all_vectored(file, &mut io_slices[..count])?;
            }
            Ok(())
        }
    }
}

/// A unique sibling temporary file `.<name>.<pid>.<counter>.zarrs.tmp` that atomically replaces
/// the destination on [`commit`](Self::commit), and is unlinked on [`remove`](Self::remove) or drop.
pub(crate) struct StagingFile {
    // Declared before `path`, so the file is closed before it is unlinked on drop.
    file: File,
    path: StagingPath,
    key_path: PathBuf,
    durability: WriteDurability,
    /// The handle cache and key to evict on commit, if the cache is enabled.
    evict: Option<(HandleCache, StoreKey)>,
    flush: Arc<FlushState>,
}

/// The path of a staging file, unlinked on drop unless disarmed.
struct StagingPath {
    path: PathBuf,
    armed: bool,
}

impl StagingPath {
    /// Keep the file at the path, e.g. after it is renamed away.
    fn disarm(mut self) {
        self.armed = false;
    }

    /// Unlink the file, if it still exists.
    fn remove(mut self) -> std::io::Result<()> {
        self.armed = false;
        ignore_not_found(std::fs::remove_file(&self.path))
    }
}

impl Drop for StagingPath {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl StagingFile {
    /// Create a unique sibling staging file for `key` with the provided `open_options`.
    pub(crate) fn create(
        store: &SyncFilesystemStore,
        key: &StoreKey,
        open_options: &mut OpenOptions,
    ) -> Result<Self, StorageError> {
        if key == &StoreKey::root() {
            return Err(StorageError::Other(
                "atomic writes do not support the root store key".to_string(),
            ));
        }
        let key_path = store.key_to_fspath(key);
        let (Some(parent), Some(name)) = (key_path.parent(), key_path.file_name()) else {
            return Err(StorageError::Other(format!(
                "the key {key} has no file name for a staged write"
            )));
        };
        let name = name.to_string_lossy();
        let name = &name[..name.floor_char_boundary(MAX_STAGING_NAME_PREFIX)];
        store.flush.prepare()?;
        create_parent_dirs(&key_path, store.options.write_durability, &store.flush)?;
        let pid = std::process::id();
        loop {
            let counter = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".{name}.{pid}.{counter}{STAGING_SUFFIX}"));
            match open_options.write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok(Self {
                        file,
                        path: StagingPath { path, armed: true },
                        key_path,
                        durability: store.options.write_durability,
                        evict: store
                            .handle_cache
                            .as_ref()
                            .map(|cache| (Arc::clone(cache), key.clone())),
                        flush: Arc::clone(&store.flush),
                    });
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err.into()),
            }
        }
    }

    /// The path of the destination file.
    pub(crate) fn key_path(&self) -> &Path {
        &self.key_path
    }

    /// Mutable access to the open staging file.
    pub(crate) fn file_mut(&mut self) -> &mut File {
        &mut self.file
    }

    /// Apply configured durability, atomically rename into place, invalidate any cached handle, and
    /// synchronise the directory if [`WriteDurability::Durable`].
    ///
    /// On failure, the staging file is unlinked.
    pub(crate) fn commit(self) -> Result<(), StorageError> {
        let Self {
            file,
            path,
            key_path,
            durability,
            evict,
            flush,
        } = self;
        let synced = durability.sync_file(&file);
        drop(file);
        synced?;
        std::fs::rename(&path.path, &key_path)?;
        path.disarm();
        // Evict after the rename: a handle cached before it would keep serving the old file.
        if let Some((cache, key)) = &evict {
            evict_handle(cache, key);
        }
        durability.sync_parent_dir(&key_path)?;
        flush.file_written(&key_path);
        Ok(())
    }

    /// Close and unlink the staging file.
    pub(crate) fn remove(self) -> std::io::Result<()> {
        let Self { file, path, .. } = self;
        drop(file);
        path.remove()
    }
}
