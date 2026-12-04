//! [`SyncWritableStorageTraits::flush`](zarrs_storage::SyncWritableStorageTraits::flush) for
//! [`SyncFilesystemStore`](crate::SyncFilesystemStore).

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
use std::sync::{Mutex, PoisonError, RwLock};

use crate::{dir_or_current, existing_ancestor, ignore_not_found, lock, sync_dir, WriteSync};

/// What writes and a flush must synchronise, given the [`WriteSync`].
#[derive(Debug)]
pub(crate) struct FlushState {
    write_sync: WriteSync,
    /// Held for reading to check that a parent directory exists, and for writing to create
    /// directories and record them (see [`create_parent_dirs`](Self::create_parent_dirs)).
    create_dirs: RwLock<()>,
    mode: FlushMode,
}

#[derive(Debug)]
enum FlushMode {
    /// Every write is durable when it returns ([`WriteSync::Full`]): each write
    /// synchronises the directories it changes, and a flush does nothing.
    Full,
    /// Synchronise the whole filesystem holding the store with `syncfs`.
    ///
    /// The directory is opened before the first write, so `syncfs` reports every write-back error
    /// on the filesystem since then, without tracking writes.
    /// If it cannot be opened, writes still succeed and `flush` reports the error.
    #[cfg(target_os = "linux")]
    Syncfs {
        base_path: PathBuf,
        dir: OnceLock<std::io::Result<File>>,
    },
    /// Synchronise the files and directories written since the last flush.
    ///
    /// A write that brings the number of tracked paths past `max_paths` synchronises them itself,
    /// and the next flush reports its first error.
    #[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
    Tracked {
        dirty: Mutex<Dirty>,
        /// Held while synchronising paths taken from `dirty`, so that a flush waits for them.
        syncing: Mutex<()>,
        max_paths: usize,
    },
}

/// The number of tracked paths past which a write synchronises them, bounding the memory used
/// between flushes.
#[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
const MAX_TRACKED_PATHS: usize = 1 << 16;

#[derive(Debug, Default)]
struct Dirty {
    files: HashSet<PathBuf>,
    dirs: HashSet<PathBuf>,
    /// The first error of a synchronisation by a write, reported by the next flush.
    deferred_error: Option<std::io::Error>,
}

impl Dirty {
    fn len(&self) -> usize {
        self.files.len().saturating_add(self.dirs.len())
    }
}

fn insert(set: &mut HashSet<PathBuf>, path: &Path) {
    if !set.contains(path) {
        set.insert(path.to_path_buf());
    }
}

impl FlushState {
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub(crate) fn new(write_sync: WriteSync, base_path: &Path) -> Self {
        let mode = match write_sync {
            WriteSync::Full => FlushMode::Full,
            #[cfg(target_os = "linux")]
            WriteSync::Deferred | WriteSync::Data => FlushMode::Syncfs {
                base_path: base_path.to_path_buf(),
                dir: OnceLock::new(),
            },
            #[cfg(not(target_os = "linux"))]
            WriteSync::Deferred | WriteSync::Data => return Self::tracked(write_sync),
        };
        Self::with_mode(write_sync, mode)
    }

    fn with_mode(write_sync: WriteSync, mode: FlushMode) -> Self {
        Self {
            write_sync,
            create_dirs: RwLock::default(),
            mode,
        }
    }

    /// Track the paths written, for a [`WriteSync`] other than [`Full`](WriteSync::Full).
    #[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
    pub(crate) fn tracked(write_sync: WriteSync) -> Self {
        Self::tracked_with_max_paths(write_sync, MAX_TRACKED_PATHS)
    }

    #[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
    fn tracked_with_max_paths(write_sync: WriteSync, max_paths: usize) -> Self {
        Self::with_mode(
            write_sync,
            FlushMode::Tracked {
                dirty: Mutex::default(),
                syncing: Mutex::default(),
                max_paths,
            },
        )
    }

    /// Prepare to flush the writes that follow.
    /// Call before writing.
    pub(crate) fn prepare(&self) {
        #[cfg(target_os = "linux")]
        if let FlushMode::Syncfs { base_path, dir } = &self.mode {
            // The base path may not exist yet; any existing ancestor is on the same filesystem
            // unless the base path becomes a mount point.
            dir.get_or_init(|| File::open(existing_ancestor(base_path)));
        }
    }

    /// Prepare for a write to `path`, and create the missing parent directories of `path`.
    ///
    /// The parent of each directory created is recorded with [`dir_changed`](Self::dir_changed)
    /// (and so synchronised if [`Full`](WriteSync::Full)).
    /// The caller records the directory holding `path` with [`file_written`](Self::file_written)
    /// after it creates or renames the file.
    ///
    /// Where directories are recorded, a write that finds its parent directory already exists
    /// waits until whoever created it has recorded its ancestors.
    /// Otherwise the write could be flushed, or return as durable, before the entries that lead to
    /// its directory.
    pub(crate) fn create_parent_dirs(&self, path: &Path) -> std::io::Result<()> {
        self.prepare();
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        #[cfg(target_os = "linux")]
        if let FlushMode::Syncfs { .. } = self.mode {
            // Nothing is recorded, so there is nothing to wait for.
            return if parent.exists() {
                Ok(())
            } else {
                std::fs::create_dir_all(parent)
            };
        }
        // The lock guards no data, so a poisoned lock is still usable.
        {
            let _guard = self
                .create_dirs
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            if parent.exists() {
                return Ok(());
            }
        }
        let _guard = self
            .create_dirs
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if parent.exists() {
            return Ok(()); // created and recorded by a concurrent write
        }
        let existing_ancestor = existing_ancestor(parent);
        std::fs::create_dir_all(parent)?;
        for dir in parent.ancestors().skip(1).map(dir_or_current) {
            self.dir_changed(dir)?;
            if dir == existing_ancestor {
                break;
            }
        }
        Ok(())
    }

    /// Record that the directory `dir` changed, synchronising it if [`Full`](WriteSync::Full).
    pub(crate) fn dir_changed(&self, dir: &Path) -> std::io::Result<()> {
        match &self.mode {
            FlushMode::Full => sync_dir(dir),
            #[cfg(target_os = "linux")]
            FlushMode::Syncfs { .. } => Ok(()),
            FlushMode::Tracked {
                dirty,
                syncing,
                max_paths,
            } => {
                track(dirty, syncing, *max_paths, |dirty| {
                    insert(&mut dirty.dirs, dir_or_current(dir));
                });
                Ok(())
            }
        }
    }

    /// Synchronise the data of a written `file` unless [`WriteSync::Deferred`].
    ///
    /// Call before renaming the file into place and before [`file_written`](Self::file_written).
    pub(crate) fn sync_data(&self, file: &File) -> std::io::Result<()> {
        match self.write_sync {
            WriteSync::Deferred => Ok(()),
            WriteSync::Data | WriteSync::Full => file.sync_data(),
        }
    }

    /// Record that the file at `path` was written, created or renamed into place, synchronising the
    /// directory holding it if [`Full`](WriteSync::Full).
    pub(crate) fn file_written(&self, path: &Path) -> std::io::Result<()> {
        match &self.mode {
            FlushMode::Full => path.parent().map_or(Ok(()), sync_dir),
            #[cfg(target_os = "linux")]
            FlushMode::Syncfs { .. } => Ok(()),
            FlushMode::Tracked {
                dirty,
                syncing,
                max_paths,
            } => {
                // Unless `Deferred`, `sync_data` has synchronised the file.
                let track_file = self.write_sync == WriteSync::Deferred;
                track(dirty, syncing, *max_paths, |dirty| {
                    if track_file {
                        insert(&mut dirty.files, path);
                    }
                    if let Some(parent) = path.parent() {
                        insert(&mut dirty.dirs, dir_or_current(parent));
                    }
                });
                Ok(())
            }
        }
    }

    /// Record that the file or directory at `path` was removed, synchronising the directory that
    /// held it if [`Full`](WriteSync::Full).
    pub(crate) fn removed(&self, path: &Path) -> std::io::Result<()> {
        path.parent()
            .map_or(Ok(()), |parent| self.dir_changed(parent))
    }

    pub(crate) fn flush(&self) -> std::io::Result<()> {
        match &self.mode {
            FlushMode::Full => Ok(()),
            #[cfg(target_os = "linux")]
            FlushMode::Syncfs { dir, .. } => {
                use std::os::fd::AsRawFd;
                let dir = match dir.get() {
                    None => return Ok(()), // nothing written
                    Some(Ok(dir)) => dir,
                    Some(Err(err)) => return Err(std::io::Error::new(err.kind(), err.to_string())),
                };
                // SAFETY: `dir` is an open file descriptor for as long as `dir` is borrowed, and
                // syncfs only reads it.
                if unsafe { libc::syncfs(dir.as_raw_fd()) } == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            }
            FlushMode::Tracked { dirty, syncing, .. } => {
                // Wait for writes synchronising the paths they took from `dirty`.
                let _syncing = lock(syncing);
                // Clear the paths even if a sync fails: a failed sync is reported once.
                let Dirty {
                    files,
                    dirs,
                    deferred_error,
                } = std::mem::take(&mut *lock(dirty));
                let result = sync_paths(&files, &dirs);
                deferred_error.map_or(result, Err)
            }
        }
    }
}

/// Record paths in `dirty` with `update`.
/// If `dirty` then holds more than `max_paths` paths, synchronise them and keep the first error for
/// the next flush.
fn track(
    dirty: &Mutex<Dirty>,
    syncing: &Mutex<()>,
    max_paths: usize,
    update: impl FnOnce(&mut Dirty),
) {
    {
        let mut dirty = lock(dirty);
        update(&mut dirty);
        if dirty.len() <= max_paths {
            return;
        }
    }
    let _syncing = lock(syncing);
    let (files, dirs) = {
        let mut dirty = lock(dirty);
        if dirty.len() <= max_paths {
            return; // another write synchronised them
        }
        (
            std::mem::take(&mut dirty.files),
            std::mem::take(&mut dirty.dirs),
        )
    };
    if let Err(err) = sync_paths(&files, &dirs) {
        lock(dirty).deferred_error.get_or_insert(err);
    }
}

/// Synchronise `files` and `dirs`, returning the first error.
fn sync_paths(files: &HashSet<PathBuf>, dirs: &HashSet<PathBuf>) -> std::io::Result<()> {
    let mut result = Ok(());
    for file in files {
        keep_first_error(&mut result, sync_file_data(file));
    }
    for dir in dirs {
        keep_first_error(&mut result, ignore_not_found(sync_dir(dir)));
    }
    result
}

fn keep_first_error(result: &mut std::io::Result<()>, next: std::io::Result<()>) {
    if result.is_ok() {
        *result = next;
    }
}

/// Synchronise the data of the file at `path`, if it still exists.
fn sync_file_data(path: &Path) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    // Windows needs write access to flush a file.
    if cfg!(windows) {
        options.write(true);
    } else {
        options.read(true);
    }
    match options.open(path) {
        // Windows denies opening a directory as a file.
        // A tracked file may have been erased and its path reused as a directory.
        Err(err)
            if cfg!(windows)
                && err.kind() == std::io::ErrorKind::PermissionDenied
                && path.is_dir() =>
        {
            Ok(())
        }
        file => ignore_not_found(file.and_then(|file| file.sync_data())),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A write that finds its parent directory exists waits until whoever created it has recorded
    /// the directories leading to it.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn create_parent_dirs_waits_for_creator() {
        let base = tempfile::TempDir::new().unwrap();
        let path = base.path().join("x/y/k");
        let state = FlushState::tracked(WriteSync::Data);
        // A concurrent write has created the parent directory but not yet recorded it.
        let creator = state.create_dirs.write().unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                state.create_parent_dirs(&path).unwrap();
                sender.send(()).unwrap();
            });
            assert!(
                receiver.recv_timeout(Duration::from_millis(100)).is_err(),
                "the write did not wait for the directory creator"
            );
            drop(creator);
            receiver.recv().unwrap();
        });
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn tracked_paths_are_capped() {
        let base = tempfile::TempDir::new().unwrap();
        let state = FlushState::tracked_with_max_paths(WriteSync::Deferred, 4);
        let FlushMode::Tracked { dirty, .. } = &state.mode else {
            unreachable!()
        };
        for i in 0..3 {
            let path = base.path().join(i.to_string());
            std::fs::write(&path, b"value").unwrap();
            state.file_written(&path).unwrap();
        }
        // Three files and their directory.
        assert_eq!(lock(dirty).len(), 4);
        let path = base.path().join("3");
        std::fs::write(&path, b"value").unwrap();
        state.file_written(&path).unwrap();
        assert_eq!(lock(dirty).len(), 0);
        state.flush().unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore)]
    fn tracked_cap_defers_sync_errors() {
        let base = tempfile::TempDir::new().unwrap();
        let state = FlushState::tracked_with_max_paths(WriteSync::Deferred, 2);
        // /dev/null accepts writes but rejects fsync.
        let null = base.path().join("null");
        std::os::unix::fs::symlink("/dev/null", &null).unwrap();
        state.file_written(&null).unwrap();
        let path = base.path().join("value");
        std::fs::write(&path, b"value").unwrap();
        // Crosses the cap: the sync error is kept for the next flush.
        state.file_written(&path).unwrap();
        let err = state.flush().unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
        state.flush().unwrap();
    }
}
