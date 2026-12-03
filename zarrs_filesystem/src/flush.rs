//! [`SyncWritableStorageTraits::flush`](zarrs_storage::SyncWritableStorageTraits::flush) for
//! [`SyncFilesystemStore`](crate::SyncFilesystemStore).

use std::collections::HashSet;
#[cfg(target_os = "linux")]
use std::fs::File;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::{dir_or_current, ignore_not_found, sync_dir, WriteDurability};

/// What a flush must synchronise, given the [`WriteDurability`].
#[derive(Debug)]
pub(crate) enum FlushState {
    /// Every write is durable when it returns ([`WriteDurability::Durable`]): each write
    /// synchronises the directories it changes, and a flush does nothing.
    Durable,
    /// Synchronise the whole filesystem holding the store with `syncfs`.
    ///
    /// The directory is opened before the first write, so `syncfs` reports every write-back
    /// error on the filesystem since then, without tracking writes.
    #[cfg(target_os = "linux")]
    Syncfs {
        base_path: PathBuf,
        dir: OnceLock<File>,
    },
    /// Synchronise the files and directories written since the last flush.
    #[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
    Tracked {
        /// Whether written files are tracked: they are already synchronised unless
        /// [`WriteDurability::None`].
        track_files: bool,
        dirty: Mutex<Dirty>,
    },
}

#[derive(Debug, Default)]
pub(crate) struct Dirty {
    files: HashSet<PathBuf>,
    dirs: HashSet<PathBuf>,
}

fn insert(set: &mut HashSet<PathBuf>, path: &Path) {
    if !set.contains(path) {
        set.insert(path.to_path_buf());
    }
}

impl FlushState {
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub(crate) fn new(durability: WriteDurability, base_path: &Path) -> Self {
        match durability {
            WriteDurability::Durable => Self::Durable,
            #[cfg(target_os = "linux")]
            WriteDurability::None | WriteDurability::Ordered => Self::Syncfs {
                base_path: base_path.to_path_buf(),
                dir: OnceLock::new(),
            },
            #[cfg(not(target_os = "linux"))]
            WriteDurability::None | WriteDurability::Ordered => {
                Self::tracked(durability == WriteDurability::None)
            }
        }
    }

    #[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
    pub(crate) fn tracked(track_files: bool) -> Self {
        Self::Tracked {
            track_files,
            dirty: Mutex::default(),
        }
    }

    /// Prepare to flush the writes that follow. Call before writing.
    pub(crate) fn prepare(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Self::Syncfs { base_path, dir } = self {
            if dir.get().is_none() {
                // The base path may not exist yet; any existing ancestor is on the same filesystem
                // unless the base path becomes a mount point.
                let existing = base_path
                    .ancestors()
                    .map(dir_or_current)
                    .find(|path| path.exists())
                    .unwrap_or(Path::new("."));
                // A concurrent write may have opened it first; either file will do.
                let _ = dir.set(File::open(existing)?);
            }
        }
        Ok(())
    }

    /// Whether [`dir_changed`](Self::dir_changed) does anything, so callers can skip finding the
    /// directories that changed.
    pub(crate) fn records_dirs(&self) -> bool {
        matches!(self, Self::Durable | Self::Tracked { .. })
    }

    /// Record that the directory `dir` changed, synchronising it if [`Durable`](Self::Durable).
    pub(crate) fn dir_changed(&self, dir: &Path) -> std::io::Result<()> {
        match self {
            Self::Durable => sync_dir(dir),
            #[cfg(target_os = "linux")]
            Self::Syncfs { .. } => Ok(()),
            Self::Tracked { dirty, .. } => {
                insert(&mut lock(dirty).dirs, dir_or_current(dir));
                Ok(())
            }
        }
    }

    /// Record that the file at `path` was written, created or renamed into place, synchronising the
    /// directory holding it if [`Durable`](Self::Durable).
    pub(crate) fn file_written(&self, path: &Path) -> std::io::Result<()> {
        match self {
            Self::Durable => path.parent().map_or(Ok(()), sync_dir),
            #[cfg(target_os = "linux")]
            Self::Syncfs { .. } => Ok(()),
            Self::Tracked { track_files, dirty } => {
                let mut dirty = lock(dirty);
                if *track_files {
                    insert(&mut dirty.files, path);
                }
                if let Some(parent) = path.parent() {
                    insert(&mut dirty.dirs, dir_or_current(parent));
                }
                Ok(())
            }
        }
    }

    /// Record that the file or directory at `path` was removed, synchronising the directory that
    /// held it if [`Durable`](Self::Durable).
    pub(crate) fn removed(&self, path: &Path) -> std::io::Result<()> {
        path.parent()
            .map_or(Ok(()), |parent| self.dir_changed(parent))
    }

    pub(crate) fn flush(&self) -> std::io::Result<()> {
        match self {
            Self::Durable => Ok(()),
            #[cfg(target_os = "linux")]
            Self::Syncfs { dir, .. } => {
                use std::os::fd::AsRawFd;
                let Some(dir) = dir.get() else {
                    return Ok(()); // nothing written
                };
                // SAFETY: `dir` is an open file descriptor for as long as `dir` is borrowed, and
                // syncfs only reads it.
                if unsafe { libc::syncfs(dir.as_raw_fd()) } == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            }
            Self::Tracked { dirty, .. } => {
                // Clear the paths even if a sync fails: a failed sync is reported once.
                let Dirty { files, dirs } = std::mem::take(&mut *lock(dirty));
                let mut result = Ok(());
                for file in &files {
                    keep_first_error(&mut result, sync_file_data(file));
                }
                for dir in &dirs {
                    keep_first_error(&mut result, ignore_not_found(sync_dir(dir)));
                }
                result
            }
        }
    }
}

fn lock(dirty: &Mutex<Dirty>) -> MutexGuard<'_, Dirty> {
    dirty.lock().unwrap_or_else(PoisonError::into_inner)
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
    ignore_not_found(options.open(path).and_then(|file| file.sync_data()))
}
