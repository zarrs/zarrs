//! Multipart writer for [`SyncFilesystemStore`](crate::SyncFilesystemStore).

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom};

use positioned_io::WriteAt;
use zarrs_storage::{CowBytes, StorageError, StoreKey, SyncMultipartWriter, WritePayload};

use crate::staging::{write_payload_vectored, StagingFile};
use crate::SyncFilesystemStore;

/// Preferred part buffering size (1 MiB) reported by [`SyncFilesystemStore::write_hints`].
pub(crate) const MULTIPART_PREFERRED_PART_SIZE: u64 = 1024 * 1024;

/// A synchronous multipart writer backed by a sibling `.zarrs.tmp` staging file.
///
/// Parts are appended with vectored writes, arbitrary already-written offsets can be patched
/// via `write_all_at`, and `finish` applies configured durability before atomically renaming
/// the staging file into place. `abort` and `Drop` unlink the staging file synchronously.
pub(crate) struct FilesystemMultipartWriter {
    staging: StagingFile,
    len: u64,
}

impl FilesystemMultipartWriter {
    pub(crate) fn new(store: &SyncFilesystemStore, key: &StoreKey) -> Result<Self, StorageError> {
        let staging = StagingFile::create(store, key, &mut OpenOptions::new())?;
        Ok(Self { staging, len: 0 })
    }
}

impl SyncMultipartWriter for FilesystemMultipartWriter {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        self.write_payload(WritePayload::Single(part))
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        let new_len = self
            .len
            .checked_add(payload.len() as u64)
            .ok_or_else(|| StorageError::Other("multipart write length overflow".to_string()))?;
        write_payload_vectored(self.staging.file_mut(), &payload)?;
        self.len = new_len;
        Ok(())
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        if offset
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(StorageError::Other(format!(
                "a patch of {} bytes at offset {offset} is beyond the {} bytes written",
                bytes.len(),
                self.len
            )));
        }
        let file = self.staging.file_mut();
        file.write_all_at(offset, &bytes)?;
        // `write_all_at` moves the cursor on some platforms (e.g. Windows); restore it for appends.
        file.seek(SeekFrom::Start(self.len))?;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<(), StorageError> {
        self.staging.commit()
    }

    fn abort(self: Box<Self>) -> Result<(), StorageError> {
        Ok(self.staging.remove()?)
    }
}
