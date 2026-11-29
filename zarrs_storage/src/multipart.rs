//! Multipart (streaming) write traits for a single store key.
//!
//! A multipart write streams a value as a sequence of parts created via
//! [`SyncWritableStorageTraits::set_multipart`](crate::SyncWritableStorageTraits::set_multipart) or
//! [`AsyncWritableStorageTraits::set_multipart`](crate::AsyncWritableStorageTraits::set_multipart).
//! Written bytes are invisible to readers until [`finish`](SyncMultipartWriter::finish) succeeds.
//! Failure, [`abort`](SyncMultipartWriter::abort), or [`Drop`] before `finish` leaves any existing
//! value at the key intact and cleans up staged resources on a best-effort basis.

use crate::{CowBytes, MaybeSend, StorageError, WritePayload};

/// Synchronous streaming multipart writer for a single store key.
///
/// Written bytes are invisible to readers until [`finish`](Self::finish) succeeds.
/// Failure, [`abort`](Self::abort), or [`Drop`] before `finish` leaves any existing value at
/// the key intact and cleans up staged resources on a best-effort basis.
pub trait SyncMultipartWriter: MaybeSend {
    /// Append a contiguous part.
    ///
    /// Parts may be of any size; backends re-chunk them as required.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError>;

    /// Append a potentially non-contiguous payload in order.
    ///
    /// The default implementation writes each non-empty part with [`write`](Self::write).
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        match payload {
            WritePayload::Single(bytes) => self.write(bytes),
            WritePayload::Vectored(parts) => {
                for part in parts {
                    if !part.is_empty() {
                        self.write(part)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Overwrite already-written bytes starting at `offset` before [`finish`](Self::finish).
    ///
    /// Valid only for ranges allowed by [`WriteHints::multipart.patch`](crate::MultipartCapabilities::patch)
    /// and within the bytes already written.
    ///
    /// # Errors
    /// Returns [`StorageError::Unsupported`] if patching at this range is not supported, or another
    /// [`StorageError`] if the range exceeds the bytes written or an underlying I/O error occurs.
    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        let _ = (offset, bytes);
        Err(StorageError::Unsupported(
            "multipart patch is not supported by this store".to_string(),
        ))
    }

    /// Atomically commit the staged value, making it visible to readers.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if committing fails.
    fn finish(self: Box<Self>) -> Result<(), StorageError>;

    /// Explicitly abort the write and clean up staged data.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if aborting fails.
    fn abort(self: Box<Self>) -> Result<(), StorageError>;
}

#[cfg(feature = "async")]
/// Asynchronous streaming multipart writer for a single store key.
///
/// Written bytes are invisible to readers until [`finish`](Self::finish) succeeds.
/// Failure, [`abort`](Self::abort), or [`Drop`] before `finish` leaves any existing value at
/// the key intact and cleans up staged resources on a best-effort basis.
#[maybe_send_sync::async_trait]
pub trait AsyncMultipartWriter: MaybeSend {
    /// Append a contiguous part.
    ///
    /// Parts may be of any size; backends re-chunk them as required.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError>;

    /// Append a potentially non-contiguous payload in order.
    ///
    /// The default implementation writes each non-empty part with [`write`](Self::write).
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        match payload {
            WritePayload::Single(bytes) => self.write(bytes).await,
            WritePayload::Vectored(parts) => {
                for part in parts {
                    if !part.is_empty() {
                        self.write(part).await?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Overwrite already-written bytes starting at `offset` before [`finish`](Self::finish).
    ///
    /// Valid only for ranges allowed by [`WriteHints::multipart.patch`](crate::MultipartCapabilities::patch)
    /// and within the bytes already written.
    ///
    /// # Errors
    /// Returns [`StorageError::Unsupported`] if patching at this range is not supported, or another
    /// [`StorageError`] if the range exceeds the bytes written or an underlying I/O error occurs.
    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        let _ = (offset, bytes);
        Err(StorageError::Unsupported(
            "multipart patch is not supported by this store".to_string(),
        ))
    }

    /// Atomically commit the staged value, making it visible to readers.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if committing fails.
    async fn finish(self: Box<Self>) -> Result<(), StorageError>;

    /// Explicitly abort the write and clean up staged data.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if aborting fails.
    async fn abort(self: Box<Self>) -> Result<(), StorageError>;
}
