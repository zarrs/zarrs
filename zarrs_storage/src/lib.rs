//! The storage API for the [`zarrs`](https://docs.rs/zarrs/latest/zarrs/index.html) crate.
//!
//! A Zarr store is a system that can be used to store and retrieve data from a Zarr hierarchy.
//! For example: a filesystem, HTTP server, FTP server, Amazon S3 bucket, ZIP file, etc.
//! The Zarr V3 storage API is detailed here: <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#storage>.
//!
//! This crate includes an in-memory store implementation. See [`zarrs` storage support](https://docs.rs/zarrs/latest/zarrs/index.html#storage-support) for a list of stores that implement the `zarrs_storage` API.
//!
//! ## Durability
//! A write that has returned is not necessarily durable (e.g. surviving a power failure).
//! [`SyncWritableStorageTraits::flush`] and `AsyncWritableStorageTraits::flush` make the writes
//! before them durable, so that writes can share the cost of synchronisation.
//! See [implementing `flush`](SyncWritableStorageTraits#implementing-flush).
//!
//! ## Async stores
//! With the `async` feature, implement the `Async*StorageTraits` with `#[maybe_send_sync::async_trait]`.
//! This requires a direct dependency on [`maybe_send_sync`](https://docs.rs/maybe_send_sync) with the `async_trait` feature, under that name:
//! ```toml
//! maybe_send_sync = { version = "0.1.2", features = ["async_trait"] }
//! ```
//! The attribute applies `#[async_trait]`, or `#[async_trait(?Send)]` on wasm targets without threads where [`MaybeSend`] does not require [`Send`].
//! Box the stream of an `AsyncBytesIterator` with [`Box::pin`], which coerces to the `BoxStream` or `LocalBoxStream` it holds.
//!
//! ## Licence
//! `zarrs_storage` is licensed under either of
//! - the Apache License, Version 2.0 [LICENSE-APACHE](https://docs.rs/crate/zarrs_storage/latest/source/LICENCE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0> or
//! - the MIT license [LICENSE-MIT](https://docs.rs/crate/zarrs_storage/latest/source/LICENCE-MIT) or <http://opensource.org/licenses/MIT>, at your option.
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "async")]
pub mod async_prelude;
pub mod prelude;
pub mod sync_prelude;

mod node_name;
mod node_path;
pub mod storage_adapter;
mod storage_handle;
mod storage_sync;
mod storage_value_io;
pub mod store;
mod store_key;
mod store_prefix;

pub mod byte_range;
use byte_range::{ByteOffset, InvalidByteRangeError};
pub use cowbytes::CowBytes;
pub use maybe_send_sync::{MaybeSend, MaybeSync};

#[cfg(feature = "async")]
mod storage_async;

#[cfg(any(test, feature = "tests"))]
/// Store test utilities (for external store development).
pub mod store_test;

use std::sync::Arc;

pub use node_name::{NodeName, NodeNameError};
pub use node_path::{NodePath, NodePathError};
pub use storage_value_io::StorageValueIO;
pub use store_key::{StoreKey, StoreKeyError, StoreKeys};
pub use store_prefix::{StorePrefix, StorePrefixError, StorePrefixes};
use thiserror::Error;

#[cfg(feature = "async")]
pub use self::storage_async::{
    async_discover_children, async_store_set_partial_many, AsyncListableStorageTraits,
    AsyncReadableListableStorageTraits, AsyncReadableStorageTraits,
    AsyncReadableWritableListableStorageTraits, AsyncReadableWritableStorageTraits,
    AsyncWritableStorageTraits,
};
pub use self::storage_handle::StorageHandle;
pub use self::storage_sync::{
    discover_children, store_set_partial_many, SyncListableStorageTraits,
    SyncReadableListableStorageTraits, SyncReadableStorageTraits,
    SyncReadableWritableListableStorageTraits, SyncReadableWritableStorageTraits,
    SyncWritableStorageTraits,
};

/// [`Arc`] wrapped readable storage.
pub type SyncReadableStorage = Arc<dyn SyncReadableStorageTraits>;

/// [`Arc`] wrapped writable storage.
pub type SyncWritableStorage = Arc<dyn SyncWritableStorageTraits>;

/// [`Arc`] wrapped readable and writable storage.
pub type SyncReadableWritableStorage = Arc<dyn SyncReadableWritableStorageTraits>;

/// [`Arc`] wrapped listable storage.
pub type SyncListableStorage = Arc<dyn SyncListableStorageTraits>;

/// [`Arc`] wrapped readable and listable storage.
pub type SyncReadableListableStorage = Arc<dyn SyncReadableListableStorageTraits>;

/// [`Arc`] wrapped readable, writable, and listable storage.
pub type SyncReadableWritableListableStorage = Arc<dyn SyncReadableWritableListableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous readable storage.
pub type AsyncReadableStorage = Arc<dyn AsyncReadableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous writable storage.
pub type AsyncWritableStorage = Arc<dyn AsyncWritableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous readable and writable storage.
pub type AsyncReadableWritableStorage = Arc<dyn AsyncReadableWritableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous listable storage.
pub type AsyncListableStorage = Arc<dyn AsyncListableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous readable and listable storage.
pub type AsyncReadableListableStorage = Arc<dyn AsyncReadableListableStorageTraits>;

#[cfg(feature = "async")]
/// [`Arc`] wrapped asynchronous readable, writable and listable storage.
pub type AsyncReadableWritableListableStorage = Arc<dyn AsyncReadableWritableListableStorageTraits>;

/// The type for bytes used in synchronous store set and get methods.
///
/// An alias for [`bytes::Bytes`].
pub type Bytes = bytes::Bytes;

/// An alias for bytes which may or may not be available.
///
/// When a value is read from a store, it returns `MaybeBytes` which is [`None`] if the key is not available.
///
/// A bytes to bytes codec only decodes `MaybeBytes` holding actual bytes, otherwise the bytes are propagated to the next decoder.
/// An array to bytes partial decoder must take care of converting missing chunks to the fill value.
pub type MaybeBytes = Option<Bytes>;

/// An iterator of [`Bytes`].
pub type SyncBytesIterator<'a> = Box<dyn Iterator<Item = Result<Bytes, StorageError>> + 'a>;

/// Values read from byte ranges of a stored value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct PartialValues<T> {
    /// The value of each byte range, in order.
    pub values: T,
    /// The size in bytes of the whole stored value, if the store learned it from the read.
    ///
    /// Stores must not make an extra request to report it.
    /// Use `size_key` if it is needed and this is [`None`].
    pub size: Option<u64>,
}

impl<T> PartialValues<T> {
    /// Create new [`PartialValues`] of a stored value with an unknown size.
    #[must_use]
    pub const fn new(values: T) -> Self {
        Self { values, size: None }
    }

    /// Set the size in bytes of the whole stored value.
    #[must_use]
    pub fn with_size(mut self, size: Option<u64>) -> Self {
        self.size = size;
        self
    }
}

/// [`PartialValues`] read synchronously, or [`None`] if the key is not found.
pub type SyncMaybePartialValues<'a> = Option<PartialValues<SyncBytesIterator<'a>>>;

#[cfg(feature = "async")]
maybe_send_sync::cfg_send! {
    /// An asynchronous iterator of [`Bytes`].
    ///
    /// Box streams with [`Box::pin`], which coerces to a [`BoxStream`](futures::stream::BoxStream),
    /// or to a [`LocalBoxStream`](futures::stream::LocalBoxStream) where [`MaybeSend`] does not
    /// require [`Send`].
    pub type AsyncBytesIterator<'a> = futures::stream::BoxStream<'a, Result<Bytes, StorageError>>;
}

#[cfg(feature = "async")]
maybe_send_sync::cfg_not_send! {
    /// An asynchronous iterator of [`Bytes`], which is not [`Send`] where
    /// [`MaybeSend`] does not require it.
    ///
    /// Box streams with [`Box::pin`].
    pub type AsyncBytesIterator<'a> = futures::stream::LocalBoxStream<'a, Result<Bytes, StorageError>>;
}

#[cfg(feature = "async")]
/// [`PartialValues`] read asynchronously, or [`None`] if the key is not found.
pub type AsyncMaybePartialValues<'a> = Option<PartialValues<AsyncBytesIterator<'a>>>;

/// This trait combines [`Iterator<Item = (ByteOffset, T)>`] and [`MaybeSend`],
/// as they cannot be combined together directly in function signatures.
pub trait MaybeSendOffsetBytesIterator<T>: Iterator<Item = (ByteOffset, T)> + MaybeSend {}

impl<I, T> MaybeSendOffsetBytesIterator<T> for I where
    I: Iterator<Item = (ByteOffset, T)> + MaybeSend
{
}

/// A [`CowBytes`] and [`ByteOffset`] iterator.
pub type OffsetBytesIterator<'a, T = CowBytes<'a>> = Box<dyn MaybeSendOffsetBytesIterator<T> + 'a>;

/// [`StoreKeys`] and [`StorePrefixes`].
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
#[allow(dead_code)]
pub struct StoreKeysPrefixes {
    keys: StoreKeys,
    prefixes: StorePrefixes,
}

impl StoreKeysPrefixes {
    /// Create a new [`StoreKeysPrefixes`].
    #[must_use]
    pub fn new(keys: StoreKeys, prefixes: StorePrefixes) -> Self {
        Self { keys, prefixes }
    }

    /// Returns the keys.
    #[must_use]
    pub const fn keys(&self) -> &StoreKeys {
        &self.keys
    }

    /// Returns the prefixes.
    #[must_use]
    pub const fn prefixes(&self) -> &StorePrefixes {
        &self.prefixes
    }
}

/// A storage error.
#[derive(Debug, Clone, Error)]
pub enum StorageError {
    /// A write operation was attempted on a read only store.
    #[error("a write operation was attempted on a read only store")]
    ReadOnly,
    /// An IO error.
    #[error(transparent)]
    IOError(#[from] Arc<std::io::Error>),
    // /// An error serialising or deserialising JSON.
    // #[error(transparent)]
    // InvalidJSON(#[from] serde_json::Error),
    /// An error parsing the metadata for a key.
    #[error("error parsing metadata for {0}: {1}")]
    InvalidMetadata(StoreKey, String),
    #[error("missing metadata for store prefix {0}")]
    /// Missing metadata.
    MissingMetadata(StorePrefix),
    /// An invalid store prefix.
    #[error("invalid store prefix {0}")]
    StorePrefixError(#[from] StorePrefixError),
    /// An invalid store key.
    #[error("invalid store key {0}")]
    InvalidStoreKey(#[from] StoreKeyError),
    // /// An invalid node path.
    // #[error("invalid node path {0}")]
    // NodePathError(#[from] NodePathError),
    // /// An invalid node name.
    // #[error("invalid node name {0}")]
    // NodeNameError(#[from] NodeNameError),
    /// An invalid byte range.
    #[error("invalid byte range {0}")]
    InvalidByteRangeError(#[from] InvalidByteRangeError),
    /// The requested method is not supported.
    #[error("{0}")]
    Unsupported(String),
    /// Unknown key size where the key size must be known.
    #[error("{0}")]
    UnknownKeySize(StoreKey),
    /// Any other error.
    #[error("{0}")]
    Other(String),
}

impl From<std::io::Error> for StorageError {
    fn from(err: std::io::Error) -> Self {
        Self::IOError(Arc::new(err))
    }
}

impl From<&str> for StorageError {
    fn from(err: &str) -> Self {
        Self::Other(err.to_string())
    }
}

impl From<String> for StorageError {
    fn from(err: String) -> Self {
        Self::Other(err)
    }
}
