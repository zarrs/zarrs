//! A prelude for using and implementing stores with the synchronous API.
//! Additions to this prelude are not considered breaking changes.
//!
//! ```
//! use zarrs_storage::sync_prelude::*;
//! use zarrs_storage::store::MemoryStore;
//!
//! let store = MemoryStore::new();
//! let key = StoreKey::new("key")?;
//! store.set(&key, CowBytes::from(vec![0, 1, 2]))?;
//! assert_eq!(store.get(&key)?, Some(Bytes::from_static(&[0, 1, 2])));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub use crate::prelude::*;
#[doc(no_inline)]
pub use crate::{
    SyncBytesIterator, SyncListableStorageTraits, SyncMaybePartialValues,
    SyncReadableListableStorageTraits, SyncReadableStorageTraits,
    SyncReadableWritableListableStorageTraits, SyncReadableWritableStorageTraits,
    SyncWritableStorageTraits,
};
