//! A prelude for using and implementing stores, with the items common to the synchronous and asynchronous APIs.
//! Additions to this prelude are not considered breaking changes.
//!
//! `sync_prelude` and `async_prelude` add the traits of each API.

#[doc(no_inline)]
pub use crate::{
    byte_range::{ByteRange, ByteRangeIterator},
    Bytes, CowBytes, MaybeBytes, OffsetBytesIterator, PartialValues, StorageError, StoreKey,
    StoreKeys, StoreKeysPrefixes, StorePrefix, StorePrefixes,
};
