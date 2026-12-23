//! A prelude for implementing storage transformers, with the items common to the synchronous and asynchronous APIs.
//! Additions to this prelude are not considered breaking changes.
//!
//! `sync_prelude` and `async_prelude` add the traits of each API.

#[doc(no_inline)]
pub use crate::{
    StorageTransformer, StorageTransformerCreateError, StorageTransformerPlugin,
    StorageTransformerTraits,
};
