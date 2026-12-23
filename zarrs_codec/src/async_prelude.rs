//! Preludes for implementing codecs with the asynchronous API.
//!
//! Use the prelude of the codec variant being implemented: [`array_to_array`], [`array_to_bytes`], or [`bytes_to_bytes`].
//! Each includes the items of [`prelude`](crate::prelude), which are also at the top level of this module.
//!
//! Additions to these preludes are not considered breaking changes.

pub use crate::prelude::*;

/// A prelude for implementing array-to-array codecs with the asynchronous API.
/// Additions to this prelude are not considered breaking changes.
pub mod array_to_array {
    pub use crate::prelude_shared::array_to_array::*;
    #[doc(no_inline)]
    pub use crate::{
        AsyncArrayPartialDecoderDecodeIntoExt, AsyncArrayPartialDecoderDirectDecodeTraits,
        AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
        AsyncArrayPartialEncoderTraits,
    };
}

/// A prelude for implementing array-to-bytes codecs with the asynchronous API.
/// Additions to this prelude are not considered breaking changes.
pub mod array_to_bytes {
    pub use crate::prelude_shared::array_to_bytes::*;
    #[doc(no_inline)]
    pub use crate::{
        AsyncArrayPartialDecoderDecodeIntoExt, AsyncArrayPartialDecoderDirectDecodeTraits,
        AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
        AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoderTraits,
        AsyncBytesPartialEncoderTraits,
    };
}

/// A prelude for implementing bytes-to-bytes codecs with the asynchronous API.
/// Additions to this prelude are not considered breaking changes.
pub mod bytes_to_bytes {
    pub use crate::prelude_shared::bytes_to_bytes::*;
    #[doc(no_inline)]
    pub use crate::{AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits};
}
