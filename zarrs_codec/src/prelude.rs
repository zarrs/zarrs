//! A prelude with the items common to all codec variants and to the synchronous and asynchronous APIs.
//! Additions to this prelude are not considered breaking changes.
//!
//! This suffices for registering a codec.
//! To implement a codec, use the prelude of its variant in `sync_prelude` or `async_prelude`, which includes these items.

#[doc(no_inline)]
pub use crate::{
    Codec, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions, CodecPluginV2,
    CodecPluginV3, CodecSpecificOptions, CodecTraits, CodecTraitsV2, CodecTraitsV3,
    ComputeResources, CowBytes, InvalidBytesLengthError, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, Resources,
};
