use zarrs_metadata::Configuration;
use zarrs_metadata::v2::MetadataV2;
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::{ExtensionName, MaybeSend, MaybeSync, ZarrVersion};

use crate::{
    Codec, CodecCreateError, CodecMetadataOptions, CodecOptions, PartialDecoderCapability,
    PartialEncoderCapability,
};

pub(crate) mod array;
#[cfg(feature = "async")]
pub(crate) mod array_partial_async;
pub(crate) mod array_partial_sync;
pub(crate) mod array_to_array;
pub(crate) mod array_to_bytes;
#[cfg(feature = "async")]
pub(crate) mod bytes_partial_async;
pub(crate) mod bytes_partial_sync;
pub(crate) mod bytes_to_bytes;

/// Trait for creating a codec from Zarr V2 metadata.
///
/// Types implementing this trait can be registered as V2 codec plugins via [`CodecPluginV2`](crate::CodecPluginV2).
pub trait CodecTraitsV2 {
    /// Create a codec from Zarr V2 metadata.
    ///
    /// # Errors
    /// Returns [`CodecCreateError`] if the codec cannot be created.
    fn create(metadata: &MetadataV2) -> Result<Codec, CodecCreateError>
    where
        Self: Sized;
}

/// Trait for creating a codec from Zarr V3 metadata.
///
/// Types implementing this trait can be registered as V3 codec plugins via [`CodecPluginV3`](crate::CodecPluginV3).
pub trait CodecTraitsV3 {
    /// Create a codec from Zarr V3 metadata.
    ///
    /// # Errors
    /// Returns [`CodecCreateError`] if the codec cannot be created.
    fn create(metadata: &MetadataV3) -> Result<Codec, CodecCreateError>
    where
        Self: Sized;
}

/// Codec traits.
pub trait CodecTraits: ExtensionName + MaybeSend + MaybeSync {
    /// Create the codec configuration.
    ///
    /// Returns `Ok(None)` when the codec has no configuration for this version or these options.
    /// A [`CodecChain`](crate::CodecChain) omits these codecs from its metadata.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the configuration cannot be created.
    fn configuration(
        &self,
        version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError>;

    /// Create the Zarr V3 codec configuration.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the configuration cannot be created.
    fn configuration_v3(
        &self,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        self.configuration(ZarrVersion::V3, options)
    }

    /// Create the Zarr V2 codec configuration.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the configuration cannot be created.
    fn configuration_v2(
        &self,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        self.configuration(ZarrVersion::V2, options)
    }

    /// Returns the partial decoder capability of this codec.
    fn partial_decoder_capability(&self, options: &CodecOptions) -> PartialDecoderCapability;

    /// Returns the partial encoder capability of this codec.
    fn partial_encoder_capability(&self) -> PartialEncoderCapability;
}
