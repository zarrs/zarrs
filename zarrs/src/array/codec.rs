//! Zarr codecs.
//!
//! Array chunks can be encoded using a sequence of codecs, each of which specifies a bidirectional transform (an encode transform and a decode transform).
//! A codec can map array to an array, an array to bytes, or bytes to bytes.
//! A codec may support partial decoding to extract a byte range or array subset without needing to decode the entire input.
//!
//! A [`CodecChain`] represents a codec sequence consisting of any number of array to array and bytes to bytes codecs, and one array to bytes codec.
//! A codec chain is itself an array to bytes codec.
//! A cache may be inserted into a codec chain to optimise partial decoding where appropriate.
//!
//! See <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-encoding>.
//!
#![doc = include_str!("../../doc/status/codecs.md")]

pub mod array_to_array;
pub mod array_to_bytes;
pub mod bytes_to_bytes;

use std::sync::Arc;

// Array to array
#[cfg(feature = "bitround")]
pub use array_to_array::bitround::*;
pub use array_to_array::cast_value::*;
pub use array_to_array::fixedscaleoffset::*;
pub use array_to_array::numcodecs_packbits::*;
pub use array_to_array::reshape::*;
pub use array_to_array::squeeze::*;
#[cfg(feature = "transpose")]
pub use array_to_array::transpose::*;
// Array to bytes
pub use array_to_bytes::bytes::*;
pub use array_to_bytes::optional::*;
pub use array_to_bytes::packbits::*;
#[cfg(feature = "pcodec")]
pub use array_to_bytes::pcodec::*;
pub use array_to_bytes::sharding::*;
pub use array_to_bytes::vlen::*;
pub use array_to_bytes::vlen_array::*;
pub use array_to_bytes::vlen_bytes::*;
pub use array_to_bytes::vlen_utf8::*;
pub use array_to_bytes::vlen_v2::*;
#[cfg(feature = "zfp")]
pub use array_to_bytes::zfp::*;
#[cfg(feature = "zfp")]
pub use array_to_bytes::zfpy::*;
pub use zarrs_codec::{CodecChain, CodecChainBound};

// Bytes to bytes
#[cfg(feature = "adler32")]
pub use bytes_to_bytes::adler32::*;
#[cfg(feature = "blosc")]
pub use bytes_to_bytes::blosc::*;
#[cfg(feature = "bz2")]
pub use bytes_to_bytes::bz2::*;
#[cfg(feature = "crc32c")]
pub use bytes_to_bytes::crc32c::*;
#[cfg(feature = "fletcher32")]
pub use bytes_to_bytes::fletcher32::*;
#[cfg(feature = "gdeflate")]
pub use bytes_to_bytes::gdeflate::*;
#[cfg(feature = "gzip")]
pub use bytes_to_bytes::gzip::*;
pub use bytes_to_bytes::shuffle::*;
#[cfg(feature = "zlib")]
pub use bytes_to_bytes::zlib::*;
#[cfg(feature = "zstd")]
pub use bytes_to_bytes::zstd::*;

#[cfg(feature = "async")]
mod array_partial_async;
mod array_partial_sync;
#[cfg(feature = "async")]
mod bytes_partial_async;
mod bytes_partial_sync;
pub mod driver;
pub(crate) mod planned_partial_decoder;
pub(crate) mod planned_partial_encoder;

/// An error from a codec operation that performs storage I/O.
#[derive(Clone, Debug, thiserror::Error)]
pub enum CodecIoError {
    /// A codec error.
    #[error(transparent)]
    Codec(#[from] zarrs_codec::CodecError),
    /// A storage error.
    #[error(transparent)]
    Storage(#[from] zarrs_storage::StorageError),
}

pub use array_partial_sync::{
    ArrayPartialDecoderNoSubchunkingTraits, SyncArrayPartialDecoderSubchunkingTraits,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits,
};
pub use bytes_partial_sync::{SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits};
pub use planned_partial_decoder::PlannedArrayPartialDecoder;
#[cfg(feature = "async")]
pub use planned_partial_encoder::AsyncPlannedArrayPartialEncoder;
pub use planned_partial_encoder::SyncPlannedArrayPartialEncoder;

#[cfg(feature = "async")]
pub use array_partial_async::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoderTraits,
};
#[cfg(feature = "async")]
pub use bytes_partial_async::{AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits};

/// Re-export the `zarrs_codec` API.
///
/// The API is mostly useful to implementors of custom codecs.
/// Users can import less used types (e.g. errors) from this crate if needed.
pub use zarrs_codec as api;
pub use zarrs_codec::{plan, stream};

/// Returns the default array-to-bytes codec for a given data type.
///
/// The default codec is dependent on the data type:
///  - [`bytes`](array_to_bytes::bytes) for fixed-length data types,
///  - [`vlen-utf8`](array_to_bytes::vlen_utf8) for the [`StringDataType`](crate::array::data_type::StringDataType) variable-length data type,
///  - [`vlen-bytes`](array_to_bytes::vlen_bytes) for the [`BytesDataType`](crate::array::data_type::BytesDataType) variable-length data type,
///  - [`vlen`](array_to_bytes::vlen) for any other variable-length data type, and
///  - [`optional`](array_to_bytes::optional) wrapping the appropriate inner codec for optional data types.
#[must_use]
pub fn default_array_to_bytes_codec(
    data_type: &zarrs_data_type::DataType,
) -> Arc<dyn zarrs_codec::UnboundArrayToBytesCodecTraits> {
    match data_type {
        zarrs_data_type::DataType::Fixed(_) => Arc::<BytesCodec>::default(),
        zarrs_data_type::DataType::Variable(variable) => {
            // FIXME: Default to VlenCodec if ever stabilised.
            if variable
                .as_any()
                .is::<crate::array::data_type::StringDataType>()
            {
                Arc::new(VlenUtf8Codec::new())
            } else if variable
                .as_any()
                .is::<crate::array::data_type::BytesDataType>()
            {
                Arc::new(VlenBytesCodec::new())
            } else {
                Arc::new(VlenCodec::default())
            }
        }
        zarrs_data_type::DataType::Optional(optional) => {
            let mask_codecs = Arc::new(CodecChain::new(
                vec![],
                Arc::new(PackBitsCodec::default()),
                vec![],
            ));
            let data_codecs = Arc::new(CodecChain::new(
                vec![],
                default_array_to_bytes_codec(optional.data_type()),
                vec![],
            ));
            Arc::new(array_to_bytes::optional::OptionalCodec::new(
                mask_codecs,
                data_codecs,
            ))
        }
        // The vlen codec rejects unsupported layouts when bound.
        _ => Arc::new(VlenCodec::default()),
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod test_helpers {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use crate::array::Resources;
    use zarrs_codec::{
        ArrayToBytesCodecTraits, BytesToBytesCodecTraits, CodecError, CodecOptions,
        CodecSpecificOptions, UnboundArrayToArrayCodecTraits, UnboundArrayToBytesCodecTraits,
    };
    use zarrs_data_type::{DataType, FillValue};

    #[cfg(feature = "async")]
    use super::{
        AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits,
        AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits,
        AsyncPlannedArrayPartialEncoder,
    };
    use super::{
        BytesCodec, CodecChain, CodecIoError, PlannedArrayPartialDecoder,
        SyncArrayPartialDecoderTraits, SyncArrayPartialEncoderTraits,
        SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits,
        SyncPlannedArrayPartialEncoder,
    };

    pub(crate) fn bound_a2b_partial_decoder(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecIoError> {
        Ok(Arc::new(PlannedArrayPartialDecoder::prepare_sync(
            codec,
            input_handle,
            shape,
            options,
            resources,
        )?))
    }

    pub(crate) fn bound_a2b_partial_encoder(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_output_handle: Arc<dyn SyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialEncoderTraits>, CodecIoError> {
        Ok(Arc::new(SyncPlannedArrayPartialEncoder::new(
            codec,
            input_output_handle,
            shape,
        )))
    }

    #[cfg(feature = "async")]
    #[allow(clippy::unused_async)]
    pub(crate) async fn bound_a2b_async_partial_encoder(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_output_handle: Arc<dyn AsyncBytesPartialEncoderTraits>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecIoError> {
        Ok(Arc::new(AsyncPlannedArrayPartialEncoder::new(
            codec,
            input_output_handle,
            shape,
        )))
    }

    #[cfg(feature = "async")]
    pub(crate) async fn bound_a2b_async_partial_decoder(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecIoError> {
        Ok(Arc::new(
            PlannedArrayPartialDecoder::prepare_async(
                codec,
                input_handle,
                shape,
                options,
                resources,
            )
            .await?,
        ))
    }

    pub(crate) fn unbound_a2b_partial_decoder(
        codec: Arc<dyn UnboundArrayToBytesCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![], codec, vec![])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(PlannedArrayPartialDecoder::prepare_sync(
            chain,
            input_handle,
            shape,
            options,
            resources,
        )?))
    }

    #[cfg(feature = "async")]
    pub(crate) async fn unbound_a2b_async_partial_decoder(
        codec: Arc<dyn UnboundArrayToBytesCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![], codec, vec![])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(
            PlannedArrayPartialDecoder::prepare_async(
                chain,
                input_handle,
                shape,
                options,
                resources,
            )
            .await?,
        ))
    }

    pub(crate) fn a2a_partial_decoder(
        codec: Arc<dyn UnboundArrayToArrayCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![codec], Arc::new(BytesCodec::default()), vec![])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(PlannedArrayPartialDecoder::prepare_sync(
            chain,
            input_handle,
            shape,
            options,
            resources,
        )?))
    }

    #[cfg(feature = "async")]
    pub(crate) async fn a2a_async_partial_decoder(
        codec: Arc<dyn UnboundArrayToArrayCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![codec], Arc::new(BytesCodec::default()), vec![])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(
            PlannedArrayPartialDecoder::prepare_async(
                chain,
                input_handle,
                shape,
                options,
                resources,
            )
            .await?,
        ))
    }

    pub(crate) fn b2b_partial_decoder(
        codec: Arc<dyn BytesToBytesCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![], Arc::new(BytesCodec::default()), vec![codec])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(PlannedArrayPartialDecoder::prepare_sync(
            chain,
            input_handle,
            shape,
            options,
            resources,
        )?))
    }

    #[cfg(feature = "async")]
    pub(crate) async fn b2b_async_partial_decoder(
        codec: Arc<dyn BytesToBytesCodecTraits>,
        data_type: DataType,
        fill_value: Option<FillValue>,
        input_handle: Arc<dyn AsyncBytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecIoError> {
        let chain = CodecChain::new(vec![], Arc::new(BytesCodec::default()), vec![codec])
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .map_err(|e| CodecError::Other(e.to_string()))?;
        Ok(Arc::new(
            PlannedArrayPartialDecoder::prepare_async(
                chain,
                input_handle,
                shape,
                options,
                resources,
            )
            .await?,
        ))
    }
}
