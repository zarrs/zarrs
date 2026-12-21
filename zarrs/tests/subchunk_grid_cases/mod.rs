//! Shared scenarios for the chunk-local subchunk grid tests.
//!
//! Every case wraps a `sharding_indexed` array-to-bytes codec (the source of subchunks) in an
//! optional array-to-array codec, so that the chunk-local subchunk grid has to be forwarded or
//! remapped by that codec's partial decoder.
#![allow(dead_code)]

use std::num::NonZeroU64;
use std::sync::Arc;
#[cfg(feature = "transpose")]
use std::sync::atomic::{AtomicUsize, Ordering};

use zarrs::array::builder::ArrayBuilderFillValue;
#[cfg(feature = "bitround")]
use zarrs::array::codec::BitroundCodec;
use zarrs::array::codec::array_to_array::reshape::ReshapeShape;
use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
use zarrs::array::codec::{CastValueCodec, ReshapeCodec, SqueezeCodec};
#[cfg(feature = "transpose")]
use zarrs::array::codec::{TransposeCodec, TransposeOrder};
use zarrs::array::{
    ArrayBuilder, ArrayBytes, ArrayToArrayCodecTraits, ChunkGrid, CodecCreateError,
    CodecMetadataOptions, CodecOptions, CodecTraits, ComputeResources, DataType, FillValue,
    RecommendedConcurrency, UnboundArrayToArrayCodecTraits, data_type,
};
use zarrs::metadata::Configuration;
#[cfg(feature = "transpose")]
use zarrs_codec::{
    ArrayBytesTarget, ArrayToArrayCodecDecodeIntoExt, ArrayToArrayCodecDirectDecodeTraits,
    ArrayToArrayCodecGeometryTraits, ChunkGridDecoded, ChunkGridDecodedRef, ChunkGridEncoded,
    ChunkGridEncodedRef,
};
use zarrs_codec::{
    ArrayCodecTraits, ArrayToArrayCodecGeometryIdentityTraits, CodecError, CodecSpecificOptions,
    PartialDecoderCapability, PartialEncoderCapability,
};
use zarrs_plugin::ZarrVersion;

pub(crate) const fn nz(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

/// An identity array-to-array codec that deliberately does not implement `partial_decoder`.
///
/// It therefore always resolves to [`CodecPartialDefault`](zarrs_codec::CodecPartialDefault),
/// unlike any real codec, which may gain a bespoke partial codec at any time.
#[derive(Debug)]
pub(crate) struct IdentityCodec {
    /// Whether the codec reports partial read and decode support; without it, a codec chain caches its input.
    pub(crate) partial_decode: bool,
}

#[derive(Debug)]
struct IdentityCodecBound {
    data_type: DataType,
    fill_value: Option<FillValue>,
}

zarrs_plugin::impl_extension_aliases!(IdentityCodec, v3: "zarrs.test.identity");

impl CodecTraits for IdentityCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(Some(Configuration::default()))
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        // The default array-to-array partial decoder supports partial read/decode.
        PartialDecoderCapability {
            partial_read: self.partial_decode,
            partial_decode: self.partial_decode,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl UnboundArrayToArrayCodecTraits for IdentityCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        Ok(Arc::new(IdentityCodecBound {
            data_type,
            fill_value,
        }))
    }
}

impl ArrayCodecTraits for IdentityCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToArrayCodecGeometryIdentityTraits for IdentityCodecBound {}

impl ArrayToArrayCodecTraits for IdentityCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn encoded_data_type(&self) -> &DataType {
        &self.data_type
    }

    fn encoded_fill_value(&self) -> Option<&FillValue> {
        self.fill_value.as_ref()
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(bytes)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Ok(bytes)
    }
}

/// A non-identity array-to-array codec that deliberately does not implement `partial_decoder`.
///
/// It wraps [`TransposeCodec`] while resolving its partial decoder to
/// [`CodecPartialDefault`](zarrs_codec::CodecPartialDefault), verifying that
/// [`CodecPartialDefault`](zarrs_codec::CodecPartialDefault) maps chunk-local subchunk grids
/// through [`ArrayToArrayCodecGeometryTraits::decoded_local_subchunk_grids`].
///
/// Its direct decoder is a separate object that forwards to the transpose codec's, and it counts
/// decode calls so tests can check which decode path a codec chain took.
#[cfg(feature = "transpose")]
#[derive(Debug)]
pub(crate) struct DefaultPartialTransposeCodec {
    inner: TransposeCodec,
    calls: Arc<DecodeCalls>,
}

#[cfg(feature = "transpose")]
impl DefaultPartialTransposeCodec {
    pub(crate) fn new(order: TransposeOrder) -> Self {
        Self {
            inner: TransposeCodec::new(order),
            calls: Arc::default(),
        }
    }

    /// The decode calls made by codecs bound from this codec.
    pub(crate) fn calls(&self) -> &DecodeCalls {
        &self.calls
    }
}

/// Counts of the decode calls made through a [`DefaultPartialTransposeCodec`].
#[cfg(feature = "transpose")]
#[derive(Debug, Default)]
pub(crate) struct DecodeCalls {
    decode: AtomicUsize,
    encoded_target: AtomicUsize,
    decode_into_direct: AtomicUsize,
}

#[cfg(feature = "transpose")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeCallCounts {
    /// Calls of `ArrayToArrayCodecTraits::decode`, as made by a decode-and-copy fallback.
    pub(crate) decode: usize,
    /// Calls of the direct decoder's `encoded_target`.
    pub(crate) encoded_target: usize,
    /// Calls of the direct decoder's `decode_into_direct`.
    pub(crate) decode_into_direct: usize,
}

#[cfg(feature = "transpose")]
impl DecodeCalls {
    /// Return the counts since the last call, and reset them.
    pub(crate) fn take(&self) -> DecodeCallCounts {
        DecodeCallCounts {
            decode: self.decode.swap(0, Ordering::Relaxed),
            encoded_target: self.encoded_target.swap(0, Ordering::Relaxed),
            decode_into_direct: self.decode_into_direct.swap(0, Ordering::Relaxed),
        }
    }
}

#[cfg(feature = "transpose")]
#[derive(Debug)]
struct DefaultPartialTransposeCodecBound {
    inner: Arc<dyn ArrayToArrayCodecTraits>,
    calls: Arc<DecodeCalls>,
    direct: ForwardedTransposeDirectDecoder,
}

/// The direct decoder of [`DefaultPartialTransposeCodecBound`], forwarding to the transpose codec's.
#[cfg(feature = "transpose")]
#[derive(Debug)]
struct ForwardedTransposeDirectDecoder {
    inner: Arc<dyn ArrayToArrayCodecTraits>,
    calls: Arc<DecodeCalls>,
}

#[cfg(feature = "transpose")]
zarrs_plugin::impl_extension_aliases!(
    DefaultPartialTransposeCodec,
    v3: "zarrs.test.default_partial_transpose"
);

#[cfg(feature = "transpose")]
impl CodecTraits for DefaultPartialTransposeCodec {
    fn configuration(
        &self,
        version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        self.inner.configuration(version, options)
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

#[cfg(feature = "transpose")]
impl UnboundArrayToArrayCodecTraits for DefaultPartialTransposeCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        let inner = self
            .inner
            .with_context(data_type, fill_value, codec_specific_options)?;
        Ok(Arc::new(DefaultPartialTransposeCodecBound {
            inner: inner.clone(),
            calls: self.calls.clone(),
            direct: ForwardedTransposeDirectDecoder {
                inner,
                calls: self.calls.clone(),
            },
        }))
    }
}

/// Implement the codec traits of `$codec` by forwarding to its `inner` codec, counting `decode` calls.
#[cfg(feature = "transpose")]
macro_rules! forward_to_inner_transpose {
    ($codec:ty, |$this:ident| $as_direct_decoder:expr) => {
        impl ArrayCodecTraits for $codec {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn data_type(&self) -> &DataType {
                self.inner.data_type()
            }

            fn fill_value(&self) -> Option<&FillValue> {
                self.inner.fill_value()
            }

            fn recommended_concurrency(
                &self,
                shape: &[NonZeroU64],
            ) -> Result<RecommendedConcurrency, CodecError> {
                self.inner.recommended_concurrency(shape)
            }
        }

        impl ArrayToArrayCodecGeometryTraits for $codec {
            fn encoded_shape(
                &self,
                decoded_shape: &[NonZeroU64],
            ) -> Result<zarrs::array::ChunkShape, CodecError> {
                self.inner.encoded_shape(decoded_shape)
            }

            fn encoded_chunk_grid(
                &self,
                decoded_chunk_grid: ChunkGridDecodedRef<'_>,
            ) -> Result<ChunkGridEncoded, zarrs_chunk_grid::ChunkGridCreateError> {
                self.inner.encoded_chunk_grid(decoded_chunk_grid)
            }

            fn decoded_subchunk_grid(
                &self,
                decoded_chunk_grid: ChunkGridDecodedRef<'_>,
                encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
            ) -> Result<ChunkGridDecoded, zarrs_chunk_grid::ChunkGridCreateError> {
                self.inner
                    .decoded_subchunk_grid(decoded_chunk_grid, encoded_subchunk_grid)
            }

            fn decoded_local_subchunk_grid(
                &self,
                decoded_shape: &[NonZeroU64],
                encoded_subchunk_grid: &ChunkGrid,
            ) -> Result<Option<ChunkGrid>, CodecError> {
                self.inner
                    .decoded_local_subchunk_grid(decoded_shape, encoded_subchunk_grid)
            }

            fn encoded_element_indices(
                &self,
                decoded_shape: &[NonZeroU64],
                decoded_element_indices: &[u64],
            ) -> Result<Option<zarrs::array::ArrayIndices>, CodecError> {
                self.inner
                    .encoded_element_indices(decoded_shape, decoded_element_indices)
            }

            fn encoded_subset(
                &self,
                decoded_shape: &[NonZeroU64],
                decoded_subset: &zarrs::array::ArraySubset,
            ) -> Result<Option<zarrs::array::ArraySubset>, CodecError> {
                self.inner.encoded_subset(decoded_shape, decoded_subset)
            }
        }

        impl ArrayToArrayCodecTraits for $codec {
            fn as_direct_decoder(&self) -> Option<&dyn ArrayToArrayCodecDirectDecodeTraits> {
                let $this = self;
                $as_direct_decoder
            }

            fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
                self
            }

            fn encoded_data_type(&self) -> &DataType {
                self.inner.encoded_data_type()
            }

            fn encoded_fill_value(&self) -> Option<&FillValue> {
                self.inner.encoded_fill_value()
            }

            fn encode<'a>(
                &self,
                bytes: ArrayBytes<'a>,
                shape: &[NonZeroU64],
                options: &CodecOptions,
                resources: &ComputeResources,
            ) -> Result<ArrayBytes<'a>, CodecError> {
                self.inner.encode(bytes, shape, options, resources)
            }

            fn decode<'a>(
                &self,
                bytes: ArrayBytes<'a>,
                shape: &[NonZeroU64],
                options: &CodecOptions,
                resources: &ComputeResources,
            ) -> Result<ArrayBytes<'a>, CodecError> {
                self.calls.decode.fetch_add(1, Ordering::Relaxed);
                self.inner.decode(bytes, shape, options, resources)
            }
        }
    };
}

#[cfg(feature = "transpose")]
forward_to_inner_transpose!(DefaultPartialTransposeCodecBound, |this| Some(&this.direct));

#[cfg(feature = "transpose")]
forward_to_inner_transpose!(ForwardedTransposeDirectDecoder, |this| Some(this));

// SAFETY: `encoded_target` and `decode_into_direct` forward to the transpose codec's direct decoder unchanged, or to the defaults if it has none.
#[cfg(feature = "transpose")]
unsafe impl ArrayToArrayCodecDirectDecodeTraits for ForwardedTransposeDirectDecoder {
    fn decode_into_direct(
        &self,
        bytes: ArrayBytes<'_>,
        shape: &[NonZeroU64],
        target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        self.calls
            .decode_into_direct
            .fetch_add(1, Ordering::Relaxed);
        // Dispatches to the transpose codec's `decode_into_direct`, or decodes and copies without one.
        ArrayToArrayCodecDecodeIntoExt::decode_into(
            self.inner.as_ref(),
            bytes,
            shape,
            target,
            options,
            resources,
        )
    }

    fn encoded_target<'t>(
        &self,
        decoded_shape: &[NonZeroU64],
        target: &'t mut ArrayBytesTarget<'_>,
    ) -> Option<ArrayBytesTarget<'t>> {
        self.calls.encoded_target.fetch_add(1, Ordering::Relaxed);
        self.inner
            .as_direct_decoder()?
            .encoded_target(decoded_shape, target)
    }
}

pub(crate) struct Case {
    /// Identifies the case in assertion failures.
    pub(crate) name: &'static str,
    /// The array-to-array codec under test, applied before the sharding codec.
    pub(crate) codec: Option<Arc<dyn UnboundArrayToArrayCodecTraits>>,
    pub(crate) data_type: DataType,
    pub(crate) fill_value: ArrayBuilderFillValue,
    /// The data type seen by the sharding codec, i.e. after `codec`.
    pub(crate) encoded_data_type: DataType,
    pub(crate) array_shape: Vec<u64>,
    pub(crate) chunk_shape: Vec<u64>,
    /// The sharding inner chunk shape, in the encoded representation.
    pub(crate) encoded_subchunk_shape: Vec<NonZeroU64>,
    /// The chunk to resolve the local subchunk grid for. It is written by the tests.
    pub(crate) chunk_indices: Vec<u64>,
    /// A chunk that the tests leave unwritten, for the absent/`exists` assertions.
    pub(crate) absent_chunk_indices: Vec<u64>,
    /// The expected local subchunk shape, in the decoded chunk representation.
    pub(crate) local_subchunk_shape: Vec<NonZeroU64>,
}

impl Case {
    /// An [`ArrayBuilder`] for this case, ready to `build` against a sync or async store.
    pub(crate) fn builder(&self) -> ArrayBuilder {
        let sharding =
            ShardingCodecBuilder::new(self.encoded_subchunk_shape.clone(), &self.encoded_data_type)
                .build_arc();
        let mut builder = ArrayBuilder::new(
            self.array_shape.clone(),
            self.chunk_shape.clone(),
            self.data_type.clone(),
            self.fill_value.clone(),
        );
        if let Some(codec) = &self.codec {
            builder.array_to_array_codecs(vec![codec.clone()]);
        }
        builder.array_to_bytes_codec(sharding);
        builder
    }

    /// Zeroed chunk bytes, whatever the data type.
    ///
    /// Every case uses a non-zero fill value, so a zeroed chunk is never elided as empty.
    pub(crate) fn zero_chunk_bytes(&self) -> ArrayBytes<'static> {
        let DataType::Fixed(fixed) = &self.data_type else {
            panic!("{}: expected a fixed-size data type", self.name);
        };
        let num_elements: u64 = self.chunk_shape.iter().product();
        ArrayBytes::new_flen(vec![
            0u8;
            usize::try_from(num_elements).unwrap() * fixed.size()
        ])
    }

    /// Assert that `grid` is the expected chunk-local subchunk grid.
    pub(crate) fn assert_local_grid(&self, grid: Option<&ChunkGrid>) {
        let grid = grid.unwrap_or_else(|| panic!("{}: expected a local subchunk grid", self.name));
        assert_eq!(
            grid.array_shape(),
            self.chunk_shape,
            "{}: local grid covers the decoded chunk",
            self.name
        );
        assert_eq!(
            grid.chunk_shape(&vec![0; self.chunk_shape.len()]).unwrap(),
            Some(self.local_subchunk_shape.clone()),
            "{}: local subchunk shape",
            self.name
        );
    }
}

/// A sharded array with no array-to-array codec, used by the partial encoder and cache tests.
pub(crate) fn plain_sharding() -> Case {
    Case {
        name: "sharding",
        codec: None,
        data_type: data_type::uint16(),
        fill_value: 1u16.into(),
        encoded_data_type: data_type::uint16(),
        array_shape: vec![8, 4],
        chunk_shape: vec![4, 4],
        encoded_subchunk_shape: vec![nz(2), nz(2)],
        chunk_indices: vec![0, 0],
        absent_chunk_indices: vec![1, 0],
        local_subchunk_shape: vec![nz(2), nz(2)],
    }
}

/// One case per array-to-array partial decoder that has to propagate a subchunk grid.
#[allow(clippy::too_many_lines)]
pub(crate) fn cases() -> Vec<Case> {
    vec![
        plain_sharding(),
        #[cfg(feature = "bitround")]
        Case {
            name: "bitround",
            codec: Some(Arc::new(
                BitroundCodec::new_with_configuration(
                    &serde_json::from_str(r#"{"keepbits": 8}"#).unwrap(),
                )
                .unwrap(),
            )),
            data_type: data_type::float32(),
            fill_value: 1.0f32.into(),
            encoded_data_type: data_type::float32(),
            array_shape: vec![8, 4],
            chunk_shape: vec![4, 4],
            encoded_subchunk_shape: vec![nz(2), nz(2)],
            chunk_indices: vec![0, 0],
            absent_chunk_indices: vec![1, 0],
            local_subchunk_shape: vec![nz(2), nz(2)],
        },
        Case {
            name: "cast_value",
            codec: Some(Arc::new(
                CastValueCodec::new_with_configuration(
                    &serde_json::from_str(r#"{"data_type": "uint16"}"#).unwrap(),
                )
                .unwrap(),
            )),
            data_type: data_type::uint8(),
            fill_value: 1u8.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![8, 4],
            chunk_shape: vec![4, 4],
            encoded_subchunk_shape: vec![nz(2), nz(2)],
            chunk_indices: vec![0, 0],
            absent_chunk_indices: vec![1, 0],
            local_subchunk_shape: vec![nz(2), nz(2)],
        },
        // `IdentityCodec` has no bespoke partial decoder, so it exercises `CodecPartialDefault`.
        Case {
            name: "identity",
            codec: Some(Arc::new(IdentityCodec {
                partial_decode: true,
            })),
            data_type: data_type::uint16(),
            fill_value: 1u16.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![8, 4],
            chunk_shape: vec![4, 4],
            encoded_subchunk_shape: vec![nz(2), nz(2)],
            chunk_indices: vec![0, 0],
            absent_chunk_indices: vec![1, 0],
            local_subchunk_shape: vec![nz(2), nz(2)],
        },
        Case {
            name: "reshape",
            codec: Some(Arc::new(ReshapeCodec::new(
                ReshapeShape::new([nz(12).into()]).unwrap(),
            ))),
            data_type: data_type::uint16(),
            fill_value: 1u16.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![4, 6],
            chunk_shape: vec![2, 6],
            encoded_subchunk_shape: vec![nz(3)],
            chunk_indices: vec![1, 0],
            absent_chunk_indices: vec![0, 0],
            local_subchunk_shape: vec![nz(1), nz(3)],
        },
        Case {
            name: "squeeze",
            codec: Some(Arc::new(SqueezeCodec::new())),
            data_type: data_type::uint16(),
            fill_value: 1u16.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![2, 4],
            chunk_shape: vec![1, 4],
            encoded_subchunk_shape: vec![nz(2)],
            chunk_indices: vec![1, 0],
            absent_chunk_indices: vec![0, 0],
            local_subchunk_shape: vec![nz(1), nz(2)],
        },
        #[cfg(feature = "transpose")]
        Case {
            name: "default_partial_transpose",
            codec: Some(Arc::new(DefaultPartialTransposeCodec::new(
                TransposeOrder::new(&[1, 0]).unwrap(),
            ))),
            data_type: data_type::uint16(),
            fill_value: 1u16.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![8, 6],
            chunk_shape: vec![4, 6],
            encoded_subchunk_shape: vec![nz(3), nz(2)],
            chunk_indices: vec![0, 0],
            absent_chunk_indices: vec![1, 0],
            local_subchunk_shape: vec![nz(2), nz(3)],
        },
        #[cfg(feature = "transpose")]
        Case {
            name: "transpose",
            codec: Some(Arc::new(TransposeCodec::new(
                TransposeOrder::new(&[1, 0]).unwrap(),
            ))),
            data_type: data_type::uint16(),
            fill_value: 1u16.into(),
            encoded_data_type: data_type::uint16(),
            array_shape: vec![8, 6],
            chunk_shape: vec![4, 6],
            encoded_subchunk_shape: vec![nz(3), nz(2)],
            chunk_indices: vec![0, 0],
            absent_chunk_indices: vec![1, 0],
            local_subchunk_shape: vec![nz(2), nz(3)],
        },
    ]
}
