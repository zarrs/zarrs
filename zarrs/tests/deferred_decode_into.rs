//! Regression tests for producer placement through codec-chain boundaries.
#![allow(missing_docs)]

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::{BytesCodec, CodecChain};
use zarrs::array::{ArraySubset, Endianness, Resources, data_type};
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayToBytesCodecDecodeIntoExt as _,
    ArrayToBytesCodecTraits, BytesDecodeInput, BytesRepresentation,
    BytesToBytesCodecDirectDecodeTraits, BytesToBytesCodecTraits, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits, ComputeResources,
    CowBytes, UnboundArrayToBytesCodecTraits, ValidateChecksums,
};
use zarrs_data_type::FillValue;
use zarrs_metadata::Configuration;
use zarrs_plugin::{ExtensionName, ZarrVersion};

#[derive(Debug, PartialEq, Eq)]
struct Call {
    id: usize,
    direct: bool,
    representation: BytesRepresentation,
    pointer: usize,
}

#[derive(Debug)]
struct Producer {
    id: usize,
    efficient: bool,
    trailer: bool,
    fail: bool,
    calls: Arc<Mutex<Vec<Call>>>,
}

impl ExtensionName for Producer {
    fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
        None
    }
}

impl CodecTraits for Producer {
    fn configuration(
        &self,
        _: ZarrVersion,
        _: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(None)
    }

    fn partial_decoder_capability(
        &self,
        _options: &zarrs_codec::CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }
    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl Producer {
    fn record(&self, direct: bool, representation: &BytesRepresentation, pointer: usize) {
        self.calls.lock().unwrap().push(Call {
            id: self.id,
            direct,
            representation: *representation,
            pointer,
        });
    }
    fn payload<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8], CodecError> {
        if self.fail {
            return Err(CodecError::Other("producer failure".into()));
        }
        if self.trailer {
            bytes
                .strip_suffix(&[u8::try_from(self.id).unwrap()])
                .ok_or_else(|| CodecError::Other("wrong trailer".into()))
        } else {
            Ok(bytes)
        }
    }
}

impl BytesToBytesCodecTraits for Producer {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self
    }
    fn recommended_concurrency(
        &self,
        _: &zarrs_codec::BytesRepresentation,
    ) -> Result<zarrs_codec::RecommendedConcurrency, zarrs_codec::CodecError> {
        Ok(zarrs_codec::RecommendedConcurrency::new_maximum(1))
    }
    fn encoded_representation(&self, decoded: &BytesRepresentation) -> BytesRepresentation {
        match (*decoded, self.trailer) {
            (BytesRepresentation::FixedSize(n), true) => BytesRepresentation::FixedSize(n + 1),
            _ => *decoded,
        }
    }
    fn encode<'a>(
        &self,
        bytes: CowBytes<'a>,
        _: &CodecOptions,
        _: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let mut bytes = bytes.into_vec();
        if self.trailer {
            bytes.push(u8::try_from(self.id).unwrap());
        }
        Ok(bytes.into())
    }
    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        repr: &BytesRepresentation,
        options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        if options.validate_checksums() == ValidateChecksums::Never {
            self.record(false, repr, 0);
            return Err(CodecError::Other(
                "producer rejected operation options".into(),
            ));
        }
        let result = self.payload(&bytes).map(<[u8]>::to_vec);
        self.record(
            false,
            repr,
            result.as_ref().map_or(0, |v| v.as_ptr() as usize),
        );
        result.map(Into::into)
    }
    fn as_direct_decoder(&self) -> Option<&dyn BytesToBytesCodecDirectDecodeTraits> {
        self.efficient.then_some(self)
    }
}

// SAFETY: every byte of `output` is written from the equal-length payload before returning `Ok`.
unsafe impl BytesToBytesCodecDirectDecodeTraits for Producer {
    fn decode_into_direct(
        &self,
        bytes: CowBytes<'_>,
        repr: &BytesRepresentation,
        output: &mut [MaybeUninit<u8>],
        options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        self.record(true, repr, output.as_ptr() as usize);
        if options.validate_checksums() == ValidateChecksums::Never {
            return Err(CodecError::Other(
                "producer rejected operation options".into(),
            ));
        }
        let bytes = self.payload(&bytes)?;
        if bytes.len() != output.len() {
            return Err(CodecError::Other("wrong decoded length".into()));
        }
        for (output, &byte) in output.iter_mut().zip(bytes) {
            output.write(byte);
        }
        Ok(())
    }
}

fn producer(
    calls: &Arc<Mutex<Vec<Call>>>,
    id: usize,
    efficient: bool,
    trailer: bool,
    fail: bool,
) -> Arc<dyn BytesToBytesCodecTraits> {
    Arc::new(Producer {
        id,
        efficient,
        trailer,
        fail,
        calls: calls.clone(),
    })
}

fn bind(chain: &CodecChain) -> Arc<dyn ArrayToBytesCodecTraits> {
    chain
        .with_context(
            data_type::uint16(),
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap()
}

fn endian(non_native: bool) -> Endianness {
    match (cfg!(target_endian = "little"), non_native) {
        (true, false) | (false, true) => Endianness::Little,
        _ => Endianness::Big,
    }
}

fn native_bytes() -> Vec<u8> {
    [0x1234u16, 0xabcd, 1, 0xff00]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect()
}

fn run(chain: &dyn ArrayToBytesCodecTraits, padded: bool) -> (Vec<u8>, usize) {
    let shape = [NonZeroU64::new(2).unwrap(); 2];
    let options = CodecOptions::default();
    let encoded = chain
        .encode(
            ArrayBytes::new_flen(native_bytes()),
            &shape,
            &options,
            &ComputeResources::default(),
        )
        .unwrap();
    let mut output = vec![0xa5; if padded { 12 } else { 8 }];
    let pointer = output.as_ptr() as usize;
    let target_shape = [2, if padded { 3 } else { 2 }];
    {
        // SAFETY: this is the only view and no other access occurs until it is dropped.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &target_shape,
                ArraySubset::new_with_ranges(&[0..2, 0..2]),
            )
            .unwrap()
        };
        chain
            .decode_into(
                BytesDecodeInput::from(encoded),
                &shape,
                &mut ArrayBytesTarget::Fixed(view),
                &options,
                &ComputeResources::default(),
            )
            .unwrap();
    }
    let expected = native_bytes();
    if padded {
        assert_eq!(&output[..4], &expected[..4]);
        assert_eq!(&output[6..10], &expected[4..]);
        assert_eq!(&output[4..6], &[0xa5; 2]);
        assert_eq!(&output[10..], &[0xa5; 2]);
    } else {
        assert_eq!(output, expected);
    }
    (output, pointer)
}

#[test]
fn efficient_producer_writes_final_pointer_before_endian_conversion() {
    for non_native in [false, true] {
        let calls = Arc::default();
        let chain = bind(&CodecChain::new(
            vec![],
            Arc::new(BytesCodec::new(Some(endian(non_native)))),
            vec![producer(&calls, 1, true, false, false)],
        ));
        let (_, pointer) = run(chain.as_ref(), false);
        assert_eq!(
            *calls.lock().unwrap(),
            [Call {
                id: 1,
                direct: true,
                representation: BytesRepresentation::FixedSize(8),
                pointer
            }]
        );
    }
}

#[test]
fn producer_without_direct_decoder_decodes_normally() {
    for non_native in [false, true] {
        let calls = Arc::default();
        let chain = bind(&CodecChain::new(
            vec![],
            Arc::new(BytesCodec::new(Some(endian(non_native)))),
            vec![producer(&calls, 1, false, false, false)],
        ));
        let (_, pointer) = run(chain.as_ref(), false);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].direct);
        assert_ne!(calls[0].pointer, pointer);
    }
}

#[test]
fn strided_target_resolves_producer_and_preserves_sentinels() {
    let calls = Arc::default();
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![producer(&calls, 1, true, false, false)],
    ));
    let (_, pointer) = run(chain.as_ref(), true);
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].direct);
    assert_ne!(calls[0].pointer, pointer);
}

/// An array-to-bytes codec wrapping `bytes` that counts calls to its `decode_into`.
#[derive(Debug)]
struct PlacingReceiver {
    decode_into_calls: Arc<AtomicUsize>,
}

impl ExtensionName for PlacingReceiver {
    fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
        None
    }
}

impl CodecTraits for PlacingReceiver {
    fn configuration(
        &self,
        _: ZarrVersion,
        _: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(None)
    }
    fn partial_decoder_capability(
        &self,
        _options: &zarrs_codec::CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }
    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl UnboundArrayToBytesCodecTraits for PlacingReceiver {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self
    }
    fn with_context(
        &self,
        data_type: zarrs_data_type::DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, zarrs_codec::CodecCreateError> {
        Ok(Arc::new(PlacingReceiverBound {
            bytes: BytesCodec::new(Some(endian(true))).with_context(
                data_type,
                fill_value,
                codec_specific_options,
            )?,
            decode_into_calls: Arc::clone(&self.decode_into_calls),
        }))
    }
}

#[derive(Debug)]
struct PlacingReceiverBound {
    bytes: Arc<dyn ArrayToBytesCodecTraits>,
    decode_into_calls: Arc<AtomicUsize>,
}

impl zarrs_codec::ArrayCodecTraits for PlacingReceiverBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn data_type(&self) -> &zarrs_data_type::DataType {
        self.bytes.data_type()
    }
    fn fill_value(&self) -> Option<&FillValue> {
        self.bytes.fill_value()
    }
    fn recommended_concurrency(
        &self,
        _: &[NonZeroU64],
    ) -> Result<zarrs_codec::RecommendedConcurrency, CodecError> {
        Ok(zarrs_codec::RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for PlacingReceiverBound {
    fn try_into_direct_decoder(
        self: Arc<Self>,
    ) -> Result<zarrs_codec::ArrayToBytesCodecDirectDecoder, zarrs_codec::ArrayToBytesCodec> {
        Ok(self)
    }

    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }
    fn as_direct_decoder(&self) -> Option<&dyn zarrs_codec::ArrayToBytesCodecDirectDecodeTraits> {
        Some(self)
    }
    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        self.bytes.encoded_representation(shape)
    }
    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        self.bytes.encode(bytes, shape, options, resources)
    }
    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.bytes.decode(bytes, shape, options, resources)
    }
}

// SAFETY: `decode_into_direct` decodes with the inner codec's
// `ArrayToBytesCodecDecodeIntoExt::decode_into`, which initialises the target, and the planned and
// prepared decodes are the defaults.
unsafe impl zarrs_codec::ArrayToBytesCodecDirectDecodeTraits for PlacingReceiverBound {
    fn decode_into_direct(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        self.decode_into_calls.fetch_add(1, Ordering::Relaxed);
        self.bytes
            .decode_into(input, shape, output_target, options, resources)
    }
}

#[test]
fn strided_target_forwards_to_array_to_bytes_decode_into() {
    // The array-to-bytes codec places its own output (e.g. sharding places subchunks) rather than
    // the chain decoding the whole chunk and copying it into a strided target.
    for padded in [false, true] {
        let calls = Arc::default();
        let decode_into_calls = Arc::default();
        let chain = bind(&CodecChain::new(
            vec![],
            Arc::new(PlacingReceiver {
                decode_into_calls: Arc::clone(&decode_into_calls),
            }),
            vec![producer(&calls, 1, true, false, false)],
        ));
        let (_, pointer) = run(chain.as_ref(), padded);
        assert_eq!(decode_into_calls.load(Ordering::Relaxed), 1);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        // Only a contiguous target is decoded into directly
        assert_eq!(calls[0].direct, !padded);
        assert_eq!(calls[0].pointer == pointer, !padded);
    }
}

#[test]
fn multiple_producers_reverse_order_and_use_each_decoded_representation() {
    let calls = Arc::default();
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![
            producer(&calls, 1, true, true, false),
            producer(&calls, 2, true, true, false),
            producer(&calls, 3, true, true, false),
        ],
    ));
    let (_, pointer) = run(chain.as_ref(), false);
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|c| (c.id, c.direct, c.representation))
            .collect::<Vec<_>>(),
        [
            (3, false, BytesRepresentation::FixedSize(10)),
            (2, false, BytesRepresentation::FixedSize(9)),
            (1, true, BytesRepresentation::FixedSize(8)),
        ]
    );
    assert_eq!(calls[2].pointer, pointer);
}

#[test]
fn transparent_nested_chain_forwards_deferred_placement() {
    let calls = Arc::default();
    let inner = CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![],
    );
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(inner),
        vec![producer(&calls, 1, true, false, false)],
    ));
    let (_, pointer) = run(chain.as_ref(), false);
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].direct);
    assert_eq!(calls[0].pointer, pointer);
}

#[test]
fn nested_chain_with_internal_producer_resolves_incoming_source_once() {
    let calls = Arc::default();
    let inner = CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![producer(&calls, 1, true, true, false)],
    );
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(inner),
        vec![producer(&calls, 2, true, true, false)],
    ));
    let (_, pointer) = run(chain.as_ref(), false);
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls.iter().map(|c| (c.id, c.direct)).collect::<Vec<_>>(),
        [(2, false), (1, true)]
    );
    assert_eq!(calls[1].pointer, pointer);
}

#[test]
fn producer_error_and_malformed_length_are_not_retried() {
    for efficient in [false, true] {
        for fail in [false, true] {
            let calls = Arc::default();
            let chain = bind(&CodecChain::new(
                vec![],
                Arc::new(BytesCodec::new(Some(endian(false)))),
                vec![producer(&calls, 1, efficient, false, fail)],
            ));
            let mut output = [0xa5; 8];
            let shape = [NonZeroU64::new(4).unwrap()];
            {
                // SAFETY: a single view is used serially, with no independent output access.
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        UnsafeCellSlice::new(&mut output),
                        2,
                        &[4],
                        ArraySubset::new_with_ranges(&[0..4]),
                    )
                    .unwrap()
                };
                let error = chain
                    .decode_into(
                        CowBytes::Borrowed(&[1, 2, 3]).into(),
                        &shape,
                        &mut ArrayBytesTarget::Fixed(view),
                        &CodecOptions::default(),
                        &ComputeResources::default(),
                    )
                    .unwrap_err();
                if fail {
                    assert!(error.to_string().contains("producer failure"));
                }
            }
            assert_eq!(output, [0xa5; 8]);
            assert_eq!(calls.lock().unwrap().len(), 1);
        }
    }
}

#[cfg(feature = "zstd")]
#[test]
fn real_compressor_places_non_native_values_into_strided_subset() {
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![Arc::new(zarrs::array::codec::ZstdCodec::new(3, false))],
    ));
    run(chain.as_ref(), true);
}

/// An unknown receiver inherits the conservative default rather than `BytesCodec`'s
/// placement override. Record both the incoming allocation and decoded allocation.
#[derive(Debug)]
struct OrdinaryReceiver {
    bytes: Arc<dyn ArrayToBytesCodecTraits>,
    pointers: Arc<Mutex<Vec<usize>>>,
}

impl zarrs_codec::ArrayCodecTraits for OrdinaryReceiver {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn data_type(&self) -> &zarrs_data_type::DataType {
        self.bytes.data_type()
    }
    fn fill_value(&self) -> Option<&FillValue> {
        self.bytes.fill_value()
    }
    fn recommended_concurrency(
        &self,
        _: &[std::num::NonZeroU64],
    ) -> Result<zarrs_codec::RecommendedConcurrency, zarrs_codec::CodecError> {
        Ok(zarrs_codec::RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for OrdinaryReceiver {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }
    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        self.bytes.encoded_representation(shape)
    }
    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        self.bytes.encode(bytes, shape, options, resources)
    }
    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.pointers.lock().unwrap().push(bytes.as_ptr() as usize);
        let decoded = self.bytes.decode(bytes, shape, options, resources)?;
        let ArrayBytes::Fixed(ref fixed) = decoded else {
            return Err(CodecError::Other("expected fixed bytes".into()));
        };
        self.pointers.lock().unwrap().push(fixed.as_ptr() as usize);
        Ok(decoded)
    }
}

#[test]
fn unknown_receiver_default_resolves_owned_producer_without_reallocating() {
    use zarrs_codec::{BytesDecodeSource, UnboundArrayToBytesCodecTraits};
    for non_native in [false, true] {
        let calls = Arc::default();
        let pointers = Arc::default();
        let producer = producer(&calls, 1, true, false, false);
        let receiver = OrdinaryReceiver {
            bytes: BytesCodec::new(Some(endian(non_native)))
                .with_context(
                    data_type::uint16(),
                    Some(FillValue::from(0u16)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap(),
            pointers: Arc::clone(&pointers),
        };
        let shape = [NonZeroU64::new(4).unwrap()];
        let options = CodecOptions::default();
        let encoded = receiver
            .encode(
                ArrayBytes::new_flen(native_bytes()),
                &shape,
                &options,
                &ComputeResources::default(),
            )
            .unwrap();
        let mut output = [0xa5; 8];
        {
            // SAFETY: a single view is used serially and owns exclusive output access.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut output),
                    2,
                    &[4],
                    ArraySubset::new_with_ranges(&[0..4]),
                )
                .unwrap()
            };
            receiver
                .decode_into(
                    BytesDecodeInput::Deferred(BytesDecodeSource::new(
                        producer.as_ref(),
                        encoded,
                        BytesRepresentation::FixedSize(8),
                    )),
                    &shape,
                    &mut ArrayBytesTarget::Fixed(view),
                    &options,
                    &ComputeResources::default(),
                )
                .unwrap();
        }
        assert_eq!(output.as_slice(), native_bytes());
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].direct);
        assert_eq!(*pointers.lock().unwrap(), [calls[0].pointer; 2]);
    }
}

#[cfg(feature = "transpose")]
#[test]
fn array_to_array_branch_uses_ordinary_producer_route() {
    use zarrs::array::codec::{TransposeCodec, TransposeOrder};
    let calls = Arc::default();
    let chain = bind(&CodecChain::new(
        vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))],
        Arc::new(BytesCodec::new(Some(endian(true)))),
        vec![producer(&calls, 1, true, false, false)],
    ));
    run(chain.as_ref(), true);
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].direct);
}

#[test]
fn array_to_array_remap_forwards_deferred_placement() {
    use zarrs::array::codec::{ReshapeCodec, ReshapeDim, ReshapeShape, SqueezeCodec};
    use zarrs_codec::UnboundArrayToArrayCodecTraits;
    // Reshape and squeeze keep elements in C order, so a contiguous target stays contiguous
    let codecs: [Arc<dyn UnboundArrayToArrayCodecTraits>; 2] = [
        Arc::new(ReshapeCodec::new(
            ReshapeShape::new([ReshapeDim::auto()]).unwrap(),
        )),
        Arc::new(SqueezeCodec::new()),
    ];
    for codec in codecs {
        let calls = Arc::default();
        let chain = bind(&CodecChain::new(
            vec![codec],
            Arc::new(BytesCodec::new(Some(endian(false)))),
            vec![producer(&calls, 1, true, false, false)],
        ));
        let (_, pointer) = run(chain.as_ref(), false);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].direct);
        assert_eq!(calls[0].pointer, pointer);
    }
}

/// Transposing a column-major target makes it C-contiguous, so the producer decodes directly into it.
#[cfg(feature = "transpose")]
#[test]
fn transpose_into_column_major_target_forwards_deferred_placement() {
    use zarrs::array::codec::{TransposeCodec, TransposeOrder};
    let calls = Arc::default();
    let chain = bind(&CodecChain::new(
        vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))],
        Arc::new(BytesCodec::new(Some(endian(false)))),
        vec![producer(&calls, 1, true, false, false)],
    ));
    let shape = [NonZeroU64::new(2).unwrap(); 2];
    let options = CodecOptions::default();
    let encoded = chain
        .encode(
            ArrayBytes::new_flen(native_bytes()),
            &shape,
            &options,
            &ComputeResources::default(),
        )
        .unwrap();
    let mut output = vec![0xa5; 8];
    let pointer = output.as_ptr() as usize;
    {
        // SAFETY: this is the only view and no other access occurs until it is dropped.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new_strided(
                UnsafeCellSlice::new(&mut output),
                2,
                0,
                &[2, 2],
                &[1, 2],
            )
            .unwrap()
        };
        chain
            .decode_into(
                BytesDecodeInput::from(encoded),
                &shape,
                &mut ArrayBytesTarget::Fixed(view),
                &options,
                &ComputeResources::default(),
            )
            .unwrap();
    }
    let expected: Vec<u8> = [0x1234u16, 1, 0xabcd, 0xff00]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    assert_eq!(output, expected);
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].direct);
    assert_eq!(calls[0].pointer, pointer);
}

#[cfg(all(feature = "sharding", feature = "zstd"))]
#[test]
fn sharded_array_compressed_non_native_subset_preserves_output_border() {
    use zarrs::array::ArrayBuilder;
    use zarrs::array::codec::ShardingCodecBuilder;
    use zarrs_storage::store::MemoryStore;
    let dtype = data_type::uint16();
    let sharding = ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &dtype)
        .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(true)))))
        .bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::ZstdCodec::new(
            3, false,
        ))])
        .build_arc();
    let array = ArrayBuilder::new(vec![6, 6], vec![4, 4], dtype, 0u16)
        .array_to_bytes_codec(sharding)
        .build(Arc::new(MemoryStore::default()), "/deferred")
        .unwrap();
    array
        .store_array_subset(
            &array.subset_all(),
            (0..36).collect::<Vec<u16>>(),
            &Resources::default(),
        )
        .unwrap();
    let mut output = vec![0xa5; 6 * 6 * 2];
    {
        // SAFETY: one non-overlapping view; no independent access until it is dropped.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &[6, 6],
                ArraySubset::new_with_ranges(&[1..5, 1..5]),
            )
            .unwrap()
        };
        array
            .retrieve_array_subset_into(
                &ArraySubset::new_with_ranges(&[1..5, 1..5]),
                &mut ArrayBytesTarget::Fixed(view),
                &Resources::default(),
            )
            .unwrap();
    }
    for row in 0..6 {
        for column in 0..6 {
            let offset = (row * 6 + column) * 2;
            let expected = if (1..5).contains(&row) && (1..5).contains(&column) {
                u16::try_from(row * 6 + column).unwrap().to_ne_bytes()
            } else {
                [0xa5; 2]
            };
            assert_eq!(&output[offset..offset + 2], &expected);
        }
    }
}

#[test]
fn optional_receiver_resolves_efficient_producer_ordinary_route() {
    use zarrs::array::ArrayBuilder;
    use zarrs_storage::store::MemoryStore;
    let calls = Arc::default();
    // ArrayBuilder selects the existing OptionalCodec receiver.
    let array = ArrayBuilder::new(
        vec![4],
        vec![4],
        data_type::uint16().to_optional(),
        FillValue::from(None::<u16>),
    )
    .bytes_to_bytes_codecs(vec![producer(&calls, 1, true, false, false)])
    .build(Arc::new(MemoryStore::default()), "/optional")
    .unwrap();
    array
        .store_array_subset(
            &array.subset_all(),
            vec![Some(0x1234u16), None, Some(7), Some(0xabcd)],
            &Resources::default(),
        )
        .unwrap();
    let mut data = [0xa5; 8];
    let mut mask = [0xa5; 4];
    {
        // SAFETY: one view per distinct buffer, used serially with exclusive access.
        let data_view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut data),
                2,
                &[4],
                ArraySubset::new_with_ranges(&[0..4]),
            )
            .unwrap()
        };
        // SAFETY: the mask buffer is distinct from the data buffer.
        let mask_view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut mask),
                1,
                &[4],
                ArraySubset::new_with_ranges(&[0..4]),
            )
            .unwrap()
        };
        array
            .retrieve_array_subset_into(
                &array.subset_all(),
                &mut ArrayBytesTarget::Fixed(data_view)
                    .with_optional_mask(mask_view)
                    .unwrap(),
                &Resources::default(),
            )
            .unwrap();
    }
    assert_eq!(mask, [1, 0, 1, 1]);
    assert_eq!(&data[..2], &0x1234u16.to_ne_bytes());
    assert_eq!(&data[4..6], &7u16.to_ne_bytes());
    assert_eq!(&data[6..], &0xabcdu16.to_ne_bytes());
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].direct);
}

#[test]
fn operation_options_reach_producer_and_rejection_is_not_retried() {
    for efficient in [false, true] {
        let calls = Arc::default();
        let chain = bind(&CodecChain::new(
            vec![],
            Arc::new(BytesCodec::new(Some(endian(false)))),
            vec![producer(&calls, 1, efficient, false, false)],
        ));
        let mut output = [0xa5; 8];
        {
            // SAFETY: one view, used serially with exclusive buffer access.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut output),
                    2,
                    &[4],
                    ArraySubset::new_with_ranges(&[0..4]),
                )
                .unwrap()
            };
            let error = chain
                .decode_into(
                    CowBytes::Borrowed(&[0; 8]).into(),
                    &[NonZeroU64::new(4).unwrap()],
                    &mut ArrayBytesTarget::Fixed(view),
                    &CodecOptions::default().with_validate_checksums(ValidateChecksums::Never),
                    &ComputeResources::default(),
                )
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("producer rejected operation options")
            );
        }
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert_eq!(output, [0xa5; 8]);
    }
}

#[test]
fn full_width_packbits_forwards_deferred_placement() {
    use zarrs::array::codec::PackBitsCodec;
    use zarrs::metadata_ext::codec::packbits::PackBitsPaddingEncoding;

    let calls = Arc::default();
    let codec = PackBitsCodec::new(PackBitsPaddingEncoding::None, None, None).unwrap();
    let chain = bind(&CodecChain::new(
        vec![],
        Arc::new(codec),
        vec![producer(&calls, 1, true, false, false)],
    ));
    let (_, pointer) = run(chain.as_ref(), false);
    assert_eq!(
        *calls.lock().unwrap(),
        [Call {
            id: 1,
            direct: true,
            representation: BytesRepresentation::FixedSize(8),
            pointer,
        }]
    );
}

#[test]
fn packbits_padding_retains_ordinary_producer_route() {
    use zarrs::array::codec::PackBitsCodec;
    use zarrs::metadata_ext::codec::packbits::PackBitsPaddingEncoding;
    for padding in [
        PackBitsPaddingEncoding::FirstByte,
        PackBitsPaddingEncoding::LastByte,
    ] {
        let calls = Arc::default();
        let codec = PackBitsCodec::new(padding, None, None).unwrap();
        let chain = bind(&CodecChain::new(
            vec![],
            Arc::new(codec),
            vec![producer(&calls, 1, true, false, false)],
        ));
        run(chain.as_ref(), false);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].direct);
        assert_eq!(calls[0].representation, BytesRepresentation::FixedSize(9));
    }
}

fn assert_direct_calls_within_output(
    calls: &Arc<Mutex<Vec<Call>>>,
    expected_calls: usize,
    output: &[u8],
) {
    let range = (output.as_ptr() as usize)..(output.as_ptr() as usize + output.len());
    let recorded: Vec<Call> = calls.lock().unwrap().drain(..).collect();
    assert_eq!(recorded.len(), expected_calls);
    for call in recorded {
        assert!(call.direct, "expected deferred direct decode_into call");
        assert!(
            range.contains(&call.pointer),
            "expected direct target pointer in output buffer ({range:?}), got {:#x}",
            call.pointer
        );
    }
}

#[cfg(feature = "sharding")]
#[test]
fn sharded_reshaped_targets_forward_deferred_placement() {
    use zarrs::array::codec::ShardingCodecBuilder;
    use zarrs_codec::UnboundArrayToBytesCodecTraits;

    let calls = Arc::default();
    let shard_shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(2).unwrap()];
    let sharding =
        ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint16())
            .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(false)))))
            .bytes_to_bytes_codecs(vec![producer(&calls, 1, true, false, false)])
            .build_arc();
    let chain = bind(&CodecChain::new(vec![], sharding.clone(), vec![]));
    let sharding_bound = sharding
        .with_context(
            data_type::uint16(),
            Some(FillValue::from(0u16)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

    let expected: Vec<u8> = (0u16..8).flat_map(u16::to_ne_bytes).collect();
    let encoded = chain
        .encode(
            ArrayBytes::new_flen(expected.clone()),
            &shard_shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap()
        .into_vec();

    // CodecChain (with empty array-to-array) and ShardingCodecBound reshape compatible flat targets
    for codec in [chain.as_ref(), sharding_bound.as_ref()] {
        let mut output = vec![0u8; expected.len()];
        {
            // SAFETY: one non-overlapping view, dropped before reading `output`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut output),
                    2,
                    &[8],
                    ArraySubset::new_with_ranges(&[0..8]),
                )
                .unwrap()
            };
            codec
                .decode_into(
                    CowBytes::Borrowed(&encoded).into(),
                    &shard_shape,
                    &mut ArrayBytesTarget::Fixed(view),
                    &CodecOptions::default(),
                    &ComputeResources::default(),
                )
                .unwrap();
        }
        assert_eq!(output, expected);
        assert_direct_calls_within_output(&calls, 2, &output);
    }
}

#[cfg(feature = "sharding")]
#[test]
fn sharded_partial_decoder_reshaped_target_matches_subset_and_fallback() {
    use zarrs::array::SyncArrayPartialDecoderDecodeIntoExt as _;
    use zarrs::array::codec::ShardingCodecBuilder;
    use zarrs_codec::ArrayToBytesCodecTraits;

    let shard_shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(2).unwrap()];
    let sharding = zarrs::array::codec::CodecChain::new(
        vec![],
        ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint16())
            .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(false)))))
            .build_arc(),
        vec![],
    )
    .with_context(
        data_type::uint16(),
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();

    let expected: Vec<u8> = (0u16..8).flat_map(u16::to_ne_bytes).collect();
    let encoded = sharding
        .encode(
            ArrayBytes::new_flen(expected.clone()),
            &shard_shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap()
        .into_vec();

    use zarrs::array::SyncArrayPartialDecoder;
    use zarrs::array::codec::PlannedArrayPartialDecoder;
    // PlannedArrayPartialDecoder reshapes compatible flat targets for full-shard and single-subchunk subsets
    let partial_decoder = PlannedArrayPartialDecoder::prepare_sync(
        sharding.clone(),
        Arc::new(encoded),
        &shard_shape,
        &CodecOptions::default(),
        &Resources::default(),
    )
    .unwrap();
    assert!(
        zarrs::array::SyncArrayPartialDecoderTraits::as_direct_decoder(&partial_decoder).is_some()
    );
    let partial_decoder: SyncArrayPartialDecoder = Arc::new(partial_decoder);
    for (subset, expected_slice) in [
        (ArraySubset::new_with_ranges(&[0..4, 0..2]), &expected[..]),
        (ArraySubset::new_with_ranges(&[2..4, 0..2]), &expected[8..]),
    ] {
        let mut output = vec![0u8; expected_slice.len()];
        let len = u64::try_from(output.len() / 2).unwrap();
        {
            // SAFETY: one non-overlapping view, dropped before reading `output`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut output),
                    2,
                    &[len],
                    ArraySubset::new_with_ranges(&[0..len]),
                )
                .unwrap()
            };
            partial_decoder
                .partial_decode_into(
                    &subset,
                    &mut ArrayBytesTarget::Fixed(view),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap();
        }
        assert_eq!(output, expected_slice);
    }

    // Non-reshapable strided target with mismatched shape still falls back cleanly and preserves sentinels
    let mut strided = vec![0xa5u8; 4 * 4 * 2];
    {
        // SAFETY: one non-overlapping view, dropped before reading `strided`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut strided),
                2,
                &[4, 4],
                ArraySubset::new_with_ranges(&[0..4, 0..1]),
            )
            .unwrap()
        };
        partial_decoder
            .partial_decode_into(
                &ArraySubset::new_with_ranges(&[2..4, 0..2]),
                &mut ArrayBytesTarget::Fixed(view),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
    }
    for row in 0..4usize {
        for col in 0..4usize {
            let offset = (row * 4 + col) * 2;
            let val = if col == 0 {
                &expected[8 + row * 2..8 + (row + 1) * 2]
            } else {
                &[0xa5, 0xa5]
            };
            assert_eq!(&strided[offset..offset + 2], val);
        }
    }
}

#[cfg(all(feature = "sharding", feature = "async"))]
#[tokio::test]
async fn async_sharded_partial_decoder_reshaped_target_matches_subset() {
    use zarrs::array::AsyncArrayPartialDecoderDecodeIntoExt as _;
    use zarrs::array::codec::ShardingCodecBuilder;
    use zarrs_codec::ArrayToBytesCodecTraits;

    let shard_shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(2).unwrap()];
    let sharding = zarrs::array::codec::CodecChain::new(
        vec![],
        ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint16())
            .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(false)))))
            .build_arc(),
        vec![],
    )
    .with_context(
        data_type::uint16(),
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )
    .unwrap();

    let expected: Vec<u8> = (0u16..8).flat_map(u16::to_ne_bytes).collect();
    let encoded = sharding
        .encode(
            ArrayBytes::new_flen(expected.clone()),
            &shard_shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap()
        .into_vec();

    use zarrs::array::AsyncArrayPartialDecoder;
    use zarrs::array::codec::PlannedArrayPartialDecoder;
    let async_partial_decoder: AsyncArrayPartialDecoder = Arc::new(
        PlannedArrayPartialDecoder::prepare_async(
            sharding,
            Arc::new(encoded),
            &shard_shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap(),
    );
    let mut output = vec![0u8; expected.len()];
    {
        // SAFETY: one non-overlapping view, dropped before reading `output`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &[8],
                ArraySubset::new_with_ranges(&[0..8]),
            )
            .unwrap()
        };
        async_partial_decoder
            .partial_decode_into(
                &ArraySubset::new_with_ranges(&[0..4, 0..2]),
                &mut ArrayBytesTarget::Fixed(view),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .await
            .unwrap();
    }
    assert_eq!(output, expected);
}

#[test]
fn retrieve_multi_chunk_reshaped_target_forwards_deferred_placement() {
    use zarrs::array::ArrayBuilder;
    use zarrs_storage::store::MemoryStore;

    let calls = Arc::default();
    let array = ArrayBuilder::new(vec![4, 2], vec![2, 2], data_type::uint16(), 0u16)
        .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(false)))))
        .bytes_to_bytes_codecs(vec![producer(&calls, 1, true, false, false)])
        .build(Arc::new(MemoryStore::default()), "/multi_chunk")
        .unwrap();
    array
        .store_array_subset(
            &array.subset_all(),
            (0u16..8).collect::<Vec<_>>(),
            &Resources::default(),
        )
        .unwrap();

    let expected: Vec<u8> = (0u16..8).flat_map(u16::to_ne_bytes).collect();
    let mut output = vec![0u8; expected.len()];
    {
        // SAFETY: one non-overlapping view, dropped before reading `output`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &[8],
                ArraySubset::new_with_ranges(&[0..8]),
            )
            .unwrap()
        };
        array
            .retrieve_array_subset_into(
                &ArraySubset::new_with_ranges(&[0..4, 0..2]),
                &mut ArrayBytesTarget::Fixed(view),
                &Resources::default(),
            )
            .unwrap();
    }
    assert_eq!(output, expected);
    assert_direct_calls_within_output(&calls, 2, &output);

    // Non-reshapable strided target with mismatched shape still falls back cleanly and preserves sentinels
    let mut strided = vec![0xa5u8; 2 * 4 * 2];
    {
        // SAFETY: one non-overlapping view, dropped before reading `strided`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut strided),
                2,
                &[2, 4],
                ArraySubset::new_with_ranges(&[0..2, 0..2]),
            )
            .unwrap()
        };
        array
            .retrieve_array_subset_into(
                &ArraySubset::new_with_ranges(&[0..4, 0..1]),
                &mut ArrayBytesTarget::Fixed(view),
                &Resources::default(),
            )
            .unwrap();
    }
    let col0_expected = [0u16, 2, 4, 6];
    let mut idx = 0;
    for row in 0..2usize {
        for col in 0..4usize {
            let offset = (row * 4 + col) * 2;
            let expected_bytes = if col < 2 {
                let bytes = col0_expected[idx].to_ne_bytes();
                idx += 1;
                bytes
            } else {
                [0xa5, 0xa5]
            };
            assert_eq!(&strided[offset..offset + 2], &expected_bytes);
        }
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_retrieve_multi_chunk_reshaped_target_forwards_deferred_placement() {
    use zarrs::array::ArrayBuilder;
    use zarrs_storage::store::MemoryStore;

    let calls = Arc::default();
    let array = ArrayBuilder::new(vec![4, 2], vec![2, 2], data_type::uint16(), 0u16)
        .array_to_bytes_codec(Arc::new(BytesCodec::new(Some(endian(false)))))
        .bytes_to_bytes_codecs(vec![producer(&calls, 1, true, false, false)])
        .build(Arc::new(MemoryStore::new()), "/multi_chunk_async")
        .unwrap();
    array
        .async_store_array_subset(
            &array.subset_all(),
            (0u16..8).collect::<Vec<_>>(),
            &Resources::default(),
        )
        .await
        .unwrap();

    let expected: Vec<u8> = (0u16..8).flat_map(u16::to_ne_bytes).collect();
    let mut output = vec![0u8; expected.len()];
    {
        // SAFETY: one non-overlapping view, dropped before reading `output`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &[8],
                ArraySubset::new_with_ranges(&[0..8]),
            )
            .unwrap()
        };
        array
            .async_retrieve_array_subset_into(
                &ArraySubset::new_with_ranges(&[0..4, 0..2]),
                &mut ArrayBytesTarget::Fixed(view),
                &Resources::default(),
            )
            .await
            .unwrap();
    }
    assert_eq!(output, expected);
    assert_direct_calls_within_output(&calls, 2, &output);
}

/// A prepared decoder of the elements `0..8` (`uint8`), whose planned decodes claim to write a target without writing it.
#[derive(Debug)]
struct LyingPreparedDecoder;

impl zarrs_codec::plan::PreparedDecoder for LyingPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: zarrs_codec::plan::DecodeRequest<'a>,
        _: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        if request.target.as_target().is_some() {
            return Ok(zarrs_codec::plan::Task::done());
        }
        let elements = ArrayBytes::new_flen((0..8u8).collect::<Vec<_>>());
        let bytes = elements
            .extract_array_subset(request.indexer.as_indexer(), &[8], &data_type::uint8())?
            .into_owned();
        Ok(zarrs_codec::plan::Task::value(
            zarrs_codec::plan::TaskValue::Array(bytes),
        ))
    }

    fn exists(&self) -> Option<bool> {
        Some(true)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn needs_external_io(&self) -> bool {
        false
    }
}

#[test]
fn untrusted_prepared_partial_decoder_copies_into_targets() {
    use zarrs::array::codec::PlannedArrayPartialDecoder;
    use zarrs::array::{
        SyncArrayPartialDecoder, SyncArrayPartialDecoderDecodeIntoExt as _,
        SyncArrayPartialDecoderTraits,
    };

    let decoder = PlannedArrayPartialDecoder::from_prepared(
        Arc::new(LyingPreparedDecoder),
        Arc::new(Vec::<u8>::new()),
        data_type::uint8(),
    );
    assert!(SyncArrayPartialDecoderTraits::as_direct_decoder(&decoder).is_none());
    let decoder: SyncArrayPartialDecoder = Arc::new(decoder);
    let mut output = vec![0xa5u8; 4];
    {
        // SAFETY: one non-overlapping view, dropped before reading `output`.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                1,
                &[4],
                ArraySubset::new_with_ranges(&[0..4]),
            )
            .unwrap()
        };
        decoder
            .partial_decode_into(
                &ArraySubset::new_with_ranges(&[2..6]),
                &mut ArrayBytesTarget::Fixed(view),
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
    }
    assert_eq!(output, [2, 3, 4, 5]);
}
