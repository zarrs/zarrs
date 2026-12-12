#![allow(missing_docs, clippy::cast_precision_loss)]
use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs::array::codec::{BytesCodec, CodecChain};
use zarrs::array::{
    ArrayBuilder, ArrayCreateError, ArraySubset, ArraySubsetTraits, ChunkShape, ChunkShapeTraits,
    DataType, FillValue, data_type,
};
use zarrs_codec::{
    ArrayBytes, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation,
    BytesToBytesCodecTraits, CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions,
    CodecSpecificOptions, CodecTraits, ComputeResources, CowBytes, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, Resources, SyncBytesPartialDecoderTraits,
};
use zarrs_metadata::Configuration;
use zarrs_metadata::v3::MetadataV3;
use zarrs_storage::store::MemoryStore;
#[cfg(feature = "transpose")]
const JSON_TRANSPOSE1: &str = r#"{
"name": "transpose",
"configuration": {
  "order": [0, 2, 1]
}
}"#;

#[cfg(feature = "transpose")]
const JSON_TRANSPOSE2: &str = r#"{
"name": "transpose",
"configuration": {
    "order": [2, 0, 1]
}
}"#;

#[cfg(feature = "blosc")]
const JSON_BLOSC: &str = r#"{
"name": "blosc",
"configuration": {
    "cname": "lz4",
    "clevel": 5,
    "shuffle": "shuffle",
    "typesize": 2,
    "blocksize": 0
}
}"#;

#[cfg(feature = "gzip")]
const JSON_GZIP: &str = r#"{
"name": "gzip",
"configuration": {
    "level": 1
}
}"#;

#[cfg(feature = "zstd")]
const JSON_ZSTD: &str = r#"{
"name": "zstd",
"configuration": {
    "level": 1,
    "checksum": false
}
}"#;

#[cfg(feature = "bz2")]
const JSON_BZ2: &str = r#"{
"name": "numcodecs.bz2",
"configuration": {
    "level": 5
}
}"#;

const JSON_BYTES: &str = r#"{
"name": "bytes",
"configuration": {
    "endian": "big"
}
}"#;

#[derive(Debug)]
struct RepresentationCheckingBytesCodec {
    expected_decoded_representation: BytesRepresentation,
    configuration: Option<Configuration>,
}

impl zarrs_plugin::ExtensionName for RepresentationCheckingBytesCodec {
    fn name(&self, _version: zarrs_plugin::ZarrVersion) -> Option<std::borrow::Cow<'static, str>> {
        None
    }
}

impl CodecTraits for RepresentationCheckingBytesCodec {
    fn configuration(
        &self,
        _version: zarrs_plugin::ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(self.configuration.clone())
    }

    fn partial_decoder_capability(&self, _options: &CodecOptions) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

#[test]
fn codec_metadata_reports_unnamed_codec_in_flat_and_nested_chains() {
    let store = Arc::new(MemoryStore::new());
    let mut builder = ArrayBuilder::new([4], [2], data_type::uint8(), 0u8);
    builder.bytes_to_bytes_codecs(vec![Arc::new(RepresentationCheckingBytesCodec {
        expected_decoded_representation: BytesRepresentation::FixedSize(2),
        configuration: None,
    })]);
    assert_eq!(builder.build_metadata().unwrap().codecs.len(), 1);

    builder.bytes_to_bytes_codecs(vec![Arc::new(RepresentationCheckingBytesCodec {
        expected_decoded_representation: BytesRepresentation::FixedSize(2),
        configuration: Some(Configuration::default()),
    })]);
    let assert_codec_error = |err| {
        assert!(matches!(
            err,
            ArrayCreateError::CodecsCreateError(CodecCreateError::Other(ref message))
                if message.contains("no Zarr V3 name")
        ));
    };
    for subchunk_shape in [None, Some(vec![1])] {
        builder.subchunk_shape(subchunk_shape);
        assert_codec_error(builder.build_metadata().unwrap_err());
        assert_codec_error(builder.build(store.clone(), "/array").unwrap_err());
    }
}

impl BytesToBytesCodecTraits for RepresentationCheckingBytesCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self
    }

    fn recommended_concurrency(
        &self,
        _decoded_representation: &BytesRepresentation,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    fn encoded_representation(
        &self,
        decoded_representation: &BytesRepresentation,
    ) -> BytesRepresentation {
        match decoded_representation {
            BytesRepresentation::FixedSize(size) => BytesRepresentation::FixedSize(size + 1),
            BytesRepresentation::BoundedSize(size) => BytesRepresentation::BoundedSize(size + 1),
            BytesRepresentation::UnboundedSize => BytesRepresentation::UnboundedSize,
        }
    }

    fn encode<'a>(
        &self,
        decoded_value: CowBytes<'a>,
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let mut encoded = decoded_value.into_vec();
        encoded.push(0);
        Ok(CowBytes::from(encoded))
    }

    fn decode<'a>(
        &self,
        encoded_value: CowBytes<'a>,
        _decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        Ok(CowBytes::from(
            encoded_value[..encoded_value.len() - 1].to_vec(),
        ))
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn SyncBytesPartialDecoderTraits>,
        decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Arc<dyn SyncBytesPartialDecoderTraits>, CodecError> {
        if decoded_representation != &self.expected_decoded_representation {
            return Err(CodecError::Other(format!(
                "wrong decoded representation: expected {:?}, got {:?}",
                self.expected_decoded_representation, decoded_representation
            )));
        }
        Ok(input_handle)
    }
}

#[cfg(feature = "crc32c")]
const JSON_CRC32C: &str = r#"{
"name": "crc32c"
}"#;

#[cfg(feature = "pcodec")]
const JSON_PCODEC: &str = r#"{
"name": "numcodecs.pcodec"
}"#;

#[cfg(feature = "gdeflate")]
const JSON_GDEFLATE: &str = r#"{
"name": "zarrs.gdeflate",
"configuration": {
    "level": 5
}
}"#;

fn codec_chain_round_trip_impl(
    shape: &[NonZeroU64],
    data_type: &DataType,
    fill_value: &FillValue,
    elements: Vec<f32>,
    json_array_to_bytes: &str,
    decoded_region: &dyn ArraySubsetTraits,
    decoded_partial_chunk_true: &[f32],
) {
    let bytes: ArrayBytes = zarrs::array::transmute_to_bytes_vec(elements).into();

    let codec_configurations: Vec<MetadataV3> = vec![
        #[cfg(feature = "transpose")]
        serde_json::from_str(JSON_TRANSPOSE1).unwrap(),
        #[cfg(feature = "transpose")]
        serde_json::from_str(JSON_TRANSPOSE2).unwrap(),
        serde_json::from_str(json_array_to_bytes).unwrap(),
        #[cfg(feature = "blosc")]
        serde_json::from_str(JSON_BLOSC).unwrap(),
        #[cfg(feature = "gzip")]
        serde_json::from_str(JSON_GZIP).unwrap(),
        #[cfg(feature = "zstd")]
        serde_json::from_str(JSON_ZSTD).unwrap(),
        #[cfg(feature = "bz2")]
        serde_json::from_str(JSON_BZ2).unwrap(),
        #[cfg(feature = "gdeflate")]
        serde_json::from_str(JSON_GDEFLATE).unwrap(),
        #[cfg(feature = "crc32c")]
        serde_json::from_str(JSON_CRC32C).unwrap(),
    ];
    println!("{codec_configurations:?}");
    let not_just_bytes = codec_configurations.len() > 1;
    let codec = CodecChain::from_metadata(&codec_configurations)
        .unwrap()
        .with_context(
            data_type.clone(),
            Some(fill_value.clone()),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

    let encoded = codec
        .encode(
            bytes.clone(),
            shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap();
    let decoded = codec
        .decode(
            encoded.clone(),
            shape,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap();
    if not_just_bytes {
        assert_ne!(encoded, decoded.clone().into_fixed().unwrap());
    }
    assert_eq!(bytes, decoded);

    // let encoded = codec
    //     .par_encode(bytes.clone(), &chunk_representation)
    //     .unwrap();
    // let decoded = codec
    //     .par_decode(encoded.clone(), &chunk_representation)
    //     .unwrap();
    // if not_just_bytes {
    //     assert_ne!(encoded, decoded);
    // }
    // assert_eq!(bytes, decoded);

    let input_handle = Arc::new(encoded);
    let partial_decoder = codec
        .clone()
        .partial_decoder(
            input_handle.clone(),
            shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
    assert_eq!(partial_decoder.size_held(), decoded.size()); // codec chain caches with most decompression codecs
    let decoded_partial_chunk = partial_decoder
        .partial_decode(
            decoded_region,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();

    let decoded_partial_chunk: Vec<f32> = decoded_partial_chunk
        .into_fixed()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    println!("decoded_partial_chunk {decoded_partial_chunk:?}");
    assert_eq!(decoded_partial_chunk_true, decoded_partial_chunk);

    // println!("{} {}", encoded_chunk.len(), decoded_chunk.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn codec_chain_round_trip_bytes() {
    let chunk_shape = ChunkShape::from(vec![
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
    ]);
    let elements: Vec<f32> = (0..chunk_shape.num_elements_usize())
        .map(|i| i as f32)
        .collect();
    let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
    let decoded_partial_chunk_true = vec![2.0, 6.0];
    codec_chain_round_trip_impl(
        &chunk_shape,
        &data_type::float32(),
        &FillValue::from(0f32),
        elements,
        JSON_BYTES,
        &decoded_region,
        &decoded_partial_chunk_true,
    );
}

#[test]
fn codec_chain_partial_decoder_uses_decoded_byte_representation_at_cache_boundary() {
    let shape = ChunkShape::from(vec![NonZeroU64::new(4).unwrap()]);
    let data_type = data_type::uint16();
    let fill_value = FillValue::from(0u16);
    let expected_decoded_representation = BytesRepresentation::FixedSize(8);
    let codec = CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(zarrs::array::Endianness::native()))),
        vec![Arc::new(RepresentationCheckingBytesCodec {
            expected_decoded_representation,
            configuration: None,
        })],
    )
    .with_context(
        data_type,
        Some(fill_value),
        &CodecSpecificOptions::default(),
    )
    .unwrap();

    let encoded_input: Arc<dyn SyncBytesPartialDecoderTraits> =
        Arc::new(CowBytes::from(vec![0; 9]));
    codec
        .partial_decoder(
            encoded_input,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
}

/// Missing input cannot be decoded or partially encoded if the fill value is undefined.
#[test]
fn codec_chain_undefined_fill_value_missing_input() {
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StoreKey, SyncListableStorageTraits};

    let shape = vec![NonZeroU64::new(4).unwrap()];
    let options = CodecOptions::default();
    let codec_chain =
        |json: &str| CodecChain::from_metadata(&[serde_json::from_str(json).unwrap()]).unwrap();
    #[allow(unused_mut)]
    let mut cases = vec![
        (
            "bytes",
            data_type::uint16(),
            codec_chain(r#"{"name": "bytes", "configuration": {"endian": "little"}}"#),
        ),
        (
            "vlen",
            data_type::string(),
            CodecChain::new(
                vec![],
                Arc::new(zarrs::array::codec::array_to_bytes::vlen::VlenCodec::default()),
                vec![],
            ),
        ),
        (
            "vlen-utf8",
            data_type::string(),
            codec_chain(r#"{"name": "vlen-utf8"}"#),
        ),
    ];
    #[cfg(feature = "pcodec")]
    cases.push(("pcodec", data_type::float32(), codec_chain(JSON_PCODEC)));
    for (name, data_type, codec) in cases {
        let codec = codec
            .with_context(data_type.clone(), None, &CodecSpecificOptions::default())
            .unwrap();
        assert!(codec.fill_value().is_none());
        let store = Arc::new(MemoryStore::new());
        let input = Arc::new((store.clone(), StoreKey::new("c").unwrap()));

        // The error is returned when creating the partial decoder if it caches the decoded chunk
        let subset = ArraySubset::new_with_ranges(&[1..3]);
        let decoded = codec
            .clone()
            .partial_decoder(input.clone(), &shape, &options, &Resources::default())
            .and_then(|decoder| {
                decoder
                    .partial_decode(&subset, &options, &Resources::default())
                    .map(|_| ())
            });
        assert!(
            matches!(decoded, Err(CodecError::UndefinedFillValue)),
            "{name}"
        );

        let bytes = ArrayBytes::new_fill_value(
            &data_type,
            2,
            &FillValue::new(vec![
                0;
                data_type.as_fixed().map_or(
                    0,
                    zarrs_data_type::FixedDataTypeTraits::size
                )
            ]),
        )
        .unwrap();
        let encoded = codec
            .clone()
            .partial_encoder(input, &shape, &options, &Resources::default())
            .and_then(|encoder| {
                encoder.partial_encode(&subset, &bytes, &options, &Resources::default())
            });
        assert!(
            matches!(encoded, Err(CodecError::UndefinedFillValue)),
            "{name}"
        );
        assert_eq!(store.list().unwrap(), Vec::<StoreKey>::new());
    }
}

#[cfg(feature = "pcodec")]
#[test]
#[cfg_attr(miri, ignore)]
fn codec_chain_round_trip_pcodec() {
    let chunk_shape = ChunkShape::from(vec![
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
    ]);
    let elements: Vec<f32> = (0..chunk_shape.num_elements_usize())
        .map(|i| i as f32)
        .collect();
    let decoded_region = ArraySubset::new_with_ranges(&[0..2, 1..2, 0..1]);
    let decoded_partial_chunk_true = vec![2.0, 6.0];
    codec_chain_round_trip_impl(
        &chunk_shape,
        &data_type::float32(),
        &FillValue::from(0f32),
        elements,
        JSON_PCODEC,
        &decoded_region,
        &decoded_partial_chunk_true,
    );
}

#[test]
fn codec_chain_encode_overflowing_shape_returns_error() {
    let codec = CodecChain::new(vec![], Arc::new(BytesCodec::default()), vec![])
        .with_context(
            data_type::uint8(),
            Some(FillValue::from(0u8)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let shape = [
        NonZeroU64::new(1 << 32).unwrap(),
        NonZeroU64::new(1 << 32).unwrap(),
    ];
    let err = codec.encode(
        ArrayBytes::new_flen(vec![]),
        &shape,
        &CodecOptions::default(),
        &ComputeResources::default(),
    );
    assert!(matches!(err, Err(CodecError::Other(_))));
}

#[cfg(feature = "gzip")]
#[test]
fn planned_decode_materializes_outer_bytes_codec() {
    use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
    let chain = CodecChain::new(
        vec![],
        Arc::new(BytesCodec::default()),
        vec![Arc::new(zarrs::array::codec::GzipCodec::new(1).unwrap())],
    )
    .with_context(
        data_type::uint8(),
        Some(FillValue::new(vec![0])),
        &Default::default(),
    )
    .unwrap();
    let options = CodecOptions::default();
    let resources = Resources::default();
    let shape = [NonZeroU64::new(4).unwrap()];
    let bytes = chain
        .encode(
            ArrayBytes::new_flen(vec![2, 4, 6, 8]),
            &shape,
            &options,
            resources.compute(),
        )
        .unwrap();
    let task = chain
        .plan_decode(
            ByteSource::external(),
            &shape,
            DecodeRequest {
                indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[1..3])),
                target: TaskTarget::Value,
            },
            &options,
        )
        .unwrap();
    let TaskValue::Array(decoded) =
        zarrs::array::codec::driver::drive(task, &bytes.into_vec(), &options, &resources).unwrap()
    else {
        panic!("expected a decoded array")
    };
    assert_eq!(decoded.into_fixed().unwrap().as_ref(), &[4, 6]);
}
