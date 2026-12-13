//! Local subchunk grid tests.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serial_test::serial;
use zarrs::array::chunk_grid::RegularChunkGrid;
use zarrs::array::codec::{TransposeCodec, TransposeOrder};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayToBytesCodecTraits, BytesRepresentation, ChunkGrid,
    ChunkShape, ChunkShapeTraits, Codec, CodecChain, CodecChainBound, CodecCreateError, CodecError,
    CodecMetadataOptions, CodecOptions, CodecTraits, ComputeResources, CowBytes, DataType,
    FillValue, RecommendedConcurrency, Resources, UnboundArrayToBytesCodecTraits, data_type,
};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::store::MemoryStore;
use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, Outcome, PrepareDecode, PreparedDecoder, Reads, Task, TaskValue,
    place_decoded,
};
use zarrs_codec::{
    ArrayCodecTraits, ArrayToArrayCodecTraits, ArrayToBytesCodecSubchunkingTraits,
    ChunkGridDecoded, ChunkGridDecodedRef, ChunkGridEncoded, ChunkGridEncodedRef,
    CodecSpecificOptions, UnboundArrayToArrayCodecTraits, register_codec_v3, unregister_codec_v3,
};
use zarrs_plugin::{ExtensionName, RuntimePlugin, ZarrVersion};

#[derive(Clone, Debug)]
struct DynamicLocalSubchunkCodec;

#[derive(Debug)]
struct DynamicLocalSubchunkCodecBound {
    data_type: DataType,
    fill_value: Option<FillValue>,
}

#[derive(Debug)]
struct DynamicLocalSubchunkPrepared {
    data_type: DataType,
    local_grid: Option<ChunkGrid>,
}

static NEXT_SHAPE: AtomicU64 = AtomicU64::new(0);

zarrs_plugin::impl_extension_aliases!(
    DynamicLocalSubchunkCodec,
    v3: "zarrs.test.dynamic_local_subchunk"
);

fn next_subchunk_shape(shape: &[NonZeroU64]) -> ChunkShape {
    let seed = NEXT_SHAPE.fetch_add(1, Ordering::Relaxed) + 1;
    shape
        .iter()
        .enumerate()
        .map(|(dim, size)| {
            let size = size.get();
            let value = 1 + ((seed + dim as u64 * 3) % size);
            NonZeroU64::new(value).unwrap()
        })
        .collect()
}

fn header_len(dimensionality: usize) -> u64 {
    (dimensionality * size_of::<u64>()) as u64
}

fn encode_shape_header(shape: &[NonZeroU64]) -> Vec<u8> {
    shape
        .iter()
        .flat_map(|dim| dim.get().to_le_bytes())
        .collect()
}

fn decode_shape_header(bytes: &[u8], dimensionality: usize) -> Result<ChunkShape, CodecError> {
    if bytes.len() != dimensionality * size_of::<u64>() {
        return Err(CodecError::Other(
            "dynamic local subchunk header has invalid length".to_string(),
        ));
    }
    bytes
        .as_chunks::<{ size_of::<u64>() }>()
        .0
        .iter()
        .map(|chunk| {
            let value = u64::from_le_bytes(*chunk);
            NonZeroU64::new(value).ok_or_else(|| {
                CodecError::Other("dynamic local subchunk shape contains zero".to_string())
            })
        })
        .collect()
}

fn zero_bytes(data_type: &DataType, num_elements: u64) -> Result<ArrayBytes<'static>, CodecError> {
    let DataType::Fixed(fixed) = data_type else {
        return Err(CodecError::UnsupportedDataType(
            data_type.clone(),
            "dynamic local subchunk test codec only supports fixed-size data types".to_string(),
        ));
    };
    Ok(ArrayBytes::new_flen(vec![
        0;
        usize::try_from(num_elements)
            .unwrap()
            * fixed.size()
    ]))
}

impl CodecTraits for DynamicLocalSubchunkCodec {
    fn partial_decoder_capability(
        &self,
        _options: &CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: false,
        }
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(Some(Configuration::default()))
    }
}

impl zarrs_codec::CodecTraitsV3 for DynamicLocalSubchunkCodec {
    fn create(_metadata: &MetadataV3) -> Result<Codec, CodecCreateError> {
        Ok(Codec::ArrayToBytes(Arc::new(Self)))
    }
}

impl UnboundArrayToBytesCodecTraits for DynamicLocalSubchunkCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        Ok(Arc::new(DynamicLocalSubchunkCodecBound {
            data_type,
            fill_value,
        }))
    }
}

impl zarrs_codec::ArrayCodecTraits for DynamicLocalSubchunkCodecBound {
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

impl zarrs_codec::ArrayToBytesCodecSubchunkingTraits for DynamicLocalSubchunkCodecBound {
    fn decoded_subchunk_grids(
        &self,
        _decoded_chunk_grid: zarrs_codec::ChunkGridDecodedRef<'_>,
    ) -> Result<Vec<ChunkGridDecoded>, zarrs::array::ChunkGridCreateError> {
        Ok(vec![ChunkGridDecoded::ChunkLocal])
    }

    fn subchunk_codecs(&self) -> Vec<Arc<dyn ArrayToBytesCodecTraits>> {
        // The subchunks are leaves, so they must not be encoded by this codec again
        vec![
            zarrs::array::codec::BytesCodec::default()
                .with_context(
                    self.data_type.clone(),
                    self.fill_value.clone(),
                    &CodecSpecificOptions::default(),
                )
                .expect("bytes codec supports the data type"),
        ]
    }
}

impl ArrayToBytesCodecTraits for DynamicLocalSubchunkCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::FixedSize(header_len(shape.len())))
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        bytes.validate(shape.num_elements_u64(), &self.data_type)?;
        Ok(CowBytes::from(encode_shape_header(&next_subchunk_shape(
            shape,
        ))))
    }

    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        decode_shape_header(&bytes, shape.len())?;
        zero_bytes(&self.data_type, shape.num_elements_u64()).map(ArrayBytes::into_owned)
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        Some(self)
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        let shape = shape.to_vec();
        let data_type = self.data_type.clone();
        let header_size = header_len(shape.len());
        let task = Task::read(
            source,
            [ByteRange::FromStart(0, Some(header_size))],
            move |reads, _ctx| {
                let local_grid: Option<ChunkGrid> = match reads {
                    Reads::Missing => None,
                    Reads::Present { mut slices, .. } => {
                        let header = slices
                            .pop()
                            .ok_or_else(|| CodecError::Other("missing header slice".to_string()))?;
                        let subchunk_shape = decode_shape_header(&header, shape.len())?;
                        let chunk_shape = bytemuck::must_cast_slice(&shape).to_vec();
                        Some(Arc::new(
                            RegularChunkGrid::new(chunk_shape, subchunk_shape)
                                .map_err(|err| CodecError::Other(err.to_string()))?,
                        ))
                    }
                };
                let prepared: Arc<dyn PreparedDecoder> = Arc::new(DynamicLocalSubchunkPrepared {
                    data_type,
                    local_grid,
                });
                Ok(Outcome::Value(TaskValue::Prepared(prepared)))
            },
        );
        Ok(PrepareDecode::Plan(task))
    }
}

impl PreparedDecoder for DynamicLocalSubchunkPrepared {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        _options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let bytes = zero_bytes(&self.data_type, request.indexer.len())?;
        Ok(Task::ready(place_decoded(bytes, request.target)?))
    }

    fn exists(&self) -> Option<bool> {
        Some(self.local_grid.is_some())
    }

    fn size_held(&self) -> usize {
        0
    }

    fn needs_external_io(&self) -> bool {
        false
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        Ok(vec![self.local_grid.clone()])
    }
}

#[test]
#[serial]
fn dynamic_local_subchunk_grids_can_differ_by_chunk() -> Result<(), Box<dyn std::error::Error>> {
    NEXT_SHAPE.store(0, Ordering::Relaxed);
    let handle = register_codec_v3(RuntimePlugin::new(
        |name| name == "zarrs.test.dynamic_local_subchunk",
        |_metadata| Ok(Codec::ArrayToBytes(Arc::new(DynamicLocalSubchunkCodec))),
    ));

    let store = Arc::new(MemoryStore::default());
    let array = ArrayBuilder::new(vec![12, 6], vec![6, 6], data_type::uint16(), 0u16)
        .array_to_bytes_codec(Arc::new(DynamicLocalSubchunkCodec))
        .build(store.clone(), "/array")?;
    array.store_metadata()?;

    let data = vec![1u16; 12 * 6];
    array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;

    let reopened: Array<MemoryStore> = Array::open(store, "/array")?;
    assert!(matches!(
        reopened.subchunk_grid(),
        ChunkGridDecodedRef::ChunkLocal
    ));
    assert_eq!(reopened.subchunk_grids().len(), 1);
    assert!(matches!(
        reopened.subchunk_grid_at_level(0),
        ChunkGridDecodedRef::ChunkLocal
    ));
    assert_eq!(
        subchunk_codec_depth(reopened.subchunk_codecs()),
        reopened.subchunk_grids().len()
    );

    let first = reopened
        .local_subchunk_grid_at_level(0, &[0, 0], &Resources::default())?
        .unwrap();
    let second = reopened
        .local_subchunk_grid(&[1, 0], &Resources::default())?
        .unwrap();
    assert_ne!(
        first.chunk_shape(&[0, 0])?.unwrap(),
        second.chunk_shape(&[0, 0])?.unwrap()
    );

    let decoded: Vec<u16> = reopened.retrieve_chunk(&[0, 0], &Resources::default())?;
    assert_eq!(decoded, vec![0u16; 36]);

    assert!(unregister_codec_v3(&handle));
    Ok(())
}

#[test]
#[serial]
fn dynamic_local_subchunk_grid_transforms_through_transpose()
-> Result<(), Box<dyn std::error::Error>> {
    NEXT_SHAPE.store(0, Ordering::Relaxed);
    let handle = register_codec_v3(RuntimePlugin::new(
        |name| name == "zarrs.test.dynamic_local_subchunk",
        |_metadata| Ok(Codec::ArrayToBytes(Arc::new(DynamicLocalSubchunkCodec))),
    ));

    let store = Arc::new(MemoryStore::default());
    let mut builder = ArrayBuilder::new(vec![4, 7], vec![4, 7], data_type::uint16(), 0u16);
    builder.array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
        TransposeOrder::new(&[1, 0]).unwrap(),
    ))]);
    builder.array_to_bytes_codec(Arc::new(DynamicLocalSubchunkCodec));
    let array = builder.build(store.clone(), "/array")?;
    array.store_metadata()?;

    let data = vec![1u16; 4 * 7];
    array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;

    let reopened: Array<MemoryStore> = Array::open(store, "/array")?;
    let local_grid = reopened
        .local_subchunk_grid(&[0, 0], &Resources::default())?
        .unwrap();
    assert_eq!(local_grid.array_shape(), &[4, 7]);
    assert_eq!(
        local_grid.chunk_shape(&[0, 0])?.unwrap(),
        vec![NonZeroU64::new(1).unwrap(), NonZeroU64::new(2).unwrap()]
    );

    assert!(unregister_codec_v3(&handle));
    Ok(())
}

#[derive(Debug)]
struct LocalOnlyReshapeGridCodec {
    reject_chunk_local: bool,
}

#[derive(Debug)]
struct LocalOnlyReshapeGridCodecBound {
    data_type: DataType,
    fill_value: Option<FillValue>,
    reject_chunk_local: bool,
}

impl ExtensionName for LocalOnlyReshapeGridCodec {
    fn name(&self, _version: ZarrVersion) -> Option<Cow<'static, str>> {
        None
    }
}

impl CodecTraits for LocalOnlyReshapeGridCodec {
    fn partial_decoder_capability(
        &self,
        _options: &CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: true,
        }
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(None)
    }
}

impl UnboundArrayToArrayCodecTraits for LocalOnlyReshapeGridCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToArrayCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, CodecCreateError> {
        Ok(Arc::new(LocalOnlyReshapeGridCodecBound {
            data_type,
            fill_value,
            reject_chunk_local: self.reject_chunk_local,
        }))
    }
}

impl ArrayCodecTraits for LocalOnlyReshapeGridCodecBound {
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

impl zarrs_codec::ArrayToArrayCodecGeometryTraits for LocalOnlyReshapeGridCodecBound {
    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        Ok(vec![
            NonZeroU64::new(decoded_shape.num_elements_u64()).unwrap(),
        ])
    }

    fn encoded_element_indices(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_element_indices: &[u64],
    ) -> Result<Option<zarrs::array::ArrayIndices>, CodecError> {
        let shape: &[u64] = bytemuck::must_cast_slice(decoded_shape);
        let index = zarrs::array::ravel_indices(decoded_element_indices, shape)
            .ok_or_else(|| CodecError::Other("out of bounds".to_string()))?;
        Ok(Some(std::iter::once(index).collect()))
    }

    fn encoded_subset(
        &self,
        decoded_shape: &[NonZeroU64],
        decoded_subset: &zarrs::array::ArraySubset,
    ) -> Result<Option<zarrs::array::ArraySubset>, CodecError> {
        // Subsets are not exercised by this codec
        zarrs_codec::validate_chunk_subset(decoded_shape, decoded_subset)?;
        Ok(None)
    }

    fn encoded_chunk_grid(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<ChunkGridEncoded, ChunkGridCreateError> {
        match decoded_chunk_grid {
            ChunkGridDecodedRef::None => Ok(ChunkGridEncoded::None),
            ChunkGridDecodedRef::Array(_) => Ok(ChunkGridEncoded::ChunkLocal),
            ChunkGridDecodedRef::ChunkLocal => Ok(if self.reject_chunk_local {
                ChunkGridEncoded::None
            } else {
                ChunkGridEncoded::ChunkLocal
            }),
        }
    }

    fn decoded_subchunk_grid(
        &self,
        _decoded_chunk_grid: ChunkGridDecodedRef<'_>,
        encoded_subchunk_grid: ChunkGridEncodedRef<'_>,
    ) -> Result<ChunkGridDecoded, ChunkGridCreateError> {
        Ok(encoded_subchunk_grid.into())
    }

    fn decoded_local_subchunk_grid(
        &self,
        _decoded_shape: &[NonZeroU64],
        _encoded_subchunk_grid: &ChunkGrid,
    ) -> Result<Option<ChunkGrid>, CodecError> {
        // Chunk-local grids are not exercised by this codec
        Ok(None)
    }
}

impl ArrayToArrayCodecTraits for LocalOnlyReshapeGridCodecBound {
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
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        unimplemented!("test codec only exercises subchunk-grid propagation")
    }

    fn decode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        unimplemented!("test codec only exercises subchunk-grid propagation")
    }
}

#[derive(Debug)]
struct TestSubchunkingCodec {
    expose_subchunks: bool,
}

impl ExtensionName for TestSubchunkingCodec {
    fn name(&self, _version: ZarrVersion) -> Option<Cow<'static, str>> {
        None
    }
}

impl CodecTraits for TestSubchunkingCodec {
    fn partial_decoder_capability(
        &self,
        _options: &CodecOptions,
    ) -> zarrs_codec::PartialDecoderCapability {
        zarrs_codec::PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> zarrs_codec::PartialEncoderCapability {
        zarrs_codec::PartialEncoderCapability {
            partial_encode: true,
        }
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Result<Option<Configuration>, CodecCreateError> {
        Ok(None)
    }
}

impl UnboundArrayToBytesCodecTraits for TestSubchunkingCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        _codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        Ok(Arc::new(TestSubchunkingCodecBound {
            data_type,
            fill_value,
            expose_subchunks: self.expose_subchunks,
        }))
    }
}

#[derive(Clone, Debug)]
struct TestSubchunkingCodecBound {
    data_type: DataType,
    fill_value: Option<FillValue>,
    expose_subchunks: bool,
}

impl ArrayCodecTraits for TestSubchunkingCodecBound {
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

impl zarrs_codec::ArrayToBytesCodecSubchunkingTraits for TestSubchunkingCodecBound {
    fn decoded_subchunk_grids(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<Vec<ChunkGridDecoded>, ChunkGridCreateError> {
        if !self.expose_subchunks {
            return Ok(Vec::new());
        }
        let subchunk_grid = match decoded_chunk_grid {
            ChunkGridDecodedRef::None => ChunkGridDecoded::None,
            ChunkGridDecodedRef::ChunkLocal => ChunkGridDecoded::ChunkLocal,
            ChunkGridDecodedRef::Array(decoded_chunk_grid) => {
                ChunkGridDecoded::Array(Arc::new(RegularChunkGrid::new(
                    decoded_chunk_grid.array_shape().to_vec(),
                    vec![NonZeroU64::new(3).unwrap()],
                )?))
            }
        };
        Ok(vec![subchunk_grid])
    }

    fn subchunk_codecs(&self) -> Vec<Arc<dyn ArrayToBytesCodecTraits>> {
        if self.expose_subchunks {
            // The subchunks are leaves, so their codec must not expose subchunks itself
            vec![ArrayToBytesCodecTraits::into_dyn(Arc::new(Self {
                expose_subchunks: false,
                ..self.clone()
            }))]
        } else {
            Vec::new()
        }
    }
}

impl ArrayToBytesCodecTraits for TestSubchunkingCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }

    fn encoded_representation(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::UnboundedSize)
    }

    fn encode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        unimplemented!("test codec only exercises subchunk-grid propagation")
    }

    fn decode<'a>(
        &self,
        _bytes: CowBytes<'a>,
        _shape: &[NonZeroU64],
        _options: &CodecOptions,
        _resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        unimplemented!("test codec only exercises subchunk-grid propagation")
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        self.expose_subchunks.then_some(self as _)
    }
}

fn local_only_grid_chain(expose_subchunks: bool, reject_chunk_local: bool) -> Arc<CodecChainBound> {
    let data_type = data_type::uint8();
    let fill_value = FillValue::from(0u8);
    let mut array_to_array: Vec<Arc<dyn UnboundArrayToArrayCodecTraits>> =
        vec![Arc::new(LocalOnlyReshapeGridCodec {
            reject_chunk_local: false,
        })];
    if reject_chunk_local {
        array_to_array.push(Arc::new(LocalOnlyReshapeGridCodec {
            reject_chunk_local: true,
        }));
    }
    CodecChain::new(
        array_to_array,
        Arc::new(TestSubchunkingCodec { expose_subchunks }),
        vec![],
    )
    .with_context(
        data_type,
        Some(fill_value),
        &CodecSpecificOptions::default(),
    )
    .unwrap()
}

#[test]
fn codec_chain_discovers_chunk_local_grid_after_global_mapping_fails() {
    let decoded_chunk_grid: ChunkGrid = Arc::new(
        RegularChunkGrid::new(
            vec![4, 6],
            vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(6).unwrap()],
        )
        .unwrap(),
    );
    let chain = local_only_grid_chain(true, false);
    let subchunking = chain.as_subchunking().unwrap();
    assert!(matches!(
        subchunking
            .decoded_subchunk_grid((&decoded_chunk_grid).into())
            .unwrap(),
        ChunkGridDecoded::ChunkLocal
    ));
    assert_eq!(
        subchunk_codec_depth(&subchunking.subchunk_codecs()),
        subchunking
            .decoded_subchunk_grids((&decoded_chunk_grid).into())
            .unwrap()
            .len()
    );
}

/// Return the depth of a subchunk codec hierarchy by walking the level zero codecs.
fn subchunk_codec_depth(codecs: &[Arc<dyn ArrayToBytesCodecTraits>]) -> usize {
    codecs.first().map_or(0, |codec| {
        1 + codec
            .as_subchunking()
            .map_or(0, |codec| subchunk_codec_depth(&codec.subchunk_codecs()))
    })
}

#[test]
fn codec_chain_does_not_infer_chunk_local_without_downstream_subchunks() {
    let chain = local_only_grid_chain(false, false);
    assert!(chain.as_subchunking().is_none());
}

#[test]
fn codec_chain_allows_later_array_codec_to_reject_chunk_local() {
    let decoded_chunk_grid: ChunkGrid = Arc::new(
        RegularChunkGrid::new(
            vec![4, 6],
            vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(6).unwrap()],
        )
        .unwrap(),
    );
    let chain = local_only_grid_chain(true, true);
    assert!(matches!(
        chain
            .as_subchunking()
            .unwrap()
            .decoded_subchunk_grid((&decoded_chunk_grid).into())
            .unwrap(),
        ChunkGridDecoded::None
    ));
}
