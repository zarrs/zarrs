#![allow(missing_docs)]

use std::borrow::Cow;
use std::error::Error;
use std::sync::Arc;
use zarrs::array::Resources;

use itertools::Itertools;
use zarrs::array::chunk_key_encoding::DefaultChunkKeyEncoding;
use zarrs::array::chunk_key_encoding::api::{
    ChunkKeyEncodingCreateError, ChunkKeyEncodingError, ChunkKeyEncodingPlugin,
    ChunkKeyEncodingRuntimePlugin, register_chunk_key_encoding, unregister_chunk_key_encoding,
};
use zarrs::array::{
    Array, ArrayBuilder, ArrayCreateError, ArrayError, ArrayMetadata, ArrayShape, ChunkKeyEncoding,
    ChunkKeyEncodingExt, ChunkKeyEncodingTraits, data_type,
};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionName, ZarrVersion};
use zarrs::storage::store::MemoryStore;

type TestResult = Result<(), Box<dyn Error>>;

/// The dimensionality that [`ThreeDimensionalChunkKeyEncoding`] can encode.
const DIMENSIONALITY: usize = 3;

zarrs::plugin::impl_extension_aliases!(ThreeDimensionalChunkKeyEncoding,
    v3: "zarrs.test_three_dimensional", []
);

inventory::submit! {
    ChunkKeyEncodingPlugin::new::<ThreeDimensionalChunkKeyEncoding>()
}

/// A chunk key encoding that can only encode 3 dimensional chunk grid indices.
///
/// This stands in for the proposed `generic` chunk key encoding, whose format string may
/// reference a dimension that the chunk grid does not have. That mismatch is only detectable
/// when a chunk key is encoded, which is why [`ChunkKeyEncodingTraits::encode`] is fallible.
#[derive(Debug)]
struct ThreeDimensionalChunkKeyEncoding;

impl ChunkKeyEncodingTraits for ThreeDimensionalChunkKeyEncoding {
    fn create(_metadata: &MetadataV3) -> Result<ChunkKeyEncoding, ChunkKeyEncodingCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn encode(&self, chunk_grid_indices: &[u64]) -> Result<String, ChunkKeyEncodingError> {
        if chunk_grid_indices.len() == DIMENSIONALITY {
            Ok(chunk_grid_indices.iter().join("/"))
        } else {
            Err(ChunkKeyEncodingError::IncompatibleDimensionality(
                chunk_grid_indices.len(),
                format!("only {DIMENSIONALITY} dimensional chunk grid indices are supported"),
            ))
        }
    }
}

fn array(shape: ArrayShape, chunk_shape: ArrayShape) -> Result<Array<MemoryStore>, Box<dyn Error>> {
    let mut builder = ArrayBuilder::new(shape, chunk_shape, data_type::uint8(), 0u8);
    let encoding = Arc::new(ThreeDimensionalChunkKeyEncoding);
    builder.chunk_key_encoding(encoding);
    Ok(builder.build(Arc::new(MemoryStore::default()), "/array")?)
}

fn array_3d() -> Result<Array<MemoryStore>, Box<dyn Error>> {
    array(vec![4, 4, 4], vec![2, 2, 2])
}

/// An array whose dimensionality the chunk key encoding cannot handle.
fn array_2d() -> Result<Array<MemoryStore>, Box<dyn Error>> {
    array(vec![4, 4], vec![2, 2])
}

#[track_caller]
fn assert_encoding_error(error: &ArrayError) {
    assert!(
        matches!(error, ArrayError::ChunkKeyEncodingError(_)),
        "expected a chunk key encoding error, got {error:?}"
    );
}

#[test]
fn chunk_key_surfaces_an_encoding_error() -> TestResult {
    assert_eq!(array_3d()?.chunk_key(&[0, 1, 2])?.as_str(), "array/0/1/2");
    assert_encoding_error(&array_2d()?.chunk_key(&[0, 0]).unwrap_err());
    Ok(())
}

#[test]
fn array_ops_surface_an_encoding_error_rather_than_panicking() -> TestResult {
    let array = array_2d()?;
    assert_encoding_error(
        &array
            .store_chunk(&[0, 0], vec![0u8; 4], &Resources::default())
            .unwrap_err(),
    );
    assert_encoding_error(
        &array
            .retrieve_chunk::<Vec<u8>>(&[0, 0], &Resources::default())
            .unwrap_err(),
    );
    assert_encoding_error(&array.retrieve_encoded_chunk(&[0, 0]).unwrap_err());
    assert_encoding_error(&array.erase_chunk(&[0, 0]).unwrap_err());
    Ok(())
}

#[test]
fn a_supported_dimensionality_still_round_trips() -> TestResult {
    let array = array_3d()?;
    let chunk = vec![4u8, 5, 6, 7, 8, 9, 10, 11];
    array.store_chunk(&[1, 1, 1], chunk.clone(), &Resources::default())?;
    assert_eq!(
        array.retrieve_chunk::<Vec<u8>>(&[1, 1, 1], &Resources::default())?,
        chunk
    );
    assert!(array.retrieve_encoded_chunk(&[1, 1, 1])?.is_some());
    array.erase_chunk(&[1, 1, 1])?;
    assert!(array.retrieve_encoded_chunk(&[1, 1, 1])?.is_none());
    Ok(())
}

#[test]
fn chunk_key_encoding_metadata_round_trips() -> TestResult {
    for metadata in [
        MetadataV3::new("zarrs.test_three_dimensional"),
        serde_json::from_str(r#"{"name":"default","configuration":{"separator":"."}}"#)?,
    ] {
        let encoding = ChunkKeyEncoding::from_metadata(&metadata)?;
        let round_trip = ArrayBuilder::new([4, 4, 4], [2, 2, 2], data_type::uint8(), 0u8)
            .chunk_key_encoding(encoding)
            .build_metadata()?;
        assert_eq!(round_trip.chunk_key_encoding, metadata);
    }
    Ok(())
}

#[derive(Debug)]
struct UnnamedChunkKeyEncoding;

impl ExtensionName for UnnamedChunkKeyEncoding {
    fn name(&self, _version: ZarrVersion) -> Option<Cow<'static, str>> {
        None
    }
}

impl ChunkKeyEncodingTraits for UnnamedChunkKeyEncoding {
    fn create(_metadata: &MetadataV3) -> Result<ChunkKeyEncoding, ChunkKeyEncodingCreateError> {
        Ok(Arc::new(Self))
    }

    fn configuration(&self) -> Configuration {
        Configuration::default()
    }

    fn encode(&self, chunk_grid_indices: &[u64]) -> Result<String, ChunkKeyEncodingError> {
        DefaultChunkKeyEncoding::default().encode(chunk_grid_indices)
    }
}

#[test]
fn unnamed_chunk_key_encoding_fails_when_built() -> TestResult {
    let encoding = ChunkKeyEncoding::new(UnnamedChunkKeyEncoding);
    let assert_create_error = |err| {
        assert!(matches!(
            err,
            ArrayCreateError::ChunkKeyEncodingCreateError(ChunkKeyEncodingCreateError::Other(ref message))
                if message.contains("no Zarr V3 name")
        ));
    };

    let store = Arc::new(MemoryStore::new());
    let mut builder = ArrayBuilder::new([4], [2], data_type::uint8(), 0u8);
    let mut metadata = builder.build_metadata()?;
    builder.chunk_key_encoding(encoding);
    assert_create_error(builder.build_metadata().unwrap_err());
    assert_create_error(builder.build(store.clone(), "/array").unwrap_err());

    // A runtime plugin can open an array even when its encoding has no serialization name.
    let name = "zarrs.test_unnamed_chunk_key_encoding";
    metadata.chunk_key_encoding = MetadataV3::new(name);
    let handle = register_chunk_key_encoding(ChunkKeyEncodingRuntimePlugin::new(
        move |candidate| candidate == name,
        UnnamedChunkKeyEncoding::create,
    ));
    let array = Array::new_with_metadata(store.clone(), "/array", ArrayMetadata::V3(metadata));
    assert!(unregister_chunk_key_encoding(&handle));

    let array = array?;
    let mut copied = ArrayBuilder::from_array(&array);
    assert_create_error(copied.build_metadata().unwrap_err());
    copied.chunk_key_encoding(Arc::new(DefaultChunkKeyEncoding::default()));
    copied.build(store, "/array")?;
    Ok(())
}
