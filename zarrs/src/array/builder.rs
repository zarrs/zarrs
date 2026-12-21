//! [`Array`] builders.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_plugin::ExtensionName;

use super::chunk_grid::chunk_grid_metadata;
use super::chunk_key_encoding::DefaultChunkKeyEncoding;
use super::{
    Array, ArrayCreateError, ArrayMetadata, ArrayMetadataV3, ArrayShape, ChunkShape, CodecChain,
    CodecChainBound, DataType, DimensionName, FillValue, StorageTransformerChain,
    extension_metadata,
};
use crate::array::codec::array_to_bytes::sharding::RequireDivisibleSubchunks;
use crate::array::codec::array_to_bytes::vlen_v2::RequireCompatibleDataType;
use crate::array::{ArrayMetadataOptions, ChunkGrid, ChunkGridExt};
use crate::config::global_config;
use crate::node::NodePath;
use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_chunk_key_encoding::{ChunkKeyEncoding, ChunkKeyEncodingCreateError};
use zarrs_codec::{
    ArrayToBytesCodecTraits, BytesToBytesCodec, CodecOptions, CodecSpecificOptions,
    UnboundArrayToArrayCodec, UnboundArrayToBytesCodec,
};
use zarrs_metadata::v3::{AdditionalFieldsV3, MetadataV3};
use zarrs_metadata::{ChunkKeySeparator, IntoDimensionName};

mod array_builder_chunk_grid_metadata;
pub use array_builder_chunk_grid_metadata::ArrayBuilderChunkGridMetadata;

mod array_builder_data_type;
pub use array_builder_data_type::ArrayBuilderDataType;

mod array_builder_fill_value;
pub use array_builder_fill_value::ArrayBuilderFillValue;
use array_builder_fill_value::ArrayBuilderFillValueImpl;

/// An [`Array`] builder.
///
/// [`ArrayBuilder`] is initialised from an array shape, data type, chunk grid, and fill value.
///  - The default array-to-bytes codec is dependent on the data type:
///    - [`bytes`](crate::array::codec::array_to_bytes::bytes) for fixed-length data types,
///    - [`vlen-utf8`](crate::array::codec::array_to_bytes::vlen_utf8) for the [`StringDataType`](crate::array::data_type::StringDataType) variable-length data type,
///    - [`vlen-bytes`](crate::array::codec::array_to_bytes::vlen_bytes) for the [`BytesDataType`](crate::array::data_type::BytesDataType) variable-length data type, and
///    - [`vlen`](crate::array::codec::array_to_bytes::vlen) for any other variable-length data type.
///  - Array-to-array and bytes-to-bytes codecs are empty by default.
///  - The default chunk key encoding is [`default`](crate::array::chunk_key_encoding::default::DefaultChunkKeyEncoding) with the `/` chunk key separator.
///  - Attributes, storage transformers, and dimension names are empty.
///
/// Use the methods in the array builder to change the configuration away from these defaults, and then build the array at a path of some storage with [`ArrayBuilder::build`].
///
/// [`build`](ArrayBuilder::build) does not modify the store! Array metadata has to be explicitly written with [`Array::store_metadata`].
///
/// ### Simple Example
/// This array is uncompressed, and has no dimension names or attributes.
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # use std::sync::Arc;
/// use zarrs::array::{ArrayBuilder, DataType, FillValue, ZARR_NAN_F32, data_type};
/// # let store = Arc::new(zarrs::storage::store::MemoryStore::new());
/// let mut array = ArrayBuilder::new(
///     vec![8, 8], // array shape
///     vec![4, 4], // regular chunk shape
///     data_type::float32(), // data type
///     f32::NAN, // fill value
/// )
/// .build(store.clone(), "/group/array")?;
/// array.store_metadata()?; // write metadata to the store
/// # Ok(())
/// # }
/// ```
///
/// ### Advanced Example
/// The array is compressed with the [`zstd`](crate::array::codec::bytes_to_bytes::zstd) codec, dimension names are set, and the experimental [`rectangular`](crate::array::chunk_grid::rectangular) chunk grid is used.
///
/// This example uses alternative types to specify the array shape, data type, chunk grid, and fill value.
/// In general you don't want to use strings, prefer concrete types (like [`RectangularChunkGridConfiguration`](crate::array::chunk_grid::RectangularChunkGridConfiguration), for example).
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # use std::sync::Arc;
/// use zarrs::array::{ArrayBuilder, DataType, FillValue, ZARR_NAN_F32};
/// # let store = Arc::new(zarrs::storage::store::MemoryStore::new());
/// let mut array = ArrayBuilder::new(
///     [8, 8],
///     r#"{"name":"rectangular","configuration":{"chunk_shape": [[1, 2, 5], 4]}}"#,
///     "float32",
///     "NaN",
/// )
/// .bytes_to_bytes_codecs(vec![
///     #[cfg(feature = "zstd")]
///     Arc::new(zarrs::array::codec::ZstdCodec::new(5, false)),
/// ])
/// .dimension_names(Some(["y", "x"]))
/// .build(store.clone(), "/group/array")?;
/// array.store_metadata()?; // write metadata to the store
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct ArrayBuilder {
    /// Data type.
    data_type: ArrayBuilderDataType,
    /// Chunk grid.
    chunk_grid: ArrayBuilderChunkGridMaybe,
    /// Chunk key encoding.
    chunk_key_encoding: ChunkKeyEncoding,
    /// Fill value.
    fill_value: ArrayBuilderFillValue,
    /// The array-to-array codecs.
    array_to_array_codecs: Vec<UnboundArrayToArrayCodec>,
    /// The array-to-bytes codec.
    array_to_bytes_codec: Option<UnboundArrayToBytesCodec>,
    /// The bytes-to-bytes codecs. If [`None`], chooses a default based on the data type.
    bytes_to_bytes_codecs: Vec<BytesToBytesCodec>,
    /// Storage transformer chain.
    storage_transformers: StorageTransformerChain,
    /// Attributes.
    attributes: serde_json::Map<String, serde_json::Value>,
    /// Dimension names.
    dimension_names: Option<Vec<DimensionName>>,
    /// Additional fields.
    additional_fields: AdditionalFieldsV3,
    /// Subchunk (inner chunk) shape for sharding.
    subchunk_shape: Option<ArrayShape>,
    /// Codec options.
    codec_options: CodecOptions,
    /// Codec-specific options.
    codec_specific_options: CodecSpecificOptions,
    /// Metadata options.
    metadata_options: ArrayMetadataOptions,
}

#[derive(Clone, Debug)]
enum ArrayBuilderChunkGridMaybe {
    ChunkGrid(ChunkGrid),
    Metadata(
        ArrayShape,
        Result<ArrayBuilderChunkGridMetadata, ChunkGridCreateError>,
    ),
}

impl ArrayBuilder {
    /// Create a new array builder for an array at `path` from an array shape and chunk grid metadata.
    ///
    /// The length of the array shape must match the dimensionality of the intended array.
    #[must_use]
    pub fn new(
        shape: impl Into<ArrayShape>,
        chunk_grid_metadata: impl Into<ArrayBuilderChunkGridMetadata>,
        data_type: impl Into<ArrayBuilderDataType>,
        fill_value: impl Into<ArrayBuilderFillValue>,
    ) -> Self {
        Self::with_chunk_grid(
            ArrayBuilderChunkGridMaybe::Metadata(shape.into(), Ok(chunk_grid_metadata.into())),
            data_type.into(),
            fill_value.into(),
        )
    }

    /// Create a new array builder with a concrete chunk grid (with an associated array shape).
    pub fn new_with_chunk_grid(
        chunk_grid: ChunkGrid,
        data_type: impl Into<ArrayBuilderDataType>,
        fill_value: impl Into<ArrayBuilderFillValue>,
    ) -> Self {
        Self::with_chunk_grid(
            ArrayBuilderChunkGridMaybe::ChunkGrid(chunk_grid),
            data_type.into(),
            fill_value.into(),
        )
    }

    fn with_chunk_grid(
        chunk_grid: ArrayBuilderChunkGridMaybe,
        data_type: ArrayBuilderDataType,
        fill_value: ArrayBuilderFillValue,
    ) -> Self {
        let (codec_options, metadata_options) = {
            let config = global_config();
            (config.codec_options(), config.array_metadata_options())
        };

        Self {
            data_type,
            chunk_grid,
            chunk_key_encoding: Arc::new(DefaultChunkKeyEncoding::default()),
            fill_value,
            array_to_array_codecs: Vec::default(),
            array_to_bytes_codec: None,
            bytes_to_bytes_codecs: Vec::default(),
            attributes: serde_json::Map::default(),
            storage_transformers: StorageTransformerChain::default(),
            dimension_names: None,
            additional_fields: AdditionalFieldsV3::default(),
            subchunk_shape: None,
            codec_options,
            codec_specific_options: CodecSpecificOptions::default(),
            metadata_options,
        }
    }

    /// Create a new builder copying the configuration of an existing array.
    ///
    /// Building fails if the array has a codec configuration that is read for backwards compatibility but not created.
    /// For example, the `vlen-bytes` codec with the `string` data type, or subchunk shapes that do not evenly divide the shard shape.
    /// Building also fails if the existing chunk grid or chunk key encoding cannot produce metadata.
    #[must_use]
    pub fn from_array<T: ?Sized>(array: &Array<T>) -> Self {
        let chunk_grid_metadata = chunk_grid_metadata(array.chunk_grid().as_ref()).map(Into::into);
        let mut builder = Self::with_chunk_grid(
            ArrayBuilderChunkGridMaybe::Metadata(array.shape().to_vec(), chunk_grid_metadata),
            array.data_type().clone().into(),
            array.fill_value_metadata().into(),
        );
        let additional_fields = match array.metadata() {
            ArrayMetadata::V2(_metadata) => AdditionalFieldsV3::default(),
            ArrayMetadata::V3(metadata) => metadata.additional_fields.clone(),
        };

        builder.array_to_array_codecs = array.codecs().array_to_array_codecs().to_vec();
        builder.array_to_bytes_codec = Some(array.codecs().array_to_bytes_codec().clone());
        builder.bytes_to_bytes_codecs = array.codecs().bytes_to_bytes_codecs().to_vec();
        builder.codec_specific_options = array.codec_specific_options().clone();

        builder
            .additional_fields(additional_fields)
            .attributes(array.attributes().clone())
            .chunk_key_encoding(array.chunk_key_encoding().clone())
            .dimension_names(array.dimension_names().clone())
            .storage_transformers(array.storage_transformers().clone());
        builder
    }

    /// Set the shape.
    ///
    /// Building fails if a concrete chunk grid cannot produce metadata for use with the new shape.
    pub fn shape(&mut self, shape: impl Into<ArrayShape>) -> &mut Self {
        let shape = shape.into();
        match &mut self.chunk_grid {
            ArrayBuilderChunkGridMaybe::ChunkGrid(chunk_grid) => {
                let metadata = chunk_grid_metadata(chunk_grid.as_ref()).map(Into::into);
                self.chunk_grid = ArrayBuilderChunkGridMaybe::Metadata(shape, metadata);
            }
            ArrayBuilderChunkGridMaybe::Metadata(array_shape, _) => {
                *array_shape = shape;
            }
        }
        self
    }

    /// Set the data type.
    pub fn data_type(&mut self, data_type: impl Into<ArrayBuilderDataType>) -> &mut Self {
        self.data_type = data_type.into();
        self
    }

    /// Set the chunk grid metadata.
    pub fn chunk_grid_metadata(
        &mut self,
        chunk_grid_metadata: impl Into<ArrayBuilderChunkGridMetadata>,
    ) -> &mut Self {
        let array_shape = match &self.chunk_grid {
            ArrayBuilderChunkGridMaybe::ChunkGrid(chunk_grid) => chunk_grid.array_shape(),
            ArrayBuilderChunkGridMaybe::Metadata(array_shape, _chunk_grid_metadata) => array_shape,
        };
        let chunk_grid_metadata = chunk_grid_metadata.into();
        self.chunk_grid =
            ArrayBuilderChunkGridMaybe::Metadata(array_shape.to_vec(), Ok(chunk_grid_metadata));
        self
    }

    /// Set the chunk grid.
    ///
    /// This may also change the array shape.
    pub fn chunk_grid(&mut self, chunk_grid: ChunkGrid) -> &mut Self {
        self.chunk_grid = ArrayBuilderChunkGridMaybe::ChunkGrid(chunk_grid);
        self
    }

    /// Set the fill value.
    pub fn fill_value(&mut self, fill_value: impl Into<ArrayBuilderFillValue>) -> &mut Self {
        self.fill_value = fill_value.into();
        self
    }

    /// Set the chunk key encoding.
    ///
    /// If left unmodified, the array will use `default` chunk key encoding with the `/` chunk key separator.
    /// Building fails if the encoding cannot produce metadata.
    pub fn chunk_key_encoding(&mut self, chunk_key_encoding: ChunkKeyEncoding) -> &mut Self {
        self.chunk_key_encoding = chunk_key_encoding;
        self
    }

    /// Set the chunk key encoding to `default` with `separator`.
    ///
    /// If left unmodified, the array will use `default` chunk key encoding with the `/` chunk key separator.
    pub fn chunk_key_encoding_default_separator(
        &mut self,
        separator: ChunkKeySeparator,
    ) -> &mut Self {
        self.chunk_key_encoding = Arc::new(DefaultChunkKeyEncoding::new(separator));
        self
    }

    /// Set the array-to-array codecs.
    ///
    /// If left unmodified, the array will have no array-to-array codecs.
    pub fn array_to_array_codecs(
        &mut self,
        array_to_array_codecs: Vec<UnboundArrayToArrayCodec>,
    ) -> &mut Self {
        self.array_to_array_codecs = array_to_array_codecs;
        self
    }

    /// Set the array-to-bytes codec.
    ///
    /// If left unmodified, the array will default to using the `bytes` codec with native endian encoding.
    pub fn array_to_bytes_codec(
        &mut self,
        array_to_bytes_codec: UnboundArrayToBytesCodec,
    ) -> &mut Self {
        self.array_to_bytes_codec = Some(array_to_bytes_codec);
        self
    }

    /// Set the bytes-to-bytes codecs.
    ///
    /// If left unmodified, the array will have no bytes-to-bytes codecs.
    pub fn bytes_to_bytes_codecs(
        &mut self,
        bytes_to_bytes_codecs: Vec<BytesToBytesCodec>,
    ) -> &mut Self {
        self.bytes_to_bytes_codecs = bytes_to_bytes_codecs;
        self
    }

    /// Set the subchunk (inner chunk) shape for sharding.
    ///
    /// When set, the array will use the `sharding` codec.
    /// The chunk shape is the shard shape, and `subchunk_shape` is the shape of the subchunks within each shard.
    ///
    /// If left unmodified or set to `None`, the array will not use sharding, unless configured manually via [`array_to_bytes_codec`](Self::array_to_bytes_codec).
    ///
    /// The subchunk shape must have all non-zero elements and evenly divide the chunk (shard) shape (validated during build).
    ///
    /// # Sharding Configuration
    ///
    /// This method uses a default [`ShardingCodecBuilder`](super::codec::ShardingCodecBuilder) configuration:
    /// - No array-to-array codecs preceding the sharding codec
    /// - No bytes-to-bytes codecs following the sharding codec
    /// - The shard index is encoded with `crc32c` checksum (if the `crc32c` feature is enabled)
    ///
    /// The codecs specified via [`array_to_array_codecs`](Self::array_to_array_codecs),
    /// [`array_to_bytes_codec`](Self::array_to_bytes_codec), and
    /// [`bytes_to_bytes_codecs`](Self::bytes_to_bytes_codecs) are used internally
    /// for encoding the subchunks within each shard.
    ///
    /// For more advanced usage (e.g., compressing an entire shard), set
    /// [`array_to_bytes_codec`](Self::array_to_bytes_codec) explicitly with a sharding codec
    /// built using [`ShardingCodecBuilder`](super::codec::ShardingCodecBuilder).
    ///
    /// # Example
    /// ```rust
    /// # use zarrs::array::{ArrayBuilder, DataType, data_type};
    /// # let store = std::sync::Arc::new(zarrs::storage::store::MemoryStore::new());
    /// let array = ArrayBuilder::new(
    ///     vec![64, 64],    // array shape
    ///     vec![16, 16],    // chunk (shard) shape
    ///     data_type::float32(),
    ///     0.0f32,
    /// )
    /// .subchunk_shape(vec![4, 4])  // subchunk shape within each shard
    /// .build(store, "/array")
    /// .unwrap();
    /// ```
    pub fn subchunk_shape(&mut self, subchunk_shape: impl Into<Option<ArrayShape>>) -> &mut Self {
        self.subchunk_shape = subchunk_shape.into();
        self
    }

    /// Set the user defined attributes.
    ///
    /// If left unmodified, the user defined attributes of the array will be empty.
    pub fn attributes(
        &mut self,
        attributes: serde_json::Map<String, serde_json::Value>,
    ) -> &mut Self {
        self.attributes = attributes;
        self
    }

    /// Return a mutable reference to the attributes.
    pub fn attributes_mut(&mut self) -> &mut serde_json::Map<String, serde_json::Value> {
        &mut self.attributes
    }

    /// Set the additional fields.
    ///
    /// Set additional fields not defined in the Zarr specification.
    /// Use this cautiously. In general, store user defined attributes using [`ArrayBuilder::attributes`].
    ///
    /// `zarrs` and other implementations are expected to error when opening an array with unsupported additional fields, unless they are a JSON object containing `"must_understand": false`.
    pub fn additional_fields(&mut self, additional_fields: AdditionalFieldsV3) -> &mut Self {
        self.additional_fields = additional_fields;
        self
    }

    /// Set the dimension names.
    ///
    /// If left unmodified, all dimension names are "unnamed".
    pub fn dimension_names<I, D>(&mut self, dimension_names: Option<I>) -> &mut Self
    where
        I: IntoIterator<Item = D>,
        D: IntoDimensionName,
    {
        if let Some(dimension_names) = dimension_names {
            self.dimension_names = Some(
                dimension_names
                    .into_iter()
                    .map(IntoDimensionName::into_dimension_name)
                    .collect(),
            );
        } else {
            self.dimension_names = None;
        }
        self
    }

    /// Set the storage transformers.
    ///
    /// If left unmodified, there are no storage transformers.
    pub fn storage_transformers(
        &mut self,
        storage_transformers: StorageTransformerChain,
    ) -> &mut Self {
        self.storage_transformers = storage_transformers;
        self
    }

    /// Set codec-specific options.
    ///
    /// The codec chain is bound with these options when building the array.
    /// Can be used to configure runtime codec behaviour that is not part of the codec metadata,
    /// such as [`ShardingCodecOptions`](crate::array::codec::ShardingCodecOptions).
    pub fn codec_specific_options(
        &mut self,
        codec_specific_options: CodecSpecificOptions,
    ) -> &mut Self {
        self.codec_specific_options = codec_specific_options;
        self
    }

    /// Get the metadata of an array that would be created with the current builder state.
    ///
    /// # Errors
    /// Returns an [`ArrayCreateError`] if this metadata is invalid/unsupported by `zarrs`.
    pub fn build_metadata(&self) -> Result<ArrayMetadataV3, ArrayCreateError> {
        let data_type = self.data_type.to_data_type()?;
        let fill_value = self.build_fill_value(&data_type)?;
        let (codec_chain, _) = self.build_codec_chain(&data_type, &fill_value)?;
        self.build_metadata_with_codec_chain(&data_type, fill_value, &codec_chain)
    }

    /// Build [`ArrayMetadataV3`] from the builder state using a pre-built codec chain.
    fn build_metadata_with_codec_chain(
        &self,
        data_type: &DataType,
        fill_value: FillValue,
        codec_chain: &CodecChain,
    ) -> Result<ArrayMetadataV3, ArrayCreateError> {
        let resolved_chunk_grid;
        let chunk_grid = match &self.chunk_grid {
            ArrayBuilderChunkGridMaybe::ChunkGrid(chunk_grid) => chunk_grid,
            ArrayBuilderChunkGridMaybe::Metadata(array_shape, metadata) => {
                let metadata = metadata.as_ref().map_err(Clone::clone)?;
                resolved_chunk_grid =
                    ChunkGrid::from_metadata(&metadata.to_metadata()?, array_shape)?;
                &resolved_chunk_grid
            }
        };
        if let Some(dimension_names) = &self.dimension_names
            && dimension_names.len() != chunk_grid.dimensionality()
        {
            return Err(ArrayCreateError::InvalidDimensionNames(
                dimension_names.len(),
                chunk_grid.dimensionality(),
            ));
        }

        // Create data type metadata
        let data_type_name = data_type
            .name_v3()
            .map_or_else(String::new, Cow::into_owned);
        let data_type_metadata =
            extension_metadata(data_type_name.clone(), data_type.configuration_v3());

        Ok(ArrayMetadataV3::new(
            chunk_grid.array_shape().to_vec(),
            chunk_grid_metadata(chunk_grid.as_ref())?,
            data_type_metadata,
            data_type.metadata_fill_value(&fill_value).map_err(|_| {
                ArrayCreateError::InvalidFillValue {
                    data_type_name,
                    fill_value,
                }
            })?,
            codec_chain.try_metadata(self.metadata_options.codec_metadata_options())?,
        )
        .with_attributes(self.attributes.clone())
        .with_additional_fields(self.additional_fields.clone())
        .with_chunk_key_encoding(self.chunk_key_encoding_metadata()?)
        .with_dimension_names(self.dimension_names.clone())
        .with_storage_transformers(
            self.storage_transformers
                .try_metadata()
                .map_err(ArrayCreateError::StorageTransformersCreateError)?,
        ))
    }

    fn chunk_key_encoding_metadata(&self) -> Result<MetadataV3, ArrayCreateError> {
        let name = self.chunk_key_encoding.name_v3().ok_or_else(|| {
            ArrayCreateError::ChunkKeyEncodingCreateError(ChunkKeyEncodingCreateError::other(
                "chunk key encoding has no Zarr V3 name",
            ))
        })?;
        Ok(extension_metadata(
            name.into_owned(),
            self.chunk_key_encoding.configuration(),
        ))
    }

    /// Build the fill value for a data type from the builder state.
    fn build_fill_value(&self, data_type: &DataType) -> Result<FillValue, ArrayCreateError> {
        match &self.fill_value.0 {
            ArrayBuilderFillValueImpl::FillValue(fill_value) => {
                // Validate the fill value before it is used to bind the codecs
                data_type.metadata_fill_value(fill_value).map_err(|_| {
                    ArrayCreateError::InvalidFillValue {
                        data_type_name: data_type
                            .name_v3()
                            .map_or_else(String::new, Cow::into_owned),
                        fill_value: fill_value.clone(),
                    }
                })?;
                Ok(fill_value.clone())
            }
            ArrayBuilderFillValueImpl::Metadata(fill_value_metadata) => {
                // ArrayBuilder is always for V3 arrays
                data_type.fill_value_v3(fill_value_metadata).map_err(|_| {
                    ArrayCreateError::InvalidFillValueMetadata {
                        data_type_name: data_type
                            .name_v3()
                            .map_or_else(String::new, Cow::into_owned),
                        fill_value_metadata: fill_value_metadata.clone(),
                    }
                })
            }
        }
    }

    /// The codec specific options used to validate the codecs of new arrays.
    ///
    /// These reject codec configurations that are read for backwards compatibility, but not created.
    fn creation_options(&self) -> CodecSpecificOptions {
        self.codec_specific_options
            .clone()
            .with_option(RequireDivisibleSubchunks)
            .with_option(RequireCompatibleDataType)
    }

    /// Build the codec chain from the builder's codec objects.
    ///
    /// The codec chain is returned along with its binding to `data_type` and `fill_value` with the [`creation_options`](Self::creation_options).
    fn build_codec_chain(
        &self,
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<(CodecChain, Arc<CodecChainBound>), ArrayCreateError> {
        let array_to_bytes_codec = self
            .array_to_bytes_codec
            .clone()
            .unwrap_or_else(|| super::codec::default_array_to_bytes_codec(data_type));

        // If subchunk_shape is set, wrap the codec chain with a sharding codec
        let codec_chain = if let Some(subchunk_shape) = &self.subchunk_shape {
            use super::codec::array_to_bytes::sharding::ShardingCodecBuilder;

            // Validate and convert ArrayShape to ChunkShape (all elements must be non-zero)
            let mut shape = Vec::with_capacity(subchunk_shape.len());
            for &size in subchunk_shape {
                shape.push(NonZeroU64::try_from(size).map_err(|_| {
                    ArrayCreateError::ChunkGridCreateError(ChunkGridCreateError::other(
                        ChunkGridCreateError::other(
                            "`subchunk_shape` shape must have all non-zero elements".to_string(),
                        ),
                    ))
                })?);
            }
            let subchunk_shape: ChunkShape = shape;

            let mut sharding_builder = ShardingCodecBuilder::new(subchunk_shape, data_type);
            sharding_builder
                .array_to_array_codecs(self.array_to_array_codecs.clone())
                .array_to_bytes_codec(array_to_bytes_codec.clone())
                .bytes_to_bytes_codecs(self.bytes_to_bytes_codecs.clone());

            CodecChain::new(vec![], Arc::new(sharding_builder.build()), vec![])
        } else {
            CodecChain::new(
                self.array_to_array_codecs.clone(),
                array_to_bytes_codec,
                self.bytes_to_bytes_codecs.clone(),
            )
        };

        // Reject codecs that are incompatible with the data type, e.g. `vlen-bytes` with the `string` data type
        let codec_chain_bound = codec_chain.with_context(
            data_type.clone(),
            Some(fill_value.clone()),
            &self.creation_options(),
        )?;

        Ok((codec_chain, codec_chain_bound))
    }

    /// Build into an [`Array`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrayCreateError`] if there is an error creating the array.
    /// This can be due to a storage error, an invalid path, or a problem with array configuration.
    pub fn build<TStorage: ?Sized>(
        &self,
        storage: Arc<TStorage>,
        path: &str,
    ) -> Result<Array<TStorage>, ArrayCreateError> {
        let path: NodePath = path.try_into()?;
        let data_type = self.data_type.to_data_type()?;
        let fill_value = self.build_fill_value(&data_type)?;
        let (codec_chain, codec_chain_bound) = self.build_codec_chain(&data_type, &fill_value)?;
        let codec_chain = Arc::new(codec_chain);
        let array_metadata_v3 =
            self.build_metadata_with_codec_chain(&data_type, fill_value, &codec_chain)?;
        // The array is owned here, so set the options in place rather than deriving copies.
        let mut array = Array::new_with_codec_chain(
            storage,
            path,
            array_metadata_v3,
            codec_chain,
            self.codec_specific_options.clone(),
        )?;
        // Subchunk shapes that do not evenly divide the shard shape are not yet part of the specification.
        // Existing arrays with such subchunk shapes can still be opened.
        if let Some(codec) = codec_chain_bound.as_subchunking() {
            codec.decoded_subchunk_grids(array.chunk_grid().into())?;
        }
        array.set_metadata_options(self.metadata_options);
        array.set_codec_options(self.codec_options);
        Ok(array)
    }

    /// Build into an [`Arc<Array>`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrayCreateError`] if there is an error creating the array.
    /// This can be due to a storage error, an invalid path, or a problem with array configuration.
    pub fn build_arc<TStorage: ?Sized>(
        &self,
        storage: Arc<TStorage>,
        path: &str,
    ) -> Result<Arc<Array<TStorage>>, ArrayCreateError> {
        Ok(Arc::new(self.build(storage, path)?))
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use std::num::NonZeroU64;

    use zarrs_data_type::FillValue;

    use super::*;
    use crate::array::chunk_grid::repeat::RepeatChunkGrid;
    use crate::array::chunk_grid::{RegularBoundedChunkGrid, RegularChunkGrid};
    use crate::array::chunk_key_encoding::V2ChunkKeyEncoding;
    use crate::array::codec::ShardingCodecBound;
    use crate::array::{CodecChainBound, data_type};
    use zarrs_chunk_grid::{
        ChunkGridCreateError, ChunkGridRuntimePlugin, register_chunk_grid, unregister_chunk_grid,
    };
    use zarrs_metadata::FillValueMetadata;
    use zarrs_metadata::v3::MetadataV3;
    use zarrs_metadata_ext::chunk_grid::regular::RegularChunkGridConfiguration;
    use zarrs_storage::storage_adapter::usage_log::UsageLogStorageAdapter;
    use zarrs_storage::store::MemoryStore;

    #[test]
    fn array_builder_vlen_codec_data_types() {
        use crate::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
        use crate::array::codec::{VlenBytesCodec, VlenUtf8Codec};
        let builder = |data_type, fill_value: &str| {
            let mut builder = ArrayBuilder::new(vec![4], vec![2], data_type, fill_value);
            builder.fill_value(FillValueMetadata::from(fill_value));
            builder
        };
        // Compatible data types
        builder(data_type::string(), "")
            .array_to_bytes_codec(Arc::new(VlenUtf8Codec::new()))
            .build_metadata()
            .unwrap();
        builder(data_type::bytes(), "")
            .array_to_bytes_codec(Arc::new(VlenBytesCodec::new()))
            .build_metadata()
            .unwrap();
        // Data types the registered codec is not compatible with are not created
        let metadata = builder(data_type::string(), "")
            .array_to_bytes_codec(Arc::new(VlenBytesCodec::new()))
            .build_metadata();
        assert!(matches!(
            metadata,
            Err(ArrayCreateError::CodecsCreateError(
                zarrs_codec::CodecCreateError::UnsupportedDataType(..)
            ))
        ));
        assert!(
            builder(data_type::bytes(), "")
                .array_to_bytes_codec(Arc::new(VlenUtf8Codec::new()))
                .build_metadata()
                .is_err()
        );
        // Including when nested in a sharding codec
        assert!(
            builder(data_type::string(), "")
                .array_to_bytes_codec(Arc::new(
                    ShardingCodecBuilder::new(
                        vec![NonZeroU64::new(1).unwrap()],
                        &data_type::string()
                    )
                    .array_to_bytes_codec(Arc::new(VlenBytesCodec::new()))
                    .build()
                ))
                .build_metadata()
                .is_err()
        );
        assert!(
            builder(data_type::string(), "")
                .subchunk_shape(vec![1])
                .array_to_bytes_codec(Arc::new(VlenBytesCodec::new()))
                .build_metadata()
                .is_err()
        );
        // But they are read
        let metadata: crate::array::ArrayMetadata = serde_json::from_str(
            r#"{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"string","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"chunk_key_encoding":{"name":"default"},"fill_value":"","codecs":[{"name":"vlen-bytes"}]}"#,
        )
        .unwrap();
        let store = Arc::new(zarrs_storage::store::MemoryStore::new());
        crate::array::Array::new_with_metadata(store, "/", metadata).unwrap();
    }

    #[test]
    fn array_builder() {
        let mut builder = ArrayBuilder::new(vec![8, 8], [2, 2], data_type::int8(), 0i8);

        // Coverage
        builder.shape(vec![8, 8]);
        builder.data_type(data_type::int8());
        builder.chunk_grid_metadata([2, 2]);
        builder.fill_value(0i8);

        builder.dimension_names(["y", "x"].into());

        let mut attributes = serde_json::Map::new();
        attributes.insert("key".to_string(), "value".into());
        builder.attributes(attributes.clone());

        let mut additional_fields = AdditionalFieldsV3::new();
        let additional_field = serde_json::Map::new();
        additional_fields.insert("key".to_string(), additional_field.into());
        builder.additional_fields(additional_fields.clone());

        builder.chunk_key_encoding(Arc::new(V2ChunkKeyEncoding::new_dot()));
        builder.chunk_key_encoding_default_separator(ChunkKeySeparator::Dot); // overrides previous
        let log_writer = Arc::new(std::sync::Mutex::new(std::io::stdout()));

        let storage = Arc::new(MemoryStore::new());
        let storage = Arc::new(UsageLogStorageAdapter::new(storage, log_writer, || {
            chrono::Utc::now().format("[%T%.3f] ").to_string()
        }));
        println!("{:?}", builder.build(storage.clone(), "/"));
        let array = builder.build(storage, "/").unwrap();
        assert_eq!(array.shape(), &[8, 8]);
        assert_eq!(*array.data_type(), data_type::int8());
        assert_eq!(array.chunk_grid_shape(), &vec![4, 4]);
        assert_eq!(array.fill_value(), &FillValue::from(0i8));
        assert_eq!(
            array.dimension_names(),
            &Some(vec![Some("y".to_string()), Some("x".to_string())])
        );
        assert_eq!(array.attributes(), &attributes);
        if let ArrayMetadata::V3(metadata) = array.metadata() {
            assert_eq!(metadata.additional_fields, additional_fields);
        }

        let builder2 = array.builder();
        assert_eq!(builder.data_type, builder2.data_type);
        assert_eq!(builder.fill_value, builder2.fill_value);
        assert_eq!(builder.attributes, builder2.attributes);
        assert_eq!(builder.dimension_names, builder2.dimension_names);
        assert_eq!(builder.additional_fields, builder2.additional_fields);
    }

    #[test]
    fn array_builder_invalid() {
        let storage = Arc::new(MemoryStore::new());
        // Invalid chunk shape
        let builder = ArrayBuilder::new(vec![8, 8], vec![2, 2, 2], data_type::int8(), 0i8);
        let err = builder.build(storage.clone(), "/").unwrap_err();
        assert!(matches!(
            err,
            ArrayCreateError::ChunkGridCreateError(
                ChunkGridCreateError::IncompatibleDimensionalityError(_)
            )
        ));
        // Invalid fill value, but okay when interpreted as fill value metadata
        let builder = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i16);
        assert!(builder.build(storage.clone(), "/").is_ok());
        // Strictly invalid fill value
        let builder = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), vec![0, 0]);
        assert!(builder.build(storage.clone(), "/").is_err());
        // Invalid dimension names
        let mut builder = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8);
        builder.dimension_names(["z", "y", "x"].into());
        assert!(builder.build(storage.clone(), "/").is_err());

        let mut builder = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8);
        builder.subchunk_shape(vec![0, 1]);
        let err = builder.build(storage, "/").unwrap_err();
        assert!(matches!(
            err,
            ArrayCreateError::ChunkGridCreateError(ChunkGridCreateError::Other(str)) if str.contains("`subchunk_shape` shape must have all non-zero elements")
        ));
    }

    #[test]
    fn array_builder_invalid_fill_value_metadata_error() {
        let storage = Arc::new(MemoryStore::new());
        // Use a fill value metadata that is incompatible with the data type
        let builder = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::string(), 123);
        let err = builder.build(storage, "/").unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid fill value metadata for data type `string`: 123"
        );
    }

    #[test]
    fn array_builder_invalid_fill_value_error() {
        let storage = Arc::new(MemoryStore::new());
        for fill_value in [vec![], vec![5], vec![5, 5, 5]] {
            let result = ArrayBuilder::new(
                vec![8],
                vec![4],
                data_type::raw_bits(2),
                FillValue::new(fill_value.clone()),
            )
            .build(storage.clone(), "/");
            assert!(
                matches!(result, Err(ArrayCreateError::InvalidFillValue { .. })),
                "{fill_value:?}: {result:?}",
            );
        }
    }

    #[test]
    fn array_builder_variants_array_shape() {
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new([8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new([8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new([8, 8].as_slice(), vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
    }

    #[test]
    fn array_builder_variants_data_type() {
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], "int8", 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], r#"{"name":"int8"}"#, 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            r#"{"name":"int8"}"#.to_string(),
            0i8,
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            r#"{"name":"int8", "configuration":{},"must_understand":true}"#,
            0i8,
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], MetadataV3::new("int8"), 0i8)
            .build_metadata()
            .unwrap();
    }

    #[test]
    fn array_builder_variants_chunk_grid() {
        assert!(
            ArrayBuilder::new(vec![8, 8], vec![0, 0], data_type::int8(), 0i8)
                .build_metadata()
                .is_err()
        );
        assert!(
            ArrayBuilder::new(vec![8, 8], "regular", data_type::int8(), 0i8)
                .build_metadata()
                .is_err()
        );
        assert!(
            ArrayBuilder::new(vec![8, 8], "{", data_type::int8(), 0i8)
                .build_metadata()
                .is_err()
        );
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [2, 2].as_slice(), data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        let nz2 = NonZeroU64::new(2).unwrap();
        ArrayBuilder::new(vec![8, 8], vec![nz2, nz2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [nz2, nz2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [nz2, nz2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], [nz2, nz2].as_slice(), data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            r#"{"name":"regular","configuration":{"chunk_shape":[2,2]}}"#,
            data_type::int8(),
            0i8,
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            r#"{"name":"regular","configuration":{"chunk_shape":[2,2]}}"#.to_string(),
            data_type::int8(),
            0i8,
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            MetadataV3::new_with_configuration(
                "regular",
                RegularChunkGridConfiguration {
                    chunk_shape: vec![NonZeroU64::new(2).unwrap(); 2],
                },
            ),
            data_type::int8(),
            0i8,
        )
        .build_metadata()
        .unwrap();

        let shared_grid = Arc::new(RegularChunkGrid::new(vec![4, 4], vec![nz2; 2]).unwrap());
        let mut builder =
            ArrayBuilder::new_with_chunk_grid(shared_grid.clone(), data_type::int8(), 0i8);
        assert_eq!(builder.build_metadata().unwrap().shape, [4, 4]);
        let grid = ChunkGrid::new(RegularChunkGrid::new(vec![8, 8], vec![nz2; 2]).unwrap());
        assert_eq!(
            builder
                .chunk_grid(grid.clone())
                .build_metadata()
                .unwrap()
                .shape,
            [8, 8]
        );
        let mut builder = ArrayBuilder::new_with_chunk_grid(grid, data_type::int8(), 0i8);
        assert_eq!(builder.build_metadata().unwrap().shape, [8, 8]);
        assert_eq!(
            builder
                .chunk_grid(shared_grid)
                .build_metadata()
                .unwrap()
                .shape,
            [4, 4]
        );
    }

    #[test]
    fn array_builder_unnamed_chunk_grid() {
        let inner_grid = Arc::new(
            RegularBoundedChunkGrid::new(vec![4], vec![NonZeroU64::new(2).unwrap()]).unwrap(),
        );
        let grid: ChunkGrid = Arc::new(RepeatChunkGrid::new(vec![2], inner_grid).unwrap());
        let assert_grid_error = |err| {
            assert!(matches!(
                err,
                ArrayCreateError::ChunkGridCreateError(ChunkGridCreateError::Other(ref message))
                    if message.contains("no Zarr V3 name")
            ));
        };
        let store = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new_with_chunk_grid(grid.clone(), data_type::uint8(), 0u8);
        assert_grid_error(builder.build_metadata().unwrap_err());
        builder.shape([12]).shape([16]);
        assert_grid_error(builder.build_metadata().unwrap_err());
        assert_grid_error(builder.build(store.clone(), "/").unwrap_err());
        assert_eq!(
            builder
                .chunk_grid_metadata([2])
                .build_metadata()
                .unwrap()
                .shape,
            [16]
        );

        // A runtime plugin can open an array whose grid has no serialization name.
        let name = "test_unnamed_chunk_grid";
        let mut metadata = ArrayBuilder::new([8], [2], data_type::uint8(), 0u8)
            .build_metadata()
            .unwrap();
        metadata.chunk_grid = MetadataV3::new(name);
        let handle = register_chunk_grid(ChunkGridRuntimePlugin::new(
            move |candidate| candidate == name,
            move |_, _| Ok(grid.clone()),
        ));
        let array = Array::new_with_metadata(store.clone(), "/", ArrayMetadata::V3(metadata));
        assert!(unregister_chunk_grid(&handle));
        let mut array = array.unwrap();

        let metadata = array.metadata().clone();
        assert_grid_error(array.set_shape(vec![12]).unwrap_err());
        assert_eq!(array.shape(), &[8]);
        assert_eq!(array.metadata(), &metadata);
        let mut builder = ArrayBuilder::from_array(&array);
        assert_grid_error(builder.build_metadata().unwrap_err());
        assert_grid_error(builder.build(store, "/").unwrap_err());
        assert_eq!(
            builder
                .chunk_grid_metadata([2])
                .build_metadata()
                .unwrap()
                .shape,
            [8]
        );
    }

    #[test]
    fn array_builder_variants_fill_value() {
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i8)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::int8(), 0i16)
            .build_metadata()
            .unwrap(); // 0i16 -> 0 metadata -> 0i8
        ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            data_type::int8(),
            FillValue::new(vec![0u8]),
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            data_type::int8(),
            FillValue::from(0u8),
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            data_type::int8(),
            FillValueMetadata::Number(serde_json::Number::from(0u8)),
        )
        .build_metadata()
        .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::float32(), f32::NAN)
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::float32(), "NaN")
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::float32(), "Infinity")
            .build_metadata()
            .unwrap();
        ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::float32(), "-Infinity")
            .build_metadata()
            .unwrap();
        let ab = ArrayBuilder::new(vec![8, 8], vec![2, 2], data_type::float32(), "0x7fc00000");
        assert_eq!(
            ab.build_metadata().unwrap().fill_value,
            FillValueMetadata::from("NaN")
        );
        let ab = ArrayBuilder::new(
            vec![8, 8],
            vec![2, 2],
            data_type::float32(),
            f32::from_bits(0x7fc0_0001),
        ); // non-standard NaN
        assert_eq!(
            ab.build_metadata().unwrap().fill_value,
            FillValueMetadata::from("0x7fc00001")
        );
    }

    fn array_builder_codec_specific_options_impl(
        write_order: crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder,
    ) {
        use crate::array::codec::array_to_bytes::sharding::ShardingCodecOptions;
        use zarrs_codec::CodecSpecificOptions;

        let storage = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new(vec![8, 8], [2, 2], data_type::int8(), 0i8);
        builder.subchunk_shape(Some(vec![1, 1]));
        builder.codec_specific_options(
            CodecSpecificOptions::default().with_option(
                ShardingCodecOptions::default().with_subchunk_write_order(write_order),
            ),
        );
        let array = builder.build(storage, "/").unwrap();

        let codecs = array.codecs_bound();
        let sharding = codecs
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
            .expect("expected ShardingCodec");
        assert!(
            matches!(sharding.options.subchunk_write_order(), o if std::mem::discriminant(&o) == std::mem::discriminant(&write_order)),
            "expected {write_order:?}, got {:?}",
            sharding.options.subchunk_write_order()
        );
    }

    #[test]
    fn array_builder_codec_specific_options_c() {
        use crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder;
        array_builder_codec_specific_options_impl(SubchunkWriteOrder::C);
    }

    #[test]
    fn array_builder_codec_specific_options_lexicographic() {
        use crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder;
        array_builder_codec_specific_options_impl(SubchunkWriteOrder::Lexicographic);
    }

    #[test]
    fn array_builder_codec_specific_options_morton() {
        use crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder;
        array_builder_codec_specific_options_impl(SubchunkWriteOrder::Morton);
    }

    #[test]
    fn array_builder_codec_specific_options_colexicographic() {
        use crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder;
        array_builder_codec_specific_options_impl(SubchunkWriteOrder::Colexicographic);
    }

    #[test]
    fn array_builder_from_array_retains_codec_specific_options() {
        use crate::array::codec::array_to_bytes::sharding::{
            ShardingCodecOptions, SubchunkWriteOrder,
        };
        use zarrs_codec::CodecSpecificOptions;

        let mut builder = ArrayBuilder::new(vec![8], [4], data_type::int8(), 0i8);
        builder.subchunk_shape(vec![2]).codec_specific_options(
            CodecSpecificOptions::default().with_option(
                ShardingCodecOptions::default()
                    .with_subchunk_write_order(SubchunkWriteOrder::Lexicographic),
            ),
        );
        let array = builder.build(Arc::new(MemoryStore::new()), "/").unwrap();
        let array = ArrayBuilder::from_array(&array)
            .build(Arc::new(MemoryStore::new()), "/")
            .unwrap();
        assert!(matches!(
            array
                .codec_specific_options()
                .get_option::<ShardingCodecOptions>()
                .map(ShardingCodecOptions::subchunk_write_order),
            Some(SubchunkWriteOrder::Lexicographic)
        ));
    }

    #[test]
    fn array_builder_codec_specific_options_nested() {
        use crate::array::codec::array_to_bytes::sharding::{
            ShardingCodecBuilder, ShardingCodecOptions, SubchunkWriteOrder,
        };
        use zarrs_codec::CodecSpecificOptions;

        // Nested sharding, wrapped in a codec chain used as the array-to-bytes codec
        let inner_sharding =
            ShardingCodecBuilder::new(vec![NonZeroU64::new(1).unwrap(); 2], &data_type::int8())
                .build_arc();
        let outer_sharding =
            ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::int8())
                .array_to_bytes_codec(inner_sharding)
                .build_arc();
        let codec_chain = Arc::new(CodecChain::new(vec![], outer_sharding, vec![]));

        let mut builder = ArrayBuilder::new(vec![8, 8], [4, 4], data_type::int8(), 0i8);
        builder
            .array_to_bytes_codec(codec_chain)
            .codec_specific_options(
                CodecSpecificOptions::default().with_option(
                    ShardingCodecOptions::default()
                        .with_subchunk_write_order(SubchunkWriteOrder::Lexicographic),
                ),
            );
        let array = builder.build(Arc::new(MemoryStore::new()), "/").unwrap();

        let codecs = array.codecs_bound();
        let outer = codecs
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<CodecChainBound>()
            .expect("expected CodecChain")
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
            .expect("expected ShardingCodec");
        let inner = outer
            .inner_codecs
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
            .expect("expected ShardingCodec");
        for sharding in [outer, inner] {
            assert!(matches!(
                sharding.options.subchunk_write_order(),
                SubchunkWriteOrder::Lexicographic
            ));
        }
    }

    #[cfg(feature = "zstd")]
    fn array_builder_codec_options_preserved_from_codec_object_impl(
        write_order: crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder,
    ) {
        use crate::array::codec::ZstdCodec;
        use crate::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
        use crate::array::{ArraySubset, Resources};

        const SHAPE: [u64; 2] = [4, 4];
        const SHARD_SHAPE: [u64; 2] = [2, 2];
        const CHUNK_SHAPE: [u64; 2] = [1, 1];

        let chunk_shape: ChunkShape = CHUNK_SHAPE
            .iter()
            .map(|&x| NonZeroU64::new(x).unwrap())
            .collect();
        let mut codec_builder = ShardingCodecBuilder::new(chunk_shape, &data_type::float64());
        codec_builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(5, false))]);
        let codec = Arc::new(codec_builder.build().with_subchunk_write_order(write_order));

        let storage = Arc::new(MemoryStore::new());
        // Intentionally do NOT call builder.codec_specific_options()
        let array = ArrayBuilder::new(
            SHAPE.to_vec(),
            SHARD_SHAPE.to_vec(),
            data_type::float64(),
            0.0f64,
        )
        .array_to_bytes_codec(codec)
        .build(storage, "/")
        .unwrap();

        // Verify the option was preserved through build()
        let codecs = array.codecs_bound();
        let sharding = codecs
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
            .expect("expected ShardingCodec");
        assert!(
            matches!(sharding.options.subchunk_write_order(), o if std::mem::discriminant(&o) == std::mem::discriminant(&write_order)),
            "expected {write_order:?}, got {:?}",
            sharding.options.subchunk_write_order()
        );

        array.store_metadata().unwrap();

        let total_elements = SHAPE.iter().product::<u64>() as usize;
        let data: Vec<f64> = (0..total_elements).map(|x| x as f64).collect();
        array
            .store_array_subset(
                &ArraySubset::new_with_shape(SHAPE),
                data.as_slice(),
                &Resources::default(),
            )
            .unwrap();

        let read_data = array
            .retrieve_array_subset::<Vec<f64>>(
                &ArraySubset::new_with_shape(SHAPE),
                &Resources::default(),
            )
            .unwrap();
        assert_eq!(data, read_data);
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn array_builder_codec_options_preserved_from_codec_object_lexicographic() {
        use crate::array::codec::array_to_bytes::sharding::SubchunkWriteOrder;
        array_builder_codec_options_preserved_from_codec_object_impl(
            SubchunkWriteOrder::Lexicographic,
        );
    }
}
