use inherent::inherent;
use zarrs_codec::ArrayToBytesCodec;

use super::super::{
    chunk_grid_default_name, chunk_key_encoding_default_name, codec_default_name, data_type,
    storage_transformer_default_name,
};
use super::array_ops::maybe_regular_chunk_grid_shape;
use super::{
    Arc, Array, ArrayBuilder, ArrayError, ArrayIndices, ArrayMetadata, ArrayMetadataOptions,
    ArrayOps, ArrayShape, ArraySubset, ArraySubsetTraits, ChunkGrid, ChunkGridDecodedRef,
    ChunkKeyEncoding, ChunkShape, CodecChain, CodecChainBound, CodecOptions, CodecSpecificOptions,
    DataType, DimensionName, ElementOrder, FillValue, IncompatibleDimensionalityError,
    MetadataEraseVersion, NodePath, ResolveArraySubset, StorageTransformerChain, StoreKey,
};
use crate::array::chunk_key_encoding::chunk_store_key_path;
use crate::config::MetadataConvertVersion;
use crate::convert::array_metadata_v2_to_v3;
use zarrs_codec::ChunkGridDecoded;
use zarrs_metadata::v2::DataTypeMetadataV2;
use zarrs_metadata::v3::MetadataV3;
use zarrs_plugin::ZarrVersion;

#[inherent]
impl<TStorage: ?Sized> ArrayOps for Array<TStorage> {
    type Storage = TStorage;

    #[allow(clippy::must_use_candidate)]
    pub fn storage(&self) -> Arc<TStorage> {
        self.storage.clone()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn path(&self) -> &NodePath {
        &self.path
    }

    #[allow(clippy::must_use_candidate)]
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    #[allow(clippy::must_use_candidate)]
    pub fn fill_value(&self) -> &FillValue {
        &self.fill_value
    }

    #[allow(clippy::must_use_candidate)]
    pub fn shape(&self) -> &[u64] {
        self.chunk_grid().array_shape()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn dimensionality(&self) -> usize {
        self.shape().len()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn dimension_names(&self) -> &Option<Vec<DimensionName>> {
        &self.dimension_names
    }

    #[allow(clippy::must_use_candidate)]
    pub fn attributes(&self) -> &serde_json::Map<String, serde_json::Value> {
        match &*self.metadata {
            ArrayMetadata::V3(metadata) => &metadata.attributes,
            ArrayMetadata::V2(metadata) => &metadata.attributes,
        }
    }

    #[allow(clippy::must_use_candidate)]
    pub fn codecs(&self) -> Arc<CodecChain> {
        self.codecs.clone()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn codecs_bound(&self) -> Arc<CodecChainBound> {
        self.codecs_bound.clone()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn chunk_grid(&self) -> &ChunkGrid {
        &self.chunk_grid
    }

    #[allow(clippy::must_use_candidate)]
    pub fn chunk_key_encoding(&self) -> &ChunkKeyEncoding {
        &self.chunk_key_encoding
    }

    #[allow(clippy::must_use_candidate)]
    pub fn storage_transformers(&self) -> &StorageTransformerChain {
        &self.storage_transformers
    }

    #[allow(clippy::must_use_candidate)]
    pub fn metadata(&self) -> &ArrayMetadata {
        &self.metadata
    }

    #[allow(clippy::must_use_candidate, clippy::too_many_lines)]
    pub fn metadata_opt(&self) -> ArrayMetadata {
        use ArrayMetadata as AM;
        use MetadataConvertVersion as V;

        let options = self.metadata_options();
        // Deliberately clone the metadata document, not only the `Arc` handle: the returned
        // metadata has the requested options applied without changing the array.
        let mut metadata = (*self.metadata).clone();

        // Attribute manipulation
        if options.include_zarrs_metadata() {
            #[derive(serde::Serialize)]
            struct ZarrsMetadata {
                description: String,
                repository: String,
                version: String,
            }
            let zarrs_metadata = ZarrsMetadata {
                description: "This array was created with zarrs".to_string(),
                repository: env!("CARGO_PKG_REPOSITORY").to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let attributes = match &mut metadata {
                AM::V3(metadata) => &mut metadata.attributes,
                AM::V2(metadata) => &mut metadata.attributes,
            };
            attributes.insert("_zarrs".to_string(), unsafe {
                serde_json::to_value(zarrs_metadata).unwrap_unchecked()
            });
        }

        // Convert version
        let mut metadata = match (metadata, options.metadata_convert_version()) {
            (AM::V3(metadata), V::Default | V::V3) => ArrayMetadata::V3(metadata),
            (AM::V2(metadata), V::Default) => ArrayMetadata::V2(metadata),
            (AM::V2(metadata), V::V3) => {
                let mut metadata = array_metadata_v2_to_v3(&metadata)
                    .expect("conversion succeeded on array creation");
                // Zarr V2 metadata has no dimension names to convert, so take the array's. They
                // are only representable once converted to Zarr V3.
                metadata.dimension_names.clone_from(&self.dimension_names);
                AM::V3(metadata)
            }
        };

        // Write codecs and storage transformers as objects with a `configuration` (even if empty), as
        // Zarr 3.0 implementations reject short-hand names and zarr-python requires a `configuration`
        // for `numcodecs.*` codecs (see `MetadataV3`)
        if let AM::V3(metadata) = &mut metadata {
            for metadata in metadata
                .codecs
                .iter_mut()
                .chain(&mut metadata.storage_transformers)
            {
                if metadata.configuration().is_none() {
                    *metadata =
                        MetadataV3::new_with_configuration(metadata.name(), serde_json::Map::new())
                            .with_must_understand(metadata.must_understand());
                }
            }
        }

        // Convert aliased extension names
        if options.convert_aliased_extension_names() {
            match &mut metadata {
                AM::V3(metadata) => {
                    // Codecs
                    for codec in &mut metadata.codecs {
                        let name = codec_default_name(codec, ZarrVersion::V3).into_owned();
                        codec.set_name(name);
                    }
                    // Data type
                    {
                        let name =
                            data_type::data_type_v3_default_name(&metadata.data_type).into_owned();
                        metadata.data_type.set_name(name);
                    }
                    // Chunk grid
                    {
                        let array_shape: ArrayShape = metadata.shape.clone();
                        let name = chunk_grid_default_name(
                            &metadata.chunk_grid,
                            &array_shape,
                            ZarrVersion::V3,
                        )
                        .into_owned();
                        metadata.chunk_grid.set_name(name);
                    }
                    // Chunk key encoding
                    {
                        let name = chunk_key_encoding_default_name(
                            &metadata.chunk_key_encoding,
                            ZarrVersion::V3,
                        )
                        .into_owned();
                        metadata.chunk_key_encoding.set_name(name);
                    }
                    // Storage transformers
                    for transformer in &mut metadata.storage_transformers {
                        let name = storage_transformer_default_name(
                            transformer,
                            &self.path,
                            ZarrVersion::V3,
                        )
                        .into_owned();
                        transformer.set_name(name);
                    }
                }
                AM::V2(metadata) => {
                    if let Some(filters) = &mut metadata.filters {
                        for filter in filters {
                            let filter_metadata = MetadataV3::new_with_serializable_configuration(
                                filter.id().to_string(),
                                filter.configuration(),
                            )
                            .unwrap_or_else(|_| MetadataV3::new(filter.id()));
                            let name =
                                codec_default_name(&filter_metadata, ZarrVersion::V2).into_owned();
                            filter.set_id(name);
                        }
                    }
                    if let Some(compressor) = &mut metadata.compressor {
                        let compressor_metadata = MetadataV3::new_with_serializable_configuration(
                            compressor.id().to_string(),
                            compressor.configuration(),
                        )
                        .unwrap_or_else(|_| MetadataV3::new(compressor.id()));
                        let name =
                            codec_default_name(&compressor_metadata, ZarrVersion::V2).into_owned();
                        compressor.set_id(name);
                    }
                    match &mut metadata.dtype {
                        DataTypeMetadataV2::Simple(dtype) => {
                            *dtype = data_type::data_type_v2_default_name(dtype).into_owned();
                        }
                        DataTypeMetadataV2::Structured(_) => {
                            // FIXME: structured data type support
                        }
                    }
                }
            }
        }

        metadata
    }

    #[allow(clippy::must_use_candidate)]
    pub fn builder(&self) -> ArrayBuilder {
        ArrayBuilder::from_array(self)
    }

    #[allow(clippy::must_use_candidate)]
    pub fn codec_options(&self) -> &CodecOptions {
        &self.codec_options
    }

    #[allow(clippy::must_use_candidate)]
    pub fn codec_specific_options(&self) -> &CodecSpecificOptions {
        &self.codec_specific_options
    }

    #[allow(clippy::must_use_candidate)]
    pub fn metadata_options(&self) -> &ArrayMetadataOptions {
        &self.metadata_options
    }

    #[allow(clippy::must_use_candidate)]
    pub fn metadata_erase_version(&self) -> MetadataEraseVersion {
        self.metadata_erase_version
    }

    #[allow(clippy::must_use_candidate)]
    pub fn element_order(&self) -> ElementOrder {
        self.element_order
    }

    #[allow(clippy::must_use_candidate, clippy::return_self_not_must_use)]
    pub fn with_codec_options(&self, codec_options: CodecOptions) -> Self {
        let mut array = self.clone();
        array.codec_options = codec_options;
        array
    }

    #[allow(clippy::must_use_candidate, clippy::return_self_not_must_use)]
    pub fn with_metadata_options(&self, metadata_options: ArrayMetadataOptions) -> Self {
        let mut array = self.clone();
        array.metadata_options = metadata_options;
        array
    }

    #[allow(clippy::must_use_candidate, clippy::return_self_not_must_use)]
    pub fn with_metadata_erase_version(
        &self,
        metadata_erase_version: MetadataEraseVersion,
    ) -> Self {
        let mut array = self.clone();
        array.metadata_erase_version = metadata_erase_version;
        array
    }

    #[allow(clippy::must_use_candidate, clippy::return_self_not_must_use)]
    pub fn with_element_order(&self, element_order: ElementOrder) -> Self {
        let mut array = self.clone();
        array.element_order = element_order;
        array
    }

    #[allow(clippy::must_use_candidate)]
    pub fn chunk_grid_shape(&self) -> &[u64] {
        self.chunk_grid().grid_shape()
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_shape(&self) -> Option<ChunkShape> {
        self.subchunk_shape_at_level(0)
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_shape_at_level(&self, level: usize) -> Option<ChunkShape> {
        self.subchunk_grid_at_level(level)
            .as_chunk_grid()
            .and_then(maybe_regular_chunk_grid_shape)
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_grid(&self) -> ChunkGridDecodedRef<'_> {
        self.subchunk_grid_at_level(0)
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_grids(&self) -> &[ChunkGridDecoded] {
        &self.subchunk_grids
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_grid_at_level(&self, level: usize) -> ChunkGridDecodedRef<'_> {
        self.subchunk_grids
            .get(level)
            .map_or(ChunkGridDecodedRef::None, Into::into)
    }

    #[must_use]
    pub fn subchunk_codec(&self) -> Option<&ArrayToBytesCodec>;

    #[allow(clippy::must_use_candidate)]
    pub fn subchunk_codecs(&self) -> &[ArrayToBytesCodec] {
        &self.subchunk_codecs
    }

    #[must_use]
    pub fn subchunk_codec_at_level(&self, level: usize) -> Option<&ArrayToBytesCodec>;

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_key(&self, chunk_indices: &[u64]) -> Result<StoreKey, ArrayError> {
        if chunk_indices.len() != self.dimensionality() {
            return Err(ArrayError::InvalidChunkGridIndicesError(
                chunk_indices.to_vec(),
            ));
        }
        Ok(StoreKey::new(chunk_store_key_path(
            self.path(),
            &self.chunk_key_encoding,
            chunk_indices,
        )?)?)
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_origin(&self, chunk_indices: &[u64]) -> Result<ArrayIndices, ArrayError> {
        self.chunk_grid()
            .chunk_origin(chunk_indices)
            .map_err(|_| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))?
            .ok_or_else(|| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_shape(&self, chunk_indices: &[u64]) -> Result<ChunkShape, ArrayError> {
        self.chunk_grid()
            .chunk_shape(chunk_indices)
            .map_err(|_| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))?
            .ok_or_else(|| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_shape_usize(&self, chunk_indices: &[u64]) -> Result<Vec<usize>, ArrayError> {
        Ok(self
            .chunk_shape(chunk_indices)?
            .iter()
            .map(|d| usize::try_from(d.get()).unwrap())
            .collect())
    }

    #[allow(clippy::must_use_candidate)]
    pub fn subset_all(&self) -> ArraySubset {
        ArraySubset::new_with_shape(self.shape())
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_subset(&self, chunk_indices: &[u64]) -> Result<ArraySubset, ArrayError> {
        self.chunk_grid()
            .subset(chunk_indices)
            .map_err(|_| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))?
            .ok_or_else(|| ArrayError::InvalidChunkGridIndicesError(chunk_indices.to_vec()))
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunk_subset_bounded(&self, chunk_indices: &[u64]) -> Result<ArraySubset, ArrayError> {
        let chunk_subset = self.chunk_subset(chunk_indices)?;
        Ok(chunk_subset.bound(self.shape())?)
    }

    #[allow(clippy::missing_errors_doc, clippy::similar_names)]
    pub fn chunks_subset(
        &self,
        chunks: &dyn ResolveArraySubset,
    ) -> Result<ArraySubset, ArrayError> {
        let chunks: &dyn ArraySubsetTraits =
            &*chunks.resolve_array_subset(self.chunk_grid_shape())?;
        if let Some(end) = chunks.end_inc() {
            let chunk0 = self.chunk_subset(&chunks.start())?;
            let chunk1 = self.chunk_subset(&end)?;
            let start = chunk0.start().to_vec();
            let end = chunk1.end_exc();
            ArraySubset::new_with_start_end_exc(start, end).map_err(std::convert::Into::into)
        } else if chunks.dimensionality() != self.dimensionality() {
            Err(IncompatibleDimensionalityError::new(
                chunks.dimensionality(),
                self.dimensionality(),
            )
            .into())
        } else {
            Ok(ArraySubset::new_empty(chunks.dimensionality()))
        }
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunks_subset_bounded(
        &self,
        chunks: &dyn ResolveArraySubset,
    ) -> Result<ArraySubset, ArrayError> {
        let chunks_subset = self.chunks_subset(chunks)?;
        Ok(chunks_subset.bound(self.shape())?)
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn chunks_in_array_subset(
        &self,
        array_subset: &dyn ResolveArraySubset,
    ) -> Result<Option<ArraySubset>, IncompatibleDimensionalityError> {
        let array_subset = array_subset.resolve_array_subset(self.shape())?;
        self.chunk_grid.chunks_in_array_subset(&*array_subset)
    }
}
