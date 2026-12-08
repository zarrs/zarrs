use inherent::inherent;
use zarrs_codec::ArrayToBytesCodecTraits;

use crate::array::ChunkGridExt;
use crate::array::chunk_grid::chunk_grid_metadata;

use super::{
    Arc, Array, ArrayCreateError, ArrayMetadata, ArrayMetadataOptions, ArrayMutOps, ArrayShape,
    ChunkGrid, CodecCreateError, CodecOptions, CodecSpecificOptions, DimensionName, ElementOrder,
    MetadataEraseVersion,
};

#[inherent]
impl<TStorage: ?Sized> ArrayMutOps for Array<TStorage> {
    pub fn set_codec_options(&mut self, codec_options: CodecOptions) -> &mut Self {
        self.codec_options = codec_options;
        self
    }

    /// Rebind the codec chain with codec-specific options.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the codec chain cannot be rebound.
    pub fn set_codec_specific_options(
        &mut self,
        opts: &CodecSpecificOptions,
    ) -> Result<&mut Self, CodecCreateError> {
        let codecs_bound = self.codecs.with_context(
            self.data_type.clone(),
            Some(self.fill_value.clone()),
            opts,
        )?;
        let (subchunk_grids, subchunk_codecs) = match codecs_bound.as_subchunking() {
            Some(codec) => (
                codec
                    .decoded_subchunk_grids((&self.chunk_grid).into())
                    .map_err(|err| CodecCreateError::from(err.to_string()))?,
                codec.subchunk_codecs(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        self.codecs_bound = codecs_bound;
        self.subchunk_grids = subchunk_grids;
        self.subchunk_codecs = subchunk_codecs;
        self.codec_specific_options = opts.clone();
        Ok(self)
    }

    pub fn set_element_order(&mut self, element_order: ElementOrder) -> &mut Self {
        self.element_order = element_order;
        self
    }

    pub fn set_metadata_options(&mut self, metadata_options: ArrayMetadataOptions) -> &mut Self {
        self.metadata_options = metadata_options;
        self
    }

    pub fn set_metadata_erase_version(
        &mut self,
        metadata_erase_version: MetadataEraseVersion,
    ) -> &mut Self {
        self.metadata_erase_version = metadata_erase_version;
        self
    }

    #[allow(clippy::missing_errors_doc)]
    pub fn set_shape(&mut self, array_shape: ArrayShape) -> Result<&mut Self, ArrayCreateError> {
        // The dimensionality of an array is fixed once it exists. Most chunk grids would reject
        // this anyway, but not with a consistent error. Checked before any mutation.
        if array_shape.len() != self.dimensionality() {
            return Err(ArrayCreateError::ChangedDimensionality(
                array_shape.len(),
                self.dimensionality(),
            ));
        }

        let chunk_grid_metadata = chunk_grid_metadata(self.chunk_grid.as_ref())?;
        let chunk_grid = ChunkGrid::from_metadata(&chunk_grid_metadata, &array_shape)?;
        let subchunk_grids = self
            .codecs_bound
            .as_subchunking()
            .map(|codec| codec.decoded_subchunk_grids((&chunk_grid).into()))
            .transpose()?
            .unwrap_or_default();
        self.chunk_grid = chunk_grid;
        self.subchunk_grids = subchunk_grids;
        match Arc::make_mut(&mut self.metadata) {
            ArrayMetadata::V3(metadata) => {
                metadata.shape = array_shape;
            }
            ArrayMetadata::V2(metadata) => {
                metadata.shape = array_shape;
            }
        }
        Ok(self)
    }

    /// Set the dimension names.
    ///
    /// # Errors
    /// Returns an [`ArrayCreateError`] if `dimension_names` is `Some` and its length does not
    /// match the array dimensionality.
    pub fn set_dimension_names(
        &mut self,
        dimension_names: Option<Vec<DimensionName>>,
    ) -> Result<&mut Self, ArrayCreateError> {
        // Matches the validation performed when an array is created
        if let Some(dimension_names) = &dimension_names
            && dimension_names.len() != self.dimensionality()
        {
            return Err(ArrayCreateError::InvalidDimensionNames(
                dimension_names.len(),
                self.dimensionality(),
            ));
        }

        // Write through to the metadata document, otherwise `store_metadata` would not see the
        // change. Zarr V2 metadata has no dimension names field; they are carried into the
        // converted metadata by `metadata_opt` when it converts to Zarr V3.
        if let ArrayMetadata::V3(metadata) = Arc::make_mut(&mut self.metadata) {
            metadata.dimension_names.clone_from(&dimension_names);
        }
        self.dimension_names = dimension_names;
        Ok(self)
    }

    pub fn attributes_mut(&mut self) -> &mut serde_json::Map<String, serde_json::Value> {
        match Arc::make_mut(&mut self.metadata) {
            ArrayMetadata::V3(metadata) => &mut metadata.attributes,
            ArrayMetadata::V2(metadata) => &mut metadata.attributes,
        }
    }
}
