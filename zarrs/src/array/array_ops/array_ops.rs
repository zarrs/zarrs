use super::{
    Arc, ArrayBuilder, ArrayError, ArrayIndices, ArrayMetadata, ArrayMetadataOptions, ArraySubset,
    ChunkGrid, ChunkGridDecoded, ChunkGridDecodedRef, ChunkKeyEncoding, ChunkShape, CodecChain,
    CodecChainBound, CodecOptions, CodecSpecificOptions, DataType, DimensionName, ElementOrder,
    FillValue, IncompatibleDimensionalityError, MetadataEraseVersion, NodePath, ResolveArraySubset,
    StorageTransformerChain, StoreKey,
};
#[cfg(doc)]
use super::{Array, ArrayMutOps};
use zarrs_codec::ArrayToBytesCodec;
#[cfg(doc)]
use zarrs_codec::ArrayToBytesCodecSubchunkingTraits;

/// Core array operations.
pub trait ArrayOps {
    /// The backing storage type.
    type Storage: ?Sized;

    /// Get the underlying storage backing the array.
    fn storage(&self) -> Arc<Self::Storage>;

    /// Get the node path.
    fn path(&self) -> &NodePath;

    /// Get the data type.
    fn data_type(&self) -> &DataType;

    /// Get the fill value.
    fn fill_value(&self) -> &FillValue;

    /// Get the array shape.
    fn shape(&self) -> &[u64];

    /// Get the array dimensionality.
    fn dimensionality(&self) -> usize;

    /// Get the dimension names.
    ///
    /// Dimension names are part of Zarr V3 array metadata (`dimension_names`).
    /// Zarr V2 has no dimension names, so this is `None` for a Zarr V2 array unless set with [`ArrayMutOps::set_dimension_names`].
    /// Names set on a Zarr V2 array are not persisted: they are only serialised if the array is migrated to Zarr V3 (with [`Array::to_v3`] or [`MetadataConvertVersion::V3`](crate::config::MetadataConvertVersion::V3)).
    ///
    /// # Zarr V2 conventions
    /// Some conventions store Zarr V2 dimension names in attributes.
    /// `zarrs` does not interpret them.
    /// - [`xarray`](https://docs.xarray.dev/en/stable/internals/zarr-encoding-spec.html): the `_ARRAY_DIMENSIONS` array attribute is a list of names, one per dimension.
    /// - [OME-NGFF/OME-Zarr](https://ngff.openmicroscopy.org/) images describe axes in the `multiscales` attribute of the image group rather than on each array:
    ///   - 0.1 and 0.2: image arrays are 5D with the order `t`, `c`, `z`, `y`, `x`.
    ///   - 0.3: `axes` is a list of names from `t`, `c`, `z`, `y`, `x`, also repeated in the group's `_ARRAY_DIMENSIONS` attribute.
    ///   - 0.4: `axes` is a list of objects, each with a `name`.
    ///   - 0.5 (Zarr V3) requires each array's `dimension_names` to match the `axes` names.
    ///
    /// To migrate a Zarr V2 array that follows the `xarray` convention to Zarr V3, move `_ARRAY_DIMENSIONS` into the dimension names.
    /// This matches what `xarray` writes for Zarr V3 arrays.
    /// ```rust,no_run
    /// # use std::sync::Arc;
    /// # use zarrs::array::{Array, ArrayMutOps};
    /// # let store = Arc::new(zarrs::storage::store::MemoryStore::new());
    /// let mut array = Array::open(store, "/temperature")?.to_v3()?;
    /// if let Some(names) = array.attributes_mut().remove("_ARRAY_DIMENSIONS") {
    ///     let names: Vec<Option<String>> = serde_json::from_value(names)?;
    ///     array.set_dimension_names(Some(names))?;
    /// }
    /// array.store_metadata()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn dimension_names(&self) -> &Option<Vec<DimensionName>>;

    /// Get the attributes.
    fn attributes(&self) -> &serde_json::Map<String, serde_json::Value>;

    /// Get the codecs.
    fn codecs(&self) -> Arc<CodecChain>;

    /// Get the codecs bound to the array data type and fill value.
    fn codecs_bound(&self) -> Arc<CodecChainBound>;

    /// Get the chunk grid.
    fn chunk_grid(&self) -> &ChunkGrid;

    /// Get the chunk key encoding.
    fn chunk_key_encoding(&self) -> &ChunkKeyEncoding;

    /// Get the storage transformers.
    fn storage_transformers(&self) -> &StorageTransformerChain;

    /// Return the underlying array metadata.
    fn metadata(&self) -> &ArrayMetadata;

    /// Return the array metadata in the form that [`Array::store_metadata`] writes.
    ///
    /// Unlike [`metadata`](ArrayOps::metadata), which borrows the metadata as it was stored or
    /// constructed, this applies [`metadata_options`](ArrayOps::metadata_options): it may inject
    /// `zarrs` provenance attributes, convert between Zarr versions, and rewrite aliased
    /// extension names.
    fn metadata_opt(&self) -> ArrayMetadata;

    /// Create an array builder matching the parameters of this array.
    fn builder(&self) -> ArrayBuilder;

    /// Get the codec options used by the array operations.
    ///
    /// Override them with [`with_codec_options`](ArrayOps::with_codec_options), or
    /// [`ArrayMutOps::set_codec_options`] where the array is owned.
    fn codec_options(&self) -> &CodecOptions;

    /// Get the codec-specific options the codec chain is bound with.
    ///
    /// Override them with [`Array::with_codec_specific_options`], or
    /// [`ArrayMutOps::set_codec_specific_options`] where the array is owned.
    fn codec_specific_options(&self) -> &CodecSpecificOptions;

    /// Get the array metadata options used by the array operations.
    ///
    /// Override them with [`with_metadata_options`](ArrayOps::with_metadata_options), or
    /// [`ArrayMutOps::set_metadata_options`] where the array is owned.
    fn metadata_options(&self) -> &ArrayMetadataOptions;

    /// Get the metadata erase version used by the array operations.
    ///
    /// Override it with
    /// [`with_metadata_erase_version`](ArrayOps::with_metadata_erase_version), or
    /// [`ArrayMutOps::set_metadata_erase_version`] where the array is owned.
    fn metadata_erase_version(&self) -> MetadataEraseVersion;

    /// Get the order of the elements that array operations decode into and encode from.
    ///
    /// The default is [`ElementOrder::C`].
    /// Generic `retrieve_*` methods return elements in this order, and `store_*` methods take elements in this order (or reorder them, for inputs with a layout of their own like `ndarray` arrays).
    /// It does not apply to `_into` methods, where the output target has its own layout, or to the order of the elements in encoded chunks, which is set by codecs (e.g. `transpose`).
    ///
    /// Override it with [`with_element_order`](ArrayOps::with_element_order), or
    /// [`ArrayMutOps::set_element_order`] where the array is owned.
    fn element_order(&self) -> ElementOrder;

    /// Return this array configured to use `codec_options` for its operations.
    ///
    /// Prefer deriving once and reusing the result over deriving per operation.
    #[must_use]
    fn with_codec_options(&self, codec_options: CodecOptions) -> Self
    where
        Self: Sized;

    /// Return this array configured to use `metadata_options` for its operations.
    #[must_use]
    fn with_metadata_options(&self, metadata_options: ArrayMetadataOptions) -> Self
    where
        Self: Sized;

    /// Return this array configured to use `metadata_erase_version` for its operations.
    #[must_use]
    fn with_metadata_erase_version(&self, metadata_erase_version: MetadataEraseVersion) -> Self
    where
        Self: Sized;

    /// Return this array configured to decode into and encode from elements in `element_order`.
    #[must_use]
    fn with_element_order(&self, element_order: ElementOrder) -> Self
    where
        Self: Sized;

    /// Return the shape of the chunk grid (i.e., the number of chunks).
    fn chunk_grid_shape(&self) -> &[u64];

    /// Return the level-zero subchunk shape if its grid has a regular chunk shape.
    ///
    /// Returns [`None`] if the array does not expose subchunks, or if the
    /// resolved subchunk grid has varying edge lengths.
    #[must_use]
    fn subchunk_shape(&self) -> Option<ChunkShape>;

    /// Return the subchunk shape at `level` if its grid has a regular chunk shape.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    #[must_use]
    fn subchunk_shape_at_level(&self, level: usize) -> Option<ChunkShape>;

    /// Retrieve the level-zero subchunk grid.
    ///
    /// Returns [`ChunkGridDecodedRef::None`] if the array does not expose subchunks, or
    /// [`ChunkGridDecodedRef::ChunkLocal`] if a grid is only resolvable per chunk via
    /// [`local_subchunk_grid`](crate::array::SyncArrayReadOps::local_subchunk_grid).
    /// Use [`as_chunk_grid`](ChunkGridDecodedRef::as_chunk_grid) to get the grid if it is
    /// resolvable for the whole array.
    #[must_use]
    fn subchunk_grid(&self) -> ChunkGridDecodedRef<'_>;

    /// Return the subchunk grid levels exposed by the codec hierarchy, outermost first.
    ///
    /// This includes levels that cannot be resolved globally.
    #[must_use]
    fn subchunk_grids(&self) -> &[ChunkGridDecoded];

    /// Return the subchunk grid at `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    /// Returns [`ChunkGridDecodedRef::None`] if `level` is beyond the subchunk grid hierarchy.
    #[must_use]
    fn subchunk_grid_at_level(&self, level: usize) -> ChunkGridDecodedRef<'_>;

    /// Return the level-zero subchunk codec, if any.
    ///
    /// Returns [`None`] if the array does not expose subchunks.
    /// See [`subchunk_codecs`](Self::subchunk_codecs).
    #[must_use]
    fn subchunk_codec(&self) -> Option<&ArrayToBytesCodec> {
        self.subchunk_codec_at_level(0)
    }

    /// Return the subchunk codecs for each level of [`subchunk_grids`](Self::subchunk_grids), outermost first.
    ///
    /// Each codec encodes and decodes subchunks in the input domain of the subchunking codec at
    /// that level; see [`ArrayToBytesCodecSubchunkingTraits::subchunk_codecs`].
    #[must_use]
    fn subchunk_codecs(&self) -> &[ArrayToBytesCodec];

    /// Return the subchunk codec at `level`, if any.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    /// Returns [`None`] if `level` is beyond the subchunk grid hierarchy.
    /// See [`subchunk_codecs`](Self::subchunk_codecs).
    #[must_use]
    fn subchunk_codec_at_level(&self, level: usize) -> Option<&ArrayToBytesCodec> {
        self.subchunk_codecs().get(level)
    }

    /// Return the store key of the chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if `chunk_indices` do not match the
    /// dimensionality of the array, [`ArrayError::ChunkKeyEncodingError`] if the chunk key
    /// encoding cannot encode `chunk_indices`, or [`ArrayError::InvalidStoreKey`] if it produces
    /// an invalid store key.
    fn chunk_key(&self, chunk_indices: &[u64]) -> Result<StoreKey, ArrayError>;

    /// Return the origin of the chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunk_origin(&self, chunk_indices: &[u64]) -> Result<ArrayIndices, ArrayError>;

    /// Return the shape of the chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunk_shape(&self, chunk_indices: &[u64]) -> Result<ChunkShape, ArrayError>;

    /// Return the shape of the chunk at `chunk_indices` as `usize` values.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    ///
    /// # Panics
    /// Panics if any component of the chunk shape exceeds [`usize::MAX`].
    #[allow(clippy::missing_errors_doc)]
    fn chunk_shape_usize(&self, chunk_indices: &[u64]) -> Result<Vec<usize>, ArrayError>;

    /// Return an array subset that spans the entire array.
    fn subset_all(&self) -> ArraySubset;

    /// Return the array subset of the chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunk_subset(&self, chunk_indices: &[u64]) -> Result<ArraySubset, ArrayError>;

    /// Return the array subset of the chunk at `chunk_indices` bounded by the array shape.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunk_subset_bounded(&self, chunk_indices: &[u64]) -> Result<ArraySubset, ArrayError>;

    /// Return the array subset of `chunks`.
    ///
    /// `chunks` indexes the chunk grid, so `..` is every chunk.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if a chunk in `chunks` is incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunks_subset(&self, chunks: &dyn ResolveArraySubset) -> Result<ArraySubset, ArrayError>;

    /// Return the array subset of `chunks` bounded by the array shape.
    ///
    /// `chunks` indexes the chunk grid, so `..` is every chunk.
    ///
    /// # Errors
    /// Returns [`ArrayError::InvalidChunkGridIndicesError`] if the `chunk_indices` are incompatible with the chunk grid.
    #[allow(clippy::missing_errors_doc)]
    fn chunks_subset_bounded(
        &self,
        chunks: &dyn ResolveArraySubset,
    ) -> Result<ArraySubset, ArrayError>;

    /// Return an array subset indicating the chunks intersecting `array_subset`.
    ///
    /// Returns [`None`] if the intersecting chunks cannot be determined.
    ///
    /// # Errors
    /// Returns [`IncompatibleDimensionalityError`] if the array subset has an incorrect dimensionality.
    #[allow(clippy::missing_errors_doc)]
    fn chunks_in_array_subset(
        &self,
        array_subset: &dyn ResolveArraySubset,
    ) -> Result<Option<ArraySubset>, IncompatibleDimensionalityError>;
}

pub(super) fn maybe_regular_chunk_grid_shape(chunk_grid: &ChunkGrid) -> Option<ChunkShape> {
    let mut chunk_shape = Vec::with_capacity(chunk_grid.dimensionality());
    for dimension in 0..chunk_grid.dimensionality() {
        let edge_lengths = chunk_grid.chunk_edge_lengths(dimension).ok()?;
        let (&edge_length, remaining_edge_lengths) = edge_lengths.split_first()?;
        if remaining_edge_lengths
            .iter()
            .any(|remaining_edge_length| *remaining_edge_length != edge_length)
        {
            return None;
        }
        chunk_shape.push(edge_length);
    }
    Some(chunk_shape)
}
