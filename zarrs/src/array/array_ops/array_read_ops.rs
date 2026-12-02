#[cfg(doc)]
use super::ArraySubset;
use super::{
    Arc, ArrayError, ArrayIndices, ArrayOps, ArraySubsetTraits, ChunkGrid, FromArrayBytes, Indexer,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::Resources;
use crate::array::codec::SyncArrayPartialDecoderTraits;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::{ArrayBytesTarget, CodecError, EncodedSubchunk};
use zarrs_storage::{Bytes, MaybeSync};

/// Synchronous array read operations.
///
/// These operations decode with the array's [`codec_options`](ArrayOps::codec_options).
pub trait SyncArrayReadOps: ArrayOps + MaybeSync {
    /// Read and decode the chunk at `chunk_indices` into its bytes or the fill value if it does not exist.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - `chunk_indices` are invalid,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if the number of elements in the chunk exceeds `usize::MAX`.
    fn retrieve_chunk<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let chunk = self.retrieve_chunk_if_exists::<T>(chunk_indices, resources)?;
        super::chunk_or_fill_value(self, chunk_indices, chunk)
    }

    /// Read and decode the chunk at `chunk_indices` into a preallocated `output_target`.
    ///
    /// Only supports fixed-length data types (including optional types with fixed inner types).
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    ///  - the chunk indices are invalid,
    ///  - the data type is variable-length,
    ///  - the number of elements in `output_target` does not match the chunk,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// If an error is returned, `output_target` may have been partially written.
    fn retrieve_chunk_into(
        &self,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Read and decode the chunks at `chunks` into their bytes.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - any chunk indices in `chunks` are invalid,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if the number of array elements in the chunk exceeds `usize::MAX`.
    fn retrieve_chunks<T: FromArrayBytes>(
        &self,
        chunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let array_subset = self.chunks_subset(chunks)?;
        self.retrieve_array_subset(&array_subset, resources)
    }

    /// Read and decode the elements selected by `indexer` in the chunk at `chunk_indices` into their bytes.
    ///
    /// `indexer` is relative to the chunk. It may be an [`ArraySubset`] or any other
    /// [`Indexer`], such as a list of chunk-relative indices.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    ///  - the chunk indices are invalid,
    ///  - the indexer is out-of-bounds of the chunk or has an incompatible dimensionality,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Will panic if the number of elements in `indexer` is `usize::MAX` or larger.
    fn retrieve_partial_chunk<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    /// Read and decode the elements selected by `indexer` in the chunk at `chunk_indices` into a preallocated `output_target`.
    ///
    /// `indexer` is relative to the chunk. Only supports fixed-length data types (including
    /// optional types with fixed inner types).
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    ///  - the chunk indices are invalid,
    ///  - the indexer is out-of-bounds of the chunk or has an incompatible dimensionality,
    ///  - the data type is variable-length,
    ///  - the number of elements in `output_target` does not match `indexer`,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// If an error is returned, `output_target` may have been partially written.
    fn retrieve_partial_chunk_into(
        &self,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Read and decode the `array_subset` of array into its bytes.
    ///
    /// Out-of-bounds elements will have the fill value.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    ///  - the `array_subset` dimensionality does not match the chunk grid dimensionality,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if attempting to reference a byte beyond `usize::MAX`.
    fn retrieve_array_subset<T: FromArrayBytes>(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError>;

    /// Read and decode the chunk at `chunk_indices` into its bytes if it exists.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if
    ///  - `chunk_indices` are invalid,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// # Panics
    /// Panics if the number of elements in the chunk exceeds `usize::MAX`.
    fn retrieve_chunk_if_exists<T: FromArrayBytes>(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<T>, ArrayError>;

    /// Retrieve the encoded bytes of a chunk.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the chunk key cannot be encoded or there is an underlying store error.
    fn retrieve_encoded_chunk(&self, chunk_indices: &[u64]) -> Result<Option<Bytes>, ArrayError>;

    /// Retrieve the encoded bytes of the chunks selected by `chunks`.
    ///
    /// `chunks` indexes the chunk grid. It may be an [`ArraySubset`] or any other [`Indexer`],
    /// such as a list of chunk indices.
    ///
    /// The chunks are in order of the chunk indices returned by `chunks.iter_indices()`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `chunks` is out-of-bounds of the chunk grid or has an incompatible dimensionality, a chunk key cannot be encoded, or there is an underlying store error.
    fn retrieve_encoded_chunks(
        &self,
        chunks: &dyn Indexer,
        resources: &Resources,
    ) -> Result<Vec<Option<Bytes>>, ArrayError> {
        chunks
            .validate(self.chunk_grid_shape())
            .map_err(CodecError::from)?;
        let concurrent_limit = resources.compute_target();
        let retrieve = |chunk_indices: ArrayIndices| self.retrieve_encoded_chunk(&chunk_indices);
        // `Indexer::iter_indices` is a sequential iterator, so collect it for parallel iteration.
        chunks
            .iter_indices()
            .collect::<Vec<_>>()
            .concurrent_limit(concurrent_limit)
            .map(retrieve)
            .collect()
    }

    /// Retrieve the encoded bytes and encoded shape of the level-zero subchunk at
    /// `subchunk_indices`.
    ///
    /// Returns [`None`] if the subchunk (or its enclosing chunk) is not stored.
    /// Decode the returned [`EncodedSubchunk`] with
    /// [`ArrayOps::subchunk_codec`] passing [`EncodedSubchunk::shape`].
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the array does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, locating the subchunk fails, or there is an underlying
    /// store error.
    fn retrieve_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<EncodedSubchunk>, ArrayError> {
        self.retrieve_encoded_subchunk_at_level(0, subchunk_indices, resources)
    }

    /// Retrieve the encoded bytes and encoded shape of the subchunk at `subchunk_indices` on
    /// `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    /// Returns [`None`] if the subchunk (or any enclosing chunk/subchunk) is not stored.
    /// Decode the returned [`EncodedSubchunk`] with
    /// [`ArrayOps::subchunk_codec_at_level`] passing [`EncodedSubchunk::shape`].
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `level` does not have a globally resolvable subchunk grid,
    /// `subchunk_indices` are invalid, locating the subchunk fails, or there is an underlying
    /// store error.
    fn retrieve_encoded_subchunk_at_level(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<EncodedSubchunk>, ArrayError>;

    /// Read and decode the subchunk at `subchunk_indices`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the array does not have a subchunk grid, the subchunk indices
    /// are invalid, there is a codec decoding error, or there is an underlying store error.
    fn retrieve_subchunk<T: FromArrayBytes>(
        &self,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        self.retrieve_subchunk_at_level(0, subchunk_indices, resources)
    }

    /// Read and decode the subchunk at `subchunk_indices` from `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the selected level does not have a globally resolvable grid,
    /// the subchunk indices are invalid, a codec fails, or there is an underlying store error.
    fn retrieve_subchunk_at_level<T: FromArrayBytes>(
        &self,
        level: usize,
        subchunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let subchunk_grid = super::subchunk_grid_at_level(self, level)?;
        let array_subset = subchunk_grid
            .subset(subchunk_indices)?
            .ok_or_else(|| ArrayError::InvalidChunkGridIndicesError(subchunk_indices.to_vec()))?;
        self.retrieve_array_subset(&array_subset, resources)
    }

    /// Read and decode the subchunks at `subchunks`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the array does not have a subchunk grid, any subchunk indices
    /// are invalid, there is a codec decoding error, or there is an underlying store error.
    fn retrieve_subchunks<T: FromArrayBytes>(
        &self,
        subchunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        self.retrieve_subchunks_at_level(0, subchunks, resources)
    }

    /// Read and decode subchunks from `level`.
    ///
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the selected level does not have a globally resolvable grid,
    /// any subchunk indices are invalid, a codec fails, or there is an underlying store error.
    fn retrieve_subchunks_at_level<T: FromArrayBytes>(
        &self,
        level: usize,
        subchunks: &dyn ArraySubsetTraits,
        resources: &Resources,
    ) -> Result<T, ArrayError> {
        let subchunk_grid = super::subchunk_grid_at_level(self, level)?;
        let array_subset = subchunk_grid.chunks_subset(subchunks)?.ok_or_else(|| {
            ArrayError::InvalidArraySubset(
                Box::new(subchunks.to_array_subset()),
                subchunk_grid.grid_shape().to_vec(),
            )
        })?;
        self.retrieve_array_subset(&array_subset, resources)
    }

    /// Read and decode the `array_subset` of array into a preallocated `output_target`.
    ///
    /// Only supports fixed-length data types (including optional types with fixed inner types).
    ///
    /// Out-of-bounds elements will have the fill value.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    ///  - the `array_subset` dimensionality does not match the chunk grid dimensionality,
    ///  - the data type is variable-length,
    ///  - the number of elements in `output_target` does not match `array_subset`,
    ///  - there is a codec decoding error, or
    ///  - an underlying store error.
    ///
    /// If an error is returned, `output_target` may have been partially written.
    ///
    /// # Panics
    /// Panics if the number of chunks intersecting `array_subset` exceeds `usize::MAX`.
    fn retrieve_array_subset_into(
        &self,
        array_subset: &dyn ArraySubsetTraits,
        output_target: &mut ArrayBytesTarget<'_>,
        resources: &Resources,
    ) -> Result<(), ArrayError>;

    /// Initialises a partial decoder for the chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if initialisation of the partial decoder fails.
    fn partial_decoder(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, ArrayError>;

    /// Return the chunk-local subchunk grid for a chunk, if available.
    ///
    /// The returned grid is relative to the decoded chunk at `chunk_indices`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the chunk indices are invalid or the local grid cannot be resolved.
    fn local_subchunk_grid(
        &self,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, ArrayError> {
        self.local_subchunk_grid_at_level(0, chunk_indices, resources)
    }

    /// Return the chunk-local subchunk grid at `level` for a chunk, if available.
    ///
    /// The returned grid is relative to the decoded chunk at `chunk_indices`.
    /// Level zero is the outermost subchunk grid and increasing levels move inward.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if the chunk indices are invalid or the local grid hierarchy cannot be resolved.
    fn local_subchunk_grid_at_level(
        &self,
        level: usize,
        chunk_indices: &[u64],
        resources: &Resources,
    ) -> Result<Option<ChunkGrid>, ArrayError> {
        Ok(self
            .partial_decoder(chunk_indices, resources)?
            .local_subchunk_grids(self.codec_options(), resources)?
            .into_iter()
            .nth(level)
            .flatten())
    }
}
