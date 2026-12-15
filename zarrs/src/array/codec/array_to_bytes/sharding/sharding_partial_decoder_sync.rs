use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs_codec::{Resources, SyncArrayPartialDecoderDecodeIntoExt as _};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use zarrs_chunk_grid::ChunkGridTraits;

use super::{
    ShardingCodecOptions, ShardingIndexLocation, nested_local_subchunk_grids, subchunk_grid,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::array_bytes_internal::{FixedDecodeBuffers, merge_chunks, optional_innermost};
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{
    ArrayBytes, ArrayIndices, ArraySubsetTraits, ChunkGrid, ChunkShape, CodecChainBound, CowBytes,
    DataType, Indexer, ravel_indices,
};
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecDecodeIntoExt, ArrayToBytesCodecTraits,
    ByteIntervalPartialDecoder, CodecError, CodecOptions, InvalidNumberOfElementsError,
    SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncBytesPartialDecoderTraits, copy_fill_value_into, copy_fill_value_into_elements,
    decode_into_array_bytes_target, decode_into_array_bytes_target_elements,
};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteLength, ByteOffset, ByteRange};

/// Partial decoder for the sharding codec.
pub struct ShardingPartialDecoder<T: ?Sized> {
    pub(super) input_handle: Arc<T>,
    pub(super) subchunk_grid: RegularBoundedChunkGrid,
    pub(super) subchunk_shape: ChunkShape,
    pub(super) inner_codecs: Arc<CodecChainBound>,
    pub(super) shard_index: Option<Vec<u64>>,
    #[expect(dead_code)] // TODO: Remove when sharding-specific options are added
    pub(super) sharding_options: ShardingCodecOptions,
}

impl<T: ?Sized> ShardingPartialDecoder<T> {
    /// Retrieve the byte range of an encoded subchunk.
    ///
    /// The `chunk_indices` are relative to the start of the shard.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `chunk_indices` are out of bounds of the subchunk grid.
    pub fn subchunk_byte_range(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Option<ByteRange>, CodecError> {
        super::subchunk_byte_range(
            self.shard_index.as_deref(),
            &self.subchunk_grid,
            chunk_indices,
        )
    }
}

impl<T: SyncBytesPartialDecoderTraits + ?Sized> ShardingPartialDecoder<T> {
    /// Create a new partial decoder for the sharding codec.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the fill value of `inner_codecs` is undefined, or the shard index cannot be retrieved or decoded.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        input_handle: Arc<T>,
        shard_shape: &[NonZeroU64],
        subchunk_shape: ChunkShape,
        inner_codecs: Arc<CodecChainBound>,
        index_codecs: &CodecChainBound,
        index_location: ShardingIndexLocation,
        options: &CodecOptions,
        resources: &Resources,
        sharding_options: ShardingCodecOptions,
    ) -> Result<Self, CodecError> {
        // Subchunks consisting entirely of the fill value are omitted
        inner_codecs
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)?;
        let shard_index = super::decode_shard_index_partial_decoder(
            &*input_handle,
            index_codecs,
            index_location,
            shard_shape,
            &subchunk_shape,
            options,
            resources,
        )?;

        Ok(Self {
            input_handle,
            subchunk_grid: subchunk_grid(shard_shape, &subchunk_shape)?,
            subchunk_shape,
            inner_codecs,
            shard_index,
            sharding_options,
        })
    }

    /// Retrieve the encoded bytes of a subchunk.
    ///
    /// The `chunk_indices` are relative to the start of the shard.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `chunk_indices` are out of bounds of the subchunk grid or the bytes cannot be retrieved.
    pub fn retrieve_subchunk_encoded(
        &self,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'_>>, CodecError> {
        let byte_range = self.subchunk_byte_range(chunk_indices)?;
        if let Some(byte_range) = byte_range {
            self.input_handle
                .partial_decode(byte_range, options, resources)
        } else {
            Ok(None)
        }
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn partial_decode<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    indexer: &dyn crate::array::Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecError> {
    let data_type = inner_codecs.data_type();
    indexer.validate(subchunk_grid.array_shape())?;

    let Some(subset) = indexer.as_array_subset() else {
        return partial_decode_indexer(
            input_handle,
            subchunk_grid,
            subchunk_shape,
            inner_codecs,
            shard_index,
            indexer,
            options,
            resources,
        );
    };

    // Fixed length data (including optional data with fixed length inner data): decode each subchunk directly into the output
    if let Some(mut buffers) = FixedDecodeBuffers::new(data_type, &subset.shape()) {
        partial_decode_fixed_array_subset_into(
            input_handle,
            subchunk_grid,
            subchunk_shape,
            inner_codecs,
            shard_index,
            subset,
            options,
            resources,
            &mut buffers.target()?,
        )?;
        // SAFETY: partial_decode_fixed_array_subset_into satisfies the target's output requirements
        Ok(unsafe { buffers.into_array_bytes() })
    } else {
        partial_decode_merged_array_subset(
            input_handle,
            subchunk_grid,
            subchunk_shape,
            inner_codecs,
            shard_index,
            subset,
            options,
            resources,
        )
    }
}

impl<T: SyncBytesPartialDecoderTraits + ?Sized + 'static> SyncArrayPartialDecoderSubchunkingTraits
    for ShardingPartialDecoder<T>
{
    fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        nested_local_subchunk_grids(Arc::new(self.subchunk_grid.clone()), &self.inner_codecs)
    }
}

impl<T: SyncBytesPartialDecoderTraits + ?Sized + 'static> SyncArrayPartialDecoderTraits
    for ShardingPartialDecoder<T>
{
    fn data_type(&self) -> &DataType {
        self.inner_codecs.data_type()
    }

    fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists()
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
            + self.shard_index.as_ref().map_or(0, Vec::len) * size_of::<u64>()
    }

    fn partial_decode(
        &self,
        indexer: &dyn crate::array::Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        partial_decode(
            &self.input_handle,
            &self.subchunk_grid,
            &self.subchunk_shape,
            &self.inner_codecs,
            self.shard_index.as_deref(),
            indexer,
            options,
            resources,
        )
    }

    fn as_direct_decoder(
        &self,
    ) -> Option<&dyn zarrs_codec::SyncArrayPartialDecoderDirectDecodeTraits> {
        Some(self)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

// SAFETY: Each subchunk fills its disjoint portion of the selection through checked decoder dispatch or a complete fill.
unsafe impl<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>
    zarrs_codec::SyncArrayPartialDecoderDirectDecodeTraits for ShardingPartialDecoder<T>
{
    fn partial_decode_into_direct(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        if indexer.len() != output_target.num_elements() {
            return Err(InvalidNumberOfElementsError::new(
                indexer.len(),
                output_target.num_elements(),
            )
            .into());
        }
        let data_type = self.inner_codecs.data_type();
        let fixed = optional_innermost(data_type).is_fixed();
        match (fixed, indexer.as_array_subset(), output_target) {
            // Fixed length data (including optional data with fixed length inner data)
            // Subchunks are placed by their position in the subset, which needs a target with the subset shape
            (true, Some(subset), output_target) => {
                let subset_shape = subset.shape();
                if output_target.shape() == subset_shape.as_ref() {
                    partial_decode_fixed_array_subset_into(
                        &self.input_handle,
                        &self.subchunk_grid,
                        &self.subchunk_shape,
                        &self.inner_codecs,
                        self.shard_index.as_deref(),
                        subset,
                        options,
                        resources,
                        output_target,
                    )
                } else if let Some(mut target) = output_target.reshaped(&subset_shape) {
                    partial_decode_fixed_array_subset_into(
                        &self.input_handle,
                        &self.subchunk_grid,
                        &self.subchunk_shape,
                        &self.inner_codecs,
                        self.shard_index.as_deref(),
                        subset,
                        options,
                        resources,
                        &mut target,
                    )
                } else {
                    let decoded_value = self.partial_decode(indexer, options, resources)?;
                    decode_into_array_bytes_target(data_type, &decoded_value, output_target)
                }
            }
            (true, None, output_target) => {
                indexer.validate(self.subchunk_grid.array_shape())?;
                partial_decode_fixed_indexer_into(
                    &self.input_handle,
                    &self.subchunk_grid,
                    &self.subchunk_shape,
                    &self.inner_codecs,
                    self.shard_index.as_deref(),
                    indexer,
                    options,
                    resources,
                    output_target,
                )
            }
            (_, _, output_target) => {
                let decoded_value = self.partial_decode(indexer, options, resources)?;
                decode_into_array_bytes_target(data_type, &decoded_value, output_target)
            }
        }
    }
}

fn get_subchunk_partial_decoder<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    options: &CodecOptions,
    resources: &Resources,
    byte_offset: ByteOffset,
    byte_length: ByteLength,
) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, CodecError> {
    super::validate_subchunk_encoded_size(inner_codecs, subchunk_shape, byte_length)?;
    inner_codecs
        .clone()
        .partial_decoder(
            Arc::new(ByteIntervalPartialDecoder::new(
                input_handle.clone(),
                byte_offset,
                byte_length,
            )),
            subchunk_shape,
            options,
            resources,
        )
        .map_err(super::subchunk_range_error)
}

/// Read the encoded bytes of a whole subchunk at `offset` of `size` bytes.
fn retrieve_whole_subchunk<'a, T: SyncBytesPartialDecoderTraits + ?Sized>(
    input_handle: &'a Arc<T>,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &CodecChainBound,
    options: &CodecOptions,
    resources: &Resources,
    offset: ByteOffset,
    size: ByteLength,
) -> Result<Option<CowBytes<'a>>, CodecError> {
    super::validate_subchunk_encoded_size(inner_codecs, subchunk_shape, size)?;
    input_handle
        .partial_decode(ByteRange::FromStart(offset, Some(size)), options, resources)
        .map_err(super::subchunk_range_error)
}

#[expect(clippy::too_many_arguments)]
fn partial_decode_fixed_array_subset_into<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    array_subset: &dyn ArraySubsetTraits,
    options: &CodecOptions,
    resources: &Resources,
    output_target: &mut ArrayBytesTarget<'_>,
) -> Result<(), CodecError> {
    let data_type = inner_codecs.data_type();
    let fill_value = inner_codecs
        .fill_value()
        .ok_or(CodecError::UndefinedFillValue)?;
    array_subset.validate(subchunk_grid.array_shape())?;
    if array_subset.len() != output_target.num_elements() {
        return Err(InvalidNumberOfElementsError::new(
            array_subset.len(),
            output_target.num_elements(),
        )
        .into());
    }
    let Some(shard_index) = shard_index else {
        return copy_fill_value_into(data_type, fill_value, output_target);
    };
    let (subchunk_concurrent_limit, resources) =
        super::get_concurrent_target_and_partial_resources(
            inner_codecs,
            subchunk_shape,
            super::num_subchunks(subchunk_grid),
            resources,
        )?;
    let array_subset_start = array_subset.start();
    let decode_subchunk_subset_into_slice = |chunk_indices: ArrayIndices| {
        let shard_index_idx =
            ravel_indices(&chunk_indices, subchunk_grid.grid_shape()).expect("inbounds chunk");
        let shard_index_idx = usize::try_from(shard_index_idx).unwrap();
        let offset_size = super::subchunk_offset_size(shard_index, shard_index_idx);

        // Get the subset of bytes from the chunk which intersect the array
        let chunk_subset = subchunk_grid
            .subset(&chunk_indices)
            .expect("matching dimensionality")
            .expect("subchunk always within shard");
        let chunk_subset_overlap = array_subset.overlap(&chunk_subset)?;
        // The chunk's position in the output target, which has the shape of the array subset
        let chunk_output_overlap_subset = chunk_subset_overlap.relative_to(&array_subset_start)?;
        // SAFETY: chunks represent disjoint array subsets
        let mut subchunk_target = unsafe { output_target.subdivide(chunk_output_overlap_subset) }?;
        if let Some((offset, size)) = offset_size
            && chunk_subset_overlap == chunk_subset
        {
            // Decode the whole subchunk without partial decoders
            let subchunk_shape = chunk_subset.chunk_shape().expect("nonempty subchunk");
            if let Some(bytes) = retrieve_whole_subchunk(
                input_handle,
                &subchunk_shape,
                inner_codecs,
                options,
                &resources,
                offset,
                size,
            )? {
                inner_codecs.decode_into(
                    bytes.into(),
                    &subchunk_shape,
                    &mut subchunk_target,
                    options,
                    resources.compute(),
                )
            } else {
                copy_fill_value_into(data_type, fill_value, &mut subchunk_target)
            }
        } else if let Some((offset, size)) = offset_size {
            // Partially decode the subchunk
            let inner_partial_decoder = get_subchunk_partial_decoder(
                input_handle,
                &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                inner_codecs,
                options,
                &resources,
                offset,
                size,
            )?;
            inner_partial_decoder.partial_decode_into(
                &chunk_subset_overlap
                    .relative_to(chunk_subset.start())
                    .unwrap(),
                &mut subchunk_target,
                options,
                &resources,
            )
        } else {
            copy_fill_value_into(data_type, fill_value, &mut subchunk_target)
        }
    };

    let chunks = subchunk_grid
        .chunks_in_array_subset(array_subset)?
        .expect("subchunks always within shard");
    chunks
        .indices()
        .concurrent_limit(subchunk_concurrent_limit)
        .try_for_each(decode_subchunk_subset_into_slice)?;
    Ok(())
}

/// Partially decode an array subset by decoding the overlapping region of each subchunk and merging them.
///
/// This supports any data type, including variable length and optional data types.
#[expect(clippy::too_many_arguments)]
fn partial_decode_merged_array_subset<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    array_subset: &dyn ArraySubsetTraits,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecError> {
    let data_type = inner_codecs.data_type();
    let fill_value = inner_codecs
        .fill_value()
        .ok_or(CodecError::UndefinedFillValue)?;
    let Some(shard_index) = &shard_index else {
        return super::partial_decode_empty_shard(data_type, fill_value, array_subset);
    };
    let (subchunk_concurrent_limit, resources) =
        super::get_concurrent_target_and_partial_resources(
            inner_codecs,
            subchunk_shape,
            super::num_subchunks(subchunk_grid),
            resources,
        )?;

    let array_subset_start = array_subset.start();
    let decode_subchunk_subset = |chunk_indices: ArrayIndices| {
        let shard_index_idx =
            ravel_indices(&chunk_indices, subchunk_grid.grid_shape()).expect("inbounds chunk");
        let shard_index_idx = usize::try_from(shard_index_idx).unwrap();
        let offset_size = super::subchunk_offset_size(shard_index, shard_index_idx);

        // Get the subset of bytes from the chunk which intersect the array
        let chunk_subset = subchunk_grid
            .subset(&chunk_indices)
            .expect("matching dimensionality")
            .expect("subchunk always within shard");
        let chunk_subset_overlap = array_subset.overlap(&chunk_subset)?;

        let chunk_subset_bytes = if let Some((offset, size)) = offset_size
            && chunk_subset_overlap == chunk_subset
        {
            // Decode the whole subchunk without partial decoders
            let subchunk_shape = chunk_subset.chunk_shape().expect("nonempty subchunk");
            let bytes = retrieve_whole_subchunk(
                input_handle,
                &subchunk_shape,
                inner_codecs,
                options,
                &resources,
                offset,
                size,
            )?;
            super::decode_whole_subchunk(
                inner_codecs,
                &subchunk_shape,
                chunk_subset.num_elements(),
                bytes,
                options,
                &resources,
            )?
        } else if let Some((offset, size)) = offset_size {
            // Partially decode the subchunk
            let inner_partial_decoder = get_subchunk_partial_decoder(
                input_handle,
                &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                inner_codecs,
                options,
                &resources,
                offset,
                size,
            )?;
            inner_partial_decoder
                .partial_decode(
                    &chunk_subset_overlap
                        .relative_to(chunk_subset.start())
                        .unwrap(),
                    options,
                    &resources,
                )?
                .into_owned()
        } else {
            ArrayBytes::new_fill_value(data_type, chunk_subset_overlap.num_elements(), fill_value)?
        };
        Ok::<_, CodecError>((
            chunk_subset_bytes,
            chunk_subset_overlap
                .relative_to(&array_subset_start)
                .unwrap(),
        ))
    };
    // Decode the subchunk subsets
    let chunks = subchunk_grid
        .chunks_in_array_subset(array_subset)?
        .expect("subchunks always within shard");
    let chunk_bytes_and_subsets = chunks
        .indices()
        .concurrent_limit(subchunk_concurrent_limit)
        .map(decode_subchunk_subset)
        .collect::<Result<Vec<_>, _>>()?;

    // Convert into an array
    merge_chunks(chunk_bytes_and_subsets, &array_subset.shape(), data_type)
}

#[expect(clippy::too_many_arguments)]
fn partial_decode_indexer<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    indexer: &dyn Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecError> {
    let data_type = inner_codecs.data_type();
    let fill_value = inner_codecs
        .fill_value()
        .ok_or(CodecError::UndefinedFillValue)?;
    let Some(shard_index) = shard_index else {
        return super::partial_decode_empty_shard(data_type, fill_value, indexer);
    };
    let groups = super::group_indices_by_subchunk(subchunk_grid, subchunk_shape, indexer)?;
    let (subchunk_concurrent_limit, resources) =
        super::get_concurrent_target_and_partial_resources(
            inner_codecs,
            subchunk_shape,
            groups.len(),
            resources,
        )?;
    let decoded = groups
        .into_iter()
        .collect::<Vec<_>>()
        .concurrent_limit(subchunk_concurrent_limit)
        .map(|(subchunk_index, group)| {
            let shard_index_idx = usize::try_from(subchunk_index).unwrap();
            let bytes = if let Some((offset, size)) =
                super::subchunk_offset_size(shard_index, shard_index_idx)
            {
                let decoder = get_subchunk_partial_decoder(
                    input_handle,
                    &group.subchunk_shape,
                    inner_codecs,
                    options,
                    &resources,
                    offset,
                    size,
                )?;
                decoder
                    .partial_decode(&group, options, &resources)?
                    .into_owned()
            } else {
                ArrayBytes::new_fill_value(data_type, group.len(), fill_value)?
            };
            Ok::<_, CodecError>((bytes, group.positions))
        })
        .collect::<Result<Vec<_>, _>>()?;
    super::merge_indexer_subchunks(decoded, usize::try_from(indexer.len()).unwrap(), data_type)
}

/// Decode the elements of `indexer` into `output_target` by scattering each subchunk group directly.
///
/// The `indexer` must be validated against the shard shape.
#[expect(clippy::too_many_arguments)]
fn partial_decode_fixed_indexer_into<T: SyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    indexer: &dyn Indexer,
    options: &CodecOptions,
    resources: &Resources,
    output_target: &mut ArrayBytesTarget<'_>,
) -> Result<(), CodecError> {
    let data_type = inner_codecs.data_type();
    // Reject a mismatched target before decoding any subchunk
    output_target.check_data_type(data_type)?;
    let fill_value = inner_codecs
        .fill_value()
        .ok_or(CodecError::UndefinedFillValue)?;
    let Some(shard_index) = shard_index else {
        return copy_fill_value_into(data_type, fill_value, output_target);
    };
    let groups = super::group_indices_by_subchunk(subchunk_grid, subchunk_shape, indexer)?;
    let (subchunk_concurrent_limit, resources) =
        super::get_concurrent_target_and_partial_resources(
            inner_codecs,
            subchunk_shape,
            groups.len(),
            resources,
        )?;
    let subchunk_decoder = |subchunk_index: u64, subchunk_shape: &[NonZeroU64]| {
        let shard_index_idx = usize::try_from(subchunk_index).unwrap();
        super::subchunk_offset_size(shard_index, shard_index_idx)
            .map(|(offset, size)| {
                get_subchunk_partial_decoder(
                    input_handle,
                    subchunk_shape,
                    inner_codecs,
                    options,
                    &resources,
                    offset,
                    size,
                )
            })
            .transpose()
    };

    if groups.len() == 1 {
        // Positions within a group are ascending and cover every element, so decode in place
        let (subchunk_index, group) = groups.into_iter().next().expect("one group");
        return if let Some(decoder) = subchunk_decoder(subchunk_index, &group.subchunk_shape)? {
            decoder.partial_decode_into(&group, output_target, options, &resources)
        } else {
            copy_fill_value_into(data_type, fill_value, output_target)
        };
    }

    let decoded = groups
        .into_iter()
        .collect::<Vec<_>>()
        .concurrent_limit(subchunk_concurrent_limit)
        .map(|(subchunk_index, group)| {
            let bytes = subchunk_decoder(subchunk_index, &group.subchunk_shape)?
                .map(|decoder| {
                    Ok::<_, CodecError>(
                        decoder
                            .partial_decode(&group, options, &resources)?
                            .into_owned(),
                    )
                })
                .transpose()?;
            Ok::<_, CodecError>((group.positions, bytes))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (positions, bytes) in decoded {
        if let Some(bytes) = bytes {
            decode_into_array_bytes_target_elements(data_type, &bytes, &positions, output_target)?;
        } else {
            copy_fill_value_into_elements(data_type, fill_value, &positions, output_target)?;
        }
    }
    Ok(())
}
