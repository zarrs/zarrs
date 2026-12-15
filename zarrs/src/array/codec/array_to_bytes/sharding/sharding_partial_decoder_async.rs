use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs_codec::{AsyncArrayPartialDecoderDecodeIntoExt as _, Resources};

use futures::{StreamExt, TryStreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_chunk_grid::ChunkGridTraits;
use zarrs_data_type::FillValue;

use super::{
    ShardingCodecOptions, ShardingIndexLocation, ShardingPartialDecoder,
    nested_local_subchunk_grids, subchunk_grid,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::array_bytes_internal::{FixedDecodeBuffers, merge_chunks, optional_innermost};
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayIndices, ArraySubset, ArraySubsetTraits,
    ChunkGrid, ChunkShape, CodecChainBound, CowBytes, DataType, Indexer, ravel_indices,
};
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits,
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncBytesPartialDecoderTraits, ByteIntervalPartialDecoder, CodecError, CodecOptions,
    InvalidNumberOfElementsError, copy_fill_value_into, copy_fill_value_into_elements,
    decode_into_array_bytes_target, decode_into_array_bytes_target_elements,
};
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::{ByteLength, ByteOffset, ByteRange};

impl<T: AsyncBytesPartialDecoderTraits + ?Sized> ShardingPartialDecoder<T> {
    /// Asynchronously create a new partial decoder for the sharding codec.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the fill value of `inner_codecs` is undefined, or the shard index cannot be retrieved or decoded.
    #[expect(clippy::too_many_arguments)]
    pub async fn async_new(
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
        let shard_index = super::decode_shard_index_async_partial_decoder(
            &*input_handle,
            index_codecs,
            index_location,
            shard_shape,
            &subchunk_shape,
            options,
            resources,
        )
        .await?;

        Ok(Self {
            input_handle,
            subchunk_grid: subchunk_grid(shard_shape, &subchunk_shape)?,
            subchunk_shape,
            inner_codecs,
            shard_index,
            sharding_options,
        })
    }

    /// Asynchronously retrieve the encoded bytes of a subchunk.
    ///
    /// The `chunk_indices` are relative to the start of the shard.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `chunk_indices` are out of bounds of the subchunk grid or the bytes cannot be retrieved.
    pub async fn async_retrieve_subchunk_encoded(
        &self,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<CowBytes<'_>>, CodecError> {
        let byte_range = self.subchunk_byte_range(chunk_indices)?;
        if let Some(byte_range) = byte_range {
            self.input_handle
                .partial_decode(byte_range, options, resources)
                .await
        } else {
            Ok(None)
        }
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn partial_decode<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    indexer: &dyn crate::array::Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecError> {
    indexer.validate(subchunk_grid.array_shape())?;

    let data_type = inner_codecs.data_type();
    let fill_value = inner_codecs
        .fill_value()
        .ok_or(CodecError::UndefinedFillValue)?;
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
        )
        .await;
    };

    if data_type.is_fixed() {
        return partial_decode_fixed_array_subset(
            input_handle,
            subchunk_grid,
            inner_codecs,
            shard_index,
            subset,
            options,
            resources,
        )
        .await;
    }
    // Optional data with fixed length inner data: decode each subchunk directly into the output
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
        )
        .await?;
        // SAFETY: partial_decode_fixed_array_subset_into satisfies the target's output requirements
        Ok(unsafe { buffers.into_array_bytes() })
    } else {
        partial_decode_merged_array_subset(
            input_handle,
            data_type,
            fill_value,
            subchunk_grid,
            inner_codecs,
            shard_index,
            subset,
            options,
            resources,
        )
        .await
    }
}

#[maybe_send_sync::async_trait]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncArrayPartialDecoderSubchunkingTraits
    for ShardingPartialDecoder<T>
{
    async fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        nested_local_subchunk_grids(Arc::new(self.subchunk_grid.clone()), &self.inner_codecs)
    }
}

#[maybe_send_sync::async_trait]
impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static> AsyncArrayPartialDecoderTraits
    for ShardingPartialDecoder<T>
{
    fn data_type(&self) -> &DataType {
        self.inner_codecs.data_type()
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
            + self.shard_index.as_ref().map_or(0, Vec::len) * size_of::<u64>()
    }

    async fn partial_decode(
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
        .await
    }

    fn as_direct_decoder(
        &self,
    ) -> Option<&dyn zarrs_codec::AsyncArrayPartialDecoderDirectDecodeTraits> {
        Some(self)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}

// SAFETY: Each subchunk fills its disjoint portion of the selection through checked decoder dispatch or a complete fill.
#[maybe_send_sync::async_trait]
unsafe impl<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>
    zarrs_codec::AsyncArrayPartialDecoderDirectDecodeTraits for ShardingPartialDecoder<T>
{
    async fn partial_decode_into_direct(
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
                    .await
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
                    .await
                } else {
                    let decoded_value = self.partial_decode(indexer, options, resources).await?;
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
                .await
            }
            (_, _, output_target) => {
                let decoded_value = self.partial_decode(indexer, options, resources).await?;
                decode_into_array_bytes_target(data_type, &decoded_value, output_target)
            }
        }
    }
}

async fn get_subchunk_partial_decoder<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_shape: &[NonZeroU64],
    inner_codecs: &Arc<CodecChainBound>,
    options: &CodecOptions,
    resources: &Resources,
    byte_offset: ByteOffset,
    byte_length: ByteLength,
) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
    super::validate_subchunk_encoded_size(inner_codecs, subchunk_shape, byte_length)?;
    inner_codecs
        .clone()
        .async_partial_decoder(
            Arc::new(ByteIntervalPartialDecoder::new(
                input_handle.clone(),
                byte_offset,
                byte_length,
            )),
            subchunk_shape,
            options,
            resources,
        )
        .await
        .map_err(super::subchunk_range_error)
}

/// Read the encoded bytes of a whole subchunk at `offset` of `size` bytes.
async fn retrieve_whole_subchunk<'a, T: AsyncBytesPartialDecoderTraits + ?Sized>(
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
        .await
        .map_err(super::subchunk_range_error)
}

#[expect(clippy::too_many_arguments)]
async fn partial_decode_fixed_array_subset_into<
    T: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
>(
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
    let resources = &resources;
    let array_subset_start = array_subset.start();
    let chunks = subchunk_grid
        .chunks_in_array_subset(array_subset)?
        .expect("subchunks always within shard");
    let mut subchunks = Vec::with_capacity(chunks.num_elements_usize());
    for chunk_indices in chunks.indices() {
        let shard_index_idx =
            ravel_indices(&chunk_indices, subchunk_grid.grid_shape()).expect("inbounds chunk");
        let shard_index_idx = usize::try_from(shard_index_idx).unwrap();
        let offset_size = super::subchunk_offset_size(shard_index, shard_index_idx);
        let chunk_subset = subchunk_grid
            .subset(&chunk_indices)
            .expect("matching dimensionality")
            .expect("subchunk always within shard");
        let chunk_subset_overlap = array_subset.overlap(&chunk_subset)?;
        // The chunk's position in the output target, which has the shape of the array subset
        let chunk_output_overlap_subset = chunk_subset_overlap.relative_to(&array_subset_start)?;
        subchunks.push((
            offset_size,
            chunk_subset,
            chunk_subset_overlap,
            chunk_output_overlap_subset,
        ));
    }

    let decoded_subchunks = {
        let mut values = Vec::with_capacity(subchunks.len());
        let mut results = futures::stream::iter(subchunks)
            .map(
                |(offset_size, chunk_subset, chunk_subset_overlap, output_subset)| {
                    let options = &options;
                    async move {
                        if let Some((offset, size)) = offset_size
                            && chunk_subset_overlap == chunk_subset
                        {
                            // Decode the whole subchunk without partial decoders
                            let subchunk_shape =
                                chunk_subset.chunk_shape().expect("nonempty subchunk");
                            let bytes = retrieve_whole_subchunk(
                                input_handle,
                                &subchunk_shape,
                                inner_codecs,
                                options,
                                resources,
                                offset,
                                size,
                            )
                            .await?;
                            let decoded = super::decode_whole_subchunk(
                                inner_codecs,
                                &subchunk_shape,
                                chunk_subset.num_elements(),
                                bytes,
                                options,
                                resources,
                            )?;
                            Ok((Some(decoded), output_subset))
                        } else if let Some((offset, size)) = offset_size {
                            let inner_partial_decoder = get_subchunk_partial_decoder(
                                input_handle,
                                &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                                inner_codecs,
                                options,
                                resources,
                                offset,
                                size,
                            )
                            .await?;
                            let decoded = inner_partial_decoder
                                .partial_decode(
                                    &chunk_subset_overlap
                                        .relative_to(chunk_subset.start())
                                        .unwrap(),
                                    options,
                                    resources,
                                )
                                .await?
                                .into_owned();
                            Ok((Some(decoded), output_subset))
                        } else {
                            Ok::<_, CodecError>((None, output_subset))
                        }
                    }
                },
            )
            .buffer_unordered(subchunk_concurrent_limit);

        while let Some(value) = results.try_next().await? {
            values.push(value);
        }
        values
    };

    for (decoded, output_subset) in decoded_subchunks {
        // SAFETY: subchunks are disjoint array subsets and each target is dropped before the next.
        let mut subchunk_target = unsafe { output_target.subdivide(output_subset) }?;
        if let Some(decoded) = decoded {
            decode_into_array_bytes_target(data_type, &decoded, &mut subchunk_target)?;
        } else {
            copy_fill_value_into(data_type, fill_value, &mut subchunk_target)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn partial_decode_fixed_array_subset<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>(
    input_handle: &Arc<T>,
    subchunk_grid: &RegularBoundedChunkGrid,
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
    let DataType::Fixed(fixed) = data_type else {
        return Err(CodecError::Other("expected a fixed data type".to_string()));
    };
    let data_type_size = fixed.size();
    let Some(shard_index) = shard_index else {
        return super::partial_decode_empty_shard(data_type, fill_value, array_subset);
    };
    // Find filled / non filled chunks
    let chunk_info = subchunk_grid
        .chunks_in_array_subset(array_subset)?
        .expect("subchunks always within shard")
        .indices()
        .into_iter()
        .map(|chunk_indices: ArrayIndices| {
            let chunk_index =
                ravel_indices(&chunk_indices, subchunk_grid.grid_shape()).expect("inbounds chunk");
            let chunk_index = usize::try_from(chunk_index).unwrap();

            let chunk_subset = subchunk_grid
                .subset(&chunk_indices)
                .expect("matching dimensionality")
                .expect("subchunk always within shard");

            // Read the offset/size
            (
                chunk_subset,
                super::subchunk_offset_size(shard_index, chunk_index),
            )
        })
        .collect::<Vec<_>>();

    let shard_size = array_subset.num_elements_usize() * data_type_size;
    let mut shard = Vec::with_capacity(shard_size);
    let shard_slice = UnsafeCellSlice::new(shard.spare_capacity_mut());

    // Decode unfilled chunks
    let results = futures::future::join_all(
        chunk_info
            .iter()
            .filter_map(|(chunk_subset, offset_size)| {
                offset_size
                    .as_ref()
                    .map(|offset_size| (chunk_subset, offset_size))
            })
            .map(|(chunk_subset, (offset, size))| {
                async move {
                    let subchunk_shape = chunk_subset.chunk_shape().expect("nonempty subchunk");
                    let bytes = retrieve_whole_subchunk(
                        input_handle,
                        &subchunk_shape,
                        inner_codecs,
                        options,
                        resources,
                        *offset,
                        *size,
                    )
                    .await?;
                    let chunk_subset_overlap = array_subset.overlap(chunk_subset).unwrap(); // FIXME: unwrap

                    // Partial decoding is actually really slow with the blosc codec! Assume sharded chunks are small, and just decode the whole thing and extract bytes
                    // TODO: Investigate further
                    // let decoded_chunk = partial_decoder
                    //     .partial_decode(&[chunk_subset_overlap.relative_to(chunk_subset.start())?])
                    //     .await?
                    //     .remove(0);

                    let decoded_chunk = super::decode_whole_subchunk(
                        inner_codecs,
                        &subchunk_shape,
                        chunk_subset.num_elements(),
                        bytes,
                        options,
                        resources,
                    )?;
                    let decoded_chunk = decoded_chunk
                        .extract_array_subset(
                            &chunk_subset_overlap
                                .relative_to(chunk_subset.start())
                                .unwrap(),
                            chunk_subset.shape(),
                            data_type,
                        )?
                        .into_fixed()?
                        .into_vec();
                    Ok::<_, CodecError>((decoded_chunk, chunk_subset_overlap))
                }
            }),
    )
    .await;
    // FIXME: Concurrency limit for futures

    let array_subset_start = array_subset.start();
    let array_subset_shape = array_subset.shape();

    if !results.is_empty() {
        results
            .concurrent_limit(resources.compute_target())
            .try_for_each(|subset_and_decoded_chunk| {
                let (chunk_subset_bytes, chunk_subset_overlap): (Vec<u8>, ArraySubset) =
                    subset_and_decoded_chunk?;
                let mut output_view = unsafe {
                    // SAFETY: chunks represent disjoint array subsets
                    ArrayBytesFixedDisjointView::new(
                        shard_slice,
                        data_type_size,
                        &array_subset_shape,
                        chunk_subset_overlap
                            .relative_to(&array_subset_start)
                            .unwrap(),
                    )?
                };
                output_view
                    .copy_from_slice(&chunk_subset_bytes)
                    .expect("chunk subset bytes are the correct length");
                Ok::<_, CodecError>(())
            })?;
    }

    // Write filled chunks
    let filled_chunks = chunk_info
        .iter()
        .filter_map(|(chunk_subset, offset_size)| {
            if offset_size.is_none() {
                Some(chunk_subset)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if !filled_chunks.is_empty() {
        // Write filled chunks
        filled_chunks
            .concurrent_limit(resources.compute_target())
            .try_for_each(|chunk_subset: &ArraySubset| {
                let chunk_subset_overlap = array_subset.overlap(chunk_subset)?;
                let mut output_view = unsafe {
                    // SAFETY: chunks represent disjoint array subsets
                    ArrayBytesFixedDisjointView::new(
                        shard_slice,
                        data_type_size,
                        &array_subset_shape,
                        chunk_subset_overlap
                            .relative_to(&array_subset_start)
                            .unwrap(),
                    )?
                };
                output_view
                    .fill(fill_value.as_ne_bytes())
                    .map_err(CodecError::from)
            })?;
    }
    unsafe { shard.set_len(shard_size) };
    Ok(ArrayBytes::from(shard))
}

#[expect(clippy::too_many_arguments)]
/// Partially decode an array subset by decoding the overlapping region of each subchunk and merging them.
///
/// This supports any data type, including variable length and optional data types.
async fn partial_decode_merged_array_subset<
    T: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
>(
    input_handle: &Arc<T>,
    data_type: &DataType,
    fill_value: &FillValue,
    subchunk_grid: &RegularBoundedChunkGrid,
    inner_codecs: &Arc<CodecChainBound>,
    shard_index: Option<&[u64]>,
    array_subset: &dyn ArraySubsetTraits,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecError> {
    let Some(shard_index) = shard_index else {
        return super::partial_decode_empty_shard(data_type, fill_value, array_subset);
    };
    let array_subset_start = array_subset.start();
    let decode_subchunk_subset = |chunk_indices: ArrayIndices, chunk_subset: ArraySubset| {
        let shard_index_idx =
            ravel_indices(&chunk_indices, subchunk_grid.grid_shape()).expect("inbounds chunk");
        let shard_index_idx = usize::try_from(shard_index_idx).unwrap();
        let array_subset_start = &array_subset_start;
        async move {
            let offset_size = super::subchunk_offset_size(shard_index, shard_index_idx);

            // Get the subset of bytes from the chunk which intersect the array
            let chunk_subset_overlap = array_subset.overlap(&chunk_subset).unwrap(); // FIXME: unwrap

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
                    resources,
                    offset,
                    size,
                )
                .await?;
                super::decode_whole_subchunk(
                    inner_codecs,
                    &subchunk_shape,
                    chunk_subset.num_elements(),
                    bytes,
                    options,
                    resources,
                )?
            } else if let Some((offset, size)) = offset_size {
                // Partially decode the subchunk
                let inner_partial_decoder = get_subchunk_partial_decoder(
                    input_handle,
                    &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                    inner_codecs,
                    options,
                    resources,
                    offset,
                    size,
                )
                .await?;
                inner_partial_decoder
                    .partial_decode(
                        &chunk_subset_overlap
                            .relative_to(chunk_subset.start())
                            .unwrap(),
                        options,
                        resources,
                    )
                    .await?
                    .into_owned()
            } else {
                ArrayBytes::new_fill_value(
                    data_type,
                    chunk_subset_overlap.num_elements(),
                    fill_value,
                )?
            };
            Ok::<_, CodecError>((
                chunk_subset_bytes,
                chunk_subset_overlap
                    .relative_to(array_subset_start)
                    .unwrap(),
            ))
        }
    };

    // Decode the subchunk subsets
    let chunks = subchunk_grid
        .chunks_in_array_subset(array_subset)?
        .expect("subchunks always within shard");
    let chunk_bytes_and_subsets =
        futures::future::try_join_all(chunks.indices().into_iter().map(|chunk_indices| {
            let chunk_subset = subchunk_grid
                .subset(&chunk_indices)
                .expect("matching dimensionality")
                .expect("subchunk always within shard");
            let decode = &decode_subchunk_subset;
            decode(chunk_indices, chunk_subset)
        }))
        .await?;

    // Convert into an array
    merge_chunks(chunk_bytes_and_subsets, &array_subset.shape(), data_type)
}

#[expect(clippy::too_many_arguments)]
async fn partial_decode_indexer<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>(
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
    let options = &options;
    let resources = &resources;
    let decoded = {
        let mut values = Vec::with_capacity(groups.len());
        let mut results = futures::stream::iter(groups)
            .map(|(subchunk_index, group)| async move {
                let shard_index_idx = usize::try_from(subchunk_index).unwrap();
                let bytes = if let Some((offset, size)) =
                    super::subchunk_offset_size(shard_index, shard_index_idx)
                {
                    let decoder = get_subchunk_partial_decoder(
                        input_handle,
                        &group.subchunk_shape,
                        inner_codecs,
                        options,
                        resources,
                        offset,
                        size,
                    )
                    .await?;
                    decoder
                        .partial_decode(&group, options, resources)
                        .await?
                        .into_owned()
                } else {
                    ArrayBytes::new_fill_value(data_type, group.len(), fill_value)?
                };
                Ok::<_, CodecError>((bytes, group.positions))
            })
            .buffer_unordered(subchunk_concurrent_limit);

        while let Some(value) = results.try_next().await? {
            values.push(value);
        }
        values
    };
    super::merge_indexer_subchunks(decoded, usize::try_from(indexer.len()).unwrap(), data_type)
}

/// Decode the elements of `indexer` into `output_target` by scattering each subchunk group directly.
///
/// The `indexer` must be validated against the shard shape.
#[expect(clippy::too_many_arguments)]
async fn partial_decode_fixed_indexer_into<T: AsyncBytesPartialDecoderTraits + ?Sized + 'static>(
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
    let resources = &resources;
    let subchunk_decoder = async |subchunk_index: u64, subchunk_shape: &[NonZeroU64]| {
        let shard_index_idx = usize::try_from(subchunk_index).unwrap();
        if let Some((offset, size)) = super::subchunk_offset_size(shard_index, shard_index_idx) {
            get_subchunk_partial_decoder(
                input_handle,
                subchunk_shape,
                inner_codecs,
                options,
                resources,
                offset,
                size,
            )
            .await
            .map(Some)
        } else {
            Ok(None)
        }
    };

    if groups.len() == 1 {
        // Positions within a group are ascending and cover every element, so decode in place
        let (subchunk_index, group) = groups.into_iter().next().expect("one group");
        return if let Some(decoder) =
            subchunk_decoder(subchunk_index, &group.subchunk_shape).await?
        {
            decoder
                .partial_decode_into(&group, output_target, options, resources)
                .await
        } else {
            copy_fill_value_into(data_type, fill_value, output_target)
        };
    }

    futures::stream::iter(groups)
        .map(|(subchunk_index, group)| async move {
            let bytes = if let Some(decoder) =
                subchunk_decoder(subchunk_index, &group.subchunk_shape).await?
            {
                Some(
                    decoder
                        .partial_decode(&group, options, resources)
                        .await?
                        .into_owned(),
                )
            } else {
                None
            };
            Ok::<_, CodecError>((group.positions, bytes))
        })
        .buffer_unordered(subchunk_concurrent_limit)
        .try_for_each(|(positions, bytes)| {
            let result = if let Some(bytes) = bytes {
                decode_into_array_bytes_target_elements(
                    data_type,
                    &bytes,
                    &positions,
                    output_target,
                )
            } else {
                copy_fill_value_into_elements(data_type, fill_value, &positions, output_target)
            };
            futures::future::ready(result)
        })
        .await
}
