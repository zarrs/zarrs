//! The `sharding` array to bytes codec (Core).
//!
//! Sharding logically splits chunks (shards) into sub-chunks (inner chunks) that can be individually compressed and accessed.
//! This allows to colocate multiple chunks within one storage object, bundling them in shards.
//!
//! The [`ShardingCodecBuilder`] can help with creating a [`ShardingCodec`].
//!
//! ### Non-Divisible Subchunk Shapes
//! The subchunk shape need not evenly divide the shard shape.
//! Subchunks straddling the shard boundary are clipped to the shard shape.
//! For example, a subchunk shape of `[12]` with a shard shape of `[30]` has subchunks with shapes `[12]`, `[12]`, and `[6]`.
//!
//! <div class="warning">
//! Non-divisible subchunk shapes are proposed in <a href="https://github.com/zarr-developers/zarr-specs/pull/370">zarr-specs #370</a> (sharding 1.1-draft), but are not yet part of the specification.
//! Implementations of version 1.0 of the sharding specification must reject such arrays.
//! Existing arrays can be opened, but [`ArrayBuilder::build`](crate::array::ArrayBuilder::build) does not create them.
//! </div>
//!
//! ### Compatible Implementations
//! This is a core codec and should be compatible with all Zarr V3 implementations that support it.
//! Non-divisible subchunk shapes may be incompatible with other implementations.
//!
//! ### Specification
//!
//! - <https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html>
//! - <https://github.com/zarr-developers/zarr-extensions/tree/main/codecs/sharding_indexed>
//!
//! ### Codec `name` Aliases (Zarr V3)
//! - `sharding_indexed`
//!
//! ### Codec `configuration` Example - [`ShardingCodecConfiguration`]:
//! ```rust
//! # let JSON = r#"
//! {
//!     "chunk_shape": [32, 32, 32],
//!     "codecs": [
//!         {
//!             "name": "endian",
//!             "configuration": {
//!                 "endian": "little"
//!             }
//!         },
//!         {
//!             "name": "gzip",
//!             "configuration": {
//!                 "level": 1
//!             }
//!         }
//!     ],
//!     "index_codecs": [
//!         {
//!             "name": "endian",
//!             "configuration": {
//!                 "endian": "little"
//!             }
//!         },
//!         { "name": "crc32c" }
//!     ]
//! }
//! # "#;
//! # use zarrs::metadata_ext::codec::sharding::ShardingCodecConfigurationV1;
//! # serde_json::from_str::<ShardingCodecConfigurationV1>(JSON).unwrap();
//! ```

#[cfg(test)]
mod indexer_tests;
mod sharding_codec;
mod sharding_codec_builder;
mod sharding_options;
mod sharding_partial_encode_planner;
mod sharding_planner;

#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
use zarrs_chunk_grid::{ChunkGridTraits, IndexerIterator};
use zarrs_codec::plan::{ByteSource, Reads};
use zarrs_codec::{ArrayBytesMask, ComputeResources, CowBytes, InvalidNumberOfElementsError};
use zarrs_storage::byte_range::ByteRange;

use crate::IntoConcurrentLimitIterator;

#[cfg(test)]
use crate::array::FillValue;
use crate::array::array_bytes_internal::split_optional;
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::concurrency::split_compute_resources;
use crate::array::{
    ArrayBytes, ArrayIndices, BytesRepresentation, ChunkGrid, ChunkShape, CodecChain,
    CodecChainBound, DataType, Indexer, IndexerError, RecommendedConcurrency, ravel_indices,
};
pub use sharding_codec::{ShardingCodec, ShardingCodecBound};
pub use sharding_codec_builder::ShardingCodecBuilder;
pub(crate) use sharding_options::RequireDivisibleSubchunks;
pub use sharding_options::{ShardingCodecOptions, SubchunkWriteOrder};
use zarrs_codec::{
    ArrayCodecTraits, ArrayToBytesCodecTraits, ChunkGridDecoded, Codec, CodecError, CodecOptions,
    CodecPluginV3, CodecTraitsV3,
};
use zarrs_metadata::v3::MetadataV3;
pub use zarrs_metadata_ext::codec::sharding::{
    ShardingCodecConfiguration, ShardingCodecConfigurationV1, ShardingIndexLocation,
};

zarrs_plugin::impl_extension_aliases!(ShardingCodec, v3: "sharding_indexed");

// Register the V3 codec.
inventory::submit! {
    CodecPluginV3::new::<ShardingCodec>()
}

fn nested_local_subchunk_grids(
    subchunk_grid: ChunkGrid,
    inner_codecs: &CodecChainBound,
) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
    let mapped_subchunk_grid = ChunkGridDecoded::Array(subchunk_grid.clone());
    let mut subchunk_grids = vec![Some(subchunk_grid)];
    if let Some(codec) = inner_codecs.as_subchunking() {
        subchunk_grids.extend(
            codec
                .decoded_subchunk_grids((&mapped_subchunk_grid).into())
                .map_err(|err| CodecError::Other(err.to_string()))?
                .into_iter()
                .map(|grid| match grid {
                    ChunkGridDecoded::Array(grid) => Some(grid),
                    ChunkGridDecoded::None | ChunkGridDecoded::ChunkLocal => None,
                }),
        );
    }
    Ok(subchunk_grids)
}

/// Return the subchunk codec hierarchy of a shard encoded with `inner_codecs`.
///
/// The subchunks of a shard are encoded with the inner codecs, and any subchunks nested inside
/// those subchunks are encoded with the subchunk codecs of the inner codecs.
fn nested_subchunk_codecs(
    inner_codecs: &Arc<CodecChainBound>,
) -> Vec<Arc<dyn ArrayToBytesCodecTraits>> {
    let mut codecs: Vec<Arc<dyn ArrayToBytesCodecTraits>> =
        vec![ArrayToBytesCodecTraits::into_dyn(inner_codecs.clone())];
    if let Some(codec) = inner_codecs.as_subchunking() {
        codecs.extend(codec.subchunk_codecs());
    }
    codecs
}

impl CodecTraitsV3 for ShardingCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, zarrs_codec::CodecCreateError> {
        let configuration: ShardingCodecConfiguration = metadata.to_typed_configuration()?;
        let codec = Arc::new(ShardingCodec::new_with_configuration(&configuration)?);
        Ok(Codec::ArrayToBytes(codec))
    }
}

fn calculate_chunks_per_shard(
    shard_shape: &[NonZeroU64],
    subchunk_shape: &[NonZeroU64],
) -> Result<SmallVec<[NonZeroU64; 4]>, CodecError> {
    if shard_shape.len() != subchunk_shape.len() {
        return Err(CodecError::Other(format!(
            "subchunk shape {subchunk_shape:?} dimensionality does not match shard shape {shard_shape:?}"
        )));
    }
    // Subchunks straddling the shard boundary are clipped to the shard shape
    // See https://github.com/zarr-developers/zarr-specs/pull/370
    Ok(std::iter::zip(shard_shape, subchunk_shape)
        .map(|(s, c)| s.div_ceil(*c))
        .collect())
}

/// Return the subchunk grid of a shard, with subchunks straddling the shard boundary clipped to the shard shape.
fn subchunk_grid(
    shard_shape: &[NonZeroU64],
    subchunk_shape: &[NonZeroU64],
) -> Result<RegularBoundedChunkGrid, CodecError> {
    Ok(RegularBoundedChunkGrid::new(
        bytemuck::must_cast_slice(shard_shape).to_vec(),
        subchunk_shape.to_vec(),
    )?)
}

fn sharding_index_shape(chunks_per_shard: &[NonZeroU64]) -> SmallVec<[NonZeroU64; 5]> {
    let mut index_shape = SmallVec::with_capacity(chunks_per_shard.len() + 1);
    index_shape.extend_from_slice(chunks_per_shard);
    index_shape.push(const { NonZeroU64::new(2).unwrap() });
    index_shape
}

/// Decoded shard index entries and the reported length of the stored shard, if known.
type StoredShardIndex = (Vec<u64>, Option<u64>);

/// The shape, encoded size and byte range of a shard index.
pub(super) struct ShardIndexLayout {
    shape: SmallVec<[NonZeroU64; 5]>,
    encoded_size: u64,
    byte_range: ByteRange,
}

impl ShardingCodecBound {
    /// Returns the index layout of a shard of `shard_shape`.
    ///
    /// # Errors
    /// Returns an error if `shard_shape` does not match the subchunk dimensionality, or the index codecs have a variable size.
    fn index_layout(&self, shard_shape: &[NonZeroU64]) -> Result<ShardIndexLayout, CodecError> {
        self.index_layout_from_chunks(&calculate_chunks_per_shard(
            shard_shape,
            &self.subchunk_shape,
        )?)
    }

    /// Returns the index layout of a shard with `chunks_per_shard` subchunks along each dimension.
    ///
    /// # Errors
    /// Returns an error if the index codecs have a variable size.
    fn index_layout_from_chunks(
        &self,
        chunks_per_shard: &[NonZeroU64],
    ) -> Result<ShardIndexLayout, CodecError> {
        let shape = sharding_index_shape(chunks_per_shard);
        let encoded_size = compute_index_encoded_size(&self.index_codecs, &shape)?;
        let byte_range = match self.index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(encoded_size),
        };
        Ok(ShardIndexLayout {
            shape,
            encoded_size,
            byte_range,
        })
    }

    /// Decode the shard index from the `reads` of [`ShardIndexLayout::byte_range`].
    ///
    /// Returns the index entries and the reported shard size, or [`None`] if the shard is missing.
    ///
    /// # Errors
    /// Returns an error if the reads are empty or the shard index is invalid.
    fn decode_index_from_reads(
        &self,
        layout: &ShardIndexLayout,
        reads: Reads<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Option<StoredShardIndex>, CodecError> {
        let Some((encoded_index, total_size)) = reads.into_single_with_size()? else {
            return Ok(None);
        };
        let entries = decode_shard_index(
            &encoded_index,
            &layout.shape,
            &self.index_codecs,
            self.index_location,
            options,
            resources,
        )?;
        Ok(Some((entries, total_size)))
    }
}

fn compute_index_encoded_size(
    index_codecs: &CodecChainBound,
    sharding_index_shape: &[NonZeroU64],
) -> Result<u64, CodecError> {
    let bytes_representation = index_codecs.encoded_representation(sharding_index_shape)?;
    match bytes_representation {
        BytesRepresentation::FixedSize(size) => Ok(size),
        BytesRepresentation::BoundedSize(_) | BytesRepresentation::UnboundedSize => {
            Err(CodecError::Other(
                "the array index cannot include a variable size output codec".to_string(),
            ))
        }
    }
}

/// Decode and validate a shard index.
///
/// Returns an error if a subchunk span overflows or overlaps the shard index at the start of the shard.
fn decode_shard_index(
    encoded_shard_index: &[u8],
    index_shape: &[NonZeroU64],
    index_codecs: &CodecChainBound,
    index_location: ShardingIndexLocation,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<Vec<u64>, CodecError> {
    // Decode the shard index
    let decoded_shard_index = index_codecs.decode(
        CowBytes::Borrowed(encoded_shard_index),
        index_shape,
        options,
        resources,
    )?;
    let decoded_shard_index = decoded_shard_index.into_fixed()?;
    let shard_index: Vec<u64> = decoded_shard_index
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u64::from_ne_bytes(*v))
        .collect();

    // Validate the subchunk spans
    let data_start = match index_location {
        ShardingIndexLocation::Start => encoded_shard_index.len() as u64,
        ShardingIndexLocation::End => 0,
    };
    // `end < u64::MAX` also rejects an entry with only one of its offset or size missing
    let valid = |&[offset, size]: &[u64; 2]| {
        (offset, size) == (u64::MAX, u64::MAX)
            || (offset >= data_start && offset.checked_add(size).is_some_and(|end| end < u64::MAX))
    };
    if shard_index.as_chunks::<2>().0.iter().all(valid) {
        Ok(shard_index)
    } else {
        Err(shard_index_out_of_bounds())
    }
}

/// A decoded shard index and the data region of its encoded shard.
pub(crate) struct ShardIndex {
    entries: Vec<u64>,
    data_region: Range<usize>,
}

impl std::ops::Deref for ShardIndex {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        &self.entries
    }
}

impl ShardIndex {
    fn into_entries(self) -> Vec<u64> {
        self.entries
    }

    /// Returns the byte range of the subchunk at `subchunk_index` in the encoded shard, or [`None`] if it is empty.
    ///
    /// # Errors
    /// Returns an error if `subchunk_index` is out of bounds, or the subchunk is not within the shard data.
    fn subchunk_range(&self, subchunk_index: usize) -> Result<Option<Range<usize>>, CodecError> {
        // usize -> u64 is lossless on all supported targets
        let region = ShardDataRegion {
            start: self.data_region.start as u64,
            end: Some(self.data_region.end as u64),
        };
        region
            .subchunk_range(&self.entries, subchunk_index)?
            .map(|range| {
                // The range is within the data region, so it fits in usize
                Ok(
                    usize::try_from(range.start).map_err(|_| shard_index_out_of_bounds())?
                        ..usize::try_from(range.end).map_err(|_| shard_index_out_of_bounds())?,
                )
            })
            .transpose()
    }
}

/// The region of an encoded shard that holds its subchunks.
#[derive(Clone, Copy, Debug)]
struct ShardDataRegion {
    start: u64,
    /// The end of the region, or [`None`] if the length of the encoded shard is unknown.
    end: Option<u64>,
}

impl ShardDataRegion {
    /// Returns the data region of an encoded shard with an index of `index_encoded_size` bytes.
    ///
    /// # Errors
    /// Returns an error if `shard_len` is known and smaller than the index.
    fn new(
        index_encoded_size: u64,
        index_location: ShardingIndexLocation,
        shard_len: Option<u64>,
    ) -> Result<Self, CodecError> {
        let (start, end) = match index_location {
            ShardingIndexLocation::Start => (index_encoded_size, shard_len),
            ShardingIndexLocation::End => (
                0,
                shard_len
                    .map(|len| {
                        len.checked_sub(index_encoded_size)
                            .ok_or_else(shard_index_out_of_bounds)
                    })
                    .transpose()?,
            ),
        };
        Ok(Self { start, end })
    }

    /// Returns the byte range of the subchunk at `subchunk_index` in `shard_index`, or [`None`] if it is empty.
    ///
    /// # Errors
    /// Returns an error if `subchunk_index` is out of bounds, or the subchunk is not within the region.
    fn subchunk_range(
        self,
        shard_index: &[u64],
        subchunk_index: usize,
    ) -> Result<Option<Range<u64>>, CodecError> {
        let &[offset, size] = shard_index
            .as_chunks::<2>()
            .0
            .get(subchunk_index)
            .ok_or_else(|| {
                CodecError::from("subchunk index is out of bounds of the shard index")
            })?;
        if offset == u64::MAX && size == u64::MAX {
            return Ok(None);
        }
        offset
            .checked_add(size)
            .filter(|&end| offset >= self.start && self.end.is_none_or(|data_end| end <= data_end))
            .map(|end| Some(offset..end))
            .ok_or_else(shard_index_out_of_bounds)
    }
}

/// Returns a window of `source` over the validated subchunk byte `range`.
fn subchunk_source<'a>(
    source: &ByteSource<'a>,
    range: &Range<u64>,
) -> Result<ByteSource<'a>, CodecError> {
    source
        .interval(range.start, range.end - range.start)
        .map_err(|_| shard_index_out_of_bounds())
}

/// Returns a zero-copy slice of the in-memory encoded `shard` over the subchunk byte `range`.
fn subchunk_slice<'a>(
    shard: &CowBytes<'a>,
    range: &Range<u64>,
) -> Result<CowBytes<'a>, CodecError> {
    let start = usize::try_from(range.start).map_err(|_| shard_index_out_of_bounds())?;
    let end = usize::try_from(range.end).map_err(|_| shard_index_out_of_bounds())?;
    if start > end || end > shard.len() {
        return Err(shard_index_out_of_bounds());
    }
    Ok(shard.slice(start..end))
}

/// Check the encoded size of a subchunk in a shard index against the inner codecs.
///
/// Returns an error if the inner codecs have a fixed encoded size that differs from `size`.
fn validate_subchunk_encoded_size(
    inner_codecs: &CodecChainBound,
    subchunk_shape: &[NonZeroU64],
    size: u64,
) -> Result<(), CodecError> {
    if let BytesRepresentation::FixedSize(fixed_size) =
        inner_codecs.encoded_representation(subchunk_shape)?
        && fixed_size != size
    {
        return Err(CodecError::Other(format!(
            "The shard index has an encoded subchunk of {size} bytes, but its encoded size is {fixed_size} bytes. The chunk may be corrupted."
        )));
    }
    Ok(())
}

/// Selected elements in one subchunk, in their original indexer order.
struct SubchunkIndices {
    /// The shape of the subchunk, clipped to the shard shape.
    subchunk_shape: ChunkShape,
    /// The indices of each element within the subchunk, flattened.
    indices: Vec<u64>,
    /// The position of each element in the shard indexer.
    positions: Vec<usize>,
}

impl SubchunkIndices {
    fn new(subchunk_shape: ChunkShape) -> Self {
        Self {
            subchunk_shape,
            indices: Vec::new(),
            positions: Vec::new(),
        }
    }

    fn elements(&self) -> std::slice::ChunksExact<'_, u64> {
        self.indices.chunks_exact(self.dimensionality())
    }
}

impl Indexer for SubchunkIndices {
    fn dimensionality(&self) -> usize {
        self.subchunk_shape.len()
    }

    fn len(&self) -> u64 {
        self.positions.len() as u64
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.len()]
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        if self.dimensionality() != array_shape.len() {
            return Err(IndexerError::new_incompatible_dimensionality(
                self.dimensionality(),
                array_shape.len(),
            ));
        }
        self.elements().try_for_each(|indices| {
            if std::iter::zip(indices, array_shape).any(|(index, size)| index >= size) {
                Err(IndexerError::new_oob(
                    indices.to_vec(),
                    array_shape.to_vec(),
                ))
            } else {
                Ok(())
            }
        })
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        let dimensionality = self.dimensionality();
        let indices = self.indices.clone();
        Box::new((0..self.positions.len()).map(move |element| {
            indices[element * dimensionality..(element + 1) * dimensionality]
                .iter()
                .copied()
                .collect()
        }))
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        if self.dimensionality() != array_shape.len() {
            return Err(IndexerError::new_incompatible_dimensionality(
                self.dimensionality(),
                array_shape.len(),
            ));
        }
        let elements = self.elements();
        let mut linearised_indices = Vec::with_capacity(elements.size_hint().0);
        for indices in elements {
            linearised_indices
                .push(ravel_indices(indices, array_shape).ok_or_else(|| {
                    IndexerError::new_oob(indices.to_vec(), array_shape.to_vec())
                })?);
        }
        Ok(Box::new(linearised_indices.into_iter()))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        Ok(Box::new(
            self.iter_linearised_indices(array_shape)?
                .map(|index| (index, 1)),
        ))
    }
}

/// Group a validated shard indexer by subchunk, retaining duplicate coordinates.
///
/// Groups are ordered by raveled subchunk index.
fn group_indices_by_subchunk(
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    indexer: &dyn Indexer,
) -> Result<BTreeMap<u64, SubchunkIndices>, CodecError> {
    let mut groups: BTreeMap<u64, SubchunkIndices> = BTreeMap::new();
    let mut num_elements = 0usize;
    for (position, indices) in indexer.iter_indices().enumerate() {
        num_elements = position + 1;
        if indices.len() != subchunk_shape.len() {
            return Err(CodecError::IncompatibleDimensionalityError(
                zarrs_chunk_grid::IncompatibleDimensionalityError::new(
                    indices.len(),
                    subchunk_shape.len(),
                ),
            ));
        }
        let subchunk_indices: ArrayIndices = std::iter::zip(&indices, subchunk_shape)
            .map(|(&i, &cs)| i / cs)
            .collect();
        let subchunk_index = ravel_indices(&subchunk_indices, subchunk_grid.grid_shape())
            .ok_or_else(|| {
                CodecError::Other("indexer coordinate out of bounds of shard".to_string())
            })?;
        let group = match groups.entry(subchunk_index) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let shape = subchunk_grid
                    .chunk_shape(&subchunk_indices)
                    .map_err(CodecError::IncompatibleDimensionalityError)?
                    .ok_or_else(|| {
                        CodecError::Other("indexer coordinate out of bounds of shard".to_string())
                    })?;
                entry.insert(SubchunkIndices::new(shape))
            }
        };
        group
            .indices
            .extend(std::iter::zip(&indices, subchunk_shape).map(|(&i, &cs)| i % cs));
        group.positions.push(position);
    }
    let num_elements = num_elements as u64;
    if num_elements != indexer.len() {
        return Err(InvalidNumberOfElementsError::new(num_elements, indexer.len()).into());
    }
    Ok(groups)
}

/// Restore indexer order after independently decoding each subchunk's selected elements.
fn merge_indexer_subchunks(
    groups: Vec<(ArrayBytes<'static>, Vec<usize>)>,
    num_elements: usize,
    data_type: &DataType,
) -> Result<ArrayBytes<'static>, CodecError> {
    let mut num_decoded = 0;
    for (bytes, positions) in &groups {
        bytes.validate(positions.len() as u64, data_type)?;
        num_decoded += positions.len();
    }
    if num_decoded != num_elements {
        return Err(CodecError::Other(format!(
            "indexer yielded {num_decoded} elements, but has a length of {num_elements}"
        )));
    }
    merge_validated_indexer_subchunks(groups, num_elements, data_type)
}

/// Merge subchunk groups validated by [`merge_indexer_subchunks`].
fn merge_validated_indexer_subchunks(
    groups: Vec<(ArrayBytes<'static>, Vec<usize>)>,
    num_elements: usize,
    data_type: &DataType,
) -> Result<ArrayBytes<'static>, CodecError> {
    if groups.len() == 1 {
        // Positions within a group are ascending and cover every element, so already in order
        let (bytes, _) = groups.into_iter().next().expect("one group");
        return Ok(bytes);
    }
    if let Some(inner_data_type) = data_type.optional_inner() {
        // Merge the inner data and validity mask independently
        let (data_groups, mask_groups) = split_optional(groups)?;
        let data = merge_validated_indexer_subchunks(data_groups, num_elements, inner_data_type)?;
        let mask = merge_validated_indexer_subchunks(
            mask_groups,
            num_elements,
            &crate::array::data_type::uint8(),
        )?;
        // SAFETY: the output is zero-initialised and receives only source mask values
        let mask = unsafe { ArrayBytesMask::new_unchecked(mask.into_fixed()?) };
        return Ok(data.with_optional_mask(mask));
    }
    if let DataType::Fixed(fixed) = data_type {
        let element_size = fixed.size();
        let mut output = vec![0; num_elements * element_size];
        for (bytes, positions) in groups {
            let bytes = bytes.into_fixed()?;
            for (element, position) in positions.into_iter().enumerate() {
                output[position * element_size..(position + 1) * element_size]
                    .copy_from_slice(&bytes[element * element_size..(element + 1) * element_size]);
            }
        }
        Ok(output.into())
    } else {
        let groups = groups
            .into_iter()
            .map(|(bytes, positions)| Ok((positions, bytes.into_variable()?)))
            .collect::<Result<Vec<_>, CodecError>>()?;
        let mut elements: Vec<&[u8]> = vec![&[]; num_elements];
        let mut bytes_len = 0;
        for (positions, bytes) in &groups {
            for (element, &position) in positions.iter().enumerate() {
                let value = &bytes.bytes()[bytes.offsets().element_range(element)];
                elements[position] = value;
                bytes_len += value.len();
            }
        }
        let mut bytes = Vec::with_capacity(bytes_len);
        let mut offsets = Vec::with_capacity(num_elements + 1);
        offsets.push(0);
        for element in elements {
            bytes.extend_from_slice(element);
            offsets.push(bytes.len());
        }
        Ok(ArrayBytes::new_vlen(
            bytes,
            crate::array::array_bytes_internal::offsets_from_usize(offsets)?,
        )?)
    }
}

/// An update to a subchunk from a partial encode.
struct SubchunkUpdate<'a> {
    /// The raveled subchunk index within the shard.
    subchunk_index: u64,
    /// The shape of the subchunk, clipped to the shard shape.
    subchunk_shape: ChunkShape,
    /// The updated elements, relative to the subchunk origin.
    indexer: Box<dyn Indexer>,
    /// The updated element bytes, in `indexer` order.
    bytes: ArrayBytes<'a>,
    /// Whether the subchunk is entirely overwritten, so its existing data need not be read.
    fully_covered: bool,
}

/// Lightweight 1D [`Indexer`] over element positions, avoiding `Vec<ArrayIndices>` allocations.
struct Positions1D<'a>(&'a [usize]);

impl Indexer for Positions1D<'_> {
    fn dimensionality(&self) -> usize {
        1
    }

    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.len()]
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        if array_shape.len() != 1 {
            return Err(IndexerError::new_incompatible_dimensionality(
                1,
                array_shape.len(),
            ));
        }
        let len = array_shape[0];
        for &pos in self.0 {
            let pos_u64 = pos as u64;
            if pos_u64 >= len {
                return Err(IndexerError::new_oob(vec![pos_u64], array_shape.to_vec()));
            }
        }
        Ok(())
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        let positions: Vec<u64> = self.0.iter().map(|&p| p as u64).collect();
        Box::new(positions.into_iter().map(|p| std::iter::once(p).collect()))
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        self.validate(array_shape)?;
        let positions: Vec<u64> = self.0.iter().map(|&p| p as u64).collect();
        Ok(Box::new(positions.into_iter()))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        Ok(Box::new(
            self.iter_linearised_indices(array_shape)?
                .map(|index| (index, 1)),
        ))
    }
}

/// Split a shard-level partial encode into updates of each intersected subchunk.
///
/// The `indexer` must be validated against the shard shape.
fn subchunk_updates<'a>(
    chunk_grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    bytes: &'a ArrayBytes<'_>,
    data_type: &DataType,
    concurrent_limit: usize,
) -> Result<Vec<SubchunkUpdate<'a>>, CodecError> {
    if let Some(subset) = indexer.as_array_subset() {
        let subchunks = chunk_grid
            .chunks_in_array_subset(subset)?
            .expect("subchunks always within shard");
        let subset_start = subset.start();
        let subset_shape = subset.shape();

        let extract_one =
            |subchunk_indices: ArrayIndices| -> Result<SubchunkUpdate<'a>, CodecError> {
                let subchunk_index = ravel_indices(&subchunk_indices, chunk_grid.grid_shape())
                    .expect("inbounds chunk");
                let subchunk_subset = chunk_grid
                    .subset(&subchunk_indices)
                    .expect("matching dimensionality")
                    .expect("subchunk always within shard");
                let fully_covered = subchunk_subset.inbounds(subset);
                let overlap = subset.overlap(&subchunk_subset).unwrap();
                let bytes = bytes.extract_array_subset(
                    &overlap.relative_to(&subset_start).unwrap(),
                    &subset_shape,
                    data_type,
                )?;
                Ok(SubchunkUpdate {
                    subchunk_index,
                    subchunk_shape: subchunk_subset.chunk_shape().expect("nonempty subchunk"),
                    indexer: Box::new(overlap.relative_to(subchunk_subset.start()).unwrap()),
                    bytes,
                    fully_covered,
                })
            };

        if concurrent_limit <= 1 || subchunks.num_elements() <= 1 {
            subchunks.indices().into_iter().map(extract_one).collect()
        } else {
            subchunks
                .indices()
                .concurrent_limit(concurrent_limit)
                .map(extract_one)
                .collect()
        }
    } else {
        let groups = group_indices_by_subchunk(chunk_grid, subchunk_shape, indexer)?;
        let bytes_shape = [indexer.len()];
        groups
            .into_iter()
            .map(|(subchunk_index, group)| {
                let extracted = bytes.extract_array_subset(
                    &Positions1D(&group.positions),
                    &bytes_shape,
                    data_type,
                )?;
                Ok(SubchunkUpdate {
                    subchunk_index,
                    subchunk_shape: group.subchunk_shape.clone(),
                    indexer: Box::new(group),
                    bytes: extracted,
                    // Duplicate indices are permitted, so coverage is not tracked
                    fully_covered: false,
                })
            })
            .collect()
    }
}

fn missing_retained_subchunks() -> CodecError {
    CodecError::from("the shard is missing but its index references stored subchunks")
}

/// An encoded subchunk in a corrupt shard index exceeds the maximum shard size.
fn invalid_shard_index() -> CodecError {
    CodecError::from("the shard index has an encoded subchunk beyond the maximum shard size")
}

/// The shard index references bytes outside of the encoded subchunks of a shard.
fn shard_index_out_of_bounds() -> CodecError {
    CodecError::from("The shard index references out-of-bounds bytes. The chunk may be corrupted.")
}

fn get_concurrent_target_and_resources(
    inner_codecs: &CodecChainBound,
    subchunk_shape: &[NonZeroU64],
    num_subchunks: usize,
    resources: &ComputeResources,
) -> Result<(usize, ComputeResources), CodecError> {
    Ok(split_compute_resources(
        resources,
        &RecommendedConcurrency::new_maximum(num_subchunks),
        &inner_codecs.recommended_concurrency(subchunk_shape)?,
    ))
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::sync::{Arc, Mutex};

    use zarrs_codec::ArrayToBytesCodecDecodeIntoExt as _;

    use super::*;
    use crate::array::codec::SyncBytesPartialDecoderTraits;
    use crate::array::codec::bytes_to_bytes::test_unbounded::TestUnboundedCodec;
    use crate::array::{ArrayBytes, ArraySubset, ChunkShapeTraits, Resources, data_type};
    use zarrs_chunk_grid::Indexer;
    use zarrs_codec::{
        BytesToBytesCodecTraits, CodecSpecificOptions, UnboundArrayToBytesCodecTraits,
    };

    /// Decode a shard index with a single entry, without index codecs.
    fn decode_single_entry_shard_index(
        location: ShardingIndexLocation,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u64>, CodecError> {
        let codec =
            ShardingCodecBuilder::new(vec![NonZeroU64::new(1).unwrap()], &data_type::uint16())
                .index_bytes_to_bytes_codecs(vec![])
                .build();
        let index_codecs = codec
            .index_codecs
            .with_context(
                data_type::uint64(),
                Some(FillValue::from(u64::MAX)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let encoded: Vec<u8> = [offset, size]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        decode_shard_index(
            &encoded,
            &[NonZeroU64::new(1).unwrap(), NonZeroU64::new(2).unwrap()],
            &index_codecs,
            location,
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
    }

    #[test]
    fn decode_shard_index_validates_spans() {
        use ShardingIndexLocation::{End, Start};
        const INDEX_SIZE: u64 = size_of::<[u64; 2]>() as u64;
        for (location, offset, size, valid) in [
            (Start, u64::MAX, u64::MAX, true),
            (End, u64::MAX, u64::MAX, true),
            (End, 0, 0, true),
            (Start, INDEX_SIZE, 0, true),
            // Partially empty
            (Start, u64::MAX, 0, false),
            (End, u64::MAX, 0, false),
            (End, 0, u64::MAX, false),
            // Overflowing
            (End, u64::MAX - 1, 2, false),
            // In a leading index
            (Start, 0, 0, false),
        ] {
            assert_eq!(
                decode_single_entry_shard_index(location, offset, size).is_ok(),
                valid,
                "{location:?} ({offset}, {size})"
            );
        }
    }

    #[test]
    fn shard_index_subchunk_range_within_data_region() {
        let range = |offset, size| {
            let shard_index = ShardIndex {
                entries: vec![offset, size],
                data_region: 8..16,
            };
            shard_index.subchunk_range(0)
        };
        assert_eq!(range(u64::MAX, u64::MAX).unwrap(), None);
        assert_eq!(range(8, 8).unwrap(), Some(8..16));
        assert_eq!(range(10, 0).unwrap(), Some(10..10));
        assert_eq!(range(16, 0).unwrap(), Some(16..16));
        // Into the index
        assert!(range(7, 1).is_err());
        assert!(range(0, 0).is_err());
        // Beyond the shard
        assert!(range(16, 1).is_err());
        assert!(range(17, 0).is_err());
        // Half-missing or overflowing
        assert!(range(u64::MAX, 0).is_err());
        assert!(range(8, u64::MAX).is_err());
        assert!(range(u64::MAX - 1, 2).is_err());
    }

    fn get_concurrent_target(parallel: bool) -> usize {
        if parallel {
            rayon::current_num_threads()
        } else {
            1
        }
    }

    #[cfg(all(feature = "gzip", feature = "crc32c"))]
    const JSON_VALID2: &str = r#"{
    "chunk_shape": [1, 2, 2],
    "codecs": [
        {
            "name": "bytes",
            "configuration": {
                "endian": "little"
            }
        },
        {
            "name": "gzip",
            "configuration": {
                "level": 1
            }
        }
    ],
    "index_codecs": [
        {
            "name": "bytes",
            "configuration": {
                "endian": "little"
            }
        },
        { "name": "crc32c" }
    ]
}"#;

    const JSON_VALID3: &str = r#"{
    "chunk_shape": [2, 2],
    "codecs": [
        {
            "name": "bytes",
            "configuration": {
                "endian": "little"
            }
        }
    ],
    "index_codecs": [
        {
            "name": "bytes",
            "configuration": {
                "endian": "little"
            }
        }
    ],
    "index_location": "start"
}"#;

    enum FillValueAmount {
        Partial,
        All,
        None,
    }

    /// Every write order.
    fn subchunk_write_orders() -> Vec<SubchunkWriteOrder> {
        vec![
            SubchunkWriteOrder::Lexicographic,
            SubchunkWriteOrder::Colexicographic,
            SubchunkWriteOrder::Morton,
            SubchunkWriteOrder::Unordered,
        ]
    }

    /// Bit-interleaved Morton code, first axis most significant.
    fn morton_key(indices: &[u64]) -> u64 {
        let mut key = 0;
        for bit in (0..u64::BITS as usize / indices.len()).rev() {
            for &c in indices {
                key = (key << 1) | ((c >> bit) & 1);
            }
        }
        key
    }

    /// Assert the written subchunks (sorted by offset) appear in the order implied by `order`.
    ///
    /// Unordered orders are not checked.
    fn assert_subchunk_write_order(index: &[u64], order: SubchunkWriteOrder, grid_shape: &[u64]) {
        let mut written: Vec<(u64, u64)> = index
            .chunks(2)
            .enumerate()
            .filter(|(_, e)| e[0] != u64::MAX)
            .map(|(i, e)| (e[0], i as u64))
            .collect();
        written.sort_unstable();
        let actual: Vec<u64> = written.iter().map(|(_, i)| *i).collect();
        let mut expected = actual.clone();
        let unravel = |i: u64| crate::array::unravel_index(i, grid_shape).unwrap();
        match order {
            SubchunkWriteOrder::Unordered => return,
            SubchunkWriteOrder::C | SubchunkWriteOrder::Lexicographic => expected.sort_unstable(),
            SubchunkWriteOrder::Colexicographic => expected.sort_by_key(|&i| {
                let mut idx = unravel(i);
                idx.reverse();
                idx
            }),
            SubchunkWriteOrder::Morton => expected.sort_by_key(|&i| morton_key(&unravel(i))),
        }
        assert_eq!(actual, expected);
    }

    fn codec_sharding_round_trip_impl(
        options: &CodecOptions,
        resources: &Resources,
        unbounded: bool,
        index_at_end: bool,
        fill_value_amount: &FillValueAmount,
        bytes_to_bytes_codecs: Vec<Arc<dyn BytesToBytesCodecTraits>>,
        subchunk_write_order: SubchunkWriteOrder,
    ) {
        const NUM_AXES: usize = 3;
        let chunk_size = 16;
        let subchunk_size = 2;
        let chunk_shape = vec![NonZeroU64::new(chunk_size).unwrap(); NUM_AXES];
        let subchunk_shape = vec![NonZeroU64::new(subchunk_size).unwrap(); NUM_AXES];
        let data_type = data_type::uint16();
        let fill_value = FillValue::from(0u16);
        let elem_size = std::mem::size_of::<u16>();
        let elements: Vec<u16> = match fill_value_amount {
            FillValueAmount::All => vec![0u16; chunk_shape.num_elements_usize()],
            FillValueAmount::Partial => {
                // Two separate subsets, one entirely within a subchunk, other other crossing a boundary.
                // Three total chunks thus are written two..
                let subset1 = ArraySubset::new_with_ranges(&[(0..2), (0..2), (0..2)]);
                let subset2 = ArraySubset::new_with_ranges(&[(5..7), (0..2), (0..2)]);
                let mut data = vec![0u16; chunk_shape.num_elements_usize()];
                subset1
                    .iter_contiguous_byte_ranges(&[chunk_size; NUM_AXES], 2)
                    .unwrap()
                    .for_each(|r| {
                        let start = r.start as usize / elem_size;
                        let end = r.end as usize / elem_size;
                        data[start..end].fill(1);
                    });
                subset2
                    .iter_contiguous_byte_ranges(&[chunk_size; NUM_AXES], 2)
                    .unwrap()
                    .for_each(|r| {
                        let start = r.start as usize / elem_size;
                        let end = r.end as usize / elem_size;
                        data[start..end].fill(1);
                    });
                data
            }
            FillValueAmount::None => (1..=(chunk_shape.num_elements_usize() as u16)).collect(),
        };
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        let codec = sharding_codec(
            subchunk_shape,
            data_type,
            fill_value,
            index_at_end,
            subchunk_write_order,
            bytes_to_bytes_codecs,
            unbounded,
        );
        let codec = codec.as_any().downcast_ref::<ShardingCodecBound>().unwrap();
        let encoded = codec
            .encode(bytes.clone(), &chunk_shape, options, resources.compute())
            .unwrap();
        let decoded = codec
            .decode(encoded.clone(), &chunk_shape, options, resources.compute())
            .unwrap();
        assert_eq!(bytes, decoded);
        assert_ne!(encoded, decoded.into_fixed().unwrap());
        let index = codec
            .decode_index(
                &encoded,
                &codec
                    .index_layout_from_chunks(
                        &[NonZeroU64::new(chunk_size / subchunk_size).unwrap(); NUM_AXES],
                    )
                    .unwrap(),
                options,
                resources.compute(),
            )
            .unwrap();
        let grid_shape = [chunk_size / subchunk_size; NUM_AXES];
        let subchunk_write_order = codec.options.subchunk_write_order();
        match fill_value_amount {
            FillValueAmount::None => {
                assert_subchunk_write_order(&index, subchunk_write_order, &grid_shape);
            }
            FillValueAmount::Partial => {
                // 3 subchunks written, 2 entries (offset + len) each.
                assert_eq!(index.iter().filter(|e| **e != u64::MAX).count(), 6);
                assert_subchunk_write_order(&index, subchunk_write_order, &grid_shape);
            }
            FillValueAmount::All => assert_eq!(index[..], [u64::MAX; 8 * 8 * 8 * 2]),
        }
    }

    #[test]
    fn codec_sharding_round_trip1() {
        for subchunk_write_order in subchunk_write_orders() {
            for index_at_end in [true, false] {
                for fill_value_amount in [
                    FillValueAmount::All,
                    FillValueAmount::None,
                    FillValueAmount::Partial,
                ] {
                    for unbounded in [true, false] {
                        for parallel in [true, false] {
                            let concurrent_target = get_concurrent_target(parallel);
                            let options = CodecOptions::default();
                            let resources =
                                Resources::default().with_compute_target(concurrent_target);
                            codec_sharding_round_trip_impl(
                                &options,
                                &resources,
                                unbounded,
                                index_at_end,
                                &fill_value_amount,
                                vec![],
                                subchunk_write_order,
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "gzip")]
    #[cfg(feature = "crc32c")]
    #[test]
    fn codec_sharding_round_trip2() {
        use crate::array::codec::{Crc32cCodec, GzipCodec};
        for subchunk_write_order in [SubchunkWriteOrder::C, SubchunkWriteOrder::Unordered] {
            for index_at_end in [true, false] {
                for fill_value_amount in [
                    FillValueAmount::All,
                    FillValueAmount::None,
                    FillValueAmount::Partial,
                ] {
                    for unbounded in [true, false] {
                        for parallel in [true, false] {
                            let concurrent_target = get_concurrent_target(parallel);
                            let options = CodecOptions::default();
                            let resources =
                                Resources::default().with_compute_target(concurrent_target);
                            codec_sharding_round_trip_impl(
                                &options,
                                &resources,
                                unbounded,
                                index_at_end,
                                &fill_value_amount,
                                vec![
                                    Arc::new(GzipCodec::new(5).unwrap()),
                                    Arc::new(Crc32cCodec::new()),
                                ],
                                subchunk_write_order,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Shard and subchunk shapes where the subchunk shape does not evenly divide the shard shape.
    fn nondivisible_shapes() -> Vec<(Vec<u64>, Vec<u64>)> {
        vec![
            // One axis divisible, the other not
            (vec![16, 15], vec![4, 4]),
            // Subchunk larger than the shard
            (vec![5], vec![12]),
            (vec![7, 5, 3], vec![2, 2, 2]),
        ]
    }

    fn to_nonzero(shape: &[u64]) -> ChunkShape {
        shape.iter().map(|&s| NonZeroU64::new(s).unwrap()).collect()
    }

    fn sharding_codec(
        subchunk_shape: ChunkShape,
        data_type: DataType,
        fill_value: FillValue,
        index_at_end: bool,
        subchunk_write_order: SubchunkWriteOrder,
        mut bytes_to_bytes_codecs: Vec<Arc<dyn BytesToBytesCodecTraits>>,
        unbounded: bool,
    ) -> Arc<dyn ArrayToBytesCodecTraits> {
        if unbounded {
            bytes_to_bytes_codecs.push(Arc::new(TestUnboundedCodec::new()));
        }
        ShardingCodecBuilder::new(subchunk_shape, &data_type)
            .index_location(if index_at_end {
                ShardingIndexLocation::End
            } else {
                ShardingIndexLocation::Start
            })
            .bytes_to_bytes_codecs(bytes_to_bytes_codecs)
            .build()
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default().with_option(
                    ShardingCodecOptions::default().with_subchunk_write_order(subchunk_write_order),
                ),
            )
            .unwrap()
    }

    fn fill_value(data_type: &DataType) -> FillValue {
        if data_type.is_fixed() {
            FillValue::from(0u16)
        } else {
            FillValue::from("")
        }
    }

    /// Shard data that is not the fill value, except for the first subchunk.
    fn nondivisible_data(
        shard_shape: &[u64],
        subchunk_shape: &[u64],
        data_type: &DataType,
    ) -> ArrayBytes<'static> {
        let first_subchunk = ArraySubset::from(
            std::iter::zip(shard_shape, subchunk_shape).map(|(&s, &c)| 0..s.min(c)),
        );
        let num_elements = shard_shape.iter().product::<u64>();
        let is_fill =
            |i: u64| first_subchunk.contains(&crate::array::unravel_index(i, shard_shape).unwrap());
        if data_type.is_fixed() {
            let elements: Vec<u16> = (0..num_elements)
                .map(|i| {
                    if is_fill(i) {
                        0
                    } else {
                        u16::try_from(i).unwrap() + 1
                    }
                })
                .collect();
            crate::array::transmute_to_bytes_vec(elements).into()
        } else {
            let elements: Vec<String> = (0..num_elements)
                .map(|i| {
                    if is_fill(i) {
                        String::new()
                    } else {
                        i.to_string()
                    }
                })
                .collect();
            crate::array::Element::into_array_bytes(data_type, elements).unwrap()
        }
    }

    #[test]
    fn codec_sharding_round_trip_nondivisible() {
        let data_type = data_type::uint16();
        for (shard_shape, subchunk_shape) in nondivisible_shapes() {
            let shard_shape_nz = to_nonzero(&shard_shape);
            let chunks_per_shard =
                calculate_chunks_per_shard(&shard_shape_nz, &to_nonzero(&subchunk_shape)).unwrap();
            let bytes = nondivisible_data(&shard_shape, &subchunk_shape, &data_type);
            for (subchunk_write_order, index_at_end, unbounded, parallel) in itertools::iproduct!(
                subchunk_write_orders(),
                [true, false],
                [true, false],
                [true, false]
            ) {
                let codec = sharding_codec(
                    to_nonzero(&subchunk_shape),
                    data_type.clone(),
                    fill_value(&data_type),
                    index_at_end,
                    subchunk_write_order,
                    vec![],
                    unbounded,
                );
                let options = CodecOptions::default();
                let resources =
                    Resources::default().with_compute_target(get_concurrent_target(parallel));
                let encoded = codec
                    .encode(
                        bytes.clone(),
                        &shard_shape_nz,
                        &options,
                        resources.compute(),
                    )
                    .unwrap();
                let decoded = codec
                    .decode(
                        encoded.clone(),
                        &shard_shape_nz,
                        &options,
                        resources.compute(),
                    )
                    .unwrap();
                assert_eq!(bytes, decoded);

                // The index has one entry per (clipped) subchunk, and the fill value subchunk is empty
                let codec = codec.as_any().downcast_ref::<ShardingCodecBound>().unwrap();
                let index = codec
                    .decode_index(
                        &encoded,
                        &codec.index_layout_from_chunks(&chunks_per_shard).unwrap(),
                        &options,
                        resources.compute(),
                    )
                    .unwrap();
                assert_eq!(index.len() as u64, chunks_per_shard.num_elements_u64() * 2);
                assert_eq!(&index[..2], &[u64::MAX, u64::MAX]);
                assert_eq!(index.iter().filter(|&&v| v == u64::MAX).count(), 2);
                let grid_shape: Vec<u64> = chunks_per_shard.iter().map(|n| n.get()).collect();
                assert_subchunk_write_order(&index, subchunk_write_order, &grid_shape);

                // Decode into a larger output
                let output_shape: Vec<u64> = shard_shape.iter().map(|s| s + 2).collect();
                let output_subset = ArraySubset::new_with_start_shape(
                    vec![1; shard_shape.len()],
                    shard_shape.clone(),
                )
                .unwrap();
                let mut output =
                    vec![0u8; usize::try_from(output_shape.iter().product::<u64>()).unwrap() * 2];
                codec
                    .decode_into(
                        encoded.into(),
                        &shard_shape_nz,
                        &mut zarrs_codec::ArrayBytesTarget::Fixed(
                            super::indexer_tests::fixed_view(
                                &mut output,
                                &output_shape,
                                output_subset.clone(),
                            ),
                        ),
                        &options,
                        resources.compute(),
                    )
                    .unwrap();
                let output: ArrayBytes = output.into();
                assert_eq!(
                    output
                        .extract_array_subset(&output_subset, &output_shape, &data_type)
                        .unwrap(),
                    bytes
                );
            }
        }
    }

    #[test]
    fn codec_sharding_round_trip_nondivisible_vlen() {
        for (shard_shape, subchunk_shape) in nondivisible_shapes() {
            let shard_shape_nz = to_nonzero(&shard_shape);
            let num_elements = shard_shape.iter().product::<u64>();
            // The final element is the fill value, so the final subchunk may be empty
            let elements: Vec<String> = (0..num_elements)
                .map(|i| {
                    if i + 1 == num_elements {
                        String::new()
                    } else {
                        "a".repeat(usize::try_from(i % 5).unwrap() + 1)
                    }
                })
                .collect();
            let bytes =
                crate::array::Element::into_array_bytes(&data_type::string(), elements).unwrap();
            for index_at_end in [true, false] {
                for unbounded in [true, false] {
                    for order in subchunk_write_orders() {
                        let options = CodecOptions::default();
                        let codec = sharding_codec(
                            to_nonzero(&subchunk_shape),
                            data_type::string(),
                            FillValue::from(""),
                            index_at_end,
                            order,
                            vec![],
                            unbounded,
                        );
                        let encoded = codec
                            .encode(
                                bytes.clone(),
                                &shard_shape_nz,
                                &options,
                                &ComputeResources::default(),
                            )
                            .unwrap();
                        let decoded = codec
                            .decode(
                                encoded,
                                &shard_shape_nz,
                                &options,
                                &ComputeResources::default(),
                            )
                            .unwrap();
                        assert_eq!(bytes, decoded);
                    }
                }
            }
        }
    }

    /// An encoded shard with non evenly divisible subchunks, and the expected partial decodes of some indexers.
    struct NondivisiblePartialDecodeCase {
        shard_shape: ChunkShape,
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        encoded: CowBytes<'static>,
        expected: Vec<(Box<dyn Indexer>, ArrayBytes<'static>)>,
    }

    /// Partial decode cases, including regions at the final shard boundary.
    fn nondivisible_partial_decode_cases() -> Vec<NondivisiblePartialDecodeCase> {
        let mut cases = Vec::new();
        for data_type in [data_type::uint16(), data_type::string()] {
            for (shard_shape, subchunk_shape) in nondivisible_shapes() {
                let bytes = nondivisible_data(&shard_shape, &subchunk_shape, &data_type);
                for index_at_end in [true, false] {
                    for order in subchunk_write_orders() {
                        let codec = sharding_codec(
                            to_nonzero(&subchunk_shape),
                            data_type.clone(),
                            fill_value(&data_type),
                            index_at_end,
                            order,
                            vec![],
                            false,
                        );
                        let encoded = codec
                            .encode(
                                bytes.clone(),
                                &to_nonzero(&shard_shape),
                                &CodecOptions::default(),
                                &ComputeResources::default(),
                            )
                            .unwrap();
                        let indexers: Vec<Box<dyn Indexer>> = vec![
                            Box::new(ArraySubset::new_with_shape(shard_shape.clone())),
                            Box::new(ArraySubset::from(shard_shape.iter().map(|&s| (s - 1)..s))),
                            Box::new(ArraySubset::from(shard_shape.iter().map(|&s| (s / 2)..s))),
                            Box::new(vec![
                                shard_shape.iter().map(|&s| s - 1).collect::<ArrayIndices>(),
                                std::iter::repeat_n(0, shard_shape.len()).collect(),
                                shard_shape.iter().map(|&s| s / 2).collect(),
                                shard_shape.iter().map(|&s| s - 1).collect(),
                            ]),
                        ];
                        let expected = indexers
                            .into_iter()
                            .map(|indexer| {
                                let expected = bytes
                                    .extract_array_subset(
                                        indexer.as_ref(),
                                        &shard_shape,
                                        &data_type,
                                    )
                                    .unwrap()
                                    .into_owned();
                                (indexer, expected)
                            })
                            .collect();
                        cases.push(NondivisiblePartialDecodeCase {
                            shard_shape: to_nonzero(&shard_shape),
                            codec,
                            encoded,
                            expected,
                        });
                    }
                }
            }
        }
        cases
    }

    #[test]
    fn codec_sharding_partial_decode_nondivisible() {
        let options = CodecOptions::default();
        for case in nondivisible_partial_decode_cases() {
            let partial_decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
                case.codec,
                Arc::new(case.encoded),
                &case.shard_shape,
                &options,
                &Resources::default(),
            )
            .unwrap();
            for (indexer, expected) in case.expected {
                assert_eq!(
                    partial_decoder
                        .partial_decode(indexer.as_ref(), &options, &Resources::default())
                        .unwrap(),
                    expected
                );
            }
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_sharding_async_partial_decode_nondivisible() {
        let options = CodecOptions::default();
        for case in nondivisible_partial_decode_cases() {
            let partial_decoder =
                crate::array::codec::test_helpers::bound_a2b_async_partial_decoder(
                    case.codec,
                    Arc::new(case.encoded),
                    &case.shard_shape,
                    &options,
                    &Resources::default(),
                )
                .await
                .unwrap();
            for (indexer, expected) in case.expected {
                assert_eq!(
                    partial_decoder
                        .partial_decode(indexer.as_ref(), &options, &Resources::default())
                        .await
                        .unwrap(),
                    expected
                );
            }
        }
    }

    /// Regression test for <https://github.com/zarrs/zarrs/issues/444>.
    ///
    /// A DEFLATE encoder may emit more blocks than `size / 32768`, so the gzip
    /// encoded size of poorly compressible data can exceed a bound that assumes
    /// a minimum block size, overflowing the shard buffer.
    /// With gzip level 0 this is deterministic: `miniz_oxide` splits a 32768
    /// byte input into two stored blocks.
    #[cfg(feature = "gzip")]
    #[cfg(feature = "crc32c")]
    #[test]
    fn codec_sharding_gzip_stored_blocks_exceed_naive_bound() {
        use crate::array::codec::GzipCodec;
        let subchunk_shape = ChunkShape::from(vec![NonZeroU64::new(32768).unwrap()]);
        let shard_shape = vec![NonZeroU64::new(65536).unwrap()];
        let bytes: ArrayBytes = vec![1u8; 65536].into();
        for index_at_end in [true, false] {
            for parallel in [true, false] {
                let options = CodecOptions::default();
                let resources =
                    Resources::default().with_compute_target(get_concurrent_target(parallel));
                let codec = Arc::new(
                    ShardingCodecBuilder::new(subchunk_shape.clone(), &data_type::uint8())
                        .index_location(if index_at_end {
                            ShardingIndexLocation::End
                        } else {
                            ShardingIndexLocation::Start
                        })
                        .bytes_to_bytes_codecs(vec![Arc::new(GzipCodec::new(0).unwrap())])
                        .build(),
                )
                .with_context(
                    data_type::uint8(),
                    Some(FillValue::from(0u8)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
                let encoded = codec
                    .encode(bytes.clone(), &shard_shape, &options, resources.compute())
                    .unwrap();
                let decoded = codec
                    .decode(encoded, &shard_shape, &options, resources.compute())
                    .unwrap();
                assert_eq!(bytes, decoded);
            }
        }
    }

    #[cfg(feature = "async")]
    async fn codec_sharding_async_round_trip_impl(
        options: &CodecOptions,
        resources: &Resources,
        unbounded: bool,
        index_at_end: bool,
        all_fill_value: bool,
        mut bytes_to_bytes_codecs: Vec<Arc<dyn BytesToBytesCodecTraits>>,
    ) {
        let shape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint16();
        let fill_value = FillValue::from(0u16);
        let elements: Vec<u16> = if all_fill_value {
            vec![0; shape.num_elements_usize()]
        } else {
            (0..shape.num_elements_usize() as u16).collect()
        };
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        if unbounded {
            bytes_to_bytes_codecs.push(Arc::new(TestUnboundedCodec::new()));
        }
        let codec = Arc::new(
            ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint16())
                .index_location(if index_at_end {
                    ShardingIndexLocation::End
                } else {
                    ShardingIndexLocation::Start
                })
                .bytes_to_bytes_codecs(bytes_to_bytes_codecs)
                .build(),
        )
        .with_context(
            data_type,
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

        let encoded = codec
            .encode(bytes.clone(), &shape, options, resources.compute())
            .unwrap();
        let partial_decoder = crate::array::codec::test_helpers::bound_a2b_async_partial_decoder(
            codec,
            Arc::new(encoded.clone()),
            &shape,
            options,
            resources,
        )
        .await
        .unwrap();
        let decoded = partial_decoder
            .partial_decode(
                &ArraySubset::new_with_shape(shape.to_array_shape()),
                options,
                resources,
            )
            .await
            .unwrap();
        assert_eq!(bytes, decoded);
        assert_ne!(encoded, decoded.into_fixed().unwrap());
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_sharding_async_round_trip() {
        for index_at_end in [true, false] {
            for all_fill_value in [true, false] {
                for unbounded in [true, false] {
                    for parallel in [true, false] {
                        let concurrent_target = get_concurrent_target(parallel);
                        let options = CodecOptions::default();
                        let resources = Resources::default().with_compute_target(concurrent_target);
                        codec_sharding_async_round_trip_impl(
                            &options,
                            &resources,
                            unbounded,
                            index_at_end,
                            all_fill_value,
                            vec![],
                        )
                        .await;
                    }
                }
            }
        }
    }

    fn codec_sharding_partial_decode(
        options: &CodecOptions,
        resources: &Resources,
        unbounded: bool,
        index_at_end: bool,
        all_fill_value: bool,
    ) {
        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint8();
        let fill_value = FillValue::from(0u8);
        let elements: Vec<u8> = if all_fill_value {
            vec![0; chunk_shape.num_elements_usize()]
        } else {
            (0..chunk_shape.num_elements_usize() as u8).collect()
        };
        let answer: Vec<u8> = if all_fill_value {
            vec![0, 0]
        } else {
            vec![4, 8]
        };

        let bytes: ArrayBytes = elements.into();

        let bytes_to_bytes_codecs: Vec<Arc<dyn BytesToBytesCodecTraits>> = if unbounded {
            vec![Arc::new(TestUnboundedCodec::new())]
        } else {
            vec![]
        };
        let codec = Arc::new(
            ShardingCodecBuilder::new(chunk_shape.clone(), &data_type)
                .index_location(if index_at_end {
                    ShardingIndexLocation::End
                } else {
                    ShardingIndexLocation::Start
                })
                .bytes_to_bytes_codecs(bytes_to_bytes_codecs)
                .build(),
        )
        .with_context(
            data_type.clone(),
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

        let encoded = codec
            .encode(bytes.clone(), &chunk_shape, options, resources.compute())
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..3, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
            codec,
            input_handle,
            &chunk_shape,
            options,
            resources,
        )
        .unwrap();
        let decoded_partial_chunk = partial_decoder
            .partial_decode(&decoded_region, options, resources)
            .unwrap();

        let decoded_partial_chunk: Vec<u8> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<1>()
            .0
            .iter()
            .map(|b| u8::from_ne_bytes(*b))
            .collect();
        assert_eq!(answer, decoded_partial_chunk);
    }

    #[test]
    fn codec_sharding_partial_decode_all() {
        for index_at_end in [true, false] {
            for all_fill_value in [true, false] {
                for unbounded in [true, false] {
                    for parallel in [true, false] {
                        let concurrent_target = get_concurrent_target(parallel);
                        let options = CodecOptions::default();
                        let resources = Resources::default().with_compute_target(concurrent_target);
                        codec_sharding_partial_decode(
                            &options,
                            &resources,
                            unbounded,
                            index_at_end,
                            all_fill_value,
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "async")]
    async fn codec_sharding_async_partial_decode(
        options: &CodecOptions,
        resources: &Resources,
        unbounded: bool,
        index_at_end: bool,
        all_fill_value: bool,
    ) {
        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint8();
        let fill_value = FillValue::from(0u8);
        let elements: Vec<u8> = if all_fill_value {
            vec![0; chunk_shape.num_elements_usize()]
        } else {
            (0..chunk_shape.num_elements_usize() as u8).collect()
        };
        let answer: Vec<u8> = if all_fill_value {
            vec![0, 0]
        } else {
            vec![4, 8]
        };
        let bytes: ArrayBytes = elements.into();

        let bytes_to_bytes_codecs: Vec<Arc<dyn BytesToBytesCodecTraits>> = if unbounded {
            vec![Arc::new(TestUnboundedCodec::new())]
        } else {
            vec![]
        };
        let codec = Arc::new(
            ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint8())
                .index_location(if index_at_end {
                    ShardingIndexLocation::End
                } else {
                    ShardingIndexLocation::Start
                })
                .bytes_to_bytes_codecs(bytes_to_bytes_codecs)
                .build(),
        )
        .with_context(
            data_type,
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();

        let encoded = codec
            .encode(bytes.clone(), &chunk_shape, options, resources.compute())
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..3, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::bound_a2b_async_partial_decoder(
            codec,
            input_handle,
            &chunk_shape,
            options,
            resources,
        )
        .await
        .unwrap();
        let decoded_partial_chunk = partial_decoder
            .partial_decode(&decoded_region, options, resources)
            .await
            .unwrap()
            .into_fixed()
            .unwrap();

        let decoded_partial_chunk: Vec<u8> = decoded_partial_chunk
            .as_chunks::<1>()
            .0
            .iter()
            .map(|b| u8::from_ne_bytes(*b))
            .collect();
        assert_eq!(answer, decoded_partial_chunk);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn codec_sharding_async_partial_decode_all() {
        for index_at_end in [true, false] {
            for all_fill_value in [true, false] {
                for unbounded in [true, false] {
                    for parallel in [true, false] {
                        let concurrent_target = get_concurrent_target(parallel);
                        let options = CodecOptions::default();
                        let resources = Resources::default().with_compute_target(concurrent_target);
                        codec_sharding_async_partial_decode(
                            &options,
                            &resources,
                            unbounded,
                            index_at_end,
                            all_fill_value,
                        )
                        .await;
                    }
                }
            }
        }
    }

    #[cfg(feature = "gzip")]
    #[cfg(feature = "crc32c")]
    #[test]
    fn codec_sharding_partial_decode2() {
        let chunk_shape: ChunkShape = vec![
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(4).unwrap(),
            NonZeroU64::new(4).unwrap(),
        ];
        let data_type = data_type::uint16();
        let fill_value = FillValue::from(0u16);
        let elements: Vec<u16> = (0..chunk_shape.num_elements_usize() as u16).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let bytes: ArrayBytes = bytes.into();

        let codec_configuration: ShardingCodecConfiguration =
            serde_json::from_str(JSON_VALID2).unwrap();
        let codec = Arc::new(ShardingCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..2, 0..2, 0..3]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
            codec,
            input_handle.clone(),
            &chunk_shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(
            partial_decoder.size_held(),
            input_handle.size_held() + size_of::<u64>() * 2 * 2 * 2 * 2
        ); // sharding partial decoder holds the shard index
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                &decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();
        println!("decoded_partial_chunk {decoded_partial_chunk:?}");
        let decoded_partial_chunk: Vec<u16> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();

        let answer: Vec<u16> = vec![16, 17, 18, 20, 21, 22];
        assert_eq!(answer, decoded_partial_chunk);
    }

    #[test]
    fn codec_sharding_partial_decode3() {
        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint8();
        let fill_value = FillValue::from(0u8);
        let elements: Vec<u8> = (0..chunk_shape.num_elements_usize() as u8).collect();
        let bytes: ArrayBytes = elements.into();

        let codec_configuration: ShardingCodecConfiguration =
            serde_json::from_str(JSON_VALID3).unwrap();
        let codec = Arc::new(ShardingCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(
                data_type,
                Some(fill_value),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

        let encoded = codec
            .encode(
                bytes,
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let decoded_region = ArraySubset::new_with_ranges(&[1..3, 0..1]);
        let input_handle = Arc::new(encoded);
        let partial_decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
            codec,
            input_handle.clone(),
            &chunk_shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert_eq!(
            partial_decoder.size_held(),
            input_handle.size_held() + size_of::<u64>() * 2 * 2 * 2
        ); // sharding partial decoder holds the shard index
        let decoded_partial_chunk = partial_decoder
            .partial_decode(
                &decoded_region,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();

        let decoded_partial_chunk: Vec<u8> = decoded_partial_chunk
            .into_fixed()
            .unwrap()
            .as_chunks::<1>()
            .0
            .iter()
            .map(|b| u8::from_ne_bytes(*b))
            .collect();
        let answer: Vec<u8> = vec![4, 8];
        assert_eq!(answer, decoded_partial_chunk);
    }

    #[test]
    fn codec_sharding_compact() {
        // Test that compact removes gaps in sharded data
        // 1. Fully encode a shard
        // 2. Update a subchunk and verify the shard size increased
        // 3. Compact and check that the size matches the original fully encoded shard

        let chunk_shape: ChunkShape = vec![NonZeroU64::new(4).unwrap(); 2];
        let data_type = data_type::uint16();
        let fill_value = Some(FillValue::from(0u16));
        let elements: Vec<u16> = (0..chunk_shape.num_elements_usize() as u16).collect();
        let bytes = crate::array::transmute_to_bytes_vec(elements);
        let original_bytes: ArrayBytes = bytes.into();

        // Create a sharding codec with 2x2 subchunks
        let codec_configuration: ShardingCodecConfiguration =
            serde_json::from_str(JSON_VALID3).unwrap();
        let codec = Arc::new(ShardingCodec::new_with_configuration(&codec_configuration).unwrap())
            .with_context(data_type, fill_value, &CodecSpecificOptions::default())
            .unwrap();

        // Step 1: Fully encode the shard
        let original_encoded = codec
            .encode(
                original_bytes.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let original_size = original_encoded.len();

        // Verify round trip works
        let decoded = codec
            .decode(
                original_encoded.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert_eq!(original_bytes, decoded);

        // Step 2: Update a subchunk using partial encoder
        let input_output_handle = Arc::new(Mutex::new(Some(original_encoded.to_vec())));
        {
            // Update a single subchunk (e.g., chunk at position [0, 1])
            let subchunk_subset = ArraySubset::new_with_ranges(&[0..2, 2..4]);
            let updated_elements: Vec<u16> = vec![100, 101, 102, 103]; // New values for this subchunk
            let updated_bytes = crate::array::transmute_to_bytes_vec(updated_elements);
            let partial_encoder = crate::array::codec::test_helpers::bound_a2b_partial_encoder(
                codec.clone(),
                input_output_handle.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &Resources::default(),
            )
            .unwrap();

            partial_encoder
                .partial_encode(
                    &subchunk_subset,
                    &ArrayBytes::from(updated_bytes),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap();
        }
        let updated_encoded = Arc::try_unwrap(input_output_handle)
            .unwrap()
            .into_inner()
            .expect("single ref")
            .expect("non-empty shard");

        // The updated shard should be larger due to gaps from partial encoding
        let updated_size = updated_encoded.len();
        assert!(
            updated_size > original_size,
            "Updated shard size ({updated_size}) should be > original size ({original_size})"
        );

        // Step 3: Compact the updated shard
        let compacted = codec
            .compact(
                updated_encoded.into(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        let compacted = compacted.expect("compaction should have occurred");

        // The compacted shard should be the same size as the original fully encoded shard
        let compacted_size = compacted.len();
        assert_eq!(
            compacted_size, original_size,
            "Compacted size ({compacted_size}) should be equal to original size ({original_size})"
        );

        // Verify the compacted shard decodes correctly
        let decoded_after_compact = codec
            .decode(
                compacted.clone(),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();

        // Build expected result: original data with the updated subchunk
        let mut expected_elements: Vec<u16> =
            (0..chunk_shape.num_elements_usize() as u16).collect();
        expected_elements[2] = 100; // Row 0, Col 2
        expected_elements[3] = 101; // Row 0, Col 3
        expected_elements[6] = 102; // Row 1, Col 2
        expected_elements[7] = 103; // Row 1, Col 3
        let expected_bytes = crate::array::transmute_to_bytes_vec(expected_elements);

        assert_eq!(ArrayBytes::from(expected_bytes), decoded_after_compact);

        // Verify that compacting an already compact shard is a no-op
        let compacted_again = codec
            .compact(
                CowBytes::Borrowed(&compacted),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert!(compacted_again.is_none());

        // Verify that compacting the original encoded shard is a no-op (returns same reference)
        let original_compacted = codec
            .compact(
                CowBytes::Borrowed(&original_encoded),
                &chunk_shape,
                &CodecOptions::default(),
                &ComputeResources::default(),
            )
            .unwrap();
        assert!(original_compacted.is_none());
    }

    #[test]
    fn sharding_partial_encoder_size_held() {
        let options = CodecOptions::default();
        let shape: ChunkShape = vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(4).unwrap()];
        let codec =
            ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type::uint8())
                .build()
                .with_context(
                    data_type::uint8(),
                    Some(FillValue::from(0u8)),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
        let elements: Vec<u8> = (1..=8).collect();
        let shard_bytes = codec
            .encode(
                elements.into(),
                &shape,
                &options,
                &ComputeResources::default(),
            )
            .unwrap()
            .into_vec();
        let handle = Arc::new(Mutex::new(Some(shard_bytes)));
        let encoder = crate::array::codec::test_helpers::bound_a2b_partial_encoder(
            codec,
            handle.clone(),
            &shape,
            &options,
            &Resources::default(),
        )
        .unwrap();
        // Lazy: before any encode, only the handle bytes are held.
        assert_eq!(
            encoder.size_held(),
            SyncBytesPartialDecoderTraits::size_held(handle.as_ref())
        );
        // After a partial encode, the encoder holds the input handle and the cached 2-subchunk index.
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..1, 0..1]),
                &ArrayBytes::new_flen(vec![99u8]),
                &options,
                &Resources::default(),
            )
            .unwrap();
        assert_eq!(
            encoder.size_held(),
            SyncBytesPartialDecoderTraits::size_held(handle.as_ref()) + 2 * 2 * size_of::<u64>()
        );
        // Erasing clears the cached index.
        encoder.erase().unwrap();
        assert_eq!(
            encoder.size_held(),
            SyncBytesPartialDecoderTraits::size_held(handle.as_ref())
        );
    }

    #[test]
    fn nested_sharding_partial_encode_preserves_untouched_inner_subchunks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use zarrs_storage::store::MemoryStore;
        use zarrs_storage::{StoreKey, SyncReadableStorageTraits, SyncWritableStorageTraits};

        #[derive(Debug)]
        struct DecodeCountingA2B {
            inner: Arc<dyn ArrayToBytesCodecTraits>,
            decodes: Arc<AtomicUsize>,
            encodes: Arc<AtomicUsize>,
        }

        impl ArrayCodecTraits for DecodeCountingA2B {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn data_type(&self) -> &DataType {
                self.inner.data_type()
            }
            fn fill_value(&self) -> Option<&FillValue> {
                self.inner.fill_value()
            }
            fn recommended_concurrency(
                &self,
                shape: &[NonZeroU64],
            ) -> Result<RecommendedConcurrency, CodecError> {
                self.inner.recommended_concurrency(shape)
            }
        }

        impl ArrayToBytesCodecTraits for DecodeCountingA2B {
            fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
                self
            }
            fn encoded_representation(
                &self,
                shape: &[NonZeroU64],
            ) -> Result<BytesRepresentation, CodecError> {
                self.inner.encoded_representation(shape)
            }
            fn encode<'a>(
                &self,
                bytes: ArrayBytes<'a>,
                shape: &[NonZeroU64],
                options: &CodecOptions,
                resources: &ComputeResources,
            ) -> Result<CowBytes<'a>, CodecError> {
                self.encodes.fetch_add(1, Ordering::SeqCst);
                self.inner.encode(bytes, shape, options, resources)
            }
            fn decode<'a>(
                &self,
                bytes: CowBytes<'a>,
                shape: &[NonZeroU64],
                options: &CodecOptions,
                resources: &ComputeResources,
            ) -> Result<ArrayBytes<'a>, CodecError> {
                self.decodes.fetch_add(1, Ordering::SeqCst);
                self.inner.decode(bytes, shape, options, resources)
            }
        }

        for location in [ShardingIndexLocation::Start, ShardingIndexLocation::End] {
            let decodes = Arc::new(AtomicUsize::new(0));
            let encodes = Arc::new(AtomicUsize::new(0));
            let dt = data_type::uint8();
            let fv = FillValue::from(0u8);
            let bytes_bound = crate::array::codec::BytesCodec::little()
                .with_context(
                    dt.clone(),
                    Some(fv.clone()),
                    &CodecSpecificOptions::default(),
                )
                .unwrap();
            let counting = Arc::new(DecodeCountingA2B {
                inner: bytes_bound,
                decodes: Arc::clone(&decodes),
                encodes: Arc::clone(&encodes),
            });
            let leaf_chain = Arc::new(CodecChainBound::new(vec![], counting, vec![]).unwrap());
            let index_chain = CodecChain::new(
                vec![],
                Arc::new(crate::array::codec::BytesCodec::little()),
                vec![],
            )
            .with_context(
                data_type::uint64(),
                Some(FillValue::from(u64::MAX)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();

            // Inner shard: 4 subchunks of size 2 inside an outer subchunk of size 8.
            let inner_shard = Arc::new(ShardingCodecBound {
                subchunk_shape: vec![NonZeroU64::new(2).unwrap()],
                inner_codecs: leaf_chain,
                fill_value: fv.clone(),
                index_codecs: Arc::clone(&index_chain),
                index_location: location,
                options: ShardingCodecOptions::default(),
                require_divisible_subchunks: false,
            });
            let inner_chain = Arc::new(CodecChainBound::new(vec![], inner_shard, vec![]).unwrap());

            // Outer shard: 2 outer subchunks of size 8 inside a 16-element shard.
            let outer_shard = Arc::new(ShardingCodecBound {
                subchunk_shape: vec![NonZeroU64::new(8).unwrap()],
                inner_codecs: inner_chain,
                fill_value: fv.clone(),
                index_codecs: index_chain,
                index_location: location,
                options: ShardingCodecOptions::default(),
                require_divisible_subchunks: false,
            });
            let shape = vec![NonZeroU64::new(16).unwrap()];
            let options = CodecOptions::default();

            let store = Arc::new(MemoryStore::new());
            let key = StoreKey::new("nested").unwrap();
            let initial: Vec<u8> = (1..=16).collect();
            let encoded = outer_shard
                .encode(
                    ArrayBytes::from(initial.clone()),
                    &shape,
                    &options,
                    &ComputeResources::default(),
                )
                .unwrap();
            store.set(&key, encoded).unwrap();

            let handle = Arc::new((store.clone(), key.clone()));
            let encoder = crate::array::codec::test_helpers::bound_a2b_partial_encoder(
                outer_shard.clone(),
                handle.clone(),
                &shape,
                &options,
                &Resources::default(),
            )
            .unwrap();

            // Update 1 element straddling inner subchunk 1 of outer subchunk 0 (elements 2..4).
            // The other 3 inner subchunks of outer subchunk 0 (and all 4 of outer subchunk 1)
            // must NOT be decoded or re-encoded!
            decodes.store(0, Ordering::SeqCst);
            encodes.store(0, Ordering::SeqCst);
            encoder
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[2..3]),
                    &ArrayBytes::new_flen(vec![99u8]),
                    &options,
                    &Resources::default(),
                )
                .unwrap();
            assert_eq!(decodes.load(Ordering::SeqCst), 1, "{location:?}");
            assert_eq!(encodes.load(Ordering::SeqCst), 1, "{location:?}");

            // Reading back through the encoder reuses the cached outer index and sees the update.
            let mut expected = initial;
            expected[2] = 99;
            let got = encoder
                .partial_decode(
                    &ArraySubset::new_with_ranges(&[0..16]),
                    &options,
                    &Resources::default(),
                )
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(got.as_ref(), expected.as_slice(), "{location:?}");

            // Fully overwriting inner subchunk 2 (elements 4..6) must do 0 decodes and 1 encode.
            decodes.store(0, Ordering::SeqCst);
            encodes.store(0, Ordering::SeqCst);
            encoder
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[4..6]),
                    &ArrayBytes::new_flen(vec![77u8, 88u8]),
                    &options,
                    &Resources::default(),
                )
                .unwrap();
            assert_eq!(decodes.load(Ordering::SeqCst), 0, "{location:?}");
            assert_eq!(encodes.load(Ordering::SeqCst), 1, "{location:?}");
            expected[4] = 77;
            expected[5] = 88;
            let decoded = outer_shard
                .decode(
                    store.get(&key).unwrap().unwrap().into(),
                    &shape,
                    &options,
                    &ComputeResources::default(),
                )
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(decoded.as_ref(), expected.as_slice(), "{location:?}");

            // Erasing an entire outer subchunk to fill value leaves the other outer subchunk intact.
            encoder
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[0..8]),
                    &ArrayBytes::new_flen(vec![0u8; 8]),
                    &options,
                    &Resources::default(),
                )
                .unwrap();
            expected[0..8].fill(0);
            let decoded = outer_shard
                .decode(
                    store.get(&key).unwrap().unwrap().into(),
                    &shape,
                    &options,
                    &ComputeResources::default(),
                )
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(decoded.as_ref(), expected.as_slice(), "{location:?}");
        }
    }
}
