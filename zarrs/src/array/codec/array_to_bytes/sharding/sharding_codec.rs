use std::num::NonZeroU64;
use std::ops::IndexMut;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use bytes::Bytes;

use itertools::Itertools;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_chunk_grid::{ChunkGridCreateError, ChunkGridTraits};

use super::{
    CodecChain, RequireDivisibleSubchunks, ShardingCodecConfiguration,
    ShardingCodecConfigurationV1, ShardingCodecOptions, ShardingIndexLocation, SubchunkWriteOrder,
    calculate_chunks_per_shard, compute_index_encoded_size, decode_shard_index,
    sharding_index_shape, subchunk_grid,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::array_bytes_internal::{FixedDecodeBuffers, merge_chunks};
use crate::array::chunk_grid::repeat::RepeatChunkGrid;
use crate::array::chunk_grid::{
    ChunkEdgeLengths, RectilinearChunkGrid, RegularBoundedChunkGrid, RegularChunkGrid,
};
use crate::array::concurrency::split_compute_resources;
use crate::array::{
    ArrayBytes, ArraySubset, BytesRepresentation, ChunkGrid, ChunkShape, ChunkShapeTraits,
    CodecChainBound, CowBytes, DataType, FillValue, transmute_to_bytes_vec, unravel_index,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecSubchunkingTraits,
    ArrayToBytesCodecTraits, BytesDecodeInput, ChunkGridDecoded, ChunkGridDecodedRef,
    CodecCreateError, CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions,
    CodecTraits, ComputeResources, EncodedSubchunk, RecommendedConcurrency,
    UnboundArrayToBytesCodecTraits, copy_fill_value_into, decode_into_array_bytes_target,
    validate_chunk_subset,
};
use zarrs_metadata::Configuration;
use zarrs_plugin::{ExtensionAliasesV3, ZarrVersion};

/// Return the linearised (lexicographic) subchunk indices in the requested write order.
pub(super) fn subchunk_order_iterator(
    subchunks_write_order: SubchunkWriteOrder,
    n_chunks: usize,
    subchunk_grid: &RegularBoundedChunkGrid,
) -> Vec<usize> {
    match subchunks_write_order {
        SubchunkWriteOrder::C
        | SubchunkWriteOrder::Lexicographic
        | SubchunkWriteOrder::Unordered => (0..n_chunks).collect_vec(),
        SubchunkWriteOrder::Colexicographic => (0..n_chunks)
            .sorted_by_cached_key(|&i| {
                let mut indices =
                    unravel_index(i as u64, subchunk_grid.grid_shape()).expect("inbounds subchunk");
                indices.reverse();
                indices
            })
            .collect_vec(),
        SubchunkWriteOrder::Morton => (0..n_chunks)
            .map(|i| {
                let indices =
                    unravel_index(i as u64, subchunk_grid.grid_shape()).expect("inbounds subchunk");
                (indices, i)
            })
            .sorted_unstable_by(|(a, _), (b, _)| morton_cmp(a, b))
            .map(|(_, i)| i)
            .collect_vec(),
    }
}

/// Compare two indices in Morton (Z) order, first axis most significant: <https://en.wikipedia.org/wiki/Z-order_curve#Efficiently_building_quadtrees_and_octrees>
fn morton_cmp(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    // `x < y && x < x ^ y` iff the highest set bit of `x` is below that of `y`.
    let less_msb = |x: u64, y: u64| x < y && x < (x ^ y);
    let mut dim = 0;
    let mut msb = 0;
    for (d, (&ai, &bi)) in a.iter().zip(b).enumerate() {
        let diff = ai ^ bi;
        if less_msb(msb, diff) {
            msb = diff;
            dim = d;
        }
    }
    a[dim].cmp(&b[dim])
}

/// Return the subchunk grid of a sharded `chunk_grid`.
///
/// Subchunks straddling a shard boundary are clipped to the shard shape, or rejected if `require_divisible`.
fn regular_subchunk_grid(
    chunk_grid: &ChunkGrid,
    subchunk_shape: &ChunkShape,
    require_divisible: bool,
) -> Result<ChunkGrid, ChunkGridCreateError> {
    if chunk_grid.dimensionality() != subchunk_shape.len() {
        return Err(ChunkGridCreateError::new(format!(
            "sharding subchunk shape dimensionality {} does not match chunk grid dimensionality {}",
            subchunk_shape.len(),
            chunk_grid.dimensionality()
        )));
    }

    let check_divisible = |edge_length: NonZeroU64, subchunk: NonZeroU64| {
        if require_divisible && !edge_length.get().is_multiple_of(subchunk.get()) {
            return Err(ChunkGridCreateError::new(format!(
                "invalid subchunk shape {subchunk_shape:?}, it must evenly divide shard shape {edge_length:?}"
            )));
        }
        Ok(())
    };

    if chunk_grid
        .name_v3()
        .is_some_and(|name| RegularChunkGrid::matches_name_v3(name.as_ref()))
    {
        let chunk_shape = chunk_grid
            .chunk_shape(&vec![0; chunk_grid.dimensionality()])?
            .ok_or_else(|| {
                ChunkGridCreateError::new("chunk grid does not contain an origin chunk")
            })?;
        for (&edge_length, &subchunk) in std::iter::zip(&chunk_shape, subchunk_shape) {
            check_divisible(edge_length, subchunk)?;
        }
        return Ok(ChunkGrid::new(RepeatChunkGrid::new(
            chunk_grid.grid_shape().to_vec(),
            ChunkGrid::new(RegularBoundedChunkGrid::new(
                chunk_shape.to_array_shape(),
                subchunk_shape.clone(),
            )?),
        )?));
    }

    let mut subchunk_grid_shape = Vec::with_capacity(chunk_grid.dimensionality());
    let mut subchunk_edge_lengths = Vec::with_capacity(chunk_grid.dimensionality());
    let mut needs_rectilinear = false;

    for (dim, subchunk) in subchunk_shape.iter().enumerate() {
        let chunk_edge_lengths = chunk_grid.chunk_edge_lengths(dim)?;
        let mut global_edge_lengths = Vec::new();
        for edge_length in chunk_edge_lengths {
            check_divisible(edge_length, *subchunk)?;
            global_edge_lengths.extend(
                RegularBoundedChunkGrid::new(vec![edge_length.get()], vec![*subchunk])?
                    .chunk_edge_lengths(0)?,
            );
        }
        let dimension_shape = global_edge_lengths
            .iter()
            .try_fold(0u64, |sum, edge| sum.checked_add(edge.get()))
            .ok_or_else(|| ChunkGridCreateError::new("subchunk grid shape overflow"))?;
        let edge_lengths = ChunkEdgeLengths::encode(&global_edge_lengths);
        if !matches!(edge_lengths, ChunkEdgeLengths::Scalar(_)) {
            needs_rectilinear = true;
        }
        subchunk_grid_shape.push(dimension_shape);
        subchunk_edge_lengths.push(edge_lengths);
    }

    if needs_rectilinear {
        Ok(ChunkGrid::new(RectilinearChunkGrid::new(
            subchunk_grid_shape,
            &subchunk_edge_lengths,
        )?))
    } else {
        let subchunk_shape = subchunk_edge_lengths
            .into_iter()
            .map(|edge_lengths| match edge_lengths {
                ChunkEdgeLengths::Scalar(edge_length) => Some(edge_length),
                ChunkEdgeLengths::Varying(_) => None,
            })
            .collect::<Option<ChunkShape>>()
            .expect("all edge lengths are scalar");
        Ok(ChunkGrid::new(RegularChunkGrid::new(
            subchunk_grid_shape,
            subchunk_shape,
        )?))
    }
}

/// Precomputed subchunk and index layout for encoding a shard.
pub(super) struct ShardEncodeLayout {
    pub(super) chunks_per_shard: ChunkShape,
    pub(super) subchunk_grid: RegularBoundedChunkGrid,
    pub(super) index_shape: ChunkShape,
    pub(super) index_encoded_size: u64,
    pub(super) num_chunks: usize,
}

/// Return the subset of the subchunk with the raveled `subchunk_index`, clipped to the shard shape.
pub(super) fn subchunk_subset(
    subchunk_grid: &RegularBoundedChunkGrid,
    subchunk_index: usize,
) -> ArraySubset {
    let subchunk_indices = unravel_index(subchunk_index as u64, subchunk_grid.grid_shape())
        .expect("inbounds subchunk");
    subchunk_grid
        .subset(&subchunk_indices)
        .expect("matching dimensionality")
        .expect("inbounds subchunk")
}

/// A `sharding` codec implementation.
#[derive(Clone, Debug)]
pub struct ShardingCodec {
    /// An array of integers specifying the shape of the subchunks in a shard along each dimension of the outer array.
    pub(crate) subchunk_shape: ChunkShape,
    /// The codecs used to encode and decode subchunks.
    pub(crate) inner_codecs: Arc<CodecChain>,
    /// The codecs used to encode and decode the shard index.
    pub(crate) index_codecs: Arc<CodecChain>,
    /// Specifies whether the shard index is located at the beginning or end of the file.
    pub(crate) index_location: ShardingIndexLocation,
    /// Runtime options applied at array creation/opening time.
    pub(crate) options: ShardingCodecOptions,
}

/// A `sharding` codec implementation bound to a data type and fill value.
#[derive(Clone, Debug)]
pub struct ShardingCodecBound {
    pub(crate) subchunk_shape: ChunkShape,
    pub(crate) inner_codecs: Arc<CodecChainBound>,
    pub(crate) fill_value: FillValue,
    pub(crate) index_codecs: Arc<CodecChainBound>,
    pub(crate) index_location: ShardingIndexLocation,
    pub(crate) options: ShardingCodecOptions,
    /// Reject subchunk shapes that do not evenly divide the shard shape when creating subchunk grids.
    pub(crate) require_divisible_subchunks: bool,
}

impl ShardingCodec {
    /// Create a new `sharding` codec.
    #[must_use]
    pub fn new(
        subchunk_shape: ChunkShape,
        inner_codecs: Arc<CodecChain>,
        index_codecs: Arc<CodecChain>,
        index_location: ShardingIndexLocation,
    ) -> Self {
        Self {
            subchunk_shape,
            inner_codecs,
            index_codecs,
            index_location,
            options: ShardingCodecOptions::default(),
        }
    }

    /// Create a new `sharding` codec from configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CodecCreateError`] if there is a configuration issue.
    pub fn new_with_configuration(
        configuration: &ShardingCodecConfiguration,
    ) -> Result<Self, CodecCreateError> {
        match configuration {
            ShardingCodecConfiguration::V1(configuration) => {
                let inner_codecs = Arc::new(CodecChain::from_metadata(&configuration.codecs)?);
                let index_codecs =
                    Arc::new(CodecChain::from_metadata(&configuration.index_codecs)?);
                Ok(Self::new(
                    configuration.chunk_shape.clone(),
                    inner_codecs,
                    index_codecs,
                    configuration.index_location,
                ))
            }
            _ => Err(CodecCreateError::Other(
                "this sharding_indexed codec configuration variant is unsupported".to_string(),
            )),
        }
    }

    /// Return a version of this codec with the provided [`ShardingCodecOptions`].
    #[must_use]
    pub fn with_options(mut self, options: ShardingCodecOptions) -> Self {
        self.options = options;
        self
    }

    /// Return a version of this codec with the provided [`SubchunkWriteOrder`].
    #[must_use]
    pub fn with_subchunk_write_order(mut self, order: SubchunkWriteOrder) -> Self {
        self.options = self.options.with_subchunk_write_order(order);
        self
    }
}

impl CodecTraits for ShardingCodec {
    fn configuration(
        &self,
        _version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        let configuration = ShardingCodecConfiguration::V1(ShardingCodecConfigurationV1 {
            chunk_shape: self.subchunk_shape.clone(),
            codecs: self.inner_codecs.create_metadatas(options),
            index_codecs: self.index_codecs.create_metadatas(options),
            index_location: self.index_location,
        });
        Some(configuration.into())
    }
}

impl UnboundArrayToBytesCodecTraits for ShardingCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self as Arc<dyn UnboundArrayToBytesCodecTraits>
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        // Subchunks consisting entirely of the fill value are omitted
        let fill_value = fill_value.ok_or_else(|| {
            CodecCreateError::Other(
                "the sharding_indexed codec requires a defined fill value, so it is not supported in the data_codecs of an optional codec with a null fill value".to_string(),
            )
        })?;
        let inner_codecs = self.inner_codecs.with_context(
            data_type,
            Some(fill_value.clone()),
            codec_specific_options,
        )?;
        let index_codecs = self.index_codecs.with_context(
            crate::array::data_type::uint64(),
            Some(FillValue::from(u64::MAX)),
            codec_specific_options,
        )?;
        let options = codec_specific_options
            .get_option::<ShardingCodecOptions>()
            .unwrap_or(&self.options)
            .clone();
        Ok(Arc::new(ShardingCodecBound {
            subchunk_shape: self.subchunk_shape.clone(),
            inner_codecs,
            fill_value,
            index_codecs,
            index_location: self.index_location,
            options,
            require_divisible_subchunks: codec_specific_options
                .get_option::<RequireDivisibleSubchunks>()
                .is_some(),
        }))
    }
}

impl ArrayCodecTraits for ShardingCodecBound {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn data_type(&self) -> &DataType {
        self.inner_codecs.data_type()
    }

    fn fill_value(&self) -> Option<&FillValue> {
        Some(&self.fill_value)
    }

    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        let chunks_per_shard = calculate_chunks_per_shard(shape, self.subchunk_shape.as_slice())?;
        let num_elements = chunks_per_shard.num_elements_nonzero_usize();
        Ok(RecommendedConcurrency::new_maximum(num_elements.into()))
    }
}

impl ArrayToBytesCodecSubchunkingTraits for ShardingCodecBound {
    fn decoded_subchunk_grids(
        &self,
        decoded_chunk_grid: ChunkGridDecodedRef<'_>,
    ) -> Result<Vec<ChunkGridDecoded>, ChunkGridCreateError> {
        let subchunk_grid = match decoded_chunk_grid {
            ChunkGridDecodedRef::None => ChunkGridDecoded::None,
            ChunkGridDecodedRef::Array(decoded_chunk_grid)
                if decoded_chunk_grid.array_shape().contains(&0) =>
            {
                ChunkGridDecoded::None
            }
            ChunkGridDecodedRef::Array(decoded_chunk_grid) => {
                ChunkGridDecoded::Array(regular_subchunk_grid(
                    decoded_chunk_grid,
                    &self.subchunk_shape,
                    self.require_divisible_subchunks,
                )?)
            }
            ChunkGridDecodedRef::ChunkLocal => ChunkGridDecoded::ChunkLocal,
        };
        let mut subchunk_grids = vec![subchunk_grid.clone()];
        if let Some(codec) = self.inner_codecs.as_subchunking() {
            subchunk_grids.extend(codec.decoded_subchunk_grids((&subchunk_grid).into())?);
        }
        Ok(subchunk_grids)
    }

    fn subchunk_codecs(&self) -> Vec<Arc<dyn ArrayToBytesCodecTraits>> {
        super::nested_subchunk_codecs(&self.inner_codecs)
    }

    fn decode_subchunk(
        &self,
        level: usize,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
        encoded: &EncodedSubchunk,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'static>, CodecError> {
        if !self.has_subchunk_level(level) {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        if level == 0 {
            let subchunk_shape =
                self.validate_and_resolve_level0_subchunk(chunk_shape, decoded_subset)?;
            if encoded.shape() != subchunk_shape.as_slice() {
                return Err(CodecError::Other(format!(
                    "encoded subchunk shape {:?} does not match expected subchunk shape {subchunk_shape:?}",
                    encoded.shape(),
                )));
            }
            return self.inner_codecs.decode(
                CowBytes::Shared(encoded.bytes().clone()),
                &subchunk_shape,
                options,
                resources,
            );
        }
        let Some(inner) = self.inner_codecs.as_subchunking() else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        let (outer_shape, relative_subset) =
            self.resolve_enclosing_level0_subchunk(chunk_shape, decoded_subset)?;
        inner.decode_subchunk(
            level - 1,
            &outer_shape,
            &relative_subset,
            encoded,
            options,
            resources,
        )
    }

    fn encode_subchunk(
        &self,
        level: usize,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
        bytes: ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<EncodedSubchunk, CodecError> {
        if !self.has_subchunk_level(level) {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        if level == 0 {
            let subchunk_shape =
                self.validate_and_resolve_level0_subchunk(chunk_shape, decoded_subset)?;
            bytes.validate(decoded_subset.num_elements(), self.data_type())?;
            let encoded = self
                .inner_codecs
                .encode(bytes, &subchunk_shape, options, resources)?;
            let encoded_bytes = match encoded {
                CowBytes::Shared(bytes) => bytes,
                CowBytes::Borrowed(slice) => Bytes::copy_from_slice(slice),
            };
            return Ok(EncodedSubchunk::new(encoded_bytes, subchunk_shape));
        }
        let Some(inner) = self.inner_codecs.as_subchunking() else {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        };
        let (outer_shape, relative_subset) =
            self.resolve_enclosing_level0_subchunk(chunk_shape, decoded_subset)?;
        inner.encode_subchunk(
            level - 1,
            &outer_shape,
            &relative_subset,
            bytes,
            options,
            resources,
        )
    }
}

impl ShardingCodecBound {
    fn validate_and_resolve_level0_subchunk(
        &self,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<ChunkShape, CodecError> {
        validate_chunk_subset(chunk_shape, decoded_subset)?;
        let grid = subchunk_grid(chunk_shape, &self.subchunk_shape)?;
        let Some(_) = grid.exact_chunk_indices(decoded_subset)? else {
            return Err(CodecError::Other(format!(
                "subset {decoded_subset} is not an exact subchunk of chunk shape {chunk_shape:?}"
            )));
        };
        decoded_subset.chunk_shape().ok_or_else(|| {
            CodecError::Other(format!(
                "subset {decoded_subset} is empty and cannot be an exact subchunk"
            ))
        })
    }

    fn resolve_enclosing_level0_subchunk(
        &self,
        chunk_shape: &[NonZeroU64],
        decoded_subset: &ArraySubset,
    ) -> Result<(ChunkShape, ArraySubset), CodecError> {
        validate_chunk_subset(chunk_shape, decoded_subset)?;
        if decoded_subset.is_empty() {
            return Err(CodecError::Other(format!(
                "subset {decoded_subset} is empty and cannot be an exact subchunk"
            )));
        }
        let grid = subchunk_grid(chunk_shape, &self.subchunk_shape)?;
        let out_of_bounds = || {
            CodecError::Other(format!(
                "subset {decoded_subset} is not contained within a single subchunk of chunk shape {chunk_shape:?}"
            ))
        };
        let outer_indices = grid
            .chunk_indices(decoded_subset.start())?
            .ok_or_else(out_of_bounds)?;
        let outer_subset = grid.subset(&outer_indices)?.ok_or_else(out_of_bounds)?;
        let contained = std::iter::zip(decoded_subset.start(), outer_subset.start())
            .all(|(&s, &os)| s >= os)
            && std::iter::zip(decoded_subset.end_exc(), outer_subset.end_exc())
                .all(|(e, oe)| e <= oe);
        if !contained {
            return Err(out_of_bounds());
        }
        let outer_shape = outer_subset.chunk_shape().ok_or_else(out_of_bounds)?;
        let relative_subset = decoded_subset.relative_to(outer_subset.start())?;
        Ok((outer_shape, relative_subset))
    }
}

impl ArrayToBytesCodecTraits for ShardingCodecBound {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn as_subchunking(&self) -> Option<&dyn ArrayToBytesCodecSubchunkingTraits> {
        Some(self)
    }

    fn create_incremental_encoder(
        self: Arc<Self>,
        shape: &[NonZeroU64],
        capabilities: zarrs_codec::stream::StreamCapabilities,
        options: &CodecOptions,
    ) -> Result<Option<Box<dyn zarrs_codec::stream::IncrementalEncoder>>, CodecError> {
        super::sharding_incremental_encoder::ShardingIncrementalEncoder::create(
            self,
            shape,
            capabilities,
            options,
        )
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        let data_type = self.data_type();
        bytes.validate(shape.num_elements_u64(), data_type)?;

        // Get chunk bytes representation, and choose implementation based on whether the size is unbounded or not
        let chunk_bytes_representation = self
            .inner_codecs
            .encoded_representation(&self.subchunk_shape)?;

        let bytes = match chunk_bytes_representation {
            BytesRepresentation::BoundedSize(size) | BytesRepresentation::FixedSize(size) => self
                .encode_bounded(
                    &bytes,
                    shape,
                    &self.subchunk_shape,
                    size,
                    options,
                    resources,
                ),
            BytesRepresentation::UnboundedSize => {
                self.encode_unbounded(&bytes, shape, &self.subchunk_shape, options, resources)
            }
        }?;
        Ok(CowBytes::from(bytes))
    }

    fn encode_payload<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<BytePayload<'a>, CodecError> {
        let data_type = self.data_type();
        bytes.validate(shape.num_elements_u64(), data_type)?;

        let chunk_bytes_representation = self
            .inner_codecs
            .encoded_representation(&self.subchunk_shape)?;

        match chunk_bytes_representation {
            BytesRepresentation::BoundedSize(size) | BytesRepresentation::FixedSize(size)
                if matches!(
                    self.options.subchunk_write_order(),
                    SubchunkWriteOrder::Unordered
                ) =>
            {
                let encoded = self.encode_bounded(
                    &bytes,
                    shape,
                    &self.subchunk_shape,
                    size,
                    options,
                    resources,
                )?;
                Ok(BytePayload::Single(CowBytes::from(encoded)))
            }
            BytesRepresentation::BoundedSize(_)
            | BytesRepresentation::FixedSize(_)
            | BytesRepresentation::UnboundedSize => self.encode_vectored_payload(
                &bytes,
                shape,
                &self.subchunk_shape,
                options,
                resources,
            ),
        }
    }

    fn decode<'a>(
        &self,
        encoded_shard: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let data_type = self.data_type();
        let fill_value = &self.fill_value;
        let shard_shape_u64: &[u64] = bytemuck::must_cast_slice(shape);

        // Fixed length data (including optional data with fixed length inner data): decode each subchunk directly into the output
        if matches!(data_type, DataType::Fixed(fixed) if fixed.size() == 0) {
            return Ok(ArrayBytes::new_flen(vec![]));
        }
        if let Some(mut buffers) = FixedDecodeBuffers::new(data_type, shard_shape_u64) {
            self.decode_into(
                encoded_shard.into(),
                shape,
                &mut buffers.target()?,
                options,
                resources,
            )?;
            // SAFETY: decode_into satisfies the target's output requirements
            return Ok(unsafe { buffers.into_array_bytes() });
        }

        // Variable length data (including optional data with variable length inner data): decode each subchunk and merge
        let chunks_per_shard = calculate_chunks_per_shard(shape, &self.subchunk_shape)?;
        let num_chunks = chunks_per_shard
            .iter()
            .map(|i| usize::try_from(i.get()).unwrap())
            .product::<usize>();

        let shard_index = self.decode_index(
            &encoded_shard,
            chunks_per_shard.as_slice(),
            options,
            resources,
        )?;

        // Calc self/internal concurrent limits
        let (shard_concurrent_limit, resources) = split_compute_resources(
            resources,
            &self.recommended_concurrency(shape)?,
            &self
                .inner_codecs
                .recommended_concurrency(&self.subchunk_shape)?,
        );

        let subchunk_grid = subchunk_grid(shape, &self.subchunk_shape)?;
        let decode_subchunk = |chunk_index: usize| {
            let chunk_subset = subchunk_subset(&subchunk_grid, chunk_index);

            let chunk_bytes = if let Some(byte_range) = shard_index.subchunk_range(chunk_index)? {
                let encoded_chunk = encoded_shard.clone().slice(byte_range);
                self.inner_codecs.decode(
                    encoded_chunk,
                    &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                    options,
                    &resources,
                )?
            } else {
                ArrayBytes::new_fill_value(data_type, chunk_subset.num_elements(), fill_value)?
            };
            Ok::<_, CodecError>((chunk_bytes, chunk_subset))
        };

        // Decode the subchunks
        let chunk_bytes_and_subsets = (0..num_chunks)
            .concurrent_limit(shard_concurrent_limit)
            .map(decode_subchunk)
            .collect::<Result<Vec<_>, _>>()?;

        // Convert into an array
        merge_chunks(chunk_bytes_and_subsets, shard_shape_u64, data_type)
    }

    fn compact<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        // Calculate chunks per shard
        let chunks_per_shard = calculate_chunks_per_shard(shape, self.subchunk_shape.as_slice())?;

        // Decode the shard index
        let shard_index =
            self.decode_index(&bytes, chunks_per_shard.as_slice(), options, resources)?;

        // Sum the sizes of the encoded subchunks
        let mut data_size = 0usize;
        for subchunk_index in 0..shard_index.len() / 2 {
            if let Some(byte_range) = shard_index.subchunk_range(subchunk_index)? {
                data_size = data_size.saturating_add(byte_range.len());
            }
        }

        // Skip compaction if it would not shrink the shard.
        // Subchunks sharing bytes are copied separately, so their total size can exceed the data region.
        let data_region_len = shard_index.data_region.len();
        if data_size >= data_region_len {
            return Ok(None);
        }

        // Build the compacted shard, which is smaller than `bytes`
        // The data region is within `bytes`, so this does not underflow
        let index_encoded_size = bytes.len() - data_region_len;
        let mut compact_shard = Vec::with_capacity(index_encoded_size + data_size);
        if self.index_location == ShardingIndexLocation::Start {
            compact_shard.resize(index_encoded_size, 0u8);
        }
        let mut new_index = vec![u64::MAX; shard_index.len()];
        for (subchunk_index, entry) in new_index.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            if let Some(byte_range) = shard_index.subchunk_range(subchunk_index)? {
                // usize -> u64 is lossless on all supported targets
                *entry = [compact_shard.len() as u64, byte_range.len() as u64];
                compact_shard.extend_from_slice(&bytes[byte_range]);
            }
        }

        // Encode and write index
        let index_shape = sharding_index_shape(chunks_per_shard.as_slice());
        let encoded_index = self.encode_shard_index(new_index, &index_shape, options, resources)?;

        match self.index_location {
            ShardingIndexLocation::Start => {
                compact_shard[..encoded_index.len()].copy_from_slice(&encoded_index);
            }
            ShardingIndexLocation::End => compact_shard.extend_from_slice(&encoded_index),
        }

        Ok(Some(CowBytes::from(compact_shard)))
    }

    fn decode_into(
        &self,
        input: BytesDecodeInput<'_>,
        shape: &[NonZeroU64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        fn decode_into_shaped(
            codec: &ShardingCodecBound,
            encoded_shard: &zarrs_codec::CowBytes<'_>,
            shape: &[NonZeroU64],
            output_target: &mut ArrayBytesTarget<'_>,
            options: CodecOptions,
            resources: &ComputeResources,
        ) -> Result<(), CodecError> {
            let data_type = codec.data_type();
            let fill_value = &codec.fill_value;

            let chunks_per_shard = calculate_chunks_per_shard(shape, &codec.subchunk_shape)?;
            let num_chunks = chunks_per_shard
                .iter()
                .map(|i| usize::try_from(i.get()).unwrap())
                .product::<usize>();

            let shard_index = codec.decode_index(
                encoded_shard,
                chunks_per_shard.as_slice(),
                &options,
                resources,
            )?;

            // Calc self/internal concurrent limits
            let (shard_concurrent_limit, resources) = split_compute_resources(
                resources,
                &codec.recommended_concurrency(shape)?,
                &codec
                    .inner_codecs
                    .recommended_concurrency(&codec.subchunk_shape)?,
            );

            let subchunk_grid = subchunk_grid(shape, &codec.subchunk_shape)?;
            let decode_chunk = |chunk_index: usize| {
                let chunk_subset = subchunk_subset(&subchunk_grid, chunk_index);

                // SAFETY: subchunks represent disjoint array subsets
                let mut output_target_subchunk =
                    unsafe { output_target.subdivide(chunk_subset.clone()) }?;

                if let Some(byte_range) = shard_index.subchunk_range(chunk_index)? {
                    let encoded_chunk = encoded_shard.clone().slice(byte_range);
                    codec.inner_codecs.decode_into(
                        encoded_chunk.into(),
                        &chunk_subset.chunk_shape().expect("nonempty subchunk"),
                        &mut output_target_subchunk,
                        &options,
                        &resources,
                    )?;
                } else {
                    copy_fill_value_into(data_type, fill_value, &mut output_target_subchunk)?;
                }

                Ok::<_, CodecError>(())
            };

            (0..num_chunks)
                .concurrent_limit(shard_concurrent_limit)
                .try_for_each(decode_chunk)?;

            Ok(())
        }

        let encoded_shard = input.into_bytes(options, resources)?;
        let shard_shape_u64: &[u64] = bytemuck::must_cast_slice(shape);
        if output_target.shape() == shard_shape_u64 {
            return decode_into_shaped(
                self,
                &encoded_shard,
                shape,
                output_target,
                *options,
                resources,
            );
        }
        if let Some(mut target) = output_target.reshaped(shard_shape_u64) {
            return decode_into_shaped(
                self,
                &encoded_shard,
                shape,
                &mut target,
                *options,
                resources,
            );
        }
        // Subchunks are placed by their position in the shard, which needs a target with the shard shape
        let decoded = self.decode(encoded_shard, shape, options, resources)?;
        decode_into_array_bytes_target(&decoded, output_target)
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        // Get the maximum size of encoded chunks
        let chunk_bytes_representation = self.inner_codecs.encoded_representation(shape)?;

        match chunk_bytes_representation {
            BytesRepresentation::BoundedSize(size) | BytesRepresentation::FixedSize(size) => {
                let chunks_per_shard =
                    calculate_chunks_per_shard(shape, self.subchunk_shape.as_slice())?;
                let index_encoded_size = compute_index_encoded_size(
                    self.index_codecs.as_ref(),
                    &sharding_index_shape(chunks_per_shard.as_slice()),
                )?;
                let shard_size = Self::encoded_shard_bounded_size(
                    index_encoded_size,
                    size,
                    chunks_per_shard.as_slice(),
                );
                Ok(BytesRepresentation::BoundedSize(shard_size))
            }
            BytesRepresentation::UnboundedSize => Ok(BytesRepresentation::UnboundedSize),
        }
    }

    fn plan_decode<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        self.plan_decode_shard(source, shape, request, options)
    }

    fn prepare_decode(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::PrepareDecode, CodecError> {
        self.prepare_decode_shard(source, shape, options)
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }

    fn plan_partial_encode<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        self.plan_partial_encode_shard(source, shape, request, options)
    }

    fn plan_locate_subchunk<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        self.plan_locate_subchunk_in_shard(source, shape, level, element_indices, options)
    }

    fn plan_store_encoded_subchunk<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        encoded: Option<CowBytes<'a>>,
        mode: zarrs_codec::plan::PartialWriteMode,
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        self.plan_store_encoded_subchunk_in_shard(
            source,
            shape,
            level,
            element_indices,
            encoded,
            mode,
            options,
        )
    }
}

impl ShardingCodecBound {
    /// Return the subchunk shape.
    #[must_use]
    pub fn subchunk_shape(&self) -> &ChunkShape {
        &self.subchunk_shape
    }

    /// Return the codecs used to encode and decode subchunks.
    #[must_use]
    pub fn inner_codecs(&self) -> &Arc<CodecChainBound> {
        &self.inner_codecs
    }

    /// Return the codecs used to encode and decode the shard index.
    #[must_use]
    pub fn index_codecs(&self) -> &Arc<CodecChainBound> {
        &self.index_codecs
    }

    /// Return the shard index location.
    #[must_use]
    pub fn index_location(&self) -> ShardingIndexLocation {
        self.index_location
    }

    /// Return the runtime sharding options.
    #[must_use]
    pub fn options(&self) -> &ShardingCodecOptions {
        &self.options
    }

    /// Compute the subchunk and index layout for encoding a shard of `shard_shape`.
    pub(super) fn encode_layout(
        &self,
        shard_shape: &[NonZeroU64],
        subchunk_shape: &[NonZeroU64],
    ) -> Result<ShardEncodeLayout, CodecError> {
        let chunks_per_shard = calculate_chunks_per_shard(shard_shape, subchunk_shape)?;
        let subchunk_grid = subchunk_grid(shard_shape, subchunk_shape)?;
        let index_shape = sharding_index_shape(chunks_per_shard.as_slice());
        let index_encoded_size =
            compute_index_encoded_size(self.index_codecs.as_ref(), &index_shape)?;
        let num_chunks = chunks_per_shard
            .iter()
            .map(|i| usize::try_from(i.get()).unwrap())
            .product::<usize>();
        Ok(ShardEncodeLayout {
            chunks_per_shard,
            subchunk_grid,
            index_shape,
            index_encoded_size,
            num_chunks,
        })
    }

    /// Encode a single subchunk, returning `Ok(None)` if it is composed entirely of the fill value.
    pub(super) fn encode_subchunk_bytes<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        subchunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        if bytes.is_fill_value(&self.fill_value) {
            return Ok(None);
        }
        self.inner_codecs
            .encode(bytes, subchunk_shape, options, resources)
            .map(Some)
    }

    /// Encode a decoded shard index vector into its byte representation.
    pub(super) fn encode_shard_index(
        &self,
        shard_index: Vec<u64>,
        index_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'static>, CodecError> {
        let encoded = self.index_codecs.encode(
            ArrayBytes::from(transmute_to_bytes_vec(shard_index)),
            index_shape,
            options,
            resources,
        )?;
        Ok(encoded.into_static())
    }

    /// Write an encoded shard index into the start or end of `shard`'s spare capacity.
    fn write_encoded_index_into_spare(
        &self,
        shard: &mut Vec<u8>,
        shard_length: usize,
        encoded_index: &[u8],
    ) {
        let shard_slice = shard.spare_capacity_mut();
        match self.index_location {
            ShardingIndexLocation::Start => {
                crate::write_copy_of_slice(&mut shard_slice[..encoded_index.len()], encoded_index);
            }
            ShardingIndexLocation::End => {
                crate::write_copy_of_slice(
                    &mut shard_slice[shard_length - encoded_index.len()..shard_length],
                    encoded_index,
                );
            }
        }
    }

    /// Computed the bounded size of an encoded shard from
    ///  - the chunk bytes representation, and
    ///  - the number of chunks per shard.
    ///
    /// Equal to `num chunks * max chunk size + index size`
    fn encoded_shard_bounded_size(
        index_encoded_size: u64,
        chunk_encoded_size: u64,
        chunks_per_shard: &[NonZeroU64],
    ) -> u64 {
        let num_chunks = chunks_per_shard.iter().map(|i| i.get()).product::<u64>();
        num_chunks * chunk_encoded_size + index_encoded_size
    }

    /// Encode an inner chunk from the `decoded_value` or return None.
    /// The `chunk_index` is the lexicographic index into the underlying grid.
    fn encode_inner_by_chunk_index(
        &self,
        chunk_index: usize,
        decoded_value: &ArrayBytes,
        subchunk_grid: &RegularBoundedChunkGrid,
        options_inner: &CodecOptions,
        resources_inner: &ComputeResources,
    ) -> Option<Result<(usize, Bytes), CodecError>> {
        let data_type = self.inner_codecs.data_type();
        let chunk_subset = subchunk_subset(subchunk_grid, chunk_index);

        let bytes = match decoded_value.extract_array_subset(
            &chunk_subset,
            subchunk_grid.array_shape(),
            data_type,
        ) {
            Ok(bytes) => bytes,
            Err(err) => return Some(Err(err)),
        };

        let chunk_shape = chunk_subset.chunk_shape().expect("nonempty subchunk");
        self.encode_subchunk_bytes(bytes, &chunk_shape, options_inner, resources_inner)
            .map(|opt| opt.map(|encoded| (chunk_index, encoded.into_bytes())))
            .transpose()
    }

    /// Encode an inner subchunk into a [`BytePayload`], returning `None` if it equals the fill value.
    fn encode_inner_payload_by_chunk_index(
        &self,
        chunk_index: usize,
        decoded_value: &ArrayBytes,
        subchunk_grid: &RegularBoundedChunkGrid,
        options_inner: &CodecOptions,
        resources_inner: &ComputeResources,
    ) -> Option<Result<(usize, BytePayload<'static>), CodecError>> {
        let data_type = self.inner_codecs.data_type();
        let chunk_subset = subchunk_subset(subchunk_grid, chunk_index);

        let bytes = match decoded_value.extract_array_subset(
            &chunk_subset,
            subchunk_grid.array_shape(),
            data_type,
        ) {
            Ok(bytes) => bytes,
            Err(err) => return Some(Err(err)),
        };

        if bytes.is_fill_value(&self.fill_value) {
            return None;
        }
        let chunk_shape = chunk_subset.chunk_shape().expect("nonempty subchunk");
        Some(
            self.inner_codecs
                .encode_payload(bytes, &chunk_shape, options_inner, resources_inner)
                .map(|payload| (chunk_index, payload.into_static())),
        )
    }

    /// Encode subchunks in parallel and return a vectored [`BytePayload`] containing the subchunk
    /// buffers and encoded shard index without allocating or copying into a flat shard buffer.
    fn encode_vectored_payload(
        &self,
        decoded_value: &ArrayBytes,
        shard_shape: &[NonZeroU64],
        subchunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<BytePayload<'static>, CodecError> {
        let layout = self.encode_layout(shard_shape, subchunk_shape)?;
        let index_encoded_size = layout.index_encoded_size;
        let n_chunks = layout.num_chunks;
        let subchunk_grid = layout.subchunk_grid;

        let (shard_concurrent_limit, resources_inner) = split_compute_resources(
            resources,
            &self.recommended_concurrency(shard_shape)?,
            &self.inner_codecs.recommended_concurrency(subchunk_shape)?,
        );

        let encoded_chunks: Vec<(usize, BytePayload<'static>)> =
            match self.options.subchunk_write_order() {
                SubchunkWriteOrder::C
                | SubchunkWriteOrder::Lexicographic
                | SubchunkWriteOrder::Unordered => (0..n_chunks)
                    .concurrent_limit(shard_concurrent_limit)
                    .filter_map(|chunk_index| {
                        self.encode_inner_payload_by_chunk_index(
                            chunk_index,
                            decoded_value,
                            &subchunk_grid,
                            options,
                            &resources_inner,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                order @ (SubchunkWriteOrder::Colexicographic | SubchunkWriteOrder::Morton) => {
                    subchunk_order_iterator(order, n_chunks, &subchunk_grid)
                        .concurrent_limit(shard_concurrent_limit)
                        .filter_map(|chunk_index| {
                            self.encode_inner_payload_by_chunk_index(
                                chunk_index,
                                decoded_value,
                                &subchunk_grid,
                                options,
                                &resources_inner,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?
                }
            };

        let mut shard_index = vec![u64::MAX; layout.index_shape.num_elements_usize()];
        let mut offset = match self.index_location {
            ShardingIndexLocation::Start => index_encoded_size,
            ShardingIndexLocation::End => 0,
        };

        let mut total_parts = 1usize;
        for (chunk_index, payload) in &encoded_chunks {
            let chunk_len = u64::try_from(payload.len()).unwrap();
            shard_index[chunk_index * 2] = offset;
            shard_index[chunk_index * 2 + 1] = chunk_len;
            offset += chunk_len;
            total_parts += match payload {
                BytePayload::Single(_) => 1,
                BytePayload::Vectored(inner) => inner.len(),
            };
        }

        let encoded_array_index =
            self.encode_shard_index(shard_index, &layout.index_shape, options, resources)?;

        if encoded_chunks.is_empty() {
            return Ok(BytePayload::Single(encoded_array_index));
        }

        let mut parts: Vec<CowBytes<'static>> = Vec::with_capacity(total_parts);
        let trailing_index = match self.index_location {
            ShardingIndexLocation::Start => {
                parts.push(encoded_array_index);
                None
            }
            ShardingIndexLocation::End => Some(encoded_array_index),
        };
        for (_, payload) in encoded_chunks {
            match payload {
                BytePayload::Single(b) => {
                    if !b.is_empty() {
                        parts.push(b);
                    }
                }
                BytePayload::Vectored(inner) => {
                    parts.extend(inner.into_iter().filter(|b| !b.is_empty()));
                }
            }
        }
        if let Some(encoded_array_index) = trailing_index {
            parts.push(encoded_array_index);
        }

        if parts.len() == 1 {
            Ok(BytePayload::Single(parts.pop().unwrap_or_default()))
        } else {
            Ok(BytePayload::Vectored(parts))
        }
    }

    /// Preallocate shard, encode and write chunks (in parallel), then truncate shard
    #[allow(clippy::too_many_lines)]
    fn encode_bounded(
        &self,
        decoded_value: &ArrayBytes,
        shard_shape: &[NonZeroU64],
        subchunk_shape: &[NonZeroU64],
        chunk_size_bounded: u64,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Vec<u8>, CodecError> {
        // Calculate maximum possible shard size
        let layout = self.encode_layout(shard_shape, subchunk_shape)?;
        let shard_size_bounded = Self::encoded_shard_bounded_size(
            layout.index_encoded_size,
            chunk_size_bounded,
            layout.chunks_per_shard.as_slice(),
        );

        let shard_size_bounded = usize::try_from(shard_size_bounded).unwrap();
        let index_encoded_size = usize::try_from(layout.index_encoded_size).unwrap();

        // Allocate an array for the shard
        let mut shard = Vec::with_capacity(shard_size_bounded);

        // Allocate the decoded shard index
        let mut shard_index = vec![u64::MAX; layout.index_shape.num_elements_usize()];
        let encoded_shard_offset: usize = match self.index_location {
            ShardingIndexLocation::Start => index_encoded_size,
            ShardingIndexLocation::End => 0,
        };

        // Calc self/internal concurrent limits
        let (shard_concurrent_limit, resources) = split_compute_resources(
            resources,
            &self.recommended_concurrency(shard_shape)?,
            &self.inner_codecs.recommended_concurrency(subchunk_shape)?,
        );

        let n_chunks = layout.num_chunks;
        let subchunk_grid = layout.subchunk_grid;
        let shard_slice = UnsafeCellSlice::new(shard.spare_capacity_mut());
        // Encode the shards and update the shard index
        let subchunks_write_order = self.options.subchunk_write_order();
        let encoded_shard_offset = match subchunks_write_order {
            SubchunkWriteOrder::Unordered => {
                let encoded_shard_offset_atomic: AtomicUsize = encoded_shard_offset.into();
                let shard_index_slice = UnsafeCellSlice::new(&mut shard_index);
                (0..n_chunks)
                    .concurrent_limit(shard_concurrent_limit)
                    .try_for_each(|chunk_index: usize| {
                        let maybe_chunk_encoded_with_id = self.encode_inner_by_chunk_index(
                            chunk_index,
                            decoded_value,
                            &subchunk_grid,
                            options,
                            &resources,
                        );
                        if let Some(chunk_encoded_with_id) = maybe_chunk_encoded_with_id {
                            // We don't need to worry about the id because the order here is random.
                            let chunk_encoded = chunk_encoded_with_id?.1;
                            let chunk_offset = encoded_shard_offset_atomic.fetch_add(
                                chunk_encoded.len(),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            if chunk_offset + chunk_encoded.len() > shard_size_bounded {
                                // This is a dev error, indicates the codec bounded size is not correct
                                return Err(CodecError::from(
                                    "Sharding did not allocate a large enough buffer",
                                ));
                            }

                            // SAFETY: each chunk index is visited once, so its index entries are written by one task.
                            let shard_index_unsafe = unsafe {
                                shard_index_slice.index_mut(chunk_index * 2..chunk_index * 2 + 2)
                            };
                            shard_index_unsafe[0] = u64::try_from(chunk_offset).unwrap();
                            shard_index_unsafe[1] = u64::try_from(chunk_encoded.len()).unwrap();
                            // SAFETY: `fetch_add` reserves a unique byte range for each chunk.
                            unsafe {
                                shard_slice.write_copy_of_slice_at(chunk_offset, &chunk_encoded)
                            };
                        }
                        Ok(())
                    })?;
                Ok::<_, CodecError>(
                    encoded_shard_offset_atomic.load(std::sync::atomic::Ordering::Relaxed),
                )
            }
            SubchunkWriteOrder::C
            | SubchunkWriteOrder::Lexicographic
            | SubchunkWriteOrder::Colexicographic
            | SubchunkWriteOrder::Morton => {
                let chunk_order =
                    subchunk_order_iterator(subchunks_write_order, n_chunks, &subchunk_grid);
                let encoded_chunk_ids_and_chunks: Vec<(usize, Bytes)> = chunk_order
                    .concurrent_limit(shard_concurrent_limit)
                    .filter_map(|chunk_index: usize| {
                        self.encode_inner_by_chunk_index(
                            chunk_index,
                            decoded_value,
                            &subchunk_grid,
                            options,
                            &resources,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let total_offset = encoded_chunk_ids_and_chunks.iter().fold(
                    encoded_shard_offset,
                    |acc: usize, (i, chunk)| {
                        let chunk_len_usize = chunk.len();
                        let chunk_length = u64::try_from(chunk_len_usize).unwrap();
                        let chunk_offset = u64::try_from(acc).unwrap();
                        let shard_index_unsafe = shard_index.index_mut(i * 2..i * 2 + 2);
                        shard_index_unsafe[0] = chunk_offset;
                        shard_index_unsafe[1] = chunk_length;
                        acc + chunk_len_usize
                    },
                );
                if total_offset > shard_size_bounded {
                    // This is a dev error, indicates the codec bounded size is not correct
                    return Err(CodecError::from(
                        "Sharding did not allocate a large enough buffer",
                    ));
                }
                encoded_chunk_ids_and_chunks
                    .concurrent_limit(shard_concurrent_limit)
                    .for_each(|(chunk_index, chunk): (usize, Bytes)| {
                        let chunk_offset = usize::try_from(shard_index[chunk_index * 2]).unwrap();
                        // SAFETY: the shard index assigns each chunk a unique byte range.
                        unsafe { shard_slice.write_copy_of_slice_at(chunk_offset, &chunk) };
                    });
                Ok(total_offset)
            }
        }?;

        // Truncate shard
        let shard_length = encoded_shard_offset
            + match self.index_location {
                ShardingIndexLocation::Start => 0,
                ShardingIndexLocation::End => index_encoded_size,
            };
        if shard_length > shard_size_bounded {
            // This is a dev error, indicates the codec bounded size is not correct.
            // The chunks may individually fit within the bounded size while the
            // chunks plus the shard index do not.
            return Err(CodecError::from(
                "Sharding did not allocate a large enough buffer",
            ));
        }

        // Encode and write array index
        let encoded_array_index =
            self.encode_shard_index(shard_index, &layout.index_shape, options, &resources)?;
        self.write_encoded_index_into_spare(&mut shard, shard_length, &encoded_array_index);
        // SAFETY: all elements have been initialised
        unsafe { shard.set_len(shard_length) };
        Ok(shard)
    }

    /// Encode subchunks (in parallel), then allocate shard, then write to shard (in parallel)
    // TODO: Collecting chunks then allocating shard can use a lot of memory, have a low memory variant
    // TODO: Also benchmark performance with just performing an alloc like 1x decoded size and writing directly into it, growing if needed
    #[allow(clippy::too_many_lines)]
    fn encode_unbounded(
        &self,
        decoded_value: &ArrayBytes,
        shard_shape: &[NonZeroU64],
        subchunk_shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<Vec<u8>, CodecError> {
        let layout = self.encode_layout(shard_shape, subchunk_shape)?;
        let index_encoded_size = usize::try_from(layout.index_encoded_size).unwrap();
        let n_chunks = layout.num_chunks;
        let subchunk_grid = layout.subchunk_grid;

        // Calc self/internal concurrent limits
        let (shard_concurrent_limit, resources_inner) = split_compute_resources(
            resources,
            &self.recommended_concurrency(shard_shape)?,
            &self.inner_codecs.recommended_concurrency(subchunk_shape)?,
        );

        #[cfg(not(target_arch = "wasm32"))]
        let iterator = subchunk_order_iterator(
            self.options.subchunk_write_order(),
            n_chunks,
            &subchunk_grid,
        )
        .into_par_iter();
        #[cfg(target_arch = "wasm32")]
        let iterator = subchunk_order_iterator(
            self.options.subchunk_write_order(),
            n_chunks,
            &subchunk_grid,
        );

        let encoded_chunks: Vec<(usize, Bytes)> = iterator
            .concurrent_limit(shard_concurrent_limit)
            .filter_map(|chunk_index| {
                self.encode_inner_by_chunk_index(
                    chunk_index,
                    decoded_value,
                    &subchunk_grid,
                    options,
                    &resources_inner,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Allocate the shard
        let encoded_chunk_length = encoded_chunks
            .iter()
            .map(|(_, bytes)| bytes.len())
            .sum::<usize>();
        let shard_length = encoded_chunk_length + index_encoded_size;
        let mut shard = Vec::with_capacity(shard_length);

        // Allocate the decoded shard index
        let mut shard_index = vec![u64::MAX; layout.index_shape.num_elements_usize()];
        let encoded_shard_offset = match self.index_location {
            ShardingIndexLocation::Start => index_encoded_size,
            ShardingIndexLocation::End => 0,
        };
        let shard_slice = UnsafeCellSlice::new(shard.spare_capacity_mut());

        // Write shard and update shard index
        if !encoded_chunks.is_empty() {
            match self.options.subchunk_write_order() {
                SubchunkWriteOrder::Unordered => {
                    let encoded_shard_offset_atomic: AtomicUsize = encoded_shard_offset.into();
                    let shard_index_slice = UnsafeCellSlice::new(&mut shard_index);
                    encoded_chunks
                        .concurrent_limit(resources.compute_target())
                        .for_each(|(chunk_index, chunk_encoded): (usize, Bytes)| {
                            let chunk_offset = encoded_shard_offset_atomic.fetch_add(
                                chunk_encoded.len(),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            // SAFETY: each chunk index is visited once, so its index entries are written by one task.
                            let shard_index_unsafe = unsafe {
                                shard_index_slice.index_mut(chunk_index * 2..chunk_index * 2 + 2)
                            };
                            shard_index_unsafe[0] = u64::try_from(chunk_offset).unwrap();
                            shard_index_unsafe[1] = u64::try_from(chunk_encoded.len()).unwrap();
                            // SAFETY: `fetch_add` reserves a unique byte range for each chunk.
                            unsafe {
                                shard_slice.write_copy_of_slice_at(chunk_offset, &chunk_encoded)
                            };
                        });
                }
                SubchunkWriteOrder::C
                | SubchunkWriteOrder::Lexicographic
                | SubchunkWriteOrder::Colexicographic
                | SubchunkWriteOrder::Morton => {
                    let mut offset = encoded_shard_offset;
                    for (i, chunk) in &encoded_chunks {
                        let chunk_len_usize = chunk.len();
                        let chunk_length = u64::try_from(chunk_len_usize).unwrap();
                        let chunk_offset = u64::try_from(offset).unwrap();
                        let shard_index_unsafe = shard_index.index_mut(i * 2..i * 2 + 2);
                        shard_index_unsafe[0] = chunk_offset;
                        shard_index_unsafe[1] = chunk_length;
                        offset += chunk_len_usize;
                    }
                    encoded_chunks
                        .concurrent_limit(resources.compute_target())
                        .for_each(|(chunk_index, chunk): (usize, Bytes)| {
                            let chunk_offset =
                                usize::try_from(shard_index[chunk_index * 2]).unwrap();
                            // SAFETY: the shard index assigns each chunk a unique byte range.
                            unsafe { shard_slice.write_copy_of_slice_at(chunk_offset, &chunk) };
                        });
                }
            }
        }

        // Write shard index
        let encoded_array_index =
            self.encode_shard_index(shard_index, &layout.index_shape, options, resources)?;
        self.write_encoded_index_into_spare(&mut shard, shard_length, &encoded_array_index);
        // SAFETY: all elements have been initialised
        unsafe { shard.set_len(shard_length) };
        Ok(shard)
    }

    /// Decode the shard index inside the given encoded shard.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the decoded shard index is not valid.
    ///
    /// # Panics
    /// Panics if the encoded index size or the encoded shard minus its index length exceeds [`usize::MAX`].
    pub(crate) fn decode_index(
        &self,
        encoded_shard: &[u8],
        chunks_per_shard: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<super::ShardIndex, CodecError> {
        // Get index array representation and encoded size
        let index_shape = sharding_index_shape(chunks_per_shard);
        let index_encoded_size =
            compute_index_encoded_size(self.index_codecs.as_ref(), &index_shape)?;

        // Get encoded shard index
        if (encoded_shard.len() as u64) < index_encoded_size {
            return Err(CodecError::Other(
                "The encoded shard is smaller than the expected size of its index.".to_string(),
            ));
        }

        let index_encoded_size = usize::try_from(index_encoded_size).unwrap();
        let (encoded_shard_index, data_region) = match self.index_location {
            ShardingIndexLocation::Start => (
                &encoded_shard[..index_encoded_size],
                index_encoded_size..encoded_shard.len(),
            ),
            ShardingIndexLocation::End => {
                let data_end = encoded_shard.len() - index_encoded_size;
                (&encoded_shard[data_end..], 0..data_end)
            }
        };

        // Decode the shard index
        let entries = decode_shard_index(
            encoded_shard_index,
            &index_shape,
            self.index_codecs.as_ref(),
            self.index_location,
            options,
            resources,
        )?;
        Ok(super::ShardIndex {
            entries,
            data_region,
        })
    }
}
