//! Planned partial decoding for the `sharding_indexed` codec.

use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;

use smallvec::SmallVec;
use zarrs_chunk_grid::{ChunkGridTraits, Indexer};
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DecodeRequest, IndexedTasks, Join, Outcome,
    PlanIndexer, PrepareDecode, PreparedDecoder, ReadIntent, Reads, SubdividedTarget, Task,
    TaskTarget, TaskValue, decode_whole, place_decoded, place_fill_value,
};
use zarrs_codec::{
    ArrayBytes, ArrayCodecTraits, ArrayToBytesCodecDecodeIntoExt as _, ArrayToBytesCodecTraits,
    BytesDecodeInput, CodecError, CodecOptions, CowBytes, InvalidNumberOfElementsError,
    RecommendedConcurrency, copy_fill_value_into, copy_fill_value_into_elements,
    decode_into_array_bytes_target_elements,
};
use zarrs_storage::byte_range::ByteRange;

use super::{
    ShardDataRegion, ShardIndexLayout, ShardingCodecBound, SubchunkIndices,
    group_indices_by_subchunk, merge_indexer_subchunks, nested_local_subchunk_grids,
    shard_index_out_of_bounds, subchunk_grid, subchunk_slice, subchunk_source,
    validate_subchunk_encoded_size,
};
use crate::array::array_bytes_internal::{merge_chunks, optional_innermost};
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{ArraySubset, ArraySubsetTraits, ChunkGrid, ravel_indices};

/// Precomputed geometry of all subchunks intersecting a validated non-empty array subset.
#[derive(Clone, Debug)]
struct SubsetPlanLayout {
    shard_shape: SmallVec<[u64; 4]>,
    subchunk_shape: SmallVec<[u64; 4]>,
    grid_shape: SmallVec<[u64; 4]>,
    subset_start: SmallVec<[u64; 4]>,
    subset_end: SmallVec<[u64; 4]>,
    subchunks_start: SmallVec<[u64; 4]>,
    subchunks_shape: SmallVec<[u64; 4]>,
    num_subchunks: usize,
}

/// Lightweight per-child geometry needed by `step` and the whole-subchunk direct path.
struct StepSubchunkGeometry {
    shard_index_idx: usize,
    subchunk_shape: SmallVec<[NonZeroU64; 4]>,
    whole: bool,
}

/// Per-child overlap geometry derived in O(ndim) from [`SubsetPlanLayout`].
struct ChildSubchunkGeometry {
    step: StepSubchunkGeometry,
    subchunk_rel_ranges: SmallVec<[Range<u64>; 4]>,
}

impl ChildSubchunkGeometry {
    fn subchunk_overlap(&self) -> ArraySubset {
        ArraySubset::from(self.subchunk_rel_ranges.iter().cloned())
    }

    fn overlap_num_elements(&self) -> u64 {
        self.subchunk_rel_ranges
            .iter()
            .fold(1u64, |acc, r| acc.saturating_mul(r.end - r.start))
    }
}

impl SubsetPlanLayout {
    fn new(
        shape: &[NonZeroU64],
        subchunk_shape: &[NonZeroU64],
        subchunk_grid: &RegularBoundedChunkGrid,
        subset: &dyn ArraySubsetTraits,
    ) -> Result<Self, CodecError> {
        let subchunks = subchunk_grid
            .chunks_in_array_subset(subset)?
            .ok_or_else(|| {
                CodecError::Other(
                    "array subset is out of bounds of shard subchunk grid".to_string(),
                )
            })?;
        let num_subchunks = usize::try_from(subchunks.num_elements()).map_err(|_| {
            CodecError::Other("intersecting subchunk count overflows usize".to_string())
        })?;
        let shard_shape: SmallVec<[u64; 4]> = shape.iter().map(|d| d.get()).collect();
        let subchunk_shape: SmallVec<[u64; 4]> = subchunk_shape.iter().map(|d| d.get()).collect();
        let grid_shape: SmallVec<[u64; 4]> = subchunk_grid.grid_shape().into();
        let subset_start: SmallVec<[u64; 4]> = subset.start().iter().copied().collect();
        let subset_end: SmallVec<[u64; 4]> = subset.end_exc().iter().copied().collect();
        let subchunks_start: SmallVec<[u64; 4]> = subchunks.start().into();
        let subchunks_shape: SmallVec<[u64; 4]> = subchunks.shape().into();
        Ok(Self {
            shard_shape,
            subchunk_shape,
            grid_shape,
            subset_start,
            subset_end,
            subchunks_start,
            subchunks_shape,
            num_subchunks,
        })
    }

    /// Unravel one reverse dimension of child index `rem`, returning
    /// `(coord, sub_start, sub_end, ov_start, ov_end)`.
    #[inline(always)]
    fn unravel_dim(&self, d: usize, rem: &mut u64) -> Option<(u64, u64, u64, u64, u64)> {
        let extent = self.subchunks_shape[d];
        let rel = *rem % extent;
        *rem /= extent;
        let coord = self.subchunks_start[d].checked_add(rel)?;
        let sc_len = self.subchunk_shape[d];
        let sub_start = coord.checked_mul(sc_len)?;
        let sub_end = coord
            .saturating_add(1)
            .saturating_mul(sc_len)
            .min(self.shard_shape[d]);
        let ov_start = sub_start.max(self.subset_start[d]);
        let ov_end = sub_end.min(self.subset_end[d]);
        Some((coord, sub_start, sub_end, ov_start, ov_end))
    }

    /// Compute the output-relative [`ArraySubset`] for child `index` (the slot subsets of a
    /// [`SubdividedTarget`]).
    fn output_subset(&self, index: usize) -> Option<ArraySubset> {
        if index >= self.num_subchunks {
            return None;
        }
        let ndim = self.shard_shape.len();
        let mut ranges: SmallVec<[Range<u64>; 4]> = SmallVec::from_elem(0..0, ndim);
        let mut rem = index as u64;
        for d in (0..ndim).rev() {
            let (_, _, _, ov_start, ov_end) = self.unravel_dim(d, &mut rem)?;
            ranges[d] = (ov_start - self.subset_start[d])..(ov_end - self.subset_start[d]);
        }
        Some(ArraySubset::from(ranges.into_iter()))
    }

    fn step_geometry(&self, index: usize) -> Result<StepSubchunkGeometry, CodecError> {
        if index >= self.num_subchunks {
            return Err(CodecError::Other(format!(
                "subchunk child index {index} out of bounds for length {}",
                self.num_subchunks
            )));
        }
        let ndim = self.shard_shape.len();
        let mut subchunk_shape = SmallVec::from_elem(NonZeroU64::MIN, ndim);
        let mut whole = true;
        let mut rem = index as u64;
        let mut shard_index_u64 = 0u64;
        let mut grid_stride = 1u64;
        for d in (0..ndim).rev() {
            let (coord, sub_start, sub_end, ov_start, ov_end) = self
                .unravel_dim(d, &mut rem)
                .ok_or_else(shard_index_out_of_bounds)?;
            shard_index_u64 = coord
                .checked_mul(grid_stride)
                .and_then(|v| shard_index_u64.checked_add(v))
                .ok_or_else(shard_index_out_of_bounds)?;
            grid_stride = grid_stride
                .checked_mul(self.grid_shape[d])
                .ok_or_else(shard_index_out_of_bounds)?;
            let sub_len = sub_end
                .checked_sub(sub_start)
                .and_then(NonZeroU64::new)
                .ok_or_else(|| CodecError::Other("empty subchunk in shard grid".to_string()))?;
            if ov_start != sub_start || ov_end != sub_end {
                whole = false;
            }
            subchunk_shape[d] = sub_len;
        }
        let shard_index_idx =
            usize::try_from(shard_index_u64).map_err(|_| shard_index_out_of_bounds())?;
        Ok(StepSubchunkGeometry {
            shard_index_idx,
            subchunk_shape,
            whole,
        })
    }

    fn subchunk_overlap(&self, index: usize) -> Result<ArraySubset, CodecError> {
        if index >= self.num_subchunks {
            return Err(CodecError::Other(format!(
                "subchunk child index {index} out of bounds for length {}",
                self.num_subchunks
            )));
        }
        let ndim = self.shard_shape.len();
        let mut subchunk_rel_ranges = SmallVec::<[Range<u64>; 4]>::from_elem(0..0, ndim);
        let mut rem = index as u64;
        for d in (0..ndim).rev() {
            let (_, sub_start, _, ov_start, ov_end) = self
                .unravel_dim(d, &mut rem)
                .ok_or_else(shard_index_out_of_bounds)?;
            subchunk_rel_ranges[d] = (ov_start - sub_start)..(ov_end - sub_start);
        }
        Ok(ArraySubset::from(subchunk_rel_ranges.into_iter()))
    }

    fn geometry(&self, index: usize) -> Result<ChildSubchunkGeometry, CodecError> {
        if index >= self.num_subchunks {
            return Err(CodecError::Other(format!(
                "subchunk child index {index} out of bounds for length {}",
                self.num_subchunks
            )));
        }
        let ndim = self.shard_shape.len();
        let mut subchunk_shape = SmallVec::from_elem(NonZeroU64::MIN, ndim);
        let mut subchunk_rel_ranges = SmallVec::from_elem(0..0, ndim);
        let mut whole = true;
        let mut rem = index as u64;
        let mut shard_index_u64 = 0u64;
        let mut grid_stride = 1u64;
        for d in (0..ndim).rev() {
            let (coord, sub_start, sub_end, ov_start, ov_end) = self
                .unravel_dim(d, &mut rem)
                .ok_or_else(shard_index_out_of_bounds)?;
            shard_index_u64 = coord
                .checked_mul(grid_stride)
                .and_then(|v| shard_index_u64.checked_add(v))
                .ok_or_else(shard_index_out_of_bounds)?;
            grid_stride = grid_stride
                .checked_mul(self.grid_shape[d])
                .ok_or_else(shard_index_out_of_bounds)?;
            let sub_len = sub_end
                .checked_sub(sub_start)
                .and_then(NonZeroU64::new)
                .ok_or_else(|| CodecError::Other("empty subchunk in shard grid".to_string()))?;
            if ov_start != sub_start || ov_end != sub_end {
                whole = false;
            }
            subchunk_shape[d] = sub_len;
            subchunk_rel_ranges[d] = (ov_start - sub_start)..(ov_end - sub_start);
        }
        let shard_index_idx =
            usize::try_from(shard_index_u64).map_err(|_| shard_index_out_of_bounds())?;
        Ok(ChildSubchunkGeometry {
            step: StepSubchunkGeometry {
                shard_index_idx,
                subchunk_shape,
                whole,
            },
            subchunk_rel_ranges,
        })
    }
}

/// Returns `true` if a shard of `shape` has a single subchunk.
fn has_single_subchunk(shape: &[NonZeroU64], subchunk_shape: &[NonZeroU64]) -> bool {
    std::iter::zip(shape, subchunk_shape).all(|(s, c)| s <= c)
}

/// Validate a decode `request` against a shard of `shape`.
fn validate_decode_request(
    request: &DecodeRequest<'_>,
    shape: &[NonZeroU64],
) -> Result<(), CodecError> {
    request.indexer.validate(shape)?;
    let expected_elements = request.indexer.as_indexer().len();
    if let Some(target_num_elements) = request.target.num_elements()
        && target_num_elements != expected_elements
    {
        return Err(
            InvalidNumberOfElementsError::new(target_num_elements, expected_elements).into(),
        );
    }
    Ok(())
}

/// If `subset` is non-empty and lies wholly inside one subchunk, return that subchunk's coordinates.
fn single_subchunk_for_subset(
    subchunk_shape: &[NonZeroU64],
    subset: &dyn ArraySubsetTraits,
) -> Option<SmallVec<[u64; 4]>> {
    if subset.is_empty() {
        return None;
    }
    let start = subset.start();
    let shape = subset.shape();
    if start.len() != subchunk_shape.len() || shape.len() != subchunk_shape.len() {
        return None;
    }
    let mut coords = SmallVec::with_capacity(subchunk_shape.len());
    for ((&s, &len), &sc) in start.iter().zip(shape.iter()).zip(subchunk_shape) {
        let first = s / sc;
        let last = (s.checked_add(len)?.checked_sub(1)?) / sc;
        if first != last {
            return None;
        }
        coords.push(first);
    }
    Some(coords)
}

/// Backing storage for a decoded shard index shared across parallel subchunk tasks without
/// copying `Vec<u64>` into `Arc<[u64]>`.
enum ShardIndexSource {
    Owned(Vec<u64>),
    Prepared(Arc<ShardDecoder>),
}

impl ShardIndexSource {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Owned(index) => index,
            Self::Prepared(decoder) => decoder.shard_index.as_deref().unwrap_or(&[]),
        }
    }
}

/// Where the subchunk tasks of a subset decode place their output.
// Stored inline in the shared tasks, so boxing the target would only add an allocation.
#[expect(clippy::large_enum_variant)]
enum SubsetOutput<'t> {
    /// Decode each subchunk overlap into its slot of a [`SubdividedTarget`].
    Into(SubdividedTarget<'t>),
    /// Return each subchunk overlap as a [`TaskValue::Array`] for merging (used for variable-length data types).
    Value,
}

/// Indexed tasks decoding each intersecting subchunk of a subset.
struct ShardingSubsetTasks<'a, 't> {
    codec: Arc<ShardingCodecBound>,
    source: ByteSource<'a>,
    shard_index: ShardIndexSource,
    region: ShardDataRegion,
    layout: SubsetPlanLayout,
    output: SubsetOutput<'t>,
    inner_concurrency: RecommendedConcurrency,
    direct_whole: bool,
    options: CodecOptions,
}

impl<'a, 't: 'a> ShardingSubsetTasks<'a, 't> {
    /// Returns the encoded bytes of a whole subchunk decoded directly, or [`None`] if it is missing.
    fn whole_subchunk_bytes(
        &self,
        range: &Range<u64>,
        reads: Reads<'a>,
    ) -> Result<Option<CowBytes<'a>>, CodecError> {
        if let Some(mem) = self.source.as_memory() {
            return Ok(Some(subchunk_slice(mem, range)?));
        }
        reads.into_single()
    }

    /// Decode subchunk `index` into its slot of `target`.
    fn compute_into(
        &self,
        target: &SubdividedTarget<'t>,
        index: usize,
        geom: &StepSubchunkGeometry,
        range: Option<Range<u64>>,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let Some(range) = range else {
            let (mut slot, init) = target.take_uninit(index)?;
            copy_fill_value_into(self.codec.data_type(), &self.codec.fill_value, &mut slot)?;
            // SAFETY: `copy_fill_value_into` initialized every element of the slot.
            unsafe { init.assume_init() };
            return Ok(Outcome::done());
        };
        if geom.whole && self.direct_whole {
            let (mut slot, init) = target.take_uninit(index)?;
            if let Some(encoded) = self.whole_subchunk_bytes(&range, reads)? {
                self.codec.inner_codecs.decode_into(
                    BytesDecodeInput::Bytes(encoded),
                    &geom.subchunk_shape,
                    &mut slot,
                    &self.options,
                    ctx.resources(),
                )?;
            } else {
                copy_fill_value_into(self.codec.data_type(), &self.codec.fill_value, &mut slot)?;
            }
            // SAFETY: a successful `ArrayToBytesCodecDecodeIntoExt::decode_into` initialized every
            // element of the slot, as did `copy_fill_value_into`.
            unsafe { init.assume_init() };
            return Ok(Outcome::done());
        }
        // Preserve owned-target keepalive across `Outcome::Next` hops so child tasks remain sound
        // if this parent task is dropped before the child completes (e.g. async cancellation).
        let (slot, init) = target.take_target_uninit(index)?;
        let sub_src = subchunk_source(&self.source, &range)?;
        let overlap = self.layout.subchunk_overlap(index)?;
        let task = self.codec.inner_codecs.clone().plan_decode(
            sub_src,
            &geom.subchunk_shape,
            DecodeRequest {
                indexer: PlanIndexer::Subset(overlap),
                target: slot,
            },
            &self.options,
        )?;
        // SAFETY: `inner_codecs` is a `CodecChainBound`, which implements
        // `ArrayToBytesCodecDirectDecodeTraits`, so a task it plans into a target initializes every
        // element of that target before completing with `Ok`.
        // A nested sharding task completes with `Ok` only once every inner subchunk has.
        Ok(unsafe { init.assume_init_after(task) }.into_outcome())
    }

    /// Decode the overlap of subchunk `index` as a [`TaskValue::Array`].
    fn compute_value(
        &self,
        geom: &ChildSubchunkGeometry,
        range: Option<Range<u64>>,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let Some(range) = range else {
            let fill = ArrayBytes::new_fill_value(
                self.codec.data_type(),
                geom.overlap_num_elements(),
                &self.codec.fill_value,
            )?;
            return Ok(Outcome::Value(TaskValue::Array(fill)));
        };
        let request = DecodeRequest {
            indexer: PlanIndexer::Subset(geom.subchunk_overlap()),
            target: TaskTarget::Value,
        };
        if geom.step.whole && self.direct_whole {
            let encoded = self
                .whole_subchunk_bytes(&range, reads)?
                .map(BytesDecodeInput::Bytes);
            return decode_whole(
                &*self.codec.inner_codecs,
                encoded,
                &geom.step.subchunk_shape,
                request,
                &self.options,
                ctx.resources(),
            );
        }
        let sub_src = subchunk_source(&self.source, &range)?;
        let task = self.codec.inner_codecs.clone().plan_decode(
            sub_src,
            &geom.step.subchunk_shape,
            request,
            &self.options,
        )?;
        Ok(task.into_outcome())
    }
}

impl<'a, 't: 'a> IndexedTasks<'a> for ShardingSubsetTasks<'a, 't> {
    fn len(&self) -> usize {
        self.layout.num_subchunks
    }

    fn child_concurrency(&self) -> RecommendedConcurrency {
        self.inner_concurrency.clone()
    }

    fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError> {
        let geom = self.layout.step_geometry(index)?;
        let Some(range) = self
            .region
            .subchunk_range(self.shard_index.as_slice(), geom.shard_index_idx)?
        else {
            return Ok(ChildStep::Compute);
        };
        validate_subchunk_encoded_size(
            &self.codec.inner_codecs,
            &geom.subchunk_shape,
            range.end - range.start,
        )?;
        if geom.whole && self.direct_whole && self.source.as_memory().is_none() {
            return Ok(ChildStep::Read {
                source: subchunk_source(&self.source, &range)?,
                intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
            });
        }
        // Whole subchunks of an in-memory shard are decoded from it in `compute`.
        Ok(ChildStep::Compute)
    }

    fn compute(
        &self,
        index: usize,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        match &self.output {
            SubsetOutput::Into(target) => {
                let geom = self.layout.step_geometry(index)?;
                let range = self
                    .region
                    .subchunk_range(self.shard_index.as_slice(), geom.shard_index_idx)?;
                self.compute_into(target, index, &geom, range, reads, ctx)
            }
            SubsetOutput::Value => {
                let geom = self.layout.geometry(index)?;
                let range = self
                    .region
                    .subchunk_range(self.shard_index.as_slice(), geom.step.shard_index_idx)?;
                self.compute_value(&geom, range, reads, ctx)
            }
        }
    }
}

/// The index of a shard decoded whole from memory.
enum WholeShardIndex {
    /// An already decoded index.
    Decoded(ShardIndexSource),
    /// An index to decode from the shard.
    Encoded(ShardIndexLayout),
}

/// Indexed tasks decoding each subchunk group of a generic indexer as a [`TaskValue::Array`].
///
/// Empty subchunks emit [`ChildStep::Skip`] so the join step can scatter fill values directly
/// (for [`TaskTarget::Into`]) or materialize fill values without extra work.
struct ShardingIndexerTasks<'a> {
    codec: Arc<ShardingCodecBound>,
    source: ByteSource<'a>,
    shard_index: ShardIndexSource,
    region: ShardDataRegion,
    groups: Vec<(usize, Arc<SubchunkIndices>)>,
    inner_concurrency: RecommendedConcurrency,
    options: CodecOptions,
}

impl<'a> IndexedTasks<'a> for ShardingIndexerTasks<'a> {
    fn len(&self) -> usize {
        self.groups.len()
    }

    fn child_concurrency(&self) -> RecommendedConcurrency {
        self.inner_concurrency.clone()
    }

    fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError> {
        let Some(&(shard_index_idx, ref group)) = self.groups.get(index) else {
            return Err(CodecError::Other(format!(
                "indexer group index {index} out of bounds for length {}",
                self.groups.len()
            )));
        };
        let Some(range) = self
            .region
            .subchunk_range(self.shard_index.as_slice(), shard_index_idx)?
        else {
            return Ok(ChildStep::Skip);
        };
        validate_subchunk_encoded_size(
            &self.codec.inner_codecs,
            &group.subchunk_shape,
            range.end - range.start,
        )?;
        Ok(ChildStep::Compute)
    }

    fn compute(
        &self,
        index: usize,
        _reads: Reads<'a>,
        _ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let Some(&(shard_index_idx, ref group)) = self.groups.get(index) else {
            return Err(CodecError::Other(format!(
                "indexer group index {index} out of bounds for length {}",
                self.groups.len()
            )));
        };
        let Some(range) = self
            .region
            .subchunk_range(self.shard_index.as_slice(), shard_index_idx)?
        else {
            return Ok(Outcome::done());
        };
        let sub_src = subchunk_source(&self.source, &range)?;
        let task = self.codec.inner_codecs.clone().plan_decode(
            sub_src,
            &group.subchunk_shape,
            DecodeRequest {
                indexer: PlanIndexer::Shared(Arc::clone(group) as Arc<dyn crate::array::Indexer>),
                target: TaskTarget::Value,
            },
            &self.options,
        )?;
        Ok(task.into_outcome())
    }
}

/// Reusable prepared decoder for a shard with a decoded index (or known-missing shard).
#[derive(Debug)]
pub(super) struct ShardDecoder {
    pub(super) codec: Arc<ShardingCodecBound>,
    pub(super) source: ByteSource<'static>,
    pub(super) shape: SmallVec<[NonZeroU64; 4]>,
    pub(super) subchunk_grid: RegularBoundedChunkGrid,
    pub(super) index_encoded_size: u64,
    pub(super) shard_index: Option<Vec<u64>>,
}

impl PreparedDecoder for ShardDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        validate_decode_request(&request, &self.shape)?;
        if self.shard_index.is_none() {
            return Ok(Task::ready(place_fill_value(
                self.codec.data_type(),
                &self.codec.fill_value,
                request,
            )?));
        }
        let codec = self.codec.clone();
        let source = self.source.clone();
        let index_encoded_size = self.index_encoded_size;

        // Whole multi-subchunk request over an external source: read the whole shard in one I/O
        // and decode all subchunks in parallel from memory.
        if source.is_external()
            && request.indexer.is_whole(&self.shape)
            && !has_single_subchunk(&self.shape, &codec.subchunk_shape)
        {
            return Ok(codec.plan_whole_shard(
                source,
                self.shape.clone(),
                index_encoded_size,
                WholeShardIndex::Decoded(ShardIndexSource::Prepared(self)),
                request,
                *options,
            ));
        }

        codec.plan_subchunks(
            source,
            &self.shape,
            ShardIndexSource::Prepared(Arc::clone(&self)),
            index_encoded_size,
            &self.subchunk_grid,
            request,
            options,
        )
    }

    fn exists(&self) -> Option<bool> {
        Some(self.shard_index.is_some())
    }

    fn size_held(&self) -> usize {
        self.shard_index.as_ref().map_or(0, |index| {
            self.source.size_held() + index.len() * size_of::<u64>()
        })
    }

    fn needs_external_io(&self) -> bool {
        self.shard_index.is_some() && self.source.is_external()
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        nested_local_subchunk_grids(
            Arc::new(self.subchunk_grid.clone()),
            &self.codec.inner_codecs,
        )
    }
}

/// Borrowed context shared across shard subchunk decode planning helpers.
struct ShardDecodePlanContext<'a, 'b> {
    source: ByteSource<'a>,
    shard_index: ShardIndexSource,
    region: ShardDataRegion,
    subchunk_grid: &'b RegularBoundedChunkGrid,
    options: &'b CodecOptions,
}

impl ShardingCodecBound {
    /// Prepare a reusable [`PreparedDecoder`] for a shard of `shape` over `source`.
    pub(super) fn prepare_decode_shard(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        self.inner_codecs
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)?;
        let index_layout = self.index_layout(shape)?;
        let index_encoded_size = index_layout.encoded_size;
        let shape: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;
        let index_source = source.clone();
        let task = Task::read(
            index_source,
            [index_layout.byte_range],
            move |reads, ctx| {
                let shard_index = self
                    .decode_index_from_reads(&index_layout, reads, &options, ctx.resources())?
                    .map(|(entries, _)| entries);
                let subchunk_grid = subchunk_grid(&shape, &self.subchunk_shape)?;
                Ok(Outcome::Value(TaskValue::Prepared(Arc::new(
                    ShardDecoder {
                        codec: self,
                        source,
                        shape,
                        subchunk_grid,
                        index_encoded_size,
                        shard_index,
                    },
                ))))
            },
        );
        Ok(PrepareDecode::Plan(task))
    }

    /// Plan a one-shot partial decode of `request` from the shard `source`.
    pub(super) fn plan_decode_shard<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        self.inner_codecs
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)?;
        validate_decode_request(&request, shape)?;
        let index_layout = self.index_layout(shape)?;
        let index_encoded_size = index_layout.encoded_size;
        let shape_owned: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;

        // Whole-shard request: read the entire shard in one I/O (or slice directly if already in memory).
        if request.indexer.is_whole(shape) {
            return Ok(self.plan_whole_shard(
                source,
                shape_owned,
                index_encoded_size,
                WholeShardIndex::Encoded(index_layout),
                request,
                options,
            ));
        }

        let index_source = source.clone();
        Ok(Task::read(
            index_source,
            [index_layout.byte_range],
            move |reads, ctx| {
                let Some((shard_index, _)) =
                    self.decode_index_from_reads(&index_layout, reads, &options, ctx.resources())?
                else {
                    return place_fill_value(self.data_type(), &self.fill_value, request);
                };
                let subchunk_grid = subchunk_grid(&shape_owned, &self.subchunk_shape)?;
                Ok(self
                    .plan_subchunks(
                        source,
                        &shape_owned,
                        ShardIndexSource::Owned(shard_index),
                        index_encoded_size,
                        &subchunk_grid,
                        request,
                        &options,
                    )?
                    .into_outcome())
            },
        ))
    }

    /// Read the whole shard `source` in one I/O, then decode its subchunks from memory.
    fn plan_whole_shard<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: SmallVec<[NonZeroU64; 4]>,
        index_encoded_size: u64,
        index: WholeShardIndex,
        request: DecodeRequest<'a>,
        options: CodecOptions,
    ) -> Task<'a> {
        Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, ctx| {
                let Some(shard) = reads.into_single()? else {
                    return place_fill_value(self.data_type(), &self.fill_value, request);
                };
                let shard_index = match index {
                    WholeShardIndex::Decoded(shard_index) => shard_index,
                    WholeShardIndex::Encoded(layout) => ShardIndexSource::Owned(
                        self.decode_index(&shard, &layout, &options, ctx.resources())?
                            .into_entries(),
                    ),
                };
                let subchunk_grid = subchunk_grid(&shape, &self.subchunk_shape)?;
                Ok(self
                    .plan_subchunks(
                        ByteSource::memory(shard),
                        &shape,
                        shard_index,
                        index_encoded_size,
                        &subchunk_grid,
                        request,
                        &options,
                    )?
                    .into_outcome())
            },
        )
    }

    /// Plan decoding of a single subchunk (handling missing subchunks via fill value).
    fn plan_single_subchunk<'a>(
        &self,
        ctx: &ShardDecodePlanContext<'a, '_>,
        shard_index_idx: usize,
        subchunk_shape: &[NonZeroU64],
        sub_req: DecodeRequest<'a>,
    ) -> Result<Task<'a>, CodecError> {
        let Some(range) = ctx
            .region
            .subchunk_range(ctx.shard_index.as_slice(), shard_index_idx)?
        else {
            return Ok(Task::ready(place_fill_value(
                self.data_type(),
                &self.fill_value,
                sub_req,
            )?));
        };
        validate_subchunk_encoded_size(
            &self.inner_codecs,
            subchunk_shape,
            range.end - range.start,
        )?;
        let sub_src = subchunk_source(&ctx.source, &range)?;
        self.inner_codecs
            .clone()
            .plan_decode(sub_src, subchunk_shape, sub_req, ctx.options)
    }

    /// Single-subchunk subset fast path: returns the subchunk's [`Task`] directly without
    /// allocating `Arc<dyn IndexedTasks>` or `SubdividedTarget`.
    fn plan_single_subchunk_subset<'a>(
        &self,
        ctx: &ShardDecodePlanContext<'a, '_>,
        subchunk: &[u64],
        subset: &dyn ArraySubsetTraits,
        mut target: TaskTarget<'a>,
    ) -> Result<Task<'a>, CodecError> {
        let shard_index_idx = ravel_indices(subchunk, ctx.subchunk_grid.grid_shape())
            .and_then(|idx| usize::try_from(idx).ok())
            .ok_or_else(shard_index_out_of_bounds)?;
        let subchunk_subset = ctx
            .subchunk_grid
            .subset(subchunk)?
            .ok_or_else(|| CodecError::Other("subchunk out of bounds of shard grid".to_string()))?;
        let subchunk_shape = subchunk_subset
            .chunk_shape()
            .ok_or_else(|| CodecError::Other("empty subchunk in shard grid".to_string()))?;
        let relative = subset.relative_to(subchunk_subset.start())?;

        // If target has a different shape with the same element count, reshape it to the subset
        // shape in place when possible so inner codecs can decode directly into it.
        if let Some(target_shape) = target.shape() {
            let subset_shape = subset.shape();
            if target_shape != subset_shape.as_ref() {
                let _ = target.reshape_in_place(&subset_shape);
            }
        }

        let sub_req = DecodeRequest {
            indexer: PlanIndexer::Subset(relative),
            target,
        };
        self.plan_single_subchunk(ctx, shard_index_idx, &subchunk_shape, sub_req)
    }

    /// Plan the subchunk decodes for a validated `request` once `shard_index` is available.
    #[expect(clippy::too_many_arguments)]
    fn plan_subchunks<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        shard_index: ShardIndexSource,
        index_encoded_size: u64,
        subchunk_grid: &RegularBoundedChunkGrid,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let region =
            ShardDataRegion::new(index_encoded_size, self.index_location, source.known_len())?;
        if request.indexer.as_indexer().is_empty() {
            return Ok(Task::ready(place_fill_value(
                self.data_type(),
                &self.fill_value,
                request,
            )?));
        }

        let ctx = ShardDecodePlanContext {
            source,
            shard_index,
            region,
            subchunk_grid,
            options,
        };
        let outcome = if let Some(subset) = request.indexer.as_indexer().as_array_subset() {
            if let Some(subchunk) = single_subchunk_for_subset(&self.subchunk_shape, subset) {
                return self.plan_single_subchunk_subset(&ctx, &subchunk, subset, request.target);
            }
            self.plan_subchunks_subset(ctx, shape, subset, request.target)
        } else {
            self.plan_subchunks_indexer(ctx, request)
        }?;
        Ok(Task::ready(outcome))
    }

    /// Plan multi-subchunk decoding for a non-empty array subset across all placement paths.
    fn plan_subchunks_subset<'a>(
        self: Arc<Self>,
        ctx: ShardDecodePlanContext<'a, '_>,
        shape: &[NonZeroU64],
        subset: &dyn ArraySubsetTraits,
        target: TaskTarget<'a>,
    ) -> Result<Outcome<'a>, CodecError> {
        let layout = SubsetPlanLayout::new(shape, &self.subchunk_shape, ctx.subchunk_grid, subset)?;
        let (output, join) = self.subset_output(&layout, &subset.shape(), target)?;
        let indexed = Arc::new(ShardingSubsetTasks {
            inner_concurrency: self
                .inner_codecs
                .recommended_concurrency(&self.subchunk_shape)?,
            direct_whole: self.inner_codecs.as_subchunking().is_none()
                && self.inner_codecs.can_decode_whole_directly(ctx.options),
            codec: self,
            source: ctx.source,
            shard_index: ctx.shard_index,
            region: ctx.region,
            layout,
            output,
            options: *ctx.options,
        });
        Ok(Outcome::Fork {
            children: Children::Indexed(indexed),
            join,
        })
    }

    /// Choose where the subchunk tasks of a subset decode place their output, and the join that
    /// moves it into `target`.
    fn subset_output<'a>(
        self: &Arc<Self>,
        layout: &SubsetPlanLayout,
        subset_shape: &[u64],
        mut target: TaskTarget<'a>,
    ) -> Result<(SubsetOutput<'a>, Option<Join<'a>>), CodecError> {
        let data_type = self.data_type();
        if optional_innermost(data_type).is_fixed() {
            if let TaskTarget::Into(_) | TaskTarget::Owned(_) = target
                && (target.shape() == Some(subset_shape) || target.reshape_in_place(subset_shape))
            {
                let slot_layout = layout.clone();
                // SAFETY: subchunks in `subchunk_grid` partition the shard into pairwise
                // disjoint subsets, so their overlaps with `subset` are pairwise disjoint.
                let subdivided = unsafe {
                    target.into_subdivided(layout.num_subchunks, move |i| {
                        slot_layout.output_subset(i)
                    })
                }
                .ok_or_else(|| {
                    CodecError::Other(
                        "expected fixed target when subdividing shard output".to_string(),
                    )
                })?;
                return Ok((SubsetOutput::Into(subdivided), None));
            }
            // Decode into a preallocated owned buffer of `subset_shape`, then place it into the
            // caller's target (or return it) in the join step.
            let slot_layout = layout.clone();
            // SAFETY: subchunk overlaps with `subset` are pairwise disjoint.
            if let Some((owned, subdivided)) = unsafe {
                SubdividedTarget::new_owned(
                    data_type,
                    subset_shape,
                    layout.num_subchunks,
                    move |i| slot_layout.output_subset(i),
                )
            }? {
                let join = Join::then(move |_ctx| {
                    // Fails if a child still holds its slot. Regions of children that did not run
                    // are zero (or null for optional data types).
                    let bytes = owned.into_array_bytes()?;
                    place_decoded(bytes, target)
                });
                return Ok((SubsetOutput::Into(subdivided), Some(join)));
            }
        }
        self.subset_output_merged(layout, subset_shape, target)
    }

    /// Decode each subchunk overlap as a value and merge them via `merge_chunks` in the join step.
    fn subset_output_merged<'a>(
        self: &Arc<Self>,
        layout: &SubsetPlanLayout,
        subset_shape: &[u64],
        target: TaskTarget<'a>,
    ) -> Result<(SubsetOutput<'a>, Option<Join<'a>>), CodecError> {
        let join_layout = layout.clone();
        let subset_shape = subset_shape.to_vec();
        let codec = Arc::clone(self);
        let join = Join::collect(move |values, _ctx| {
            let mut chunks = Vec::with_capacity(values.len());
            for (i, value) in values.into_iter().enumerate() {
                let TaskValue::Array(bytes) = value else {
                    return Err(CodecError::Other(
                        "expected decoded subchunk array bytes".to_string(),
                    ));
                };
                let overlap = join_layout.output_subset(i).ok_or_else(|| {
                    CodecError::Other(format!(
                        "subchunk child index {i} out of bounds for length {}",
                        join_layout.num_subchunks
                    ))
                })?;
                chunks.push((bytes, overlap));
            }
            let merged = merge_chunks(chunks, &subset_shape, codec.data_type())?;
            place_decoded(merged, target)
        });
        Ok((SubsetOutput::Value, Some(join)))
    }

    /// Plan decoding of a generic (non-subset) indexer grouped by subchunk.
    fn plan_subchunks_indexer<'a>(
        self: Arc<Self>,
        ctx: ShardDecodePlanContext<'a, '_>,
        request: DecodeRequest<'a>,
    ) -> Result<Outcome<'a>, CodecError> {
        // Reject a mismatched target before decoding any subchunk
        if let Some(target) = request.target.as_target() {
            target.check_data_type(self.data_type())?;
        }
        let indexer = request.indexer.as_indexer();
        let num_elements = usize::try_from(indexer.len())
            .map_err(|_| CodecError::Other("indexer element count overflows usize".to_string()))?;
        let groups_map =
            group_indices_by_subchunk(ctx.subchunk_grid, &self.subchunk_shape, indexer)?;
        if groups_map.is_empty() {
            return place_fill_value(self.data_type(), &self.fill_value, request);
        }

        // Single-subchunk fast path for generic indexers: positions are `0..len` in order, so
        // plan that subchunk directly without `IndexedTasks` or merging.
        if groups_map.len() == 1 {
            let Some((subchunk_index, group)) = groups_map.into_iter().next() else {
                return place_fill_value(self.data_type(), &self.fill_value, request);
            };
            let shard_index_idx =
                usize::try_from(subchunk_index).map_err(|_| shard_index_out_of_bounds())?;
            let sub_shape = group.subchunk_shape.clone();
            let sub_req = DecodeRequest {
                indexer: PlanIndexer::Shared(Arc::new(group)),
                target: request.target,
            };
            return Ok(self
                .plan_single_subchunk(&ctx, shard_index_idx, &sub_shape, sub_req)?
                .into_outcome());
        }

        let groups: Vec<(usize, Arc<SubchunkIndices>)> = groups_map
            .into_iter()
            .map(|(subchunk_index, group)| {
                let idx =
                    usize::try_from(subchunk_index).map_err(|_| shard_index_out_of_bounds())?;
                Ok((idx, Arc::new(group)))
            })
            .collect::<Result<_, CodecError>>()?;
        let inner_concurrency = self
            .inner_codecs
            .recommended_concurrency(&self.subchunk_shape)?;
        let join_groups: Vec<Arc<SubchunkIndices>> =
            groups.iter().map(|(_, g)| Arc::clone(g)).collect();
        let codec_for_join = Arc::clone(&self);
        let indexed = Arc::new(ShardingIndexerTasks {
            codec: self,
            source: ctx.source,
            shard_index: ctx.shard_index,
            region: ctx.region,
            groups,
            inner_concurrency,
            options: *ctx.options,
        });
        let fixed = optional_innermost(codec_for_join.data_type()).is_fixed();

        match request.target {
            mut target @ (TaskTarget::Into(_) | TaskTarget::Owned(_)) if fixed => {
                Ok(Outcome::Fork {
                    children: Children::Indexed(indexed),
                    join: Some(Join::collect(move |values, _ctx| {
                        let data_type = codec_for_join.data_type();
                        let fill_value = &codec_for_join.fill_value;
                        target
                            .with_target_mut(|target| -> Result<(), CodecError> {
                                for (value, group) in values.into_iter().zip(&join_groups) {
                                    match value {
                                        TaskValue::None => {
                                            copy_fill_value_into_elements(
                                                data_type,
                                                fill_value,
                                                &group.positions,
                                                target,
                                            )?;
                                        }
                                        TaskValue::Array(bytes) => {
                                            decode_into_array_bytes_target_elements(
                                                data_type,
                                                &bytes,
                                                &group.positions,
                                                target,
                                            )?;
                                        }
                                        TaskValue::Payload(_)
                                        | TaskValue::Prepared(_)
                                        | TaskValue::EncodeState(_)
                                        | _ => {
                                            return Err(CodecError::Other(
                                                "expected decoded subchunk array bytes".to_string(),
                                            ));
                                        }
                                    }
                                }
                                Ok(())
                            })
                            .transpose()?;
                        Ok(Outcome::done())
                    })),
                })
            }
            target @ (TaskTarget::Into(_) | TaskTarget::Owned(_) | TaskTarget::Value) => {
                Ok(Outcome::Fork {
                    children: Children::Indexed(indexed),
                    join: Some(Join::collect(move |values, _ctx| {
                        let data_type = codec_for_join.data_type();
                        let fill_value = &codec_for_join.fill_value;
                        let mut merged_groups = Vec::with_capacity(values.len());
                        for (value, group) in values.into_iter().zip(join_groups) {
                            let bytes = match value {
                                TaskValue::None => {
                                    ArrayBytes::new_fill_value(data_type, group.len(), fill_value)?
                                }
                                TaskValue::Array(bytes) => bytes.into_owned(),
                                TaskValue::Payload(_)
                                | TaskValue::Prepared(_)
                                | TaskValue::EncodeState(_)
                                | _ => {
                                    return Err(CodecError::Other(
                                        "expected decoded subchunk array bytes".to_string(),
                                    ));
                                }
                            };
                            // Driver dropped `children` before `join`, so `Arc::try_unwrap` avoids cloning.
                            let positions = Arc::try_unwrap(group)
                                .map_or_else(|arc| arc.positions.clone(), |g| g.positions);
                            merged_groups.push((bytes, positions));
                        }
                        let merged =
                            merge_indexer_subchunks(merged_groups, num_elements, data_type)?;
                        place_decoded(merged, target)
                    })),
                })
            }
        }
    }
}
