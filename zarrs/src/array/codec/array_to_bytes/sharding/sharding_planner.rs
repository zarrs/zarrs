//! Planned partial decoding for the `sharding_indexed` codec.

use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;

use smallvec::SmallVec;
use zarrs_chunk_grid::{ChunkGridTraits, Indexer};
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DecodeRequest, IndexedTasks, Join, Outcome,
    PlanIndexer, PrepareDecode, PreparedDecoder, ReadIntent, Reads, StepHint, SubchunkLocation,
    SubdividedTarget, Task, TaskTarget, TaskValue, decode_whole, place_decoded, place_fill_value,
    whole_chunk_hint,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
    CodecError, CodecOptions, CowBytes, InvalidNumberOfElementsError, RecommendedConcurrency,
    SourceStep, copy_fill_value_into, copy_fill_value_into_elements,
    decode_into_array_bytes_target_elements, validate_chunk_element_indices,
};
use zarrs_storage::byte_range::ByteRange;

use super::{
    ShardingCodecBound, ShardingIndexLocation, SubchunkIndices, compute_index_encoded_size,
    decode_shard_index, group_indices_by_subchunk, merge_indexer_subchunks,
    nested_local_subchunk_grids, shard_index_out_of_bounds, subchunk_grid,
    validate_subchunk_encoded_size,
};
use crate::array::array_bytes_internal::{merge_chunks, optional_innermost};
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{
    ArrayIndices, ArraySubset, ArraySubsetTraits, ChunkGrid, ChunkShape, CodecChainBound,
    ravel_indices,
};

/// Returns `true` if any bytes-to-bytes codec in `chain` strips framing bytes on partial decode.
fn chain_has_strip(chain: &CodecChainBound) -> bool {
    chain
        .bytes_to_bytes_codecs()
        .iter()
        .any(|codec| matches!(codec.source_step(), SourceStep::Strip { .. }))
}

/// Returns `true` if whole-subchunk decodes through `chain` can be driven directly via `decode_into`
/// / `decode_whole` without altering partial-decode semantics.
fn can_decode_whole_subchunk_directly(chain: &CodecChainBound) -> bool {
    chain.as_subchunking().is_none() && !chain_has_strip(chain)
}

/// Bounds-checked lookup of `(offset, size)` for `subchunk_index` in `shard_index`.
pub(super) fn checked_subchunk_offset_size(
    shard_index: &[u64],
    subchunk_index: usize,
) -> Result<Option<(u64, u64)>, CodecError> {
    let base = subchunk_index
        .checked_mul(2)
        .ok_or_else(shard_index_out_of_bounds)?;
    let pair = shard_index
        .get(base..base.checked_add(2).ok_or_else(shard_index_out_of_bounds)?)
        .ok_or_else(shard_index_out_of_bounds)?;
    let offset = pair[0];
    let size = pair[1];
    if offset == u64::MAX && size == u64::MAX {
        Ok(None)
    } else {
        Ok(Some((offset, size)))
    }
}

/// Validate a subchunk's `(offset, size)` against the shard's index location and known length,
/// returning a narrowed [`ByteSource`] over that subchunk.
pub(super) fn subchunk_source<'a>(
    source: &ByteSource<'a>,
    index_encoded_size: u64,
    index_location: ShardingIndexLocation,
    offset: u64,
    size: u64,
) -> Result<ByteSource<'a>, CodecError> {
    let data_start = match index_location {
        ShardingIndexLocation::Start => index_encoded_size,
        ShardingIndexLocation::End => 0,
    };
    if offset < data_start {
        return Err(shard_index_out_of_bounds());
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(shard_index_out_of_bounds)?;
    if let Some(shard_len) = source.known_len() {
        let data_end = match index_location {
            ShardingIndexLocation::Start => shard_len,
            ShardingIndexLocation::End => shard_len
                .checked_sub(index_encoded_size)
                .ok_or_else(shard_index_out_of_bounds)?,
        };
        if end > data_end {
            return Err(shard_index_out_of_bounds());
        }
    }
    source
        .interval(offset, size)
        .map_err(|_| shard_index_out_of_bounds())
}

/// Zero-copy slice of an in-memory shard buffer for a validated subchunk `(offset, size)`.
pub(super) fn subchunk_memory_slice<'a>(
    shard: &CowBytes<'a>,
    index_encoded_size: u64,
    index_location: ShardingIndexLocation,
    offset: u64,
    size: u64,
) -> Result<CowBytes<'a>, CodecError> {
    let data_start = match index_location {
        ShardingIndexLocation::Start => index_encoded_size,
        ShardingIndexLocation::End => 0,
    };
    if offset < data_start {
        return Err(shard_index_out_of_bounds());
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(shard_index_out_of_bounds)?;
    let shard_len = shard.len() as u64;
    let data_end = match index_location {
        ShardingIndexLocation::Start => shard_len,
        ShardingIndexLocation::End => shard_len
            .checked_sub(index_encoded_size)
            .ok_or_else(shard_index_out_of_bounds)?,
    };
    if end > data_end {
        return Err(shard_index_out_of_bounds());
    }
    let start = usize::try_from(offset).map_err(|_| shard_index_out_of_bounds())?;
    let end = usize::try_from(end).map_err(|_| shard_index_out_of_bounds())?;
    Ok(match shard {
        CowBytes::Borrowed(b) => CowBytes::Borrowed(&b[start..end]),
        CowBytes::Shared(b) => CowBytes::Shared(b.slice(start..end)),
    })
}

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

/// Per-child geometry derived in O(ndim) from [`SubsetPlanLayout`].
struct ChildSubchunkGeometry {
    shard_index_idx: usize,
    subchunk_shape: SmallVec<[NonZeroU64; 4]>,
    subchunk_rel_ranges: SmallVec<[Range<u64>; 4]>,
    output_rel_ranges: SmallVec<[Range<u64>; 4]>,
    whole: bool,
}

impl ChildSubchunkGeometry {
    fn subchunk_overlap(&self) -> ArraySubset {
        ArraySubset::from(self.subchunk_rel_ranges.iter().cloned())
    }

    fn output_overlap(&self) -> ArraySubset {
        ArraySubset::from(self.output_rel_ranges.iter().cloned())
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

    /// Compute the output-relative [`ArraySubset`] for child `index` (used to build a
    /// [`SubdividedTarget`] from an `ExactSizeIterator` without intermediate vectors).
    fn output_subset(&self, index: usize) -> Option<ArraySubset> {
        let ndim = self.shard_shape.len();
        let mut ranges: SmallVec<[Range<u64>; 4]> = SmallVec::from_elem(0..0, ndim);
        let mut rem = index as u64;
        for d in (0..ndim).rev() {
            let extent = self.subchunks_shape[d];
            let rel = rem % extent;
            rem /= extent;
            let coord = self.subchunks_start[d] + rel;
            let sc_len = self.subchunk_shape[d];
            let sub_start = coord * sc_len;
            let sub_end = (coord + 1).saturating_mul(sc_len).min(self.shard_shape[d]);
            let ov_start = sub_start.max(self.subset_start[d]);
            let ov_end = sub_end.min(self.subset_end[d]);
            ranges[d] = (ov_start - self.subset_start[d])..(ov_end - self.subset_start[d]);
        }
        Some(ArraySubset::from(ranges.into_iter()))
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
        let mut output_rel_ranges = SmallVec::from_elem(0..0, ndim);
        let mut whole = true;
        let mut rem = index as u64;
        let mut shard_index_u64 = 0u64;
        let mut grid_stride = 1u64;
        for d in (0..ndim).rev() {
            let extent = self.subchunks_shape[d];
            let rel = rem % extent;
            rem /= extent;
            let coord = self.subchunks_start[d] + rel;
            shard_index_u64 = coord
                .checked_mul(grid_stride)
                .and_then(|v| shard_index_u64.checked_add(v))
                .ok_or_else(shard_index_out_of_bounds)?;
            grid_stride = grid_stride
                .checked_mul(self.grid_shape[d])
                .ok_or_else(shard_index_out_of_bounds)?;

            let sc_len = self.subchunk_shape[d];
            let sub_start = coord
                .checked_mul(sc_len)
                .ok_or_else(shard_index_out_of_bounds)?;
            let sub_end = (coord + 1).saturating_mul(sc_len).min(self.shard_shape[d]);
            let sub_len = sub_end
                .checked_sub(sub_start)
                .and_then(NonZeroU64::new)
                .ok_or_else(|| CodecError::Other("empty subchunk in shard grid".to_string()))?;
            let ov_start = sub_start.max(self.subset_start[d]);
            let ov_end = sub_end.min(self.subset_end[d]);
            if ov_start != sub_start || ov_end != sub_end {
                whole = false;
            }
            subchunk_shape[d] = sub_len;
            subchunk_rel_ranges[d] = (ov_start - sub_start)..(ov_end - sub_start);
            output_rel_ranges[d] =
                (ov_start - self.subset_start[d])..(ov_end - self.subset_start[d]);
        }
        let shard_index_idx =
            usize::try_from(shard_index_u64).map_err(|_| shard_index_out_of_bounds())?;
        Ok(ChildSubchunkGeometry {
            shard_index_idx,
            subchunk_shape,
            subchunk_rel_ranges,
            output_rel_ranges,
            whole,
        })
    }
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
enum ShardIndex {
    Owned(Vec<u64>),
    Prepared(Arc<ShardDecoder>),
}

impl ShardIndex {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Owned(index) => index,
            Self::Prepared(decoder) => decoder.shard_index.as_deref().unwrap_or(&[]),
        }
    }
}

/// Indexed tasks decoding each intersecting subchunk of a subset directly into a [`SubdividedTarget`].
struct ShardingSubsetIntoTasks<'a, 't> {
    codec: Arc<ShardingCodecBound>,
    source: ByteSource<'a>,
    shard_index: ShardIndex,
    index_encoded_size: u64,
    layout: SubsetPlanLayout,
    target: SubdividedTarget<'t>,
    inner_concurrency: RecommendedConcurrency,
    direct_whole: bool,
    options: CodecOptions,
}

impl<'a, 't: 'a> IndexedTasks<'a> for ShardingSubsetIntoTasks<'a, 't> {
    fn len(&self) -> usize {
        self.layout.num_subchunks
    }

    fn child_concurrency(&self) -> RecommendedConcurrency {
        self.inner_concurrency.clone()
    }

    fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError> {
        let geom = self.layout.geometry(index)?;
        let Some((offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), geom.shard_index_idx)?
        else {
            let elem_bytes = self.codec.fill_value.size().max(1) as u64;
            return Ok(ChildStep::Compute {
                hint: StepHint {
                    compute_bytes: geom
                        .overlap_num_elements()
                        .saturating_mul(elem_bytes)
                        .max(1),
                },
            });
        };
        validate_subchunk_encoded_size(&self.codec.inner_codecs, &geom.subchunk_shape, size)?;
        if geom.whole && self.direct_whole {
            if self.source.as_memory().is_some() {
                // Validate bounds eagerly; decode directly from the in-memory shard in `compute`.
                let _ = subchunk_source(
                    &self.source,
                    self.index_encoded_size,
                    self.codec.index_location,
                    offset,
                    size,
                )?;
                return Ok(ChildStep::Compute {
                    hint: whole_chunk_hint(&*self.codec.inner_codecs, &geom.subchunk_shape),
                });
            }
            let sub_src = subchunk_source(
                &self.source,
                self.index_encoded_size,
                self.codec.index_location,
                offset,
                size,
            )?;
            return Ok(ChildStep::Read {
                source: sub_src,
                intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
                hint: whole_chunk_hint(&*self.codec.inner_codecs, &geom.subchunk_shape),
            });
        }
        Ok(ChildStep::Compute {
            hint: StepHint::default(),
        })
    }

    fn compute(
        &self,
        index: usize,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let geom = self.layout.geometry(index)?;
        let Some((offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), geom.shard_index_idx)?
        else {
            let mut slot: ArrayBytesTarget<'a> = self.target.take(index)?;
            copy_fill_value_into(self.codec.data_type(), &self.codec.fill_value, &mut slot)?;
            return Ok(Outcome::done());
        };
        if geom.whole && self.direct_whole {
            let mut slot: ArrayBytesTarget<'a> = self.target.take(index)?;
            let encoded = if let Some(mem) = self.source.as_memory() {
                Some(subchunk_memory_slice(
                    mem,
                    self.index_encoded_size,
                    self.codec.index_location,
                    offset,
                    size,
                )?)
            } else {
                match reads {
                    Reads::Missing => None,
                    Reads::Present { mut slices, .. } => Some(slices.pop().ok_or_else(|| {
                        CodecError::Other(
                            "driver supplied empty reads for sharding subchunk".to_string(),
                        )
                    })?),
                }
            };
            if let Some(encoded) = encoded {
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
            return Ok(Outcome::done());
        }
        // Preserve owned-target keepalive across `Outcome::Next` hops so child tasks remain sound
        // if this parent task is dropped before the child completes (e.g. async cancellation).
        let slot = self.target.take_target(index)?;
        let sub_src = subchunk_source(
            &self.source,
            self.index_encoded_size,
            self.codec.index_location,
            offset,
            size,
        )?;
        let task = self.codec.inner_codecs.clone().plan_decode(
            sub_src,
            &geom.subchunk_shape,
            DecodeRequest {
                indexer: PlanIndexer::Subset(geom.subchunk_overlap()),
                target: slot,
            },
            &self.options,
        )?;
        Ok(task.into_outcome())
    }
}

/// Indexed tasks decoding each intersecting subchunk of a subset as a [`TaskValue::Array`] for
/// merging (used for variable-length and optional variable-length data types).
struct ShardingSubsetValueTasks<'a> {
    codec: Arc<ShardingCodecBound>,
    source: ByteSource<'a>,
    shard_index: ShardIndex,
    index_encoded_size: u64,
    layout: SubsetPlanLayout,
    inner_concurrency: RecommendedConcurrency,
    direct_whole: bool,
    options: CodecOptions,
}

impl<'a> IndexedTasks<'a> for ShardingSubsetValueTasks<'a> {
    fn len(&self) -> usize {
        self.layout.num_subchunks
    }

    fn child_concurrency(&self) -> RecommendedConcurrency {
        self.inner_concurrency.clone()
    }

    fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError> {
        let geom = self.layout.geometry(index)?;
        let Some((offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), geom.shard_index_idx)?
        else {
            let elem_bytes = self.codec.fill_value.size().max(1) as u64;
            return Ok(ChildStep::Compute {
                hint: StepHint {
                    compute_bytes: geom
                        .overlap_num_elements()
                        .saturating_mul(elem_bytes)
                        .max(1),
                },
            });
        };
        validate_subchunk_encoded_size(&self.codec.inner_codecs, &geom.subchunk_shape, size)?;
        if geom.whole && self.direct_whole {
            if self.source.as_memory().is_some() {
                let _ = subchunk_source(
                    &self.source,
                    self.index_encoded_size,
                    self.codec.index_location,
                    offset,
                    size,
                )?;
                return Ok(ChildStep::Compute {
                    hint: whole_chunk_hint(&*self.codec.inner_codecs, &geom.subchunk_shape),
                });
            }
            let sub_src = subchunk_source(
                &self.source,
                self.index_encoded_size,
                self.codec.index_location,
                offset,
                size,
            )?;
            return Ok(ChildStep::Read {
                source: sub_src,
                intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
                hint: whole_chunk_hint(&*self.codec.inner_codecs, &geom.subchunk_shape),
            });
        }
        Ok(ChildStep::Compute {
            hint: StepHint::default(),
        })
    }

    fn compute(
        &self,
        index: usize,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let geom = self.layout.geometry(index)?;
        let Some((offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), geom.shard_index_idx)?
        else {
            let fill = ArrayBytes::new_fill_value(
                self.codec.data_type(),
                geom.overlap_num_elements(),
                &self.codec.fill_value,
            )?;
            return Ok(Outcome::Value(TaskValue::Array(fill)));
        };
        if geom.whole && self.direct_whole {
            let encoded = if let Some(mem) = self.source.as_memory() {
                Some(BytesDecodeInput::Bytes(subchunk_memory_slice(
                    mem,
                    self.index_encoded_size,
                    self.codec.index_location,
                    offset,
                    size,
                )?))
            } else {
                match reads {
                    Reads::Missing => None,
                    Reads::Present { mut slices, .. } => {
                        let bytes = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "driver supplied empty reads for sharding subchunk".to_string(),
                            )
                        })?;
                        Some(BytesDecodeInput::Bytes(bytes))
                    }
                }
            };
            return decode_whole(
                &*self.codec.inner_codecs,
                encoded,
                &geom.subchunk_shape,
                DecodeRequest {
                    indexer: PlanIndexer::Subset(geom.subchunk_overlap()),
                    target: TaskTarget::Value,
                },
                &self.options,
                ctx.resources(),
            );
        }
        let sub_src = subchunk_source(
            &self.source,
            self.index_encoded_size,
            self.codec.index_location,
            offset,
            size,
        )?;
        let task = self.codec.inner_codecs.clone().plan_decode(
            sub_src,
            &geom.subchunk_shape,
            DecodeRequest {
                indexer: PlanIndexer::Subset(geom.subchunk_overlap()),
                target: TaskTarget::Value,
            },
            &self.options,
        )?;
        Ok(task.into_outcome())
    }
}

/// Indexed tasks decoding each subchunk group of a generic indexer as a [`TaskValue::Array`].
///
/// Empty subchunks emit [`ChildStep::Skip`] so the join step can scatter fill values directly
/// (for [`TaskTarget::Into`]) or materialize fill values without extra work.
struct ShardingIndexerTasks<'a> {
    codec: Arc<ShardingCodecBound>,
    source: ByteSource<'a>,
    shard_index: ShardIndex,
    index_encoded_size: u64,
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
        let Some((_offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), shard_index_idx)?
        else {
            return Ok(ChildStep::Skip);
        };
        validate_subchunk_encoded_size(&self.codec.inner_codecs, &group.subchunk_shape, size)?;
        Ok(ChildStep::Compute {
            hint: StepHint::default(),
        })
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
        let Some((offset, size)) =
            checked_subchunk_offset_size(self.shard_index.as_slice(), shard_index_idx)?
        else {
            return Ok(Outcome::done());
        };
        let sub_src = subchunk_source(
            &self.source,
            self.index_encoded_size,
            self.codec.index_location,
            offset,
            size,
        )?;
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
        request.indexer.validate(&self.shape)?;
        let expected_elements = request.indexer.as_indexer().len();
        if let Some(target_num_elements) = request.target.num_elements()
            && target_num_elements != expected_elements
        {
            return Err(
                InvalidNumberOfElementsError::new(expected_elements, target_num_elements).into(),
            );
        }
        let Some(shard_index_slice) = self.shard_index.as_deref() else {
            return Ok(Task::ready(place_fill_value(
                self.codec.data_type(),
                &self.codec.fill_value,
                request,
            )?));
        };
        if expected_elements == 0 {
            return Ok(Task::ready(place_fill_value(
                self.codec.data_type(),
                &self.codec.fill_value,
                request,
            )?));
        }

        // Single-subchunk fast path: plan directly without `IndexedTasks` or `SubdividedTarget`.
        if let Some(subset) = request.indexer.as_indexer().as_array_subset()
            && let Some(subchunk) = single_subchunk_for_subset(&self.codec.subchunk_shape, subset)
        {
            return self.codec.plan_single_subchunk_subset(
                &self.source,
                shard_index_slice,
                self.index_encoded_size,
                &self.subchunk_grid,
                &subchunk,
                subset,
                request.target,
                options,
            );
        }

        // Whole-shard request over an external source: read the whole shard in one I/O and decode
        // all subchunks in parallel from memory.
        let options = *options;
        if self.source.is_external() && request.indexer.is_whole(&self.shape) {
            let hint = whole_chunk_hint(&*self.codec, &self.shape);
            return Ok(Task::read(
                self.source.clone(),
                [ByteRange::FromStart(0, None)],
                move |reads, _ctx| match reads {
                    Reads::Missing => {
                        place_fill_value(self.codec.data_type(), &self.codec.fill_value, request)
                    }
                    Reads::Present { mut slices, .. } => {
                        let shard = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "driver supplied empty reads for whole shard".to_string(),
                            )
                        })?;
                        let codec = self.codec.clone();
                        let shape = self.shape.clone();
                        let index_encoded_size = self.index_encoded_size;
                        let subchunk_grid = self.subchunk_grid.clone();
                        codec.plan_subchunks(
                            ByteSource::memory(shard),
                            &shape,
                            ShardIndex::Prepared(self),
                            index_encoded_size,
                            &subchunk_grid,
                            request,
                            &options,
                        )
                    }
                },
            )
            .with_hint(hint));
        }

        let codec = self.codec.clone();
        let source = self.source.clone();
        let shape = self.shape.clone();
        let index_encoded_size = self.index_encoded_size;
        let subchunk_grid = self.subchunk_grid.clone();
        let outcome = codec.plan_subchunks(
            source,
            &shape,
            ShardIndex::Prepared(self),
            index_encoded_size,
            &subchunk_grid,
            request,
            &options,
        )?;
        Ok(Task::ready(outcome))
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
            ChunkGrid::new(self.subchunk_grid.clone()),
            &self.codec.inner_codecs,
        )
    }
}

/// Compute the shard index shape `[chunks_per_shard..., 2]` on the stack for `<= 4D` arrays.
pub(super) fn sharding_index_shape_small(
    shard_shape: &[NonZeroU64],
    subchunk_shape: &[NonZeroU64],
) -> Result<SmallVec<[NonZeroU64; 5]>, CodecError> {
    if shard_shape.len() != subchunk_shape.len() {
        return Err(CodecError::Other(format!(
            "subchunk shape {subchunk_shape:?} dimensionality does not match shard shape {shard_shape:?}"
        )));
    }
    let mut index_shape = SmallVec::with_capacity(shard_shape.len() + 1);
    for (s, c) in shard_shape.iter().zip(subchunk_shape) {
        index_shape.push(s.div_ceil(*c));
    }
    index_shape.push(const { NonZeroU64::new(2).unwrap() });
    Ok(index_shape)
}

/// A level-0 subchunk of a shard containing a located element.
pub(super) struct ShardSubchunk {
    /// Linear index of the subchunk in the shard (C order).
    pub(super) index: usize,
    /// Shape of the subchunk (clipped to the shard shape).
    pub(super) shape: ChunkShape,
    /// Coordinates of the element relative to the subchunk.
    pub(super) element_indices: ArrayIndices,
}

impl ShardingCodecBound {
    /// Return whether this shard exposes subchunks at `level`.
    pub(super) fn has_subchunk_level(&self, level: usize) -> bool {
        level == 0
            || self
                .inner_codecs
                .as_subchunking()
                .is_some_and(|s| s.subchunk_codecs().len() >= level)
    }

    /// Locate the level-0 subchunk of a shard of `shape` containing `element_indices`.
    pub(super) fn subchunk_at(
        &self,
        shape: &[NonZeroU64],
        element_indices: &[u64],
    ) -> Result<ShardSubchunk, CodecError> {
        validate_chunk_element_indices(shape, element_indices)?;
        let grid = subchunk_grid(shape, &self.subchunk_shape)?;
        let out_of_bounds = || {
            CodecError::Other(format!(
                "element indices {element_indices:?} are out of bounds of a shard with shape {shape:?}"
            ))
        };
        let subchunk_indices = grid
            .chunk_indices(element_indices)?
            .ok_or_else(out_of_bounds)?;
        let subchunk_subset = grid.subset(&subchunk_indices)?.ok_or_else(out_of_bounds)?;
        let linear =
            ravel_indices(&subchunk_indices, grid.grid_shape()).ok_or_else(out_of_bounds)?;
        let index = usize::try_from(linear).map_err(|_| shard_index_out_of_bounds())?;
        let subchunk_shape = subchunk_subset.chunk_shape().ok_or_else(out_of_bounds)?;
        let relative_indices: ArrayIndices =
            std::iter::zip(element_indices, subchunk_subset.start())
                .map(|(&e, &s)| e - s)
                .collect();
        Ok(ShardSubchunk {
            index,
            shape: subchunk_shape,
            element_indices: relative_indices,
        })
    }

    /// Plan locating the encoded subchunk at `level` containing `element_indices` within a shard
    /// of `shape`.
    pub(super) fn plan_locate_subchunk_in_shard<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if !self.has_subchunk_level(level) {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        let subchunk = self.subchunk_at(shape, element_indices)?;
        let index_shape = sharding_index_shape_small(shape, &self.subchunk_shape)?;
        let index_encoded_size = compute_index_encoded_size(&self.index_codecs, &index_shape)?;
        let index_byte_range = match self.index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(index_encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(index_encoded_size),
        };
        let hint = StepHint {
            compute_bytes: index_encoded_size,
        };
        let options = *options;
        Ok(
            Task::read(source.clone(), [index_byte_range], move |reads, ctx| {
                let Reads::Present { mut slices, .. } = reads else {
                    return Ok(Outcome::Value(TaskValue::SubchunkLocation(None)));
                };
                let encoded_index = slices.pop().ok_or_else(|| {
                    CodecError::Other("driver supplied empty reads for shard index".to_string())
                })?;
                let shard_index = decode_shard_index(
                    &encoded_index,
                    &index_shape,
                    &self.index_codecs,
                    self.index_location,
                    &options,
                    ctx.resources(),
                )?;
                let Some((offset, size)) =
                    checked_subchunk_offset_size(&shard_index, subchunk.index)?
                else {
                    return Ok(Outcome::Value(TaskValue::SubchunkLocation(None)));
                };
                let sub_source = subchunk_source(
                    &source,
                    index_encoded_size,
                    self.index_location,
                    offset,
                    size,
                )?;
                if level == 0 {
                    Ok(Outcome::Value(TaskValue::SubchunkLocation(Some(Box::new(
                        SubchunkLocation {
                            source: sub_source,
                            shape: subchunk.shape,
                            element_indices: subchunk.element_indices,
                        },
                    )))))
                } else {
                    Ok(self
                        .inner_codecs
                        .clone()
                        .plan_locate_subchunk(
                            sub_source,
                            &subchunk.shape,
                            level - 1,
                            &subchunk.element_indices,
                            &options,
                        )?
                        .into_outcome())
                }
            })
            .with_hint(hint),
        )
    }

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
        let index_shape = sharding_index_shape_small(shape, &self.subchunk_shape)?;
        let index_encoded_size = compute_index_encoded_size(&self.index_codecs, &index_shape)?;
        let index_byte_range = match self.index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(index_encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(index_encoded_size),
        };
        let shape: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;
        let index_source = source.clone();
        let task = Task::read(index_source, [index_byte_range], move |reads, ctx| {
            let shard_index = match reads {
                Reads::Missing => None,
                Reads::Present { mut slices, .. } => {
                    let encoded_index = slices.pop().ok_or_else(|| {
                        CodecError::Other("driver supplied empty reads for shard index".to_string())
                    })?;
                    Some(decode_shard_index(
                        &encoded_index,
                        &index_shape,
                        &self.index_codecs,
                        self.index_location,
                        &options,
                        ctx.resources(),
                    )?)
                }
            };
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
        });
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
        request.indexer.validate(shape)?;
        let expected_elements = request.indexer.as_indexer().len();
        if let Some(target_num_elements) = request.target.num_elements()
            && target_num_elements != expected_elements
        {
            return Err(
                InvalidNumberOfElementsError::new(expected_elements, target_num_elements).into(),
            );
        }
        let index_shape = sharding_index_shape_small(shape, &self.subchunk_shape)?;
        let index_encoded_size = compute_index_encoded_size(&self.index_codecs, &index_shape)?;
        let index_byte_range = match self.index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(index_encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(index_encoded_size),
        };
        let shape_owned: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;

        // Whole-shard request: read the entire shard in one I/O (or slice directly if already in memory).
        if request.indexer.is_whole(shape) {
            let hint = whole_chunk_hint(&*self, shape);
            return Ok(Task::read(
                source,
                [ByteRange::FromStart(0, None)],
                move |reads, ctx| {
                    let Reads::Present { mut slices, .. } = reads else {
                        return place_fill_value(self.data_type(), &self.fill_value, request);
                    };
                    let shard = slices.pop().ok_or_else(|| {
                        CodecError::Other("driver supplied empty reads for whole shard".to_string())
                    })?;
                    let mem_source = ByteSource::memory(shard);
                    let Reads::Present { mut slices, .. } =
                        mem_source.read_inline(&[index_byte_range], false)?
                    else {
                        return Err(shard_index_out_of_bounds());
                    };
                    let encoded_index = slices.pop().ok_or_else(shard_index_out_of_bounds)?;
                    let shard_index = decode_shard_index(
                        &encoded_index,
                        &index_shape,
                        &self.index_codecs,
                        self.index_location,
                        &options,
                        ctx.resources(),
                    )?;
                    drop(encoded_index);
                    let subchunk_grid = subchunk_grid(&shape_owned, &self.subchunk_shape)?;
                    self.plan_subchunks(
                        mem_source,
                        &shape_owned,
                        ShardIndex::Owned(shard_index),
                        index_encoded_size,
                        &subchunk_grid,
                        request,
                        &options,
                    )
                },
            )
            .with_hint(hint));
        }

        let index_source = source.clone();
        Ok(Task::read(
            index_source,
            [index_byte_range],
            move |reads, ctx| {
                let Reads::Present { mut slices, .. } = reads else {
                    return place_fill_value(self.data_type(), &self.fill_value, request);
                };
                let encoded_index = slices.pop().ok_or_else(|| {
                    CodecError::Other("driver supplied empty reads for shard index".to_string())
                })?;
                let shard_index = decode_shard_index(
                    &encoded_index,
                    &index_shape,
                    &self.index_codecs,
                    self.index_location,
                    &options,
                    ctx.resources(),
                )?;
                drop(encoded_index);
                if expected_elements == 0 {
                    return place_fill_value(self.data_type(), &self.fill_value, request);
                }
                let subchunk_grid = subchunk_grid(&shape_owned, &self.subchunk_shape)?;
                self.plan_subchunks(
                    source,
                    &shape_owned,
                    ShardIndex::Owned(shard_index),
                    index_encoded_size,
                    &subchunk_grid,
                    request,
                    &options,
                )
            },
        ))
    }

    /// Single-subchunk subset fast path: returns the subchunk's [`Task`] directly without
    /// allocating `Arc<dyn IndexedTasks>` or `SubdividedTarget`.
    #[expect(clippy::too_many_arguments)]
    fn plan_single_subchunk_subset<'a>(
        &self,
        source: &ByteSource<'a>,
        shard_index: &[u64],
        index_encoded_size: u64,
        subchunk_grid: &RegularBoundedChunkGrid,
        subchunk: &[u64],
        subset: &dyn ArraySubsetTraits,
        mut target: TaskTarget<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        let shard_index_idx = ravel_indices(subchunk, subchunk_grid.grid_shape())
            .and_then(|idx| usize::try_from(idx).ok())
            .ok_or_else(shard_index_out_of_bounds)?;
        let subchunk_subset = subchunk_grid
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
        let Some((offset, size)) = checked_subchunk_offset_size(shard_index, shard_index_idx)?
        else {
            return Ok(Task::ready(place_fill_value(
                self.data_type(),
                &self.fill_value,
                sub_req,
            )?));
        };
        validate_subchunk_encoded_size(&self.inner_codecs, &subchunk_shape, size)?;
        let sub_src = subchunk_source(
            source,
            index_encoded_size,
            self.index_location,
            offset,
            size,
        )?;
        self.inner_codecs
            .clone()
            .plan_decode(sub_src, &subchunk_shape, sub_req, options)
    }

    /// Plan the subchunk decodes for a validated `request` once `shard_index` is available.
    #[expect(clippy::too_many_arguments)]
    fn plan_subchunks<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        shard_index: ShardIndex,
        index_encoded_size: u64,
        subchunk_grid: &RegularBoundedChunkGrid,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Outcome<'a>, CodecError> {
        if request.indexer.as_indexer().is_empty() {
            return place_fill_value(self.data_type(), &self.fill_value, request);
        }

        if let Some(subset) = request.indexer.as_indexer().as_array_subset() {
            if let Some(subchunk) = single_subchunk_for_subset(&self.subchunk_shape, subset) {
                let task = self.plan_single_subchunk_subset(
                    &source,
                    shard_index.as_slice(),
                    index_encoded_size,
                    subchunk_grid,
                    &subchunk,
                    subset,
                    request.target,
                    options,
                )?;
                return Ok(task.into_outcome());
            }
            self.plan_subchunks_subset(
                source,
                shape,
                shard_index,
                index_encoded_size,
                subchunk_grid,
                subset,
                request.target,
                options,
            )
        } else {
            self.plan_subchunks_indexer(
                source,
                shard_index,
                index_encoded_size,
                subchunk_grid,
                request,
                options,
            )
        }
    }

    /// Plan multi-subchunk decoding for a non-empty array subset across all placement paths.
    #[expect(clippy::too_many_arguments)]
    fn plan_subchunks_subset<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        shard_index: ShardIndex,
        index_encoded_size: u64,
        subchunk_grid: &RegularBoundedChunkGrid,
        subset: &dyn ArraySubsetTraits,
        target: TaskTarget<'a>,
        options: &CodecOptions,
    ) -> Result<Outcome<'a>, CodecError> {
        let layout = SubsetPlanLayout::new(shape, &self.subchunk_shape, subchunk_grid, subset)?;
        let inner_concurrency = self
            .inner_codecs
            .recommended_concurrency(&self.subchunk_shape)?;
        let direct_whole = can_decode_whole_subchunk_directly(&self.inner_codecs);
        let data_type = self.data_type();
        let fixed = optional_innermost(data_type).is_fixed();
        let subset_shape = subset.shape();

        if fixed {
            match target {
                mut target @ (TaskTarget::Into(_) | TaskTarget::Owned(_)) => {
                    let shape_matches = target.shape() == Some(subset_shape.as_ref())
                        || target.reshape_in_place(&subset_shape);
                    if shape_matches {
                        let subsets_iter =
                            (0..layout.num_subchunks).map(|i| layout.output_subset(i));
                        // SAFETY: subchunks in `subchunk_grid` partition the shard into pairwise
                        // disjoint subsets, so their overlaps with `subset` are pairwise disjoint.
                        let Some(subdivided) = unsafe { target.into_subdivided(subsets_iter) }?
                        else {
                            return Err(CodecError::Other(
                                "expected fixed target when subdividing shard output".to_string(),
                            ));
                        };
                        let indexed = Arc::new(ShardingSubsetIntoTasks {
                            codec: self,
                            source,
                            shard_index,
                            index_encoded_size,
                            layout,
                            target: subdivided,
                            inner_concurrency,
                            direct_whole,
                            options: *options,
                        });
                        return Ok(Outcome::Fork {
                            children: Children::Indexed(indexed),
                            join: None,
                        });
                    }
                    // Target-shape fallback: decode into a preallocated owned buffer of
                    // `subset_shape`, then copy into the caller's target in the join step.
                    let subsets_iter = (0..layout.num_subchunks).map(|i| layout.output_subset(i));
                    // SAFETY: subchunk overlaps with `subset` are pairwise disjoint.
                    if let Some((owned, subdivided)) = unsafe {
                        SubdividedTarget::new_owned(data_type, &subset_shape, subsets_iter)
                    }? {
                        let indexed = Arc::new(ShardingSubsetIntoTasks {
                            codec: self,
                            source,
                            shard_index,
                            index_encoded_size,
                            layout,
                            target: subdivided,
                            inner_concurrency,
                            direct_whole,
                            options: *options,
                        });
                        return Ok(Outcome::Fork {
                            children: Children::Indexed(indexed),
                            join: Some(Join::then(move |_ctx| {
                                // SAFETY: subchunks cover `subset`, every child initialized its
                                // disjoint region, and the driver dropped `children` before `join`.
                                let bytes = unsafe { owned.into_array_bytes() }?;
                                place_decoded(bytes, target)
                            })),
                        });
                    }
                    // Unreachable for fixed data types, fall through to value merge path below.
                    return self.plan_subchunks_subset_merged(
                        source,
                        shard_index,
                        index_encoded_size,
                        layout,
                        subset_shape.into_owned(),
                        target,
                        inner_concurrency,
                        direct_whole,
                        options,
                    );
                }
                TaskTarget::Value => {
                    let subsets_iter = (0..layout.num_subchunks).map(|i| layout.output_subset(i));
                    // SAFETY: subchunk overlaps with `subset` are pairwise disjoint.
                    if let Some((owned, subdivided)) = unsafe {
                        SubdividedTarget::new_owned(data_type, &subset_shape, subsets_iter)
                    }? {
                        let indexed = Arc::new(ShardingSubsetIntoTasks {
                            codec: self,
                            source,
                            shard_index,
                            index_encoded_size,
                            layout,
                            target: subdivided,
                            inner_concurrency,
                            direct_whole,
                            options: *options,
                        });
                        return Ok(Outcome::Fork {
                            children: Children::Indexed(indexed),
                            join: Some(Join::then(move |_ctx| {
                                // SAFETY: subchunks cover `subset`, every child initialized its
                                // disjoint region, and the driver dropped `children` before `join`.
                                let bytes = unsafe { owned.into_array_bytes() }?;
                                Ok(Outcome::Value(TaskValue::Array(bytes)))
                            })),
                        });
                    }
                }
            }
        }

        self.plan_subchunks_subset_merged(
            source,
            shard_index,
            index_encoded_size,
            layout,
            subset_shape.into_owned(),
            target,
            inner_concurrency,
            direct_whole,
            options,
        )
    }

    /// Decode each subchunk overlap as a value and merge them via `merge_chunks`.
    #[expect(clippy::too_many_arguments)]
    fn plan_subchunks_subset_merged<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shard_index: ShardIndex,
        index_encoded_size: u64,
        layout: SubsetPlanLayout,
        subset_shape: Vec<u64>,
        target: TaskTarget<'a>,
        inner_concurrency: RecommendedConcurrency,
        direct_whole: bool,
        options: &CodecOptions,
    ) -> Result<Outcome<'a>, CodecError> {
        let join_layout = layout.clone();
        let codec_for_join = Arc::clone(&self);
        let indexed = Arc::new(ShardingSubsetValueTasks {
            codec: self,
            source,
            shard_index,
            index_encoded_size,
            layout,
            inner_concurrency,
            direct_whole,
            options: *options,
        });
        Ok(Outcome::Fork {
            children: Children::Indexed(indexed),
            join: Some(Join::collect(move |values, _ctx| {
                let mut chunks = Vec::with_capacity(values.len());
                for (i, value) in values.into_iter().enumerate() {
                    let TaskValue::Array(bytes) = value else {
                        return Err(CodecError::Other(
                            "expected decoded subchunk array bytes".to_string(),
                        ));
                    };
                    let overlap = join_layout.geometry(i)?.output_overlap();
                    chunks.push((bytes, overlap));
                }
                let merged = merge_chunks(chunks, &subset_shape, codec_for_join.data_type())?;
                place_decoded(merged, target)
            })),
        })
    }

    /// Plan decoding of a generic (non-subset) indexer grouped by subchunk.
    fn plan_subchunks_indexer<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shard_index: ShardIndex,
        index_encoded_size: u64,
        subchunk_grid: &RegularBoundedChunkGrid,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Outcome<'a>, CodecError> {
        let indexer = request.indexer.as_indexer();
        let num_elements = usize::try_from(indexer.len())
            .map_err(|_| CodecError::Other("indexer element count overflows usize".to_string()))?;
        let groups_map = group_indices_by_subchunk(subchunk_grid, &self.subchunk_shape, indexer);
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
            let Some((offset, size)) =
                checked_subchunk_offset_size(shard_index.as_slice(), shard_index_idx)?
            else {
                return place_fill_value(self.data_type(), &self.fill_value, sub_req);
            };
            validate_subchunk_encoded_size(&self.inner_codecs, &sub_shape, size)?;
            let sub_src = subchunk_source(
                &source,
                index_encoded_size,
                self.index_location,
                offset,
                size,
            )?;
            let task = self
                .inner_codecs
                .clone()
                .plan_decode(sub_src, &sub_shape, sub_req, options)?;
            return Ok(task.into_outcome());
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
            source,
            shard_index,
            index_encoded_size,
            groups,
            inner_concurrency,
            options: *options,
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
                                                &bytes,
                                                &group.positions,
                                                target,
                                            )?;
                                        }
                                        TaskValue::Bytes(_) | TaskValue::Prepared(_) | _ => {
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
                                TaskValue::Bytes(_) | TaskValue::Prepared(_) | _ => {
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
