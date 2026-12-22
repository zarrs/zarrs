//! Planned partial encoding for the `sharding_indexed` codec.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use smallvec::SmallVec;
use zarrs_chunk_grid::{ChunkGridTraits, Indexer};
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, IndexedTasks, Join, Outcome, PartialEncodeRequest,
    PartialEncodeState, PartialEncodeStateTraits, PartialWriteMode, PlanIndexer, PreparedDecoder,
    Reads, Task, TaskValue, WriteOp, decode_and_update,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayCodecTraits, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes,
    RecommendedConcurrency,
};
use zarrs_storage::byte_range::ByteRange;

use super::sharding_planner::ShardDecoder;
use super::{
    ShardDataRegion, ShardIndexLayout, ShardingCodecBound, ShardingIndexLocation, SubchunkUpdate,
    SubchunkWriteOrder, get_concurrent_target_and_resources, invalid_shard_index,
    missing_retained_subchunks, shard_index_out_of_bounds, sharding_codec, subchunk_grid,
    subchunk_slice, subchunk_updates,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{ArrayBytes, ArrayIndices, ChunkShape, ravel_indices, unravel_index};

fn compacted_shard_too_large() -> CodecError {
    CodecError::from("the compacted shard is too large to allocate")
}

/// Cached shard metadata persisted across sequential partial encodes on a single handle.
#[derive(Debug)]
struct ShardEncodeState {
    /// Prepared decoder holding the cached shard index (`None` when the shard is known missing).
    decoder: Arc<ShardDecoder>,
    /// Known stored byte length of the shard on storage, used to avoid shrinking a trailing-index
    /// shard without issuing extra `size_key` queries.
    stored_len: Option<u64>,
}

impl PartialEncodeStateTraits for ShardEncodeState {
    fn size_held(&self) -> usize {
        self.decoder.size_held()
    }

    fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
        Some(Arc::clone(&self.decoder) as Arc<dyn PreparedDecoder>)
    }
}

/// Sort `subchunks` into the configured [`SubchunkWriteOrder`] of a whole shard encode.
fn sort_by_subchunk_write_order<T>(
    subchunks: &mut [(u64, T)],
    write_order: SubchunkWriteOrder,
    subchunk_grid: &RegularBoundedChunkGrid,
) {
    if subchunks.len() <= 1 {
        return;
    }
    match write_order {
        SubchunkWriteOrder::C
        | SubchunkWriteOrder::Lexicographic
        | SubchunkWriteOrder::Unordered => {
            subchunks.sort_unstable_by_key(|(subchunk_index, _)| *subchunk_index);
        }
        SubchunkWriteOrder::Colexicographic => {
            let grid_shape = subchunk_grid.grid_shape();
            subchunks.sort_by_cached_key(|(subchunk_index, _)| {
                let mut indices = unravel_index(*subchunk_index, grid_shape).unwrap_or_default();
                indices.reverse();
                indices
            });
        }
        SubchunkWriteOrder::Morton => {
            let grid_shape = subchunk_grid.grid_shape();
            let mut order: Vec<(usize, ArrayIndices)> = subchunks
                .iter()
                .enumerate()
                .map(|(i, (subchunk_index, _))| {
                    (
                        i,
                        unravel_index(*subchunk_index, grid_shape).unwrap_or_default(),
                    )
                })
                .collect();
            order.sort_unstable_by(|(_, a), (_, b)| sharding_codec::morton_cmp(a, b));
            // Permute `subchunks` in-place according to `order` in O(k) swaps.
            let mut rank = vec![0usize; subchunks.len()];
            for (dst, (src, _)) in order.into_iter().enumerate() {
                rank[src] = dst;
            }
            for i in 0..subchunks.len() {
                while rank[i] != i {
                    let target = rank[i];
                    subchunks.swap(i, target);
                    rank.swap(i, target);
                }
            }
        }
    }
}

/// Returns the [`ByteRange`] of a validated subchunk byte `range`.
fn subchunk_byte_range(range: &std::ops::Range<u64>) -> ByteRange {
    ByteRange::FromStart(range.start, Some(range.end - range.start))
}

/// Visit every subchunk intersected by `subset`, yielding `(subchunk_index, subchunk_idx, fully_covered)`.
fn visit_subset_subchunks(
    chunk_grid: &RegularBoundedChunkGrid,
    subset: &dyn crate::array::ArraySubsetTraits,
    mut f: impl FnMut(u64, usize, bool) -> Result<ControlFlow<()>, CodecError>,
) -> Result<(), CodecError> {
    let Some(subchunks) = chunk_grid.chunks_in_array_subset(subset)? else {
        return Err(CodecError::Other(
            "array subset is out of bounds of shard subchunk grid".to_string(),
        ));
    };
    for subchunk_indices in subchunks.indices() {
        let Some(subchunk_subset) = chunk_grid.subset(&subchunk_indices)? else {
            return Err(CodecError::Other(
                "subchunk coordinates out of bounds of shard grid".to_string(),
            ));
        };
        let fully_covered = subchunk_subset.inbounds(subset);
        let Some(subchunk_index) = ravel_indices(&subchunk_indices, chunk_grid.grid_shape()) else {
            return Err(shard_index_out_of_bounds());
        };
        let subchunk_idx =
            usize::try_from(subchunk_index).map_err(|_| shard_index_out_of_bounds())?;
        if f(subchunk_index, subchunk_idx, fully_covered)?.is_break() {
            break;
        }
    }
    Ok(())
}

/// Collect the sorted `(subchunk_index, ByteRange)` pairs for straddling stored subchunks of a
/// validated non-empty [`ArraySubset`] without copying any update element bytes.
fn straddling_ranges_for_subset(
    chunk_grid: &RegularBoundedChunkGrid,
    shard_index: &[u64],
    region: ShardDataRegion,
    subset: &dyn crate::array::ArraySubsetTraits,
) -> Result<Vec<(u64, ByteRange)>, CodecError> {
    let mut straddling = Vec::new();
    visit_subset_subchunks(
        chunk_grid,
        subset,
        |subchunk_index, subchunk_idx, fully_covered| {
            if !fully_covered
                && let Some(range) = region.subchunk_range(shard_index, subchunk_idx)?
            {
                straddling.push((subchunk_index, subchunk_byte_range(&range)));
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    straddling.sort_unstable_by_key(|(_, range)| *range);
    Ok(straddling)
}

/// Check whether `subset` covers every currently stored subchunk in `shard_index` and whether any
/// stored subchunk is straddled (for skipping unnecessary full-shard reads in `FullOnly` mode when
/// the index is already cached).
fn cached_full_rewrite_needs_read(
    chunk_grid: &RegularBoundedChunkGrid,
    shard_index: &[u64],
    region: ShardDataRegion,
    indexer: &dyn Indexer,
) -> Result<bool, CodecError> {
    let Some(subset) = indexer.as_array_subset() else {
        // Generic indexers can have duplicates and are never marked `fully_covered`.
        return Ok(shard_index.iter().any(|&v| v != u64::MAX));
    };
    let mut straddling_stored = false;
    let mut covered_stored = 0usize;
    visit_subset_subchunks(
        chunk_grid,
        subset,
        |_subchunk_index, subchunk_idx, fully_covered| {
            if region.subchunk_range(shard_index, subchunk_idx)?.is_some() {
                if !fully_covered {
                    straddling_stored = true;
                    return Ok(ControlFlow::Break(()));
                }
                covered_stored += 1;
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    if straddling_stored {
        return Ok(true);
    }
    let num_subchunks = shard_index.len() / 2;
    let mut total_stored = 0usize;
    for subchunk_idx in 0..num_subchunks {
        if region.subchunk_range(shard_index, subchunk_idx)?.is_some() {
            total_stored += 1;
            if total_stored > covered_stored {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Key the straddling subchunks read in `reads` by their subchunk index.
fn fetched_subchunks<'a>(
    straddling_indices: Vec<u64>,
    reads: Reads<'a>,
) -> Result<HashMap<u64, CowBytes<'a>>, CodecError> {
    let Reads::Present { slices, .. } = reads else {
        return Err(missing_retained_subchunks());
    };
    if slices.len() != straddling_indices.len() {
        return Err(CodecError::Other(format!(
            "driver returned {} subchunk slices, expected {}",
            slices.len(),
            straddling_indices.len()
        )));
    }
    Ok(std::iter::zip(straddling_indices, slices).collect())
}

/// Pending inputs for one nested subchunk partial encode task.
struct NestedSubchunkInput<'a> {
    subchunk_shape: ChunkShape,
    source: ByteSource<'a>,
    indexer: PlanIndexer<'a>,
    bytes: ArrayBytes<'static>,
}

/// [`IndexedTasks`] implementation for nested subchunking partial encodes, preserving inner
/// concurrency instead of clamping it to 1 via `Children::Tasks`.
struct NestedSubchunkEncodeTasks<'a> {
    codec: Arc<ShardingCodecBound>,
    inputs: Vec<Mutex<Option<NestedSubchunkInput<'a>>>>,
    inner_concurrency: RecommendedConcurrency,
    options: CodecOptions,
}

impl<'a> IndexedTasks<'a> for NestedSubchunkEncodeTasks<'a> {
    fn len(&self) -> usize {
        self.inputs.len()
    }

    fn child_concurrency(&self) -> RecommendedConcurrency {
        self.inner_concurrency.clone()
    }

    fn step(&self, _index: usize) -> Result<ChildStep<'a>, CodecError> {
        Ok(ChildStep::Compute)
    }

    fn compute(
        &self,
        index: usize,
        _reads: Reads<'a>,
        _ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let input = self
            .inputs
            .get(index)
            .ok_or_else(|| {
                CodecError::Other(format!(
                    "nested subchunk index {index} out of bounds for length {}",
                    self.inputs.len()
                ))
            })?
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| {
                CodecError::Other(format!("nested subchunk task {index} already consumed"))
            })?;
        let inner_req = PartialEncodeRequest {
            indexer: input.indexer,
            bytes: input.bytes,
            state: None,
            mode: PartialWriteMode::ReturnBytes,
        };
        let task = self.codec.inner_codecs.clone().plan_partial_encode(
            input.source,
            &input.subchunk_shape,
            inner_req,
            &self.options,
        )?;
        Ok(task.into_outcome())
    }
}

/// Shared metadata for planning and committing a shard partial encode.
struct ShardEncodePlan {
    codec: Arc<ShardingCodecBound>,
    shape: SmallVec<[NonZeroU64; 4]>,
    chunk_grid: RegularBoundedChunkGrid,
    index: ShardIndexLayout,
    index_len: usize,
    options: CodecOptions,
    mode: PartialWriteMode,
}

impl ShardEncodePlan {
    /// Returns the subchunk data region of a stored shard of `shard_len` bytes, if known.
    fn region(&self, shard_len: Option<u64>) -> Result<ShardDataRegion, CodecError> {
        ShardDataRegion::new(
            self.index.encoded_size,
            self.codec.index_location,
            shard_len,
        )
    }

    fn make_state(
        &self,
        shard_index: Option<Vec<u64>>,
        stored_len: Option<u64>,
    ) -> PartialEncodeState {
        PartialEncodeState::new(ShardEncodeState {
            decoder: Arc::new(ShardDecoder {
                codec: Arc::clone(&self.codec),
                source: ByteSource::external(),
                shape: self.shape.clone(),
                subchunk_grid: self.chunk_grid.clone(),
                index_encoded_size: self.index.encoded_size,
                shard_index,
            }),
            stored_len,
        })
    }

    /// Encode a batch of non-nested subchunk updates in parallel using `ctx.resources()`.
    fn encode_subchunks_direct(
        &self,
        updates_with_existing: Vec<(SubchunkUpdate<'_>, Option<CowBytes<'_>>)>,
        ctx: &ComputeCtx,
    ) -> Result<Vec<(u64, Option<CowBytes<'static>>)>, CodecError> {
        let (subchunk_concurrent_limit, subchunk_resources) = get_concurrent_target_and_resources(
            &self.codec.inner_codecs,
            &self.codec.subchunk_shape,
            updates_with_existing.len(),
            ctx.resources(),
        )?;
        updates_with_existing
            .concurrent_limit(subchunk_concurrent_limit)
            .map(|(update, existing)| {
                let subchunk_updated = if update.fully_covered {
                    update.bytes
                } else {
                    decode_and_update(
                        &*self.codec.inner_codecs,
                        existing,
                        &update.subchunk_shape,
                        update.indexer.as_ref(),
                        &update.bytes,
                        &self.options,
                        &subchunk_resources,
                    )?
                };
                let encoded = self
                    .codec
                    .encode_subchunk_bytes(
                        subchunk_updated,
                        &update.subchunk_shape,
                        &self.options,
                        &subchunk_resources,
                    )?
                    .map(CowBytes::into_static);
                Ok((update.subchunk_index, encoded))
            })
            .collect()
    }

    /// Encode `updates_with_existing` (using nested `ReturnBytes` planning when `inner_codecs`
    /// exposes subchunking, or direct parallel encoding otherwise), combine with `retained`, and
    /// commit the shard write.
    fn encode_and_commit<'a>(
        self,
        shard_index: Vec<u64>,
        stored_len: Option<u64>,
        updates_with_existing: Vec<(SubchunkUpdate<'_>, Option<CowBytes<'a>>)>,
        retained: Vec<(u64, Option<CowBytes<'a>>)>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        if self.codec.inner_codecs.as_subchunking().is_some() {
            let inner_concurrency = self
                .codec
                .inner_codecs
                .recommended_concurrency(&self.codec.subchunk_shape)?;
            let mut subchunk_indices = Vec::with_capacity(updates_with_existing.len());
            let mut inputs = Vec::with_capacity(updates_with_existing.len());
            for (update, existing) in updates_with_existing {
                let sub_source = if update.fully_covered {
                    ByteSource::missing()
                } else {
                    existing.map_or_else(ByteSource::missing, ByteSource::memory)
                };
                subchunk_indices.push(update.subchunk_index);
                inputs.push(Mutex::new(Some(NestedSubchunkInput {
                    subchunk_shape: update.subchunk_shape,
                    source: sub_source,
                    indexer: PlanIndexer::Shared(Arc::from(update.indexer)),
                    bytes: update.bytes.into_owned(),
                })));
            }
            let children = Arc::new(NestedSubchunkEncodeTasks {
                codec: Arc::clone(&self.codec),
                inputs,
                inner_concurrency,
                // Empty subchunks are omitted from a shard irrespective of whether empty chunks are stored.
                options: self.options.with_store_empty_chunks(false),
            });
            return Ok(Outcome::Fork {
                children: Children::Indexed(children),
                join: Some(Join::collect(move |values, join_ctx| {
                    let mut all_subchunks = retained;
                    all_subchunks.reserve(values.len());
                    for (subchunk_index, value) in std::iter::zip(subchunk_indices, values) {
                        let encoded = if matches!(value, TaskValue::None) {
                            None
                        } else if let TaskValue::Payload(payload) = value {
                            Some(payload.into_contiguous())
                        } else {
                            return Err(CodecError::Other(format!(
                                "nested subchunk partial encode returned unexpected value: {value:?}"
                            )));
                        };
                        all_subchunks.push((subchunk_index, encoded));
                    }
                    self.commit(shard_index, stored_len, all_subchunks, join_ctx)
                })),
            });
        }

        let updated = self.encode_subchunks_direct(updates_with_existing, ctx)?;
        let mut all_subchunks: Vec<(u64, Option<CowBytes<'a>>)> =
            Vec::with_capacity(retained.len() + updated.len());
        all_subchunks.extend(retained);
        all_subchunks.extend(updated);
        self.commit(shard_index, stored_len, all_subchunks, ctx)
    }

    /// Commit `updated_subchunks` against `shard_index` and emit the final write or payload
    /// outcome.
    ///
    /// For `FullOnly` and `ReturnBytes`, `updated_subchunks` already contains all retained
    /// subchunks so the shard is always rewritten compactly in the configured write order.
    #[allow(clippy::too_many_lines)]
    fn commit<'a>(
        self,
        mut shard_index: Vec<u64>,
        stored_len: Option<u64>,
        mut updated_subchunks: Vec<(u64, Option<CowBytes<'a>>)>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        // Compute the maximum data offset of the existing shard before clearing updated entries.
        let max_data_offset =
            shard_index
                .as_chunks::<2>()
                .0
                .iter()
                .try_fold(0u64, |max, &[offset, size]| {
                    if offset == u64::MAX && size == u64::MAX {
                        Ok(max)
                    } else {
                        offset
                            .checked_add(size)
                            .map(|end| end.max(max))
                            .ok_or_else(invalid_shard_index)
                    }
                })?;

        // Clear updated entries to see whether any other subchunks remain stored.
        for &(subchunk_index, _) in &updated_subchunks {
            let base = usize::try_from(subchunk_index)
                .ok()
                .and_then(|i| i.checked_mul(2))
                .ok_or_else(shard_index_out_of_bounds)?;
            if base + 2 > shard_index.len() {
                return Err(shard_index_out_of_bounds());
            }
            shard_index[base] = u64::MAX;
            shard_index[base + 1] = u64::MAX;
        }

        let rewrite = self.mode != PartialWriteMode::PartialAllowed
            || shard_index.iter().all(|&x| x == u64::MAX);
        if rewrite {
            sort_by_subchunk_write_order(
                &mut updated_subchunks,
                self.codec.options.subchunk_write_order(),
                &self.chunk_grid,
            );
        }
        let max_data_offset = if rewrite { 0 } else { max_data_offset };

        let index_encoded_size = self.index.encoded_size;
        let offset_new_chunks = match self.codec.index_location {
            ShardingIndexLocation::Start => max_data_offset.max(index_encoded_size),
            ShardingIndexLocation::End if rewrite => 0,
            // Overwrite the existing trailing index, which may follow previously removed
            // subchunks, so the new index stays at or after the end of the stored shard.
            ShardingIndexLocation::End => max_data_offset.max(stored_len.map_or(0, |shard_size| {
                shard_size.saturating_sub(index_encoded_size)
            })),
        };

        // Validate the entire write for u64 overflow before mutating the index or storage.
        let appended_size = updated_subchunks
            .iter()
            .try_fold(0u64, |size, (_, encoded)| {
                size.checked_add(encoded.as_ref().map_or(0, |bytes| bytes.len() as u64))
                    .ok_or_else(invalid_shard_index)
            })?;
        let data_end = offset_new_chunks
            .checked_add(appended_size)
            .ok_or_else(invalid_shard_index)?;
        if self.codec.index_location == ShardingIndexLocation::End {
            data_end
                .checked_add(index_encoded_size)
                .ok_or_else(invalid_shard_index)?;
        }

        // Assign offsets to the newly written subchunks.
        let mut offset_append = offset_new_chunks;
        for &(subchunk_index, ref subchunk_encoded) in &updated_subchunks {
            let base = usize::try_from(subchunk_index)
                .ok()
                .and_then(|i| i.checked_mul(2))
                .ok_or_else(shard_index_out_of_bounds)?;
            if let Some(subchunk_encoded) = subchunk_encoded {
                let len = subchunk_encoded.len() as u64;
                shard_index[base] = offset_append;
                shard_index[base + 1] = len;
                offset_append += len;
            }
        }

        let all_empty = shard_index.iter().all(|&x| x == u64::MAX);
        if all_empty && self.mode.omit_empty(&self.options) {
            return Ok(self
                .mode
                .erased(|| TaskValue::EncodeState(self.make_state(None, None))));
        }

        let encoded_index = self.codec.encode_shard_index_slice(
            &shard_index,
            &self.index.shape,
            &self.options,
            ctx.resources(),
        )?;

        if all_empty {
            // `store_empty_chunks` is enabled: write an index-only shard.
            let new_len = encoded_index.len() as u64;
            return Ok(self.mode.encoded(BytePayload::Single(encoded_index), || {
                TaskValue::EncodeState(self.make_state(Some(shard_index), Some(new_len)))
            }));
        }

        let encoded_subchunks_size = updated_subchunks
            .iter()
            .filter_map(|(_, encoded)| encoded.as_ref().map(CowBytes::len))
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(compacted_shard_too_large)?;

        // The index is written separately only for in-place appends with a leading index.
        let index_separate = !rewrite && self.codec.index_location == ShardingIndexLocation::Start;
        let output_size = if index_separate {
            encoded_subchunks_size
        } else {
            encoded_subchunks_size
                .checked_add(encoded_index.len())
                .ok_or_else(compacted_shard_too_large)?
        };
        let mut encoded_output = Vec::new();
        encoded_output
            .try_reserve_exact(output_size)
            .map_err(|_| compacted_shard_too_large())?;

        // Build a rewritten shard with a leading index in one pass.
        if rewrite && self.codec.index_location == ShardingIndexLocation::Start {
            debug_assert_eq!(offset_new_chunks, encoded_index.len() as u64);
            encoded_output.extend_from_slice(&encoded_index);
        }
        for (_, subchunk_encoded) in updated_subchunks {
            if let Some(subchunk_encoded) = subchunk_encoded {
                encoded_output.extend_from_slice(&subchunk_encoded);
            }
        }
        if self.codec.index_location == ShardingIndexLocation::End {
            encoded_output.extend_from_slice(&encoded_index);
        }

        if rewrite || self.mode == PartialWriteMode::ReturnBytes {
            let new_len = encoded_output.len() as u64;
            return Ok(self
                .mode
                .encoded(BytePayload::Single(CowBytes::from(encoded_output)), || {
                    TaskValue::EncodeState(self.make_state(Some(shard_index), Some(new_len)))
                }));
        }

        match self.codec.index_location {
            ShardingIndexLocation::Start => {
                let mut writes = Vec::with_capacity(if encoded_output.is_empty() { 1 } else { 2 });
                writes.push((0, encoded_index));
                if !encoded_output.is_empty() {
                    writes.push((offset_new_chunks, CowBytes::from(encoded_output)));
                }
                let new_len = stored_len
                    .unwrap_or(0)
                    .max(data_end)
                    .max(index_encoded_size);
                let new_state = self.make_state(Some(shard_index), Some(new_len));
                Ok(Outcome::write(
                    [WriteOp::SetPartial(writes)],
                    TaskValue::EncodeState(new_state),
                ))
            }
            ShardingIndexLocation::End => {
                let new_end = offset_new_chunks + encoded_output.len() as u64;
                let new_len = stored_len.unwrap_or(0).max(new_end);
                let new_state = self.make_state(Some(shard_index), Some(new_len));
                Ok(Outcome::write(
                    [WriteOp::SetPartial(vec![(
                        offset_new_chunks,
                        CowBytes::from(encoded_output),
                    )])],
                    TaskValue::EncodeState(new_state),
                ))
            }
        }
    }

    /// Encode `updates` against the existing bytes of the subchunks in `fetched`, then commit.
    fn commit_updates<'a>(
        self,
        shard_index: Vec<u64>,
        stored_len: Option<u64>,
        updates: Vec<SubchunkUpdate<'_>>,
        mut fetched: HashMap<u64, CowBytes<'a>>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let updates_with_existing = updates
            .into_iter()
            .map(|u| {
                let existing = fetched.remove(&u.subchunk_index);
                (u, existing)
            })
            .collect();
        self.encode_and_commit(
            shard_index,
            stored_len,
            updates_with_existing,
            Vec::new(),
            ctx,
        )
    }

    /// Complete a `PartialAllowed` update once `(shard_index, stored_len)` is known.
    fn finish_partial_allowed<'a>(
        self,
        source: ByteSource<'a>,
        shard_index: Vec<u64>,
        stored_len: Option<u64>,
        indexer: PlanIndexer<'a>,
        bytes: ArrayBytes<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let data_type = self.codec.inner_codecs.data_type();
        if let Some(subset) = indexer.as_indexer().as_array_subset() {
            let straddling = straddling_ranges_for_subset(
                &self.chunk_grid,
                &shard_index,
                self.region(stored_len)?,
                subset,
            )?;
            if straddling.is_empty() {
                let updates = subchunk_updates(
                    &self.chunk_grid,
                    &self.codec.subchunk_shape,
                    indexer.as_indexer(),
                    &bytes,
                    data_type,
                    ctx.resources().compute_target(),
                )?;
                return self.commit_updates(shard_index, stored_len, updates, HashMap::new(), ctx);
            }
            let (straddling_indices, byte_ranges): (Vec<u64>, Vec<ByteRange>) =
                straddling.into_iter().unzip();
            let task = Task::read(source, byte_ranges, move |reads, read_ctx| {
                let fetched = fetched_subchunks(straddling_indices, reads)?;
                let updates = subchunk_updates(
                    &self.chunk_grid,
                    &self.codec.subchunk_shape,
                    indexer.as_indexer(),
                    &bytes,
                    self.codec.inner_codecs.data_type(),
                    read_ctx.resources().compute_target(),
                )?;
                self.commit_updates(shard_index, stored_len, updates, fetched, read_ctx)
            });
            return Ok(task.into_outcome());
        }

        // Generic (non-subset) indexer: group once, convert to owned bytes (already owned for
        // non-subset extractions), fetch any straddling stored subchunks in one sorted read.
        let updates = subchunk_updates(
            &self.chunk_grid,
            &self.codec.subchunk_shape,
            indexer.as_indexer(),
            &bytes,
            data_type,
            ctx.resources().compute_target(),
        )?;
        let region = self.region(stored_len)?;
        let mut straddling: Vec<(u64, ByteRange)> = Vec::new();
        for update in &updates {
            if !update.fully_covered {
                let idx = usize::try_from(update.subchunk_index)
                    .map_err(|_| shard_index_out_of_bounds())?;
                if let Some(range) = region.subchunk_range(&shard_index, idx)? {
                    straddling.push((update.subchunk_index, subchunk_byte_range(&range)));
                }
            }
        }
        if straddling.is_empty() {
            return self.commit_updates(shard_index, stored_len, updates, HashMap::new(), ctx);
        }
        straddling.sort_unstable_by_key(|(_, range)| *range);
        let (straddling_indices, byte_ranges): (Vec<u64>, Vec<ByteRange>) =
            straddling.into_iter().unzip();
        let owned_updates: Vec<SubchunkUpdate<'static>> = updates
            .into_iter()
            .map(|u| SubchunkUpdate {
                subchunk_index: u.subchunk_index,
                subchunk_shape: u.subchunk_shape,
                indexer: u.indexer,
                bytes: u.bytes.into_owned(),
                fully_covered: u.fully_covered,
            })
            .collect();
        let task = Task::read(source, byte_ranges, move |reads, read_ctx| {
            let fetched = fetched_subchunks(straddling_indices, reads)?;
            self.commit_updates(shard_index, stored_len, owned_updates, fetched, read_ctx)
        });
        Ok(task.into_outcome())
    }

    /// Read the whole shard from `source`, then rewrite it with [`finish_full_rewrite`](Self::finish_full_rewrite).
    fn read_and_rewrite<'a>(
        self,
        source: ByteSource<'a>,
        cached_index: Option<Vec<u64>>,
        indexer: PlanIndexer<'a>,
        bytes: ArrayBytes<'a>,
    ) -> Task<'a> {
        Task::read(
            source,
            [ByteRange::FromStart(0, None)],
            move |reads, ctx| {
                let raw = reads.into_single()?;
                self.finish_full_rewrite(raw, cached_index, indexer, bytes, ctx)
            },
        )
    }

    /// Complete a `FullOnly` or `ReturnBytes` rewrite from an optional complete shard buffer.
    fn finish_full_rewrite<'a>(
        self,
        raw_shard: Option<CowBytes<'a>>,
        cached_index: Option<Vec<u64>>,
        indexer: PlanIndexer<'a>,
        bytes: ArrayBytes<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        let shard_index = match (&raw_shard, cached_index) {
            (None, _) => vec![u64::MAX; self.index_len],
            (Some(_), Some(idx)) => idx,
            (Some(raw), None) => self
                .codec
                .decode_index(raw, &self.index, &self.options, ctx.resources())?
                .into_entries(),
        };

        let updates = subchunk_updates(
            &self.chunk_grid,
            &self.codec.subchunk_shape,
            indexer.as_indexer(),
            &bytes,
            self.codec.inner_codecs.data_type(),
            ctx.resources().compute_target(),
        )?;

        let mut retained: Vec<(u64, Option<CowBytes<'a>>)> = Vec::new();
        let mut updates_with_existing = Vec::with_capacity(updates.len());
        if let Some(raw) = &raw_shard {
            let region = self.region(Some(raw.len() as u64))?;
            let updated_set: HashSet<usize> = updates
                .iter()
                .map(|u| usize::try_from(u.subchunk_index).map_err(|_| shard_index_out_of_bounds()))
                .collect::<Result<_, _>>()?;
            let num_subchunks = shard_index.len() / 2;
            for subchunk_idx in 0..num_subchunks {
                if !updated_set.contains(&subchunk_idx)
                    && let Some(range) = region.subchunk_range(&shard_index, subchunk_idx)?
                {
                    retained.push((subchunk_idx as u64, Some(subchunk_slice(raw, &range)?)));
                }
            }
            for update in updates {
                let existing = if update.fully_covered {
                    None
                } else {
                    let subchunk_idx = usize::try_from(update.subchunk_index)
                        .map_err(|_| shard_index_out_of_bounds())?;
                    region
                        .subchunk_range(&shard_index, subchunk_idx)?
                        .map(|range| subchunk_slice(raw, &range))
                        .transpose()?
                };
                updates_with_existing.push((update, existing));
            }
        } else {
            for update in updates {
                updates_with_existing.push((update, None));
            }
        }

        self.encode_and_commit(shard_index, None, updates_with_existing, retained, ctx)
    }

    /// Plan a `FullOnly` or `ReturnBytes` rewrite, skipping the full-shard read when cached state
    /// proves no stored subchunks are retained or straddled.
    fn plan_full_rewrite<'a>(
        self,
        source: ByteSource<'a>,
        cached_index: Option<Option<Vec<u64>>>,
        indexer: PlanIndexer<'a>,
        bytes: ArrayBytes<'a>,
    ) -> Result<Task<'a>, CodecError> {
        let Some(cached_index) = cached_index else {
            return Ok(self.read_and_rewrite(source, None, indexer, bytes));
        };
        let Some(idx) = cached_index else {
            return Ok(Task::compute(move |ctx| {
                let empty_index = vec![u64::MAX; self.index_len];
                self.finish_full_rewrite(None, Some(empty_index), indexer, bytes, ctx)
            }));
        };
        if !cached_full_rewrite_needs_read(
            &self.chunk_grid,
            &idx,
            self.region(None)?,
            indexer.as_indexer(),
        )? {
            return Ok(Task::compute(move |ctx| {
                self.finish_full_rewrite(None, Some(idx), indexer, bytes, ctx)
            }));
        }
        Ok(self.read_and_rewrite(source, Some(idx), indexer, bytes))
    }
}

impl ShardingCodecBound {
    /// Plan a partial encode of a shard of `shape` over `source`.
    pub(super) fn plan_partial_encode_shard<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: PartialEncodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        self.inner_codecs
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)?;
        request.indexer.validate(shape)?;
        request.bytes.validate(
            request.indexer.as_indexer().len(),
            self.inner_codecs.data_type(),
        )?;

        let index = self.index_layout(shape)?;
        let chunk_grid = subchunk_grid(shape, &self.subchunk_shape)?;
        let num_subchunks_u64 = chunk_grid
            .grid_shape()
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(invalid_shard_index)?;
        let num_subchunks =
            usize::try_from(num_subchunks_u64).map_err(|_| invalid_shard_index())?;
        let index_len = num_subchunks
            .checked_mul(2)
            .ok_or_else(invalid_shard_index)?;

        let PartialEncodeRequest {
            indexer,
            bytes,
            state,
            mode,
        } = request;

        // Empty selection: preserve existing shard and cached state with zero I/O.
        if indexer.as_indexer().is_empty() {
            if mode == PartialWriteMode::ReturnBytes {
                return Ok(Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, _ctx| {
                        Ok(reads.into_single()?.map_or_else(Outcome::done, |raw| {
                            Outcome::Value(TaskValue::Payload(BytePayload::Single(raw)))
                        }))
                    },
                ));
            }
            return Ok(Task::value(
                state
                    .filter(|state| state.is::<ShardEncodeState>())
                    .map_or(TaskValue::None, TaskValue::EncodeState),
            ));
        }

        let plan = ShardEncodePlan {
            codec: self,
            shape: shape.into(),
            chunk_grid,
            index,
            index_len,
            options: *options,
            mode,
        };

        // Whole-shard overwrite: replace without reading the existing shard or index.
        if indexer.is_whole(shape) {
            return Ok(Task::compute(move |ctx| {
                if plan.mode.omit_empty(&plan.options)
                    && bytes.is_fill_value(&plan.codec.fill_value)
                {
                    return Ok(plan
                        .mode
                        .erased(|| TaskValue::EncodeState(plan.make_state(None, None))));
                }
                let empty_index = vec![u64::MAX; plan.index_len];
                plan.finish_full_rewrite(None, Some(empty_index), indexer, bytes, ctx)
            }));
        }

        // Unpack cached state if its shape matches.
        let cached: Option<(Option<Vec<u64>>, Option<u64>)> = state
            .and_then(|s| s.downcast::<ShardEncodeState>())
            .filter(|s| s.decoder.shape.as_slice() == plan.shape.as_slice())
            .map(|s| {
                let stored_len = s.stored_len;
                let shard_index = Arc::try_unwrap(s.decoder)
                    .map_or_else(|arc| arc.shard_index.clone(), |d| d.shard_index);
                (shard_index, stored_len)
            });

        // FullOnly / ReturnBytes: read the entire shard at most once, slice retained subchunks
        // without decompressing them, and rewrite compactly in configured subchunk write order.
        if plan.mode != PartialWriteMode::PartialAllowed {
            return plan.plan_full_rewrite(
                source,
                cached.map(|(cached_index, _)| cached_index),
                indexer,
                bytes,
            );
        }

        // PartialAllowed: reuse cached `(shard_index, stored_len)` or read just the index (plus
        // total length for trailing indices so the shard is never shrunk on append).
        if let Some((cached_index, stored_len)) = cached {
            let shard_index = cached_index.unwrap_or_else(|| vec![u64::MAX; plan.index_len]);
            return Ok(Task::compute(move |ctx| {
                plan.finish_partial_allowed(source, shard_index, stored_len, indexer, bytes, ctx)
            }));
        }

        let index_location = plan.codec.index_location;
        let index_byte_range = plan.index.byte_range;
        let index_source = source.clone();
        let on_index_read = move |reads: Reads<'a>, ctx: &ComputeCtx| {
            let (shard_index, stored_len) = plan
                .codec
                .decode_index_from_reads(&plan.index, reads, &plan.options, ctx.resources())?
                .unwrap_or_else(|| (vec![u64::MAX; plan.index_len], None));
            plan.finish_partial_allowed(source, shard_index, stored_len, indexer, bytes, ctx)
        };

        let task = match index_location {
            ShardingIndexLocation::Start => {
                Task::read(index_source, [index_byte_range], on_index_read)
            }
            ShardingIndexLocation::End => {
                Task::read_with_size(index_source, [index_byte_range], on_index_read)
            }
        };
        Ok(task)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_by_subchunk_write_order_matches_full_iterator_and_handles_huge_grids() {
        let shard_shape = [
            NonZeroU64::new(6).unwrap(),
            NonZeroU64::new(8).unwrap(),
            NonZeroU64::new(4).unwrap(),
        ];
        let subchunk_shape = [
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
            NonZeroU64::new(2).unwrap(),
        ];
        let grid = subchunk_grid(&shard_shape, &subchunk_shape).unwrap();
        let n_chunks = 3 * 4 * 2;
        let subset_indices: Vec<u64> = vec![23, 5, 0, 17, 12, 8, 3, 19, 1];

        for write_order in [
            SubchunkWriteOrder::C,
            SubchunkWriteOrder::Lexicographic,
            SubchunkWriteOrder::Colexicographic,
            SubchunkWriteOrder::Morton,
            SubchunkWriteOrder::Unordered,
        ] {
            let expected: Vec<u64> =
                sharding_codec::subchunk_order_iterator(write_order, n_chunks, &grid)
                    .into_iter()
                    .map(|idx| idx as u64)
                    .filter(|idx| subset_indices.contains(idx))
                    .collect();

            let mut actual: Vec<(u64, u64)> =
                subset_indices.iter().map(|&idx| (idx, idx * 10)).collect();
            sort_by_subchunk_write_order(&mut actual, write_order, &grid);

            let actual_indices: Vec<u64> = actual.iter().map(|&(idx, _)| idx).collect();
            assert_eq!(actual_indices, expected, "{write_order:?}");
            for (idx, val) in actual {
                assert_eq!(val, idx * 10);
            }
        }

        // Huge grid whose subchunk count overflows usize must still sort k elements without OOM.
        let huge_shard = [
            NonZeroU64::new(1 << 40).unwrap(),
            NonZeroU64::new(1 << 40).unwrap(),
        ];
        let unit = [NonZeroU64::new(1).unwrap(), NonZeroU64::new(1).unwrap()];
        let huge_grid = subchunk_grid(&huge_shard, &unit).unwrap();
        for write_order in [
            SubchunkWriteOrder::Colexicographic,
            SubchunkWriteOrder::Morton,
        ] {
            let mut items = vec![(10u64, 'a'), (2u64, 'b'), (5u64, 'c')];
            sort_by_subchunk_write_order(&mut items, write_order, &huge_grid);
            assert_eq!(items.len(), 3);
        }
    }
}
