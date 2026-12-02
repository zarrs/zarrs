//! Planned partial encoding for the `sharding_indexed` codec.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use smallvec::SmallVec;
use zarrs_chunk_grid::{ChunkGridTraits, Indexer};
use zarrs_codec::plan::{
    ByteSource, Children, ComputeCtx, Join, Outcome, PartialEncodeRequest, PartialEncodeState,
    PartialEncodeStateTraits, PartialWriteMode, PlanIndexer, PreparedDecoder, Reads, StepHint,
    Task, TaskValue, WriteOp,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{
    ArrayCodecTraits, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes,
    update_array_bytes,
};
use zarrs_storage::byte_range::ByteRange;

use super::sharding_planner::{
    ShardDecoder, checked_subchunk_offset_size, sharding_index_shape_small, subchunk_memory_slice,
    subchunk_source,
};
use super::{
    ShardingCodecBound, ShardingIndexLocation, SubchunkUpdate, SubchunkWriteOrder,
    compute_index_encoded_size, decode_shard_index,
    get_concurrent_target_and_resources, invalid_shard_index, missing_retained_subchunks,
    shard_index_out_of_bounds, sharding_codec, subchunk_grid, subchunk_updates,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::{ArrayBytes, ChunkShapeTraits, ravel_indices, transmute_to_bytes};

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
    match write_order {
        SubchunkWriteOrder::C
        | SubchunkWriteOrder::Lexicographic
        | SubchunkWriteOrder::Unordered => {
            subchunks.sort_unstable_by_key(|(subchunk_index, _)| *subchunk_index);
        }
        SubchunkWriteOrder::Colexicographic | SubchunkWriteOrder::Morton => {
            let num_subchunks = usize::try_from(subchunk_grid.grid_shape().iter().product::<u64>())
                .unwrap_or(usize::MAX);
            let mut position = vec![0usize; num_subchunks];
            for (i, subchunk_index) in
                sharding_codec::subchunk_order_iterator(write_order, num_subchunks, subchunk_grid)
                    .into_iter()
                    .enumerate()
            {
                if let Some(slot) = position.get_mut(subchunk_index) {
                    *slot = i;
                }
            }
            subchunks.sort_unstable_by_key(|(subchunk_index, _)| {
                usize::try_from(*subchunk_index)
                    .ok()
                    .and_then(|idx| position.get(idx).copied())
                    .unwrap_or(usize::MAX)
            });
        }
    }
}

/// Extract the encoded index slice from a complete in-memory shard buffer.
fn extract_index_slice<'a>(
    raw: &CowBytes<'a>,
    index_encoded_size: u64,
    index_location: ShardingIndexLocation,
) -> Result<CowBytes<'a>, CodecError> {
    let index_len = usize::try_from(index_encoded_size).map_err(|_| shard_index_out_of_bounds())?;
    if raw.len() < index_len {
        return Err(shard_index_out_of_bounds());
    }
    let range = match index_location {
        ShardingIndexLocation::Start => 0..index_len,
        ShardingIndexLocation::End => (raw.len() - index_len)..raw.len(),
    };
    Ok(match raw {
        CowBytes::Borrowed(b) => CowBytes::Borrowed(&b[range]),
        CowBytes::Shared(b) => CowBytes::Shared(b.slice(range)),
    })
}

/// Collect the sorted `(subchunk_index, ByteRange)` pairs for straddling stored subchunks of a
/// validated non-empty [`ArraySubset`] without copying any update element bytes.
fn straddling_ranges_for_subset(
    chunk_grid: &RegularBoundedChunkGrid,
    shard_index: &[u64],
    subset: &dyn crate::array::ArraySubsetTraits,
) -> Result<Vec<(u64, ByteRange)>, CodecError> {
    let Some(subchunks) = chunk_grid.chunks_in_array_subset(subset)? else {
        return Err(CodecError::Other(
            "array subset is out of bounds of shard subchunk grid".to_string(),
        ));
    };
    let subset_start = subset.start();
    let subset_end_exc = subset.end_exc();
    let mut straddling = Vec::new();
    for subchunk_indices in subchunks.indices() {
        let Some(subchunk_subset) = chunk_grid.subset(&subchunk_indices)? else {
            return Err(CodecError::Other(
                "subchunk coordinates out of bounds of shard grid".to_string(),
            ));
        };
        let fully_covered = subchunk_subset
            .start()
            .iter()
            .zip(subset_start.iter())
            .all(|(a, b)| a >= b)
            && subchunk_subset
                .end_exc()
                .iter()
                .zip(subset_end_exc.iter())
                .all(|(a, b)| a <= b);
        if fully_covered {
            continue;
        }
        let Some(subchunk_index) = ravel_indices(&subchunk_indices, chunk_grid.grid_shape()) else {
            return Err(shard_index_out_of_bounds());
        };
        let subchunk_idx =
            usize::try_from(subchunk_index).map_err(|_| shard_index_out_of_bounds())?;
        if let Some((offset, size)) = checked_subchunk_offset_size(shard_index, subchunk_idx)? {
            straddling.push((subchunk_index, ByteRange::FromStart(offset, Some(size))));
        }
    }
    straddling.sort_unstable_by_key(|(_, range)| *range);
    Ok(straddling)
}

/// Check whether `subset` covers every currently stored subchunk in `shard_index` and whether any
/// stored subchunk is straddled (for skipping unnecessary full-shard reads in `FullOnly` mode when
/// the index is already cached).
fn cached_full_rewrite_needs_read(
    chunk_grid: &RegularBoundedChunkGrid,
    shard_index: &[u64],
    indexer: &dyn Indexer,
) -> Result<bool, CodecError> {
    let Some(subset) = indexer.as_array_subset() else {
        // Generic indexers can have duplicates and are never marked `fully_covered`.
        return Ok(shard_index.iter().any(|&v| v != u64::MAX));
    };
    let Some(subchunks) = chunk_grid.chunks_in_array_subset(subset)? else {
        return Err(CodecError::Other(
            "array subset is out of bounds of shard subchunk grid".to_string(),
        ));
    };
    let subset_start = subset.start();
    let subset_end_exc = subset.end_exc();
    let mut covered = HashSet::new();
    for subchunk_indices in subchunks.indices() {
        let Some(subchunk_subset) = chunk_grid.subset(&subchunk_indices)? else {
            return Err(CodecError::Other(
                "subchunk coordinates out of bounds of shard grid".to_string(),
            ));
        };
        let fully_covered = subchunk_subset
            .start()
            .iter()
            .zip(subset_start.iter())
            .all(|(a, b)| a >= b)
            && subchunk_subset
                .end_exc()
                .iter()
                .zip(subset_end_exc.iter())
                .all(|(a, b)| a <= b);
        let Some(subchunk_index) = ravel_indices(&subchunk_indices, chunk_grid.grid_shape()) else {
            return Err(shard_index_out_of_bounds());
        };
        let subchunk_idx =
            usize::try_from(subchunk_index).map_err(|_| shard_index_out_of_bounds())?;
        if !fully_covered && checked_subchunk_offset_size(shard_index, subchunk_idx)?.is_some() {
            return Ok(true);
        }
        covered.insert(subchunk_idx);
    }
    let num_subchunks = shard_index.len() / 2;
    for subchunk_idx in 0..num_subchunks {
        if !covered.contains(&subchunk_idx)
            && checked_subchunk_offset_size(shard_index, subchunk_idx)?.is_some()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Shared metadata for planning and committing a shard partial encode.
struct ShardEncodePlan {
    codec: Arc<ShardingCodecBound>,
    shape: SmallVec<[NonZeroU64; 4]>,
    chunk_grid: RegularBoundedChunkGrid,
    index_shape: SmallVec<[NonZeroU64; 5]>,
    index_encoded_size: u64,
    index_len: usize,
    options: CodecOptions,
    mode: PartialWriteMode,
}

impl ShardEncodePlan {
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
                index_encoded_size: self.index_encoded_size,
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
        let data_type = self.codec.inner_codecs.data_type();
        let fill_value = self
            .codec
            .inner_codecs
            .fill_value()
            .ok_or(CodecError::UndefinedFillValue)?;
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
                    let subchunk_decoded = if let Some(encoded) = existing {
                        self.codec
                            .inner_codecs
                            .decode(
                                encoded,
                                &update.subchunk_shape,
                                &self.options,
                                &subchunk_resources,
                            )?
                            .into_owned()
                    } else {
                        ArrayBytes::new_fill_value(
                            data_type,
                            update.subchunk_shape.num_elements_u64(),
                            fill_value,
                        )?
                    };
                    update_array_bytes(
                        subchunk_decoded,
                        bytemuck::must_cast_slice(&update.subchunk_shape),
                        update.indexer.as_ref(),
                        &update.bytes,
                        data_type,
                    )?
                };
                if subchunk_updated.is_fill_value(fill_value) {
                    Ok((update.subchunk_index, None))
                } else {
                    let encoded = self
                        .codec
                        .inner_codecs
                        .encode(
                            subchunk_updated,
                            &update.subchunk_shape,
                            &self.options,
                            &subchunk_resources,
                        )?
                        .into_static();
                    Ok((update.subchunk_index, Some(encoded)))
                }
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
            let mut subchunk_indices = Vec::with_capacity(updates_with_existing.len());
            let mut children = Vec::with_capacity(updates_with_existing.len());
            for (update, existing) in updates_with_existing {
                let sub_source = if update.fully_covered {
                    ByteSource::missing()
                } else {
                    existing.map_or_else(ByteSource::missing, ByteSource::memory)
                };
                let inner_req = PartialEncodeRequest {
                    indexer: PlanIndexer::Shared(Arc::from(update.indexer)),
                    bytes: update.bytes.into_owned(),
                    state: None,
                    mode: PartialWriteMode::ReturnBytes,
                };
                let task = self.codec.inner_codecs.clone().plan_partial_encode(
                    sub_source,
                    &update.subchunk_shape,
                    inner_req,
                    &self.options,
                )?;
                subchunk_indices.push(update.subchunk_index);
                children.push(task);
            }
            return Ok(Outcome::Fork {
                children: Children::Tasks(children),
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

        let index_encoded_size = self.index_encoded_size;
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
        if all_empty {
            if self.mode == PartialWriteMode::ReturnBytes {
                return Ok(Outcome::done());
            }
            if !self.options.store_empty_chunks() {
                let new_state = self.make_state(None, None);
                return Ok(Outcome::write(
                    [WriteOp::Erase],
                    TaskValue::EncodeState(new_state),
                ));
            }
            // `store_empty_chunks` is enabled: write an index-only shard.
            let shard_index_bytes: CowBytes = transmute_to_bytes(shard_index.as_slice()).into();
            let encoded_index = self
                .codec
                .index_codecs
                .encode(
                    shard_index_bytes.into(),
                    &self.index_shape,
                    &self.options,
                    ctx.resources(),
                )?
                .into_static();
            let new_len = encoded_index.len() as u64;
            let new_state = self.make_state(Some(shard_index), Some(new_len));
            return Ok(Outcome::write(
                [WriteOp::Set(BytePayload::Single(encoded_index))],
                TaskValue::EncodeState(new_state),
            ));
        }

        let shard_index_bytes: CowBytes = transmute_to_bytes(shard_index.as_slice()).into();
        let encoded_index = self
            .codec
            .index_codecs
            .encode(
                shard_index_bytes.into(),
                &self.index_shape,
                &self.options,
                ctx.resources(),
            )?
            .into_static();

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

        if self.mode == PartialWriteMode::ReturnBytes {
            return Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                CowBytes::from(encoded_output),
            ))));
        }

        if rewrite {
            let new_len = encoded_output.len() as u64;
            let new_state = self.make_state(Some(shard_index), Some(new_len));
            return Ok(Outcome::write(
                [WriteOp::Set(BytePayload::Single(CowBytes::from(
                    encoded_output,
                )))],
                TaskValue::EncodeState(new_state),
            ));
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
            let straddling = straddling_ranges_for_subset(&self.chunk_grid, &shard_index, subset)?;
            if straddling.is_empty() {
                let updates = subchunk_updates(
                    &self.chunk_grid,
                    &self.codec.subchunk_shape,
                    indexer.as_indexer(),
                    &bytes,
                    data_type,
                )?;
                let updates_with_existing = updates.into_iter().map(|u| (u, None)).collect();
                return self.encode_and_commit(
                    shard_index,
                    stored_len,
                    updates_with_existing,
                    Vec::new(),
                    ctx,
                );
            }
            let (straddling_indices, byte_ranges): (Vec<u64>, Vec<ByteRange>) =
                straddling.into_iter().unzip();
            let hint = StepHint {
                compute_bytes: bytes.size() as u64,
            };
            let task = Task::read(source, byte_ranges, move |reads, read_ctx| {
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
                let mut fetched: HashMap<u64, CowBytes<'a>> =
                    std::iter::zip(straddling_indices, slices).collect();
                let updates = subchunk_updates(
                    &self.chunk_grid,
                    &self.codec.subchunk_shape,
                    indexer.as_indexer(),
                    &bytes,
                    self.codec.inner_codecs.data_type(),
                )?;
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
                    read_ctx,
                )
            })
            .with_hint(hint);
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
        )?;
        let mut straddling: Vec<(u64, ByteRange)> = Vec::new();
        for update in &updates {
            if !update.fully_covered {
                let idx = usize::try_from(update.subchunk_index)
                    .map_err(|_| shard_index_out_of_bounds())?;
                if let Some((offset, size)) = checked_subchunk_offset_size(&shard_index, idx)? {
                    straddling.push((
                        update.subchunk_index,
                        ByteRange::FromStart(offset, Some(size)),
                    ));
                }
            }
        }
        if straddling.is_empty() {
            let updates_with_existing = updates.into_iter().map(|u| (u, None)).collect();
            return self.encode_and_commit(
                shard_index,
                stored_len,
                updates_with_existing,
                Vec::new(),
                ctx,
            );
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
        let hint = StepHint {
            compute_bytes: bytes.size() as u64,
        };
        let task = Task::read(source, byte_ranges, move |reads, read_ctx| {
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
            let mut fetched: HashMap<u64, CowBytes<'a>> =
                std::iter::zip(straddling_indices, slices).collect();
            let updates_with_existing = owned_updates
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
                read_ctx,
            )
        })
        .with_hint(hint);
        Ok(task.into_outcome())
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
            (Some(raw), None) => {
                let encoded_index =
                    extract_index_slice(raw, self.index_encoded_size, self.codec.index_location)?;
                decode_shard_index(
                    &encoded_index,
                    &self.index_shape,
                    &self.codec.index_codecs,
                    self.codec.index_location,
                    &self.options,
                    ctx.resources(),
                )?
            }
        };

        let updates = subchunk_updates(
            &self.chunk_grid,
            &self.codec.subchunk_shape,
            indexer.as_indexer(),
            &bytes,
            self.codec.inner_codecs.data_type(),
        )?;

        let mut retained: Vec<(u64, Option<CowBytes<'a>>)> = Vec::new();
        let mut updates_with_existing = Vec::with_capacity(updates.len());
        if let Some(raw) = &raw_shard {
            let updated_set: HashSet<usize> = updates
                .iter()
                .map(|u| usize::try_from(u.subchunk_index).map_err(|_| shard_index_out_of_bounds()))
                .collect::<Result<_, _>>()?;
            let num_subchunks = shard_index.len() / 2;
            for subchunk_idx in 0..num_subchunks {
                if !updated_set.contains(&subchunk_idx)
                    && let Some((offset, size)) =
                        checked_subchunk_offset_size(&shard_index, subchunk_idx)?
                {
                    let slice = subchunk_memory_slice(
                        raw,
                        self.index_encoded_size,
                        self.codec.index_location,
                        offset,
                        size,
                    )?;
                    retained.push((subchunk_idx as u64, Some(slice)));
                }
            }
            for update in updates {
                let existing = if update.fully_covered {
                    None
                } else {
                    let subchunk_idx = usize::try_from(update.subchunk_index)
                        .map_err(|_| shard_index_out_of_bounds())?;
                    checked_subchunk_offset_size(&shard_index, subchunk_idx)?
                        .map(|(offset, size)| {
                            subchunk_memory_slice(
                                raw,
                                self.index_encoded_size,
                                self.codec.index_location,
                                offset,
                                size,
                            )
                        })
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

        let index_shape = sharding_index_shape_small(shape, &self.subchunk_shape)?;
        let index_encoded_size = compute_index_encoded_size(&self.index_codecs, &index_shape)?;
        let chunk_grid = subchunk_grid(shape, &self.subchunk_shape)?;
        let num_subchunks = usize::try_from(chunk_grid.grid_shape().iter().product::<u64>())
            .map_err(|_| invalid_shard_index())?;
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
                    move |reads, _ctx| match reads {
                        Reads::Missing => Ok(Outcome::done()),
                        Reads::Present { mut slices, .. } => {
                            let raw = slices.pop().ok_or_else(|| {
                                CodecError::Other(
                                    "driver supplied empty reads for empty shard update"
                                        .to_string(),
                                )
                            })?;
                            Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(raw))))
                        }
                    },
                ));
            }
            return Ok(Task::value(
                state.map_or(TaskValue::None, TaskValue::EncodeState),
            ));
        }

        let plan = ShardEncodePlan {
            codec: self,
            shape: shape.into(),
            chunk_grid,
            index_shape,
            index_encoded_size,
            index_len,
            options: *options,
            mode,
        };

        let hint = StepHint {
            compute_bytes: bytes.size() as u64,
        };

        // Whole-shard overwrite: replace without reading the existing shard or index.
        if indexer.is_whole(shape) {
            return Ok(Task::compute(move |ctx| {
                let omit_empty = plan.mode == PartialWriteMode::ReturnBytes
                    || !plan.options.store_empty_chunks();
                if omit_empty && bytes.is_fill_value(&plan.codec.fill_value) {
                    if plan.mode == PartialWriteMode::ReturnBytes {
                        return Ok(Outcome::done());
                    }
                    let new_state = plan.make_state(None, None);
                    return Ok(Outcome::write(
                        [WriteOp::Erase],
                        TaskValue::EncodeState(new_state),
                    ));
                }
                let empty_index = vec![u64::MAX; plan.index_len];
                plan.finish_full_rewrite(None, Some(empty_index), indexer, bytes, ctx)
            })
            .with_hint(hint));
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
            if let Some((cached_index, _)) = cached {
                match cached_index {
                    None => {
                        return Ok(Task::compute(move |ctx| {
                            let empty_index = vec![u64::MAX; plan.index_len];
                            plan.finish_full_rewrite(None, Some(empty_index), indexer, bytes, ctx)
                        })
                        .with_hint(hint));
                    }
                    Some(idx) => {
                        let needs_read = cached_full_rewrite_needs_read(
                            &plan.chunk_grid,
                            &idx,
                            indexer.as_indexer(),
                        )?;
                        if !needs_read {
                            return Ok(Task::compute(move |ctx| {
                                plan.finish_full_rewrite(None, Some(idx), indexer, bytes, ctx)
                            })
                            .with_hint(hint));
                        }
                        return Ok(Task::read(
                            source,
                            [ByteRange::FromStart(0, None)],
                            move |reads, ctx| {
                                let raw = match reads {
                                    Reads::Missing => None,
                                    Reads::Present { mut slices, .. } => Some(slices.pop().ok_or_else(
                                        || {
                                            CodecError::Other(
                                                "driver supplied empty reads for whole shard rewrite"
                                                    .to_string(),
                                            )
                                        },
                                    )?),
                                };
                                plan.finish_full_rewrite(raw, Some(idx), indexer, bytes, ctx)
                            },
                        )
                        .with_hint(hint));
                    }
                }
            }

            return Ok(Task::read(
                source,
                [ByteRange::FromStart(0, None)],
                move |reads, ctx| {
                    let raw = match reads {
                        Reads::Missing => None,
                        Reads::Present { mut slices, .. } => {
                            Some(slices.pop().ok_or_else(|| {
                                CodecError::Other(
                                    "driver supplied empty reads for whole shard rewrite"
                                        .to_string(),
                                )
                            })?)
                        }
                    };
                    plan.finish_full_rewrite(raw, None, indexer, bytes, ctx)
                },
            )
            .with_hint(hint));
        }

        // PartialAllowed: reuse cached `(shard_index, stored_len)` or read just the index (with
        // metadata-backed `total_size` for trailing indices so zero `size_queries` are issued).
        if let Some((cached_index, stored_len)) = cached {
            let shard_index = cached_index.unwrap_or_else(|| vec![u64::MAX; plan.index_len]);
            return Ok(Task::compute(move |ctx| {
                plan.finish_partial_allowed(source, shard_index, stored_len, indexer, bytes, ctx)
            })
            .with_hint(hint));
        }

        let index_location = plan.codec.index_location;
        let index_byte_range = match index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(plan.index_encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(plan.index_encoded_size),
        };
        let index_source = source.clone();
        let on_index_read = move |reads: Reads<'a>, ctx: &ComputeCtx| {
            let (shard_index, stored_len) = match reads {
                Reads::Missing => (vec![u64::MAX; plan.index_len], None),
                Reads::Present {
                    mut slices,
                    total_size,
                } => {
                    let encoded_index = slices.pop().ok_or_else(|| {
                        CodecError::Other("driver supplied empty reads for shard index".to_string())
                    })?;
                    let shard_index = decode_shard_index(
                        &encoded_index,
                        &plan.index_shape,
                        &plan.codec.index_codecs,
                        plan.codec.index_location,
                        &plan.options,
                        ctx.resources(),
                    )?;
                    (shard_index, total_size)
                }
            };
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
        Ok(task.with_hint(hint))
    }

    /// Plan storing or erasing an already-encoded subchunk at `level` containing `element_indices`
    /// within a shard of `shape`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_store_encoded_subchunk_in_shard<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        level: usize,
        element_indices: &[u64],
        encoded: Option<CowBytes<'a>>,
        mode: PartialWriteMode,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        if !self.has_subchunk_level(level) {
            return Err(CodecError::UnsupportedEncodedSubchunk);
        }
        let subchunk = self.subchunk_at(shape, element_indices)?;
        let index_shape = sharding_index_shape_small(shape, &self.subchunk_shape)?;
        let index_encoded_size = compute_index_encoded_size(&self.index_codecs, &index_shape)?;
        let chunk_grid = subchunk_grid(shape, &self.subchunk_shape)?;
        let num_subchunks = usize::try_from(chunk_grid.grid_shape().iter().product::<u64>())
            .map_err(|_| invalid_shard_index())?;
        let index_len = num_subchunks
            .checked_mul(2)
            .ok_or_else(invalid_shard_index)?;

        let plan = ShardEncodePlan {
            codec: self,
            shape: shape.into(),
            chunk_grid,
            index_shape,
            index_encoded_size,
            index_len,
            options: *options,
            mode,
        };
        let hint = StepHint {
            compute_bytes: encoded.as_ref().map_or(0, |b| b.len() as u64) + plan.index_encoded_size,
        };

        if plan.mode != PartialWriteMode::PartialAllowed {
            return Ok(Task::read(
                source,
                [ByteRange::FromStart(0, None)],
                move |reads, ctx| {
                    let (shard_index, existing_span, mut retained, raw_shard) = match reads {
                        Reads::Missing => {
                            if encoded.is_none() {
                                return Ok(Outcome::done());
                            }
                            (vec![u64::MAX; plan.index_len], None, Vec::new(), None)
                        }
                        Reads::Present { mut slices, .. } => {
                            let raw = slices.pop().ok_or_else(|| {
                                CodecError::Other(
                                    "driver supplied empty reads for whole shard rewrite"
                                        .to_string(),
                                )
                            })?;
                            let encoded_index = extract_index_slice(
                                &raw,
                                plan.index_encoded_size,
                                plan.codec.index_location,
                            )?;
                            let shard_index = decode_shard_index(
                                &encoded_index,
                                &plan.index_shape,
                                &plan.codec.index_codecs,
                                plan.codec.index_location,
                                &plan.options,
                                ctx.resources(),
                            )?;
                            let existing_span =
                                checked_subchunk_offset_size(&shard_index, subchunk.index)?;
                            if existing_span.is_none() && encoded.is_none() {
                                return Ok(if plan.mode == PartialWriteMode::ReturnBytes {
                                    Outcome::Value(TaskValue::Payload(BytePayload::Single(raw)))
                                } else {
                                    Outcome::done()
                                });
                            }
                            let num_subchunks = shard_index.len() / 2;
                            let mut retained = Vec::new();
                            for idx in 0..num_subchunks {
                                if idx != subchunk.index
                                    && let Some((offset, size)) =
                                        checked_subchunk_offset_size(&shard_index, idx)?
                                {
                                    let slice = subchunk_memory_slice(
                                        &raw,
                                        plan.index_encoded_size,
                                        plan.codec.index_location,
                                        offset,
                                        size,
                                    )?;
                                    retained.push((idx as u64, Some(slice)));
                                }
                            }
                            (shard_index, existing_span, retained, Some(raw))
                        }
                    };

                    if level == 0 {
                        retained.push((subchunk.index as u64, encoded));
                        return plan.commit(shard_index, None, retained, ctx);
                    }

                    let inner_source = match (raw_shard.as_ref(), existing_span) {
                        (Some(raw), Some((offset, size))) => ByteSource::memory(
                            subchunk_memory_slice(
                                raw,
                                plan.index_encoded_size,
                                plan.codec.index_location,
                                offset,
                                size,
                            )?,
                        ),
                        _ => ByteSource::missing(),
                    };
                    let inner_task =
                        plan.codec.inner_codecs.clone().plan_store_encoded_subchunk(
                            inner_source,
                            &subchunk.shape,
                            level - 1,
                            &subchunk.element_indices,
                            encoded,
                            PartialWriteMode::ReturnBytes,
                            &plan.options,
                        )?;
                    Ok(inner_task
                        .then(move |val, finish_ctx| {
                            let updated = if matches!(val, TaskValue::None) {
                                None
                            } else if let TaskValue::Payload(payload) = val {
                                Some(payload.into_contiguous())
                            } else {
                                return Err(CodecError::Other(format!(
                                    "nested encoded subchunk update returned unexpected value: {val:?}"
                                )));
                            };
                            retained.push((subchunk.index as u64, updated));
                            plan.commit(shard_index, None, retained, finish_ctx)
                        })
                        .into_outcome())
                },
            )
            .with_hint(hint));
        }

        // PartialAllowed: read only the shard index (with total_size for trailing indexes to
        // preserve no-shrink semantics with zero size queries).
        let index_location = plan.codec.index_location;
        let index_byte_range = match index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(plan.index_encoded_size)),
            ShardingIndexLocation::End => ByteRange::Suffix(plan.index_encoded_size),
        };
        let index_source = source.clone();
        let on_index_read = move |reads: Reads<'a>, ctx: &ComputeCtx| {
            let (shard_index, stored_len, existing_span) = match reads {
                Reads::Missing => {
                    if encoded.is_none() {
                        return Ok(Outcome::done());
                    }
                    (vec![u64::MAX; plan.index_len], None, None)
                }
                Reads::Present {
                    mut slices,
                    total_size,
                } => {
                    let encoded_index = slices.pop().ok_or_else(|| {
                        CodecError::Other("driver supplied empty reads for shard index".to_string())
                    })?;
                    let shard_index = decode_shard_index(
                        &encoded_index,
                        &plan.index_shape,
                        &plan.codec.index_codecs,
                        plan.codec.index_location,
                        &plan.options,
                        ctx.resources(),
                    )?;
                    let existing_span = checked_subchunk_offset_size(&shard_index, subchunk.index)?;
                    if existing_span.is_none() && encoded.is_none() {
                        return Ok(Outcome::done());
                    }
                    (shard_index, total_size, existing_span)
                }
            };

            if level == 0 {
                return plan.commit(
                    shard_index,
                    stored_len,
                    vec![(subchunk.index as u64, encoded)],
                    ctx,
                );
            }

            let inner_source = match existing_span {
                Some((offset, size)) => subchunk_source(
                    &source,
                    plan.index_encoded_size,
                    plan.codec.index_location,
                    offset,
                    size,
                )?,
                None => ByteSource::missing(),
            };
            let inner_task = plan
                .codec
                .inner_codecs
                .clone()
                .plan_store_encoded_subchunk(
                    inner_source,
                    &subchunk.shape,
                    level - 1,
                    &subchunk.element_indices,
                    encoded,
                    PartialWriteMode::ReturnBytes,
                    &plan.options,
                )?;
            Ok(inner_task
                .then(move |val, finish_ctx| {
                    let updated = if matches!(val, TaskValue::None) {
                        None
                    } else if let TaskValue::Payload(payload) = val {
                        Some(payload.into_contiguous())
                    } else {
                        return Err(CodecError::Other(format!(
                            "nested encoded subchunk update returned unexpected value: {val:?}"
                        )));
                    };
                    plan.commit(
                        shard_index,
                        stored_len,
                        vec![(subchunk.index as u64, updated)],
                        finish_ctx,
                    )
                })
                .into_outcome())
        };

        let task = match index_location {
            ShardingIndexLocation::Start => {
                Task::read(index_source, [index_byte_range], on_index_read)
            }
            ShardingIndexLocation::End => {
                Task::read_with_size(index_source, [index_byte_range], on_index_read)
            }
        };
        Ok(task.with_hint(hint))
    }
}
