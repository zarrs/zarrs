//! Sans-I/O task drivers over synchronous and asynchronous byte handles.

mod budget;
mod coalesce;
#[cfg(not(target_arch = "wasm32"))]
mod io_pool;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use io_pool::{ChunkIoProbe, ChunkIoSample, ChunkWork, drive_chunks_on_pool};
#[cfg(target_arch = "wasm32")]
pub(crate) use wasm_chunk_io::{ChunkIoProbe, ChunkIoSample, ChunkWork, drive_chunks_on_pool};
#[cfg(feature = "async")]
mod offload;
mod prefetch;

#[cfg(feature = "async")]
pub use offload::async_drive_offload;
#[cfg(all(feature = "async", not(target_arch = "wasm32")))]
pub(crate) use offload::spawn_on_rayon;
#[cfg(feature = "async")]
pub(crate) use offload::{
    async_drive_offload_plain, async_drive_prepare_then_offload, offload_active, should_offload,
};

use std::ops::ControlFlow;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::array::Resources;
#[cfg(feature = "async")]
use futures::stream::{FuturesOrdered, FuturesUnordered, StreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use smallvec::SmallVec;
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DeferredStep, IndexedTasks, Join, Outcome,
    ReadIntent, Reads, ResolvedRange, Task, TaskStep, TaskValue, WriteOp,
};
use zarrs_codec::stream::BytePayload;
use zarrs_codec::{CodecError, CodecOptions, CowBytes, RecommendedConcurrency};
use zarrs_storage::byte_range::ByteRange;
use zarrs_storage::{
    PartialReadMeta, PartialReadOptions, ReadCoalescing, StorageError, WritePayload,
};

#[cfg(feature = "async")]
use super::{AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits};
use super::{CodecIoError, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits};
use budget::{
    BudgetContext, BudgetPermit, ByteBudget, ChildFinishGuard, estimate_fetch_bytes,
    estimate_ranges_bytes,
};
use coalesce::{
    CoalescedForkGroup, CoalescedRanges, ForkReadCandidate, effective_read_coalescing,
    group_fork_reads, known_range,
};
use prefetch::{DriveState, PrefetchPlan};

use crate::IntoConcurrentLimitIterator;
use crate::array::concurrency::split_resources;

/// External range/size fetch description extracted before any I/O or `.await`.
enum ExternalFetch<'s> {
    /// Fetch a single resolved range without allocating a range vector.
    Single(ResolvedRange),
    /// Fetch multiple ranges directly from an untransformed external source without allocating
    /// intermediate resolved or external range vectors.
    ManyPlain(&'s [ByteRange]),
    /// Fetch coalesced ranges from an untransformed external source, slicing back to `ranges`.
    CoalescedPlain {
        ranges: &'s [ByteRange],
        coalesced: Box<CoalescedRanges>,
    },
    /// Fetch zero or multiple resolved ranges through a windowed/stripped external source.
    Many {
        resolved: Vec<ResolvedRange>,
        ext_ranges: Vec<ByteRange>,
    },
    /// Fetch coalesced ranges through a windowed/stripped external source.
    Coalesced {
        resolved: Vec<ResolvedRange>,
        coalesced: Box<CoalescedRanges>,
    },
    /// Query only existence and total size.
    SizeOnly,
}

/// External fetch work extracted from a read step before any I/O or `.await`.
enum PreparedFetch<'a, 's> {
    /// No external I/O needed; pass these reads directly to the compute continuation.
    Immediate(Reads<'a>),
    /// Fetch from external storage, optionally also resolving the window's logical total size.
    External {
        fetch: ExternalFetch<'s>,
        size_source: Option<&'s ByteSource<'a>>,
    },
}

/// Resolve a `(source, intent)` pair synchronously so no temporary `SmallVec` lives across `.await`.
fn prepare_read_intent<'a, 's>(
    source: Option<&'s ByteSource<'a>>,
    intent: &'s ReadIntent,
    coalescing: Option<ReadCoalescing>,
) -> Result<PreparedFetch<'a, 's>, CodecError> {
    match (source, intent) {
        (_, ReadIntent::None) => Ok(PreparedFetch::Immediate(Reads::Missing)),
        (Some(source), ReadIntent::SizeOnly) => {
            if !source.is_external() {
                return Ok(PreparedFetch::Immediate(source.read_inline(&[], true)?));
            }
            Ok(PreparedFetch::External {
                fetch: ExternalFetch::SizeOnly,
                size_source: Some(source),
            })
        }
        (Some(source), ReadIntent::Ranges(ranges) | ReadIntent::RangesWithSize(ranges)) => {
            let need_size = matches!(intent, ReadIntent::RangesWithSize(_));
            if !source.is_external() {
                return Ok(PreparedFetch::Immediate(
                    source.read_inline(ranges, need_size)?,
                ));
            }
            let size_source = need_size.then_some(source);
            if ranges.is_empty() && need_size {
                return Ok(PreparedFetch::External {
                    fetch: ExternalFetch::SizeOnly,
                    size_source,
                });
            }
            let fetch = match ranges.as_slice() {
                [single] => ExternalFetch::Single(source.resolve_range(*single)?),
                many if source.is_untransformed_external() => {
                    if let Some(plan) = coalescing.and_then(|c| CoalescedRanges::plan(many, c)) {
                        ExternalFetch::CoalescedPlain {
                            ranges: many,
                            coalesced: Box::new(plan),
                        }
                    } else {
                        ExternalFetch::ManyPlain(many)
                    }
                }
                many => {
                    let mut resolved = Vec::with_capacity(many.len());
                    let mut ext_ranges = Vec::with_capacity(many.len());
                    for &range in many {
                        let r = source.resolve_range(range)?;
                        ext_ranges.push(r.external_range());
                        resolved.push(r);
                    }
                    if let Some(plan) =
                        coalescing.and_then(|c| CoalescedRanges::plan(&ext_ranges, c))
                    {
                        ExternalFetch::Coalesced {
                            resolved,
                            coalesced: Box::new(plan),
                        }
                    } else {
                        ExternalFetch::Many {
                            resolved,
                            ext_ranges,
                        }
                    }
                }
            };
            Ok(PreparedFetch::External { fetch, size_source })
        }
        (None, ReadIntent::Ranges(_) | ReadIntent::RangesWithSize(_) | ReadIntent::SizeOnly) => {
            Err(CodecError::Other(
                "deferred range step has no byte source".to_string(),
            ))
        }
        (_, _) => Err(CodecError::Other("unsupported read intent".to_string())),
    }
}

/// Resolve a deferred step's read intent synchronously so no temporary `SmallVec` lives across `.await`.
fn prepare_step<'a, 's>(
    step: &'s DeferredStep<'a>,
    coalescing: Option<ReadCoalescing>,
) -> Result<PreparedFetch<'a, 's>, CodecError> {
    prepare_read_intent(step.source(), step.intent(), coalescing)
}

/// Validate and wrap a single fetched byte slice outside of any `async` state machine.
fn finish_single<'a>(
    resolved: ResolvedRange,
    raw: Option<CowBytes<'_>>,
) -> Result<Reads<'a>, CodecError> {
    match raw {
        None => Ok(Reads::Missing),
        Some(bytes) => {
            let finished = resolved.finish(bytes.into_static())?;
            Ok(Reads::present(SmallVec::from_buf([finished])))
        }
    }
}

/// Validate and wrap multiple fetched byte slices for an untransformed external source,
/// reusing the returned `Vec` allocation via `SmallVec::from_vec`.
fn finish_many_plain<'a>(
    ranges: &[ByteRange],
    raw: Option<Vec<CowBytes<'_>>>,
) -> Result<Reads<'a>, CodecError> {
    let Some(raw) = raw else {
        return Ok(Reads::Missing);
    };
    if raw.len() != ranges.len() {
        return Err(CodecError::Other(format!(
            "storage returned {} byte ranges, expected {}",
            raw.len(),
            ranges.len()
        )));
    }
    for (&range, bytes) in std::iter::zip(ranges, &raw) {
        if let ByteRange::FromStart(_, Some(expected)) | ByteRange::Suffix(expected) = range {
            let len = bytes.len() as u64;
            if len != expected {
                return Err(CodecError::Other(format!(
                    "expected {expected} bytes when reading byte range {range}, got {len}"
                )));
            }
        }
    }
    let static_slices: Vec<CowBytes<'a>> = raw.into_iter().map(CowBytes::into_static).collect();
    Ok(Reads::present(SmallVec::from_vec(static_slices)))
}

/// Validate and wrap multiple fetched byte slices outside of any `async` state machine.
fn finish_many<'a>(
    resolved: &[ResolvedRange],
    raw: Option<Vec<CowBytes<'_>>>,
) -> Result<Reads<'a>, CodecError> {
    let Some(raw) = raw else {
        return Ok(Reads::Missing);
    };
    if raw.len() != resolved.len() {
        return Err(CodecError::Other(format!(
            "storage returned {} byte ranges, expected {}",
            raw.len(),
            resolved.len()
        )));
    }
    let mut slices = SmallVec::with_capacity(resolved.len());
    for (r, bytes) in std::iter::zip(resolved, raw) {
        slices.push(r.finish(bytes.into_static())?);
    }
    Ok(Reads::present(slices))
}

/// Attach a resolved logical `total_size` to `reads` if present.
fn attach_total_size<'a>(
    reads: Reads<'a>,
    source: &ByteSource<'_>,
    root_size: Option<u64>,
) -> Result<Reads<'a>, CodecError> {
    match reads {
        Reads::Missing => Ok(Reads::Missing),
        Reads::Present { slices, .. } => {
            let total_size = match root_size {
                Some(sz) => Some(source.resolve_total_size(sz)?),
                None => None,
            };
            Ok(Reads::present_with_size(slices, total_size))
        }
    }
}

/// Infer the root object's total size if any requested external range read the entire object.
fn inferred_full_read_size(ranges: &[ByteRange], raw: &[CowBytes<'_>]) -> Option<u64> {
    std::iter::zip(ranges, raw)
        .find(|(range, _)| **range == ByteRange::FromStart(0, None))
        .map(|(_, bytes)| bytes.len() as u64)
}

/// Convert a codec [`BytePayload`] into a storage [`WritePayload`] without copying.
pub(crate) fn byte_payload_to_write_payload(payload: BytePayload<'_>) -> WritePayload<'_> {
    match payload {
        BytePayload::Single(bytes) => WritePayload::Single(bytes),
        BytePayload::Vectored(parts) => WritePayload::Vectored(parts),
    }
}

/// Apply ordered [`WriteOp`]s synchronously against `handle`.
fn sync_apply_write_ops<H: SyncBytesPartialEncoderTraits + ?Sized>(
    ops: SmallVec<[WriteOp<'_>; 1]>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    for op in ops {
        match op {
            WriteOp::Set(payload) => {
                handle.encode_payload(
                    byte_payload_to_write_payload(payload),
                    options,
                    resources,
                )?;
            }
            WriteOp::SetPartial(offset_values) => {
                if !offset_values.is_empty() {
                    handle.partial_encode_many(
                        Box::new(offset_values.into_iter()),
                        options,
                        resources,
                    )?;
                }
            }
            WriteOp::Erase => handle.erase()?,
            _ => {
                return Err(CodecError::Other("unsupported write operation".to_string()).into());
            }
        }
    }
    Ok(())
}

/// Apply ordered [`WriteOp`]s asynchronously against `handle`.
#[cfg(feature = "async")]
async fn async_apply_write_ops<H: AsyncBytesPartialEncoderTraits + ?Sized>(
    ops: SmallVec<[WriteOp<'_>; 1]>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    for op in ops {
        match op {
            WriteOp::Set(payload) => {
                handle
                    .encode_payload(byte_payload_to_write_payload(payload), options, resources)
                    .await?;
            }
            WriteOp::SetPartial(offset_values) => {
                if !offset_values.is_empty() {
                    handle
                        .partial_encode_many(
                            Box::new(offset_values.into_iter()),
                            options,
                            resources,
                        )
                        .await?;
                }
            }
            WriteOp::Erase => handle.erase().await?,
            _ => {
                return Err(CodecError::Other("unsupported write operation".to_string()).into());
            }
        }
    }
    Ok(())
}

/// Split concurrency resources between a fork of `len` children and each child's inner compute.
fn split_fork_resources(
    len: usize,
    child_concurrency: &RecommendedConcurrency,
    resources: &Resources,
) -> (usize, Resources) {
    let (outer, inner) = split_resources(
        resources,
        &RecommendedConcurrency::new_maximum(len.max(1)),
        child_concurrency,
    );
    (outer.max(1), inner)
}

/// Effective concurrent I/O limit for `len` items given `resources.io_target()`.
fn effective_io_limit(len: usize, resources: &Resources) -> usize {
    io_limit(len, resources.io_target())
}

/// Effective concurrent I/O limit for `len` items given `io_target` (`0` = unlimited).
#[inline]
fn io_limit(len: usize, io_target: usize) -> usize {
    match io_target {
        0 => len.max(1),
        target => target.min(len).max(1),
    }
}

/// Return `inner` with its `io_target` divided across `outer` concurrent branches.
fn with_split_io_target(mut inner: Resources, parent_io_target: usize, outer: usize) -> Resources {
    let inner_io = match parent_io_target {
        0 => 0,
        target => (target / outer.max(1)).max(1),
    };
    inner.set_io_target(inner_io);
    inner
}

/// Maximum zero-cost planning hops followed when exposing external reads for fork coalescing.
const MAX_COALESCE_PLAN_HOPS: usize = 8;

/// Advance zero-cost planning hops (`Outcome::Next` or `ReadIntent::None` steps with
/// `compute_bytes == 0`) up to `MAX_COALESCE_PLAN_HOPS` times so underlying external reads can be
/// coalesced across fork siblings (e.g. `crc32c`-framed or partial subchunks).
fn advance_planning_step<'a>(
    mut step: TaskStep<'a>,
    ctx: &ComputeCtx,
) -> Result<TaskStep<'a>, CodecError> {
    for _ in 0..MAX_COALESCE_PLAN_HOPS {
        match step {
            TaskStep::Ready(Outcome::Next(next)) => {
                step = next.into_step();
            }
            TaskStep::Deferred(deferred)
                if matches!(deferred.intent(), ReadIntent::None)
                    && deferred.hint().compute_bytes == 0 =>
            {
                let outcome = deferred.run(Reads::Missing, ctx)?;
                step = TaskStep::Ready(outcome);
            }
            other @ (TaskStep::Ready(_) | TaskStep::Deferred(_)) => return Ok(other),
        }
    }
    Ok(step)
}

/// Resolve a deferred step's external ranges if they are non-empty and all bounded (coalescable).
fn extract_coalescable_ranges(
    step: &DeferredStep<'_>,
) -> Result<Option<SmallVec<[ResolvedRange; 1]>>, CodecError> {
    match (step.source(), step.intent()) {
        (Some(source), ReadIntent::Ranges(ranges))
            if source.is_external() && !ranges.is_empty() =>
        {
            let mut resolved: SmallVec<[ResolvedRange; 1]> = SmallVec::with_capacity(ranges.len());
            let mut all_coalescable = true;
            for &range in ranges {
                let r = source.resolve_range(range)?;
                if known_range(r.external_range()).is_none() {
                    all_coalescable = false;
                }
                resolved.push(r);
            }
            Ok(all_coalescable.then_some(resolved))
        }
        _ => Ok(None),
    }
}

/// How a coalesced `Children::Indexed` fork member runs its compute step once reads arrive.
enum CoalescedIndexedMember<'a> {
    /// Invoke `indexed.compute(child_idx, reads, ctx)`.
    Indexed {
        child_idx: usize,
        #[cfg_attr(
            not(all(feature = "async", not(target_arch = "wasm32"))),
            allow(dead_code)
        )]
        hint: zarrs_codec::plan::StepHint,
    },
    /// Invoke `step.run(reads, ctx)` produced by advancing a zero-cost planning hop.
    Step {
        child_idx: usize,
        step: DeferredStep<'a>,
    },
}

/// Planned work unit for a coalesced `Children::Indexed` fork.
enum IndexedForkWork<'a> {
    /// One or more child reads coalesced into a single storage fetch.
    Group {
        group: CoalescedForkGroup,
        members: SmallVec<[CoalescedIndexedMember<'a>; 1]>,
    },
    /// A non-coalesced child step (compute, inline source, size-aware, or unbounded read).
    SingleChild {
        child_idx: usize,
        step: ChildStep<'a>,
    },
    /// A non-coalesced task step produced by advancing a planning hop.
    SingleTask {
        child_idx: usize,
        step: TaskStep<'a>,
    },
}

/// Planned work unit for a coalesced `Children::Tasks` fork.
enum TaskForkWork<'a> {
    /// One or more deferred task reads coalesced into a single storage fetch.
    Group {
        group: CoalescedForkGroup,
        steps: SmallVec<[(usize, DeferredStep<'a>); 1]>,
    },
    /// A non-coalesced task step.
    Single {
        child_idx: usize,
        step: TaskStep<'a>,
    },
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> From<TaskForkWork<'a>> for IndexedForkWork<'a> {
    fn from(work: TaskForkWork<'a>) -> Self {
        match work {
            TaskForkWork::Single { child_idx, step } => Self::SingleTask { child_idx, step },
            TaskForkWork::Group { group, steps } => Self::Group {
                group,
                members: steps
                    .into_iter()
                    .map(|(child_idx, step)| CoalescedIndexedMember::Step { child_idx, step })
                    .collect(),
            },
        }
    }
}

/// Partition `indexed`'s `0..indexed.len()` children into coalesced fetch groups and uncoalesced
/// single steps.
fn plan_fork_indexed<'a>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    coalescing: ReadCoalescing,
    ctx: &ComputeCtx,
    state: &DriveState,
) -> Result<Vec<IndexedForkWork<'a>>, CodecError> {
    let len = indexed.len();
    let mut member_slots: Vec<Option<CoalescedIndexedMember<'a>>> = Vec::with_capacity(len);
    let mut candidates = Vec::with_capacity(len);
    let mut work = Vec::new();

    for child_idx in 0..len {
        match indexed.step(child_idx)? {
            ChildStep::Skip => {}
            ChildStep::Compute { hint } if hint.compute_bytes == 0 => {
                let outcome = indexed.compute(child_idx, Reads::Missing, ctx)?;
                match advance_planning_step(TaskStep::Ready(outcome), ctx)? {
                    TaskStep::Deferred(deferred) => {
                        if let Some(resolved) = extract_coalescable_ranges(&deferred)?
                            && !state.covers_all_resolved(&resolved)
                        {
                            let cand_idx = member_slots.len();
                            member_slots.push(Some(CoalescedIndexedMember::Step {
                                child_idx,
                                step: deferred,
                            }));
                            candidates.push(ForkReadCandidate {
                                candidate_idx: cand_idx,
                                resolved,
                            });
                        } else {
                            work.push(IndexedForkWork::SingleTask {
                                child_idx,
                                step: TaskStep::Deferred(deferred),
                            });
                        }
                    }
                    other => {
                        work.push(IndexedForkWork::SingleTask {
                            child_idx,
                            step: other,
                        });
                    }
                }
            }
            ChildStep::Read {
                source,
                intent: ReadIntent::Ranges(ranges),
                hint,
            } if source.is_external() && !ranges.is_empty() => {
                let mut resolved: SmallVec<[ResolvedRange; 1]> =
                    SmallVec::with_capacity(ranges.len());
                let mut all_coalescable = true;
                for &range in &ranges {
                    let r = source.resolve_range(range)?;
                    if known_range(r.external_range()).is_none() {
                        all_coalescable = false;
                    }
                    resolved.push(r);
                }
                if all_coalescable && !state.covers_all_resolved(&resolved) {
                    let cand_idx = member_slots.len();
                    member_slots.push(Some(CoalescedIndexedMember::Indexed { child_idx, hint }));
                    candidates.push(ForkReadCandidate {
                        candidate_idx: cand_idx,
                        resolved,
                    });
                } else {
                    work.push(IndexedForkWork::SingleChild {
                        child_idx,
                        step: ChildStep::Read {
                            source,
                            intent: ReadIntent::Ranges(ranges),
                            hint,
                        },
                    });
                }
            }
            step @ (ChildStep::Compute { .. } | ChildStep::Read { .. }) => {
                work.push(IndexedForkWork::SingleChild { child_idx, step });
            }
        }
    }

    let groups = group_fork_reads(candidates, coalescing);
    work.reserve(groups.len());
    for group in groups {
        let mut members = SmallVec::with_capacity(group.member_indices().size_hint().0);
        for cand_idx in group.member_indices() {
            let Some(member) = member_slots.get_mut(cand_idx).and_then(Option::take) else {
                return Err(CodecError::Other(
                    "coalesced fork group referenced duplicate or missing child".to_string(),
                ));
            };
            members.push(member);
        }
        work.push(IndexedForkWork::Group { group, members });
    }
    Ok(work)
}

/// Partition `tasks` into coalesced fetch groups and uncoalesced single steps.
fn plan_fork_tasks<'a>(
    tasks: Vec<Task<'a>>,
    coalescing: ReadCoalescing,
    ctx: &ComputeCtx,
    state: &DriveState,
) -> Result<Vec<TaskForkWork<'a>>, CodecError> {
    let mut coalescable_steps: Vec<Option<(usize, DeferredStep<'a>)>> = Vec::new();
    let mut candidates = Vec::new();
    let mut work = Vec::new();

    for (child_idx, task) in tasks.into_iter().enumerate() {
        match advance_planning_step(task.into_step(), ctx)? {
            TaskStep::Ready(outcome) => {
                work.push(TaskForkWork::Single {
                    child_idx,
                    step: TaskStep::Ready(outcome),
                });
            }
            TaskStep::Deferred(step) => {
                if let Some(resolved) = extract_coalescable_ranges(&step)?
                    && !state.covers_all_resolved(&resolved)
                {
                    let cand_idx = coalescable_steps.len();
                    coalescable_steps.push(Some((child_idx, step)));
                    candidates.push(ForkReadCandidate {
                        candidate_idx: cand_idx,
                        resolved,
                    });
                } else {
                    work.push(TaskForkWork::Single {
                        child_idx,
                        step: TaskStep::Deferred(step),
                    });
                }
            }
        }
    }

    let groups = group_fork_reads(candidates, coalescing);
    work.reserve(groups.len());
    for group in groups {
        let mut steps = SmallVec::with_capacity(group.member_indices().size_hint().0);
        for cand_idx in group.member_indices() {
            let Some(entry) = coalescable_steps.get_mut(cand_idx).and_then(Option::take) else {
                return Err(CodecError::Other(
                    "coalesced fork group referenced duplicate or missing task".to_string(),
                ));
            };
            steps.push(entry);
        }
        work.push(TaskForkWork::Group { group, steps });
    }
    Ok(work)
}

/// Reassemble out-of-order `(child_idx, TaskValue)` batches into index order (`0..len`).
fn collect_indexed_values<'a>(
    len: usize,
    batches: Vec<SmallVec<[(usize, TaskValue<'a>); 1]>>,
) -> Vec<TaskValue<'a>> {
    let mut out: Vec<TaskValue<'a>> = (0..len).map(|_| TaskValue::None).collect();
    for batch in batches {
        for (idx, value) in batch {
            if let Some(slot) = out.get_mut(idx) {
                *slot = value;
            }
        }
    }
    out
}

/// Convert a step or join [`Outcome`] into either a terminal [`TaskValue`] or the next [`Task`].
fn outcome_step<'a>(
    outcome: Outcome<'a>,
) -> Result<ControlFlow<TaskValue<'a>, Task<'a>>, CodecError> {
    match outcome {
        Outcome::Value(value) => Ok(ControlFlow::Break(value)),
        Outcome::Next(next) => Ok(ControlFlow::Continue(*next)),
        Outcome::Fork { children, join } => Ok(ControlFlow::Continue(Task::ready(Outcome::Fork {
            children,
            join,
        }))),
        Outcome::Write { ops, then } => Ok(ControlFlow::Continue(Task::ready(Outcome::Write {
            ops,
            then,
        }))),
        _ => Err(CodecError::Other("unsupported task outcome".to_string())),
    }
}

/// Apply an optional [`Join`] after all children have completed and been dropped.
fn apply_join<'a>(
    join: Option<Join<'a>>,
    values: Option<Vec<TaskValue<'a>>>,
    ctx: &ComputeCtx,
) -> Result<Outcome<'a>, CodecError> {
    match join {
        None => Ok(Outcome::done()),
        Some(Join::Collect(j)) => j.call(values.unwrap_or_default(), ctx),
        Some(Join::Then(j)) => j.call(ctx),
    }
}

/// Fetch one or more external ranges synchronously, passing `if_match` when pinned in `state`.
fn sync_fetch_range_slice<'b, H: SyncBytesPartialDecoderTraits + ?Sized>(
    ranges: &[ByteRange],
    input: &'b H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
) -> Result<Option<SmallVec<[CowBytes<'b>; 1]>>, CodecIoError> {
    sampled_io(state, resources, || {
        if state.if_match().is_some() {
            let read_options = state.read_options();
            return Ok(input
                .partial_decode_many_with_meta(
                    Box::new(ranges.iter().copied()),
                    options,
                    resources,
                    &read_options,
                )?
                .map(|(raw, _)| SmallVec::from_vec(raw)));
        }
        if let [single] = ranges {
            Ok(input
                .partial_decode(*single, options, resources)?
                .map(|b| SmallVec::from_buf([b])))
        } else {
            Ok(input
                .partial_decode_many(Box::new(ranges.iter().copied()), options, resources)?
                .map(SmallVec::from_vec))
        }
    })
}

/// Start timing a blocking storage request when this drive has no latency sample yet and sync I/O
/// pool dispatch is latency-gated.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn start_io_sample(state: &DriveState, resources: &Resources) -> Option<std::time::Instant> {
    (state.measured_io_ns().is_none()
        && resources
            .sync_io_pool_threshold()
            .is_some_and(|threshold| !threshold.is_zero()))
    .then(std::time::Instant::now)
}

/// Record the latency of a successful request started with [`start_io_sample`].
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn finish_io_sample<T, E>(
    state: &DriveState,
    sample: Option<std::time::Instant>,
    res: &Result<T, E>,
) {
    if let Some(start) = sample
        && res.is_ok()
    {
        state.record_io_duration(start.elapsed());
    }
}

/// Run a blocking storage `request`, sampling its latency (see [`start_io_sample`]).
#[inline]
fn sampled_io<T, E>(
    state: &DriveState,
    resources: &Resources,
    request: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sample = start_io_sample(state, resources);
        let res = request();
        finish_io_sample(state, sample, &res);
        res
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (state, resources);
        request()
    }
}

/// Extract the single byte slice expected from a 1-range `partial_decode_many_with_meta` response.
fn pop_single_raw_slice<'a>(mut raw: Vec<CowBytes<'a>>) -> Result<CowBytes<'a>, CodecError> {
    match raw.pop() {
        Some(bytes) if raw.is_empty() => Ok(bytes),
        other => {
            let count = raw.len() + usize::from(other.is_some());
            Err(CodecError::Other(format!(
                "storage returned {count} byte ranges, expected 1"
            )))
        }
    }
}

/// Execute a metadata-aware or conditional [`ExternalFetch`] synchronously against `input`,
/// returning both the resolved [`Reads`] and any [`PartialReadMeta`] reported by storage.
#[inline(never)]
fn sync_fetch_meta<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    read_options: PartialReadOptions<'_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(Reads<'a>, Option<PartialReadMeta>), CodecIoError> {
    match fetch {
        ExternalFetch::SizeOnly => {
            let Some(size_source) = size_source else {
                return Err(
                    CodecError::Other("size-only fetch missing byte source".to_string()).into(),
                );
            };
            match input.size()? {
                None => Ok((Reads::Missing, None)),
                Some(root_size) => Ok((
                    Reads::present_with_size(
                        SmallVec::new(),
                        Some(size_source.resolve_total_size(root_size)?),
                    ),
                    None,
                )),
            }
        }
        ExternalFetch::Single(resolved) => {
            let ext_range = resolved.external_range();
            let Some((raw, meta)) = input.partial_decode_many_with_meta(
                Box::new([ext_range].into_iter()),
                options,
                resources,
                &read_options,
            )?
            else {
                return Ok((Reads::Missing, None));
            };
            let bytes = pop_single_raw_slice(raw)?;
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None if ext_range == ByteRange::FromStart(0, None) => Some(bytes.len() as u64),
                    None => input.size()?,
                }
            } else {
                None
            };
            let reads = finish_single(resolved, Some(bytes))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::ManyPlain(ranges) => {
            let Some((raw, meta)) = input.partial_decode_many_with_meta(
                Box::new(ranges.iter().copied()),
                options,
                resources,
                &read_options,
            )?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size()?,
                    },
                }
            } else {
                None
            };
            let reads = finish_many_plain(ranges, Some(raw))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::CoalescedPlain { ranges, coalesced } => {
            let Some((raw, meta)) = input.partial_decode_many_with_meta(
                Box::new(coalesced.fetch_ranges.iter().copied()),
                options,
                resources,
                &read_options,
            )?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&coalesced.fetch_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size()?,
                    },
                }
            } else {
                None
            };
            let extracted = coalesced.extract(Some(SmallVec::from_vec(raw)))?;
            let reads = finish_many_plain(ranges, extracted)?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::Many {
            resolved,
            ext_ranges,
        } => {
            let Some((raw, meta)) = input.partial_decode_many_with_meta(
                Box::new(ext_ranges.iter().copied()),
                options,
                resources,
                &read_options,
            )?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&ext_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size()?,
                    },
                }
            } else {
                None
            };
            let reads = finish_many(&resolved, Some(raw))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::Coalesced {
            resolved,
            coalesced,
        } => {
            let Some((raw, meta)) = input.partial_decode_many_with_meta(
                Box::new(coalesced.fetch_ranges.iter().copied()),
                options,
                resources,
                &read_options,
            )?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&coalesced.fetch_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size()?,
                    },
                }
            } else {
                None
            };
            let extracted = coalesced.extract(Some(SmallVec::from_vec(raw)))?;
            let reads = finish_many(&resolved, extracted)?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
    }
}

/// Execute a speculative header/footer prefetch synchronously, falling back to a whole-object read
/// if the store rejects a widened range larger than the object with `InvalidByteRangeError`.
#[inline(never)]
fn sync_fetch_prefetch<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    resolved: ResolvedRange,
    plan: PrefetchPlan,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    let read_options = PartialReadOptions::default();
    let (raw_opt, was_full_fallback) = match input.partial_decode_many_with_meta(
        Box::new([plan.fetch_range].into_iter()),
        options,
        resources,
        &read_options,
    ) {
        Ok(res) => (res, false),
        Err(StorageError::InvalidByteRangeError(_)) => (
            input.partial_decode_many_with_meta(
                Box::new([ByteRange::FromStart(0, None)].into_iter()),
                options,
                resources,
                &read_options,
            )?,
            true,
        ),
        Err(err) => return Err(err.into()),
    };
    let Some((raw, meta)) = raw_opt else {
        state.mark_initial_read_done();
        return Ok(Reads::Missing);
    };
    let bytes = pop_single_raw_slice(raw)?;
    let (req_slice, total_size) = state.finish_prefetch(plan, bytes, &meta, was_full_fallback)?;
    let reads = finish_single(resolved, Some(req_slice))?;
    if let Some(src) = size_source {
        let root_size = match total_size {
            Some(sz) => Some(sz),
            None => input.size()?,
        };
        Ok(attach_total_size(reads, src, root_size)?)
    } else {
        Ok(reads)
    }
}

/// Execute a [`PreparedFetch`] synchronously without prefetch or conditional-read state.
fn sync_fetch_plain<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    let inactive = DriveState::default();
    match prepared {
        PreparedFetch::Immediate(reads) => Ok(reads),
        PreparedFetch::External {
            fetch,
            size_source: None,
        } => match fetch {
            ExternalFetch::Single(resolved) => {
                let raw = input.partial_decode(resolved.external_range(), options, resources)?;
                Ok(finish_single(resolved, raw)?)
            }
            ExternalFetch::ManyPlain(ranges) => {
                let raw = input.partial_decode_many(
                    Box::new(ranges.iter().copied()),
                    options,
                    resources,
                )?;
                Ok(finish_many_plain(ranges, raw)?)
            }
            ExternalFetch::CoalescedPlain { ranges, coalesced } => {
                let raw = sync_fetch_range_slice(
                    &coalesced.fetch_ranges,
                    input,
                    options,
                    resources,
                    &inactive,
                )?;
                let extracted = coalesced.extract(raw)?;
                Ok(finish_many_plain(ranges, extracted)?)
            }
            ExternalFetch::Many {
                resolved,
                ext_ranges,
            } => {
                let raw = input.partial_decode_many(
                    Box::new(ext_ranges.into_iter()),
                    options,
                    resources,
                )?;
                Ok(finish_many(&resolved, raw)?)
            }
            ExternalFetch::Coalesced {
                resolved,
                coalesced,
            } => {
                let raw = sync_fetch_range_slice(
                    &coalesced.fetch_ranges,
                    input,
                    options,
                    resources,
                    &inactive,
                )?;
                let extracted = coalesced.extract(raw)?;
                Ok(finish_many(&resolved, extracted)?)
            }
            ExternalFetch::SizeOnly => {
                Err(CodecError::Other("size-only fetch missing byte source".to_string()).into())
            }
        },
        PreparedFetch::External {
            fetch,
            size_source: Some(size_source),
        } => Ok(sync_fetch_meta(
            fetch,
            Some(size_source),
            PartialReadOptions::default(),
            input,
            options,
            resources,
        )?
        .0),
    }
}

/// Execute a [`PreparedFetch`] synchronously on the sequential root loop, updating `state` on the
/// initial read (prefetch window, conditional `if_match` version token, and initial I/O latency
/// sample for adaptive sync I/O pool dispatch).
fn sync_fetch_root<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    if state.is_inactive() {
        if !matches!(prepared, PreparedFetch::External { .. }) {
            return sync_fetch_plain(prepared, input, options, resources);
        }
        return sampled_io(state, resources, || {
            sync_fetch_plain(prepared, input, options, resources)
        });
    }
    let PreparedFetch::External { fetch, size_source } = prepared else {
        return sync_fetch_plain(prepared, input, options, resources);
    };
    if let Some(reads) = state.try_serve_fetch(&fetch, size_source)? {
        return Ok(reads);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let sample = start_io_sample(state, resources);
    let res = if let ExternalFetch::Single(resolved) = &fetch
        && let Some(plan) = state.plan_initial_prefetch(resolved.external_range())
    {
        let ExternalFetch::Single(resolved) = fetch else {
            return Err(CodecError::Other("expected single fetch for prefetch".to_string()).into());
        };
        sync_fetch_prefetch(
            resolved,
            plan,
            size_source,
            input,
            options,
            resources,
            state,
        )
    } else if state.should_capture_version() || state.if_match().is_some() || size_source.is_some()
    {
        let (reads, meta) = sync_fetch_meta(
            fetch,
            size_source,
            state.read_options(),
            input,
            options,
            resources,
        )?;
        if let Some(meta) = meta {
            state.record_meta(&meta);
        } else {
            state.mark_initial_read_done();
        }
        Ok(reads)
    } else {
        state.mark_initial_read_done();
        sync_fetch_plain(
            PreparedFetch::External { fetch, size_source },
            input,
            options,
            resources,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    finish_io_sample(state, sample, &res);
    res
}

/// Execute an external [`ExternalFetch`] synchronously using shared read-only `state` without
/// acquiring a [`ByteBudget`] permit (used by both [`sync_fetch_shared`] and `IoPool` workers).
fn sync_fetch_shared_external<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    sampled_io(state, resources, || {
        if !state.is_inactive() && (state.if_match().is_some() || size_source.is_some()) {
            Ok(sync_fetch_meta(
                fetch,
                size_source,
                state.read_options(),
                input,
                options,
                resources,
            )?
            .0)
        } else {
            sync_fetch_plain(
                PreparedFetch::External { fetch, size_source },
                input,
                options,
                resources,
            )
        }
    })
}

/// Execute a [`PreparedFetch`] synchronously with shared read-only `state` (inside forks / nested
/// tasks), serving hits from any prefetched window, gating external fetches with `budget`, and
/// passing `if_match` on storage reads.
fn sync_fetch_shared<'a, 'b, H: SyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: BudgetContext<'b>,
) -> Result<(Reads<'a>, BudgetPermit<'b>), CodecIoError> {
    let PreparedFetch::External { fetch, size_source } = prepared else {
        return Ok((
            sync_fetch_plain(prepared, input, options, resources)?,
            BudgetPermit::empty(),
        ));
    };
    if !state.is_inactive()
        && let Some(reads) = state.try_serve_fetch(&fetch, size_source)?
    {
        return Ok((reads, BudgetPermit::empty()));
    }
    let permit = match budget.limit() {
        Some(limit) => budget.acquire_sync(estimate_fetch_bytes(&fetch, limit)),
        None => BudgetPermit::empty(),
    };
    let reads = sync_fetch_shared_external(fetch, size_source, input, options, resources, state)?;
    Ok((reads, permit))
}

/// Drive a pre-extracted [`TaskStep`] synchronously to completion.
fn drive_task_step_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    step: TaskStep<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    coalescing: Option<ReadCoalescing>,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let outcome = match step {
        TaskStep::Ready(outcome) => outcome,
        TaskStep::Deferred(step) => {
            let (reads, permit) = sync_fetch_shared(
                prepare_step(&step, coalescing)?,
                input,
                options,
                resources,
                state,
                budget,
            )?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            let out = step.run(reads, &ctx)?;
            if permit.is_active() {
                budget = budget.into_nested();
            }
            drop(permit);
            out
        }
    };
    finish_outcome_sync(outcome, input, options, resources, state, budget)
}

/// Execute an already-obtained [`ChildStep`] of an [`IndexedTasks`] synchronously.
#[expect(clippy::too_many_arguments)]
fn drive_indexed_step_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    step: ChildStep<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    coalescing: Option<ReadCoalescing>,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let outcome = match step {
        ChildStep::Skip => return Ok(TaskValue::None),
        ChildStep::Compute { .. } => {
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, Reads::Missing, &ctx)?
        }
        ChildStep::Read { source, intent, .. } => {
            let prepared = prepare_read_intent(Some(&source), &intent, coalescing)?;
            let (reads, permit) =
                sync_fetch_shared(prepared, input, options, resources, state, budget)?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            let out = indexed.compute(index, reads, &ctx)?;
            if permit.is_active() {
                budget = budget.into_nested();
            }
            drop(permit);
            out
        }
    };
    finish_outcome_sync(outcome, input, options, resources, state, budget)
}

/// Execute one child of an [`IndexedTasks`] synchronously.
#[expect(clippy::too_many_arguments)]
fn drive_indexed_child_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    coalescing: Option<ReadCoalescing>,
    state: &DriveState,
    budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let step = indexed.step(index)?;
    drive_indexed_step_sync(
        indexed, index, step, input, options, resources, coalescing, state, budget,
    )
}

/// Drive `outcome` to its terminal [`TaskValue`], continuing any follow-up task synchronously.
#[inline]
fn finish_outcome_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    outcome: Outcome<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => {
            drive_with_state(next, input, options, resources, state, budget)
        }
    }
}

/// Compute one coalesced fork member from its split reads and drive it to completion.
#[expect(clippy::too_many_arguments)]
fn run_coalesced_member_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: Option<&(dyn IndexedTasks<'a> + 'a)>,
    member: CoalescedIndexedMember<'a>,
    reads: Reads<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: BudgetContext<'_>,
) -> Result<(usize, TaskValue<'a>), CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let (child_idx, outcome) = match member {
        CoalescedIndexedMember::Indexed { child_idx, .. } => {
            let Some(indexed) = indexed else {
                return Err(CodecError::Other(
                    "indexed fork member without indexed tasks".to_string(),
                )
                .into());
            };
            (child_idx, indexed.compute(child_idx, reads, &ctx)?)
        }
        CoalescedIndexedMember::Step { child_idx, step } => (child_idx, step.run(reads, &ctx)?),
    };
    let value = finish_outcome_sync(outcome, input, options, resources, state, budget)?;
    Ok((child_idx, value))
}

/// Run a coalesced fetch group's members over their split reads, up to `member_outer` at a time.
fn run_group_members_sync<'a, M: zarrs_storage::MaybeSend>(
    members: SmallVec<[M; 1]>,
    member_reads: SmallVec<[(usize, Reads<'a>); 1]>,
    member_outer: usize,
    wants_values: bool,
    run_member: impl Fn(M, Reads<'a>) -> Result<(usize, TaskValue<'a>), CodecIoError>
    + zarrs_storage::MaybeSend
    + zarrs_storage::MaybeSync,
) -> Result<SmallVec<[(usize, TaskValue<'a>); 1]>, CodecIoError> {
    let run = |(member, (_cand_idx, reads)): (M, (usize, Reads<'a>))| run_member(member, reads);
    if member_outer <= 1 || members.len() <= 1 {
        let mut pairs = std::iter::zip(members, member_reads);
        if wants_values {
            pairs.map(run).collect()
        } else {
            pairs.try_for_each(|pair| run(pair).map(|_| ()))?;
            Ok(SmallVec::new())
        }
    } else {
        let pairs: Vec<_> = std::iter::zip(members, member_reads).collect();
        if wants_values {
            let values = pairs
                .concurrent_limit(member_outer)
                .map(run)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(SmallVec::from_vec(values))
        } else {
            pairs
                .concurrent_limit(member_outer)
                .try_for_each(|pair| run(pair).map(|_| ()))?;
            Ok(SmallVec::new())
        }
    }
}

/// Merge `prefix` batches (from probed or pooled work units) ahead of `batches`.
#[inline]
fn merge_batches<T>(mut prefix: Vec<T>, batches: Vec<T>) -> Vec<T> {
    if prefix.is_empty() {
        batches
    } else {
        prefix.extend(batches);
        prefix
    }
}

/// Execute a coalesced `Children::Indexed` fork synchronously.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
fn drive_fork_indexed_coalesced_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    len: usize,
    wants_values: bool,
    compute_outer: usize,
    inner_resources: Resources,
    parent_io_target: usize,
    coalescing: ReadCoalescing,
    ctx: &ComputeCtx,
    input: &H,
    options: &CodecOptions,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Option<Vec<TaskValue<'a>>>, CodecIoError> {
    let work = plan_fork_indexed(indexed, coalescing, ctx, state)?;
    if work.is_empty() {
        return Ok(wants_values.then(|| (0..len).map(|_| TaskValue::None).collect()));
    }
    let work = &mut work.into_iter();
    #[cfg(not(target_arch = "wasm32"))]
    let prefix = {
        let fork = io_pool::AdaptiveFork {
            indexed: Some(indexed),
            coalescing: Some(coalescing),
            wants_values,
            compute_outer,
            base_resources: &inner_resources,
            parent_io_target,
            input,
            options,
            state,
            parent_budget,
        };
        match io_pool::drive_fork_adaptive(&fork, work, Ok)? {
            ControlFlow::Break(batches) => {
                return Ok(wants_values.then(|| collect_indexed_values(len, batches)));
            }
            ControlFlow::Continue(prefix) => prefix,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let prefix = Vec::new();
    let remaining = work.len();
    let io_outer = io_limit(remaining, parent_io_target);
    let group_outer = compute_outer.min(io_outer).min(remaining).max(1);
    let member_outer = (compute_outer / group_outer).max(1);
    let group_resources = with_split_io_target(inner_resources, parent_io_target, group_outer);
    let member_resources = with_split_io_target(
        group_resources.clone(),
        group_resources.io_target(),
        member_outer,
    );
    let local_budget = (group_outer > 1)
        .then(|| {
            group_resources
                .fetched_bytes_limit()
                .map(|limit| ByteBudget::new(limit, remaining, parent_budget.budget()))
        })
        .flatten();
    let nested_budget = local_budget
        .as_ref()
        .map_or_else(|| parent_budget.into_nested(), BudgetContext::Nested);

    let run_work = |(work_idx, item): (usize, IndexedForkWork<'a>)| -> Result<SmallVec<[(usize, TaskValue<'a>); 1]>, CodecIoError> {
        let _finish = ChildFinishGuard::new(local_budget.as_ref(), work_idx);
        let work_budget = local_budget.as_ref().map_or(parent_budget, |budget| {
            BudgetContext::Child {
                budget,
                index: work_idx,
            }
        });
        let (child_idx, val) = match item {
            IndexedForkWork::SingleChild { child_idx, step } => (
                child_idx,
                drive_indexed_step_sync(
                    indexed,
                    child_idx,
                    step,
                    input,
                    options,
                    &group_resources,
                    Some(coalescing),
                    state,
                    work_budget,
                )?,
            ),
            IndexedForkWork::SingleTask { child_idx, step } => (
                child_idx,
                drive_task_step_sync(
                    step,
                    input,
                    options,
                    &group_resources,
                    Some(coalescing),
                    state,
                    work_budget,
                )?,
            ),
            IndexedForkWork::Group { group, members } => {
                let _permit = match work_budget.limit() {
                    Some(limit) => {
                        work_budget.acquire_sync(estimate_ranges_bytes(&group.fetch_ranges, limit))
                    }
                    None => BudgetPermit::empty(),
                };
                let raw = sync_fetch_range_slice(
                    &group.fetch_ranges,
                    input,
                    options,
                    &group_resources,
                    state,
                )?;
                let member_reads = group.split_reads(raw)?;
                return run_group_members_sync(
                    members,
                    member_reads,
                    member_outer,
                    wants_values,
                    |member, reads| {
                        run_coalesced_member_sync(
                            Some(indexed),
                            member,
                            reads,
                            input,
                            options,
                            &member_resources,
                            state,
                            nested_budget,
                        )
                    },
                );
            }
        };
        if wants_values {
            Ok(SmallVec::from_buf([(child_idx, val)]))
        } else {
            Ok(SmallVec::new())
        }
    };

    if wants_values {
        let batches = if group_outer <= 1 {
            work.enumerate()
                .map(run_work)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let indexed_work: Vec<_> = work.enumerate().collect();
            indexed_work
                .concurrent_limit(group_outer)
                .map(run_work)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Some(collect_indexed_values(
            len,
            merge_batches(prefix, batches),
        )))
    } else {
        if group_outer <= 1 {
            work.enumerate()
                .try_for_each(|item| run_work(item).map(|_| ()))?;
        } else {
            let indexed_work: Vec<_> = work.enumerate().collect();
            indexed_work
                .concurrent_limit(group_outer)
                .try_for_each(|item| run_work(item).map(|_| ()))?;
        }
        Ok(None)
    }
}

/// Execute a coalesced `Children::Tasks` fork synchronously.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
fn drive_fork_tasks_coalesced_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    tasks: Vec<Task<'a>>,
    len: usize,
    wants_values: bool,
    compute_outer: usize,
    inner_resources: Resources,
    parent_io_target: usize,
    coalescing: ReadCoalescing,
    ctx: &ComputeCtx,
    input: &H,
    options: &CodecOptions,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Option<Vec<TaskValue<'a>>>, CodecIoError> {
    let work = plan_fork_tasks(tasks, coalescing, ctx, state)?;
    if work.is_empty() {
        return Ok(wants_values.then(|| (0..len).map(|_| TaskValue::None).collect()));
    }
    let work = &mut work.into_iter();
    #[cfg(not(target_arch = "wasm32"))]
    let prefix = {
        let fork = io_pool::AdaptiveFork {
            indexed: None,
            coalescing: Some(coalescing),
            wants_values,
            compute_outer,
            base_resources: &inner_resources,
            parent_io_target,
            input,
            options,
            state,
            parent_budget,
        };
        match io_pool::drive_fork_adaptive(&fork, work, |item| Ok(item.into()))? {
            ControlFlow::Break(batches) => {
                return Ok(wants_values.then(|| collect_indexed_values(len, batches)));
            }
            ControlFlow::Continue(prefix) => prefix,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let prefix = Vec::new();
    let remaining = work.len();
    let io_outer = io_limit(remaining, parent_io_target);
    let group_outer = compute_outer.min(io_outer).min(remaining).max(1);
    let member_outer = (compute_outer / group_outer).max(1);
    let group_resources = with_split_io_target(inner_resources, parent_io_target, group_outer);
    let member_resources = with_split_io_target(
        group_resources.clone(),
        group_resources.io_target(),
        member_outer,
    );
    let local_budget = (group_outer > 1)
        .then(|| {
            group_resources
                .fetched_bytes_limit()
                .map(|limit| ByteBudget::new(limit, remaining, parent_budget.budget()))
        })
        .flatten();
    let nested_budget = local_budget
        .as_ref()
        .map_or_else(|| parent_budget.into_nested(), BudgetContext::Nested);

    let run_work = |(work_idx, item): (usize, TaskForkWork<'a>)| -> Result<SmallVec<[(usize, TaskValue<'a>); 1]>, CodecIoError> {
        let _finish = ChildFinishGuard::new(local_budget.as_ref(), work_idx);
        let work_budget = local_budget.as_ref().map_or(parent_budget, |budget| {
            BudgetContext::Child {
                budget,
                index: work_idx,
            }
        });
        match item {
            TaskForkWork::Single { child_idx, step } => {
                let val = drive_task_step_sync(
                    step,
                    input,
                    options,
                    &group_resources,
                    Some(coalescing),
                    state,
                    work_budget,
                )?;
                if wants_values {
                    Ok(SmallVec::from_buf([(child_idx, val)]))
                } else {
                    Ok(SmallVec::new())
                }
            }
            TaskForkWork::Group { group, steps } => {
                let _permit = match work_budget.limit() {
                    Some(limit) => {
                        work_budget.acquire_sync(estimate_ranges_bytes(&group.fetch_ranges, limit))
                    }
                    None => BudgetPermit::empty(),
                };
                let raw = sync_fetch_range_slice(
                    &group.fetch_ranges,
                    input,
                    options,
                    &group_resources,
                    state,
                )?;
                let member_reads = group.split_reads(raw)?;
                run_group_members_sync(
                    steps,
                    member_reads,
                    member_outer,
                    wants_values,
                    |(child_idx, step), reads| {
                        run_coalesced_member_sync(
                            None,
                            CoalescedIndexedMember::Step { child_idx, step },
                            reads,
                            input,
                            options,
                            &member_resources,
                            state,
                            nested_budget,
                        )
                    },
                )
            }
        }
    };

    if wants_values {
        let batches = if group_outer <= 1 {
            work.enumerate()
                .map(run_work)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let indexed_work: Vec<_> = work.enumerate().collect();
            indexed_work
                .concurrent_limit(group_outer)
                .map(run_work)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Some(collect_indexed_values(
            len,
            merge_batches(prefix, batches),
        )))
    } else {
        if group_outer <= 1 {
            work.enumerate()
                .try_for_each(|item| run_work(item).map(|_| ()))?;
        } else {
            let indexed_work: Vec<_> = work.enumerate().collect();
            indexed_work
                .concurrent_limit(group_outer)
                .try_for_each(|item| run_work(item).map(|_| ()))?;
        }
        Ok(None)
    }
}

/// Prepend the values of `prefix` work units (children `0..len - values.len()`) to `values`.
#[inline]
fn prepend_unit_values<'a>(
    prefix: Vec<SmallVec<[(usize, TaskValue<'a>); 1]>>,
    values: Vec<TaskValue<'a>>,
    len: usize,
) -> Vec<TaskValue<'a>> {
    if prefix.is_empty() {
        return values;
    }
    let mut out = collect_indexed_values(len.saturating_sub(values.len()), prefix);
    out.extend(values);
    out
}

/// Execute an uncoalesced `Children::Tasks` fork synchronously.
#[expect(clippy::too_many_arguments)]
fn drive_fork_tasks_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    tasks: Vec<Task<'a>>,
    len: usize,
    wants_values: bool,
    compute_outer: usize,
    inner_resources: Resources,
    resources: &Resources,
    ctx: &ComputeCtx,
    input: &H,
    options: &CodecOptions,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Option<Vec<TaskValue<'a>>>, CodecIoError> {
    let mut tasks = tasks.into_iter().enumerate();
    #[cfg(not(target_arch = "wasm32"))]
    let prefix = {
        let fork = io_pool::AdaptiveFork {
            indexed: None,
            coalescing: None,
            wants_values,
            compute_outer,
            base_resources: &inner_resources,
            parent_io_target: resources.io_target(),
            input,
            options,
            state,
            parent_budget,
        };
        let into_unit = |(child_idx, task): (usize, Task<'a>)| {
            let step = advance_planning_step(task.into_step(), ctx)?;
            Ok(IndexedForkWork::SingleTask { child_idx, step })
        };
        match io_pool::drive_fork_adaptive(&fork, &mut tasks, into_unit)? {
            ControlFlow::Break(batches) => {
                return Ok(wants_values.then(|| collect_indexed_values(len, batches)));
            }
            ControlFlow::Continue(prefix) => prefix,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let (prefix, _) = (Vec::new(), ctx);
    let remaining = tasks.len();
    let outer = compute_outer
        .min(effective_io_limit(remaining, resources))
        .max(1);
    let inner_resources = with_split_io_target(inner_resources, resources.io_target(), outer);
    let local_budget = (outer > 1)
        .then(|| {
            resources
                .fetched_bytes_limit()
                .map(|limit| ByteBudget::new(limit, remaining, parent_budget.budget()))
        })
        .flatten();
    let drive_child = |child: Task<'a>, budget: BudgetContext<'_>| {
        drive_with_state(child, input, options, &inner_resources, state, budget)
    };
    let drive_work = |(work_idx, child): (usize, Task<'a>)| {
        let _finish = ChildFinishGuard::new(local_budget.as_ref(), work_idx);
        let child_budget =
            local_budget
                .as_ref()
                .map_or(parent_budget, |budget| BudgetContext::Child {
                    budget,
                    index: work_idx,
                });
        drive_child(child, child_budget)
    };
    if wants_values {
        let values = if outer <= 1 {
            tasks
                .map(|(_, child)| drive_child(child, parent_budget))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let work: Vec<_> = tasks.map(|(_, child)| child).enumerate().collect();
            work.concurrent_limit(outer)
                .map(drive_work)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Some(prepend_unit_values(prefix, values, len)))
    } else {
        if outer <= 1 {
            tasks.try_for_each(|(_, child)| drive_child(child, parent_budget).map(|_| ()))?;
        } else {
            let work: Vec<_> = tasks.map(|(_, child)| child).enumerate().collect();
            work.concurrent_limit(outer)
                .try_for_each(|item| drive_work(item).map(|_| ()))?;
        }
        Ok(None)
    }
}

/// Execute an uncoalesced `Children::Indexed` fork synchronously.
#[expect(clippy::too_many_arguments)]
fn drive_fork_indexed_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    len: usize,
    wants_values: bool,
    compute_outer: usize,
    inner_resources: Resources,
    resources: &Resources,
    input: &H,
    options: &CodecOptions,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Option<Vec<TaskValue<'a>>>, CodecIoError> {
    let mut children = 0..len;
    #[cfg(not(target_arch = "wasm32"))]
    let prefix = {
        let fork = io_pool::AdaptiveFork {
            indexed: Some(indexed),
            coalescing: None,
            wants_values,
            compute_outer,
            base_resources: &inner_resources,
            parent_io_target: resources.io_target(),
            input,
            options,
            state,
            parent_budget,
        };
        let into_unit = |child_idx| {
            let step = indexed.step(child_idx)?;
            Ok(IndexedForkWork::SingleChild { child_idx, step })
        };
        match io_pool::drive_fork_adaptive(&fork, &mut children, into_unit)? {
            ControlFlow::Break(batches) => {
                return Ok(wants_values.then(|| collect_indexed_values(len, batches)));
            }
            ControlFlow::Continue(prefix) => prefix,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let prefix = Vec::new();
    let start = children.start;
    let remaining = children.len();
    let outer = compute_outer
        .min(effective_io_limit(remaining, resources))
        .max(1);
    let inner_resources = with_split_io_target(inner_resources, resources.io_target(), outer);
    let local_budget = (outer > 1)
        .then(|| {
            resources
                .fetched_bytes_limit()
                .map(|limit| ByteBudget::new(limit, remaining, parent_budget.budget()))
        })
        .flatten();
    let drive_child = |child_idx: usize, budget: BudgetContext<'_>| {
        drive_indexed_child_sync(
            indexed,
            child_idx,
            input,
            options,
            &inner_resources,
            None,
            state,
            budget,
        )
    };
    let drive_work = |work_idx: usize| {
        let _finish = ChildFinishGuard::new(local_budget.as_ref(), work_idx);
        let child_budget =
            local_budget
                .as_ref()
                .map_or(parent_budget, |budget| BudgetContext::Child {
                    budget,
                    index: work_idx,
                });
        drive_child(start + work_idx, child_budget)
    };
    if wants_values {
        let values = if outer <= 1 {
            children
                .map(|i| drive_child(i, parent_budget))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..remaining)
                .concurrent_limit(outer)
                .map(drive_work)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Some(prepend_unit_values(prefix, values, len)))
    } else {
        if outer <= 1 {
            children.try_for_each(|i| drive_child(i, parent_budget).map(|_| ()))?;
        } else {
            (0..remaining)
                .concurrent_limit(outer)
                .try_for_each(|work_idx| drive_work(work_idx).map(|_| ()))?;
        }
        Ok(None)
    }
}

/// Execute an [`Outcome::Fork`] synchronously, dropping `children` before invoking `join`.
#[expect(clippy::too_many_arguments)]
fn drive_fork_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'a>,
    join: Option<Join<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    ctx: &ComputeCtx,
    coalescing: Option<ReadCoalescing>,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Outcome<'a>, CodecIoError> {
    let len = children.len();
    if len == 0 {
        drop(children);
        return Ok(apply_join(join, Some(Vec::new()), ctx)?);
    }
    let wants_values = join.as_ref().is_some_and(Join::wants_values);
    if len == 1 {
        let value = match children {
            Children::Tasks(mut tasks) => {
                let Some(child) = tasks.pop() else {
                    return Ok(apply_join(join, Some(Vec::new()), ctx)?);
                };
                drop(tasks);
                drive_with_state(child, input, options, resources, state, parent_budget)?
            }
            Children::Indexed(indexed) => {
                let val = drive_indexed_child_sync(
                    &*indexed,
                    0,
                    input,
                    options,
                    resources,
                    coalescing,
                    state,
                    parent_budget,
                )?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return Ok(apply_join(join, values, ctx)?);
    }

    let child_conc = children.child_concurrency();
    let (compute_outer, inner_resources) = split_fork_resources(len, &child_conc, resources);
    if let Some(coalescing) = coalescing {
        let values = match children {
            Children::Tasks(tasks) => drive_fork_tasks_coalesced_sync(
                tasks,
                len,
                wants_values,
                compute_outer,
                inner_resources,
                resources.io_target(),
                coalescing,
                ctx,
                input,
                options,
                state,
                parent_budget,
            )?,
            Children::Indexed(indexed) => {
                let res = drive_fork_indexed_coalesced_sync(
                    &*indexed,
                    len,
                    wants_values,
                    compute_outer,
                    inner_resources,
                    resources.io_target(),
                    coalescing,
                    ctx,
                    input,
                    options,
                    state,
                    parent_budget,
                )?;
                drop(indexed);
                res
            }
        };
        return Ok(apply_join(join, values, ctx)?);
    }

    let values = match children {
        Children::Tasks(tasks) => drive_fork_tasks_sync(
            tasks,
            len,
            wants_values,
            compute_outer,
            inner_resources,
            resources,
            ctx,
            input,
            options,
            state,
            parent_budget,
        )?,
        Children::Indexed(indexed) => {
            let res = drive_fork_indexed_sync(
                &*indexed,
                len,
                wants_values,
                compute_outer,
                inner_resources,
                resources,
                input,
                options,
                state,
                parent_budget,
            )?;
            drop(indexed);
            res
        }
    };
    Ok(apply_join(join, values, ctx)?)
}

/// Drive a nested read [`Task`] synchronously sharing a parent drive's read-only [`DriveState`].
fn drive_with_state<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let (reads, permit) = sync_fetch_shared(
                    prepare_step(&step, coalescing)?,
                    input,
                    options,
                    resources,
                    state,
                    budget,
                )?;
                let out = step.run(reads, &ctx)?;
                if permit.is_active() {
                    budget = budget.into_nested();
                }
                drop(permit);
                out
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                match outcome_step(drive_fork_sync(
                    children, join, input, options, resources, &ctx, coalescing, state, budget,
                )?)? {
                    ControlFlow::Break(value) => return Ok(value),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { .. } => {
                return Err(CodecError::Other(
                    "read driver encountered a write outcome".to_string(),
                )
                .into());
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

/// Drive a root read [`Task`] synchronously using a caller-owned [`DriveState`].
fn drive_root_with_state<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    coalescing: Option<ReadCoalescing>,
    state: &mut DriveState,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = sync_fetch_root(
                    prepare_step(&step, coalescing)?,
                    input,
                    options,
                    resources,
                    state,
                )?;
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                match outcome_step(drive_fork_sync(
                    children,
                    join,
                    input,
                    options,
                    resources,
                    &ctx,
                    coalescing,
                    state,
                    BudgetContext::None,
                )?)? {
                    ControlFlow::Break(value) => return Ok(value),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { .. } => {
                return Err(CodecError::Other(
                    "read driver encountered a write outcome".to_string(),
                )
                .into());
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

/// Drive a `prepare_decode` task followed by a dependent read task sharing one [`DriveState`].
pub(crate) fn drive_prepare_then<'a, R, H, F>(
    prepare_task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    then: F,
) -> Result<ControlFlow<R, TaskValue<'a>>, CodecIoError>
where
    H: SyncBytesPartialDecoderTraits + ?Sized,
    F: FnOnce(TaskValue<'static>) -> Result<ControlFlow<R, Task<'a>>, CodecError>,
{
    let hints = input.read_hints();
    let coalescing = effective_read_coalescing(resources, hints.coalescing);
    let mut state = DriveState::new(hints);
    let prepared = drive_root_with_state(
        prepare_task,
        input,
        options,
        resources,
        coalescing,
        &mut state,
    )?;
    match then(prepared)? {
        ControlFlow::Break(early) => Ok(ControlFlow::Break(early)),
        ControlFlow::Continue(next_task) => Ok(ControlFlow::Continue(drive_root_with_state(
            next_task, input, options, resources, coalescing, &mut state,
        )?)),
    }
}

/// Cached storage request latency hint shared across repeated sync drives of a prepared decoder.
#[derive(Debug, Default)]
pub(crate) struct SyncIoHint {
    #[cfg(not(target_arch = "wasm32"))]
    measured_io_ns: AtomicU64,
}

impl SyncIoHint {
    #[cfg(not(target_arch = "wasm32"))]
    fn seed(&self, state: DriveState) -> DriveState {
        let ns = self.measured_io_ns.load(Ordering::Relaxed);
        if ns > 0 {
            state.with_measured_io_ns(ns)
        } else {
            state
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn record_from(&self, state: &DriveState) {
        if let Some(ns) = state.measured_io_ns() {
            let _ =
                self.measured_io_ns
                    .compare_exchange(0, ns, Ordering::Relaxed, Ordering::Relaxed);
        }
    }
}

/// Drive a read [`Task`] synchronously without speculative prefetching or conditional-read state,
/// recording any measured storage request latency into `io_hint`.
pub(crate) fn drive_plain_with_io_hint<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    io_hint: &SyncIoHint,
) -> Result<TaskValue<'a>, CodecIoError> {
    let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
    #[cfg(not(target_arch = "wasm32"))]
    let mut state = io_hint.seed(DriveState::default());
    #[cfg(target_arch = "wasm32")]
    let mut state = {
        let _ = io_hint;
        DriveState::default()
    };
    let res = drive_root_with_state(task, input, options, resources, coalescing, &mut state);
    #[cfg(not(target_arch = "wasm32"))]
    io_hint.record_from(&state);
    res
}

/// Drive a read [`Task`] synchronously using a shared [`SyncIoHint`] so prepared decoders reuse
/// their measured request latency across repeated `partial_decode` / `partial_decode_many` calls.
pub(crate) fn drive_with_io_hint<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    io_hint: &SyncIoHint,
) -> Result<TaskValue<'a>, CodecIoError> {
    let hints = input.read_hints();
    let coalescing = effective_read_coalescing(resources, hints.coalescing);
    #[cfg(not(target_arch = "wasm32"))]
    let mut state = io_hint.seed(DriveState::new(hints));
    #[cfg(target_arch = "wasm32")]
    let mut state = {
        let _ = io_hint;
        DriveState::new(hints)
    };
    let res = drive_root_with_state(task, input, options, resources, coalescing, &mut state);
    #[cfg(not(target_arch = "wasm32"))]
    io_hint.record_from(&state);
    res
}

/// Drive a sans-I/O read [`Task`] to completion against a synchronous byte partial decoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, if `task` yields a write outcome,
/// or if reading from `input` fails.
pub fn drive<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let hints = input.read_hints();
    let coalescing = effective_read_coalescing(resources, hints.coalescing);
    let mut state = DriveState::new(hints);
    drive_root_with_state(task, input, options, resources, coalescing, &mut state)
}

/// Drive a sans-I/O write [`Task`] to completion against a synchronous byte partial encoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, or if reading from or writing to
/// `handle` fails.
pub fn drive_write<'a, H: SyncBytesPartialEncoderTraits + ?Sized>(
    mut task: Task<'a>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let coalescing = effective_read_coalescing(resources, handle.read_hints().coalescing);
    let mut state = DriveState::default();
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = sync_fetch_root(
                    prepare_step(&step, coalescing)?,
                    handle,
                    options,
                    resources,
                    &mut state,
                )?;
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                match outcome_step(drive_fork_sync(
                    children,
                    join,
                    handle,
                    options,
                    resources,
                    &ctx,
                    coalescing,
                    &state,
                    BudgetContext::None,
                )?)? {
                    ControlFlow::Break(value) => return Ok(value),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { ops, then } => {
                sync_apply_write_ops(ops, handle, options, resources)?;
                return Ok(then.map_or(TaskValue::None, |b| *b));
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

#[cfg(feature = "async")]
maybe_send_sync::cfg_send! {
    type BoxForkFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;
}

#[cfg(feature = "async")]
maybe_send_sync::cfg_not_send! {
    type BoxForkFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;
}

/// Fetch one or more external ranges asynchronously, passing `if_match` when pinned in `state`.
#[cfg(feature = "async")]
async fn async_fetch_range_slice<'b, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    ranges: &'b [ByteRange],
    input: &'b H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
) -> Result<Option<SmallVec<[CowBytes<'static>; 1]>>, CodecIoError> {
    if state.if_match().is_some() {
        let read_options = state.read_options();
        return Ok(input
            .partial_decode_many_with_meta(
                Box::new(ranges.iter().copied()),
                options,
                resources,
                &read_options,
            )
            .await?
            .map(|(v, _)| v.into_iter().map(CowBytes::into_static).collect()));
    }
    if let [single] = ranges {
        Ok(input
            .partial_decode(*single, options, resources)
            .await?
            .map(|b| SmallVec::from_buf([b.into_static()])))
    } else {
        Ok(input
            .partial_decode_many(Box::new(ranges.iter().copied()), options, resources)
            .await?
            .map(|v| v.into_iter().map(CowBytes::into_static).collect()))
    }
}

/// Execute a coalesced single-step fetch asynchronously (boxed from `async_fetch_plain` so
/// `async_drive` future size does not grow).
#[cfg(feature = "async")]
async fn async_fetch_coalesced<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    ranges_plain: Option<&[ByteRange]>,
    resolved: Option<Vec<ResolvedRange>>,
    coalesced: Box<CoalescedRanges>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    let inactive = DriveState::default();
    let raw = async_fetch_range_slice(
        &coalesced.fetch_ranges,
        input,
        options,
        resources,
        &inactive,
    )
    .await?;
    let extracted = coalesced.extract(raw)?;
    if let Some(ranges) = ranges_plain {
        Ok(finish_many_plain(ranges, extracted)?)
    } else if let Some(resolved) = resolved {
        Ok(finish_many(&resolved, extracted)?)
    } else {
        Err(CodecError::Other("missing ranges for coalesced fetch".to_string()).into())
    }
}

/// Execute a metadata-aware or conditional [`ExternalFetch`] asynchronously against `input`,
/// returning both the resolved [`Reads`] and any [`PartialReadMeta`] reported by storage.
#[cfg(feature = "async")]
async fn async_fetch_meta<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    read_options: PartialReadOptions<'_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(Reads<'a>, Option<PartialReadMeta>), CodecIoError> {
    match fetch {
        ExternalFetch::SizeOnly => {
            let Some(size_source) = size_source else {
                return Err(
                    CodecError::Other("size-only fetch missing byte source".to_string()).into(),
                );
            };
            match input.size().await? {
                None => Ok((Reads::Missing, None)),
                Some(root_size) => Ok((
                    Reads::present_with_size(
                        SmallVec::new(),
                        Some(size_source.resolve_total_size(root_size)?),
                    ),
                    None,
                )),
            }
        }
        ExternalFetch::Single(resolved) => {
            let ext_range = resolved.external_range();
            let Some((raw, meta)) = input
                .partial_decode_many_with_meta(
                    Box::new([ext_range].into_iter()),
                    options,
                    resources,
                    &read_options,
                )
                .await?
            else {
                return Ok((Reads::Missing, None));
            };
            let bytes = pop_single_raw_slice(raw)?;
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None if ext_range == ByteRange::FromStart(0, None) => Some(bytes.len() as u64),
                    None => input.size().await?,
                }
            } else {
                None
            };
            let reads = finish_single(resolved, Some(bytes))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::ManyPlain(ranges) => {
            let Some((raw, meta)) = input
                .partial_decode_many_with_meta(
                    Box::new(ranges.iter().copied()),
                    options,
                    resources,
                    &read_options,
                )
                .await?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size().await?,
                    },
                }
            } else {
                None
            };
            let reads = finish_many_plain(ranges, Some(raw))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::CoalescedPlain { ranges, coalesced } => {
            let Some((raw, meta)) = input
                .partial_decode_many_with_meta(
                    Box::new(coalesced.fetch_ranges.iter().copied()),
                    options,
                    resources,
                    &read_options,
                )
                .await?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&coalesced.fetch_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size().await?,
                    },
                }
            } else {
                None
            };
            let extracted = coalesced.extract(Some(SmallVec::from_vec(raw)))?;
            let reads = finish_many_plain(ranges, extracted)?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::Many {
            resolved,
            ext_ranges,
        } => {
            let Some((raw, meta)) = input
                .partial_decode_many_with_meta(
                    Box::new(ext_ranges.iter().copied()),
                    options,
                    resources,
                    &read_options,
                )
                .await?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&ext_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size().await?,
                    },
                }
            } else {
                None
            };
            let reads = finish_many(&resolved, Some(raw))?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
        ExternalFetch::Coalesced {
            resolved,
            coalesced,
        } => {
            let Some((raw, meta)) = input
                .partial_decode_many_with_meta(
                    Box::new(coalesced.fetch_ranges.iter().copied()),
                    options,
                    resources,
                    &read_options,
                )
                .await?
            else {
                return Ok((Reads::Missing, None));
            };
            let root_size = if size_source.is_some() {
                match meta.total_size {
                    Some(sz) => Some(sz),
                    None => match inferred_full_read_size(&coalesced.fetch_ranges, &raw) {
                        Some(sz) => Some(sz),
                        None => input.size().await?,
                    },
                }
            } else {
                None
            };
            let extracted = coalesced.extract(Some(SmallVec::from_vec(raw)))?;
            let reads = finish_many(&resolved, extracted)?;
            let reads = match size_source {
                Some(src) => attach_total_size(reads, src, root_size)?,
                None => reads,
            };
            Ok((reads, Some(meta)))
        }
    }
}

/// Execute a speculative header/footer prefetch asynchronously, falling back to a whole-object
/// read if the store rejects a widened range larger than the object with `InvalidByteRangeError`.
#[cfg(feature = "async")]
async fn async_fetch_prefetch<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    resolved: ResolvedRange,
    plan: PrefetchPlan,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    let read_options = PartialReadOptions::default();
    let (raw_opt, was_full_fallback) = match input
        .partial_decode_many_with_meta(
            Box::new([plan.fetch_range].into_iter()),
            options,
            resources,
            &read_options,
        )
        .await
    {
        Ok(res) => (res, false),
        Err(StorageError::InvalidByteRangeError(_)) => (
            input
                .partial_decode_many_with_meta(
                    Box::new([ByteRange::FromStart(0, None)].into_iter()),
                    options,
                    resources,
                    &read_options,
                )
                .await?,
            true,
        ),
        Err(err) => return Err(err.into()),
    };
    let Some((raw, meta)) = raw_opt else {
        state.mark_initial_read_done();
        return Ok(Reads::Missing);
    };
    let bytes = pop_single_raw_slice(raw)?;
    let (req_slice, total_size) = state.finish_prefetch(plan, bytes, &meta, was_full_fallback)?;
    let reads = finish_single(resolved, Some(req_slice))?;
    if let Some(src) = size_source {
        let root_size = match total_size {
            Some(sz) => Some(sz),
            None => input.size().await?,
        };
        Ok(attach_total_size(reads, src, root_size)?)
    } else {
        Ok(reads)
    }
}

/// Execute a [`PreparedFetch`] asynchronously without prefetch or conditional-read state.
#[cfg(feature = "async")]
async fn async_fetch_plain<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    match prepared {
        PreparedFetch::Immediate(reads) => Ok(reads),
        PreparedFetch::External {
            fetch,
            size_source: None,
        } => match fetch {
            ExternalFetch::Single(resolved) => {
                let raw = input
                    .partial_decode(resolved.external_range(), options, resources)
                    .await?;
                Ok(finish_single(resolved, raw)?)
            }
            ExternalFetch::ManyPlain(ranges) => {
                let raw = input
                    .partial_decode_many(Box::new(ranges.iter().copied()), options, resources)
                    .await?;
                Ok(finish_many_plain(ranges, raw)?)
            }
            ExternalFetch::CoalescedPlain { ranges, coalesced } => {
                Box::pin(async_fetch_coalesced(
                    Some(ranges),
                    None,
                    coalesced,
                    input,
                    options,
                    resources,
                ))
                .await
            }
            ExternalFetch::Many {
                resolved,
                ext_ranges,
            } => {
                let raw = input
                    .partial_decode_many(Box::new(ext_ranges.into_iter()), options, resources)
                    .await?;
                Ok(finish_many(&resolved, raw)?)
            }
            ExternalFetch::Coalesced {
                resolved,
                coalesced,
            } => {
                Box::pin(async_fetch_coalesced(
                    None,
                    Some(resolved),
                    coalesced,
                    input,
                    options,
                    resources,
                ))
                .await
            }
            ExternalFetch::SizeOnly => {
                Err(CodecError::Other("size-only fetch missing byte source".to_string()).into())
            }
        },
        PreparedFetch::External {
            fetch,
            size_source: Some(size_source),
        } => {
            Box::pin(async move {
                Ok(async_fetch_meta(
                    fetch,
                    Some(size_source),
                    PartialReadOptions::default(),
                    input,
                    options,
                    resources,
                )
                .await?
                .0)
            })
            .await
        }
    }
}

/// Active-state async root fetch helper (boxed from `async_fetch_root` so `async_drive` future
/// size does not grow when prefetching and conditional reads are inactive).
#[cfg(feature = "async")]
async fn async_fetch_root_active<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    if let Some(reads) = state.try_serve_fetch(&fetch, size_source)? {
        return Ok(reads);
    }
    if let ExternalFetch::Single(resolved) = &fetch
        && let Some(plan) = state.plan_initial_prefetch(resolved.external_range())
    {
        let ExternalFetch::Single(resolved) = fetch else {
            return Err(CodecError::Other("expected single fetch for prefetch".to_string()).into());
        };
        return async_fetch_prefetch(
            resolved,
            plan,
            size_source,
            input,
            options,
            resources,
            state,
        )
        .await;
    }
    if state.should_capture_version() || state.if_match().is_some() || size_source.is_some() {
        let (reads, meta) = async_fetch_meta(
            fetch,
            size_source,
            state.read_options(),
            input,
            options,
            resources,
        )
        .await?;
        if let Some(meta) = meta {
            state.record_meta(&meta);
        } else {
            state.mark_initial_read_done();
        }
        return Ok(reads);
    }
    state.mark_initial_read_done();
    async_fetch_plain(
        PreparedFetch::External { fetch, size_source },
        input,
        options,
        resources,
    )
    .await
}

/// Execute a [`PreparedFetch`] asynchronously on the sequential root loop, updating `state` on the
/// initial read (prefetch window + conditional `if_match` version token).
#[cfg(feature = "async")]
async fn async_fetch_root<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    if state.is_inactive() {
        return async_fetch_plain(prepared, input, options, resources).await;
    }
    match prepared {
        PreparedFetch::Immediate(reads) => Ok(reads),
        PreparedFetch::External { fetch, size_source } => {
            Box::pin(async_fetch_root_active(
                fetch,
                size_source,
                input,
                options,
                resources,
                state,
            ))
            .await
        }
    }
}

/// Active-state async shared fetch helper (boxed from `async_fetch_shared`).
#[cfg(feature = "async")]
async fn async_fetch_shared_active<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
) -> Result<Reads<'a>, CodecIoError> {
    if let Some(reads) = state.try_serve_fetch(&fetch, size_source)? {
        return Ok(reads);
    }
    if state.if_match().is_some() || size_source.is_some() {
        return Ok(async_fetch_meta(
            fetch,
            size_source,
            state.read_options(),
            input,
            options,
            resources,
        )
        .await?
        .0);
    }
    async_fetch_plain(
        PreparedFetch::External { fetch, size_source },
        input,
        options,
        resources,
    )
    .await
}

/// Execute a [`PreparedFetch`] asynchronously with shared read-only `state` (inside forks / nested
/// tasks), serving hits from any prefetched window, gating external fetches with `budget`, and
/// passing `if_match` on storage reads.
#[cfg(feature = "async")]
async fn async_fetch_shared<'a, 'b, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: BudgetContext<'b>,
) -> Result<(Reads<'a>, BudgetPermit<'b>), CodecIoError> {
    let PreparedFetch::External { fetch, size_source } = prepared else {
        return Ok((
            async_fetch_plain(prepared, input, options, resources).await?,
            BudgetPermit::empty(),
        ));
    };
    if !state.is_inactive()
        && let Some(reads) = state.try_serve_fetch(&fetch, size_source)?
    {
        return Ok((reads, BudgetPermit::empty()));
    }
    let permit = match budget.limit() {
        Some(limit) => {
            budget
                .acquire_async(estimate_fetch_bytes(&fetch, limit))
                .await
        }
        None => BudgetPermit::empty(),
    };
    let reads = if !state.is_inactive() {
        Box::pin(async_fetch_shared_active(
            fetch,
            size_source,
            input,
            options,
            resources,
            state,
        ))
        .await?
    } else {
        async_fetch_plain(
            PreparedFetch::External { fetch, size_source },
            input,
            options,
            resources,
        )
        .await?
    };
    Ok((reads, permit))
}

/// Convert a single-child `IndexedTasks` `ChildStep::Read` into a `Task` so the flat loop's
/// single fetch `.await` point services it without duplicating future state.
#[cfg(feature = "async")]
fn indexed_read_to_task<'a>(
    indexed: std::sync::Arc<dyn IndexedTasks<'a> + 'a>,
    index: usize,
    source: ByteSource<'a>,
    intent: ReadIntent,
    hint: zarrs_codec::plan::StepHint,
) -> Result<Task<'a>, CodecError> {
    match intent {
        ReadIntent::None => Ok(Task::compute(move |ctx| {
            let out = indexed.compute(index, Reads::Missing, ctx)?;
            drop(indexed);
            Ok(out)
        })
        .with_hint(hint)),
        ReadIntent::Ranges(ranges) => Ok(Task::read(source, ranges, move |reads, ctx| {
            let out = indexed.compute(index, reads, ctx)?;
            drop(indexed);
            Ok(out)
        })
        .with_hint(hint)),
        ReadIntent::RangesWithSize(ranges) => {
            Ok(Task::read_with_size(source, ranges, move |reads, ctx| {
                let out = indexed.compute(index, reads, ctx)?;
                drop(indexed);
                Ok(out)
            })
            .with_hint(hint))
        }
        ReadIntent::SizeOnly => Ok(Task::size(source, move |reads, ctx| {
            let out = indexed.compute(index, reads, ctx)?;
            drop(indexed);
            Ok(out)
        })
        .with_hint(hint)),
        _ => Err(CodecError::Other("unsupported read intent".to_string())),
    }
}

/// Boxed wrapper for async forks so `async_drive`'s future size stays small on non-forking tasks
/// and recursive nested forks have a finite type.
#[cfg(feature = "async")]
fn drive_fork_async_boxed<'a, 'b, 'c, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'a>,
    join: Option<Join<'a>>,
    input: &'b H,
    options: &'b CodecOptions,
    resources: &'b Resources,
    state: &'b DriveState,
    parent_budget: BudgetContext<'b>,
) -> BoxForkFuture<'c, Result<Outcome<'a>, CodecIoError>>
where
    'a: 'c,
    'b: 'c,
{
    Box::pin(drive_fork_async(
        children,
        join,
        input,
        options,
        resources,
        state,
        parent_budget,
    ))
}

/// Drive a pre-extracted [`TaskStep`] asynchronously to completion.
#[cfg(feature = "async")]
async fn async_drive_task_step<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    step: TaskStep<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let outcome = match step {
        TaskStep::Ready(outcome) => outcome,
        TaskStep::Deferred(step) => {
            let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
            let prepared = prepare_step(&step, coalescing)?;
            let (reads, permit) =
                async_fetch_shared(prepared, input, options, resources, state, budget).await?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            let out = step.run(reads, &ctx)?;
            if permit.is_active() {
                budget = budget.into_nested();
            }
            drop(permit);
            out
        }
    };
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => {
            async_drive_with_state(next, input, options, resources, state, budget).await
        }
    }
}

/// Execute an already-obtained [`ChildStep`] of an [`IndexedTasks`] asynchronously.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
async fn async_drive_indexed_step<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    step: ChildStep<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let outcome = match step {
        ChildStep::Skip => return Ok(TaskValue::None),
        ChildStep::Compute { .. } => {
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, Reads::Missing, &ctx)?
        }
        ChildStep::Read { source, intent, .. } => {
            let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
            let prepared = prepare_read_intent(Some(&source), &intent, coalescing)?;
            let (reads, permit) =
                async_fetch_shared(prepared, input, options, resources, state, budget).await?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            let out = indexed.compute(index, reads, &ctx)?;
            if permit.is_active() {
                budget = budget.into_nested();
            }
            drop(permit);
            out
        }
    };
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => {
            async_drive_with_state(next, input, options, resources, state, budget).await
        }
    }
}

/// Execute one child of an [`IndexedTasks`] asynchronously with an optional fork budget.
#[cfg(feature = "async")]
async fn async_drive_indexed_child<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, index);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index,
    });
    let step = indexed.step(index)?;
    async_drive_indexed_step(
        indexed,
        index,
        step,
        input,
        options,
        resources,
        state,
        child_budget,
    )
    .await
}

/// Execute one child [`Task`] of a `Children::Tasks` fork asynchronously with an optional budget.
#[cfg(feature = "async")]
async fn async_drive_fork_task_child<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    child: Task<'a>,
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, index);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index,
    });
    async_drive_with_state(child, input, options, resources, state, child_budget).await
}

/// Execute one [`IndexedForkWork`] item asynchronously.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
async fn async_run_indexed_fork_work<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    work_idx: usize,
    item: IndexedForkWork<'a>,
    indexed: &(dyn IndexedTasks<'a> + 'a),
    wants_values: bool,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<SmallVec<[(usize, TaskValue<'a>); 1]>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, work_idx);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index: work_idx,
    });
    match item {
        IndexedForkWork::SingleChild { child_idx, step } => {
            let val = async_drive_indexed_step(
                indexed,
                child_idx,
                step,
                input,
                options,
                resources,
                state,
                child_budget,
            )
            .await?;
            if wants_values {
                Ok(SmallVec::from_buf([(child_idx, val)]))
            } else {
                Ok(SmallVec::new())
            }
        }
        IndexedForkWork::SingleTask { child_idx, step } => {
            let val =
                async_drive_task_step(step, input, options, resources, state, child_budget).await?;
            if wants_values {
                Ok(SmallVec::from_buf([(child_idx, val)]))
            } else {
                Ok(SmallVec::new())
            }
        }
        IndexedForkWork::Group { group, members } => {
            let outcomes = {
                let _permit = match child_budget.limit() {
                    Some(limit) => {
                        child_budget
                            .acquire_async(estimate_ranges_bytes(&group.fetch_ranges, limit))
                            .await
                    }
                    None => BudgetPermit::empty(),
                };
                let raw =
                    async_fetch_range_slice(&group.fetch_ranges, input, options, resources, state)
                        .await?;
                let member_reads = group.split_reads(raw)?;
                let ctx = ComputeCtx::new(resources.compute().clone());
                let mut outcomes =
                    SmallVec::<[(usize, Outcome<'a>); 1]>::with_capacity(members.len());
                for (member, (_cand_idx, reads)) in std::iter::zip(members, member_reads) {
                    let (child_idx, outcome) = match member {
                        CoalescedIndexedMember::Indexed { child_idx, .. } => {
                            (child_idx, indexed.compute(child_idx, reads, &ctx)?)
                        }
                        CoalescedIndexedMember::Step { child_idx, step } => {
                            (child_idx, step.run(reads, &ctx)?)
                        }
                    };
                    outcomes.push((child_idx, outcome));
                }
                outcomes
            };
            let nested_budget = child_budget.into_nested();
            let mut batch = if wants_values {
                SmallVec::with_capacity(outcomes.len())
            } else {
                SmallVec::new()
            };
            for (child_idx, outcome) in outcomes {
                let val = match outcome_step(outcome)? {
                    ControlFlow::Break(value) => value,
                    ControlFlow::Continue(next) => {
                        async_drive_with_state(
                            next,
                            input,
                            options,
                            resources,
                            state,
                            nested_budget,
                        )
                        .await?
                    }
                };
                if wants_values {
                    batch.push((child_idx, val));
                }
            }
            Ok(batch)
        }
    }
}

/// Execute one [`TaskForkWork`] item asynchronously.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
async fn async_run_task_fork_work<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    work_idx: usize,
    item: TaskForkWork<'a>,
    wants_values: bool,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<SmallVec<[(usize, TaskValue<'a>); 1]>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, work_idx);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index: work_idx,
    });
    match item {
        TaskForkWork::Single { child_idx, step } => {
            let val =
                async_drive_task_step(step, input, options, resources, state, child_budget).await?;
            if wants_values {
                Ok(SmallVec::from_buf([(child_idx, val)]))
            } else {
                Ok(SmallVec::new())
            }
        }
        TaskForkWork::Group { group, steps } => {
            let outcomes = {
                let _permit = match child_budget.limit() {
                    Some(limit) => {
                        child_budget
                            .acquire_async(estimate_ranges_bytes(&group.fetch_ranges, limit))
                            .await
                    }
                    None => BudgetPermit::empty(),
                };
                let raw =
                    async_fetch_range_slice(&group.fetch_ranges, input, options, resources, state)
                        .await?;
                let member_reads = group.split_reads(raw)?;
                let ctx = ComputeCtx::new(resources.compute().clone());
                let mut outcomes =
                    SmallVec::<[(usize, Outcome<'a>); 1]>::with_capacity(steps.len());
                for ((child_idx, step), (_cand_idx, reads)) in std::iter::zip(steps, member_reads) {
                    outcomes.push((child_idx, step.run(reads, &ctx)?));
                }
                outcomes
            };
            let nested_budget = child_budget.into_nested();
            let mut batch = if wants_values {
                SmallVec::with_capacity(outcomes.len())
            } else {
                SmallVec::new()
            };
            for (child_idx, outcome) in outcomes {
                let val = match outcome_step(outcome)? {
                    ControlFlow::Break(value) => value,
                    ControlFlow::Continue(next) => {
                        async_drive_with_state(
                            next,
                            input,
                            options,
                            resources,
                            state,
                            nested_budget,
                        )
                        .await?
                    }
                };
                if wants_values {
                    batch.push((child_idx, val));
                }
            }
            Ok(batch)
        }
    }
}

/// Execute an [`Outcome::Fork`] asynchronously, dropping `children` before invoking `join`.
#[cfg(feature = "async")]
async fn drive_fork_async<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'a>,
    join: Option<Join<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Outcome<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let len = children.len();
    if len == 0 {
        drop(children);
        return Ok(apply_join(join, Some(Vec::new()), &ctx)?);
    }
    let wants_values = join.as_ref().is_some_and(Join::wants_values);
    if len == 1 {
        let value = match children {
            Children::Tasks(mut tasks) => {
                let Some(child) = tasks.pop() else {
                    return Ok(apply_join(join, Some(Vec::new()), &ctx)?);
                };
                drop(tasks);
                async_drive_with_state(child, input, options, resources, state, parent_budget)
                    .await?
            }
            Children::Indexed(indexed) => {
                let step = indexed.step(0)?;
                let val = async_drive_indexed_step(
                    &*indexed,
                    0,
                    step,
                    input,
                    options,
                    resources,
                    state,
                    parent_budget,
                )
                .await?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return Ok(apply_join(join, values, &ctx)?);
    }

    let child_conc = children.child_concurrency();
    let (_, base_inner_resources) = split_fork_resources(len, &child_conc, resources);
    let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
    if let Some(coalescing) = coalescing {
        let values = match children {
            Children::Tasks(tasks) => {
                let work = plan_fork_tasks(tasks, coalescing, &ctx, state)?;
                if work.is_empty() {
                    wants_values.then(|| (0..len).map(|_| TaskValue::None).collect())
                } else {
                    let io_outer = effective_io_limit(work.len(), resources);
                    let inner_resources =
                        with_split_io_target(base_inner_resources, resources.io_target(), io_outer);
                    let inner_resources = &inner_resources;
                    let local_budget = resources
                        .fetched_bytes_limit()
                        .map(|limit| ByteBudget::new(limit, work.len(), parent_budget.budget()));
                    let budget_ref = local_budget.as_ref();
                    let mut iter = work.into_iter().enumerate();
                    let mut pending = FuturesUnordered::new();
                    for _ in 0..io_outer {
                        let Some((w_idx, item)) = iter.next() else {
                            break;
                        };
                        pending.push(async_run_task_fork_work(
                            w_idx,
                            item,
                            wants_values,
                            input,
                            options,
                            inner_resources,
                            state,
                            budget_ref,
                        ));
                    }
                    let mut batches = if wants_values {
                        Vec::with_capacity(pending.len() + iter.len())
                    } else {
                        Vec::new()
                    };
                    while let Some(res) = pending.next().await {
                        let batch = res?;
                        if wants_values {
                            batches.push(batch);
                        }
                        if let Some((w_idx, item)) = iter.next() {
                            pending.push(async_run_task_fork_work(
                                w_idx,
                                item,
                                wants_values,
                                input,
                                options,
                                inner_resources,
                                state,
                                budget_ref,
                            ));
                        }
                    }
                    wants_values.then(|| collect_indexed_values(len, batches))
                }
            }
            Children::Indexed(indexed) => {
                let res = {
                    let indexed_ref: &(dyn IndexedTasks<'a> + 'a) = &*indexed;
                    let work = plan_fork_indexed(indexed_ref, coalescing, &ctx, state)?;
                    if work.is_empty() {
                        wants_values.then(|| (0..len).map(|_| TaskValue::None).collect())
                    } else {
                        let io_outer = effective_io_limit(work.len(), resources);
                        let inner_resources = with_split_io_target(
                            base_inner_resources,
                            resources.io_target(),
                            io_outer,
                        );
                        let inner_resources = &inner_resources;
                        let local_budget = resources.fetched_bytes_limit().map(|limit| {
                            ByteBudget::new(limit, work.len(), parent_budget.budget())
                        });
                        let budget_ref = local_budget.as_ref();
                        let mut iter = work.into_iter().enumerate();
                        let mut pending = FuturesUnordered::new();
                        for _ in 0..io_outer {
                            let Some((w_idx, item)) = iter.next() else {
                                break;
                            };
                            pending.push(async_run_indexed_fork_work(
                                w_idx,
                                item,
                                indexed_ref,
                                wants_values,
                                input,
                                options,
                                inner_resources,
                                state,
                                budget_ref,
                            ));
                        }
                        let mut batches = if wants_values {
                            Vec::with_capacity(pending.len() + iter.len())
                        } else {
                            Vec::new()
                        };
                        while let Some(res) = pending.next().await {
                            let batch = res?;
                            if wants_values {
                                batches.push(batch);
                            }
                            if let Some((w_idx, item)) = iter.next() {
                                pending.push(async_run_indexed_fork_work(
                                    w_idx,
                                    item,
                                    indexed_ref,
                                    wants_values,
                                    input,
                                    options,
                                    inner_resources,
                                    state,
                                    budget_ref,
                                ));
                            }
                        }
                        wants_values.then(|| collect_indexed_values(len, batches))
                    }
                };
                drop(indexed);
                res
            }
        };
        return Ok(apply_join(join, values, &ctx)?);
    }

    let io_outer = effective_io_limit(len, resources);
    let inner_resources =
        with_split_io_target(base_inner_resources, resources.io_target(), io_outer);
    let inner_resources = &inner_resources;
    let local_budget = resources
        .fetched_bytes_limit()
        .map(|limit| ByteBudget::new(limit, len, parent_budget.budget()));
    let budget_ref = local_budget.as_ref();
    let values = match children {
        Children::Tasks(tasks) => {
            let mut iter = tasks.into_iter().enumerate();
            if wants_values {
                let mut pending = FuturesOrdered::new();
                for _ in 0..io_outer {
                    let Some((i, child)) = iter.next() else {
                        break;
                    };
                    pending.push_back(async_drive_fork_task_child(
                        child,
                        i,
                        input,
                        options,
                        inner_resources,
                        state,
                        budget_ref,
                    ));
                }
                let mut collected = Vec::with_capacity(len);
                while let Some(res) = pending.next().await {
                    collected.push(res?);
                    if let Some((i, child)) = iter.next() {
                        pending.push_back(async_drive_fork_task_child(
                            child,
                            i,
                            input,
                            options,
                            inner_resources,
                            state,
                            budget_ref,
                        ));
                    }
                }
                Some(collected)
            } else {
                let mut pending = FuturesUnordered::new();
                for _ in 0..io_outer {
                    let Some((i, child)) = iter.next() else {
                        break;
                    };
                    pending.push(async_drive_fork_task_child(
                        child,
                        i,
                        input,
                        options,
                        inner_resources,
                        state,
                        budget_ref,
                    ));
                }
                while let Some(res) = pending.next().await {
                    let _ = res?;
                    if let Some((i, child)) = iter.next() {
                        pending.push(async_drive_fork_task_child(
                            child,
                            i,
                            input,
                            options,
                            inner_resources,
                            state,
                            budget_ref,
                        ));
                    }
                }
                None
            }
        }
        Children::Indexed(indexed) => {
            let res = {
                let indexed_ref: &(dyn IndexedTasks<'a> + 'a) = &*indexed;
                let mut iter = 0..len;
                if wants_values {
                    let mut pending = FuturesOrdered::new();
                    for _ in 0..io_outer {
                        let Some(i) = iter.next() else {
                            break;
                        };
                        pending.push_back(async_drive_indexed_child(
                            indexed_ref,
                            i,
                            input,
                            options,
                            inner_resources,
                            state,
                            budget_ref,
                        ));
                    }
                    let mut collected = Vec::with_capacity(len);
                    while let Some(res) = pending.next().await {
                        collected.push(res?);
                        if let Some(i) = iter.next() {
                            pending.push_back(async_drive_indexed_child(
                                indexed_ref,
                                i,
                                input,
                                options,
                                inner_resources,
                                state,
                                budget_ref,
                            ));
                        }
                    }
                    Some(collected)
                } else {
                    let mut pending = FuturesUnordered::new();
                    for _ in 0..io_outer {
                        let Some(i) = iter.next() else {
                            break;
                        };
                        pending.push(async_drive_indexed_child(
                            indexed_ref,
                            i,
                            input,
                            options,
                            inner_resources,
                            state,
                            budget_ref,
                        ));
                    }
                    while let Some(res) = pending.next().await {
                        let _ = res?;
                        if let Some(i) = iter.next() {
                            pending.push(async_drive_indexed_child(
                                indexed_ref,
                                i,
                                input,
                                options,
                                inner_resources,
                                state,
                                budget_ref,
                            ));
                        }
                    }
                    None
                }
            };
            drop(indexed);
            res
        }
    };
    Ok(apply_join(join, values, &ctx)?)
}

/// Drive a nested read [`Task`] asynchronously sharing a parent drive's read-only [`DriveState`].
#[cfg(feature = "async")]
async fn async_drive_with_state<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let mut discard_value = false;
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let prepared = prepare_step(
                    &step,
                    effective_read_coalescing(resources, input.read_hints().coalescing),
                )?;
                let (reads, permit) =
                    async_fetch_shared(prepared, input, options, resources, state, budget).await?;
                let out = step.run(reads, &ctx)?;
                if permit.is_active() {
                    budget = budget.into_nested();
                }
                drop(permit);
                out
            }
        };
        match outcome {
            Outcome::Value(value) => {
                return Ok(if discard_value {
                    TaskValue::None
                } else {
                    value
                });
            }
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                let len = children.len();
                let next_outcome = if len == 0 {
                    drop(children);
                    apply_join(join, Some(Vec::new()), &ctx)?
                } else if len == 1 && join.is_none() {
                    discard_value = true;
                    match children {
                        Children::Tasks(mut tasks) => {
                            let Some(child) = tasks.pop() else {
                                return Ok(TaskValue::None);
                            };
                            task = child;
                            continue;
                        }
                        Children::Indexed(indexed) => match indexed.step(0)? {
                            ChildStep::Skip => {
                                drop(indexed);
                                return Ok(TaskValue::None);
                            }
                            ChildStep::Compute { .. } => {
                                let out = indexed.compute(0, Reads::Missing, &ctx)?;
                                drop(indexed);
                                out
                            }
                            ChildStep::Read {
                                source,
                                intent,
                                hint,
                            } => {
                                task = indexed_read_to_task(indexed, 0, source, intent, hint)?;
                                continue;
                            }
                        },
                    }
                } else {
                    drive_fork_async_boxed(children, join, input, options, resources, state, budget)
                        .await?
                };
                match outcome_step(next_outcome)? {
                    ControlFlow::Break(value) => {
                        return Ok(if discard_value {
                            TaskValue::None
                        } else {
                            value
                        });
                    }
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { .. } => {
                return Err(CodecError::Other(
                    "read driver encountered a write outcome".to_string(),
                )
                .into());
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

/// Drive a root read [`Task`] asynchronously using a caller-owned [`DriveState`].
#[cfg(feature = "async")]
async fn async_drive_root_with_state<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let mut discard_value = false;
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let prepared = prepare_step(
                    &step,
                    effective_read_coalescing(resources, input.read_hints().coalescing),
                )?;
                let reads = async_fetch_root(prepared, input, options, resources, state).await?;
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => {
                return Ok(if discard_value {
                    TaskValue::None
                } else {
                    value
                });
            }
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                let len = children.len();
                let next_outcome = if len == 0 {
                    drop(children);
                    apply_join(join, Some(Vec::new()), &ctx)?
                } else if len == 1 && join.is_none() {
                    discard_value = true;
                    match children {
                        Children::Tasks(mut tasks) => {
                            let Some(child) = tasks.pop() else {
                                return Ok(TaskValue::None);
                            };
                            task = child;
                            continue;
                        }
                        Children::Indexed(indexed) => match indexed.step(0)? {
                            ChildStep::Skip => {
                                drop(indexed);
                                return Ok(TaskValue::None);
                            }
                            ChildStep::Compute { .. } => {
                                let out = indexed.compute(0, Reads::Missing, &ctx)?;
                                drop(indexed);
                                out
                            }
                            ChildStep::Read {
                                source,
                                intent,
                                hint,
                            } => {
                                task = indexed_read_to_task(indexed, 0, source, intent, hint)?;
                                continue;
                            }
                        },
                    }
                } else {
                    drive_fork_async_boxed(
                        children,
                        join,
                        input,
                        options,
                        resources,
                        state,
                        BudgetContext::None,
                    )
                    .await?
                };
                match outcome_step(next_outcome)? {
                    ControlFlow::Break(value) => {
                        return Ok(if discard_value {
                            TaskValue::None
                        } else {
                            value
                        });
                    }
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { .. } => {
                return Err(CodecError::Other(
                    "read driver encountered a write outcome".to_string(),
                )
                .into());
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

/// Drive a `prepare_decode` task followed by a dependent read task asynchronously sharing one
/// [`DriveState`].
#[cfg(feature = "async")]
pub(crate) async fn async_drive_prepare_then<'a, R, H, F>(
    prepare_task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    then: F,
) -> Result<ControlFlow<R, TaskValue<'a>>, CodecIoError>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized,
    F: FnOnce(TaskValue<'static>) -> Result<ControlFlow<R, Task<'a>>, CodecError>,
{
    let mut state = DriveState::new(input.read_hints());
    let prepared =
        async_drive_root_with_state(prepare_task, input, options, resources, &mut state).await?;
    match then(prepared)? {
        ControlFlow::Break(early) => Ok(ControlFlow::Break(early)),
        ControlFlow::Continue(next_task) => Ok(ControlFlow::Continue(
            async_drive_root_with_state(next_task, input, options, resources, &mut state).await?,
        )),
    }
}

/// Drive a read [`Task`] asynchronously without speculative prefetching or conditional-read state.
#[cfg(feature = "async")]
pub(super) async fn async_drive_plain<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let state = DriveState::default();
    async_drive_with_state(task, input, options, resources, &state, BudgetContext::None).await
}

/// Drive a sans-I/O read [`Task`] to completion against an asynchronous byte partial decoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, if `task` yields a write outcome,
/// or if reading from `input` fails.
#[cfg(feature = "async")]
pub async fn async_drive<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let mut state = DriveState::new(input.read_hints());
    async_drive_root_with_state(task, input, options, resources, &mut state).await
}

/// Drive a sans-I/O write [`Task`] to completion against an asynchronous byte partial encoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, or if reading from or writing to
/// `handle` fails.
#[cfg(feature = "async")]
pub async fn async_drive_write<'a, H: AsyncBytesPartialEncoderTraits + ?Sized>(
    mut task: Task<'a>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let state = DriveState::default();
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let prepared = prepare_step(
                    &step,
                    effective_read_coalescing(resources, handle.read_hints().coalescing),
                )?;
                let reads = async_fetch_plain(prepared, handle, options, resources).await?;
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                let next_outcome = if children.is_empty() {
                    drop(children);
                    apply_join(join, Some(Vec::new()), &ctx)?
                } else {
                    drive_fork_async_boxed(
                        children,
                        join,
                        handle,
                        options,
                        resources,
                        &state,
                        BudgetContext::None,
                    )
                    .await?
                };
                match outcome_step(next_outcome)? {
                    ControlFlow::Break(value) => return Ok(value),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { ops, then } => {
                async_apply_write_ops(ops, handle, options, resources).await?;
                return Ok(then.map_or(TaskValue::None, |b| *b));
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

/// Inline equivalents of the synchronous chunk I/O pool API, which `wasm32` lacks.
#[cfg(target_arch = "wasm32")]
mod wasm_chunk_io {
    use crate::array::Resources;

    /// See the native `ChunkWork`.
    #[expect(dead_code, reason = "chunks are not budgeted without an I/O pool")]
    pub(crate) enum ChunkWork<F, P> {
        Fetch { job: F, budget_bytes: usize },
        Pool { job: P, budget_bytes: usize },
    }

    /// See the native `ChunkIoProbe`: there is no I/O pool to help.
    pub(crate) struct ChunkIoProbe;

    impl ChunkIoProbe {
        pub(crate) fn new(
            _num_chunks: usize,
            _io_outer: usize,
            _compute_outer: usize,
            _resources: &Resources,
        ) -> Option<Self> {
            None
        }

        pub(crate) fn begin(&self) -> Option<ChunkIoSample> {
            Some(ChunkIoSample)
        }

        pub(crate) fn end_fetch(&self, _sample: ChunkIoSample) {}

        pub(crate) fn end_run(&self, _sample: ChunkIoSample) {}
    }

    /// See the native `ChunkIoSample`.
    #[derive(Copy, Clone)]
    pub(crate) struct ChunkIoSample;

    impl ChunkIoSample {
        pub(crate) fn restart(self) -> Self {
            self
        }

        pub(crate) fn is_timed(self) -> bool {
            false
        }
    }

    /// Run the chunks `items` serially.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn drive_chunks_on_pool<Item, F, P, Fetched, Out, E>(
        items: Vec<Item>,
        _io_outer: usize,
        _compute_outer: usize,
        _resources: &Resources,
        mut prepare: impl FnMut(Item) -> Result<ChunkWork<F, P>, E>,
        fetch: &impl Fn(F) -> Result<Fetched, E>,
        compute: &impl Fn(Fetched) -> Result<Out, E>,
        run: &impl Fn(P) -> Result<Out, E>,
        mut on_output: impl FnMut(Out),
    ) -> Result<(), E> {
        for item in items {
            on_output(match prepare(item)? {
                ChunkWork::Fetch { job, .. } => compute(fetch(job)?)?,
                ChunkWork::Pool { job, .. } => run(job)?,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::array::{Resources, data_type};
    use smallvec::SmallVec;
    use zarrs_chunk_grid::ArraySubset;
    use zarrs_codec::plan::{
        ByteSource, ChildStep, Children, ComputeCtx, IndexedTasks, Join, Outcome, ReadIntent,
        Reads, StepHint, SubdividedTarget, Task, TaskValue,
    };
    use zarrs_codec::{
        ArrayBytes, CodecError, CodecOptions, CowBytes, RecommendedConcurrency,
        decode_into_array_bytes_target,
    };
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StoreKey, SyncWritableStorageTraits};

    use super::{CodecIoError, drive, drive_write};
    #[cfg(feature = "async")]
    use super::{async_drive, async_drive_write};

    fn synthetic_present_task() -> Task<'static> {
        Task::read(
            ByteSource::external(),
            &[ByteRange::FromStart(1, Some(2)), ByteRange::Suffix(2)][..],
            |reads, _| {
                let Reads::Present { slices, .. } = reads else {
                    panic!("expected present");
                };
                assert_eq!(slices.len(), 2);
                let mut combined = Vec::new();
                combined.extend_from_slice(&slices[0]);
                combined.extend_from_slice(&slices[1]);
                Ok(Outcome::Next(Box::new(Task::read(
                    ByteSource::external(),
                    [ByteRange::FromStart(4, Some(2))],
                    move |reads2, _| {
                        let Reads::Present { mut slices, .. } = reads2 else {
                            panic!("expected present");
                        };
                        combined.extend_from_slice(&slices.pop().unwrap());
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(combined))))
                    },
                ))))
            },
        )
    }

    fn trampoline_task(hops: usize) -> Task<'static> {
        if hops == 0 {
            Task::value(TaskValue::Bytes(CowBytes::from(vec![99])))
        } else {
            Task::compute(move |_| Ok(Outcome::Next(Box::new(trampoline_task(hops - 1)))))
        }
    }

    struct IndexedReadTasks {
        source: ByteSource<'static>,
        ranges: Vec<Option<(u64, u64)>>,
        nested_at: Option<usize>,
    }

    impl IndexedTasks<'static> for IndexedReadTasks {
        fn len(&self) -> usize {
            self.ranges.len()
        }

        fn child_concurrency(&self) -> RecommendedConcurrency {
            RecommendedConcurrency::new_maximum(2)
        }

        fn step(&self, index: usize) -> Result<ChildStep<'static>, CodecError> {
            if self.nested_at == Some(index) {
                return Ok(ChildStep::Compute {
                    hint: StepHint::default(),
                });
            }
            match self.ranges[index] {
                None => Ok(ChildStep::Skip),
                Some((offset, len)) => Ok(ChildStep::Read {
                    source: self.source.interval(offset, len)?,
                    intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
                    hint: StepHint { compute_bytes: len },
                }),
            }
        }

        fn compute(
            &self,
            index: usize,
            reads: Reads<'static>,
            _ctx: &ComputeCtx,
        ) -> Result<Outcome<'static>, CodecError> {
            if self.nested_at == Some(index) {
                let inner = Arc::new(Self {
                    source: self.source.interval(0, 4)?,
                    ranges: vec![Some((0, 2)), Some((2, 2))],
                    nested_at: None,
                });
                return Ok(Outcome::Fork {
                    children: Children::Indexed(inner),
                    join: Some(Join::collect(|vals, _| {
                        let mut out = Vec::new();
                        for v in vals {
                            let TaskValue::Bytes(b) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(out))))
                    })),
                });
            }
            let Reads::Present { mut slices, .. } = reads else {
                return Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(Vec::new()))));
            };
            Ok(Outcome::Value(TaskValue::Bytes(slices.pop().unwrap())))
        }
    }

    struct OwnedTargetTasks {
        source: ByteSource<'static>,
        target: SubdividedTarget<'static>,
        len: usize,
    }

    impl IndexedTasks<'static> for OwnedTargetTasks {
        fn len(&self) -> usize {
            self.len
        }

        fn step(&self, index: usize) -> Result<ChildStep<'static>, CodecError> {
            Ok(ChildStep::Read {
                source: self.source.interval((index * 2) as u64, 2)?,
                intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
                hint: StepHint::default(),
            })
        }

        fn compute(
            &self,
            index: usize,
            reads: Reads<'static>,
            _ctx: &ComputeCtx,
        ) -> Result<Outcome<'static>, CodecError> {
            let Reads::Present { mut slices, .. } = reads else {
                return Err(CodecError::Other("missing".to_string()));
            };
            let bytes = slices.pop().unwrap();
            let mut slot = self.target.take(index)?;
            decode_into_array_bytes_target(&ArrayBytes::new_flen(bytes), &mut slot)?;
            Ok(Outcome::done())
        }
    }

    fn fork_owned_output_task() -> Task<'static> {
        let subsets = (0..4usize).map(|i| {
            Some(ArraySubset::new_with_ranges(&[
                (i * 2) as u64..((i + 1) * 2) as u64
            ]))
        });
        // SAFETY: 4 disjoint 2-byte segments covering 0..8.
        let (owned, subdivided) =
            unsafe { SubdividedTarget::new_owned(&data_type::uint8(), &[8], subsets) }
                .unwrap()
                .unwrap();
        let indexed = Arc::new(OwnedTargetTasks {
            source: ByteSource::external(),
            target: subdivided,
            len: 4,
        });
        Task::ready(Outcome::Fork {
            children: Children::Indexed(indexed),
            join: Some(Join::then(move |_| {
                // Verifies driver dropped `children` before invoking `join`.
                // SAFETY: all 4 segments initialized and children dropped.
                let bytes = unsafe { owned.into_array_bytes() }?;
                Ok(Outcome::Value(TaskValue::Array(bytes)))
            })),
        })
    }

    #[test]
    fn sync_driver_synthetic_tasks() {
        let store = Arc::new(MemoryStore::new());
        let present_key = StoreKey::new("present").unwrap();
        let missing_key = StoreKey::new("missing").unwrap();
        store
            .set(&present_key, CowBytes::from((0u8..10).collect::<Vec<_>>()))
            .unwrap();
        let present = (store.clone(), present_key);
        let missing = (store, missing_key);
        let options = CodecOptions::default();
        let resources = Resources::default();

        // Immediate ready tasks
        assert!(matches!(
            drive(Task::done(), &missing, &options, &resources).unwrap(),
            TaskValue::None
        ));
        let val = drive(
            Task::value(TaskValue::Bytes(CowBytes::Borrowed(&[5, 6]))),
            &missing,
            &options,
            &resources,
        )
        .unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[5, 6]);

        // Multi-range + single-range Next hop
        let val = drive(synthetic_present_task(), &present, &options, &resources).unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[1, 2, 8, 9, 4, 5]);

        // Missing key returns Reads::Missing
        let val = drive(
            Task::read(
                ByteSource::external(),
                [ByteRange::FromStart(0, None)],
                |reads, _| {
                    assert!(matches!(reads, Reads::Missing));
                    Ok(Outcome::done())
                },
            ),
            &missing,
            &options,
            &resources,
        )
        .unwrap();
        assert!(matches!(val, TaskValue::None));

        // Empty range slice succeeds on present key
        let val = drive(
            Task::read(ByteSource::external(), &[][..], |reads, _| {
                let Reads::Present { slices, .. } = reads else {
                    panic!("expected present");
                };
                assert!(slices.is_empty());
                Ok(Outcome::done())
            }),
            &present,
            &options,
            &resources,
        )
        .unwrap();
        assert!(matches!(val, TaskValue::None));

        // Out-of-bounds range propagates error
        let err = drive(
            Task::read(
                ByteSource::external(),
                [ByteRange::FromStart(8, Some(5))],
                |_, _| Ok(Outcome::done()),
            ),
            &present,
            &options,
            &resources,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CodecIoError::Storage(zarrs_storage::StorageError::InvalidByteRangeError(_))
                | CodecIoError::Codec(CodecError::InvalidByteRangeError(_))
        ));

        // Deep trampoline runs iteratively
        let val = drive(trampoline_task(1_000), &missing, &options, &resources).unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[99]);
    }

    #[test]
    fn sync_driver_fork_variants_and_nesting() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("obj").unwrap();
        store
            .set(&key, CowBytes::from((0u8..10).collect::<Vec<_>>()))
            .unwrap();
        let handle = (store, key);
        let options = CodecOptions::default();

        for compute_target in [1usize, 4] {
            let resources = Resources::default().with_compute_target(compute_target);

            // 0 children with Collect
            let val = drive(
                Task::ready(Outcome::Fork {
                    children: Children::Tasks(Vec::new()),
                    join: Some(Join::collect(|vals, _| {
                        assert!(vals.is_empty());
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![11]))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap();
            let TaskValue::Bytes(b) = val else {
                panic!("expected Bytes");
            };
            assert_eq!(b.as_ref(), &[11]);

            // 1 child inline with join: None
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_c = Arc::clone(&hits);
            let val = drive(
                Task::ready(Outcome::Fork {
                    children: Children::Tasks(vec![Task::compute(move |_| {
                        hits_c.fetch_add(1, Ordering::Relaxed);
                        Ok(Outcome::done())
                    })]),
                    join: None,
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap();
            assert!(matches!(val, TaskValue::None));
            assert_eq!(hits.load(Ordering::Relaxed), 1);

            // Indexed fork with Skip, Read, nested Fork, and Collect preserving order
            let indexed = Arc::new(IndexedReadTasks {
                source: ByteSource::external(),
                ranges: vec![Some((6, 2)), None, Some((0, 0)), Some((8, 2))],
                nested_at: Some(2),
            });
            let val = drive(
                Task::ready(Outcome::Fork {
                    children: Children::Indexed(indexed),
                    join: Some(Join::collect(|vals, _| {
                        assert_eq!(vals.len(), 4);
                        assert!(matches!(vals[1], TaskValue::None));
                        let mut out = Vec::new();
                        for (idx, v) in vals.into_iter().enumerate() {
                            if idx == 1 {
                                continue;
                            }
                            let TaskValue::Bytes(b) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(out))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap();
            let TaskValue::Bytes(b) = val else {
                panic!("expected Bytes");
            };
            assert_eq!(b.as_ref(), &[6, 7, 0, 1, 2, 3, 8, 9]);

            // OwnedOutput + SubdividedTarget verifies children dropped before Join::Then
            let val = drive(fork_owned_output_task(), &handle, &options, &resources).unwrap();
            let TaskValue::Array(arr) = val else {
                panic!("expected Array");
            };
            assert_eq!(
                arr.into_fixed().unwrap().as_ref(),
                &[0, 1, 2, 3, 4, 5, 6, 7]
            );

            // Child error propagation
            let err = drive(
                Task::ready(Outcome::Fork {
                    children: Children::Tasks(vec![
                        Task::done(),
                        Task::compute(|_| Err(CodecError::Other("boom".to_string()))),
                    ]),
                    join: None,
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap_err();
            assert!(err.to_string().contains("boom"));
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_driver_synthetic_tasks() {
        let store = Arc::new(MemoryStore::new());
        let present_key = StoreKey::new("present").unwrap();
        let missing_key = StoreKey::new("missing").unwrap();
        store
            .set(&present_key, CowBytes::from((0u8..10).collect::<Vec<_>>()))
            .unwrap();
        let present = (store.clone(), present_key);
        let missing = (store, missing_key);
        let options = CodecOptions::default();
        let resources = Resources::default();

        // Immediate ready task
        assert!(matches!(
            async_drive(Task::done(), &missing, &options, &resources)
                .await
                .unwrap(),
            TaskValue::None
        ));

        // Multi-range + single-range Next hop
        let val = async_drive(synthetic_present_task(), &present, &options, &resources)
            .await
            .unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[1, 2, 8, 9, 4, 5]);

        // Missing key returns Reads::Missing
        let val = async_drive(
            Task::read(
                ByteSource::external(),
                [ByteRange::FromStart(0, None)],
                |reads, _| {
                    assert!(matches!(reads, Reads::Missing));
                    Ok(Outcome::done())
                },
            ),
            &missing,
            &options,
            &resources,
        )
        .await
        .unwrap();
        assert!(matches!(val, TaskValue::None));

        // Deep trampoline runs iteratively
        let val = async_drive(trampoline_task(1_000), &missing, &options, &resources)
            .await
            .unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[99]);

        // In-memory ByteSource is serviced inline without touching external storage
        let mem = ByteSource::memory(CowBytes::from(vec![10u8, 20, 30, 40]));
        let val = async_drive(
            Task::read(
                mem,
                vec![ByteRange::FromStart(1, Some(2)), ByteRange::Suffix(1)],
                |reads, _| {
                    let Reads::Present { slices, .. } = reads else {
                        panic!("expected Present");
                    };
                    Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(
                        [slices[0].as_ref(), slices[1].as_ref()].concat(),
                    ))))
                },
            ),
            &missing,
            &options,
            &resources,
        )
        .await
        .unwrap();
        let TaskValue::Bytes(b) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[20, 30, 40]);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_driver_fork_variants_and_nesting() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("obj").unwrap();
        store
            .set(&key, CowBytes::from((0u8..10).collect::<Vec<_>>()))
            .unwrap();
        let handle = (store, key);
        let options = CodecOptions::default();

        for compute_target in [1usize, 4] {
            let resources = Resources::default().with_compute_target(compute_target);

            // 0 children with Then
            let val = async_drive(
                Task::ready(Outcome::Fork {
                    children: Children::Tasks(Vec::new()),
                    join: Some(Join::then(|_| {
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![22]))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            let TaskValue::Bytes(b) = val else {
                panic!("expected Bytes");
            };
            assert_eq!(b.as_ref(), &[22]);

            // 1 indexed child inline (join: None) discards child value and returns None
            let single = Arc::new(IndexedReadTasks {
                source: ByteSource::external(),
                ranges: vec![Some((3, 3))],
                nested_at: None,
            });
            let val = async_drive(
                Task::ready(Outcome::Fork {
                    children: Children::Indexed(single),
                    join: None,
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            assert!(matches!(val, TaskValue::None));

            // 1 indexed child with Collect
            let single2 = Arc::new(IndexedReadTasks {
                source: ByteSource::external(),
                ranges: vec![Some((3, 3))],
                nested_at: None,
            });
            let val = async_drive(
                Task::ready(Outcome::Fork {
                    children: Children::Indexed(single2),
                    join: Some(Join::collect(|mut vals, _| {
                        Ok(Outcome::Value(vals.pop().unwrap()))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            let TaskValue::Bytes(b) = val else {
                panic!("expected Bytes");
            };
            assert_eq!(b.as_ref(), &[3, 4, 5]);

            // Multi-child Indexed fork with Skip, Read, nested 2-child Fork, and Collect
            let indexed = Arc::new(IndexedReadTasks {
                source: ByteSource::external(),
                ranges: vec![Some((6, 2)), None, Some((0, 0)), Some((8, 2))],
                nested_at: Some(2),
            });
            let val = async_drive(
                Task::ready(Outcome::Fork {
                    children: Children::Indexed(indexed),
                    join: Some(Join::collect(|vals, _| {
                        assert_eq!(vals.len(), 4);
                        assert!(matches!(vals[1], TaskValue::None));
                        let mut out = Vec::new();
                        for (idx, v) in vals.into_iter().enumerate() {
                            if idx == 1 {
                                continue;
                            }
                            let TaskValue::Bytes(b) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(out))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            let TaskValue::Bytes(b) = val else {
                panic!("expected Bytes");
            };
            assert_eq!(b.as_ref(), &[6, 7, 0, 1, 2, 3, 8, 9]);

            // OwnedOutput + SubdividedTarget verifies children dropped before Join::Then
            let val = async_drive(fork_owned_output_task(), &handle, &options, &resources)
                .await
                .unwrap();
            let TaskValue::Array(arr) = val else {
                panic!("expected Array");
            };
            assert_eq!(
                arr.into_fixed().unwrap().as_ref(),
                &[0, 1, 2, 3, 4, 5, 6, 7]
            );

            // Error propagation in multi-child fork
            let err = async_drive(
                Task::ready(Outcome::Fork {
                    children: Children::Tasks(vec![
                        Task::done(),
                        Task::compute(|_| Err(CodecError::Other("async-boom".to_string()))),
                    ]),
                    join: None,
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("async-boom"));
        }
    }

    #[test]
    fn sync_drive_size_intents_and_write_ops() {
        use zarrs_codec::plan::WriteOp;
        use zarrs_codec::stream::BytePayload;
        use zarrs_storage::byte_range::ByteRangeIterator;
        use zarrs_storage::{
            PartialReadMeta, PartialReadOptions, StorageError, SyncReadableStorageTraits,
        };

        /// Handle that intentionally omits `total_size` from `partial_decode_many_with_meta` to
        /// exercise the single `size()` fallback.
        struct NoMetaSizeHandle {
            data: Option<Vec<u8>>,
            size_calls: AtomicUsize,
        }

        impl crate::array::codec::SyncBytesPartialDecoderTraits for NoMetaSizeHandle {
            fn exists(&self) -> Result<bool, StorageError> {
                Ok(self.data.is_some())
            }

            fn size(&self) -> Result<Option<u64>, StorageError> {
                self.size_calls.fetch_add(1, Ordering::Relaxed);
                Ok(self.data.as_ref().map(|d| d.len() as u64))
            }

            fn size_held(&self) -> usize {
                self.data.as_ref().map_or(0, Vec::len)
            }

            fn partial_decode_many(
                &self,
                decoded_regions: ByteRangeIterator,
                _options: &CodecOptions,
                _resources: &Resources,
            ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
                let Some(data) = &self.data else {
                    return Ok(None);
                };
                Ok(Some(
                    zarrs_storage::byte_range::extract_byte_ranges(data, decoded_regions)?
                        .into_iter()
                        .map(CowBytes::from)
                        .collect(),
                ))
            }

            fn partial_decode_many_with_meta(
                &self,
                decoded_regions: ByteRangeIterator,
                options: &CodecOptions,
                resources: &Resources,
                _read_options: &PartialReadOptions<'_>,
            ) -> Result<Option<(Vec<CowBytes<'_>>, PartialReadMeta)>, StorageError> {
                Ok(self
                    .partial_decode_many(decoded_regions, options, resources)?
                    .map(|slices| (slices, PartialReadMeta::default())))
            }

            fn supports_partial_decode(&self) -> bool {
                true
            }
        }

        let options = CodecOptions::default();
        let resources = Resources::default();

        // 1. MemoryStore reports total_size in partial_decode_many_with_meta with 0 size_key calls.
        let store = Arc::new(
            zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter::new(
                Arc::new(MemoryStore::new()),
            ),
        );
        let key = StoreKey::new("size-test").unwrap();
        store
            .set(&key, CowBytes::from((0u8..12).collect::<Vec<_>>()))
            .unwrap();
        let handle = (store.clone(), key.clone());
        store.reset();

        let task = Task::read_with_size(
            ByteSource::external().strip(1, 2).unwrap(),
            [ByteRange::Suffix(3)],
            |reads, _| {
                let Reads::Present { slices, total_size } = reads else {
                    panic!("expected present");
                };
                assert_eq!(total_size, Some(9));
                assert_eq!(slices[0].as_ref(), &[7, 8, 9]);
                Ok(Outcome::done())
            },
        );
        drive(task, &handle, &options, &resources).unwrap();
        assert_eq!(store.reads(), 1);
        assert_eq!(store.size_queries(), 0);

        // 2. Fallback to single size() call when meta.total_size is None.
        let no_meta = NoMetaSizeHandle {
            data: Some((0u8..12).collect()),
            size_calls: AtomicUsize::new(0),
        };
        let task = Task::read_with_size(
            ByteSource::external(),
            [ByteRange::Suffix(3)],
            |reads, _| {
                let Reads::Present { slices, total_size } = reads else {
                    panic!("expected present");
                };
                assert_eq!(total_size, Some(12));
                assert_eq!(slices[0].as_ref(), &[9, 10, 11]);
                Ok(Outcome::done())
            },
        );
        drive(task, &no_meta, &options, &resources).unwrap();
        assert_eq!(no_meta.size_calls.load(Ordering::Relaxed), 1);

        // 3. SizeOnly on present and missing objects.
        let task = Task::size(ByteSource::external(), |reads, _| {
            let Reads::Present { slices, total_size } = reads else {
                panic!("expected present");
            };
            assert!(slices.is_empty());
            assert_eq!(total_size, Some(12));
            Ok(Outcome::done())
        });
        drive(task, &handle, &options, &resources).unwrap();

        let missing_handle = (store.clone(), StoreKey::new("missing").unwrap());
        let task = Task::size(ByteSource::external(), |reads, _| {
            assert!(matches!(reads, Reads::Missing));
            Ok(Outcome::done())
        });
        drive(task, &missing_handle, &options, &resources).unwrap();

        // 4. Read driver rejects Outcome::Write.
        let err = drive(
            Task::ready(Outcome::write_op(WriteOp::Erase)),
            &handle,
            &options,
            &resources,
        )
        .unwrap_err();
        assert!(err.to_string().contains("write outcome"));

        // 5. drive_write handles Set (vectored), SetPartial, Fork -> Write, and Erase.
        let write_val = drive_write(
            Task::ready(Outcome::write(
                [WriteOp::Set(BytePayload::Vectored(vec![
                    CowBytes::from(vec![1u8, 2]),
                    CowBytes::from(vec![3u8, 4, 5]),
                ]))],
                TaskValue::Bytes(CowBytes::from(vec![42u8])),
            )),
            &handle,
            &options,
            &resources,
        )
        .unwrap();
        let TaskValue::Bytes(marker) = write_val else {
            panic!("expected Bytes");
        };
        assert_eq!(marker.as_ref(), &[42u8]);
        assert_eq!(store.get(&key).unwrap().unwrap().as_ref(), &[1, 2, 3, 4, 5]);

        // Fork -> Join::Collect -> Outcome::Write(SetPartial)
        let fork_write = Task::ready(Outcome::Fork {
            children: Children::Tasks(vec![
                Task::value(TaskValue::Bytes(CowBytes::from(vec![9u8]))),
                Task::value(TaskValue::Bytes(CowBytes::from(vec![8u8]))),
            ]),
            join: Some(Join::collect(|mut vals, _| {
                let TaskValue::Bytes(b1) = vals.pop().unwrap() else {
                    panic!("expected Bytes");
                };
                let TaskValue::Bytes(b0) = vals.pop().unwrap() else {
                    panic!("expected Bytes");
                };
                Ok(Outcome::write_op(WriteOp::SetPartial(vec![
                    (1, b0),
                    (3, b1),
                ])))
            })),
        });
        drive_write(fork_write, &handle, &options, &resources).unwrap();
        assert_eq!(store.get(&key).unwrap().unwrap().as_ref(), &[1, 9, 3, 8, 5]);

        // Erase
        drive_write(
            Task::ready(Outcome::write_op(WriteOp::Erase)),
            &handle,
            &options,
            &resources,
        )
        .unwrap();
        assert!(store.get(&key).unwrap().is_none());
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_drive_size_intents_and_write_ops() {
        use zarrs_codec::plan::WriteOp;
        use zarrs_codec::stream::BytePayload;
        use zarrs_storage::{AsyncReadableStorageTraits, AsyncWritableStorageTraits};

        let options = CodecOptions::default();
        let resources = Resources::default();
        let store = Arc::new(
            zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter::new(
                Arc::new(MemoryStore::new()),
            ),
        );
        let key = StoreKey::new("async-size-write").unwrap();
        AsyncWritableStorageTraits::set(
            &store,
            &key,
            CowBytes::from((0u8..10).collect::<Vec<_>>()),
        )
        .await
        .unwrap();
        let handle = (store.clone(), key.clone());
        store.reset();

        // RangesWithSize on MemoryStore reports total_size with 0 size_queries.
        let task = Task::read_with_size(
            ByteSource::external(),
            [ByteRange::Suffix(2)],
            |reads, _| {
                let Reads::Present { slices, total_size } = reads else {
                    panic!("expected present");
                };
                assert_eq!(total_size, Some(10));
                assert_eq!(slices[0].as_ref(), &[8, 9]);
                Ok(Outcome::done())
            },
        );
        async_drive(task, &handle, &options, &resources)
            .await
            .unwrap();
        assert_eq!(store.reads(), 1);
        assert_eq!(store.size_queries(), 0);

        // async_drive_write Set (vectored) -> SetPartial -> Erase
        async_drive_write(
            Task::ready(Outcome::write_op(WriteOp::Set(BytePayload::Vectored(
                vec![CowBytes::from(vec![10u8, 20]), CowBytes::from(vec![30u8])],
            )))),
            &handle,
            &options,
            &resources,
        )
        .await
        .unwrap();
        assert_eq!(
            AsyncReadableStorageTraits::get(&store, &key)
                .await
                .unwrap()
                .unwrap()
                .as_ref(),
            &[10, 20, 30]
        );

        async_drive_write(
            Task::ready(Outcome::write_op(WriteOp::SetPartial(vec![(
                1,
                CowBytes::from(vec![99u8]),
            )]))),
            &handle,
            &options,
            &resources,
        )
        .await
        .unwrap();
        assert_eq!(
            AsyncReadableStorageTraits::get(&store, &key)
                .await
                .unwrap()
                .unwrap()
                .as_ref(),
            &[10, 99, 30]
        );

        async_drive_write(
            Task::ready(Outcome::write_op(WriteOp::Erase)),
            &handle,
            &options,
            &resources,
        )
        .await
        .unwrap();
        assert!(
            AsyncReadableStorageTraits::get(&store, &key)
                .await
                .unwrap()
                .is_none()
        );
    }
}
