//! Asynchronous task driver with Rayon compute offloading.

use std::ops::ControlFlow;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use futures::stream::{FuturesOrdered, FuturesUnordered, StreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use smallvec::SmallVec;
#[cfg(not(target_arch = "wasm32"))]
use zarrs_codec::plan::{
    ChildStep, Children, ComputeCtx, DeferredStep, IndexedTasks, Join, Outcome, Reads, TaskStep,
};
use zarrs_codec::plan::{Task, TaskValue};
use zarrs_codec::{CodecError, CodecOptions};

#[cfg(not(target_arch = "wasm32"))]
use super::budget::{
    BudgetContext, BudgetPermit, ByteBudget, ChildFinishGuard, estimate_ranges_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
use super::coalesce::effective_read_coalescing;
#[cfg(not(target_arch = "wasm32"))]
use super::prefetch::DriveState;
use super::{
    AsyncBytesPartialDecoderTraits, CodecIoError, async_drive, async_drive_plain,
    async_drive_prepare_then,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    BoxForkFuture, CoalescedIndexedMember, IndexedForkWork, TaskForkWork, apply_join,
    async_fetch_range_slice, async_fetch_root, async_fetch_shared, collect_indexed_values,
    effective_io_limit, indexed_read_to_task, outcome_step, plan_fork_indexed, plan_fork_tasks,
    prepare_read_intent, prepare_step, split_fork_resources, with_split_io_target,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::IntoConcurrentLimitIterator;
use crate::array::Resources;

/// Returns `true` if `resources` allows offloading async compute steps to Rayon on this target
/// and the current thread is not already a Rayon worker thread.
pub(crate) fn offload_active(resources: &Resources) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        resources.compute_offload_threshold().is_some() && rayon::current_thread_index().is_none()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = resources;
        false
    }
}

/// Returns `true` if a compute step estimating `work_bytes` should be offloaded to Rayon.
pub(crate) fn should_offload(work_bytes: u64, resources: &Resources) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        resources
            .compute_offload_threshold()
            .is_some_and(|threshold| work_bytes >= threshold)
            && rayon::current_thread_index().is_none()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (work_bytes, resources);
        false
    }
}

/// Run a `'static` fallible compute closure on the global Rayon thread pool and return a future
/// resolving to its result.
///
/// Spawning occurs eagerly so `f` is moved directly onto Rayon rather than held across `.await`
/// inside the caller's future state machine. If `f` panics on the Rayon thread, the panic payload
/// is resumed on the awaiting task. If the returned future is dropped before `f` completes, `f`
/// runs to completion on Rayon and drops its result safely.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn spawn_on_rayon<F, R>(f: F) -> impl std::future::Future<Output = Result<R, CodecError>>
where
    F: FnOnce() -> Result<R, CodecError> + Send + 'static,
    R: Send + 'static,
{
    let (tx, rx) = futures::channel::oneshot::channel();
    rayon::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(result);
    });
    async move {
        match rx.await {
            Ok(Ok(res)) => res,
            Ok(Err(panic_payload)) => std::panic::resume_unwind(panic_payload),
            Err(futures::channel::oneshot::Canceled) => Err(CodecError::Other(
                "rayon compute offload worker terminated without sending a result".to_string(),
            )),
        }
    }
}

/// Total fetched byte length carried by `reads`.
#[cfg(not(target_arch = "wasm32"))]
fn reads_bytes(reads: &Reads<'_>) -> u64 {
    match reads {
        Reads::Missing => 0,
        Reads::Present { slices, .. } => slices.iter().map(|s| s.len() as u64).sum(),
    }
}

/// Total decoded/raw byte length carried by `values` for join offload gating.
#[cfg(not(target_arch = "wasm32"))]
fn task_values_bytes(values: &[TaskValue<'_>]) -> u64 {
    values
        .iter()
        .map(|v| match v {
            TaskValue::Bytes(b) => b.len() as u64,
            TaskValue::Array(a) => a.size() as u64,
            TaskValue::None
            | TaskValue::Prepared(_)
            | TaskValue::SubchunkLocation(_)
            | TaskValue::EncodedSubchunk(_)
            | _ => 0,
        })
        .sum()
}

/// Execute a deferred compute step, offloading to Rayon when `work_bytes` meets the threshold.
#[cfg(not(target_arch = "wasm32"))]
async fn run_deferred_step_offload(
    step: DeferredStep<'static>,
    reads: Reads<'static>,
    resources: &Resources,
) -> Result<Outcome<'static>, CodecError> {
    let work_bytes = step.hint().compute_bytes.max(reads_bytes(&reads));
    if should_offload(work_bytes, resources) {
        let compute = resources.compute().clone();
        spawn_on_rayon(move || {
            let ctx = ComputeCtx::new(compute);
            step.run(reads, &ctx)
        })
        .await
    } else {
        let ctx = ComputeCtx::new(resources.compute().clone());
        step.run(reads, &ctx)
    }
}

/// Execute one child compute step of an [`IndexedTasks`], offloading to Rayon when `work_bytes`
/// meets the threshold and dropping `indexed` before returning.
#[cfg(not(target_arch = "wasm32"))]
async fn run_indexed_compute_offload(
    indexed: Arc<dyn IndexedTasks<'static> + 'static>,
    index: usize,
    reads: Reads<'static>,
    hint_bytes: u64,
    resources: &Resources,
) -> Result<Outcome<'static>, CodecError> {
    let work_bytes = hint_bytes.max(reads_bytes(&reads));
    if should_offload(work_bytes, resources) {
        let compute = resources.compute().clone();
        spawn_on_rayon(move || {
            let ctx = ComputeCtx::new(compute);
            let out = indexed.compute(index, reads, &ctx);
            drop(indexed);
            out
        })
        .await
    } else {
        let ctx = ComputeCtx::new(resources.compute().clone());
        let out = indexed.compute(index, reads, &ctx);
        drop(indexed);
        out
    }
}

/// Apply an optional [`Join`] after all children have completed and been dropped, offloading large
/// [`Join::Collect`] reductions to Rayon.
#[cfg(not(target_arch = "wasm32"))]
async fn apply_join_offload(
    join: Option<Join<'static>>,
    values: Option<Vec<TaskValue<'static>>>,
    resources: &Resources,
) -> Result<Outcome<'static>, CodecError> {
    match join {
        Some(Join::Collect(j)) => {
            let values = values.unwrap_or_default();
            if should_offload(task_values_bytes(&values), resources) {
                let compute = resources.compute().clone();
                spawn_on_rayon(move || {
                    let ctx = ComputeCtx::new(compute);
                    j.call(values, &ctx)
                })
                .await
            } else {
                let ctx = ComputeCtx::new(resources.compute().clone());
                j.call(values, &ctx)
            }
        }
        other => {
            let ctx = ComputeCtx::new(resources.compute().clone());
            apply_join(other, values, &ctx)
        }
    }
}

/// Boxed wrapper for async offloading forks so `async_drive_offload`'s future size stays small
/// and recursive nested forks have a finite type.
#[cfg(not(target_arch = "wasm32"))]
fn drive_fork_async_offload_boxed<'b, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'static>,
    join: Option<Join<'static>>,
    input: &'b H,
    options: &'b CodecOptions,
    resources: &'b Resources,
    state: &'b DriveState,
    parent_budget: BudgetContext<'b>,
) -> BoxForkFuture<'b, Result<Outcome<'static>, CodecIoError>> {
    Box::pin(drive_fork_async_offload(
        children,
        join,
        input,
        options,
        resources,
        state,
        parent_budget,
    ))
}

/// Drive a pre-extracted [`TaskStep`] asynchronously with compute offloading.
#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_task_step_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    step: TaskStep<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'static>, CodecIoError> {
    let outcome = match step {
        TaskStep::Ready(outcome) => outcome,
        TaskStep::Deferred(step) => {
            let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
            let prepared = prepare_step(&step, coalescing)?;
            let (reads, permit) =
                async_fetch_shared(prepared, input, options, resources, state, budget).await?;
            let out = run_deferred_step_offload(step, reads, resources).await?;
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
            async_drive_offload_with_state(next, input, options, resources, state, budget).await
        }
    }
}

/// Execute an already-obtained [`ChildStep`] of an [`IndexedTasks`] asynchronously with compute
/// offloading, dropping `indexed` before returning.
#[cfg(not(target_arch = "wasm32"))]
#[expect(clippy::too_many_arguments)]
async fn async_drive_indexed_step_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: Arc<dyn IndexedTasks<'static> + 'static>,
    index: usize,
    step: ChildStep<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'static>, CodecIoError> {
    let outcome = match step {
        ChildStep::Skip => {
            drop(indexed);
            return Ok(TaskValue::None);
        }
        ChildStep::Compute { hint } => {
            run_indexed_compute_offload(
                indexed,
                index,
                Reads::Missing,
                hint.compute_bytes,
                resources,
            )
            .await?
        }
        ChildStep::Read {
            source,
            intent,
            hint,
        } => {
            let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
            let prepared = prepare_read_intent(Some(&source), &intent, coalescing)?;
            let (reads, permit) =
                async_fetch_shared(prepared, input, options, resources, state, budget).await?;
            let out =
                run_indexed_compute_offload(indexed, index, reads, hint.compute_bytes, resources)
                    .await?;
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
            async_drive_offload_with_state(next, input, options, resources, state, budget).await
        }
    }
}

/// Execute one child of an [`IndexedTasks`] asynchronously with compute offloading and an optional
/// fork budget.
#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_indexed_child_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: Arc<dyn IndexedTasks<'static> + 'static>,
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<TaskValue<'static>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, index);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index,
    });
    let step = indexed.step(index)?;
    async_drive_indexed_step_offload(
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

#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_indexed_task_step_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    idx: usize,
    step: TaskStep<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: BudgetContext<'_>,
) -> Result<(usize, TaskValue<'static>), CodecIoError> {
    let val = async_drive_task_step_offload(step, input, options, resources, state, budget).await?;
    Ok((idx, val))
}

#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_fork_task_step_child_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    step: TaskStep<'static>,
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<TaskValue<'static>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, index);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index,
    });
    async_drive_task_step_offload(step, input, options, resources, state, child_budget).await
}

/// Execute a batch of uncoalesced `Children::Tasks` steps in waves when many small deferred steps
/// individually fall below `compute_offload_threshold` but collectively exceed it, fetching each
/// wave concurrently and decoding the wave in parallel on Rayon.
#[cfg(not(target_arch = "wasm32"))]
#[expect(clippy::too_many_arguments)]
async fn drive_fork_tasks_wave_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    steps: Vec<TaskStep<'static>>,
    wants_values: bool,
    compute_outer: usize,
    io_outer: usize,
    threshold: u64,
    input: &H,
    options: &CodecOptions,
    inner_resources: &Resources,
    resources: &Resources,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Option<Vec<TaskValue<'static>>>, CodecIoError> {
    let len = steps.len();
    let mut values: Vec<Option<TaskValue<'static>>> = if wants_values {
        (0..len).map(|_| None).collect()
    } else {
        Vec::new()
    };

    let mut small_deferred: Vec<(usize, DeferredStep<'static>)> = Vec::with_capacity(len);
    let mut other: Vec<(usize, TaskStep<'static>)> = Vec::new();
    for (idx, step) in steps.into_iter().enumerate() {
        match step {
            TaskStep::Deferred(deferred) if deferred.hint().compute_bytes < threshold => {
                small_deferred.push((idx, deferred));
            }
            step @ (TaskStep::Ready(_) | TaskStep::Deferred(_)) => other.push((idx, step)),
        }
    }

    let wave_item_cap = io_outer.max(1);
    let budget_wave_cap = resources
        .fetched_bytes_limit()
        .map_or(u64::MAX, |limit| ((limit / 2).max(1)) as u64);

    let mut pos = 0usize;
    let total_deferred = small_deferred.len();
    let mut deferred_iter = small_deferred.into_iter().peekable();
    while pos < total_deferred {
        let mut wave: Vec<(usize, DeferredStep<'static>)> =
            Vec::with_capacity(wave_item_cap.min(total_deferred - pos));
        let mut wave_compute = 0u64;
        while wave.len() < wave_item_cap
            && let Some((_, next_step)) = deferred_iter.peek()
        {
            let est = next_step.hint().compute_bytes.max(1);
            if !wave.is_empty() && wave_compute.saturating_add(est) > budget_wave_cap {
                break;
            }
            if let Some(item) = deferred_iter.next() {
                wave_compute = wave_compute.saturating_add(est);
                wave.push(item);
                pos += 1;
            }
        }

        // Fetch all reads in this wave concurrently.
        let mut pending_fetches = FuturesUnordered::new();
        for (idx, step) in wave {
            pending_fetches.push(async move {
                let prepared = prepare_step(&step, None)?;
                let (reads, _permit) = async_fetch_shared(
                    prepared,
                    input,
                    options,
                    inner_resources,
                    state,
                    BudgetContext::None,
                )
                .await?;
                Ok::<_, CodecIoError>((idx, step, reads))
            });
        }
        let mut fetched = Vec::with_capacity(pending_fetches.len());
        while let Some(res) = pending_fetches.next().await {
            fetched.push(res?);
        }

        // Decode the wave in parallel on Rayon when it has enough parallel work.
        let outcomes: Vec<(usize, Outcome<'static>)> = if fetched.len() >= 2
            && (wave_compute >= threshold || fetched.len() >= compute_outer)
        {
            let inner_compute = inner_resources.compute().clone();
            spawn_on_rayon(move || {
                fetched
                    .concurrent_limit(compute_outer)
                    .map(|(idx, step, reads)| {
                        let ctx = ComputeCtx::new(inner_compute.clone());
                        Ok::<_, CodecError>((idx, step.run(reads, &ctx)?))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .await?
        } else {
            let ctx = ComputeCtx::new(inner_resources.compute().clone());
            fetched
                .into_iter()
                .map(|(idx, step, reads)| Ok::<_, CodecError>((idx, step.run(reads, &ctx)?)))
                .collect::<Result<Vec<_>, _>>()?
        };

        for (idx, outcome) in outcomes {
            let val = match outcome_step(outcome)? {
                ControlFlow::Break(value) => value,
                ControlFlow::Continue(next) => {
                    async_drive_offload_with_state(
                        next,
                        input,
                        options,
                        inner_resources,
                        state,
                        parent_budget,
                    )
                    .await?
                }
            };
            if wants_values {
                values[idx] = Some(val);
            }
        }
    }

    if !other.is_empty() {
        let mut pending = FuturesUnordered::new();
        let mut iter = other.into_iter();
        for _ in 0..wave_item_cap {
            let Some((idx, step)) = iter.next() else {
                break;
            };
            pending.push(async_drive_indexed_task_step_offload(
                idx,
                step,
                input,
                options,
                inner_resources,
                state,
                parent_budget,
            ));
        }
        while let Some(res) = pending.next().await {
            let (idx, val) = res?;
            if wants_values {
                values[idx] = Some(val);
            }
            if let Some((idx, step)) = iter.next() {
                pending.push(async_drive_indexed_task_step_offload(
                    idx,
                    step,
                    input,
                    options,
                    inner_resources,
                    state,
                    parent_budget,
                ));
            }
        }
    }

    Ok(wants_values.then(|| {
        values
            .into_iter()
            .map(|v| v.unwrap_or(TaskValue::None))
            .collect()
    }))
}

/// Execute one child [`Task`] of a `Children::Tasks` offloading fork with an optional budget.
#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_fork_task_child_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    child: Task<'static>,
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<TaskValue<'static>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, index);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index,
    });
    async_drive_offload_with_state(child, input, options, resources, state, child_budget).await
}

/// Run a coalesced batch of [`CoalescedIndexedMember`]s with their split reads, parallelizing
/// multi-member batches on Rayon when `group_compute_limit != 1`.
#[cfg(not(target_arch = "wasm32"))]
fn run_indexed_group_members(
    indexed: Arc<dyn IndexedTasks<'static> + 'static>,
    members: SmallVec<[CoalescedIndexedMember<'static>; 1]>,
    member_reads: SmallVec<[(usize, Reads<'static>); 1]>,
    compute: zarrs_codec::ComputeResources,
    group_compute_limit: usize,
) -> Result<SmallVec<[(usize, Outcome<'static>); 1]>, CodecError> {
    let outcomes = if members.len() > 1 && group_compute_limit != 1 {
        let items: Vec<_> = std::iter::zip(members, member_reads).collect();
        let indexed_ref = &*indexed;
        let results: Vec<(usize, Outcome<'static>)> = items
            .concurrent_limit(group_compute_limit)
            .map(|(member, (_cand_idx, reads))| {
                let ctx = ComputeCtx::new(compute.clone());
                let (child_idx, outcome) = match member {
                    CoalescedIndexedMember::Indexed { child_idx, .. } => {
                        (child_idx, indexed_ref.compute(child_idx, reads, &ctx)?)
                    }
                    CoalescedIndexedMember::Step { child_idx, step } => {
                        (child_idx, step.run(reads, &ctx)?)
                    }
                };
                Ok::<_, CodecError>((child_idx, outcome))
            })
            .collect::<Result<Vec<_>, _>>()?;
        SmallVec::from_vec(results)
    } else {
        let ctx = ComputeCtx::new(compute);
        let mut outcomes = SmallVec::with_capacity(members.len());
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
    drop(indexed);
    Ok(outcomes)
}

/// Run a coalesced batch of deferred [`Task`] steps with their split reads, parallelizing
/// multi-member batches on Rayon when `group_compute_limit != 1`.
#[cfg(not(target_arch = "wasm32"))]
fn run_task_group_steps(
    steps: SmallVec<[(usize, DeferredStep<'static>); 1]>,
    member_reads: SmallVec<[(usize, Reads<'static>); 1]>,
    compute: zarrs_codec::ComputeResources,
    group_compute_limit: usize,
) -> Result<SmallVec<[(usize, Outcome<'static>); 1]>, CodecError> {
    if steps.len() > 1 && group_compute_limit != 1 {
        let items: Vec<_> = std::iter::zip(steps, member_reads).collect();
        let results: Vec<(usize, Outcome<'static>)> = items
            .concurrent_limit(group_compute_limit)
            .map(|((child_idx, step), (_cand_idx, reads))| {
                let ctx = ComputeCtx::new(compute.clone());
                Ok::<_, CodecError>((child_idx, step.run(reads, &ctx)?))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SmallVec::from_vec(results))
    } else {
        let ctx = ComputeCtx::new(compute);
        let mut outcomes = SmallVec::with_capacity(steps.len());
        for ((child_idx, step), (_cand_idx, reads)) in std::iter::zip(steps, member_reads) {
            outcomes.push((child_idx, step.run(reads, &ctx)?));
        }
        Ok(outcomes)
    }
}

/// Execute one [`IndexedForkWork`] item asynchronously with compute offloading.
#[cfg(not(target_arch = "wasm32"))]
#[expect(clippy::too_many_arguments)]
async fn async_run_indexed_fork_work_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    work_idx: usize,
    item: IndexedForkWork<'static>,
    indexed: Arc<dyn IndexedTasks<'static> + 'static>,
    wants_values: bool,
    group_compute_limit: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<SmallVec<[(usize, TaskValue<'static>); 1]>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, work_idx);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index: work_idx,
    });
    match item {
        IndexedForkWork::SingleChild { child_idx, step } => {
            let val = async_drive_indexed_step_offload(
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
            drop(indexed);
            let val =
                async_drive_task_step_offload(step, input, options, resources, state, child_budget)
                    .await?;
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
                let total_bytes: u64 = std::iter::zip(&members, &member_reads)
                    .map(|(member, (_cand_idx, reads))| {
                        let hint_bytes = match member {
                            CoalescedIndexedMember::Indexed { hint, .. } => hint.compute_bytes,
                            CoalescedIndexedMember::Step { step, .. } => step.hint().compute_bytes,
                        };
                        hint_bytes.max(reads_bytes(reads))
                    })
                    .sum();
                let compute = resources.compute().clone();
                if should_offload(total_bytes, resources) {
                    spawn_on_rayon(move || {
                        run_indexed_group_members(
                            indexed,
                            members,
                            member_reads,
                            compute,
                            group_compute_limit,
                        )
                    })
                    .await?
                } else {
                    run_indexed_group_members(indexed, members, member_reads, compute, 1)?
                }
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
                        async_drive_offload_with_state(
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

/// Execute one [`TaskForkWork`] item asynchronously with compute offloading.
#[cfg(not(target_arch = "wasm32"))]
#[expect(clippy::too_many_arguments)]
async fn async_run_task_fork_work_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    work_idx: usize,
    item: TaskForkWork<'static>,
    wants_values: bool,
    group_compute_limit: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    budget: Option<&ByteBudget<'_>>,
) -> Result<SmallVec<[(usize, TaskValue<'static>); 1]>, CodecIoError> {
    let _finish = ChildFinishGuard::new(budget, work_idx);
    let child_budget = budget.map_or(BudgetContext::None, |b| BudgetContext::Child {
        budget: b,
        index: work_idx,
    });
    match item {
        TaskForkWork::Single { child_idx, step } => {
            let val =
                async_drive_task_step_offload(step, input, options, resources, state, child_budget)
                    .await?;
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
                let total_bytes: u64 = std::iter::zip(&steps, &member_reads)
                    .map(|((_, step), (_cand_idx, reads))| {
                        step.hint().compute_bytes.max(reads_bytes(reads))
                    })
                    .sum();
                let compute = resources.compute().clone();
                if should_offload(total_bytes, resources) {
                    spawn_on_rayon(move || {
                        run_task_group_steps(steps, member_reads, compute, group_compute_limit)
                    })
                    .await?
                } else {
                    run_task_group_steps(steps, member_reads, compute, 1)?
                }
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
                        async_drive_offload_with_state(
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

/// Execute an [`Outcome::Fork`] asynchronously with compute offloading, dropping `children` before
/// invoking `join`.
#[cfg(not(target_arch = "wasm32"))]
async fn drive_fork_async_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'static>,
    join: Option<Join<'static>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    parent_budget: BudgetContext<'_>,
) -> Result<Outcome<'static>, CodecIoError> {
    let len = children.len();
    if len == 0 {
        drop(children);
        return Ok(apply_join_offload(join, Some(Vec::new()), resources).await?);
    }
    let wants_values = join.as_ref().is_some_and(Join::wants_values);
    if len == 1 {
        let value = match children {
            Children::Tasks(mut tasks) => {
                let Some(child) = tasks.pop() else {
                    return Ok(apply_join_offload(join, Some(Vec::new()), resources).await?);
                };
                drop(tasks);
                async_drive_offload_with_state(
                    child,
                    input,
                    options,
                    resources,
                    state,
                    parent_budget,
                )
                .await?
            }
            Children::Indexed(indexed) => {
                let step = indexed.step(0)?;
                async_drive_indexed_step_offload(
                    indexed,
                    0,
                    step,
                    input,
                    options,
                    resources,
                    state,
                    parent_budget,
                )
                .await?
            }
        };
        let values = wants_values.then(|| vec![value]);
        return Ok(apply_join_offload(join, values, resources).await?);
    }

    let child_conc = children.child_concurrency();
    let (compute_outer, base_inner_resources) = split_fork_resources(len, &child_conc, resources);
    let coalescing = effective_read_coalescing(resources, input.read_hints().coalescing);
    if let Some(coalescing) = coalescing {
        let ctx = ComputeCtx::new(resources.compute().clone());
        let values = match children {
            Children::Tasks(tasks) => {
                let work = plan_fork_tasks(tasks, coalescing, &ctx, state)?;
                if work.is_empty() {
                    wants_values.then(|| (0..len).map(|_| TaskValue::None).collect())
                } else {
                    let io_outer = effective_io_limit(work.len(), resources);
                    let group_compute_limit = if resources.compute_target() == 0 {
                        0
                    } else {
                        (compute_outer / io_outer.max(1)).max(1)
                    };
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
                        pending.push(async_run_task_fork_work_offload(
                            w_idx,
                            item,
                            wants_values,
                            group_compute_limit,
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
                            pending.push(async_run_task_fork_work_offload(
                                w_idx,
                                item,
                                wants_values,
                                group_compute_limit,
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
                    let work = plan_fork_indexed(&*indexed, coalescing, &ctx, state)?;
                    if work.is_empty() {
                        wants_values.then(|| (0..len).map(|_| TaskValue::None).collect())
                    } else {
                        let io_outer = effective_io_limit(work.len(), resources);
                        let group_compute_limit = if resources.compute_target() == 0 {
                            0
                        } else {
                            (compute_outer / io_outer.max(1)).max(1)
                        };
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
                            pending.push(async_run_indexed_fork_work_offload(
                                w_idx,
                                item,
                                Arc::clone(&indexed),
                                wants_values,
                                group_compute_limit,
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
                                pending.push(async_run_indexed_fork_work_offload(
                                    w_idx,
                                    item,
                                    Arc::clone(&indexed),
                                    wants_values,
                                    group_compute_limit,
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
        return Ok(apply_join_offload(join, values, resources).await?);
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
            if compute_outer != 1
                && let Some(threshold) = resources.compute_offload_threshold()
                && resources
                    .fetched_bytes_limit()
                    .is_none_or(|limit| limit >= usize::try_from(threshold).unwrap_or(usize::MAX))
            {
                let steps: Vec<TaskStep<'static>> =
                    tasks.into_iter().map(Task::into_step).collect();
                let mut small_count = 0usize;
                let mut small_compute = 0u64;
                for step in &steps {
                    if let TaskStep::Deferred(deferred) = step
                        && deferred.hint().compute_bytes < threshold
                    {
                        small_count += 1;
                        small_compute = small_compute.saturating_add(deferred.hint().compute_bytes);
                    }
                }
                if small_count >= 2 && small_compute >= threshold {
                    let wave_values = drive_fork_tasks_wave_offload(
                        steps,
                        wants_values,
                        compute_outer,
                        io_outer,
                        threshold,
                        input,
                        options,
                        inner_resources,
                        resources,
                        state,
                        parent_budget,
                    )
                    .await?;
                    return Ok(apply_join_offload(join, wave_values, resources).await?);
                }
                let mut iter = steps.into_iter().enumerate();
                if wants_values {
                    let mut pending = FuturesOrdered::new();
                    for _ in 0..io_outer {
                        let Some((i, step)) = iter.next() else {
                            break;
                        };
                        pending.push_back(async_drive_fork_task_step_child_offload(
                            step,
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
                        if let Some((i, step)) = iter.next() {
                            pending.push_back(async_drive_fork_task_step_child_offload(
                                step,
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
                        let Some((i, step)) = iter.next() else {
                            break;
                        };
                        pending.push(async_drive_fork_task_step_child_offload(
                            step,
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
                        if let Some((i, step)) = iter.next() {
                            pending.push(async_drive_fork_task_step_child_offload(
                                step,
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
            } else {
                let mut iter = tasks.into_iter().enumerate();
                if wants_values {
                    let mut pending = FuturesOrdered::new();
                    for _ in 0..io_outer {
                        let Some((i, child)) = iter.next() else {
                            break;
                        };
                        pending.push_back(async_drive_fork_task_child_offload(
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
                            pending.push_back(async_drive_fork_task_child_offload(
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
                        pending.push(async_drive_fork_task_child_offload(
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
                            pending.push(async_drive_fork_task_child_offload(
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
        }
        Children::Indexed(indexed) => {
            let res = {
                let mut iter = 0..len;
                if wants_values {
                    let mut pending = FuturesOrdered::new();
                    for _ in 0..io_outer {
                        let Some(i) = iter.next() else {
                            break;
                        };
                        pending.push_back(async_drive_indexed_child_offload(
                            Arc::clone(&indexed),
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
                            pending.push_back(async_drive_indexed_child_offload(
                                Arc::clone(&indexed),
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
                        pending.push(async_drive_indexed_child_offload(
                            Arc::clone(&indexed),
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
                            pending.push(async_drive_indexed_child_offload(
                                Arc::clone(&indexed),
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
    Ok(apply_join_offload(join, values, resources).await?)
}

/// Nested offloading loop sharing a parent drive's read-only [`DriveState`].
#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_offload_with_state<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &DriveState,
    mut budget: BudgetContext<'_>,
) -> Result<TaskValue<'static>, CodecIoError> {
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
                let out = run_deferred_step_offload(step, reads, resources).await?;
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
                    apply_join_offload(join, Some(Vec::new()), resources).await?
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
                            ChildStep::Compute { hint } => {
                                run_indexed_compute_offload(
                                    indexed,
                                    0,
                                    Reads::Missing,
                                    hint.compute_bytes,
                                    resources,
                                )
                                .await?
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
                    drive_fork_async_offload_boxed(
                        children, join, input, options, resources, state, budget,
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

/// Core offloading loop using a caller-owned [`DriveState`] (entered only when
/// `offload_active(resources)` is true on non-`wasm32`).
#[cfg(not(target_arch = "wasm32"))]
async fn async_drive_offload_root_with_state<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    state: &mut DriveState,
) -> Result<TaskValue<'static>, CodecIoError> {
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
                run_deferred_step_offload(step, reads, resources).await?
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
                    apply_join_offload(join, Some(Vec::new()), resources).await?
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
                            ChildStep::Compute { hint } => {
                                run_indexed_compute_offload(
                                    indexed,
                                    0,
                                    Reads::Missing,
                                    hint.compute_bytes,
                                    resources,
                                )
                                .await?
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
                    drive_fork_async_offload_boxed(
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

/// Drive a `'static` read [`Task`] asynchronously without speculative prefetching or
/// conditional-read state, offloading eligible compute to Rayon.
pub(crate) async fn async_drive_offload_plain<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'static>, CodecIoError> {
    #[cfg(not(target_arch = "wasm32"))]
    if offload_active(resources) {
        let state = DriveState::default();
        return async_drive_offload_with_state(
            task,
            input,
            options,
            resources,
            &state,
            BudgetContext::None,
        )
        .await;
    }
    async_drive_plain(task, input, options, resources).await
}

/// Drive a `prepare_decode` task followed by a dependent `'static` read task asynchronously
/// sharing one [`DriveState`] and offloading eligible compute to Rayon.
pub(crate) async fn async_drive_prepare_then_offload<R, H, F>(
    prepare_task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    then: F,
) -> Result<ControlFlow<R, TaskValue<'static>>, CodecIoError>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized,
    F: FnOnce(TaskValue<'static>) -> Result<ControlFlow<R, Task<'static>>, CodecError>,
{
    #[cfg(not(target_arch = "wasm32"))]
    if offload_active(resources) {
        let mut state = DriveState::new(input.read_hints());
        let prepared = async_drive_offload_root_with_state(
            prepare_task,
            input,
            options,
            resources,
            &mut state,
        )
        .await?;
        return match then(prepared)? {
            ControlFlow::Break(early) => Ok(ControlFlow::Break(early)),
            ControlFlow::Continue(next_task) => Ok(ControlFlow::Continue(
                async_drive_offload_root_with_state(
                    next_task, input, options, resources, &mut state,
                )
                .await?,
            )),
        };
    }
    async_drive_prepare_then(prepare_task, input, options, resources, then).await
}

/// Drive a `'static` sans-I/O read [`Task`] to completion against an asynchronous byte partial
/// decoder, offloading compute steps whose estimated work is at least
/// [`Resources::compute_offload_threshold`] bytes to Rayon.
///
/// Compute steps below the threshold, drives with `compute_offload_threshold == None`, drives
/// polled on a Rayon worker thread, and builds targeting `wasm32` run inline on the polling task
/// identically to [`async_drive`].
///
/// Tasks must be `'static` so cancelling (dropping) the returned future while an offloaded compute
/// step is still running on Rayon remains memory-safe.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, if `task` yields a write outcome,
/// or if reading from `input` fails.
///
/// # Panics
/// Resumes any panic raised inside an offloaded compute step on the awaiting task.
pub async fn async_drive_offload<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'static>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'static>, CodecIoError> {
    #[cfg(not(target_arch = "wasm32"))]
    if offload_active(resources) {
        let mut state = DriveState::new(input.read_hints());
        return async_drive_offload_root_with_state(task, input, options, resources, &mut state)
            .await;
    }
    async_drive(task, input, options, resources).await
}
