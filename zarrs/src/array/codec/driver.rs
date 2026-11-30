//! Sans-I/O task drivers over synchronous and asynchronous byte handles.

use std::ops::ControlFlow;

#[cfg(feature = "async")]
use futures::stream::{FuturesOrdered, FuturesUnordered, StreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use smallvec::SmallVec;
#[cfg(feature = "async")]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DeferredStep, IndexedTasks, Join, Outcome,
    ReadIntent, Reads, ResolvedRange, Task, TaskStep, TaskValue,
};
use zarrs_codec::{
    CodecError, CodecOptions, CowBytes, RecommendedConcurrency, Resources,
    SyncBytesPartialDecoderTraits,
};
use zarrs_storage::byte_range::ByteRange;

use crate::IntoConcurrentLimitIterator;
use crate::array::concurrency::split_resources;

/// External fetch work extracted from a read step before any I/O or `.await`.
enum PreparedFetch<'a, 's> {
    /// No external I/O needed; pass these reads directly to the compute continuation.
    Immediate(Reads<'a>),
    /// Fetch a single resolved range without allocating a range vector.
    Single(ResolvedRange),
    /// Fetch multiple ranges directly from an untransformed external source without allocating
    /// intermediate resolved or external range vectors.
    ManyPlain(&'s [ByteRange]),
    /// Fetch zero or multiple resolved ranges through a windowed/stripped external source.
    Many {
        resolved: Vec<ResolvedRange>,
        ext_ranges: Vec<ByteRange>,
    },
}

/// Resolve a `(source, intent)` pair synchronously so no temporary `SmallVec` lives across `.await`.
fn prepare_read_intent<'a, 's>(
    source: Option<&ByteSource<'a>>,
    intent: &'s ReadIntent,
) -> Result<PreparedFetch<'a, 's>, CodecError> {
    match (source, intent) {
        (_, ReadIntent::None) => Ok(PreparedFetch::Immediate(Reads::Missing)),
        (Some(source), ReadIntent::Ranges(ranges)) => {
            if !source.is_external() {
                return Ok(PreparedFetch::Immediate(source.read_inline(ranges)?));
            }
            match ranges.as_slice() {
                [single] => Ok(PreparedFetch::Single(source.resolve_range(*single)?)),
                many if source.is_untransformed_external() => Ok(PreparedFetch::ManyPlain(many)),
                many => {
                    let mut resolved = Vec::with_capacity(many.len());
                    let mut ext_ranges = Vec::with_capacity(many.len());
                    for &range in many {
                        let r = source.resolve_range(range)?;
                        ext_ranges.push(r.external_range());
                        resolved.push(r);
                    }
                    Ok(PreparedFetch::Many {
                        resolved,
                        ext_ranges,
                    })
                }
            }
        }
        (None, ReadIntent::Ranges(_)) => Err(CodecError::Other(
            "deferred range step has no byte source".to_string(),
        )),
        (_, _) => Err(CodecError::Other("unsupported read intent".to_string())),
    }
}

/// Resolve a deferred step's read intent synchronously so no temporary `SmallVec` lives across `.await`.
fn prepare_step<'a, 's>(step: &'s DeferredStep<'a>) -> Result<PreparedFetch<'a, 's>, CodecError> {
    prepare_read_intent(step.source(), step.intent())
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

/// Execute a [`PreparedFetch`] synchronously against `input`.
fn sync_fetch<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecError> {
    match prepared {
        PreparedFetch::Immediate(reads) => Ok(reads),
        PreparedFetch::Single(resolved) => {
            let raw = input.partial_decode(resolved.external_range(), options, resources)?;
            finish_single(resolved, raw)
        }
        PreparedFetch::ManyPlain(ranges) => {
            let raw =
                input.partial_decode_many(Box::new(ranges.iter().copied()), options, resources)?;
            finish_many_plain(ranges, raw)
        }
        PreparedFetch::Many {
            resolved,
            ext_ranges,
        } => {
            let raw =
                input.partial_decode_many(Box::new(ext_ranges.into_iter()), options, resources)?;
            finish_many(&resolved, raw)
        }
    }
}

/// Execute one child of an [`IndexedTasks`] synchronously.
fn drive_indexed_child_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecError> {
    let outcome = match indexed.step(index)? {
        ChildStep::Skip => return Ok(TaskValue::None),
        ChildStep::Compute { .. } => {
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, Reads::Missing, &ctx)?
        }
        ChildStep::Read { source, intent, .. } => {
            let prepared = prepare_read_intent(Some(&source), &intent)?;
            let reads = sync_fetch(prepared, input, options, resources)?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, reads, &ctx)?
        }
    };
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => drive(next, input, options, resources),
    }
}

/// Execute an [`Outcome::Fork`] synchronously, dropping `children` before invoking `join`.
fn drive_fork_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'a>,
    join: Option<Join<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    ctx: &ComputeCtx,
) -> Result<Outcome<'a>, CodecError> {
    let len = children.len();
    if len == 0 {
        drop(children);
        return apply_join(join, Some(Vec::new()), ctx);
    }
    let wants_values = join.as_ref().is_some_and(Join::wants_values);
    if len == 1 {
        let value = match children {
            Children::Tasks(mut tasks) => {
                let Some(child) = tasks.pop() else {
                    return apply_join(join, Some(Vec::new()), ctx);
                };
                drop(tasks);
                drive(child, input, options, resources)?
            }
            Children::Indexed(indexed) => {
                let val = drive_indexed_child_sync(&*indexed, 0, input, options, resources)?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return apply_join(join, values, ctx);
    }

    let child_conc = children.child_concurrency();
    let (outer, inner_resources) = split_fork_resources(len, &child_conc, resources);
    let values = match children {
        Children::Tasks(tasks) => {
            if wants_values {
                let collected = if outer <= 1 {
                    tasks
                        .into_iter()
                        .map(|child| drive(child, input, options, &inner_resources))
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    tasks
                        .concurrent_limit(outer)
                        .map(|child| drive(child, input, options, &inner_resources))
                        .collect::<Result<Vec<_>, _>>()?
                };
                Some(collected)
            } else {
                if outer <= 1 {
                    tasks.into_iter().try_for_each(|child| {
                        drive(child, input, options, &inner_resources).map(|_| ())
                    })?;
                } else {
                    tasks.concurrent_limit(outer).try_for_each(|child| {
                        drive(child, input, options, &inner_resources).map(|_| ())
                    })?;
                }
                None
            }
        }
        Children::Indexed(indexed) => {
            let indexed_ref: &(dyn IndexedTasks<'a> + 'a) = &*indexed;
            let res = if wants_values {
                let collected = if outer <= 1 {
                    (0..len)
                        .map(|i| {
                            drive_indexed_child_sync(
                                indexed_ref,
                                i,
                                input,
                                options,
                                &inner_resources,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    (0..len)
                        .concurrent_limit(outer)
                        .map(|i| {
                            drive_indexed_child_sync(
                                indexed_ref,
                                i,
                                input,
                                options,
                                &inner_resources,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                Some(collected)
            } else {
                if outer <= 1 {
                    (0..len).try_for_each(|i| {
                        drive_indexed_child_sync(indexed_ref, i, input, options, &inner_resources)
                            .map(|_| ())
                    })?;
                } else {
                    (0..len).concurrent_limit(outer).try_for_each(|i| {
                        drive_indexed_child_sync(indexed_ref, i, input, options, &inner_resources)
                            .map(|_| ())
                    })?;
                }
                None
            };
            drop(indexed);
            res
        }
    };
    apply_join(join, values, ctx)
}

/// Drive a sans-I/O [`Task`] to completion against a synchronous byte partial decoder.
pub(crate) fn drive<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = sync_fetch(prepare_step(&step)?, input, options, resources)?;
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                match outcome_step(drive_fork_sync(
                    children, join, input, options, resources, &ctx,
                )?)? {
                    ControlFlow::Break(value) => return Ok(value),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string())),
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

/// Execute a [`PreparedFetch`] asynchronously against `input`.
#[cfg(feature = "async")]
async fn async_fetch<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    prepared: PreparedFetch<'a, '_>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecError> {
    match prepared {
        PreparedFetch::Immediate(reads) => Ok(reads),
        PreparedFetch::Single(resolved) => {
            let raw = input
                .partial_decode(resolved.external_range(), options, resources)
                .await?;
            finish_single(resolved, raw)
        }
        PreparedFetch::ManyPlain(ranges) => {
            let raw = input
                .partial_decode_many(Box::new(ranges.iter().copied()), options, resources)
                .await?;
            finish_many_plain(ranges, raw)
        }
        PreparedFetch::Many {
            resolved,
            ext_ranges,
        } => {
            let raw = input
                .partial_decode_many(Box::new(ext_ranges.into_iter()), options, resources)
                .await?;
            finish_many(&resolved, raw)
        }
    }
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
) -> BoxForkFuture<'c, Result<Outcome<'a>, CodecError>>
where
    'a: 'c,
    'b: 'c,
{
    Box::pin(drive_fork_async(children, join, input, options, resources))
}

/// Execute one child of an [`IndexedTasks`] asynchronously.
#[cfg(feature = "async")]
async fn async_drive_indexed_child<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecError> {
    let outcome = match indexed.step(index)? {
        ChildStep::Skip => return Ok(TaskValue::None),
        ChildStep::Compute { .. } => {
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, Reads::Missing, &ctx)?
        }
        ChildStep::Read { source, intent, .. } => {
            let prepared = prepare_read_intent(Some(&source), &intent)?;
            let reads = async_fetch(prepared, input, options, resources).await?;
            let ctx = ComputeCtx::new(resources.compute().clone());
            indexed.compute(index, reads, &ctx)?
        }
    };
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => async_drive(next, input, options, resources).await,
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
) -> Result<Outcome<'a>, CodecError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let len = children.len();
    if len == 0 {
        drop(children);
        return apply_join(join, Some(Vec::new()), &ctx);
    }
    let wants_values = join.as_ref().is_some_and(Join::wants_values);
    if len == 1 {
        let value = match children {
            Children::Tasks(mut tasks) => {
                let Some(child) = tasks.pop() else {
                    return apply_join(join, Some(Vec::new()), &ctx);
                };
                drop(tasks);
                async_drive(child, input, options, resources).await?
            }
            Children::Indexed(indexed) => {
                let val =
                    async_drive_indexed_child(&*indexed, 0, input, options, resources).await?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return apply_join(join, values, &ctx);
    }

    let child_conc = children.child_concurrency();
    let (outer, inner_resources) = split_fork_resources(len, &child_conc, resources);
    let inner_resources = &inner_resources;
    let values = match children {
        Children::Tasks(tasks) => {
            let mut iter = tasks.into_iter();
            if wants_values {
                let mut pending = FuturesOrdered::new();
                for _ in 0..outer {
                    let Some(child) = iter.next() else {
                        break;
                    };
                    pending.push_back(async_drive(child, input, options, inner_resources));
                }
                let mut collected = Vec::with_capacity(len);
                while let Some(res) = pending.next().await {
                    collected.push(res?);
                    if let Some(child) = iter.next() {
                        pending.push_back(async_drive(child, input, options, inner_resources));
                    }
                }
                Some(collected)
            } else {
                let mut pending = FuturesUnordered::new();
                for _ in 0..outer {
                    let Some(child) = iter.next() else {
                        break;
                    };
                    pending.push(async_drive(child, input, options, inner_resources));
                }
                while let Some(res) = pending.next().await {
                    let _ = res?;
                    if let Some(child) = iter.next() {
                        pending.push(async_drive(child, input, options, inner_resources));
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
                    for _ in 0..outer {
                        let Some(i) = iter.next() else {
                            break;
                        };
                        pending.push_back(async_drive_indexed_child(
                            indexed_ref,
                            i,
                            input,
                            options,
                            inner_resources,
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
                            ));
                        }
                    }
                    Some(collected)
                } else {
                    let mut pending = FuturesUnordered::new();
                    for _ in 0..outer {
                        let Some(i) = iter.next() else {
                            break;
                        };
                        pending.push(async_drive_indexed_child(
                            indexed_ref,
                            i,
                            input,
                            options,
                            inner_resources,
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
    apply_join(join, values, &ctx)
}

/// Drive a sans-I/O [`Task`] to completion against an asynchronous byte partial decoder.
#[cfg(feature = "async")]
pub(crate) async fn async_drive<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    let mut discard_value = false;
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let prepared = prepare_step(&step)?;
                let reads = async_fetch(prepared, input, options, resources).await?;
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
                    drive_fork_async_boxed(children, join, input, options, resources).await?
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
            _ => return Err(CodecError::Other("unsupported task outcome".to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::array::data_type;
    use smallvec::SmallVec;
    use zarrs_chunk_grid::ArraySubset;
    use zarrs_codec::plan::{
        ByteSource, ChildStep, Children, ComputeCtx, IndexedTasks, Join, Outcome, ReadIntent,
        Reads, StepHint, SubdividedTarget, Task, TaskValue,
    };
    use zarrs_codec::{
        ArrayBytes, CodecError, CodecOptions, CowBytes, RecommendedConcurrency, Resources,
        decode_into_array_bytes_target,
    };
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StoreKey, SyncWritableStorageTraits};

    #[cfg(feature = "async")]
    use super::async_drive;
    use super::drive;

    fn synthetic_present_task() -> Task<'static> {
        Task::read(
            ByteSource::external(),
            &[ByteRange::FromStart(1, Some(2)), ByteRange::Suffix(2)][..],
            |reads, _| {
                let Reads::Present { slices } = reads else {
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
                        let Reads::Present { mut slices } = reads2 else {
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
            let Reads::Present { mut slices } = reads else {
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
            let Reads::Present { mut slices } = reads else {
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
                let Reads::Present { slices } = reads else {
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
            CodecError::StorageError(_) | CodecError::InvalidByteRangeError(_)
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
                    let Reads::Present { slices } = reads else {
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
}
