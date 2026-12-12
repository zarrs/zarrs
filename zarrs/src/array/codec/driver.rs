//! Sans-I/O task drivers over synchronous and asynchronous byte handles.

use std::ops::ControlFlow;
use std::sync::Arc;

use crate::array::Resources;
#[cfg(feature = "async")]
use futures::stream::{FuturesOrdered, FuturesUnordered, StreamExt};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use smallvec::SmallVec;
use zarrs_codec::plan::{
    ByteSource, ChildStep, Children, ComputeCtx, DeferredStep, IndexedTasks, Join, Outcome,
    PreparedDecoder, ReadIntent, Reads, ResolvedRange, Task, TaskStep, TaskValue, WriteOp,
};
use zarrs_codec::{CodecError, CodecOptions, CowBytes, RecommendedConcurrency};
use zarrs_storage::byte_range::ByteRange;

#[cfg(feature = "async")]
use super::{AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits};
use super::{CodecIoError, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits};

use crate::IntoConcurrentLimitIterator;
use crate::array::concurrency::split_resources;

/// External range/size fetch description extracted before any I/O or `.await`.
enum ExternalFetch<'s> {
    /// Fetch a single resolved range without allocating a range vector.
    Single(ResolvedRange),
    /// Fetch multiple ranges directly from an untransformed external source without allocating
    /// intermediate resolved or external range vectors.
    ManyPlain(&'s [ByteRange]),
    /// Fetch zero or multiple resolved ranges through a windowed/stripped external source.
    Many(Vec<ResolvedRange>),
    /// Query only existence and total size.
    SizeOnly,
    /// Query only existence.
    Exists,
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
) -> Result<PreparedFetch<'a, 's>, CodecError> {
    match (source, intent) {
        (_, ReadIntent::None) => Ok(PreparedFetch::Immediate(Reads::Missing)),
        (Some(source), ReadIntent::Exists) => {
            if !source.is_external() {
                return Ok(PreparedFetch::Immediate(source.read_inline(&[], false)?));
            }
            Ok(PreparedFetch::External {
                fetch: ExternalFetch::Exists,
                size_source: None,
            })
        }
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
                many if source.is_untransformed_external() => ExternalFetch::ManyPlain(many),
                many => ExternalFetch::Many(
                    many.iter()
                        .map(|&range| source.resolve_range(range))
                        .collect::<Result<_, _>>()?,
                ),
            };
            Ok(PreparedFetch::External { fetch, size_source })
        }
        (
            None,
            ReadIntent::Ranges(_)
            | ReadIntent::RangesWithSize(_)
            | ReadIntent::SizeOnly
            | ReadIntent::Exists,
        ) => Err(CodecError::Other(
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

/// Validate that `bytes` has the exact length required by a bounded `range`.
fn validate_plain_range_len(range: ByteRange, bytes: &[u8]) -> Result<(), CodecError> {
    if let ByteRange::FromStart(_, Some(expected)) | ByteRange::Suffix(expected) = range {
        let len = bytes.len() as u64;
        if len != expected {
            return Err(CodecError::Other(format!(
                "expected {expected} bytes when reading byte range {range}, got {len}"
            )));
        }
    }
    Ok(())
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
        validate_plain_range_len(range, bytes)?;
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

/// The reads of an existence query.
fn exists_reads<'a>(exists: bool) -> Reads<'a> {
    if exists {
        Reads::present(SmallVec::new())
    } else {
        Reads::Missing
    }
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
fn inferred_full_read_size(
    ranges: impl IntoIterator<Item = ByteRange>,
    raw: &[CowBytes<'_>],
) -> Option<u64> {
    std::iter::zip(ranges, raw)
        .find(|(range, _)| *range == ByteRange::FromStart(0, None))
        .map(|(_, bytes)| bytes.len() as u64)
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
                handle.encode(payload.into_contiguous(), options, resources)?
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
                    .encode(payload.into_contiguous(), options, resources)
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

/// Execute a size-aware [`ExternalFetch`] synchronously against `input`, using
/// `partial_decode_many` with a single `size` fallback unless a range covers the whole object.
fn sync_fetch_with_size<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: &ByteSource<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    match fetch {
        ExternalFetch::SizeOnly => match input.size()? {
            None => Ok(Reads::Missing),
            Some(root_size) => Ok(Reads::present_with_size(
                SmallVec::new(),
                Some(size_source.resolve_total_size(root_size)?),
            )),
        },
        ExternalFetch::Exists => Ok(exists_reads(input.exists()?)),
        ExternalFetch::Single(resolved) => {
            let ext_range = resolved.external_range();
            let Some(bytes) = input.partial_decode(ext_range, options, resources)? else {
                return Ok(Reads::Missing);
            };
            let root_size = if ext_range == ByteRange::FromStart(0, None) {
                Some(bytes.len() as u64)
            } else {
                input.size()?
            };
            let reads = finish_single(resolved, Some(bytes))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
        ExternalFetch::ManyPlain(ranges) => {
            let Some(raw) =
                input.partial_decode_many(Box::new(ranges.iter().copied()), options, resources)?
            else {
                return Ok(Reads::Missing);
            };
            let root_size = match inferred_full_read_size(ranges.iter().copied(), &raw) {
                Some(sz) => Some(sz),
                None => input.size()?,
            };
            let reads = finish_many_plain(ranges, Some(raw))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
        ExternalFetch::Many(resolved) => {
            let Some(raw) = input.partial_decode_many(
                Box::new(resolved.iter().map(ResolvedRange::external_range)),
                options,
                resources,
            )?
            else {
                return Ok(Reads::Missing);
            };
            let root_size = match inferred_full_read_size(
                resolved.iter().map(ResolvedRange::external_range),
                &raw,
            ) {
                Some(sz) => Some(sz),
                None => input.size()?,
            };
            let reads = finish_many(&resolved, Some(raw))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
    }
}

/// Execute a [`PreparedFetch`] synchronously against `input`.
fn sync_fetch<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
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
            ExternalFetch::Many(resolved) => {
                let raw = input.partial_decode_many(
                    Box::new(resolved.iter().map(ResolvedRange::external_range)),
                    options,
                    resources,
                )?;
                Ok(finish_many(&resolved, raw)?)
            }
            ExternalFetch::SizeOnly => {
                Err(CodecError::Other("size-only fetch missing byte source".to_string()).into())
            }
            ExternalFetch::Exists => Ok(exists_reads(input.exists()?)),
        },
        PreparedFetch::External {
            fetch,
            size_source: Some(size_source),
        } => sync_fetch_with_size(fetch, size_source, input, options, resources),
    }
}

/// Owned external range fetch resolved once for a batched `partial_decode_many`.
enum BatchedFetch {
    Single(ResolvedRange),
    ManyPlain(SmallVec<[ByteRange; 1]>),
    Many(Vec<ResolvedRange>),
}

impl BatchedFetch {
    /// Resolve an external `ReadIntent::Ranges` fetch once and push its external ranges to `out`.
    fn resolve_and_push(
        source: &ByteSource<'_>,
        ranges: &mut SmallVec<[ByteRange; 1]>,
        out: &mut Vec<ByteRange>,
    ) -> Result<Self, CodecError> {
        match ranges.as_slice() {
            [single] => {
                let resolved = source.resolve_range(*single)?;
                out.push(resolved.external_range());
                Ok(Self::Single(resolved))
            }
            many if source.is_untransformed_external() => {
                out.extend_from_slice(many);
                Ok(Self::ManyPlain(std::mem::take(ranges)))
            }
            many => {
                let resolved: Vec<ResolvedRange> = many
                    .iter()
                    .map(|&range| source.resolve_range(range))
                    .collect::<Result<_, _>>()?;
                out.extend(resolved.iter().map(ResolvedRange::external_range));
                Ok(Self::Many(resolved))
            }
        }
    }

    /// Finish this batched fetch directly from the front of `raw` without an intermediate `Vec`.
    fn finish<'a, 'r>(
        self,
        raw: &mut impl Iterator<Item = CowBytes<'r>>,
    ) -> Result<Reads<'a>, CodecError> {
        match self {
            Self::Single(resolved) => match raw.next() {
                Some(bytes) => finish_single(resolved, Some(bytes)),
                None => Err(CodecError::Other(
                    "storage returned too few byte ranges".to_string(),
                )),
            },
            Self::ManyPlain(ranges) => {
                let mut slices = SmallVec::with_capacity(ranges.len());
                for &range in &ranges {
                    let bytes = raw.next().ok_or_else(|| {
                        CodecError::Other("storage returned too few byte ranges".to_string())
                    })?;
                    validate_plain_range_len(range, &bytes)?;
                    slices.push(bytes.into_static());
                }
                Ok(Reads::present(slices))
            }
            Self::Many(resolved) => {
                let mut slices = SmallVec::with_capacity(resolved.len());
                for r in &resolved {
                    let bytes = raw.next().ok_or_else(|| {
                        CodecError::Other("storage returned too few byte ranges".to_string())
                    })?;
                    slices.push(r.finish(bytes.into_static())?);
                }
                Ok(Reads::present(slices))
            }
        }
    }
}

/// A child of an [`IndexedTasks`] after its step.
enum IndexedChild<'a> {
    /// No work for this child.
    Skip,
    /// Compute with these reads.
    Compute(Reads<'a>),
    /// Fetch `intent` from `source`, then compute.
    Read {
        source: ByteSource<'a>,
        intent: ReadIntent,
    },
}

impl<'a> From<ChildStep<'a>> for IndexedChild<'a> {
    fn from(step: ChildStep<'a>) -> Self {
        match step {
            ChildStep::Skip => Self::Skip,
            ChildStep::Compute => Self::Compute(Reads::Missing),
            ChildStep::Read { source, intent, .. } => Self::Read { source, intent },
        }
    }
}

/// Pre-resolved batched external range reads for a [`ChildGroup`].
struct BatchedGroup {
    ranges: Vec<ByteRange>,
    /// `(position_in_children, resolved_fetch)` pairs in child order.
    fetches: Vec<(usize, BatchedFetch)>,
}

/// Resolve and collect the external ranges of `children` in child order if at least two can share one `partial_decode_many`.
///
/// Each store decides how to issue the ranges of one call (e.g. merging nearby ranges into fewer requests), which it cannot do for separate calls.
fn prepare_batched_ranges(
    children: &mut [(usize, IndexedChild<'_>)],
) -> Result<Option<BatchedGroup>, CodecError> {
    let mut num_batchable = 0usize;
    let mut total_ranges = 0usize;
    for (_, child) in children.iter() {
        if let IndexedChild::Read {
            source,
            intent: ReadIntent::Ranges(ranges),
        } = child
            && source.is_external()
        {
            num_batchable += 1;
            total_ranges += ranges.len();
        }
    }
    if num_batchable < 2 {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(total_ranges);
    let mut fetches = Vec::with_capacity(num_batchable);
    for (pos, (_, child)) in children.iter_mut().enumerate() {
        if let IndexedChild::Read {
            source,
            intent: ReadIntent::Ranges(ranges),
        } = child
            && source.is_external()
        {
            let fetch = BatchedFetch::resolve_and_push(source, ranges, &mut out)?;
            fetches.push((pos, fetch));
        }
    }
    Ok(Some(BatchedGroup {
        ranges: out,
        fetches,
    }))
}

/// Replace each batchable read of `children` with its slices of `raw`, the result of a batched `partial_decode_many` of `num_ranges` ranges.
fn distribute_batched_reads<'a>(
    children: &mut [(usize, IndexedChild<'a>)],
    fetches: Vec<(usize, BatchedFetch)>,
    raw: Option<Vec<CowBytes<'_>>>,
    num_ranges: usize,
) -> Result<(), CodecError> {
    let mut raw = match raw {
        Some(raw) if raw.len() == num_ranges => Some(raw.into_iter()),
        Some(raw) => {
            return Err(CodecError::Other(format!(
                "storage returned {} byte ranges, expected {num_ranges}",
                raw.len()
            )));
        }
        None => None,
    };
    for (pos, fetch) in fetches {
        let (_, child) = children.get_mut(pos).ok_or_else(|| {
            CodecError::Other(format!("batched child position {pos} out of bounds"))
        })?;
        let reads = match raw.as_mut() {
            Some(raw) => fetch.finish(raw)?,
            None => Reads::Missing,
        };
        *child = IndexedChild::Compute(reads);
    }
    Ok(())
}

/// A group of the children of an [`IndexedTasks`] after their steps.
struct ChildGroup<'a> {
    children: Vec<(usize, IndexedChild<'a>)>,
    /// The pre-resolved batched external ranges of the group's reads, if at least two can share one `partial_decode_many`.
    batched: Option<BatchedGroup>,
}

/// Step group `group` of the `len` children of `indexed`, the children `group`, `group + num_groups`, and so on.
///
/// Striding the groups spreads neighbouring children (e.g. the partial subchunks at the edge of a region, which read inside their own decode tasks) across workers.
/// Each worker of a fork (a thread in the sync driver, a future in the async driver) steps one group, fetches its reads with one request, then runs its children in order.
/// Planning stays parallel, and a store gets at most one request per worker, which it can issue as it sees fit (e.g. merging nearby ranges).
fn step_child_group<'a>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    group: usize,
    num_groups: usize,
    len: usize,
) -> Result<ChildGroup<'a>, CodecError> {
    let mut children = (group..len)
        .step_by(num_groups)
        .map(|i| Ok((i, IndexedChild::from(indexed.step(i)?))))
        .collect::<Result<Vec<_>, CodecError>>()?;
    let batched = prepare_batched_ranges(&mut children)?;
    Ok(ChildGroup { children, batched })
}

/// Place `(index, value)` pairs into `slots` by index.
fn place_group_values<'a>(
    slots: &mut [TaskValue<'a>],
    group_values: impl IntoIterator<Item = (usize, TaskValue<'a>)>,
) -> Result<(), CodecError> {
    let len = slots.len();
    for (index, value) in group_values {
        let slot = slots.get_mut(index).ok_or_else(|| {
            CodecError::Other(format!(
                "child index {index} out of bounds for length {len}"
            ))
        })?;
        *slot = value;
    }
    Ok(())
}

/// Order the `(index, value)` pairs of the `len` children of a fork's groups by index.
fn ordered_group_values<'a>(
    len: usize,
    group_values: impl IntoIterator<Item = (usize, TaskValue<'a>)>,
) -> Result<Vec<TaskValue<'a>>, CodecError> {
    let mut values: Vec<TaskValue<'a>> = std::iter::repeat_with(|| TaskValue::None)
        .take(len)
        .collect();
    place_group_values(&mut values, group_values)?;
    Ok(values)
}

/// Execute a stepped child of an [`IndexedTasks`] synchronously.
fn drive_indexed_child_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    child: IndexedChild<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let reads = match child {
        IndexedChild::Skip => return Ok(TaskValue::None),
        IndexedChild::Compute(reads) => reads,
        IndexedChild::Read { source, intent } => {
            let prepared = prepare_read_intent(Some(&source), &intent)?;
            sync_fetch(prepared, input, options, resources)?
        }
    };
    let ctx = ComputeCtx::new(resources.compute().clone());
    let outcome = indexed.compute(index, reads, &ctx)?;
    match outcome_step(outcome)? {
        ControlFlow::Break(value) => Ok(value),
        ControlFlow::Continue(next) => drive(next, input, options, resources),
    }
}

/// Run `run` on each of `items`, collecting the values if `collect`.
///
/// Runs serially on the calling thread if `outer <= 1`, which avoids rayon overhead.
macro_rules! run_children_sync {
    ($items:expr, $outer:expr, $collect:expr, $run:expr) => {{
        let run = $run;
        match ($outer <= 1, $collect) {
            (true, true) => Some(
                $items
                    .into_iter()
                    .map(&run)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            (true, false) => {
                $items
                    .into_iter()
                    .try_for_each(|item| run(item).map(|_| ()))?;
                None
            }
            (false, true) => Some(
                $items
                    .concurrent_limit($outer)
                    .map(&run)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            (false, false) => {
                $items
                    .concurrent_limit($outer)
                    .try_for_each(|item| run(item).map(|_| ()))?;
                None
            }
        }
    }};
}

/// Execute an [`Outcome::Fork`] synchronously, dropping `children` before invoking `join`.
fn drive_fork_sync<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    children: Children<'a>,
    join: Option<Join<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
    ctx: &ComputeCtx,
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
                drive(child, input, options, resources)?
            }
            Children::Indexed(indexed) => {
                let child = IndexedChild::from(indexed.step(0)?);
                let val = drive_indexed_child_sync(&*indexed, 0, child, input, options, resources)?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return Ok(apply_join(join, values, ctx)?);
    }

    let child_conc = children.child_concurrency();
    let (outer, inner_resources) = split_fork_resources(len, &child_conc, resources);
    let values = match children {
        Children::Tasks(tasks) => run_children_sync!(tasks, outer, wants_values, |child| {
            drive(child, input, options, &inner_resources)
        }),
        Children::Indexed(indexed) => {
            let indexed_ref: &(dyn IndexedTasks<'a> + 'a) = &*indexed;
            let num_groups = outer.min(len);
            let run_group = |group: usize| -> Result<Vec<(usize, TaskValue<'a>)>, CodecIoError> {
                let ChildGroup {
                    mut children,
                    batched,
                } = step_child_group(indexed_ref, group, num_groups, len)?;
                if let Some(BatchedGroup { ranges, fetches }) = batched {
                    let num_ranges = ranges.len();
                    let raw = input.partial_decode_many(
                        Box::new(ranges.into_iter()),
                        options,
                        &inner_resources,
                    )?;
                    distribute_batched_reads(&mut children, fetches, raw, num_ranges)?;
                }
                let mut values = Vec::with_capacity(if wants_values { children.len() } else { 0 });
                for (i, child) in children {
                    let value = drive_indexed_child_sync(
                        indexed_ref,
                        i,
                        child,
                        input,
                        options,
                        &inner_resources,
                    )?;
                    if wants_values {
                        values.push((i, value));
                    }
                }
                Ok(values)
            };
            let values = if num_groups <= 1 {
                let values = run_group(0)?;
                wants_values.then(|| values.into_iter().map(|(_, value)| value).collect())
            } else if wants_values {
                let groups = (0..num_groups)
                    .concurrent_limit(outer)
                    .map(run_group)
                    .collect::<Result<Vec<_>, _>>()?;
                Some(ordered_group_values(len, groups.into_iter().flatten())?)
            } else {
                (0..num_groups)
                    .concurrent_limit(outer)
                    .try_for_each(|group| run_group(group).map(|_| ()))?;
                None
            };
            drop(indexed);
            values
        }
    };
    Ok(apply_join(join, values, ctx)?)
}

/// A task driven until it yields a value or a write.
enum Driven<'a> {
    /// The terminal value.
    Value(TaskValue<'a>),
    /// Write `ops`, then yield `then`.
    Write {
        ops: SmallVec<[WriteOp<'a>; 1]>,
        then: Option<Box<TaskValue<'a>>>,
    },
}

impl<'a> Driven<'a> {
    /// Return the terminal value, or an error for a write.
    fn into_read_value(self) -> Result<TaskValue<'a>, CodecIoError> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Write { .. } => {
                Err(CodecError::Other("read driver encountered a write outcome".to_string()).into())
            }
        }
    }
}

/// Drive `task` against a synchronous byte partial decoder until it yields a value or a write.
fn drive_until_write<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Driven<'a>, CodecIoError> {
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
            Outcome::Value(value) => return Ok(Driven::Value(value)),
            Outcome::Next(next) => task = *next,
            Outcome::Fork { children, join } => {
                match outcome_step(drive_fork_sync(
                    children, join, input, options, resources, &ctx,
                )?)? {
                    ControlFlow::Break(value) => return Ok(Driven::Value(value)),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { ops, then } => return Ok(Driven::Write { ops, then }),
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
}

pub(super) fn expect_prepared_value(
    value: TaskValue<'_>,
) -> Result<Arc<dyn PreparedDecoder>, CodecIoError> {
    if let TaskValue::Prepared(prepared) = value {
        Ok(prepared)
    } else {
        Err(CodecError::Other(format!(
            "planned prepare_decode produced unexpected task value: {value:?}"
        ))
        .into())
    }
}

/// Drive a prepare task whose first step often reads one external range and returns a decoder.
// Keep decoder preparation out of cache hit paths.
#[inline(never)]
pub(super) fn drive_prepare_task<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Arc<dyn PreparedDecoder>, CodecIoError> {
    let outcome = match task.into_step() {
        TaskStep::Ready(outcome) => outcome,
        TaskStep::Deferred(step) => {
            let reads = if let (Some(source), ReadIntent::Ranges(ranges)) =
                (step.source(), step.intent())
                && source.is_untransformed_external()
                && let [range] = ranges.as_slice()
                && !matches!(*range, ByteRange::FromStart(start, Some(len)) if start.checked_add(len).is_none())
            {
                match input.partial_decode(*range, options, resources)? {
                    Some(bytes) => {
                        validate_plain_range_len(*range, &bytes)?;
                        Reads::present(SmallVec::from_buf([bytes.into_static()]))
                    }
                    None => Reads::Missing,
                }
            } else {
                sync_fetch(prepare_step(&step)?, input, options, resources)?
            };
            step.run(reads, &ComputeCtx::new(resources.compute().clone()))?
        }
    };
    let value = if let Outcome::Value(value) = outcome {
        value
    } else {
        drive(Task::ready(outcome), input, options, resources)?
    };
    expect_prepared_value(value)
}

/// Drive a sans-I/O read [`Task`] that requires no external I/O to completion.
pub(crate) fn drive_in_memory<'a>(
    task: Task<'a>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    drive(
        task,
        &super::planned_partial_decoder::NoExternalHandle,
        options,
        resources,
    )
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
    drive_until_write(task, input, options, resources)?.into_read_value()
}

/// Drive a sans-I/O write [`Task`] to completion against a synchronous byte partial encoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, or if reading from or writing to
/// `handle` fails.
pub fn drive_write<'a, H: SyncBytesPartialEncoderTraits + ?Sized>(
    task: Task<'a>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    match drive_until_write(task, handle, options, resources)? {
        Driven::Value(value) => Ok(value),
        Driven::Write { ops, then } => {
            sync_apply_write_ops(ops, handle, options, resources)?;
            Ok(then.map_or(TaskValue::None, |b| *b))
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

/// Execute a size-aware [`ExternalFetch`] asynchronously against `input`, using
/// `partial_decode_many` with a single `size` fallback unless a range covers the whole object.
#[cfg(feature = "async")]
async fn async_fetch_with_size<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: &ByteSource<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    match fetch {
        ExternalFetch::SizeOnly => match input.size().await? {
            None => Ok(Reads::Missing),
            Some(root_size) => Ok(Reads::present_with_size(
                SmallVec::new(),
                Some(size_source.resolve_total_size(root_size)?),
            )),
        },
        ExternalFetch::Exists => Ok(exists_reads(input.exists().await?)),
        ExternalFetch::Single(resolved) => {
            let ext_range = resolved.external_range();
            let Some(bytes) = input.partial_decode(ext_range, options, resources).await? else {
                return Ok(Reads::Missing);
            };
            let root_size = if ext_range == ByteRange::FromStart(0, None) {
                Some(bytes.len() as u64)
            } else {
                input.size().await?
            };
            let reads = finish_single(resolved, Some(bytes))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
        ExternalFetch::ManyPlain(ranges) => {
            let Some(raw) = input
                .partial_decode_many(Box::new(ranges.iter().copied()), options, resources)
                .await?
            else {
                return Ok(Reads::Missing);
            };
            let root_size = match inferred_full_read_size(ranges.iter().copied(), &raw) {
                Some(sz) => Some(sz),
                None => input.size().await?,
            };
            let reads = finish_many_plain(ranges, Some(raw))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
        ExternalFetch::Many(resolved) => {
            let Some(raw) = input
                .partial_decode_many(
                    Box::new(resolved.iter().map(ResolvedRange::external_range)),
                    options,
                    resources,
                )
                .await?
            else {
                return Ok(Reads::Missing);
            };
            let root_size = match inferred_full_read_size(
                resolved.iter().map(ResolvedRange::external_range),
                &raw,
            ) {
                Some(sz) => Some(sz),
                None => input.size().await?,
            };
            let reads = finish_many(&resolved, Some(raw))?;
            Ok(attach_total_size(reads, size_source, root_size)?)
        }
    }
}

/// Execute an external [`ExternalFetch`] asynchronously against `input`.
#[cfg(feature = "async")]
async fn async_fetch<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    fetch: ExternalFetch<'_>,
    size_source: Option<&ByteSource<'a>>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Reads<'a>, CodecIoError> {
    match size_source {
        None => match fetch {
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
            ExternalFetch::Many(resolved) => {
                let raw = input
                    .partial_decode_many(
                        Box::new(resolved.iter().map(ResolvedRange::external_range)),
                        options,
                        resources,
                    )
                    .await?;
                Ok(finish_many(&resolved, raw)?)
            }
            ExternalFetch::SizeOnly => {
                Err(CodecError::Other("size-only fetch missing byte source".to_string()).into())
            }
            ExternalFetch::Exists => Ok(exists_reads(input.exists().await?)),
        },
        Some(size_source) => {
            Box::pin(async_fetch_with_size(
                fetch,
                size_source,
                input,
                options,
                resources,
            ))
            .await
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
) -> Task<'a> {
    let source = (!matches!(intent, ReadIntent::None)).then_some(source);
    Task::deferred(source, intent, move |reads, ctx| {
        let out = indexed.compute(index, reads, ctx)?;
        drop(indexed);
        Ok(out)
    })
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
) -> BoxForkFuture<'c, Result<Outcome<'a>, CodecIoError>>
where
    'a: 'c,
    'b: 'c,
{
    Box::pin(drive_fork_async(children, join, input, options, resources))
}

/// Execute a stepped child of an [`IndexedTasks`] asynchronously.
#[cfg(feature = "async")]
async fn async_drive_indexed_child<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    indexed: &(dyn IndexedTasks<'a> + 'a),
    index: usize,
    child: IndexedChild<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    let reads = match child {
        IndexedChild::Skip => return Ok(TaskValue::None),
        IndexedChild::Compute(reads) => reads,
        IndexedChild::Read { source, intent } => match prepare_read_intent(Some(&source), &intent)?
        {
            PreparedFetch::Immediate(reads) => reads,
            PreparedFetch::External { fetch, size_source } => {
                async_fetch(fetch, size_source, input, options, resources).await?
            }
        },
    };
    let ctx = ComputeCtx::new(resources.compute().clone());
    let outcome = indexed.compute(index, reads, &ctx)?;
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
                async_drive(child, input, options, resources).await?
            }
            Children::Indexed(indexed) => {
                let child = IndexedChild::from(indexed.step(0)?);
                let val = async_drive_indexed_child(&*indexed, 0, child, input, options, resources)
                    .await?;
                drop(indexed);
                val
            }
        };
        let values = wants_values.then(|| vec![value]);
        return Ok(apply_join(join, values, &ctx)?);
    }

    let child_conc = children.child_concurrency();
    let (outer, inner_resources) = split_fork_resources(len, &child_conc, resources);
    let inner_resources = &inner_resources;
    let values = match children {
        Children::Tasks(tasks) => {
            run_children_async(tasks, len, outer, wants_values, |child| {
                async_drive(child, input, options, inner_resources)
            })
            .await?
        }
        Children::Indexed(indexed) => {
            let values = {
                let indexed_ref: &(dyn IndexedTasks<'a> + 'a) = &*indexed;
                let num_groups = outer.min(len);
                let run_group = |group: usize| async move {
                    let ChildGroup {
                        mut children,
                        batched,
                    } = step_child_group(indexed_ref, group, num_groups, len)?;
                    if let Some(BatchedGroup { ranges, fetches }) = batched {
                        let num_ranges = ranges.len();
                        let raw = input
                            .partial_decode_many(
                                Box::new(ranges.into_iter()),
                                options,
                                inner_resources,
                            )
                            .await?;
                        distribute_batched_reads(&mut children, fetches, raw, num_ranges)?;
                    }
                    let mut values =
                        Vec::with_capacity(if wants_values { children.len() } else { 0 });
                    for (i, child) in children {
                        let value = async_drive_indexed_child(
                            indexed_ref,
                            i,
                            child,
                            input,
                            options,
                            inner_resources,
                        )
                        .await?;
                        if wants_values {
                            values.push((i, value));
                        }
                    }
                    Ok::<_, CodecIoError>(values)
                };
                // At most `outer` groups, so all run concurrently.
                if num_groups <= 1 {
                    let values = run_group(0).await?;
                    wants_values.then(|| values.into_iter().map(|(_, value)| value).collect())
                } else {
                    let mut pending: FuturesUnordered<_> = (0..num_groups).map(run_group).collect();
                    let mut values = wants_values.then(|| {
                        std::iter::repeat_with(|| TaskValue::None)
                            .take(len)
                            .collect::<Vec<_>>()
                    });
                    while let Some(group_values) = pending.next().await {
                        let group_values = group_values?;
                        if let Some(slots) = &mut values {
                            place_group_values(slots, group_values)?;
                        }
                    }
                    values
                }
            };
            drop(indexed);
            values
        }
    };
    Ok(apply_join(join, values, &ctx)?)
}

/// Run `run` on each of the `len` `items` with at most `outer` in flight, collecting the values in order if `collect`.
#[cfg(feature = "async")]
async fn run_children_async<'a, T, E, Fut>(
    items: impl IntoIterator<Item = T>,
    len: usize,
    outer: usize,
    collect: bool,
    mut run: impl FnMut(T) -> Fut,
) -> Result<Option<Vec<TaskValue<'a>>>, E>
where
    Fut: std::future::Future<Output = Result<TaskValue<'a>, E>>,
{
    let mut items = items.into_iter();
    if collect {
        let mut pending = FuturesOrdered::new();
        pending.extend(items.by_ref().take(outer).map(&mut run));
        let mut collected = Vec::with_capacity(len);
        while let Some(res) = pending.next().await {
            collected.push(res?);
            if let Some(item) = items.next() {
                pending.push_back(run(item));
            }
        }
        Ok(Some(collected))
    } else {
        let mut pending = FuturesUnordered::new();
        pending.extend(items.by_ref().take(outer).map(&mut run));
        while let Some(res) = pending.next().await {
            res?;
            if let Some(item) = items.next() {
                pending.push(run(item));
            }
        }
        Ok(None)
    }
}

/// Drive `task` against an asynchronous byte partial decoder until it yields a value or a write.
#[cfg(feature = "async")]
async fn async_drive_until_write<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
    mut task: Task<'a>,
    input: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Driven<'a>, CodecIoError> {
    let ctx = ComputeCtx::new(resources.compute().clone());
    // Set once a single-child fork without a join is collapsed into its child, whose value the
    // fork discards.
    let mut discard_value = false;
    let finish = |value: TaskValue<'a>, discard_value: bool| {
        Driven::Value(if discard_value {
            TaskValue::None
        } else {
            value
        })
    };
    loop {
        let outcome = match task.into_step() {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(step) => {
                let reads = match prepare_step(&step)? {
                    PreparedFetch::Immediate(reads) => reads,
                    PreparedFetch::External { fetch, size_source } => {
                        async_fetch(fetch, size_source, input, options, resources).await?
                    }
                };
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(finish(value, discard_value)),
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
                                return Ok(Driven::Value(TaskValue::None));
                            };
                            task = child;
                            continue;
                        }
                        Children::Indexed(indexed) => match indexed.step(0)? {
                            ChildStep::Skip => {
                                drop(indexed);
                                return Ok(Driven::Value(TaskValue::None));
                            }
                            ChildStep::Compute => {
                                let out = indexed.compute(0, Reads::Missing, &ctx)?;
                                drop(indexed);
                                out
                            }
                            ChildStep::Read { source, intent } => {
                                task = indexed_read_to_task(indexed, 0, source, intent);
                                continue;
                            }
                        },
                    }
                } else {
                    drive_fork_async_boxed(children, join, input, options, resources).await?
                };
                match outcome_step(next_outcome)? {
                    ControlFlow::Break(value) => return Ok(finish(value, discard_value)),
                    ControlFlow::Continue(next) => task = next,
                }
            }
            Outcome::Write { ops, then } => {
                if discard_value {
                    return Err(CodecError::Other(
                        "read driver encountered a write outcome".to_string(),
                    )
                    .into());
                }
                return Ok(Driven::Write { ops, then });
            }
            _ => return Err(CodecError::Other("unsupported task outcome".to_string()).into()),
        }
    }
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
    async_drive_until_write(task, input, options, resources)
        .await?
        .into_read_value()
}

/// Drive a sans-I/O write [`Task`] to completion against an asynchronous byte partial encoder.
///
/// # Errors
/// Returns [`CodecIoError`] if codec planning or compute fails, or if reading from or writing to
/// `handle` fails.
#[cfg(feature = "async")]
pub async fn async_drive_write<'a, H: AsyncBytesPartialEncoderTraits + ?Sized>(
    task: Task<'a>,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<TaskValue<'a>, CodecIoError> {
    match async_drive_until_write(task, handle, options, resources).await? {
        Driven::Value(value) => Ok(value),
        Driven::Write { ops, then } => {
            async_apply_write_ops(ops, handle, options, resources).await?;
            Ok(then.map_or(TaskValue::None, |b| *b))
        }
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
        Reads, SubdividedTarget, Task, TaskValue,
    };
    use zarrs_codec::stream::BytePayload;
    use zarrs_codec::{
        ArrayBytes, CodecError, CodecOptions, CowBytes, RecommendedConcurrency,
        decode_into_array_bytes_target,
    };
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StoreKey, SyncWritableStorageTraits};

    use super::{CodecIoError, drive, drive_prepare_task, drive_write};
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
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(combined),
                        ))))
                    },
                ))))
            },
        )
    }

    fn trampoline_task(hops: usize) -> Task<'static> {
        if hops == 0 {
            Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::from(
                vec![99],
            ))))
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
                return Ok(ChildStep::Compute);
            }
            match self.ranges[index] {
                None => Ok(ChildStep::Skip),
                Some((offset, len)) => Ok(ChildStep::Read {
                    source: self.source.interval(offset, len)?,
                    intent: ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)])),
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
                            let TaskValue::Payload(BytePayload::Single(b)) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(out),
                        ))))
                    })),
                });
            }
            let Reads::Present { mut slices, .. } = reads else {
                return Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                    CowBytes::from(Vec::new()),
                ))));
            };
            Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                slices.pop().unwrap(),
            ))))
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
            decode_into_array_bytes_target(
                &data_type::uint8(),
                &ArrayBytes::new_flen(bytes),
                &mut slot,
            )?;
            Ok(Outcome::done())
        }
    }

    /// Children that query existence of an external, a missing and an in-memory source.
    struct IndexedExistsTasks;

    impl IndexedTasks<'static> for IndexedExistsTasks {
        fn len(&self) -> usize {
            3
        }

        fn step(&self, index: usize) -> Result<ChildStep<'static>, CodecError> {
            let source = match index {
                0 => ByteSource::external(),
                1 => ByteSource::missing(),
                _ => ByteSource::memory(CowBytes::from(vec![1u8])),
            };
            Ok(ChildStep::Read {
                source,
                intent: ReadIntent::Exists,
            })
        }

        fn compute(
            &self,
            _index: usize,
            reads: Reads<'static>,
            _ctx: &ComputeCtx,
        ) -> Result<Outcome<'static>, CodecError> {
            let present = match reads {
                Reads::Missing => 0,
                Reads::Present { slices, total_size } => {
                    assert!(slices.is_empty());
                    assert_eq!(total_size, None);
                    1
                }
            };
            Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                CowBytes::from(vec![present]),
            ))))
        }
    }

    fn indexed_exists_task() -> Task<'static> {
        Task::ready(Outcome::Fork {
            children: Children::Indexed(Arc::new(IndexedExistsTasks)),
            join: Some(Join::collect(|vals, _| {
                let mut out = Vec::new();
                for v in vals {
                    let TaskValue::Payload(BytePayload::Single(b)) = v else {
                        panic!("expected Bytes");
                    };
                    out.extend_from_slice(&b);
                }
                Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                    CowBytes::from(out),
                ))))
            })),
        })
    }

    fn fork_owned_output_task() -> Task<'static> {
        let subsets = |i: usize| {
            Some(ArraySubset::new_with_ranges(&[
                (i * 2) as u64..((i + 1) * 2) as u64
            ]))
        };
        // SAFETY: 4 disjoint 2-byte segments covering 0..8.
        let (owned, subdivided) =
            unsafe { SubdividedTarget::new_owned(&data_type::uint8(), &[8], 4, subsets) }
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
                let bytes = owned.into_array_bytes()?;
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
            Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::Borrowed(
                &[5, 6],
            )))),
            &missing,
            &options,
            &resources,
        )
        .unwrap();
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[5, 6]);

        // Multi-range + single-range Next hop
        let val = drive(synthetic_present_task(), &present, &options, &resources).unwrap();
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[99]);
    }

    #[test]
    fn sync_prepare_driver_single_range() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("chunk").unwrap();
        store.set(&key, CowBytes::Borrowed(&[1, 2, 3])).unwrap();
        let handle = (store, key);
        let options = CodecOptions::default();
        let resources = Resources::default();
        let task = Task::read(
            ByteSource::external(),
            [ByteRange::Suffix(2)],
            |reads, _| {
                assert_eq!(reads.into_single()?.unwrap().as_ref(), &[2, 3]);
                let prepared =
                    zarrs_codec::plan::MissingDecoder::new(data_type::uint8(), None, &[]);
                Ok(Outcome::Next(Box::new(Task::value(TaskValue::Prepared(
                    Arc::new(prepared),
                )))))
            },
        );
        let prepared = drive_prepare_task(task, &handle, &options, &resources).unwrap();
        assert_eq!(prepared.exists(), Some(false));
        let overflow = Task::read(
            ByteSource::external(),
            [ByteRange::FromStart(u64::MAX, Some(1))],
            |_, _| panic!("overflowing range was read"),
        );
        assert!(matches!(
            drive_prepare_task(overflow, &handle, &options, &resources),
            Err(CodecIoError::Codec(CodecError::InvalidByteRangeError(_)))
        ));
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
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(vec![11]),
                        ))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap();
            let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
                            let TaskValue::Payload(BytePayload::Single(b)) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(out),
                        ))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .unwrap();
            let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
                    Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                        CowBytes::from([slices[0].as_ref(), slices[1].as_ref()].concat()),
                    ))))
                },
            ),
            &missing,
            &options,
            &resources,
        )
        .await
        .unwrap();
        let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(vec![22]),
                        ))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
            let TaskValue::Payload(BytePayload::Single(b)) = val else {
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
                            let TaskValue::Payload(BytePayload::Single(b)) = v else {
                                panic!("expected Bytes");
                            };
                            out.extend_from_slice(&b);
                        }
                        Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                            CowBytes::from(out),
                        ))))
                    })),
                }),
                &handle,
                &options,
                &resources,
            )
            .await
            .unwrap();
            let TaskValue::Payload(BytePayload::Single(b)) = val else {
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

        use zarrs_storage::byte_range::ByteRangeIterator;
        use zarrs_storage::{StorageError, SyncReadableStorageTraits};

        /// Handle that counts `size()` calls to exercise the single `size()` fallback.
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

            fn supports_partial_decode(&self) -> bool {
                true
            }
        }

        let options = CodecOptions::default();
        let resources = Resources::default();

        // 1. A suffix read with a size intent issues a single size_key call.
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
        assert_eq!(store.size_queries(), 1);

        // 2. A custom handle also gets a single size() call.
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

        // Exists on present and missing objects, with external, missing and in-memory children.
        for (handle, expected) in [(&handle, [1, 0, 1]), (&missing_handle, [0, 0, 1])] {
            let TaskValue::Payload(BytePayload::Single(present)) =
                drive(indexed_exists_task(), handle, &options, &resources).unwrap()
            else {
                panic!("expected Bytes");
            };
            assert_eq!(present.as_ref(), &expected);
        }

        // 4. Read driver rejects Outcome::Write.
        let err = drive(
            Task::ready(Outcome::write_op(WriteOp::Erase)),
            &handle,
            &options,
            &resources,
        )
        .unwrap_err();
        assert!(err.to_string().contains("write outcome"));

        // 5. drive_write handles Set, SetPartial, Fork -> Write, and Erase.
        let write_val = drive_write(
            Task::ready(Outcome::write(
                [WriteOp::Set(BytePayload::from(vec![1u8, 2, 3, 4, 5]))],
                TaskValue::Payload(BytePayload::Single(CowBytes::from(vec![42u8]))),
            )),
            &handle,
            &options,
            &resources,
        )
        .unwrap();
        let TaskValue::Payload(BytePayload::Single(marker)) = write_val else {
            panic!("expected Bytes");
        };
        assert_eq!(marker.as_ref(), &[42u8]);
        assert_eq!(store.get(&key).unwrap().unwrap().as_ref(), &[1, 2, 3, 4, 5]);

        // Fork -> Join::Collect -> Outcome::Write(SetPartial)
        let fork_write = Task::ready(Outcome::Fork {
            children: Children::Tasks(vec![
                Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::from(
                    vec![9u8],
                )))),
                Task::value(TaskValue::Payload(BytePayload::Single(CowBytes::from(
                    vec![8u8],
                )))),
            ]),
            join: Some(Join::collect(|mut vals, _| {
                let TaskValue::Payload(BytePayload::Single(b1)) = vals.pop().unwrap() else {
                    panic!("expected Bytes");
                };
                let TaskValue::Payload(BytePayload::Single(b0)) = vals.pop().unwrap() else {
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

        // RangesWithSize on a suffix read issues a single size query.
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
        assert_eq!(store.size_queries(), 1);

        // Exists on present and missing objects issues one existence query per external child.
        let missing_handle = (store.clone(), StoreKey::new("missing").unwrap());
        for (handle, expected) in [(&handle, [1, 0, 1]), (&missing_handle, [0, 0, 1])] {
            store.reset();
            let TaskValue::Payload(BytePayload::Single(present)) =
                async_drive(indexed_exists_task(), handle, &options, &resources)
                    .await
                    .unwrap()
            else {
                panic!("expected Bytes");
            };
            assert_eq!(present.as_ref(), &expected);
            assert_eq!(store.reads(), 0);
            assert_eq!(store.size_queries(), 1);
        }

        // async_drive_write Set -> SetPartial -> Erase
        async_drive_write(
            Task::ready(Outcome::write_op(WriteOp::Set(BytePayload::from(vec![
                10u8, 20, 30,
            ])))),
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

    /// Children of every kind: a skip, a compute, three interval reads, an existence query and a sized read.
    struct MixedIndexedTasks;

    impl IndexedTasks<'static> for MixedIndexedTasks {
        fn len(&self) -> usize {
            7
        }

        fn step(&self, index: usize) -> Result<ChildStep<'static>, CodecError> {
            let whole = || ReadIntent::Ranges(SmallVec::from_buf([ByteRange::FromStart(0, None)]));
            Ok(match index {
                0 => ChildStep::Skip,
                1 => ChildStep::Compute,
                2..=4 => ChildStep::Read {
                    source: ByteSource::external().interval((index * 2) as u64, 2)?,
                    intent: whole(),
                },
                5 => ChildStep::Read {
                    source: ByteSource::external(),
                    intent: ReadIntent::Exists,
                },
                _ => ChildStep::Read {
                    source: ByteSource::external(),
                    intent: ReadIntent::RangesWithSize(SmallVec::from_buf([ByteRange::FromStart(
                        0,
                        Some(1),
                    )])),
                },
            })
        }

        fn compute(
            &self,
            index: usize,
            reads: Reads<'static>,
            _ctx: &ComputeCtx,
        ) -> Result<Outcome<'static>, CodecError> {
            let bytes = match (index, reads) {
                (1, Reads::Missing) => vec![0xFF],
                (5, reads) => vec![u8::from(matches!(reads, Reads::Present { .. }))],
                (_, Reads::Missing) => vec![0xDD],
                (_, Reads::Present { slices, total_size }) => {
                    let mut bytes: Vec<u8> =
                        slices.iter().flat_map(|s| s.iter().copied()).collect();
                    bytes.extend(total_size.map(|size| u8::try_from(size).unwrap()));
                    bytes
                }
            };
            Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                CowBytes::from(bytes),
            ))))
        }
    }

    /// Fork [`MixedIndexedTasks`] and join each child's bytes, with `0xEE` for a skipped child.
    fn mixed_indexed_task() -> Task<'static> {
        Task::ready(Outcome::Fork {
            children: Children::Indexed(Arc::new(MixedIndexedTasks)),
            join: Some(Join::collect(|vals, _| {
                let mut out = Vec::new();
                for v in vals {
                    if matches!(v, TaskValue::None) {
                        out.push(0xEE);
                    } else {
                        out.extend(payload_bytes(v));
                    }
                }
                Ok(Outcome::Value(TaskValue::Payload(BytePayload::Single(
                    CowBytes::from(out),
                ))))
            })),
        })
    }

    fn payload_bytes(value: TaskValue<'_>) -> Vec<u8> {
        let TaskValue::Payload(BytePayload::Single(bytes)) = value else {
            panic!("expected a payload");
        };
        bytes.to_vec()
    }

    /// The joined bytes of [`mixed_indexed_task`] for an object of bytes `0..12`.
    const MIXED_PRESENT: [u8; 11] = [0xEE, 0xFF, 4, 5, 6, 7, 8, 9, 1, 0, 12];
    /// The joined bytes of [`mixed_indexed_task`] for a missing object.
    const MIXED_MISSING: [u8; 7] = [0xEE, 0xFF, 0xDD, 0xDD, 0xDD, 0, 0xDD];

    /// Handle that counts `partial_decode_many` calls and the ranges they request.
    struct CountingHandle {
        data: Option<Vec<u8>>,
        calls: AtomicUsize,
        ranges: AtomicUsize,
    }

    impl CountingHandle {
        fn new(data: Option<Vec<u8>>) -> Self {
            Self {
                data,
                calls: AtomicUsize::new(0),
                ranges: AtomicUsize::new(0),
            }
        }

        /// Return and reset the counts of calls and ranges.
        fn take_counts(&self) -> (usize, usize) {
            (
                self.calls.swap(0, Ordering::Relaxed),
                self.ranges.swap(0, Ordering::Relaxed),
            )
        }

        fn read(
            &self,
            ranges: zarrs_storage::byte_range::ByteRangeIterator,
        ) -> Result<Option<Vec<CowBytes<'_>>>, zarrs_storage::StorageError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let ranges: Vec<ByteRange> = ranges.collect();
            self.ranges.fetch_add(ranges.len(), Ordering::Relaxed);
            let Some(data) = &self.data else {
                return Ok(None);
            };
            Ok(Some(
                zarrs_storage::byte_range::extract_byte_ranges(data, ranges.into_iter())?
                    .into_iter()
                    .map(CowBytes::from)
                    .collect(),
            ))
        }
    }

    impl crate::array::codec::SyncBytesPartialDecoderTraits for CountingHandle {
        fn exists(&self) -> Result<bool, zarrs_storage::StorageError> {
            Ok(self.data.is_some())
        }

        fn size(&self) -> Result<Option<u64>, zarrs_storage::StorageError> {
            Ok(self.data.as_ref().map(|d| d.len() as u64))
        }

        fn size_held(&self) -> usize {
            0
        }

        fn partial_decode_many(
            &self,
            decoded_regions: zarrs_storage::byte_range::ByteRangeIterator,
            _options: &CodecOptions,
            _resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'_>>>, zarrs_storage::StorageError> {
            self.read(decoded_regions)
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl crate::array::codec::AsyncBytesPartialDecoderTraits for CountingHandle {
        async fn exists(&self) -> Result<bool, zarrs_storage::StorageError> {
            Ok(self.data.is_some())
        }

        async fn size(&self) -> Result<Option<u64>, zarrs_storage::StorageError> {
            Ok(self.data.as_ref().map(|d| d.len() as u64))
        }

        fn size_held(&self) -> usize {
            0
        }

        async fn partial_decode_many<'a>(
            &'a self,
            decoded_regions: zarrs_storage::byte_range::ByteRangeIterator<'a>,
            _options: &CodecOptions,
            _resources: &Resources,
        ) -> Result<Option<Vec<CowBytes<'a>>>, zarrs_storage::StorageError> {
            self.read(decoded_regions)
        }

        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    /// Check the `(calls, ranges)` of [`mixed_indexed_task`] driven with `compute_target`.
    fn assert_mixed_request_counts(compute_target: usize, (calls, ranges): (usize, usize)) {
        assert_eq!(ranges, 4);
        if compute_target == 1 {
            // One group: one batched request for the three interval reads and one for the sized read.
            assert_eq!(calls, 2);
        } else {
            // Groups split the interval reads, so they share fewer requests.
            assert!((2..=4).contains(&calls), "{calls} calls");
        }
    }

    #[test]
    fn sync_indexed_reads_share_requests() {
        let options = CodecOptions::default();
        for (data, expected) in [
            (Some((0u8..12).collect()), &MIXED_PRESENT[..]),
            (None, &MIXED_MISSING[..]),
        ] {
            let handle = CountingHandle::new(data);
            for compute_target in [1usize, 4] {
                let resources = Resources::default().with_compute_target(compute_target);
                let value = drive(mixed_indexed_task(), &handle, &options, &resources).unwrap();
                assert_eq!(payload_bytes(value), expected);
                assert_mixed_request_counts(compute_target, handle.take_counts());
            }
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_indexed_reads_share_requests() {
        let options = CodecOptions::default();
        for (data, expected) in [
            (Some((0u8..12).collect()), &MIXED_PRESENT[..]),
            (None, &MIXED_MISSING[..]),
        ] {
            let handle = CountingHandle::new(data);
            for compute_target in [1usize, 4] {
                let resources = Resources::default().with_compute_target(compute_target);
                let value = async_drive(mixed_indexed_task(), &handle, &options, &resources)
                    .await
                    .unwrap();
                assert_eq!(payload_bytes(value), expected);
                assert_mixed_request_counts(compute_target, handle.take_counts());
            }
        }
    }
}
