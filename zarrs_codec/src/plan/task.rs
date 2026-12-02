//! Sans-I/O task protocol types for planned codec operations.

use std::sync::Arc;

use maybe_send_sync::{MaybeSend, MaybeSync};
use smallvec::SmallVec;
use zarrs_byte_range::ByteRange;

use super::encode::{PartialEncodeState, WriteOp};
use super::prepare::PreparedDecoder;
use super::source::ByteSource;
use super::subchunk::{EncodedSubchunk, SubchunkLocation};
use crate::stream::BytePayload;
use crate::{ArrayBytes, CodecError, ComputeResources, CowBytes, RecommendedConcurrency};

/// Execution context passed into pure compute steps by drivers.
#[derive(Clone, Debug)]
pub struct ComputeCtx {
    resources: ComputeResources,
}

impl ComputeCtx {
    /// Create a compute context wrapping `resources`.
    #[must_use]
    pub const fn new(resources: ComputeResources) -> Self {
        Self { resources }
    }

    /// Return the CPU compute resources available to this step.
    #[must_use]
    pub const fn resources(&self) -> &ComputeResources {
        &self.resources
    }
}

/// Lightweight scheduling hint attached to a deferred step.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StepHint {
    /// Approximate bytes to be processed by the compute continuation (`0` = trivial / keep inline).
    pub compute_bytes: u64,
}

/// What a [`DeferredStep`] needs from its [`ByteSource`].
#[non_exhaustive]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReadIntent {
    /// No I/O required (pure deferred compute step).
    None,
    /// Fetch these byte ranges from the step's [`ByteSource`].
    Ranges(SmallVec<[ByteRange; 1]>),
    /// Fetch these byte ranges and report the source window's total byte length in
    /// [`Reads::Present::total_size`].
    RangesWithSize(SmallVec<[ByteRange; 1]>),
    /// Query only whether the source exists and its total byte length.
    SizeOnly,
}

/// Result supplied by a driver to [`DeferredStep::run`].
#[derive(Debug)]
pub enum Reads<'a> {
    /// Stored value does not exist, or the step had [`ReadIntent::None`].
    Missing,
    /// Stored value exists; `slices` is 1-to-1 with the requested [`ByteRange`]s (empty for
    /// [`ReadIntent::SizeOnly`]).
    Present {
        /// The fetched and validated byte slices.
        slices: SmallVec<[CowBytes<'a>; 1]>,
        /// Total logical byte length of the source window, when requested or known.
        total_size: Option<u64>,
    },
}

impl<'a> Reads<'a> {
    /// Construct [`Reads::Present`] from `slices` with no reported total size.
    #[must_use]
    pub fn present(slices: impl Into<SmallVec<[CowBytes<'a>; 1]>>) -> Self {
        Self::Present {
            slices: slices.into(),
            total_size: None,
        }
    }

    /// Construct [`Reads::Present`] from `slices` and an optional logical `total_size`.
    #[must_use]
    pub fn present_with_size(
        slices: impl Into<SmallVec<[CowBytes<'a>; 1]>>,
        total_size: Option<u64>,
    ) -> Self {
        Self::Present {
            slices: slices.into(),
            total_size,
        }
    }
}

/// Terminal value produced by a completed [`Task`].
#[non_exhaustive]
#[derive(Debug, Default)]
pub enum TaskValue<'a> {
    /// No value (e.g. output was written directly into a target view).
    #[default]
    None,
    /// Decoded array bytes.
    Array(ArrayBytes<'a>),
    /// Raw bytes.
    Bytes(CowBytes<'a>),
    /// Contiguous or vectored encoded byte payload.
    Payload(BytePayload<'a>),
    /// A reusable prepared partial decoder.
    Prepared(Arc<dyn PreparedDecoder>),
    /// Codec-private state persisted across sequential partial encodes.
    EncodeState(PartialEncodeState),
    /// Location of an encoded subchunk within a chunk, or [`None`] if absent.
    SubchunkLocation(Option<Box<SubchunkLocation<'a>>>),
    /// Retrieved encoded subchunk, or [`None`] if absent.
    EncodedSubchunk(Option<EncodedSubchunk>),
}

/// I/O and scheduling description for one child of an [`IndexedTasks`] implementation.
#[derive(Debug)]
pub enum ChildStep<'a> {
    /// No work for this index (produces [`TaskValue::None`] in [`Join::Collect`]).
    Skip,
    /// Pure compute with no I/O (e.g. filling a target, or returning [`Outcome::Next`]).
    Compute {
        /// Scheduling hint for the compute step.
        hint: StepHint,
    },
    /// Fetch `intent` from `source`, then run [`IndexedTasks::compute`] with the resolved reads.
    Read {
        /// Byte source for this child's read.
        source: ByteSource<'a>,
        /// What bytes to fetch from `source`.
        intent: ReadIntent,
        /// Scheduling hint for the compute step.
        hint: StepHint,
    },
}

/// Indexed parallel child tasks that describe each child's I/O and compute without allocating a
/// boxed closure per child.
pub trait IndexedTasks<'a>: MaybeSend + MaybeSync {
    /// Total number of child indices (`0..self.len()`).
    fn len(&self) -> usize;

    /// Returns `true` if there are zero child indices.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Concurrency hint for a single child's inner compute (enables outer/inner concurrency
    /// splitting on nested subchunking).
    fn child_concurrency(&self) -> RecommendedConcurrency {
        RecommendedConcurrency::new_maximum(1)
    }

    /// Describe the I/O needed for child `index`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if planning the child step fails.
    fn step(&self, index: usize) -> Result<ChildStep<'a>, CodecError>;

    /// Execute the pure compute step for child `index` given its resolved `reads`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if decoding or computing fails.
    fn compute(
        &self,
        index: usize,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError>;
}

/// Child work items executed by [`Outcome::Fork`].
pub enum Children<'a> {
    /// Explicit vector of heterogeneous child tasks.
    Tasks(Vec<Task<'a>>),
    /// Indexed children without per-child boxed closures.
    Indexed(Arc<dyn IndexedTasks<'a> + 'a>),
}

impl std::fmt::Debug for Children<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tasks(tasks) => f.debug_tuple("Tasks").field(&tasks.len()).finish(),
            Self::Indexed(indexed) => f.debug_tuple("Indexed").field(&indexed.len()).finish(),
        }
    }
}

impl Children<'_> {
    /// Return the number of child tasks.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Tasks(tasks) => tasks.len(),
            Self::Indexed(indexed) => indexed.len(),
        }
    }

    /// Returns `true` if there are zero children.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Concurrency hint for a single child's inner compute.
    #[must_use]
    pub fn child_concurrency(&self) -> RecommendedConcurrency {
        match self {
            Self::Tasks(_) => RecommendedConcurrency::new_maximum(1),
            Self::Indexed(indexed) => indexed.child_concurrency(),
        }
    }
}

/// Object-safe wrapper around a `Join::Collect` closure that respects [`MaybeSend`].
trait JoinCollectFnBox<'a>: MaybeSend {
    fn call(
        self: Box<Self>,
        values: Vec<TaskValue<'a>>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError>;
}

impl<'a, F> JoinCollectFnBox<'a> for F
where
    F: FnOnce(Vec<TaskValue<'a>>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
{
    fn call(
        self: Box<Self>,
        values: Vec<TaskValue<'a>>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        (*self)(values, ctx)
    }
}

/// Reduction closure invoked by [`Join::Collect`] with every child's [`TaskValue`] in index order.
pub struct JoinCollectFn<'a>(Box<dyn JoinCollectFnBox<'a> + 'a>);

impl std::fmt::Debug for JoinCollectFn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JoinCollectFn(..)")
    }
}

impl<'a> JoinCollectFn<'a> {
    /// Invoke the reduction closure with the collected child values and compute context.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the reduction fails.
    pub fn call(
        self,
        values: Vec<TaskValue<'a>>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        self.0.call(values, ctx)
    }
}

/// Object-safe wrapper around a `Join::Then` closure that respects [`MaybeSend`].
trait JoinThenFnBox<'a>: MaybeSend {
    fn call(self: Box<Self>, ctx: &ComputeCtx) -> Result<Outcome<'a>, CodecError>;
}

impl<'a, F> JoinThenFnBox<'a> for F
where
    F: FnOnce(&ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
{
    fn call(self: Box<Self>, ctx: &ComputeCtx) -> Result<Outcome<'a>, CodecError> {
        (*self)(ctx)
    }
}

/// Barrier continuation invoked by [`Join::Then`] once all children complete without collecting values.
pub struct JoinThenFn<'a>(Box<dyn JoinThenFnBox<'a> + 'a>);

impl std::fmt::Debug for JoinThenFn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JoinThenFn(..)")
    }
}

impl<'a> JoinThenFn<'a> {
    /// Invoke the barrier continuation.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the continuation fails.
    pub fn call(self, ctx: &ComputeCtx) -> Result<Outcome<'a>, CodecError> {
        self.0.call(ctx)
    }
}

/// Barrier or reduction executed after every child of an [`Outcome::Fork`] completes and `children`
/// has been dropped.
#[derive(Debug)]
pub enum Join<'a> {
    /// Collect every child's [`TaskValue`] in index order (`TaskValue::None` for skipped children)
    /// and reduce them.
    Collect(JoinCollectFn<'a>),
    /// Barrier only — no `Vec<TaskValue>` is allocated (e.g. children decoded into a
    /// [`SubdividedTarget`](super::SubdividedTarget)).
    Then(JoinThenFn<'a>),
}

impl<'a> Join<'a> {
    /// Construct [`Join::Collect`] from a reduction closure.
    #[must_use]
    pub fn collect(
        f: impl FnOnce(Vec<TaskValue<'a>>, &ComputeCtx) -> Result<Outcome<'a>, CodecError>
        + MaybeSend
        + 'a,
    ) -> Self {
        Self::Collect(JoinCollectFn(Box::new(f)))
    }

    /// Construct [`Join::Then`] from a barrier continuation.
    #[must_use]
    pub fn then(
        f: impl FnOnce(&ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        Self::Then(JoinThenFn(Box::new(f)))
    }

    /// Returns `true` if this join requires collecting child [`TaskValue`]s in index order.
    #[must_use]
    pub const fn wants_values(&self) -> bool {
        matches!(self, Self::Collect(_))
    }
}

/// The result of stepping a [`Task`].
#[non_exhaustive]
#[derive(Debug)]
pub enum Outcome<'a> {
    /// Terminal result.
    Value(TaskValue<'a>),
    /// Tail-call trampoline to another [`Task`] (driven iteratively without stack growth).
    Next(Box<Task<'a>>),
    /// Independent parallel child tasks with an optional barrier or reduction.
    ///
    /// Drivers drop `children` before invoking `join`.
    Fork {
        /// Child tasks to execute.
        children: Children<'a>,
        /// Optional barrier or reduction run after all children complete.
        join: Option<Join<'a>>,
    },
    /// Ordered storage mutations applied by a write driver, then yielding `then` (or
    /// [`TaskValue::None`] when `then` is [`None`]).
    Write {
        /// Ordered write operations to apply to storage.
        ops: SmallVec<[WriteOp<'a>; 1]>,
        /// Optional terminal value returned by the write driver once all operations succeed.
        ///
        /// [`None`] yields [`TaskValue::None`] with zero heap allocation.
        then: Option<Box<TaskValue<'a>>>,
    },
}

impl<'a> Outcome<'a> {
    /// Construct a terminal [`Outcome::Value`] carrying [`TaskValue::None`].
    #[must_use]
    pub const fn done() -> Self {
        Self::Value(TaskValue::None)
    }

    /// Construct [`Outcome::Write`] with `ops` and terminal value `then`.
    #[must_use]
    pub fn write(ops: impl Into<SmallVec<[WriteOp<'a>; 1]>>, then: TaskValue<'a>) -> Self {
        let then = match then {
            TaskValue::None => None,
            other => Some(Box::new(other)),
        };
        Self::Write {
            ops: ops.into(),
            then,
        }
    }

    /// Construct [`Outcome::Write`] for a single [`WriteOp`] yielding [`TaskValue::None`].
    #[must_use]
    pub fn write_op(op: WriteOp<'a>) -> Self {
        Self::Write {
            ops: SmallVec::from_buf([op]),
            then: None,
        }
    }
}

fn compose_join_map<'a>(join: Option<Join<'a>>, f: MapFn<'a>) -> Join<'a> {
    match join {
        None => Join::then(move |_ctx| Ok(Outcome::Value(f.call(TaskValue::None)))),
        Some(Join::Collect(j)) => {
            Join::collect(move |vals, ctx| Ok(apply_map_outcome(j.call(vals, ctx)?, f)))
        }
        Some(Join::Then(j)) => Join::then(move |ctx| Ok(apply_map_outcome(j.call(ctx)?, f))),
    }
}

fn apply_map_outcome<'a>(outcome: Outcome<'a>, f: MapFn<'a>) -> Outcome<'a> {
    match outcome {
        Outcome::Value(value) => Outcome::Value(f.call(value)),
        Outcome::Next(next) => Outcome::Next(Box::new((*next).map_boxed(f))),
        Outcome::Fork { children, join } => Outcome::Fork {
            children,
            join: Some(compose_join_map(join, f)),
        },
        Outcome::Write { ops, then } => {
            let mapped = f.call(then.map_or(TaskValue::None, |b| *b));
            Outcome::write(ops, mapped)
        }
    }
}

fn compose_join_and_then<'a>(join: Option<Join<'a>>, f: AndThenFn<'a>) -> Join<'a> {
    match join {
        None => Join::then(move |ctx| f.call(TaskValue::None, ctx).map(Outcome::Value)),
        Some(Join::Collect(j)) => {
            Join::collect(move |vals, ctx| apply_and_then_outcome(j.call(vals, ctx)?, f, ctx))
        }
        Some(Join::Then(j)) => Join::then(move |ctx| apply_and_then_outcome(j.call(ctx)?, f, ctx)),
    }
}

fn apply_and_then_outcome<'a>(
    outcome: Outcome<'a>,
    f: AndThenFn<'a>,
    ctx: &ComputeCtx,
) -> Result<Outcome<'a>, CodecError> {
    match outcome {
        Outcome::Value(value) => f.call(value, ctx).map(Outcome::Value),
        Outcome::Next(next) => Ok(Outcome::Next(Box::new((*next).and_then_boxed(f)))),
        Outcome::Fork { children, join } => Ok(Outcome::Fork {
            children,
            join: Some(compose_join_and_then(join, f)),
        }),
        Outcome::Write { ops, then } => {
            let mapped = f.call(then.map_or(TaskValue::None, |b| *b), ctx)?;
            Ok(Outcome::write(ops, mapped))
        }
    }
}

fn compose_join_then<'a>(join: Option<Join<'a>>, f: ThenFn<'a>) -> Join<'a> {
    match join {
        None => Join::then(move |ctx| f.call(TaskValue::None, ctx)),
        Some(Join::Collect(j)) => {
            Join::collect(move |vals, ctx| apply_then_outcome(j.call(vals, ctx)?, f, ctx))
        }
        Some(Join::Then(j)) => Join::then(move |ctx| apply_then_outcome(j.call(ctx)?, f, ctx)),
    }
}

fn apply_then_outcome<'a>(
    outcome: Outcome<'a>,
    f: ThenFn<'a>,
    ctx: &ComputeCtx,
) -> Result<Outcome<'a>, CodecError> {
    match outcome {
        Outcome::Value(value) => f.call(value, ctx),
        Outcome::Next(next) => Ok(Outcome::Next(Box::new((*next).then_boxed(f)))),
        Outcome::Fork { children, join } => Ok(Outcome::Fork {
            children,
            join: Some(compose_join_then(join, f)),
        }),
        Outcome::Write { ops, then } => match f.call(then.map_or(TaskValue::None, |b| *b), ctx)? {
            Outcome::Value(mapped) => Ok(Outcome::write(ops, mapped)),
            other => Err(CodecError::Other(format!(
                "Task::then cannot chain non-terminal outcome {other:?} after Outcome::Write"
            ))),
        },
    }
}

/// Object-safe wrapper around a `FnOnce` compute continuation that respects [`MaybeSend`].
trait ComputeFnBox<'a>: MaybeSend {
    fn call(self: Box<Self>, reads: Reads<'a>, ctx: &ComputeCtx)
    -> Result<Outcome<'a>, CodecError>;
}

impl<'a, F> ComputeFnBox<'a> for F
where
    F: FnOnce(Reads<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
{
    fn call(
        self: Box<Self>,
        reads: Reads<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        (*self)(reads, ctx)
    }
}

type ComputeFn<'a> = Box<dyn ComputeFnBox<'a> + 'a>;

/// Object-safe wrapper around a `FnOnce` value mapper that respects [`MaybeSend`].
trait MapFnBox<'a>: MaybeSend {
    fn call(self: Box<Self>, value: TaskValue<'a>) -> TaskValue<'a>;
}

impl<'a, F> MapFnBox<'a> for F
where
    F: FnOnce(TaskValue<'a>) -> TaskValue<'a> + MaybeSend + 'a,
{
    fn call(self: Box<Self>, value: TaskValue<'a>) -> TaskValue<'a> {
        (*self)(value)
    }
}

type MapFn<'a> = Box<dyn MapFnBox<'a> + 'a>;

/// Object-safe wrapper around a fallible `FnOnce` post-step continuation that respects [`MaybeSend`].
trait AndThenFnBox<'a>: MaybeSend {
    fn call(
        self: Box<Self>,
        value: TaskValue<'a>,
        ctx: &ComputeCtx,
    ) -> Result<TaskValue<'a>, CodecError>;
}

impl<'a, F> AndThenFnBox<'a> for F
where
    F: FnOnce(TaskValue<'a>, &ComputeCtx) -> Result<TaskValue<'a>, CodecError> + MaybeSend + 'a,
{
    fn call(
        self: Box<Self>,
        value: TaskValue<'a>,
        ctx: &ComputeCtx,
    ) -> Result<TaskValue<'a>, CodecError> {
        (*self)(value, ctx)
    }
}

type AndThenFn<'a> = Box<dyn AndThenFnBox<'a> + 'a>;

/// Object-safe wrapper around a fallible `FnOnce` outcome continuation that respects [`MaybeSend`].
trait ThenFnBox<'a>: MaybeSend {
    fn call(
        self: Box<Self>,
        value: TaskValue<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError>;
}

impl<'a, F> ThenFnBox<'a> for F
where
    F: FnOnce(TaskValue<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
{
    fn call(
        self: Box<Self>,
        value: TaskValue<'a>,
        ctx: &ComputeCtx,
    ) -> Result<Outcome<'a>, CodecError> {
        (*self)(value, ctx)
    }
}

type ThenFn<'a> = Box<dyn ThenFnBox<'a> + 'a>;

/// A deferred sans-I/O step exposing everything a built-in or external driver needs.
pub struct DeferredStep<'a> {
    source: Option<ByteSource<'a>>,
    intent: ReadIntent,
    hint: StepHint,
    compute: ComputeFn<'a>,
}

impl std::fmt::Debug for DeferredStep<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredStep")
            .field("source", &self.source)
            .field("intent", &self.intent)
            .field("hint", &self.hint)
            .finish_non_exhaustive()
    }
}

impl<'a> DeferredStep<'a> {
    /// Return the [`ByteSource`] for this step, if any.
    #[must_use]
    pub const fn source(&self) -> Option<&ByteSource<'a>> {
        self.source.as_ref()
    }

    /// Return the [`ReadIntent`] describing what bytes this step needs.
    #[must_use]
    pub const fn intent(&self) -> &ReadIntent {
        &self.intent
    }

    /// Return the scheduling [`StepHint`] for this step.
    #[must_use]
    pub const fn hint(&self) -> StepHint {
        self.hint
    }

    /// Returns `true` if fulfilling [`intent`](Self::intent) requires external storage I/O.
    #[must_use]
    pub fn needs_external_io(&self) -> bool {
        match &self.intent {
            ReadIntent::None => false,
            ReadIntent::Ranges(_) | ReadIntent::RangesWithSize(_) | ReadIntent::SizeOnly => {
                self.source.as_ref().is_some_and(ByteSource::is_external)
            }
        }
    }

    /// Consume this step and invoke its pure compute continuation with `reads` and `ctx`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the compute continuation fails.
    pub fn run(self, reads: Reads<'a>, ctx: &ComputeCtx) -> Result<Outcome<'a>, CodecError> {
        self.compute.call(reads, ctx)
    }
}

/// Public decomposition of a [`Task`] for built-in and external drivers.
#[derive(Debug)]
pub enum TaskStep<'a> {
    /// Immediate outcome with zero heap allocation.
    Ready(Outcome<'a>),
    /// Deferred read and/or compute step.
    Deferred(DeferredStep<'a>),
}

/// A unit of planned sans-I/O work.
#[derive(Debug)]
pub struct Task<'a>(TaskStep<'a>);

impl<'a> Task<'a> {
    /// Construct an immediate value task with zero heap allocation.
    #[must_use]
    pub const fn value(value: TaskValue<'a>) -> Self {
        Self(TaskStep::Ready(Outcome::Value(value)))
    }

    /// Construct an immediate empty (`TaskValue::None`) task with zero heap allocation.
    #[must_use]
    pub const fn done() -> Self {
        Self::value(TaskValue::None)
    }

    /// Construct an immediate task yielding `outcome` with zero heap allocation.
    #[must_use]
    pub const fn ready(outcome: Outcome<'a>) -> Self {
        Self(TaskStep::Ready(outcome))
    }

    /// Construct a task that fetches `ranges` from `source`, then runs `compute`.
    pub fn read(
        source: ByteSource<'a>,
        ranges: impl Into<SmallVec<[ByteRange; 1]>>,
        compute: impl FnOnce(Reads<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        Self(TaskStep::Deferred(DeferredStep {
            source: Some(source),
            intent: ReadIntent::Ranges(ranges.into()),
            hint: StepHint::default(),
            compute: Box::new(compute),
        }))
    }

    /// Construct a task that fetches `ranges` from `source` along with the source window's total
    /// logical byte length, then runs `compute`.
    pub fn read_with_size(
        source: ByteSource<'a>,
        ranges: impl Into<SmallVec<[ByteRange; 1]>>,
        compute: impl FnOnce(Reads<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        Self(TaskStep::Deferred(DeferredStep {
            source: Some(source),
            intent: ReadIntent::RangesWithSize(ranges.into()),
            hint: StepHint::default(),
            compute: Box::new(compute),
        }))
    }

    /// Construct a task that queries only whether `source` exists and its total logical byte
    /// length, then runs `compute`.
    pub fn size(
        source: ByteSource<'a>,
        compute: impl FnOnce(Reads<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        Self(TaskStep::Deferred(DeferredStep {
            source: Some(source),
            intent: ReadIntent::SizeOnly,
            hint: StepHint::default(),
            compute: Box::new(compute),
        }))
    }

    /// Construct a pure deferred compute task requiring no I/O (`ReadIntent::None`).
    pub fn compute(
        compute: impl FnOnce(&ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        Self(TaskStep::Deferred(DeferredStep {
            source: None,
            intent: ReadIntent::None,
            hint: StepHint::default(),
            compute: Box::new(move |_reads: Reads<'a>, ctx: &ComputeCtx| compute(ctx)),
        }))
    }

    /// Attach a scheduling [`StepHint`] to a deferred task.
    ///
    /// Has no effect on an already-[`Ready`](TaskStep::Ready) task.
    #[must_use]
    pub fn with_hint(mut self, hint: StepHint) -> Self {
        if let TaskStep::Deferred(step) = &mut self.0 {
            step.hint = hint;
        }
        self
    }

    /// Transform the terminal [`TaskValue`] produced by this task.
    ///
    /// Runs inline with zero heap allocation when this task is already [`Ready`](TaskStep::Ready)
    /// with [`Outcome::Value`].
    #[must_use]
    pub fn map(self, f: impl FnOnce(TaskValue<'a>) -> TaskValue<'a> + MaybeSend + 'a) -> Self {
        match self.0 {
            TaskStep::Ready(Outcome::Value(value)) => Self::value(f(value)),
            other => Self(other).map_boxed(Box::new(f)),
        }
    }

    fn map_boxed(self, f: MapFn<'a>) -> Self {
        match self.0 {
            TaskStep::Ready(outcome) => Self::ready(apply_map_outcome(outcome, f)),
            TaskStep::Deferred(step) => {
                let DeferredStep {
                    source,
                    intent,
                    hint,
                    compute,
                } = step;
                Self(TaskStep::Deferred(DeferredStep {
                    source,
                    intent,
                    hint,
                    compute: Box::new(move |reads: Reads<'a>, ctx: &ComputeCtx| {
                        Ok(apply_map_outcome(compute.call(reads, ctx)?, f))
                    }),
                }))
            }
        }
    }

    /// Attach a fallible post-step continuation executed with [`ComputeCtx`] once this task yields
    /// its terminal [`TaskValue`] (after any [`Outcome::Next`] trampolines or [`Outcome::Fork`]
    /// joins complete).
    #[must_use]
    pub fn and_then(
        self,
        f: impl FnOnce(TaskValue<'a>, &ComputeCtx) -> Result<TaskValue<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        self.and_then_boxed(Box::new(f))
    }

    fn and_then_boxed(self, f: AndThenFn<'a>) -> Self {
        match self.0 {
            TaskStep::Ready(Outcome::Value(value)) => {
                Self::compute(move |ctx| f.call(value, ctx).map(Outcome::Value))
            }
            TaskStep::Ready(Outcome::Next(next)) => {
                Self::ready(Outcome::Next(Box::new((*next).and_then_boxed(f))))
            }
            TaskStep::Ready(Outcome::Fork { children, join }) => Self::ready(Outcome::Fork {
                children,
                join: Some(compose_join_and_then(join, f)),
            }),
            TaskStep::Ready(Outcome::Write { ops, then }) => Self::compute(move |ctx| {
                let mapped = f.call(then.map_or(TaskValue::None, |b| *b), ctx)?;
                Ok(Outcome::write(ops, mapped))
            }),
            TaskStep::Deferred(step) => {
                let DeferredStep {
                    source,
                    intent,
                    hint,
                    compute,
                } = step;
                Self(TaskStep::Deferred(DeferredStep {
                    source,
                    intent,
                    hint,
                    compute: Box::new(move |reads: Reads<'a>, ctx: &ComputeCtx| {
                        apply_and_then_outcome(compute.call(reads, ctx)?, f, ctx)
                    }),
                }))
            }
        }
    }

    /// Attach a fallible continuation executed with [`ComputeCtx`] once this task yields its
    /// terminal [`TaskValue`], returning the next [`Outcome`] (which may issue further reads,
    /// forks, or writes).
    #[must_use]
    pub fn then(
        self,
        f: impl FnOnce(TaskValue<'a>, &ComputeCtx) -> Result<Outcome<'a>, CodecError> + MaybeSend + 'a,
    ) -> Self {
        self.then_boxed(Box::new(f))
    }

    fn then_boxed(self, f: ThenFn<'a>) -> Self {
        match self.0 {
            TaskStep::Ready(Outcome::Value(value)) => Self::compute(move |ctx| f.call(value, ctx)),
            TaskStep::Ready(Outcome::Next(next)) => {
                Self::ready(Outcome::Next(Box::new((*next).then_boxed(f))))
            }
            TaskStep::Ready(Outcome::Fork { children, join }) => Self::ready(Outcome::Fork {
                children,
                join: Some(compose_join_then(join, f)),
            }),
            TaskStep::Ready(Outcome::Write { ops, then }) => Self::compute(move |ctx| {
                match f.call(then.map_or(TaskValue::None, |b| *b), ctx)? {
                    Outcome::Value(mapped) => Ok(Outcome::write(ops, mapped)),
                    other => Err(CodecError::Other(format!(
                        "Task::then cannot chain non-terminal outcome {other:?} after Outcome::Write"
                    ))),
                }
            }),
            TaskStep::Deferred(step) => {
                let DeferredStep {
                    source,
                    intent,
                    hint,
                    compute,
                } = step;
                Self(TaskStep::Deferred(DeferredStep {
                    source,
                    intent,
                    hint,
                    compute: Box::new(move |reads: Reads<'a>, ctx: &ComputeCtx| {
                        apply_then_outcome(compute.call(reads, ctx)?, f, ctx)
                    }),
                }))
            }
        }
    }

    /// Decompose this task into its next [`TaskStep`] for execution by a driver.
    #[must_use]
    pub fn into_step(self) -> TaskStep<'a> {
        self.0
    }

    /// Convert this task into an [`Outcome`], returning a [`Ready`](TaskStep::Ready) outcome
    /// directly without boxing it into [`Outcome::Next`].
    #[must_use]
    pub fn into_outcome(self) -> Outcome<'a> {
        match self.0 {
            TaskStep::Ready(outcome) => outcome,
            TaskStep::Deferred(_) => Outcome::Next(Box::new(self)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ResolvedRange;

    #[test]
    fn plan_type_sizes() {
        assert!(
            size_of::<StepHint>() <= 8,
            "StepHint size {}",
            size_of::<StepHint>()
        );
        assert!(
            size_of::<ResolvedRange>() <= 40,
            "ResolvedRange size {}",
            size_of::<ResolvedRange>()
        );
        assert!(
            size_of::<ByteSource<'_>>() <= 64,
            "ByteSource size {}",
            size_of::<ByteSource<'_>>()
        );
        assert!(
            size_of::<ReadIntent>() <= 48,
            "ReadIntent size {}",
            size_of::<ReadIntent>()
        );
        assert!(
            size_of::<Reads<'_>>() <= 64,
            "Reads size {}",
            size_of::<Reads<'_>>()
        );
        assert!(
            size_of::<WriteOp<'_>>() <= 48,
            "WriteOp size {}",
            size_of::<WriteOp<'_>>()
        );
        assert!(
            size_of::<TaskValue<'_>>() <= 96,
            "TaskValue size {}",
            size_of::<TaskValue<'_>>()
        );
        assert!(
            size_of::<Outcome<'_>>() <= 96,
            "Outcome size {}",
            size_of::<Outcome<'_>>()
        );
        assert!(
            size_of::<DeferredStep<'_>>() <= 128,
            "DeferredStep size {}",
            size_of::<DeferredStep<'_>>()
        );
        assert!(
            size_of::<Task<'_>>() <= 136,
            "Task size {}",
            size_of::<Task<'_>>()
        );
    }

    #[test]
    fn deferred_step_needs_external_io() {
        let compute = Task::compute(|_| Ok(Outcome::done()));
        let TaskStep::Deferred(step) = compute.into_step() else {
            panic!("expected deferred");
        };
        assert!(!step.needs_external_io());
        assert_eq!(step.intent(), &ReadIntent::None);
        assert!(step.source().is_none());

        let read = Task::read(ByteSource::external(), [ByteRange::Suffix(4)], |_, _| {
            Ok(Outcome::done())
        });
        let TaskStep::Deferred(step) = read.into_step() else {
            panic!("expected deferred");
        };
        assert!(step.needs_external_io());
        assert!(step.source().is_some_and(ByteSource::is_external));
    }

    #[test]
    fn map_and_and_then_propagate_across_next() {
        let ctx = ComputeCtx::new(ComputeResources::default());

        let task = Task::value(TaskValue::Bytes(CowBytes::from(vec![1u8, 2]))).map(|v| {
            let TaskValue::Bytes(b) = v else {
                panic!("expected Bytes");
            };
            TaskValue::Bytes(CowBytes::from(b.iter().map(|x| x + 10).collect::<Vec<_>>()))
        });
        let TaskStep::Ready(Outcome::Value(TaskValue::Bytes(b))) = task.into_step() else {
            panic!("expected Ready(Value)");
        };
        assert_eq!(b.as_ref(), &[11, 12]);

        let mut task = Task::compute(|_| {
            Ok(Outcome::Next(Box::new(Task::compute(|_| {
                Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![5u8]))))
            }))))
        })
        .and_then(|v, _| {
            let TaskValue::Bytes(b) = v else {
                panic!("expected Bytes");
            };
            Ok(TaskValue::Bytes(CowBytes::from(vec![b[0] * 3])))
        });

        let result = loop {
            let outcome = match task.into_step() {
                TaskStep::Ready(o) => o,
                TaskStep::Deferred(s) => s.run(Reads::Missing, &ctx).unwrap(),
            };
            match outcome {
                Outcome::Value(v) => break v,
                Outcome::Next(next) => task = *next,
                Outcome::Fork { .. } | Outcome::Write { .. } => panic!("unexpected outcome"),
            }
        };
        let TaskValue::Bytes(b) = result else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[15]);
    }

    #[test]
    fn map_and_and_then_compose_over_fork() {
        let ctx = ComputeCtx::new(ComputeResources::default());

        // `map` over Fork with `join: None` attaches a `Join::Then` transforming `TaskValue::None`.
        let task = Task::ready(Outcome::Fork {
            children: Children::Tasks(Vec::new()),
            join: None,
        })
        .map(|v| {
            assert!(matches!(v, TaskValue::None));
            TaskValue::Bytes(CowBytes::from(vec![7u8]))
        });
        let TaskStep::Ready(Outcome::Fork {
            children,
            join: Some(Join::Then(join)),
        }) = task.into_step()
        else {
            panic!("expected Fork with Join::Then");
        };
        assert!(children.is_empty());
        let Outcome::Value(TaskValue::Bytes(b)) = join.call(&ctx).unwrap() else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[7]);

        // `and_then` over Fork with `Join::Collect` composes onto the reduced value.
        let task = Task::ready(Outcome::Fork {
            children: Children::Tasks(vec![Task::done()]),
            join: Some(Join::collect(|vals, _| {
                Ok(Outcome::Value(TaskValue::Bytes(CowBytes::from(vec![
                    vals.len() as u8,
                ]))))
            })),
        })
        .and_then(|v, _| {
            let TaskValue::Bytes(b) = v else {
                panic!("expected Bytes");
            };
            Ok(TaskValue::Bytes(CowBytes::from(vec![b[0] + 41])))
        });
        let TaskStep::Ready(Outcome::Fork {
            children,
            join: Some(Join::Collect(join)),
        }) = task.into_step()
        else {
            panic!("expected Fork with Join::Collect");
        };
        assert_eq!(children.len(), 1);
        let Outcome::Value(TaskValue::Bytes(b)) = join.call(vec![TaskValue::None], &ctx).unwrap()
        else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[42]);
    }
}
