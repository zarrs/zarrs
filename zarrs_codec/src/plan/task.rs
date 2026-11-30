//! Sans-I/O task protocol types for planned codec operations.

use std::sync::Arc;

use maybe_send_sync::MaybeSend;
use smallvec::SmallVec;
use zarrs_storage::byte_range::ByteRange;

use super::prepare::PreparedDecoder;
use super::source::ByteSource;
use crate::{ArrayBytes, CodecError, ComputeResources, CowBytes};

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
}

/// Result supplied by a driver to [`DeferredStep::run`].
#[derive(Debug)]
pub enum Reads<'a> {
    /// Stored value does not exist, or the step had [`ReadIntent::None`].
    Missing,
    /// Stored value exists; `slices` is 1-to-1 with the requested [`ByteRange`]s.
    Present {
        /// The fetched and validated byte slices.
        slices: SmallVec<[CowBytes<'a>; 1]>,
    },
}

impl<'a> Reads<'a> {
    /// Construct [`Reads::Present`] from `slices`.
    #[must_use]
    pub fn present(slices: impl Into<SmallVec<[CowBytes<'a>; 1]>>) -> Self {
        Self::Present {
            slices: slices.into(),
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
    /// A reusable prepared partial decoder.
    Prepared(Arc<dyn PreparedDecoder>),
}

/// The result of stepping a [`Task`].
#[non_exhaustive]
#[derive(Debug)]
pub enum Outcome<'a> {
    /// Terminal result.
    Value(TaskValue<'a>),
    /// Tail-call trampoline to another [`Task`] (driven iteratively without stack growth).
    Next(Box<Task<'a>>),
}

impl Outcome<'_> {
    /// Construct a terminal [`Outcome::Value`] carrying [`TaskValue::None`].
    #[must_use]
    pub const fn done() -> Self {
        Self::Value(TaskValue::None)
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
            ReadIntent::Ranges(_) => self.source.as_ref().is_some_and(ByteSource::is_external),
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
            TaskStep::Ready(Outcome::Value(value)) => Self::value(f.call(value)),
            TaskStep::Ready(Outcome::Next(next)) => {
                Self::ready(Outcome::Next(Box::new((*next).map_boxed(f))))
            }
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
                        match compute.call(reads, ctx)? {
                            Outcome::Value(value) => Ok(Outcome::Value(f.call(value))),
                            Outcome::Next(next) => {
                                Ok(Outcome::Next(Box::new((*next).map_boxed(f))))
                            }
                        }
                    }),
                }))
            }
        }
    }

    /// Attach a fallible post-step continuation executed with [`ComputeCtx`] once this task yields
    /// its terminal [`TaskValue`] (after any [`Outcome::Next`] trampolines complete).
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
                        match compute.call(reads, ctx)? {
                            Outcome::Value(value) => f.call(value, ctx).map(Outcome::Value),
                            Outcome::Next(next) => {
                                Ok(Outcome::Next(Box::new((*next).and_then_boxed(f))))
                            }
                        }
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
            size_of::<ReadIntent>() <= 40,
            "ReadIntent size {}",
            size_of::<ReadIntent>()
        );
        assert!(
            size_of::<Reads<'_>>() <= 48,
            "Reads size {}",
            size_of::<Reads<'_>>()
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
            }
        };
        let TaskValue::Bytes(b) = result else {
            panic!("expected Bytes");
        };
        assert_eq!(b.as_ref(), &[15]);
    }
}
