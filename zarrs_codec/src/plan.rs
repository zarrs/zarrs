//! Pure sans-I/O task protocol for planned codec execution.
//!
//! Codecs describe partial reads (and later writes) as composable [`Task`] values over
//! [`ByteSource`] windows without touching storage traits, async runtimes, or thread pools.
//! Built-in or external drivers step tasks via [`Task::into_step`] and [`DeferredStep::run`].

pub mod decode;
pub mod prepare;
pub mod source;
pub mod task;

pub use crate::SourceStep;
pub use decode::{
    ArrayToArrayDecodePlan, DecodeRequest, MappedDecodeFn, PlanIndexer, TaskTarget, decode_whole,
    is_whole_chunk, place_fill_value, plan_decode_whole, plan_elementwise_decode_request,
    whole_chunk_hint,
};
pub use prepare::{
    DecodedDecoder, MissingDecoder, PrepareDecode, PreparedDecoder, SourceDecoder,
    prepare_decode_default,
};
pub use source::{ByteSource, ByteSourceKind, RangeDecoder, ResolvedRange};
pub use task::{
    ComputeCtx, DeferredStep, Outcome, ReadIntent, Reads, StepHint, Task, TaskStep, TaskValue,
};
