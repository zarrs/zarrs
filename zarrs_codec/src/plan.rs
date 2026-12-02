//! Pure sans-I/O task protocol for planned codec execution.
//!
//! Codecs describe partial reads and writes as composable [`Task`] values over
//! [`ByteSource`] windows without touching storage traits, async runtimes, or thread pools.
//! Built-in or external drivers step tasks via [`Task::into_step`] and [`DeferredStep::run`].

pub mod decode;
pub mod encode;
pub mod prepare;
pub mod source;
pub mod subchunk;
pub mod target;
pub mod task;

pub use crate::SourceStep;
pub use decode::{
    ArrayToArrayDecodePlan, DecodeRequest, MappedDecodeFn, PlanIndexer, TaskTarget, decode_whole,
    is_whole_chunk, place_decoded, place_fill_value, plan_decode_whole,
    plan_elementwise_decode_request, whole_chunk_hint,
};
pub use encode::{
    ArrayToArrayEncodePlan, PartialEncodeRequest, PartialEncodeState, PartialEncodeStateTraits,
    PartialWriteMode, WriteOp, decode_and_update, encode_or_erase, plan_elementwise_encode_request,
    plan_partial_encode_whole,
};
pub use prepare::{
    DecodedDecoder, MissingDecoder, PrepareDecode, PreparedDecoder, SourceDecoder,
    prepare_decode_default,
};
pub use source::{ByteSource, ByteSourceKind, RangeDecoder, ResolvedRange};
pub use subchunk::{EncodedSubchunk, SubchunkLocation, plan_retrieve_encoded_subchunk};
pub use target::{OwnedFixedTarget, OwnedOutput, SubdividedTarget};
pub use task::{
    ChildStep, Children, ComputeCtx, DeferredStep, IndexedTasks, Join, JoinCollectFn, JoinThenFn,
    Outcome, ReadIntent, Reads, StepHint, Task, TaskStep, TaskValue,
};
