//! Sans-I/O task drivers over synchronous and asynchronous byte handles.

use ambisync::ambisync;
use smallvec::SmallVec;
#[cfg(feature = "async")]
use zarrs_codec::AsyncBytesPartialDecoderTraits;
use zarrs_codec::plan::{
    ComputeCtx, DeferredStep, Outcome, ReadIntent, Reads, ResolvedRange, Task, TaskStep, TaskValue,
};
use zarrs_codec::{CodecError, CodecOptions, CowBytes, Resources, SyncBytesPartialDecoderTraits};
use zarrs_storage::byte_range::ByteRange;

/// External fetch work extracted from a [`DeferredStep`] before any I/O or `.await`.
enum PreparedFetch<'a> {
    /// No external I/O needed; pass these reads directly to [`DeferredStep::run`].
    Immediate(Reads<'a>),
    /// Fetch a single resolved range without allocating a range vector.
    Single(ResolvedRange),
    /// Fetch zero or multiple resolved ranges.
    Many {
        resolved: Vec<ResolvedRange>,
        ext_ranges: Vec<ByteRange>,
    },
}

/// Resolve a deferred step's read intent synchronously so no temporary `SmallVec` lives across `.await`.
fn prepare_step<'a>(step: &DeferredStep<'a>) -> Result<PreparedFetch<'a>, CodecError> {
    match (step.source(), step.intent()) {
        (_, ReadIntent::None) => Ok(PreparedFetch::Immediate(Reads::Missing)),
        (Some(source), ReadIntent::Ranges(ranges)) => {
            if !source.is_external() {
                return Ok(PreparedFetch::Immediate(source.read_inline(ranges)?));
            }
            match ranges.as_slice() {
                [single] => Ok(PreparedFetch::Single(source.resolve_range(*single)?)),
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

/// Drive a sans-I/O [`Task`] to completion against a synchronous or asynchronous byte partial decoder.
#[ambisync(
    sync(
        name = "drive",
        types(
            AsyncBytesPartialDecoderTraits => SyncBytesPartialDecoderTraits,
        )
    ),
    async(feature = "async")
)]
pub(crate) async fn async_drive<'a, H: AsyncBytesPartialDecoderTraits + ?Sized>(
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
                let reads = match prepare_step(&step)? {
                    PreparedFetch::Immediate(reads) => reads,
                    PreparedFetch::Single(resolved) => {
                        let raw = input
                            .partial_decode(resolved.external_range(), options, resources)
                            .await?;
                        finish_single(resolved, raw)?
                    }
                    PreparedFetch::Many {
                        resolved,
                        ext_ranges,
                    } => {
                        let raw = input
                            .partial_decode_many(
                                Box::new(ext_ranges.into_iter()),
                                options,
                                resources,
                            )
                            .await?;
                        finish_many(&resolved, raw)?
                    }
                };
                step.run(reads, &ctx)?
            }
        };
        match outcome {
            Outcome::Value(value) => return Ok(value),
            Outcome::Next(next) => task = *next,
            _ => return Err(CodecError::Other("unsupported task outcome".to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use zarrs_codec::plan::{ByteSource, Outcome, Reads, Task, TaskValue};
    use zarrs_codec::{CodecError, CodecOptions, CowBytes, Resources};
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
}
