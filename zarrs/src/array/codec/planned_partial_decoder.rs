//! Planned partial array decoder facade backed by [`driver::drive`] and [`driver::async_drive`].

use std::num::NonZeroU64;
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use crate::array::Resources;
use zarrs_chunk_grid::{ArraySubset, ChunkGrid, Indexer};
#[cfg(feature = "async")]
use zarrs_codec::plan::OwnedFixedTarget;
use zarrs_codec::plan::{
    ByteSource, Children, DecodeRequest, Join, Outcome, PlanIndexer, PrepareDecode,
    PreparedDecoder, Task, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes,
};
use zarrs_data_type::DataType;
use zarrs_storage::byte_range::ByteRangeIterator;
use zarrs_storage::{Bytes, StorageError};

#[cfg(feature = "async")]
use super::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncBytesPartialDecoderTraits,
};
use super::{
    CodecIoError, SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncBytesPartialDecoderTraits, driver,
};

/// Placeholder handle used when a [`PreparedDecoder`] or in-memory task requires no external I/O.
pub(crate) struct NoExternalHandle;

impl SyncBytesPartialDecoderTraits for NoExternalHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(None)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        _decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        Err(StorageError::Other(
            "prepared decoder attempted external I/O after declaring none".to_string(),
        ))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for NoExternalHandle {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(None)
    }

    fn size_held(&self) -> usize {
        0
    }

    async fn partial_decode_many<'a>(
        &'a self,
        _decoded_regions: ByteRangeIterator<'a>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        Err(StorageError::Other(
            "prepared decoder attempted external I/O after declaring none".to_string(),
        ))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// Zero-sized handle representing a known-absent chunk without heap allocation.
struct MissingExternalHandle;

impl SyncBytesPartialDecoderTraits for MissingExternalHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(None)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        _decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        Ok(None)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for MissingExternalHandle {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        Ok(None)
    }

    fn size_held(&self) -> usize {
        0
    }

    async fn partial_decode_many<'a>(
        &'a self,
        _decoded_regions: ByteRangeIterator<'a>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        Ok(None)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

enum ExternalHandle<H: ?Sized> {
    None,
    Missing,
    Present(Arc<H>),
}

/// A partial array decoder backed by a reusable [`PreparedDecoder`] and driven via [`driver::drive`] and [`driver::async_drive`].
pub struct PlannedArrayPartialDecoder<H: ?Sized> {
    prepared: Arc<dyn PreparedDecoder>,
    input_handle: ExternalHandle<H>,
    data_type: DataType,
    io_hint: driver::SyncIoHint,
}

fn expect_prepared_value(value: TaskValue<'_>) -> Result<Arc<dyn PreparedDecoder>, CodecError> {
    if let TaskValue::Prepared(prepared) = value {
        Ok(prepared)
    } else {
        Err(CodecError::Other(format!(
            "planned prepare_decode produced unexpected task value: {value:?}"
        )))
    }
}

pub(crate) fn expect_array_value(value: TaskValue<'_>) -> Result<ArrayBytes<'static>, CodecError> {
    if let TaskValue::Array(bytes) = value {
        Ok(bytes.into_owned())
    } else {
        Err(CodecError::Other(format!(
            "planned decode produced unexpected task value: {value:?}"
        )))
    }
}

type DecodeManySlot = Arc<OnceLock<Vec<ArrayBytes<'static>>>>;

/// Build a single `'static` fork task that decodes every subset in `subsets` over `prepared`,
/// depositing the ordered results into the returned [`OnceLock`] slot upon join.
fn plan_decode_many_task(
    prepared: &Arc<dyn PreparedDecoder>,
    subsets: &[ArraySubset],
    options: &CodecOptions,
) -> Result<(Task<'static>, DecodeManySlot), CodecError> {
    let mut children = Vec::with_capacity(subsets.len());
    for subset in subsets {
        let request = DecodeRequest {
            indexer: PlanIndexer::Subset(subset.clone()),
            target: TaskTarget::Value,
        };
        children.push(prepared.clone().plan_decode(request, options)?);
    }
    let output = Arc::new(OnceLock::new());
    let output_slot = Arc::clone(&output);
    let task = Task::ready(Outcome::Fork {
        children: Children::Tasks(children),
        join: Some(Join::collect(move |values, _ctx| {
            let mut decoded = Vec::with_capacity(values.len());
            for value in values {
                decoded.push(expect_array_value(value)?);
            }
            let _ = output_slot.set(decoded);
            Ok(Outcome::done())
        })),
    });
    Ok((task, output))
}

fn take_decode_many_output(output: DecodeManySlot) -> Result<Vec<ArrayBytes<'static>>, CodecError> {
    Arc::into_inner(output)
        .and_then(OnceLock::into_inner)
        .ok_or_else(|| CodecError::Other("batched partial decode did not produce output".into()))
}

/// Plan a `'static` whole-chunk ranged decode as a single [`Task<'static>`] chaining
/// `prepare_decode` and `prepared.plan_decode(whole_subset, target)`.
///
/// Keeping both phases in one task allows the driver to share its per-drive prefetch window and
/// conditional `if_match` version token across the initial metadata/index fetch and subsequent
/// subchunk range fetches.
fn plan_ranged_whole_decode_static(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    shape: &[NonZeroU64],
    target: TaskTarget<'static>,
    options: &CodecOptions,
) -> Result<Task<'static>, CodecError> {
    let whole_subset = ArraySubset::new_with_shape(bytemuck::must_cast_slice(shape));
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(whole_subset),
        target,
    };
    let options_owned = *options;
    match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => prepared.plan_decode(request, options),
        PrepareDecode::Plan(prepare_task) => Ok(prepare_task.then(move |val, _ctx| {
            let prepared = expect_prepared_value(val)?;
            Ok(prepared
                .plan_decode(request, &options_owned)?
                .into_outcome())
        })),
    }
}

/// Plan and drive a ranged synchronous whole-chunk decode.
#[inline(never)]
pub(crate) fn plan_and_drive_ranged_whole_decode_sync<H: SyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecIoError> {
    let task = plan_ranged_whole_decode_static(codec, shape, TaskTarget::Value, options)?;
    Ok(expect_array_value(driver::drive(
        task, handle, options, resources,
    )?)?)
}

/// Plan and drive a ranged synchronous whole-chunk decode directly into `output_target`.
#[inline(never)]
pub(crate) fn plan_and_drive_ranged_whole_decode_into_sync<
    H: SyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let whole_subset = ArraySubset::new_with_shape(bytemuck::must_cast_slice(shape));
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(whole_subset),
        target: TaskTarget::Into(output_target.reborrow()),
    };
    match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            let task = prepared.plan_decode(request, options)?;
            let _ = driver::drive(task, handle, options, resources)?;
        }
        PrepareDecode::Plan(prepare_task) => {
            let _ = driver::drive_prepare_then::<(), _, _>(
                prepare_task,
                handle,
                options,
                resources,
                |val| {
                    Ok(ControlFlow::Continue(
                        expect_prepared_value(val)?.plan_decode(request, options)?,
                    ))
                },
            )?;
        }
    }
    Ok(())
}

/// Plan and drive a ranged asynchronous whole-chunk decode, offloading eligible compute to Rayon.
#[cfg(feature = "async")]
#[inline(never)]
pub(crate) async fn plan_and_drive_ranged_whole_decode_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecIoError> {
    let task = plan_ranged_whole_decode_static(codec, shape, TaskTarget::Value, options)?;
    Ok(expect_array_value(
        driver::async_drive_offload(task, handle, options, resources).await?,
    )?)
}

/// Plan and drive a ranged asynchronous whole-chunk decode directly into `output_target`.
#[cfg(feature = "async")]
#[inline(never)]
pub(crate) async fn plan_and_drive_ranged_whole_decode_into_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let whole_subset = ArraySubset::new_with_shape(bytemuck::must_cast_slice(shape));
    let request = DecodeRequest {
        indexer: PlanIndexer::Subset(whole_subset),
        target: TaskTarget::Into(output_target.reborrow()),
    };
    match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            let task = prepared.plan_decode(request, options)?;
            let _ = driver::async_drive(task, handle, options, resources).await?;
        }
        PrepareDecode::Plan(prepare_task) => {
            let _ = driver::async_drive_prepare_then::<(), _, _>(
                prepare_task,
                handle,
                options,
                resources,
                |val| {
                    Ok(ControlFlow::Continue(
                        expect_prepared_value(val)?.plan_decode(request, options)?,
                    ))
                },
            )
            .await?;
        }
    }
    Ok(())
}

/// Plan and drive a ranged asynchronous whole-chunk decode directly into an owned `'static`
/// [`OwnedFixedTarget`], offloading eligible compute to Rayon.
#[cfg(feature = "async")]
#[inline(never)]
pub(crate) async fn plan_and_drive_ranged_whole_decode_owned_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: OwnedFixedTarget,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let task =
        plan_ranged_whole_decode_static(codec, shape, TaskTarget::Owned(output_target), options)?;
    let _ = driver::async_drive_offload(task, handle, options, resources).await?;
    Ok(())
}

/// Outcome of a ranged whole-chunk `retrieve_chunk_if_exists` attempt.
pub(crate) enum RangedWholeIfExists<T> {
    /// Preparation determined that the chunk does not exist in storage.
    Missing,
    /// The chunk existed and was decoded.
    Present(T),
    /// Preparation did not report existence; caller should fall back to a full `get`.
    Unknown,
}

fn plan_if_exists_from_prepared<'a>(
    prepared: Arc<dyn PreparedDecoder>,
    shape: &[NonZeroU64],
    target: TaskTarget<'a>,
    options: &CodecOptions,
) -> Result<ControlFlow<RangedWholeIfExists<()>, Task<'a>>, CodecError> {
    match prepared.exists() {
        Some(false) => Ok(ControlFlow::Break(RangedWholeIfExists::Missing)),
        None => Ok(ControlFlow::Break(RangedWholeIfExists::Unknown)),
        Some(true) => {
            let whole_subset = ArraySubset::new_with_shape(bytemuck::must_cast_slice(shape));
            let request = DecodeRequest {
                indexer: PlanIndexer::Subset(whole_subset),
                target,
            };
            Ok(ControlFlow::Continue(
                prepared.plan_decode(request, options)?,
            ))
        }
    }
}

/// Plan and drive a ranged synchronous whole-chunk `if_exists` decode.
pub(crate) fn plan_and_drive_ranged_whole_decode_if_exists_sync<
    H: SyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    options: &CodecOptions,
    resources: &Resources,
) -> Result<RangedWholeIfExists<ArrayBytes<'static>>, CodecIoError> {
    let flow = match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            match plan_if_exists_from_prepared(prepared, shape, TaskTarget::Value, options)? {
                ControlFlow::Break(early) => ControlFlow::Break(early),
                ControlFlow::Continue(task) => {
                    ControlFlow::Continue(driver::drive(task, handle, options, resources)?)
                }
            }
        }
        PrepareDecode::Plan(prepare_task) => {
            driver::drive_prepare_then(prepare_task, handle, options, resources, |val| {
                plan_if_exists_from_prepared(
                    expect_prepared_value(val)?,
                    shape,
                    TaskTarget::Value,
                    options,
                )
            })?
        }
    };
    match flow {
        ControlFlow::Break(RangedWholeIfExists::Missing) => Ok(RangedWholeIfExists::Missing),
        ControlFlow::Break(RangedWholeIfExists::Unknown | RangedWholeIfExists::Present(())) => {
            Ok(RangedWholeIfExists::Unknown)
        }
        ControlFlow::Continue(val) => Ok(RangedWholeIfExists::Present(expect_array_value(val)?)),
    }
}

/// Plan and drive a ranged synchronous whole-chunk `if_exists` decode directly into `output_target`.
pub(crate) fn plan_and_drive_ranged_whole_decode_if_exists_into_sync<
    H: SyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<RangedWholeIfExists<()>, CodecIoError> {
    let target = TaskTarget::Into(output_target.reborrow());
    let flow = match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            match plan_if_exists_from_prepared(prepared, shape, target, options)? {
                ControlFlow::Break(early) => ControlFlow::Break(early),
                ControlFlow::Continue(task) => {
                    ControlFlow::Continue(driver::drive(task, handle, options, resources)?)
                }
            }
        }
        PrepareDecode::Plan(prepare_task) => {
            driver::drive_prepare_then(prepare_task, handle, options, resources, |val| {
                plan_if_exists_from_prepared(expect_prepared_value(val)?, shape, target, options)
            })?
        }
    };
    match flow {
        ControlFlow::Break(early) => Ok(early),
        ControlFlow::Continue(_) => Ok(RangedWholeIfExists::Present(())),
    }
}

/// Plan and drive a ranged asynchronous whole-chunk `if_exists` decode, offloading eligible
/// compute to Rayon.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_ranged_whole_decode_if_exists_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    options: &CodecOptions,
    resources: &Resources,
) -> Result<RangedWholeIfExists<ArrayBytes<'static>>, CodecIoError> {
    let flow = match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            match plan_if_exists_from_prepared(prepared, shape, TaskTarget::Value, options)? {
                ControlFlow::Break(early) => ControlFlow::Break(early),
                ControlFlow::Continue(task) => ControlFlow::Continue(
                    driver::async_drive_offload(task, handle, options, resources).await?,
                ),
            }
        }
        PrepareDecode::Plan(prepare_task) => {
            driver::async_drive_prepare_then_offload(
                prepare_task,
                handle,
                options,
                resources,
                |val| {
                    plan_if_exists_from_prepared(
                        expect_prepared_value(val)?,
                        shape,
                        TaskTarget::Value,
                        options,
                    )
                },
            )
            .await?
        }
    };
    match flow {
        ControlFlow::Break(RangedWholeIfExists::Missing) => Ok(RangedWholeIfExists::Missing),
        ControlFlow::Break(RangedWholeIfExists::Unknown | RangedWholeIfExists::Present(())) => {
            Ok(RangedWholeIfExists::Unknown)
        }
        ControlFlow::Continue(val) => Ok(RangedWholeIfExists::Present(expect_array_value(val)?)),
    }
}

/// Plan and drive a ranged asynchronous whole-chunk `if_exists` decode directly into
/// `output_target`.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_ranged_whole_decode_if_exists_into_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<RangedWholeIfExists<()>, CodecIoError> {
    let target = TaskTarget::Into(output_target.reborrow());
    let flow = match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            match plan_if_exists_from_prepared(prepared, shape, target, options)? {
                ControlFlow::Break(early) => ControlFlow::Break(early),
                ControlFlow::Continue(task) => ControlFlow::Continue(
                    driver::async_drive(task, handle, options, resources).await?,
                ),
            }
        }
        PrepareDecode::Plan(prepare_task) => {
            driver::async_drive_prepare_then(prepare_task, handle, options, resources, |val| {
                plan_if_exists_from_prepared(expect_prepared_value(val)?, shape, target, options)
            })
            .await?
        }
    };
    match flow {
        ControlFlow::Break(early) => Ok(early),
        ControlFlow::Continue(_) => Ok(RangedWholeIfExists::Present(())),
    }
}

/// Plan and drive a ranged asynchronous whole-chunk `if_exists` decode directly into an owned
/// `'static` [`OwnedFixedTarget`], offloading eligible compute to Rayon.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_ranged_whole_decode_if_exists_owned_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    output_target: OwnedFixedTarget,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<RangedWholeIfExists<()>, CodecIoError> {
    let target = TaskTarget::Owned(output_target);
    let flow = match codec.prepare_decode(ByteSource::external(), shape, options)? {
        PrepareDecode::Ready(prepared) => {
            match plan_if_exists_from_prepared(prepared, shape, target, options)? {
                ControlFlow::Break(early) => ControlFlow::Break(early),
                ControlFlow::Continue(task) => ControlFlow::Continue(
                    driver::async_drive_offload(task, handle, options, resources).await?,
                ),
            }
        }
        PrepareDecode::Plan(prepare_task) => {
            driver::async_drive_prepare_then_offload(
                prepare_task,
                handle,
                options,
                resources,
                |val| {
                    plan_if_exists_from_prepared(
                        expect_prepared_value(val)?,
                        shape,
                        target,
                        options,
                    )
                },
            )
            .await?
        }
    };
    match flow {
        ControlFlow::Break(early) => Ok(early),
        ControlFlow::Continue(_) => Ok(RangedWholeIfExists::Present(())),
    }
}

/// Plan and drive a one-shot synchronous partial decode directly, without building a reusable
/// [`PreparedDecoder`] facade.
pub(crate) fn plan_and_drive_decode_sync<H: SyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'_>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecIoError> {
    let request = DecodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        target: TaskTarget::Value,
    };
    let task = codec.plan_decode(source, shape, request, options)?;
    Ok(expect_array_value(driver::drive(
        task, handle, options, resources,
    )?)?)
}

/// Plan and drive a one-shot synchronous partial decode into `output_target` directly.
#[expect(clippy::too_many_arguments)]
pub(crate) fn plan_and_drive_decode_into_sync<H: SyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'_>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let request = DecodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        target: TaskTarget::Into(output_target.reborrow()),
    };
    let task = codec.plan_decode(source, shape, request, options)?;
    let _ = driver::drive(task, handle, options, resources)?;
    Ok(())
}

/// Decoded fixed element size in bytes (including 1 byte per optional validity mask layer), or
/// `None` for variable-length data types.
#[cfg(feature = "async")]
pub(crate) fn fixed_decoded_elem_size(mut data_type: &DataType) -> Option<u64> {
    let mut mask_bytes = 0u64;
    while let Some(inner) = data_type.optional_inner() {
        mask_bytes += 1;
        data_type = inner;
    }
    data_type.as_fixed().map(|f| f.size() as u64 + mask_bytes)
}

/// Plan and drive a one-shot asynchronous partial decode directly, without building a reusable
/// [`PreparedDecoder`] facade.
///
/// Offloads eligible compute steps to Rayon when [`Resources::compute_offload_threshold`] is
/// enabled and `indexer` is an array subset.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_decode_async<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'static>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<ArrayBytes<'static>, CodecIoError> {
    if driver::offload_active(resources)
        && let Some(subset) = indexer.as_array_subset()
    {
        let eligible = match fixed_decoded_elem_size(codec.data_type()) {
            Some(elem_size) => {
                let work_bytes = if codec.as_subchunking().is_some() {
                    subset.num_elements().saturating_mul(elem_size)
                } else {
                    zarrs_codec::plan::whole_chunk_hint(codec.as_ref(), shape).compute_bytes
                };
                driver::should_offload(work_bytes, resources)
            }
            None => true,
        };
        if eligible {
            let request = DecodeRequest {
                indexer: PlanIndexer::Subset(subset.to_array_subset()),
                target: TaskTarget::Value,
            };
            let task = codec.plan_decode(source, shape, request, options)?;
            return Ok(expect_array_value(
                driver::async_drive_offload(task, handle, options, resources).await?,
            )?);
        }
    }
    let request = DecodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        target: TaskTarget::Value,
    };
    let task = codec.plan_decode(source, shape, request, options)?;
    Ok(expect_array_value(
        driver::async_drive(task, handle, options, resources).await?,
    )?)
}

/// Plan and drive a one-shot asynchronous partial decode directly into an owned `'static` fixed
/// target, offloading eligible compute steps to Rayon.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
pub(crate) async fn plan_and_drive_decode_owned_async<
    H: AsyncBytesPartialDecoderTraits + ?Sized,
>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'static>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: PlanIndexer<'static>,
    output_target: OwnedFixedTarget,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let request = DecodeRequest {
        indexer,
        target: TaskTarget::Owned(output_target),
    };
    let task = codec.plan_decode(source, shape, request, options)?;
    let _ = driver::async_drive_offload(task, handle, options, resources).await?;
    Ok(())
}

/// Plan and drive a one-shot asynchronous partial decode into `output_target` directly.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
pub(crate) async fn plan_and_drive_decode_into_async<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'_>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &dyn Indexer,
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    let request = DecodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        target: TaskTarget::Into(output_target.reborrow()),
    };
    let task = codec.plan_decode(source, shape, request, options)?;
    let _ = driver::async_drive(task, handle, options, resources).await?;
    Ok(())
}

impl<H: ?Sized> PlannedArrayPartialDecoder<H> {
    /// Construct a planned partial decoder from an already-prepared decoder.
    ///
    /// Drops `input_handle` immediately if `prepared.needs_external_io()` is `false`.
    #[must_use]
    pub fn from_prepared(
        prepared: Arc<dyn PreparedDecoder>,
        input_handle: Arc<H>,
        data_type: DataType,
    ) -> Self {
        let input_handle = if prepared.needs_external_io() {
            ExternalHandle::Present(input_handle)
        } else {
            ExternalHandle::None
        };
        Self {
            prepared,
            input_handle,
            data_type,
            io_hint: driver::SyncIoHint::default(),
        }
    }
}

impl PlannedArrayPartialDecoder<NoExternalHandle> {
    /// Prepare a planned partial decoder over in-memory encoded chunk bytes (or a known-missing
    /// chunk when `encoded` is `None`).
    ///
    /// The returned decoder performs no external I/O and implements both sync and async partial
    /// decoder traits without extra wrapper allocations.
    pub(crate) fn prepare_in_memory(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        encoded: Option<Bytes>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        match encoded {
            Some(encoded) => {
                let source = ByteSource::memory(CowBytes::Shared(encoded));
                let prepared = match codec.prepare_decode(source, shape, options)? {
                    PrepareDecode::Ready(prepared) => prepared,
                    PrepareDecode::Plan(task) => expect_prepared_value(driver::drive(
                        task,
                        &NoExternalHandle,
                        options,
                        resources,
                    )?)?,
                };
                Ok(Self {
                    prepared,
                    input_handle: ExternalHandle::None,
                    data_type,
                    io_hint: driver::SyncIoHint::default(),
                })
            }
            None => {
                let prepared = match codec.prepare_decode(ByteSource::external(), shape, options)? {
                    PrepareDecode::Ready(prepared) => prepared,
                    PrepareDecode::Plan(task) => expect_prepared_value(driver::drive(
                        task,
                        &MissingExternalHandle,
                        options,
                        resources,
                    )?)?,
                };
                let input_handle = if prepared.needs_external_io() {
                    ExternalHandle::Missing
                } else {
                    ExternalHandle::None
                };
                Ok(Self {
                    prepared,
                    input_handle,
                    data_type,
                    io_hint: driver::SyncIoHint::default(),
                })
            }
        }
    }
}

impl<H> PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    /// Prepare a synchronous planned partial decoder for `codec` over `input_handle`.
    ///
    /// # Errors
    /// Returns a [`CodecIoError`] if preparation fails.
    pub fn prepare_sync(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        let io_hint = driver::SyncIoHint::default();
        let prepared = match codec.prepare_decode(ByteSource::external(), shape, options)? {
            PrepareDecode::Ready(prepared) => prepared,
            PrepareDecode::Plan(task) => expect_prepared_value(driver::drive_plain_with_io_hint(
                task,
                &*input_handle,
                options,
                resources,
                &io_hint,
            )?)?,
        };
        let mut decoder = Self::from_prepared(prepared, input_handle, data_type);
        decoder.io_hint = io_hint;
        Ok(decoder)
    }
}

#[cfg(feature = "async")]
impl<H> PlannedArrayPartialDecoder<H>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    /// Prepare an asynchronous planned partial decoder for `codec` over `input_handle`.
    ///
    /// # Errors
    /// Returns a [`CodecIoError`] if preparation fails.
    pub async fn prepare_async(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        let prepared = match codec.prepare_decode(ByteSource::external(), shape, options)? {
            PrepareDecode::Ready(prepared) => prepared,
            PrepareDecode::Plan(task) => expect_prepared_value(
                driver::async_drive_offload_plain(task, &*input_handle, options, resources).await?,
            )?,
        };
        Ok(Self::from_prepared(prepared, input_handle, data_type))
    }
}

impl<H> SyncArrayPartialDecoderSubchunkingTraits for PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        Ok(self.prepared.local_subchunk_grids()?)
    }
}

impl<H> SyncArrayPartialDecoderTraits for PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        if let Some(exists) = self.prepared.exists() {
            Ok(exists)
        } else if let ExternalHandle::Present(handle) = &self.input_handle {
            handle.exists()
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held()
            + match &self.input_handle {
                ExternalHandle::Present(handle) => handle.size_held(),
                ExternalHandle::None | ExternalHandle::Missing => 0,
            }
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecIoError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let value = match &self.input_handle {
            ExternalHandle::Present(handle) => {
                driver::drive_with_io_hint(task, &**handle, options, resources, &self.io_hint)?
            }
            ExternalHandle::Missing => {
                driver::drive(task, &MissingExternalHandle, options, resources)?
            }
            ExternalHandle::None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(expect_array_value(value)?)
    }

    fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let _ = match &self.input_handle {
            ExternalHandle::Present(handle) => {
                driver::drive_with_io_hint(task, &**handle, options, resources, &self.io_hint)?
            }
            ExternalHandle::Missing => {
                driver::drive(task, &MissingExternalHandle, options, resources)?
            }
            ExternalHandle::None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(())
    }

    fn partial_decode_many(
        &self,
        subsets: &[ArraySubset],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<ArrayBytes<'static>>, CodecIoError> {
        match subsets {
            [] => Ok(Vec::new()),
            [subset] => Ok(vec![
                self.partial_decode(subset, options, resources)?
                    .into_owned(),
            ]),
            _ => {
                let (task, output) = plan_decode_many_task(&self.prepared, subsets, options)?;
                let _ = match &self.input_handle {
                    ExternalHandle::Present(handle) => driver::drive_with_io_hint(
                        task,
                        &**handle,
                        options,
                        resources,
                        &self.io_hint,
                    )?,
                    ExternalHandle::Missing => {
                        driver::drive(task, &MissingExternalHandle, options, resources)?
                    }
                    ExternalHandle::None => {
                        driver::drive(task, &NoExternalHandle, options, resources)?
                    }
                };
                Ok(take_decode_many_output(output)?)
            }
        }
    }

    fn supports_partial_decode(&self) -> bool {
        match &self.input_handle {
            ExternalHandle::Present(handle) => handle.supports_partial_decode(),
            ExternalHandle::None | ExternalHandle::Missing => true,
        }
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialDecoderSubchunkingTraits for PlannedArrayPartialDecoder<H>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    async fn local_subchunk_grids(
        &self,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        Ok(self.prepared.local_subchunk_grids()?)
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialDecoderTraits for PlannedArrayPartialDecoder<H>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        if let Some(exists) = self.prepared.exists() {
            Ok(exists)
        } else if let ExternalHandle::Present(handle) = &self.input_handle {
            handle.exists().await
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held()
            + match &self.input_handle {
                ExternalHandle::Present(handle) => handle.size_held(),
                ExternalHandle::None | ExternalHandle::Missing => 0,
            }
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecIoError> {
        if driver::offload_active(resources)
            && let Some(subset) = indexer.as_array_subset()
        {
            let eligible = match fixed_decoded_elem_size(&self.data_type) {
                Some(elem_size) => driver::should_offload(
                    subset.num_elements().saturating_mul(elem_size),
                    resources,
                ),
                None => true,
            };
            if eligible {
                let request = DecodeRequest {
                    indexer: PlanIndexer::Subset(subset.to_array_subset()),
                    target: TaskTarget::Value,
                };
                let task = self.prepared.clone().plan_decode(request, options)?;
                let value = match &self.input_handle {
                    ExternalHandle::Present(handle) => {
                        driver::async_drive_offload(task, &**handle, options, resources).await?
                    }
                    ExternalHandle::Missing => {
                        driver::async_drive_offload(
                            task,
                            &MissingExternalHandle,
                            options,
                            resources,
                        )
                        .await?
                    }
                    ExternalHandle::None => {
                        driver::async_drive_offload(task, &NoExternalHandle, options, resources)
                            .await?
                    }
                };
                return Ok(expect_array_value(value)?);
            }
        }
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let value = match &self.input_handle {
            ExternalHandle::Present(handle) => {
                driver::async_drive(task, &**handle, options, resources).await?
            }
            ExternalHandle::Missing => {
                driver::drive(task, &MissingExternalHandle, options, resources)?
            }
            ExternalHandle::None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(expect_array_value(value)?)
    }

    async fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let _ = match &self.input_handle {
            ExternalHandle::Present(handle) => {
                driver::async_drive(task, &**handle, options, resources).await?
            }
            ExternalHandle::Missing => {
                driver::drive(task, &MissingExternalHandle, options, resources)?
            }
            ExternalHandle::None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(())
    }

    async fn partial_decode_many(
        &self,
        subsets: &[ArraySubset],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<ArrayBytes<'static>>, CodecIoError> {
        match subsets {
            [] => Ok(Vec::new()),
            [subset] => Ok(vec![
                self.partial_decode(subset, options, resources)
                    .await?
                    .into_owned(),
            ]),
            _ => {
                let (task, output) = plan_decode_many_task(&self.prepared, subsets, options)?;
                let use_offload = driver::offload_active(resources)
                    && match fixed_decoded_elem_size(&self.data_type) {
                        Some(elem_size) => {
                            let total_elems: u64 = subsets
                                .iter()
                                .fold(0u64, |acc, s| acc.saturating_add(s.num_elements()));
                            driver::should_offload(total_elems.saturating_mul(elem_size), resources)
                        }
                        None => true,
                    };
                let _ = if use_offload {
                    match &self.input_handle {
                        ExternalHandle::Present(handle) => {
                            driver::async_drive_offload(task, &**handle, options, resources).await?
                        }
                        ExternalHandle::Missing => {
                            driver::async_drive_offload(
                                task,
                                &MissingExternalHandle,
                                options,
                                resources,
                            )
                            .await?
                        }
                        ExternalHandle::None => {
                            driver::async_drive_offload(task, &NoExternalHandle, options, resources)
                                .await?
                        }
                    }
                } else {
                    match &self.input_handle {
                        ExternalHandle::Present(handle) => {
                            driver::async_drive(task, &**handle, options, resources).await?
                        }
                        ExternalHandle::Missing => {
                            driver::drive(task, &MissingExternalHandle, options, resources)?
                        }
                        ExternalHandle::None => {
                            driver::drive(task, &NoExternalHandle, options, resources)?
                        }
                    }
                };
                Ok(take_decode_many_output(output)?)
            }
        }
    }

    fn supports_partial_decode(&self) -> bool {
        match &self.input_handle {
            ExternalHandle::Present(handle) => handle.supports_partial_decode(),
            ExternalHandle::None | ExternalHandle::Missing => true,
        }
    }
}
