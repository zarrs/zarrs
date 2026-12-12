//! Planned partial array decoder facade backed by [`driver::drive`] and [`driver::async_drive`].

use std::num::NonZeroU64;
use std::sync::Arc;

use crate::array::Resources;
use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PlanIndexer, PrepareDecode, PreparedDecoder, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodec, ArrayToBytesCodecTraits, CodecChainBound,
    CodecError, CodecOptions, CowBytes,
};
use zarrs_data_type::DataType;
use zarrs_storage::byte_range::ByteRangeIterator;
use zarrs_storage::{Bytes, StorageError};

#[cfg(feature = "async")]
use super::array_partial_async::async_partial_decode_into_by_value;
use super::array_partial_sync::partial_decode_into_by_value;
#[cfg(feature = "async")]
use super::{
    AsyncArrayPartialDecoderDirectDecodeTraits, AsyncArrayPartialDecoderSubchunkingTraits,
    AsyncArrayPartialDecoderTraits, AsyncBytesPartialDecoderTraits,
};
use super::{
    CodecIoError, SyncArrayPartialDecoderDirectDecodeTraits,
    SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncBytesPartialDecoderTraits, driver,
};

/// Placeholder handle used when a [`PreparedDecoder`] or in-memory task requires no external I/O.
pub(crate) struct NoExternalHandle;

fn no_external_io_err() -> StorageError {
    StorageError::Other("prepared decoder attempted external I/O after declaring none".to_string())
}

impl SyncBytesPartialDecoderTraits for NoExternalHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Err(no_external_io_err())
    }

    fn size(&self) -> Result<Option<u64>, StorageError> {
        Err(no_external_io_err())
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
        Err(no_external_io_err())
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for NoExternalHandle {
    async fn exists(&self) -> Result<bool, StorageError> {
        Err(no_external_io_err())
    }

    async fn size(&self) -> Result<Option<u64>, StorageError> {
        Err(no_external_io_err())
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
        Err(no_external_io_err())
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// A partial array decoder backed by a reusable [`PreparedDecoder`] and driven via [`driver::drive`] and [`driver::async_drive`].
pub struct PlannedArrayPartialDecoder<H: ?Sized> {
    prepared: Arc<dyn PreparedDecoder>,
    /// The handle for external I/O or existence fallback, or [`None`] if `prepared` needs neither.
    input_handle: Option<Arc<H>>,
    /// Known existence for in-memory decoders created by [`Self::prepare_in_memory`].
    in_memory_exists: Option<bool>,
    data_type: DataType,
    /// Whether `prepared` was prepared by a codec implementing [`ArrayToBytesCodecDirectDecodeTraits`](zarrs_codec::ArrayToBytesCodecDirectDecodeTraits), so it initialises targets.
    trusted: bool,
}

/// Drive `prepare` against `handle` to a prepared decoder.
pub(crate) fn drive_prepare<H: SyncBytesPartialDecoderTraits + ?Sized>(
    prepare: PrepareDecode,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Arc<dyn PreparedDecoder>, CodecIoError> {
    match prepare {
        PrepareDecode::Ready(prepared) => Ok(prepared),
        PrepareDecode::Plan(task) => driver::drive_prepare_task(task, handle, options, resources),
    }
}

/// Drive `prepare` against `handle` to a prepared decoder.
#[cfg(feature = "async")]
pub(crate) async fn async_drive_prepare<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    prepare: PrepareDecode,
    handle: &H,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Arc<dyn PreparedDecoder>, CodecIoError> {
    match prepare {
        PrepareDecode::Ready(prepared) => Ok(prepared),
        PrepareDecode::Plan(task) => driver::expect_prepared_value(
            driver::async_drive(task, handle, options, resources).await?,
        ),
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

/// Plan and drive a one-shot synchronous partial decode directly, without building a reusable
/// [`PreparedDecoder`] facade.
pub(crate) fn plan_and_drive_decode_sync<H: SyncBytesPartialDecoderTraits + ?Sized>(
    codec: ArrayToBytesCodec,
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
///
/// `codec` is a [`CodecChainBound`], which implements [`ArrayToBytesCodecDirectDecodeTraits`](zarrs_codec::ArrayToBytesCodecDirectDecodeTraits), so a successful decode initialises `output_target`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn plan_and_drive_decode_into_sync<H: SyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<CodecChainBound>,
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

/// Plan and drive a one-shot asynchronous partial decode directly, without building a reusable
/// [`PreparedDecoder`] facade.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_decode_async<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    codec: ArrayToBytesCodec,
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
    Ok(expect_array_value(
        driver::async_drive(task, handle, options, resources).await?,
    )?)
}

/// Plan and drive a one-shot asynchronous partial decode into `output_target` directly.
///
/// `codec` is a [`CodecChainBound`], which implements [`ArrayToBytesCodecDirectDecodeTraits`](zarrs_codec::ArrayToBytesCodecDirectDecodeTraits), so a successful decode initialises `output_target`.
#[cfg(feature = "async")]
#[expect(clippy::too_many_arguments)]
pub(crate) async fn plan_and_drive_decode_into_async<H: AsyncBytesPartialDecoderTraits + ?Sized>(
    codec: Arc<CodecChainBound>,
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
    /// Drops `input_handle` immediately if `prepared.needs_external_io()` is `false` and `prepared.exists()` is [`Some`].
    /// Partial decodes into a target decode values with `prepared` and copy them into the target, since `prepared` is not known to initialise targets.
    #[must_use]
    pub fn from_prepared(
        prepared: Arc<dyn PreparedDecoder>,
        input_handle: Arc<H>,
        data_type: DataType,
    ) -> Self {
        Self::new(prepared, input_handle, data_type, false)
    }

    fn new(
        prepared: Arc<dyn PreparedDecoder>,
        input_handle: Arc<H>,
        data_type: DataType,
        trusted: bool,
    ) -> Self {
        let input_handle =
            (prepared.needs_external_io() || prepared.exists().is_none()).then_some(input_handle);
        Self {
            prepared,
            input_handle,
            in_memory_exists: None,
            data_type,
            trusted,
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
        codec: ArrayToBytesCodec,
        encoded: Option<Bytes>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        let (codec, trusted) = match codec.try_into_direct_decoder() {
            Ok(decoder) => (decoder as ArrayToBytesCodec, true),
            Err(codec) => (codec, false),
        };
        let in_memory_exists = Some(encoded.is_some());
        let source = encoded.map_or_else(ByteSource::missing, |encoded| {
            ByteSource::memory(CowBytes::Shared(encoded))
        });
        let prepared = drive_prepare(
            codec.prepare_decode(source, shape, options)?,
            &NoExternalHandle,
            options,
            resources,
        )?;
        Ok(Self {
            prepared,
            input_handle: None,
            in_memory_exists,
            data_type,
            trusted,
        })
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
        codec: ArrayToBytesCodec,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        let (codec, trusted) = match codec.try_into_direct_decoder() {
            Ok(decoder) => (decoder as ArrayToBytesCodec, true),
            Err(codec) => (codec, false),
        };
        let prepared = drive_prepare(
            codec.prepare_decode(ByteSource::external(), shape, options)?,
            &*input_handle,
            options,
            resources,
        )?;
        Ok(Self::new(prepared, input_handle, data_type, trusted))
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
        codec: ArrayToBytesCodec,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecIoError> {
        let data_type = codec.data_type().clone();
        let (codec, trusted) = match codec.try_into_direct_decoder() {
            Ok(decoder) => (decoder as ArrayToBytesCodec, true),
            Err(codec) => (codec, false),
        };
        let prepared = async_drive_prepare(
            codec.prepare_decode(ByteSource::external(), shape, options)?,
            &*input_handle,
            options,
            resources,
        )
        .await?;
        Ok(Self::new(prepared, input_handle, data_type, trusted))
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
        } else if let Some(exists) = self.in_memory_exists {
            Ok(exists)
        } else if let Some(handle) = &self.input_handle {
            handle.exists()
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held()
            + self
                .input_handle
                .as_ref()
                .map_or(0, |handle| handle.size_held())
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecIoError> {
        let value = self.drive_decode_sync(
            DecodeRequest {
                indexer: PlanIndexer::Borrowed(indexer),
                target: TaskTarget::Value,
            },
            options,
            resources,
        )?;
        Ok(expect_array_value(value)?)
    }

    fn as_direct_decoder(&self) -> Option<&dyn SyncArrayPartialDecoderDirectDecodeTraits> {
        if self.trusted { Some(self) } else { None }
    }

    fn supports_partial_decode(&self) -> bool {
        !self.prepared.needs_external_io()
            || self
                .input_handle
                .as_ref()
                .is_none_or(|handle| handle.supports_partial_decode())
    }
}

impl<H> PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    fn drive_decode_sync<'a>(
        &self,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<TaskValue<'a>, CodecIoError> {
        let task = self.prepared.clone().plan_decode(request, options)?;
        if !self.prepared.needs_external_io() {
            driver::drive_in_memory(task, options, resources)
        } else if let Some(handle) = &self.input_handle {
            driver::drive(task, &**handle, options, resources)
        } else {
            driver::drive_in_memory(task, options, resources)
        }
    }
}

// SAFETY: the decoder is trusted only if prepared by a codec implementing `ArrayToBytesCodecDirectDecodeTraits`, whose prepared decoders initialise a `TaskTarget::Into` target before a task completes with `Ok`, and the task is driven to completion by `driver::drive`.
unsafe impl<H> SyncArrayPartialDecoderDirectDecodeTraits for PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    fn partial_decode_into_direct(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if !self.trusted {
            return partial_decode_into_by_value(self, indexer, output_target, options, resources);
        }
        let _ = self.drive_decode_sync(
            DecodeRequest {
                indexer: PlanIndexer::Borrowed(indexer),
                target: TaskTarget::Into(output_target.reborrow()),
            },
            options,
            resources,
        )?;
        Ok(())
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
        } else if let Some(exists) = self.in_memory_exists {
            Ok(exists)
        } else if let Some(handle) = &self.input_handle {
            handle.exists().await
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held()
            + self
                .input_handle
                .as_ref()
                .map_or(0, |handle| handle.size_held())
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecIoError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let value = if !self.prepared.needs_external_io() {
            driver::drive_in_memory(task, options, resources)?
        } else if let Some(handle) = &self.input_handle {
            driver::async_drive(task, &**handle, options, resources).await?
        } else {
            driver::drive_in_memory(task, options, resources)?
        };
        Ok(expect_array_value(value)?)
    }

    fn as_direct_decoder(&self) -> Option<&dyn AsyncArrayPartialDecoderDirectDecodeTraits> {
        if self.trusted { Some(self) } else { None }
    }

    fn supports_partial_decode(&self) -> bool {
        !self.prepared.needs_external_io()
            || self
                .input_handle
                .as_ref()
                .is_none_or(|handle| handle.supports_partial_decode())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
// SAFETY: the decoder is trusted only if prepared by a codec implementing `ArrayToBytesCodecDirectDecodeTraits`, whose prepared decoders initialise a `TaskTarget::Into` target before a task completes with `Ok`, and the task is driven to completion by `driver::drive` or `driver::async_drive`.
unsafe impl<H> AsyncArrayPartialDecoderDirectDecodeTraits for PlannedArrayPartialDecoder<H>
where
    H: AsyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    async fn partial_decode_into_direct(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if !self.trusted {
            return async_partial_decode_into_by_value(
                self,
                indexer,
                output_target,
                options,
                resources,
            )
            .await;
        }
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let _ = if !self.prepared.needs_external_io() {
            driver::drive_in_memory(task, options, resources)?
        } else if let Some(handle) = &self.input_handle {
            driver::async_drive(task, &**handle, options, resources).await?
        } else {
            driver::drive_in_memory(task, options, resources)?
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::codec::BytesCodec;
    use crate::array::data_type;
    use zarrs_codec::{CodecSpecificOptions, UnboundArrayToBytesCodecTraits};
    use zarrs_data_type::FillValue;

    #[derive(Debug)]
    struct UnknownExistsPrepared;

    impl PreparedDecoder for UnknownExistsPrepared {
        fn plan_decode<'a>(
            self: Arc<Self>,
            _request: DecodeRequest<'a>,
            _options: &CodecOptions,
        ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
            Ok(zarrs_codec::plan::Task::value(TaskValue::Array(
                ArrayBytes::new_flen(vec![0u8; 4]),
            )))
        }

        fn exists(&self) -> Option<bool> {
            None
        }

        fn size_held(&self) -> usize {
            0
        }

        fn needs_external_io(&self) -> bool {
            false
        }
    }

    #[test]
    fn exists_falls_back_to_handle_and_in_memory_state() {
        let present_handle = Arc::new(std::sync::Mutex::new(Some(vec![1u8, 2, 3, 4])));
        let decoder = PlannedArrayPartialDecoder::from_prepared(
            Arc::new(UnknownExistsPrepared),
            present_handle,
            data_type::uint8(),
        );
        assert!(decoder.exists().unwrap());

        let missing_handle = Arc::new(std::sync::Mutex::new(None::<Vec<u8>>));
        let decoder = PlannedArrayPartialDecoder::from_prepared(
            Arc::new(UnknownExistsPrepared),
            missing_handle,
            data_type::uint8(),
        );
        assert!(!decoder.exists().unwrap());

        let codec = BytesCodec::default()
            .with_context(
                data_type::uint8(),
                Some(FillValue::from(0u8)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let shape = [NonZeroU64::new(4).unwrap()];
        let present = PlannedArrayPartialDecoder::prepare_in_memory(
            codec.clone(),
            Some(Bytes::from_static(&[1, 2, 3, 4])),
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert!(SyncArrayPartialDecoderTraits::exists(&present).unwrap());

        let missing = PlannedArrayPartialDecoder::prepare_in_memory(
            codec,
            None,
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert!(!SyncArrayPartialDecoderTraits::exists(&missing).unwrap());
    }
}
