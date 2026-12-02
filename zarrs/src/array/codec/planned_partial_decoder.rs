//! Planned partial array decoder facade backed by [`driver::drive`] and [`driver::async_drive`].

use std::num::NonZeroU64;
use std::sync::Arc;

use crate::array::Resources;
use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PlanIndexer, PrepareDecode, PreparedDecoder, TaskTarget, TaskValue,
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

/// Plan and drive a one-shot asynchronous partial decode directly, without building a reusable
/// [`PreparedDecoder`] facade.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_decode_async<H: AsyncBytesPartialDecoderTraits + ?Sized>(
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
    Ok(expect_array_value(
        driver::async_drive(task, handle, options, resources).await?,
    )?)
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
        let prepared = match codec.prepare_decode(ByteSource::external(), shape, options)? {
            PrepareDecode::Ready(prepared) => prepared,
            PrepareDecode::Plan(task) => {
                expect_prepared_value(driver::drive(task, &*input_handle, options, resources)?)?
            }
        };
        Ok(Self::from_prepared(prepared, input_handle, data_type))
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
                driver::async_drive(task, &*input_handle, options, resources).await?,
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
            ExternalHandle::Present(handle) => driver::drive(task, &**handle, options, resources)?,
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
            ExternalHandle::Present(handle) => driver::drive(task, &**handle, options, resources)?,
            ExternalHandle::Missing => {
                driver::drive(task, &MissingExternalHandle, options, resources)?
            }
            ExternalHandle::None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(())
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

    fn supports_partial_decode(&self) -> bool {
        match &self.input_handle {
            ExternalHandle::Present(handle) => handle.supports_partial_decode(),
            ExternalHandle::None | ExternalHandle::Missing => true,
        }
    }
}
