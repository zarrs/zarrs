//! Planned partial array decoder facade backed by [`driver::drive`] and [`driver::async_drive`].

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PlanIndexer, PrepareDecode, PreparedDecoder, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes,
    Resources, SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncBytesPartialDecoderTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncBytesPartialDecoderTraits,
};
use zarrs_data_type::DataType;
use zarrs_storage::StorageError;
use zarrs_storage::byte_range::ByteRangeIterator;

use super::driver;

/// Placeholder handle used when a [`PreparedDecoder`] requires no external I/O.
struct NoExternalHandle;

impl SyncBytesPartialDecoderTraits for NoExternalHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        _decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        Err(CodecError::Other(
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

    fn size_held(&self) -> usize {
        0
    }

    async fn partial_decode_many<'a>(
        &'a self,
        _decoded_regions: ByteRangeIterator<'a>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        Err(CodecError::Other(
            "prepared decoder attempted external I/O after declaring none".to_string(),
        ))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// A partial array decoder backed by a reusable [`PreparedDecoder`] and driven via the sans-I/O drivers.
pub(crate) struct PlannedArrayPartialDecoder<H: ?Sized> {
    prepared: Arc<dyn PreparedDecoder>,
    input_handle: Option<Arc<H>>,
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

fn expect_array_value(value: TaskValue<'_>) -> Result<ArrayBytes<'static>, CodecError> {
    if let TaskValue::Array(bytes) = value {
        Ok(bytes.into_owned())
    } else {
        Err(CodecError::Other(format!(
            "planned decode produced unexpected task value: {value:?}"
        )))
    }
}

impl<H: ?Sized> PlannedArrayPartialDecoder<H> {
    /// Construct a planned partial decoder from an already-prepared decoder.
    ///
    /// Drops `input_handle` immediately if `prepared.needs_external_io()` is `false`.
    pub(crate) fn from_prepared(
        prepared: Arc<dyn PreparedDecoder>,
        input_handle: Arc<H>,
        data_type: DataType,
    ) -> Self {
        let input_handle = prepared.needs_external_io().then_some(input_handle);
        Self {
            prepared,
            input_handle,
            data_type,
        }
    }
}

impl<H> PlannedArrayPartialDecoder<H>
where
    H: SyncBytesPartialDecoderTraits + ?Sized + 'static,
{
    /// Prepare a synchronous planned partial decoder for `codec` over `input_handle`.
    pub(crate) fn prepare_sync(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecError> {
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
    pub(crate) async fn prepare_async(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Self, CodecError> {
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
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        self.prepared.local_subchunk_grids()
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
        } else if let Some(handle) = &self.input_handle {
            handle.exists()
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held() + self.input_handle.as_ref().map_or(0, |h| h.size_held())
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let value = match &self.input_handle {
            Some(handle) => driver::drive(task, &**handle, options, resources)?,
            None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        expect_array_value(value)
    }

    fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let _ = match &self.input_handle {
            Some(handle) => driver::drive(task, &**handle, options, resources)?,
            None => driver::drive(task, &NoExternalHandle, options, resources)?,
        };
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        match &self.input_handle {
            Some(handle) => handle.supports_partial_decode(),
            None => true,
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
    ) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        self.prepared.local_subchunk_grids()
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
        } else if let Some(handle) = &self.input_handle {
            handle.exists().await
        } else {
            Ok(false)
        }
    }

    fn size_held(&self) -> usize {
        self.prepared.size_held() + self.input_handle.as_ref().map_or(0, |h| h.size_held())
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let value = match &self.input_handle {
            Some(handle) => driver::async_drive(task, &**handle, options, resources).await?,
            None => driver::async_drive(task, &NoExternalHandle, options, resources).await?,
        };
        expect_array_value(value)
    }

    async fn partial_decode_into(
        &self,
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecError> {
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let task = self.prepared.clone().plan_decode(request, options)?;
        let _ = match &self.input_handle {
            Some(handle) => driver::async_drive(task, &**handle, options, resources).await?,
            None => driver::async_drive(task, &NoExternalHandle, options, resources).await?,
        };
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        match &self.input_handle {
            Some(handle) => handle.supports_partial_decode(),
            None => true,
        }
    }
}
