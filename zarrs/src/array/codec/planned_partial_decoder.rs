//! Planned partial array decoder facade backed by [`driver::drive`] and [`driver::async_drive`].

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::Indexer;
use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayPartialDecoderNoSubchunkingTraits, ArrayToBytesCodecTraits,
    CodecError, CodecOptions, Resources, SyncArrayPartialDecoderTraits,
    SyncBytesPartialDecoderTraits,
};
#[cfg(feature = "async")]
use zarrs_codec::{AsyncArrayPartialDecoderTraits, AsyncBytesPartialDecoderTraits};
use zarrs_data_type::DataType;
use zarrs_metadata::ChunkShape;
use zarrs_storage::StorageError;

use super::driver;

/// A partial array decoder that plans reads through [`ArrayToBytesCodecTraits::plan_decode`]
/// and executes them via the sans-I/O drivers.
pub(crate) struct PlannedArrayPartialDecoder<H: ?Sized> {
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    input_handle: Arc<H>,
    shape: ChunkShape,
    data_type: DataType,
}

impl<H: ?Sized> PlannedArrayPartialDecoder<H> {
    /// Create a planned partial decoder over `codec` and `input_handle` for chunks of `shape`.
    pub(crate) fn new(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        input_handle: Arc<H>,
        shape: &[NonZeroU64],
    ) -> Self {
        let data_type = codec.data_type().clone();
        Self {
            codec,
            input_handle,
            shape: shape.to_vec(),
            data_type,
        }
    }
}

impl<H: ?Sized> ArrayPartialDecoderNoSubchunkingTraits for PlannedArrayPartialDecoder<H> {}

fn expect_array_value(value: TaskValue<'_>) -> Result<ArrayBytes<'static>, CodecError> {
    if let TaskValue::Array(bytes) = value {
        Ok(bytes.into_owned())
    } else {
        Err(CodecError::Other(format!(
            "planned decode produced unexpected task value: {value:?}"
        )))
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
        self.input_handle.exists()
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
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
        let task = self.codec.clone().plan_decode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        expect_array_value(driver::drive(
            task,
            &*self.input_handle,
            options,
            resources,
        )?)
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
        let task = self.codec.clone().plan_decode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        let _ = driver::drive(task, &*self.input_handle, options, resources)?;
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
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
        self.input_handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.input_handle.size_held()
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
        let task = self.codec.clone().plan_decode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        expect_array_value(
            driver::async_drive(task, &*self.input_handle, options, resources).await?,
        )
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
        let task = self.codec.clone().plan_decode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        let _ = driver::async_drive(task, &*self.input_handle, options, resources).await?;
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }
}
