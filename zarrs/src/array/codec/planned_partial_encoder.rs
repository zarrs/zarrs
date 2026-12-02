//! Planned partial array encoder facades backed by [`driver::drive_write`] and
//! [`driver::async_drive_write`].

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::array::Resources;
use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PartialEncodeRequest, PartialEncodeState, PartialWriteMode,
    PlanIndexer, PrepareDecode, PreparedDecoder, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodecTraits, CodecError, CodecOptions,
};
use zarrs_data_type::DataType;
use zarrs_metadata::ChunkShape;
use zarrs_storage::StorageError;

use super::planned_partial_decoder::{NoExternalHandle, expect_array_value};
#[cfg(feature = "async")]
use super::{
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoderTraits, AsyncBytesPartialEncoderTraits,
};
use super::{
    CodecIoError, SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, SyncBytesPartialEncoderTraits, driver,
};

fn expect_prepared_value(value: TaskValue<'_>) -> Result<Arc<dyn PreparedDecoder>, CodecError> {
    if let TaskValue::Prepared(prepared) = value {
        Ok(prepared)
    } else {
        Err(CodecError::Other(format!(
            "planned prepare_decode produced unexpected task value: {value:?}"
        )))
    }
}

/// Plan and drive a one-shot synchronous partial encode without allocating a partial encoder facade.
pub(crate) fn plan_and_drive_partial_encode_sync<'a, H>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &'a dyn Indexer,
    bytes: ArrayBytes<'a>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError>
where
    H: SyncBytesPartialEncoderTraits + ?Sized,
{
    let mode = if handle.supports_partial_encode() {
        PartialWriteMode::PartialAllowed
    } else {
        PartialWriteMode::FullOnly
    };
    let request = PartialEncodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        bytes,
        state: None,
        mode,
    };
    let task = codec.plan_partial_encode(ByteSource::external(), shape, request, options)?;
    let _ = driver::drive_write(task, handle, options, resources)?;
    Ok(())
}

/// Plan and drive a one-shot asynchronous partial encode without allocating a partial encoder facade.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_partial_encode_async<'a, H>(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: &H,
    shape: &[NonZeroU64],
    indexer: &'a dyn Indexer,
    bytes: ArrayBytes<'a>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized,
{
    let mode = if handle.supports_partial_encode() {
        PartialWriteMode::PartialAllowed
    } else {
        PartialWriteMode::FullOnly
    };
    let request = PartialEncodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        bytes,
        state: None,
        mode,
    };
    let task = codec.plan_partial_encode(ByteSource::external(), shape, request, options)?;
    let _ = driver::async_drive_write(task, handle, options, resources).await?;
    Ok(())
}

/// Synchronous partial array encoder backed by [`ArrayToBytesCodecTraits::plan_partial_encode`]
/// and [`driver::drive_write`].
///
/// # Exclusive Access
///
/// This encoder may persist codec-private chunk state (such as a decoded `sharding_indexed` index
/// and stored byte length) across sequential operations on the same handle. The chunk must not be
/// modified by other means (such as `store_chunk`, `store_partial_chunk`, `erase_chunk`, or
/// another partial encoder) while this encoder is in use.
///
/// Concurrent operations through the same encoder instance are serialized internally, and any
/// failed encode or erase clears cached state so subsequent calls re-read from storage.
pub struct SyncPlannedArrayPartialEncoder<H: ?Sized> {
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: Arc<H>,
    shape: ChunkShape,
    data_type: DataType,
    state: Mutex<Option<PartialEncodeState>>,
    state_size_held: AtomicUsize,
}

impl<H: ?Sized> SyncPlannedArrayPartialEncoder<H> {
    /// Create a new synchronous planned partial encoder over `handle` for chunks of `shape`.
    #[must_use]
    pub fn new(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        handle: Arc<H>,
        shape: &[NonZeroU64],
    ) -> Self {
        let data_type = codec.data_type().clone();
        Self {
            codec,
            handle,
            shape: shape.to_vec(),
            data_type,
            state: Mutex::new(None),
            state_size_held: AtomicUsize::new(0),
        }
    }
}

impl<H> SyncArrayPartialDecoderSubchunkingTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        let state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            return Ok(prepared.local_subchunk_grids()?);
        }
        let prepared =
            match self
                .codec
                .clone()
                .prepare_decode(ByteSource::external(), &self.shape, options)?
            {
                PrepareDecode::Ready(prepared) => prepared,
                PrepareDecode::Plan(task) => {
                    expect_prepared_value(driver::drive(task, &*self.handle, options, resources)?)?
                }
            };
        Ok(prepared.local_subchunk_grids()?)
    }
}

impl<H> SyncArrayPartialDecoderTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        let state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(exists) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
            .and_then(|prepared| prepared.exists())
        {
            return Ok(exists);
        }
        self.handle.exists()
    }

    fn size_held(&self) -> usize {
        self.handle.size_held() + self.state_size_held.load(Ordering::Relaxed)
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'_>, CodecIoError> {
        let state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let value = if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            let needs_io = prepared.needs_external_io();
            let task = prepared.plan_decode(request, options)?;
            if needs_io {
                driver::drive(task, &*self.handle, options, resources)?
            } else {
                driver::drive(task, &NoExternalHandle, options, resources)?
            }
        } else {
            let task = self.codec.clone().plan_decode(
                ByteSource::external(),
                &self.shape,
                request,
                options,
            )?;
            driver::drive(task, &*self.handle, options, resources)?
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
        let state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let _ = if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            let needs_io = prepared.needs_external_io();
            let task = prepared.plan_decode(request, options)?;
            if needs_io {
                driver::drive(task, &*self.handle, options, resources)?
            } else {
                driver::drive(task, &NoExternalHandle, options, resources)?
            }
        } else {
            let task = self.codec.clone().plan_decode(
                ByteSource::external(),
                &self.shape,
                request,
                options,
            )?;
            driver::drive(task, &*self.handle, options, resources)?
        };
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        self.handle.supports_partial_decode()
    }
}

impl<H> SyncArrayPartialEncoderTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn erase(&self) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *state_guard = None;
        self.state_size_held.store(0, Ordering::Relaxed);
        Ok(self.handle.erase()?)
    }

    fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let prev_state = state_guard.take();
        self.state_size_held.store(0, Ordering::Relaxed);

        let mode = if self.handle.supports_partial_encode() {
            PartialWriteMode::PartialAllowed
        } else {
            PartialWriteMode::FullOnly
        };
        let request = PartialEncodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            bytes: bytes.clone(),
            state: prev_state,
            mode,
        };
        let task = self.codec.clone().plan_partial_encode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        let value = driver::drive_write(task, &*self.handle, options, resources)?;
        if let TaskValue::EncodeState(new_state) = value {
            self.state_size_held
                .store(new_state.size_held(), Ordering::Relaxed);
            *state_guard = Some(new_state);
        }
        Ok(())
    }

    fn supports_partial_encode(&self) -> bool {
        self.codec.supports_partial_encode() && self.handle.supports_partial_encode()
    }
}

/// Asynchronous partial array encoder backed by [`ArrayToBytesCodecTraits::plan_partial_encode`]
/// and [`driver::async_drive_write`].
///
/// # Exclusive Access
///
/// This encoder may persist codec-private chunk state (such as a decoded `sharding_indexed` index
/// and stored byte length) across sequential operations on the same handle. The chunk must not be
/// modified by other means (such as `async_store_chunk`, `async_store_partial_chunk`,
/// `async_erase_chunk`, or another partial encoder) while this encoder is in use.
///
/// Concurrent operations through the same encoder instance are serialized internally via an async
/// mutex, and any failed encode, erase, or cancelled future clears cached state so subsequent
/// calls re-read from storage.
#[cfg(feature = "async")]
pub struct AsyncPlannedArrayPartialEncoder<H: ?Sized> {
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    handle: Arc<H>,
    shape: ChunkShape,
    data_type: DataType,
    state: futures::lock::Mutex<Option<PartialEncodeState>>,
    state_size_held: AtomicUsize,
}

#[cfg(feature = "async")]
impl<H: ?Sized> AsyncPlannedArrayPartialEncoder<H> {
    /// Create a new asynchronous planned partial encoder over `handle` for chunks of `shape`.
    #[must_use]
    pub fn new(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        handle: Arc<H>,
        shape: &[NonZeroU64],
    ) -> Self {
        let data_type = codec.data_type().clone();
        Self {
            codec,
            handle,
            shape: shape.to_vec(),
            data_type,
            state: futures::lock::Mutex::new(None),
            state_size_held: AtomicUsize::new(0),
        }
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialDecoderSubchunkingTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    async fn local_subchunk_grids(
        &self,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Vec<Option<ChunkGrid>>, CodecIoError> {
        let state_guard = self.state.lock().await;
        if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            return Ok(prepared.local_subchunk_grids()?);
        }
        let prepared =
            match self
                .codec
                .clone()
                .prepare_decode(ByteSource::external(), &self.shape, options)?
            {
                PrepareDecode::Ready(prepared) => prepared,
                PrepareDecode::Plan(task) => expect_prepared_value(
                    driver::async_drive(task, &*self.handle, options, resources).await?,
                )?,
            };
        Ok(prepared.local_subchunk_grids()?)
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialDecoderTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        let state_guard = self.state.lock().await;
        if let Some(exists) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
            .and_then(|prepared| prepared.exists())
        {
            return Ok(exists);
        }
        self.handle.exists().await
    }

    fn size_held(&self) -> usize {
        self.handle.size_held() + self.state_size_held.load(Ordering::Relaxed)
    }

    async fn partial_decode<'a>(
        &'a self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<ArrayBytes<'a>, CodecIoError> {
        let state_guard = self.state.lock().await;
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let value = if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            let needs_io = prepared.needs_external_io();
            let task = prepared.plan_decode(request, options)?;
            if needs_io {
                driver::async_drive(task, &*self.handle, options, resources).await?
            } else {
                driver::drive(task, &NoExternalHandle, options, resources)?
            }
        } else {
            let task = self.codec.clone().plan_decode(
                ByteSource::external(),
                &self.shape,
                request,
                options,
            )?;
            driver::async_drive(task, &*self.handle, options, resources).await?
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
        let state_guard = self.state.lock().await;
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Into(output_target.reborrow()),
        };
        let _ = if let Some(prepared) = state_guard
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
        {
            let needs_io = prepared.needs_external_io();
            let task = prepared.plan_decode(request, options)?;
            if needs_io {
                driver::async_drive(task, &*self.handle, options, resources).await?
            } else {
                driver::drive(task, &NoExternalHandle, options, resources)?
            }
        } else {
            let task = self.codec.clone().plan_decode(
                ByteSource::external(),
                &self.shape,
                request,
                options,
            )?;
            driver::async_drive(task, &*self.handle, options, resources).await?
        };
        Ok(())
    }

    fn supports_partial_decode(&self) -> bool {
        self.handle.supports_partial_decode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialEncoderTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    async fn erase(&self) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().await;
        *state_guard = None;
        self.state_size_held.store(0, Ordering::Relaxed);
        Ok(self.handle.erase().await?)
    }

    async fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().await;
        let prev_state = state_guard.take();
        self.state_size_held.store(0, Ordering::Relaxed);

        let mode = if self.handle.supports_partial_encode() {
            PartialWriteMode::PartialAllowed
        } else {
            PartialWriteMode::FullOnly
        };
        let request = PartialEncodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            bytes: bytes.clone(),
            state: prev_state,
            mode,
        };
        let task = self.codec.clone().plan_partial_encode(
            ByteSource::external(),
            &self.shape,
            request,
            options,
        )?;
        let value = driver::async_drive_write(task, &*self.handle, options, resources).await?;
        if let TaskValue::EncodeState(new_state) = value {
            self.state_size_held
                .store(new_state.size_held(), Ordering::Relaxed);
            *state_guard = Some(new_state);
        }
        Ok(())
    }

    fn supports_partial_encode(&self) -> bool {
        self.codec.supports_partial_encode() && self.handle.supports_partial_encode()
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::array::Resources;
    use zarrs_chunk_grid::{ArraySubset, ChunkGrid};
    use zarrs_codec::plan::{
        ByteSource, DecodedDecoder, Outcome, PartialEncodeRequest, PartialEncodeState,
        PartialEncodeStateTraits, PreparedDecoder, Reads, Task, TaskValue, WriteOp,
    };
    use zarrs_codec::stream::BytePayload;
    use zarrs_codec::{
        ArrayBytes, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation, CodecError,
        CodecOptions, ComputeResources, CowBytes, RecommendedConcurrency,
    };
    use zarrs_data_type::{DataType, FillValue};
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StorageError, StoreKey, SyncWritableStorageTraits};

    use super::SyncPlannedArrayPartialEncoder;
    use crate::array::codec::{
        SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
        SyncArrayPartialEncoderTraits,
    };
    use crate::array::data_type;

    #[derive(Debug)]
    struct CachedRawState {
        bytes: Vec<u8>,
        shape: Vec<NonZeroU64>,
        data_type: DataType,
    }

    impl PartialEncodeStateTraits for CachedRawState {
        fn size_held(&self) -> usize {
            self.bytes.len()
        }

        fn prepared_decoder(&self) -> Option<Arc<dyn PreparedDecoder>> {
            let grid = ChunkGrid::new(
                crate::array::RegularChunkGrid::new(
                    vec![self.shape[0].get()],
                    vec![NonZeroU64::new(2).unwrap()],
                )
                .unwrap(),
            );
            Some(Arc::new(
                DecodedDecoder::new(
                    ArrayBytes::new_flen(self.bytes.clone()),
                    &self.shape,
                    self.data_type.clone(),
                )
                .with_local_subchunk_grids(vec![Some(grid)]),
            ))
        }
    }

    #[derive(Debug)]
    struct StatefulTestCodec {
        data_type: DataType,
        fill_value: FillValue,
        state_misses: AtomicUsize,
        fail_next: AtomicBool,
    }

    impl ArrayCodecTraits for StatefulTestCodec {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }

        fn fill_value(&self) -> Option<&FillValue> {
            Some(&self.fill_value)
        }

        fn recommended_concurrency(
            &self,
            _shape: &[NonZeroU64],
        ) -> Result<RecommendedConcurrency, CodecError> {
            Ok(RecommendedConcurrency::new_maximum(1))
        }
    }

    #[cfg_attr(feature = "async", maybe_send_sync::async_trait)]
    impl ArrayToBytesCodecTraits for StatefulTestCodec {
        fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
            self
        }

        fn encoded_representation(
            &self,
            shape: &[NonZeroU64],
        ) -> Result<BytesRepresentation, CodecError> {
            Ok(BytesRepresentation::FixedSize(
                shape.iter().map(|d| d.get()).product(),
            ))
        }

        fn encode<'a>(
            &self,
            bytes: ArrayBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            Ok(bytes.into_fixed()?)
        }

        fn decode<'a>(
            &self,
            bytes: CowBytes<'a>,
            _shape: &[NonZeroU64],
            _options: &CodecOptions,
            _resources: &ComputeResources,
        ) -> Result<ArrayBytes<'a>, CodecError> {
            Ok(ArrayBytes::Fixed(bytes))
        }

        fn supports_partial_encode(&self) -> bool {
            true
        }

        fn plan_partial_encode<'a>(
            self: Arc<Self>,
            source: ByteSource<'a>,
            shape: &[NonZeroU64],
            request: PartialEncodeRequest<'a>,
            _options: &CodecOptions,
        ) -> Result<Task<'a>, CodecError> {
            let shape_vec = shape.to_vec();
            let len = usize::try_from(shape[0].get()).unwrap();
            let update_bytes = request.bytes.into_fixed()?.into_vec();
            let subset = request.indexer.as_indexer().as_array_subset().unwrap();
            let start = usize::try_from(subset.start()[0]).unwrap();
            let codec = Arc::clone(&self);
            let finish = move |mut buf: Vec<u8>| -> Result<Outcome<'a>, CodecError> {
                if codec.fail_next.swap(false, Ordering::Relaxed) {
                    return Err(CodecError::Other("injected encode error".to_string()));
                }
                buf[start..start + update_bytes.len()].copy_from_slice(&update_bytes);
                let state = PartialEncodeState::new(CachedRawState {
                    bytes: buf.clone(),
                    shape: shape_vec,
                    data_type: codec.data_type.clone(),
                });
                Ok(Outcome::write(
                    [WriteOp::Set(BytePayload::from(buf))],
                    TaskValue::EncodeState(state),
                ))
            };
            if let Some(prev) = request.state {
                let cached = prev.downcast::<CachedRawState>().expect("state type");
                Ok(Task::ready(finish(cached.bytes)?))
            } else {
                self.state_misses.fetch_add(1, Ordering::Relaxed);
                Ok(Task::read(
                    source,
                    [ByteRange::FromStart(0, None)],
                    move |reads, _| {
                        let buf = match reads {
                            Reads::Missing => vec![0u8; len],
                            Reads::Present { mut slices, .. } => slices.pop().unwrap().into_vec(),
                        };
                        finish(buf)
                    },
                ))
            }
        }
    }

    #[test]
    fn sync_encoder_reuses_state_and_invalidates_on_error_and_erase() {
        let store = Arc::new(
            zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter::new(
                Arc::new(MemoryStore::new()),
            ),
        );
        let key = StoreKey::new("stateful").unwrap();
        let handle = Arc::new((store.clone(), key.clone()));
        let codec = Arc::new(StatefulTestCodec {
            data_type: data_type::uint8(),
            fill_value: FillValue::from(0u8),
            state_misses: AtomicUsize::new(0),
            fail_next: AtomicBool::new(false),
        });
        let shape = [NonZeroU64::new(4).unwrap()];
        let encoder = SyncPlannedArrayPartialEncoder::new(codec.clone(), handle, &shape);
        let options = CodecOptions::default();
        let resources = Resources::default();

        assert_eq!(encoder.size_held(), 0);
        assert!(!encoder.exists().unwrap());
        assert!(encoder.supports_partial_encode());

        // First partial encode misses state, reads storage, populates state.
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..2]),
                &ArrayBytes::new_flen(vec![10u8, 20]),
                &options,
                &resources,
            )
            .unwrap();
        assert_eq!(codec.state_misses.load(Ordering::Relaxed), 1);
        assert_eq!(encoder.size_held(), 4);
        assert!(encoder.exists().unwrap());

        // Second partial encode reuses cached state without reading storage.
        store.reset();
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[2..4]),
                &ArrayBytes::new_flen(vec![30u8, 40]),
                &options,
                &resources,
            )
            .unwrap();
        assert_eq!(codec.state_misses.load(Ordering::Relaxed), 1);
        assert_eq!(store.reads(), 0);

        // partial_decode, exists, and local_subchunk_grids reuse cached state with 0 storage reads.
        store.reset();
        let decoded = encoder
            .partial_decode(&ArraySubset::new_with_ranges(&[1..3]), &options, &resources)
            .unwrap();
        assert_eq!(decoded.into_fixed().unwrap().as_ref(), &[20, 30]);
        assert!(encoder.exists().unwrap());
        let grids = encoder.local_subchunk_grids(&options, &resources).unwrap();
        assert_eq!(grids.len(), 1);
        assert!(grids[0].is_some());
        assert_eq!(store.reads(), 0);
        assert_eq!(store.size_queries(), 0);

        // Failed partial encode invalidates cached state so the next encode re-reads storage.
        codec.fail_next.store(true, Ordering::Relaxed);
        assert!(
            encoder
                .partial_encode(
                    &ArraySubset::new_with_ranges(&[0..1]),
                    &ArrayBytes::new_flen(vec![99u8]),
                    &options,
                    &resources,
                )
                .is_err()
        );
        assert_eq!(encoder.size_held(), 0);

        // Next encode must re-read from storage (`state_misses` increments to 2).
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..1]),
                &ArrayBytes::new_flen(vec![11u8]),
                &options,
                &resources,
            )
            .unwrap();
        assert_eq!(codec.state_misses.load(Ordering::Relaxed), 2);
        assert_eq!(encoder.size_held(), 4);

        // Erase clears cached state.
        encoder.erase().unwrap();
        assert_eq!(encoder.size_held(), 0);
        assert!(!encoder.exists().unwrap());

        // Ensure storage matches expected final absent state.
        store.set(&key, CowBytes::from(vec![1, 2, 3, 4])).unwrap();
        assert!(encoder.exists().unwrap());
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_encoder_clears_state_on_future_cancellation() {
        use crate::array::codec::{
            AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits,
            AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoderTraits,
        };
        use std::future::Future;
        use std::pin::Pin;
        use std::task::{Context, Poll};
        use zarrs_storage::OffsetBytesIterator;
        use zarrs_storage::byte_range::ByteRangeIterator;

        use super::AsyncPlannedArrayPartialEncoder;

        /// Handle that returns `Poll::Pending` forever on `encode` when `stall` is set,
        /// simulating cancellation of an in-flight async write.
        struct StallingHandle {
            inner: Arc<(Arc<MemoryStore>, StoreKey)>,
            stall: AtomicBool,
        }

        struct PendingOnce;
        impl Future for PendingOnce {
            type Output = ();
            fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
                Poll::Pending
            }
        }

        #[maybe_send_sync::async_trait]
        impl AsyncBytesPartialDecoderTraits for StallingHandle {
            async fn exists(&self) -> Result<bool, StorageError> {
                self.inner.exists().await
            }

            async fn size(&self) -> Result<Option<u64>, StorageError> {
                self.inner.size().await
            }

            fn size_held(&self) -> usize {
                self.inner.size_held()
            }

            async fn partial_decode_many<'a>(
                &'a self,
                decoded_regions: ByteRangeIterator<'a>,
                options: &CodecOptions,
                resources: &Resources,
            ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
                self.inner
                    .partial_decode_many(decoded_regions, options, resources)
                    .await
            }

            fn supports_partial_decode(&self) -> bool {
                self.inner.supports_partial_decode()
            }
        }

        #[maybe_send_sync::async_trait]
        impl AsyncBytesPartialEncoderTraits for StallingHandle {
            async fn erase(&self) -> Result<(), StorageError> {
                self.inner.erase().await
            }

            async fn encode(
                &self,
                bytes: CowBytes<'_>,
                options: &CodecOptions,
                resources: &Resources,
            ) -> Result<(), StorageError> {
                if self.stall.load(Ordering::Relaxed) {
                    PendingOnce.await;
                }
                self.inner.encode(bytes, options, resources).await
            }

            async fn partial_encode_many<'a>(
                &'a self,
                offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
                options: &CodecOptions,
                resources: &Resources,
            ) -> Result<(), StorageError> {
                self.inner
                    .partial_encode_many(offset_values, options, resources)
                    .await
            }

            fn supports_partial_encode(&self) -> bool {
                self.inner.supports_partial_encode()
            }
        }

        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("cancel-test").unwrap();
        let handle = Arc::new(StallingHandle {
            inner: Arc::new((store, key)),
            stall: AtomicBool::new(false),
        });
        let codec = Arc::new(StatefulTestCodec {
            data_type: data_type::uint8(),
            fill_value: FillValue::from(0u8),
            state_misses: AtomicUsize::new(0),
            fail_next: AtomicBool::new(false),
        });
        let shape = [NonZeroU64::new(4).unwrap()];
        let encoder = AsyncPlannedArrayPartialEncoder::new(codec.clone(), handle.clone(), &shape);
        let options = CodecOptions::default();
        let resources = Resources::default();

        // Populate state with one successful write.
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..2]),
                &ArrayBytes::new_flen(vec![1u8, 2]),
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert_eq!(codec.state_misses.load(Ordering::Relaxed), 1);
        assert_eq!(encoder.size_held(), 4);

        // Start a second write that stalls at the storage write, then drop (cancel) its future.
        handle.stall.store(true, Ordering::Relaxed);
        {
            let subset = ArraySubset::new_with_ranges(&[2..4]);
            let data = ArrayBytes::new_flen(vec![3u8, 4]);
            let mut fut = encoder.partial_encode(&subset, &data, &options, &resources);
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        }

        // State must have been cleared and mutex released.
        assert_eq!(encoder.size_held(), 0);
        handle.stall.store(false, Ordering::Relaxed);
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[2..4]),
                &ArrayBytes::new_flen(vec![3u8, 4]),
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert_eq!(codec.state_misses.load(Ordering::Relaxed), 2);
        let decoded = encoder
            .partial_decode(&ArraySubset::new_with_ranges(&[0..4]), &options, &resources)
            .await
            .unwrap();
        assert_eq!(decoded.into_fixed().unwrap().as_ref(), &[1, 2, 3, 4]);
    }
}
