//! Planned partial array encoder facades backed by [`driver::drive_write`] and
//! [`driver::async_drive_write`].

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::array::Resources;
use zarrs_chunk_grid::{ChunkGrid, Indexer};
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PartialEncodeRequest, PartialEncodeState, PartialWriteMode,
    PlanIndexer, PrepareDecode, PreparedDecoder, Task, TaskTarget, TaskValue,
};
use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, ArrayToBytesCodec, CodecError, CodecOptions, ValidateChecksums,
};
use zarrs_data_type::DataType;
use zarrs_metadata::ChunkShape;
use zarrs_storage::StorageError;

#[cfg(feature = "async")]
use super::array_partial_async::async_partial_decode_into_by_value;
use super::array_partial_sync::partial_decode_into_by_value;
#[cfg(feature = "async")]
use super::planned_partial_decoder::async_drive_prepare;
use super::planned_partial_decoder::{drive_prepare, expect_array_value, split_trusted};
#[cfg(feature = "async")]
use super::{
    AsyncArrayPartialDecoderDirectDecodeTraits, AsyncArrayPartialDecoderSubchunkingTraits,
    AsyncArrayPartialDecoderTraits, AsyncArrayPartialEncoderTraits, AsyncBytesPartialEncoderTraits,
};
use super::{
    CodecIoError, SyncArrayPartialDecoderDirectDecodeTraits,
    SyncArrayPartialDecoderSubchunkingTraits, SyncArrayPartialDecoderTraits,
    SyncArrayPartialEncoderTraits, SyncBytesPartialEncoderTraits, driver,
};

/// The write mode for a handle that does or does not support partial encoding.
fn write_mode(supports_partial_encode: bool) -> PartialWriteMode {
    if supports_partial_encode {
        PartialWriteMode::PartialAllowed
    } else {
        PartialWriteMode::FullOnly
    }
}

/// Plan and drive a one-shot synchronous partial encode without allocating a partial encoder facade.
pub(crate) fn plan_and_drive_partial_encode_sync<'a, H>(
    codec: ArrayToBytesCodec,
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
    let mode = write_mode(handle.supports_partial_encode());
    let request = PartialEncodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        bytes,
        state: None,
        mode,
    };
    let task = codec.plan_partial_encode(ByteSource::external(), shape, request, options)?;
    let _ = driver::drive_write(task, handle, resources)?;
    Ok(())
}

/// Plan and drive a one-shot asynchronous partial encode without allocating a partial encoder facade.
#[cfg(feature = "async")]
pub(crate) async fn plan_and_drive_partial_encode_async<'a, H>(
    codec: ArrayToBytesCodec,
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
    let mode = write_mode(handle.supports_partial_encode());
    let request = PartialEncodeRequest {
        indexer: PlanIndexer::Borrowed(indexer),
        bytes,
        state: None,
        mode,
    };
    let task = codec.plan_partial_encode(ByteSource::external(), shape, request, options)?;
    let _ = driver::async_drive_write(task, handle, resources).await?;
    Ok(())
}

/// Synchronous partial array encoder backed by [`ArrayToBytesCodecTraits::plan_partial_encode`](zarrs_codec::ArrayToBytesCodecTraits::plan_partial_encode)
/// and [`driver::drive_write`].
///
/// # Exclusive Access
///
/// This encoder may persist codec-private chunk state (such as a decoded `sharding_indexed` index
/// and stored byte length) across sequential operations on the same handle.
/// The chunk must not be modified by other means (such as `store_chunk`, `store_partial_chunk`,
/// `erase_chunk`, or another partial encoder) while this encoder is in use.
///
/// Concurrent operations through the same encoder instance are serialized internally, and any
/// failed encode or erase clears cached state so subsequent calls re-read from storage.
pub struct SyncPlannedArrayPartialEncoder<H: ?Sized> {
    codec: ArrayToBytesCodec,
    trusted: bool,
    handle: Arc<H>,
    shape: ChunkShape,
    state: Mutex<ChunkState>,
    state_size_held: AtomicUsize,
}

impl<H: ?Sized> SyncPlannedArrayPartialEncoder<H> {
    /// Create a new synchronous planned partial encoder over `handle` for chunks of `shape`.
    #[must_use]
    pub fn new(codec: ArrayToBytesCodec, handle: Arc<H>, shape: &[NonZeroU64]) -> Self {
        let (codec, trusted) = split_trusted(codec);
        Self {
            trusted,
            codec,
            handle,
            shape: shape.to_vec(),
            state: Mutex::default(),
            state_size_held: AtomicUsize::new(0),
        }
    }

    /// Retain `prepared` for later reads.
    fn retain_prepared(
        &self,
        state: &mut ChunkState,
        prepared: Arc<dyn PreparedDecoder>,
        options: &CodecOptions,
    ) {
        state.prepared = Some((options.validate_checksums(), prepared));
        self.state_size_held
            .store(state.size_held(), Ordering::Relaxed);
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
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prepared) = state.prepared_decoder(options) {
            return Ok(prepared.local_subchunk_grids()?);
        }
        let prepared = drive_prepare(
            self.codec
                .clone()
                .prepare_decode(ByteSource::external(), &self.shape, options)?,
            &*self.handle,
            resources,
        )?;
        let grids = prepared.local_subchunk_grids()?;
        self.retain_prepared(&mut state, prepared, options);
        Ok(grids)
    }
}

/// Chunk state retained by a partial encoder between operations.
#[derive(Default)]
struct ChunkState {
    /// The state returned by the last partial encode.
    encode: Option<PartialEncodeState>,
    /// The decoder prepared by a read since the last partial encode or erase, and the checksum validation it was prepared with.
    prepared: Option<(ValidateChecksums, Arc<dyn PreparedDecoder>)>,
}

impl ChunkState {
    /// Return the decoder reusing the retained state, if any is usable with `options`.
    ///
    /// A decoder prepared by a read with other checksum validation is not reused, as it may hold an unvalidated index.
    fn prepared_decoder(&self, options: &CodecOptions) -> Option<Arc<dyn PreparedDecoder>> {
        self.encode
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
            .or_else(|| {
                let (validate_checksums, prepared) = self.prepared.as_ref()?;
                (*validate_checksums == options.validate_checksums()).then(|| Arc::clone(prepared))
            })
    }

    /// Return whether the chunk exists, if known from the retained state.
    fn exists(&self) -> Option<bool> {
        self.encode
            .as_ref()
            .and_then(PartialEncodeState::prepared_decoder)
            .or_else(|| {
                self.prepared
                    .as_ref()
                    .map(|(_, prepared)| Arc::clone(prepared))
            })?
            .exists()
    }

    /// Return the number of bytes retained.
    fn size_held(&self) -> usize {
        let encode = self
            .encode
            .as_ref()
            .map_or(0, PartialEncodeState::size_held);
        let prepared = self
            .prepared
            .as_ref()
            .map_or(0, |(_, prepared)| prepared.size_held());
        encode.saturating_add(prepared)
    }

    /// Return the preparation to retain before decoding `request`, or [`None`] if a decoder is already retained or preparing one would not save reads.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `request` is invalid or planning fails.
    fn plan_prepare(
        &self,
        codec: &ArrayToBytesCodec,
        shape: &[NonZeroU64],
        request: &DecodeRequest<'_>,
        options: &CodecOptions,
    ) -> Result<Option<PrepareDecode>, CodecError> {
        // A whole chunk is decoded with a single read without preparation.
        if !codec.supports_partial_decode()
            || request.indexer.is_whole(shape)
            || self.prepared_decoder(options).is_some()
            || request.validate(shape)? == 0
        {
            return Ok(None);
        }
        Ok(Some(codec.clone().prepare_decode(
            ByteSource::external(),
            shape,
            options,
        )?))
    }

    /// Plan a partial decode using the retained state if available, returning the planned task and whether it requires external storage I/O.
    fn plan_decode<'a>(
        &self,
        codec: &ArrayToBytesCodec,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<(Task<'a>, bool), CodecError> {
        if let Some(prepared) = self.prepared_decoder(options) {
            let needs_io = prepared.needs_external_io();
            let task = prepared.plan_decode(request, options)?;
            Ok((task, needs_io))
        } else {
            let task =
                codec
                    .clone()
                    .plan_decode(ByteSource::external(), shape, request, options)?;
            Ok((task, true))
        }
    }
}

impl<H> SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn drive_decode<'a>(
        &self,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<TaskValue<'a>, CodecIoError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prepare) = state.plan_prepare(&self.codec, &self.shape, &request, options)? {
            let prepared = drive_prepare(prepare, &*self.handle, resources)?;
            self.retain_prepared(&mut state, prepared, options);
        }
        let (task, needs_io) = state.plan_decode(&self.codec, &self.shape, request, options)?;
        if needs_io {
            driver::drive(task, &*self.handle, resources)
        } else {
            driver::drive_in_memory(task, resources)
        }
    }
}

impl<H> SyncArrayPartialDecoderTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        self.codec.data_type()
    }

    fn exists(&self) -> Result<bool, StorageError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(exists) = state.exists() {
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
        let value = self.drive_decode(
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
        self.trusted.then_some(self as _)
    }

    fn supports_partial_decode(&self) -> bool {
        self.codec.supports_partial_decode() && self.handle.supports_partial_decode()
    }
}

// SAFETY: the encoder is trusted only if its codec implements `ArrayToBytesCodecDirectDecodeTraits`, whose planned decodes and prepared decoders (including those of partial encode states) initialise a `TaskTarget::Into` target before a task completes with `Ok`, and the task is driven to completion by `driver::drive`.
unsafe impl<H> SyncArrayPartialDecoderDirectDecodeTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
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
        let _ = self.drive_decode(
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

impl<H> SyncArrayPartialEncoderTraits for SyncPlannedArrayPartialEncoder<H>
where
    H: SyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let prev_state = std::mem::take(&mut *state_guard).encode;
        self.state_size_held.store(0, Ordering::Relaxed);

        let mode = write_mode(self.handle.supports_partial_encode());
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
        let value = driver::drive_write(task, &*self.handle, resources)?;
        if let TaskValue::EncodeState(new_state) = value {
            self.state_size_held
                .store(new_state.size_held(), Ordering::Relaxed);
            state_guard.encode = Some(new_state);
        }
        Ok(())
    }

    fn erase(&self) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *state_guard = ChunkState::default();
        self.state_size_held.store(0, Ordering::Relaxed);
        Ok(self.handle.erase()?)
    }

    fn supports_partial_encode(&self) -> bool {
        self.codec.supports_partial_encode() && self.handle.supports_partial_encode()
    }
}

/// Asynchronous partial array encoder backed by [`ArrayToBytesCodecTraits::plan_partial_encode`](zarrs_codec::ArrayToBytesCodecTraits::plan_partial_encode)
/// and [`driver::async_drive_write`].
///
/// # Exclusive Access
///
/// This encoder may persist codec-private chunk state (such as a decoded `sharding_indexed` index
/// and stored byte length) across sequential operations on the same handle.
/// The chunk must not be modified by other means (such as `async_store_chunk`,
/// `async_store_partial_chunk`, `async_erase_chunk`, or another partial encoder) while this
/// encoder is in use.
///
/// Concurrent operations through the same encoder instance are serialized internally via an async
/// mutex, and any failed encode, erase, or cancelled future clears cached state so subsequent
/// calls re-read from storage.
#[cfg(feature = "async")]
pub struct AsyncPlannedArrayPartialEncoder<H: ?Sized> {
    codec: ArrayToBytesCodec,
    trusted: bool,
    handle: Arc<H>,
    shape: ChunkShape,
    state: futures::lock::Mutex<ChunkState>,
    state_size_held: AtomicUsize,
}

#[cfg(feature = "async")]
impl<H: ?Sized> AsyncPlannedArrayPartialEncoder<H> {
    /// Create a new asynchronous planned partial encoder over `handle` for chunks of `shape`.
    #[must_use]
    pub fn new(codec: ArrayToBytesCodec, handle: Arc<H>, shape: &[NonZeroU64]) -> Self {
        let (codec, trusted) = split_trusted(codec);
        Self {
            trusted,
            codec,
            handle,
            shape: shape.to_vec(),
            state: futures::lock::Mutex::default(),
            state_size_held: AtomicUsize::new(0),
        }
    }

    /// Retain `prepared` for later reads.
    fn retain_prepared(
        &self,
        state: &mut ChunkState,
        prepared: Arc<dyn PreparedDecoder>,
        options: &CodecOptions,
    ) {
        state.prepared = Some((options.validate_checksums(), prepared));
        self.state_size_held
            .store(state.size_held(), Ordering::Relaxed);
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
        let mut state = self.state.lock().await;
        if let Some(prepared) = state.prepared_decoder(options) {
            return Ok(prepared.local_subchunk_grids()?);
        }
        let prepared = async_drive_prepare(
            self.codec
                .clone()
                .prepare_decode(ByteSource::external(), &self.shape, options)?,
            &*self.handle,
            resources,
        )
        .await?;
        let grids = prepared.local_subchunk_grids()?;
        self.retain_prepared(&mut state, prepared, options);
        Ok(grids)
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialDecoderTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    fn data_type(&self) -> &DataType {
        self.codec.data_type()
    }

    async fn exists(&self) -> Result<bool, StorageError> {
        let state = self.state.lock().await;
        if let Some(exists) = state.exists() {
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
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(indexer),
            target: TaskTarget::Value,
        };
        let mut state = self.state.lock().await;
        if let Some(prepare) = state.plan_prepare(&self.codec, &self.shape, &request, options)? {
            let prepared = async_drive_prepare(prepare, &*self.handle, resources).await?;
            self.retain_prepared(&mut state, prepared, options);
        }
        let (task, needs_io) = state.plan_decode(&self.codec, &self.shape, request, options)?;
        let value = if needs_io {
            driver::async_drive(task, &*self.handle, resources).await?
        } else {
            driver::drive_in_memory(task, resources)?
        };
        Ok(expect_array_value(value)?)
    }

    fn as_direct_decoder(&self) -> Option<&dyn AsyncArrayPartialDecoderDirectDecodeTraits> {
        self.trusted.then_some(self as _)
    }

    fn supports_partial_decode(&self) -> bool {
        self.codec.supports_partial_decode() && self.handle.supports_partial_decode()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
// SAFETY: the encoder is trusted only if its codec implements `ArrayToBytesCodecDirectDecodeTraits`, whose planned decodes and prepared decoders (including those of partial encode states) initialise a `TaskTarget::Into` target before a task completes with `Ok`, and the task is driven to completion by `driver::drive` or `driver::async_drive`.
unsafe impl<H> AsyncArrayPartialDecoderDirectDecodeTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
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
        let mut state = self.state.lock().await;
        if let Some(prepare) = state.plan_prepare(&self.codec, &self.shape, &request, options)? {
            let prepared = async_drive_prepare(prepare, &*self.handle, resources).await?;
            self.retain_prepared(&mut state, prepared, options);
        }
        let (task, needs_io) = state.plan_decode(&self.codec, &self.shape, request, options)?;
        let _ = if needs_io {
            driver::async_drive(task, &*self.handle, resources).await?
        } else {
            driver::drive_in_memory(task, resources)?
        };
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<H> AsyncArrayPartialEncoderTraits for AsyncPlannedArrayPartialEncoder<H>
where
    H: AsyncBytesPartialEncoderTraits + ?Sized + 'static,
{
    async fn partial_encode(
        &self,
        indexer: &dyn Indexer,
        bytes: &ArrayBytes<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().await;
        let prev_state = std::mem::take(&mut *state_guard).encode;
        self.state_size_held.store(0, Ordering::Relaxed);

        let mode = write_mode(self.handle.supports_partial_encode());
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
        let value = driver::async_drive_write(task, &*self.handle, resources).await?;
        if let TaskValue::EncodeState(new_state) = value {
            self.state_size_held
                .store(new_state.size_held(), Ordering::Relaxed);
            state_guard.encode = Some(new_state);
        }
        Ok(())
    }

    async fn erase(&self) -> Result<(), CodecIoError> {
        let mut state_guard = self.state.lock().await;
        *state_guard = ChunkState::default();
        self.state_size_held.store(0, Ordering::Relaxed);
        Ok(self.handle.erase().await?)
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
            let grid: ChunkGrid = Arc::new(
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

        fn as_direct_decoder(
            &self,
        ) -> Option<&dyn zarrs_codec::ArrayToBytesCodecDirectDecodeTraits> {
            static BYTES: std::sync::LazyLock<zarrs_codec::ArrayToBytesCodec> =
                std::sync::LazyLock::new(|| {
                    use zarrs_codec::UnboundArrayToBytesCodecTraits as _;
                    crate::array::codec::BytesCodec::new(None)
                        .with_context(
                            data_type::uint8(),
                            Some(FillValue::from(0u8)),
                            &Default::default(),
                        )
                        .unwrap()
                });
            BYTES.as_direct_decoder()
        }

        fn plan_decode<'a>(
            self: Arc<Self>,
            source: ByteSource<'a>,
            shape: &[NonZeroU64],
            request: zarrs_codec::plan::DecodeRequest<'a>,
            options: &CodecOptions,
        ) -> Result<Task<'a>, CodecError> {
            if request.target.as_target().is_some() {
                return Ok(Task::done());
            }
            zarrs_codec::plan::plan_decode_whole(self, source, shape, request, options)
        }

        fn prepare_decode(
            self: Arc<Self>,
            source: ByteSource<'static>,
            shape: &[NonZeroU64],
            _: &CodecOptions,
        ) -> Result<zarrs_codec::plan::PrepareDecode, CodecError> {
            Ok(zarrs_codec::plan::PrepareDecode::Ready(Arc::new(
                zarrs_codec::plan::SourceDecoder::new(self, source, shape),
            )))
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

        fn supports_partial_encode(&self) -> bool {
            true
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
        assert!(
            crate::array::codec::SyncArrayPartialDecoderTraits::as_direct_decoder(&encoder)
                .is_none()
        );
        let decoder = crate::array::codec::PlannedArrayPartialDecoder::prepare_sync(
            codec.clone(),
            Arc::new(vec![0u8; 4]),
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap();
        assert!(
            crate::array::codec::SyncArrayPartialDecoderTraits::as_direct_decoder(&decoder)
                .is_none()
        );
        let options = CodecOptions::default();
        let resources = Resources::default();
        for facade in [
            &decoder as &dyn crate::array::SyncArrayPartialDecoderTraits,
            &encoder,
        ] {
            let mut output = [0xa5; 2];
            // SAFETY: this is the only view of the entire output.
            let view = unsafe {
                zarrs_codec::ArrayBytesFixedDisjointView::new(
                    unsafe_cell_slice::UnsafeCellSlice::new(&mut output),
                    1,
                    &[2],
                    ArraySubset::new_with_shape([2]),
                )
            }
            .unwrap();
            crate::array::SyncArrayPartialDecoderDecodeIntoExt::partial_decode_into(
                facade,
                &ArraySubset::new_with_ranges(&[1..3]),
                &mut view.into(),
                &options,
                &resources,
            )
            .unwrap();
            assert_eq!(output, [0; 2]);
        }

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
                decoded_regions: ByteRangeIterator<'_>,
            ) -> Result<Option<zarrs_storage::PartialValues<Vec<CowBytes<'a>>>>, StorageError>
            {
                self.inner.partial_decode_many(decoded_regions).await
            }

            fn supports_partial_decode(&self) -> bool {
                self.inner.supports_partial_decode()
            }
        }

        #[maybe_send_sync::async_trait]
        impl AsyncBytesPartialEncoderTraits for StallingHandle {
            async fn encode(&self, bytes: CowBytes<'_>) -> Result<(), StorageError> {
                if self.stall.load(Ordering::Relaxed) {
                    PendingOnce.await;
                }
                self.inner.encode(bytes).await
            }

            async fn partial_encode_many<'a>(
                &'a self,
                offset_values: OffsetBytesIterator<'a, CowBytes<'_>>,
            ) -> Result<(), StorageError> {
                self.inner.partial_encode_many(offset_values).await
            }

            async fn erase(&self) -> Result<(), StorageError> {
                self.inner.erase().await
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
        assert!(
            crate::array::codec::AsyncArrayPartialDecoderTraits::as_direct_decoder(&encoder)
                .is_none()
        );
        let decoder = crate::array::codec::PlannedArrayPartialDecoder::prepare_async(
            codec.clone(),
            Arc::new(vec![0u8; 4]),
            &shape,
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await
        .unwrap();
        assert!(
            crate::array::codec::AsyncArrayPartialDecoderTraits::as_direct_decoder(&decoder)
                .is_none()
        );
        let options = CodecOptions::default();
        let resources = Resources::default();
        for facade in [
            &decoder as &dyn crate::array::AsyncArrayPartialDecoderTraits,
            &encoder,
        ] {
            let mut output = [0xa5; 2];
            // SAFETY: this is the only view of the entire output.
            let view = unsafe {
                zarrs_codec::ArrayBytesFixedDisjointView::new(
                    unsafe_cell_slice::UnsafeCellSlice::new(&mut output),
                    1,
                    &[2],
                    ArraySubset::new_with_shape([2]),
                )
            }
            .unwrap();
            crate::array::AsyncArrayPartialDecoderDecodeIntoExt::partial_decode_into(
                facade,
                &ArraySubset::new_with_ranges(&[1..3]),
                &mut view.into(),
                &options,
                &resources,
            )
            .await
            .unwrap();
            assert_eq!(output, [0; 2]);
        }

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
