//! Incremental streaming chunk writers.

use std::fmt;

use crate::array::Resources;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_codec::stream::{
    BytePayload, IncrementalEncoder, PatchSupport, StreamCapabilities, StreamEnd,
};
use zarrs_codec::{
    ArrayBytes, ArrayToBytesCodecTraits, CodecError, CodecOptions, CowBytes, EncodedSubchunk,
    RecommendedConcurrency,
};
use zarrs_metadata::ChunkShape;
#[cfg(feature = "async")]
use zarrs_storage::{
    AsyncMultipartWriter, AsyncWritableStorage, AsyncWritableStorageTraits, MaybeSend,
};
use zarrs_storage::{
    MultipartPatch, StorageError, StoreKey, SyncMultipartWriter, SyncWritableStorage,
    SyncWritableStorageTraits, WriteHints, WritePayload,
};

use super::array_ops::into_c_order_array_bytes;
use super::concurrency::split_compute_resources;
use super::{
    Array, ArrayError, ArrayIndices, ChunkShapeTraits, DataType, ElementOrder, IntoArrayBytes,
};
use crate::IntoConcurrentLimitIterator;

static ZERO_PAD: [u8; 64] = [0u8; 64];

pub(super) fn zero_padding(pad_len: usize) -> CowBytes<'static> {
    if pad_len <= ZERO_PAD.len() {
        CowBytes::from(&ZERO_PAD[..pad_len])
    } else {
        CowBytes::from(vec![0u8; pad_len])
    }
}

pub(super) fn alignment_padding(offset: u64, align: u64) -> u64 {
    if align <= 1 {
        return 0;
    }
    let rem = offset % align;
    if rem == 0 { 0 } else { align - rem }
}

pub(super) const fn multipart_patch_to_codec(patch: MultipartPatch) -> PatchSupport {
    match patch {
        MultipartPatch::Unsupported => PatchSupport::Unsupported,
        MultipartPatch::Prefix(max_prefix) => PatchSupport::Prefix(max_prefix),
        MultipartPatch::Anywhere => PatchSupport::Anywhere,
    }
}

fn byte_payload_to_write_payload<'a>(payload: BytePayload<'a>) -> WritePayload<'a> {
    match payload {
        BytePayload::Single(bytes) => WritePayload::Single(bytes),
        BytePayload::Vectored(parts) => WritePayload::Vectored(parts),
    }
}

pub(super) fn push_byte_payload(parts: &mut Vec<CowBytes<'static>>, payload: BytePayload<'static>) {
    match payload {
        BytePayload::Single(bytes) => {
            if !bytes.is_empty() {
                parts.push(bytes);
            }
        }
        BytePayload::Vectored(mut vec_parts) => {
            parts.extend(vec_parts.drain(..).filter(|p| !p.is_empty()));
        }
    }
}

pub(super) fn parts_to_write_payload(mut parts: Vec<CowBytes<'static>>) -> WritePayload<'static> {
    match parts.len() {
        0 => WritePayload::default(),
        1 => WritePayload::Single(parts.pop().unwrap_or_default()),
        _ => WritePayload::Vectored(parts),
    }
}

/// Assemble buffered parts, optional unopened prefix, optional suffix, and patches into a
/// [`WritePayload`].
pub(super) fn assemble_buffered_finish(
    unopened_prefix: Option<BytePayload<'static>>,
    mut parts: Vec<CowBytes<'static>>,
    mut end: StreamEnd<'static>,
) -> Result<WritePayload<'static>, CodecError> {
    if parts.is_empty()
        && let Some(prefix) = unopened_prefix
    {
        push_byte_payload(&mut parts, prefix);
    }
    if let Some(suffix) = end.suffix.take() {
        push_byte_payload(&mut parts, suffix);
    }
    if end.patches.is_empty() {
        return Ok(parts_to_write_payload(parts));
    }

    // Fast path: single patch replacing the entire first part at offset 0 (e.g. a leading shard
    // index replacing its reserved zero prefix) avoids copying any subchunk payload bytes.
    if end.patches.len() == 1
        && let Some((offset, patch)) = end.patches.first()
        && *offset == 0
        && let Some(first_part) = parts.first()
        && patch.len() == first_part.len()
    {
        if let Some((_, patch)) = end.patches.pop() {
            parts[0] = patch;
        }
        return Ok(parts_to_write_payload(parts));
    }

    let mut total_len = 0usize;
    for part in &parts {
        total_len = total_len
            .checked_add(part.len())
            .ok_or_else(|| CodecError::Other("chunk byte length overflow".to_string()))?;
    }
    let mut buf = Vec::with_capacity(total_len);
    for part in parts {
        buf.extend_from_slice(&part);
    }
    for (offset, patch) in end.patches {
        let start = usize::try_from(offset)
            .map_err(|_| CodecError::Other("chunk patch offset out of bounds".to_string()))?;
        let end_idx = start
            .checked_add(patch.len())
            .ok_or_else(|| CodecError::Other("chunk patch range overflow".to_string()))?;
        if end_idx > buf.len() {
            return Err(CodecError::Other(format!(
                "chunk patch range {start}..{end_idx} exceeds written length {}",
                buf.len()
            )));
        }
        buf[start..end_idx].copy_from_slice(&patch);
    }
    Ok(WritePayload::from(buf))
}

struct PlannedWrite {
    prefix: Option<BytePayload<'static>>,
    pad_len: usize,
    payload: BytePayload<'static>,
    new_offset: u64,
}

struct ChunkWriterCore {
    encoder: Box<dyn IncrementalEncoder>,
    data_type: DataType,
    element_order: ElementOrder,
    offset: u64,
}

impl ChunkWriterCore {
    fn create<TStorage: ?Sized>(
        array: &Array<TStorage>,
        chunk_shape: &ChunkShape,
        write_hints: WriteHints,
    ) -> Result<(Self, bool), ArrayError> {
        let codecs = array.codecs_bound();
        let options: &CodecOptions = array.codec_options();
        let (encoder, use_multipart) = if write_hints.multipart.supported {
            let patch = multipart_patch_to_codec(write_hints.multipart.patch);
            if let Some(encoder) = codecs.clone().create_incremental_encoder(
                chunk_shape,
                StreamCapabilities::default().with_patch(patch),
                options,
            )? {
                (encoder, true)
            } else if patch != PatchSupport::Anywhere
                && let Some(encoder) = codecs.clone().create_incremental_encoder(
                    chunk_shape,
                    StreamCapabilities::default().with_patch(PatchSupport::Anywhere),
                    options,
                )?
            {
                (encoder, false)
            } else {
                return Err(ArrayError::UnsupportedMethod(
                    "array codecs do not support incremental chunk writing".to_string(),
                ));
            }
        } else if let Some(encoder) = codecs.clone().create_incremental_encoder(
            chunk_shape,
            StreamCapabilities::default().with_patch(PatchSupport::Anywhere),
            options,
        )? {
            (encoder, false)
        } else {
            return Err(ArrayError::UnsupportedMethod(
                "array codecs do not support incremental chunk writing".to_string(),
            ));
        };

        Ok((
            Self {
                encoder,
                data_type: array.data_type().clone(),
                element_order: array.element_order(),
                offset: 0,
            },
            use_multipart,
        ))
    }

    fn prepare_subchunk<'a, T: IntoArrayBytes<'a>>(
        &self,
        subchunk_indices: &[u64],
        subchunk_data: T,
    ) -> Result<ArrayBytes<'a>, ArrayError> {
        let subchunk_shape = self.encoder.subchunk_shape(subchunk_indices)?;
        let subchunk_shape_u64 = bytemuck::must_cast_slice(&subchunk_shape);
        into_c_order_array_bytes(
            subchunk_data,
            &self.data_type,
            subchunk_shape_u64,
            subchunk_shape.num_elements_u64(),
            self.element_order,
        )
    }

    fn encode_subchunk<'a, T: IntoArrayBytes<'a>>(
        &self,
        subchunk_indices: &[u64],
        subchunk_data: T,
        resources: &Resources,
    ) -> Result<Option<BytePayload<'static>>, ArrayError> {
        let bytes = self.prepare_subchunk(subchunk_indices, subchunk_data)?;
        Ok(self
            .encoder
            .encode_subchunk(subchunk_indices, bytes, resources.compute())?)
    }

    fn prepare_subchunks<'a, I, T>(
        &self,
        subchunks: impl IntoIterator<Item = (I, T)>,
    ) -> Result<Vec<(ArrayIndices, ArrayBytes<'a>)>, ArrayError>
    where
        I: AsRef<[u64]>,
        T: IntoArrayBytes<'a>,
    {
        let iter = subchunks.into_iter();
        let (lower, _) = iter.size_hint();
        let mut prepared = Vec::with_capacity(lower);
        for (indices, data) in iter {
            let indices_slice = indices.as_ref();
            let bytes = self.prepare_subchunk(indices_slice, data)?;
            prepared.push((ArrayIndices::from(indices_slice), bytes));
        }
        Ok(prepared)
    }

    fn encode_batch<'a>(
        &self,
        prepared: Vec<(ArrayIndices, ArrayBytes<'a>)>,
        resources: &Resources,
    ) -> Result<Vec<(ArrayIndices, Option<BytePayload<'static>>)>, ArrayError> {
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        if prepared.len() == 1 {
            let mut iter = prepared.into_iter();
            if let Some((indices, bytes)) = iter.next() {
                let payload = self
                    .encoder
                    .encode_subchunk(&indices, bytes, resources.compute())?;
                return Ok(vec![(indices, payload)]);
            }
            return Ok(Vec::new());
        }

        let inner_concurrency = self.encoder.recommended_subchunk_concurrency()?;
        let (outer_limit, inner_compute) = split_compute_resources(
            resources.compute(),
            &RecommendedConcurrency::new_maximum(prepared.len()),
            &inner_concurrency,
        );

        let encoder = &*self.encoder;
        let encoded = if outer_limit <= 1 {
            prepared
                .into_iter()
                .map(|(indices, bytes)| {
                    let payload = encoder.encode_subchunk(&indices, bytes, &inner_compute)?;
                    Ok::<_, CodecError>((indices, payload))
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            prepared
                .concurrent_limit(outer_limit)
                .map(|(indices, bytes)| {
                    let payload = encoder.encode_subchunk(&indices, bytes, &inner_compute)?;
                    Ok::<_, CodecError>((indices, payload))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(encoded)
    }

    /// Record a subchunk in the encoder and compute the exact bytes to write.
    ///
    /// Recording happens before any storage I/O so duplicate or out-of-bounds subchunks never
    /// open a lazy multipart upload or write corrupt bytes.
    fn record_and_plan_write(
        &mut self,
        subchunk_indices: &[u64],
        payload: Option<BytePayload<'static>>,
        unopened: bool,
    ) -> Result<Option<PlannedWrite>, ArrayError> {
        let Some(payload) = payload else {
            self.encoder.record_subchunk(subchunk_indices, None)?;
            return Ok(None);
        };

        let prefix = if unopened {
            self.encoder.prefix()
        } else {
            None
        };
        let base_offset = if unopened {
            prefix.as_ref().map_or(0, |p| p.len() as u64)
        } else {
            self.offset
        };
        let align = self.encoder.part_alignment().max(1);
        let pad = alignment_padding(base_offset, align);
        let pad_len = usize::try_from(pad).map_err(|_| {
            CodecError::Other("alignment padding exceeds platform addressable memory".to_string())
        })?;
        let subchunk_offset = base_offset
            .checked_add(pad)
            .ok_or_else(|| CodecError::Other("chunk byte offset overflow".to_string()))?;
        let byte_len = payload.len() as u64;
        let new_offset = subchunk_offset
            .checked_add(byte_len)
            .ok_or_else(|| CodecError::Other("chunk byte offset overflow".to_string()))?;

        self.encoder
            .record_subchunk(subchunk_indices, Some((subchunk_offset, byte_len)))?;

        Ok(Some(PlannedWrite {
            prefix,
            pad_len,
            payload,
            new_offset,
        }))
    }
}

enum SyncChunkWriterSink {
    Unopened { use_multipart: bool },
    Buffered(Vec<CowBytes<'static>>),
    Multipart(Box<dyn SyncMultipartWriter>),
    Failed,
}

impl SyncChunkWriterSink {
    const fn state_name(&self) -> &'static str {
        match self {
            Self::Unopened {
                use_multipart: true,
            } => "Unopened(multipart)",
            Self::Unopened {
                use_multipart: false,
            } => "Unopened(buffered)",
            Self::Buffered(_) => "Buffered",
            Self::Multipart(_) => "Multipart",
            Self::Failed => "Failed",
        }
    }
}

/// A `'static` synchronous incremental chunk writer.
///
/// Writes level-0 subchunks of a single chunk incrementally without read-modify-write, streaming
/// encoded subchunks directly into a multipart upload when supported by the store and codec, or
/// falling back transparently to in-memory buffering committed with
/// [`SyncWritableStorageTraits::set_payload`] otherwise.
///
/// Created via [`Array::chunk_writer`].
///
/// # Exclusive Access
/// The caller must ensure exclusive access to the target chunk while the writer is open.
/// Concurrent writes to the same chunk key can corrupt or overwrite each other's output.
///
/// # Atomicity and Cleanup
/// Written subchunks remain invisible to readers until [`finish`](Self::finish) succeeds.
/// Calling [`abort`](Self::abort) or dropping the writer before [`finish`](Self::finish) leaves
/// any previously stored chunk intact and cleans up staged multipart state on a best-effort basis.
pub struct SyncChunkWriter {
    core: ChunkWriterCore,
    storage: SyncWritableStorage,
    key: StoreKey,
    sink: SyncChunkWriterSink,
}

impl fmt::Debug for SyncChunkWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SyncChunkWriter")
            .field("key", &self.key)
            .field("data_type", &self.core.data_type)
            .field("element_order", &self.core.element_order)
            .field("offset", &self.core.offset)
            .field("sink", &self.sink.state_name())
            .finish_non_exhaustive()
    }
}

impl SyncChunkWriter {
    fn write_planned_to_multipart(
        writer: &mut Box<dyn SyncMultipartWriter>,
        plan: PlannedWrite,
    ) -> Result<(), zarrs_storage::StorageError> {
        if let Some(prefix) = plan.prefix {
            writer.write_payload(byte_payload_to_write_payload(prefix))?;
        }
        if plan.pad_len > 0 {
            writer.write(zero_padding(plan.pad_len))?;
        }
        writer.write_payload(byte_payload_to_write_payload(plan.payload))
    }

    fn write_planned_to_buffer(parts: &mut Vec<CowBytes<'static>>, plan: PlannedWrite) {
        if let Some(prefix) = plan.prefix {
            push_byte_payload(parts, prefix);
        }
        if plan.pad_len > 0 {
            parts.push(zero_padding(plan.pad_len));
        }
        push_byte_payload(parts, plan.payload);
    }

    fn append_encoded(
        &mut self,
        subchunk_indices: &[u64],
        payload: Option<BytePayload<'static>>,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, SyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let unopened = matches!(self.sink, SyncChunkWriterSink::Unopened { .. });
        let Some(plan) = self
            .core
            .record_and_plan_write(subchunk_indices, payload, unopened)?
        else {
            return Ok(());
        };

        let new_offset = plan.new_offset;
        match std::mem::replace(&mut self.sink, SyncChunkWriterSink::Failed) {
            SyncChunkWriterSink::Unopened {
                use_multipart: true,
            } => match self.storage.set_multipart(&self.key) {
                Ok(mut writer) => {
                    if let Err(err) = Self::write_planned_to_multipart(&mut writer, plan) {
                        let _ = writer.abort();
                        return Err(err.into());
                    }
                    self.sink = SyncChunkWriterSink::Multipart(writer);
                }
                // The write hints advertised multipart writes that the storage does not implement
                // (e.g. an adapter forwarding `write_hints` only); the buffered sink accepts any
                // encoder output.
                Err(StorageError::Unsupported(_)) => {
                    let mut parts = Vec::new();
                    Self::write_planned_to_buffer(&mut parts, plan);
                    self.sink = SyncChunkWriterSink::Buffered(parts);
                }
                Err(err) => return Err(err.into()),
            },
            SyncChunkWriterSink::Unopened {
                use_multipart: false,
            } => {
                let mut parts = Vec::new();
                Self::write_planned_to_buffer(&mut parts, plan);
                self.sink = SyncChunkWriterSink::Buffered(parts);
            }
            SyncChunkWriterSink::Buffered(mut parts) => {
                Self::write_planned_to_buffer(&mut parts, plan);
                self.sink = SyncChunkWriterSink::Buffered(parts);
            }
            SyncChunkWriterSink::Multipart(mut writer) => {
                if let Err(err) = Self::write_planned_to_multipart(&mut writer, plan) {
                    let _ = writer.abort();
                    return Err(err.into());
                }
                self.sink = SyncChunkWriterSink::Multipart(writer);
            }
            SyncChunkWriterSink::Failed => {
                return Err(ArrayError::Other(
                    "chunk writer failed after a previous I/O error".to_string(),
                ));
            }
        }
        self.core.offset = new_offset;
        Ok(())
    }

    /// Encode and append one level-0 subchunk at `subchunk_indices`.
    ///
    /// Subchunks composed entirely of the fill value are omitted without opening a multipart
    /// upload.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `subchunk_indices` is invalid or already written,
    /// `subchunk_data` has an incompatible shape or length, encoding fails, or storage I/O fails.
    pub fn write_subchunk<'a, T: IntoArrayBytes<'a>>(
        &mut self,
        subchunk_indices: &[u64],
        subchunk_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, SyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let encoded = self
            .core
            .encode_subchunk(subchunk_indices, subchunk_data, resources)?;
        self.append_encoded(subchunk_indices, encoded)
    }

    /// Append a pre-encoded level-0 subchunk at `subchunk_indices` without re-encoding.
    ///
    /// The encoded payload is validated via [`IncrementalEncoder::validate_encoded_subchunk`]
    /// before any storage I/O (checking index bounds, duplicate writes, encoded shape, and
    /// fixed/bounded encoded size). The caller must ensure that `encoded` was produced with a
    /// compatible subchunk codec (for example, via
    /// [`SyncArrayReadOps::retrieve_encoded_subchunk`](crate::array::SyncArrayReadOps::retrieve_encoded_subchunk)
    /// or [`ArrayToBytesCodecSubchunkingTraits::encode_subchunk`](zarrs_codec::ArrayToBytesCodecSubchunkingTraits::encode_subchunk)).
    ///
    /// # Errors
    /// Returns [`ArrayError::CodecError`] with [`CodecError::UnsupportedEncodedSubchunk`] if the
    /// codec does not support pre-encoded subchunk passthrough, or an [`ArrayError`] if
    /// `subchunk_indices` is invalid or already written, `encoded` fails validation, or storage
    /// I/O fails.
    pub fn write_encoded_subchunk(
        &mut self,
        subchunk_indices: &[u64],
        encoded: &EncodedSubchunk,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, SyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        self.core
            .encoder
            .validate_encoded_subchunk(subchunk_indices, encoded)?;
        self.append_encoded(
            subchunk_indices,
            Some(BytePayload::Single(CowBytes::Shared(
                encoded.bytes().clone(),
            ))),
        )
    }

    /// Encode a batch of level-0 subchunks in parallel and append them in input order.
    ///
    /// Compute concurrency is split between subchunks in the batch and the inner codec according
    /// to `resources`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if any subchunk index is invalid or duplicated, any subchunk data
    /// has an incompatible shape or length, encoding fails, or storage I/O fails.
    pub fn write_subchunks<'a, I, T>(
        &mut self,
        subchunks: impl IntoIterator<Item = (I, T)>,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        I: AsRef<[u64]>,
        T: IntoArrayBytes<'a>,
    {
        if matches!(self.sink, SyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let prepared = self.core.prepare_subchunks(subchunks)?;
        let encoded = self.core.encode_batch(prepared, resources)?;
        for (indices, payload) in encoded {
            self.append_encoded(&indices, payload)?;
        }
        Ok(())
    }

    /// Finalize container metadata/index and commit the chunk.
    ///
    /// The chunk is replaced: subchunks not written through this writer are the fill value, even
    /// where the existing chunk held data.
    /// If no non-empty subchunks were written and `store_empty_chunks` is `false`, any existing
    /// chunk at the key is erased without opening a multipart upload.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if finalizing metadata or committing to storage fails.
    pub fn finish(mut self, resources: &Resources) -> Result<(), ArrayError> {
        if matches!(self.sink, SyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer cannot finish after a previous I/O error".to_string(),
            ));
        }
        let unopened_prefix = if matches!(self.sink, SyncChunkWriterSink::Unopened { .. }) {
            self.core.encoder.prefix()
        } else {
            None
        };
        let end = match self.core.encoder.finish(resources.compute()) {
            Ok(end) => end,
            Err(err) => {
                if let SyncChunkWriterSink::Multipart(writer) =
                    std::mem::replace(&mut self.sink, SyncChunkWriterSink::Failed)
                {
                    let _ = writer.abort();
                }
                return Err(err.into());
            }
        };

        let sink = std::mem::replace(&mut self.sink, SyncChunkWriterSink::Failed);
        if end.erase_instead {
            if let SyncChunkWriterSink::Multipart(writer) = sink {
                writer.abort()?;
            }
            self.storage.erase(&self.key)?;
            return Ok(());
        }

        match sink {
            SyncChunkWriterSink::Unopened { .. } => {
                let payload = assemble_buffered_finish(unopened_prefix, Vec::new(), end)?;
                self.storage.set_payload(&self.key, payload)?;
            }
            SyncChunkWriterSink::Buffered(parts) => {
                let payload = assemble_buffered_finish(None, parts, end)?;
                self.storage.set_payload(&self.key, payload)?;
            }
            SyncChunkWriterSink::Multipart(mut writer) => {
                if let Some(suffix) = end.suffix
                    && let Err(err) = writer.write_payload(byte_payload_to_write_payload(suffix))
                {
                    let _ = writer.abort();
                    return Err(err.into());
                }
                for (offset, patch) in end.patches {
                    if let Err(err) = writer.patch(offset, patch) {
                        let _ = writer.abort();
                        return Err(err.into());
                    }
                }
                writer.finish()?;
            }
            SyncChunkWriterSink::Failed => {
                return Err(ArrayError::Other(
                    "chunk writer cannot finish after a previous I/O error".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Explicitly abort the incremental write without committing.
    ///
    /// Leaves any previously stored value at the chunk key intact.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if aborting an open multipart upload fails.
    pub fn abort(mut self) -> Result<(), ArrayError> {
        match std::mem::replace(&mut self.sink, SyncChunkWriterSink::Failed) {
            SyncChunkWriterSink::Multipart(writer) => Ok(writer.abort()?),
            SyncChunkWriterSink::Unopened { .. }
            | SyncChunkWriterSink::Buffered(_)
            | SyncChunkWriterSink::Failed => Ok(()),
        }
    }
}

impl<TStorage: ?Sized + SyncWritableStorageTraits + 'static> Array<TStorage> {
    /// Create a `'static` synchronous incremental writer for the chunk at `chunk_indices`.
    ///
    /// The returned [`SyncChunkWriter`] accepts level-0 subchunks incrementally (e.g. for
    /// `sharding_indexed` arrays) and streams them through the array's storage transformers using
    /// multipart writes when supported by the store and codec, or buffers and commits with
    /// [`SyncWritableStorageTraits::set_payload`] otherwise.
    ///
    /// [`finish`](SyncChunkWriter::finish) replaces any existing chunk: subchunks not written
    /// are the fill value.
    ///
    /// Callers must ensure exclusive access to `chunk_indices` while the writer is active.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    /// - `chunk_indices` is invalid or out of bounds,
    /// - the array's codec chain does not support incremental chunk writing (for example,
    ///   non-sharded arrays, sharded arrays with outer bytes-to-bytes codecs, or outer
    ///   array-to-array codecs without rectangular partial-encode subchunk mappings), or
    /// - storage transformer initialisation fails.
    pub fn chunk_writer(&self, chunk_indices: &[u64]) -> Result<SyncChunkWriter, ArrayError> {
        validate_chunk_indices(self, chunk_indices)?;
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let key = self.chunk_key(chunk_indices)?;
        let storage = self.writable_storage()?;
        let write_hints = storage.write_hints();
        let (core, use_multipart) = ChunkWriterCore::create(self, &chunk_shape, write_hints)?;
        Ok(SyncChunkWriter {
            core,
            storage,
            key,
            sink: SyncChunkWriterSink::Unopened { use_multipart },
        })
    }
}

fn validate_chunk_indices<TStorage: ?Sized>(
    array: &Array<TStorage>,
    chunk_indices: &[u64],
) -> Result<(), ArrayError> {
    if chunk_indices.len() != array.dimensionality()
        || chunk_indices
            .iter()
            .zip(array.chunk_grid_shape())
            .any(|(&index, &size)| index >= size)
    {
        return Err(ArrayError::InvalidChunkGridIndicesError(
            chunk_indices.to_vec(),
        ));
    }
    Ok(())
}

#[cfg(feature = "async")]
enum AsyncChunkWriterSink {
    Unopened { use_multipart: bool },
    Buffered(Vec<CowBytes<'static>>),
    Multipart(Box<dyn AsyncMultipartWriter>),
    Failed,
}

#[cfg(feature = "async")]
impl AsyncChunkWriterSink {
    const fn state_name(&self) -> &'static str {
        match self {
            Self::Unopened {
                use_multipart: true,
            } => "Unopened(multipart)",
            Self::Unopened {
                use_multipart: false,
            } => "Unopened(buffered)",
            Self::Buffered(_) => "Buffered",
            Self::Multipart(_) => "Multipart",
            Self::Failed => "Failed",
        }
    }
}

/// A `'static` asynchronous incremental chunk writer.
///
/// Writes level-0 subchunks of a single chunk incrementally without read-modify-write, streaming
/// encoded subchunks directly into a multipart upload when supported by the store and codec, or
/// falling back transparently to in-memory buffering committed with
/// [`AsyncWritableStorageTraits::set_payload`] otherwise.
///
/// Created via [`Array::async_chunk_writer`].
///
/// # Exclusive Access
/// The caller must ensure exclusive access to the target chunk while the writer is open.
/// Concurrent writes to the same chunk key can corrupt or overwrite each other's output.
///
/// # Atomicity and Cleanup
/// Written subchunks remain invisible to readers until [`finish`](Self::finish) succeeds.
/// Calling [`abort`](Self::abort) or dropping the writer before [`finish`](Self::finish) leaves
/// any previously stored chunk intact and cleans up staged multipart state on a best-effort basis.
#[cfg(feature = "async")]
pub struct AsyncChunkWriter {
    core: ChunkWriterCore,
    storage: AsyncWritableStorage,
    key: StoreKey,
    sink: AsyncChunkWriterSink,
}

#[cfg(feature = "async")]
impl fmt::Debug for AsyncChunkWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncChunkWriter")
            .field("key", &self.key)
            .field("data_type", &self.core.data_type)
            .field("element_order", &self.core.element_order)
            .field("offset", &self.core.offset)
            .field("sink", &self.sink.state_name())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "async")]
impl AsyncChunkWriter {
    async fn write_planned_to_multipart(
        writer: &mut Box<dyn AsyncMultipartWriter>,
        plan: PlannedWrite,
    ) -> Result<(), zarrs_storage::StorageError> {
        if let Some(prefix) = plan.prefix {
            writer
                .write_payload(byte_payload_to_write_payload(prefix))
                .await?;
        }
        if plan.pad_len > 0 {
            writer.write(zero_padding(plan.pad_len)).await?;
        }
        writer
            .write_payload(byte_payload_to_write_payload(plan.payload))
            .await
    }

    async fn append_encoded(
        &mut self,
        subchunk_indices: &[u64],
        payload: Option<BytePayload<'static>>,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, AsyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let unopened = matches!(self.sink, AsyncChunkWriterSink::Unopened { .. });
        let Some(plan) = self
            .core
            .record_and_plan_write(subchunk_indices, payload, unopened)?
        else {
            return Ok(());
        };

        let new_offset = plan.new_offset;
        match std::mem::replace(&mut self.sink, AsyncChunkWriterSink::Failed) {
            AsyncChunkWriterSink::Unopened {
                use_multipart: true,
            } => match self.storage.set_multipart(&self.key).await {
                Ok(mut writer) => {
                    if let Err(err) = Self::write_planned_to_multipart(&mut writer, plan).await {
                        let _ = writer.abort().await;
                        return Err(err.into());
                    }
                    self.sink = AsyncChunkWriterSink::Multipart(writer);
                }
                // See `SyncChunkWriter::append_encoded`.
                Err(StorageError::Unsupported(_)) => {
                    let mut parts = Vec::new();
                    SyncChunkWriter::write_planned_to_buffer(&mut parts, plan);
                    self.sink = AsyncChunkWriterSink::Buffered(parts);
                }
                Err(err) => return Err(err.into()),
            },
            AsyncChunkWriterSink::Unopened {
                use_multipart: false,
            } => {
                let mut parts = Vec::new();
                SyncChunkWriter::write_planned_to_buffer(&mut parts, plan);
                self.sink = AsyncChunkWriterSink::Buffered(parts);
            }
            AsyncChunkWriterSink::Buffered(mut parts) => {
                SyncChunkWriter::write_planned_to_buffer(&mut parts, plan);
                self.sink = AsyncChunkWriterSink::Buffered(parts);
            }
            AsyncChunkWriterSink::Multipart(mut writer) => {
                if let Err(err) = Self::write_planned_to_multipart(&mut writer, plan).await {
                    let _ = writer.abort().await;
                    return Err(err.into());
                }
                self.sink = AsyncChunkWriterSink::Multipart(writer);
            }
            AsyncChunkWriterSink::Failed => {
                return Err(ArrayError::Other(
                    "chunk writer failed after a previous I/O error".to_string(),
                ));
            }
        }
        self.core.offset = new_offset;
        Ok(())
    }

    /// Encode and append one level-0 subchunk at `subchunk_indices`.
    ///
    /// Subchunks composed entirely of the fill value are omitted without opening a multipart
    /// upload.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if `subchunk_indices` is invalid or already written,
    /// `subchunk_data` has an incompatible shape or length, encoding fails, or storage I/O fails.
    pub async fn write_subchunk<'a, T: IntoArrayBytes<'a> + MaybeSend>(
        &mut self,
        subchunk_indices: &[u64],
        subchunk_data: T,
        resources: &Resources,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, AsyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let encoded = self
            .core
            .encode_subchunk(subchunk_indices, subchunk_data, resources)?;
        self.append_encoded(subchunk_indices, encoded).await
    }

    /// Append a pre-encoded level-0 subchunk at `subchunk_indices` without re-encoding.
    ///
    /// The encoded payload is validated via [`IncrementalEncoder::validate_encoded_subchunk`]
    /// before any storage I/O (checking index bounds, duplicate writes, encoded shape, and
    /// fixed/bounded encoded size). The caller must ensure that `encoded` was produced with a
    /// compatible subchunk codec (for example, via
    /// [`AsyncArrayReadOps::async_retrieve_encoded_subchunk`](crate::array::AsyncArrayReadOps::async_retrieve_encoded_subchunk)
    /// or [`ArrayToBytesCodecSubchunkingTraits::encode_subchunk`](zarrs_codec::ArrayToBytesCodecSubchunkingTraits::encode_subchunk)).
    ///
    /// # Errors
    /// Returns [`ArrayError::CodecError`] with [`CodecError::UnsupportedEncodedSubchunk`] if the
    /// codec does not support pre-encoded subchunk passthrough, or an [`ArrayError`] if
    /// `subchunk_indices` is invalid or already written, `encoded` fails validation, or storage
    /// I/O fails.
    pub async fn write_encoded_subchunk(
        &mut self,
        subchunk_indices: &[u64],
        encoded: &EncodedSubchunk,
    ) -> Result<(), ArrayError> {
        if matches!(self.sink, AsyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        self.core
            .encoder
            .validate_encoded_subchunk(subchunk_indices, encoded)?;
        self.append_encoded(
            subchunk_indices,
            Some(BytePayload::Single(CowBytes::Shared(
                encoded.bytes().clone(),
            ))),
        )
        .await
    }

    /// Encode a batch of level-0 subchunks in parallel and append them in input order.
    ///
    /// Compute concurrency is split between subchunks in the batch and the inner codec according
    /// to `resources`.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if any subchunk index is invalid or duplicated, any subchunk data
    /// has an incompatible shape or length, encoding fails, or storage I/O fails.
    pub async fn write_subchunks<'a, I, T>(
        &mut self,
        subchunks: impl IntoIterator<Item = (I, T)> + MaybeSend,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        I: AsRef<[u64]> + MaybeSend,
        T: IntoArrayBytes<'a> + MaybeSend,
    {
        if matches!(self.sink, AsyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer failed after a previous I/O error".to_string(),
            ));
        }
        let encoded = {
            let prepared = self.core.prepare_subchunks(subchunks)?;
            self.core.encode_batch(prepared, resources)?
        };
        for (indices, payload) in encoded {
            self.append_encoded(&indices, payload).await?;
        }
        Ok(())
    }

    /// Finalize container metadata/index and commit the chunk.
    ///
    /// The chunk is replaced: subchunks not written through this writer are the fill value, even
    /// where the existing chunk held data.
    /// If no non-empty subchunks were written and `store_empty_chunks` is `false`, any existing
    /// chunk at the key is erased without opening a multipart upload.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if finalizing metadata or committing to storage fails.
    pub async fn finish(mut self, resources: &Resources) -> Result<(), ArrayError> {
        if matches!(self.sink, AsyncChunkWriterSink::Failed) {
            return Err(ArrayError::Other(
                "chunk writer cannot finish after a previous I/O error".to_string(),
            ));
        }
        let unopened_prefix = if matches!(self.sink, AsyncChunkWriterSink::Unopened { .. }) {
            self.core.encoder.prefix()
        } else {
            None
        };
        let end = match self.core.encoder.finish(resources.compute()) {
            Ok(end) => end,
            Err(err) => {
                if let AsyncChunkWriterSink::Multipart(writer) =
                    std::mem::replace(&mut self.sink, AsyncChunkWriterSink::Failed)
                {
                    let _ = writer.abort().await;
                }
                return Err(err.into());
            }
        };

        let sink = std::mem::replace(&mut self.sink, AsyncChunkWriterSink::Failed);
        if end.erase_instead {
            if let AsyncChunkWriterSink::Multipart(writer) = sink {
                writer.abort().await?;
            }
            self.storage.erase(&self.key).await?;
            return Ok(());
        }

        match sink {
            AsyncChunkWriterSink::Unopened { .. } => {
                let payload = assemble_buffered_finish(unopened_prefix, Vec::new(), end)?;
                self.storage.set_payload(&self.key, payload).await?;
            }
            AsyncChunkWriterSink::Buffered(parts) => {
                let payload = assemble_buffered_finish(None, parts, end)?;
                self.storage.set_payload(&self.key, payload).await?;
            }
            AsyncChunkWriterSink::Multipart(mut writer) => {
                if let Some(suffix) = end.suffix
                    && let Err(err) = writer
                        .write_payload(byte_payload_to_write_payload(suffix))
                        .await
                {
                    let _ = writer.abort().await;
                    return Err(err.into());
                }
                for (offset, patch) in end.patches {
                    if let Err(err) = writer.patch(offset, patch).await {
                        let _ = writer.abort().await;
                        return Err(err.into());
                    }
                }
                writer.finish().await?;
            }
            AsyncChunkWriterSink::Failed => {
                return Err(ArrayError::Other(
                    "chunk writer cannot finish after a previous I/O error".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Explicitly abort the incremental write without committing.
    ///
    /// Leaves any previously stored value at the chunk key intact.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if aborting an open multipart upload fails.
    pub async fn abort(mut self) -> Result<(), ArrayError> {
        match std::mem::replace(&mut self.sink, AsyncChunkWriterSink::Failed) {
            AsyncChunkWriterSink::Multipart(writer) => Ok(writer.abort().await?),
            AsyncChunkWriterSink::Unopened { .. }
            | AsyncChunkWriterSink::Buffered(_)
            | AsyncChunkWriterSink::Failed => Ok(()),
        }
    }
}

#[cfg(feature = "async")]
impl<TStorage: ?Sized + AsyncWritableStorageTraits + 'static> Array<TStorage> {
    /// Create a `'static` asynchronous incremental writer for the chunk at `chunk_indices`.
    ///
    /// The returned [`AsyncChunkWriter`] accepts level-0 subchunks incrementally (e.g. for
    /// `sharding_indexed` arrays) and streams them through the array's storage transformers using
    /// multipart writes when supported by the store and codec, or buffers and commits with
    /// [`AsyncWritableStorageTraits::set_payload`] otherwise.
    ///
    /// [`finish`](AsyncChunkWriter::finish) replaces any existing chunk: subchunks not written
    /// are the fill value.
    ///
    /// Callers must ensure exclusive access to `chunk_indices` while the writer is active.
    ///
    /// # Errors
    /// Returns an [`ArrayError`] if:
    /// - `chunk_indices` is invalid or out of bounds,
    /// - the array's codec chain does not support incremental chunk writing (for example,
    ///   non-sharded arrays, sharded arrays with outer bytes-to-bytes codecs, or outer
    ///   array-to-array codecs without rectangular partial-encode subchunk mappings), or
    /// - storage transformer initialisation fails.
    pub async fn async_chunk_writer(
        &self,
        chunk_indices: &[u64],
    ) -> Result<AsyncChunkWriter, ArrayError> {
        validate_chunk_indices(self, chunk_indices)?;
        let chunk_shape = self.chunk_shape(chunk_indices)?;
        let key = self.chunk_key(chunk_indices)?;
        let storage = self.async_writable_storage().await?;
        let write_hints = storage.write_hints();
        let (core, use_multipart) = ChunkWriterCore::create(self, &chunk_shape, write_hints)?;
        Ok(AsyncChunkWriter {
            core,
            storage,
            key,
            sink: AsyncChunkWriterSink::Unopened { use_multipart },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_padding_calculation() {
        assert_eq!(alignment_padding(0, 1), 0);
        assert_eq!(alignment_padding(7, 1), 0);
        assert_eq!(alignment_padding(0, 8), 0);
        assert_eq!(alignment_padding(1, 8), 7);
        assert_eq!(alignment_padding(8, 8), 0);
        assert_eq!(alignment_padding(13, 8), 3);
    }

    #[test]
    fn assemble_buffered_finish_fast_path_and_general_patches() {
        // Fast path: single patch replacing part 0 exactly avoids flattening
        let parts = vec![
            CowBytes::from(vec![0u8; 4]),
            CowBytes::from(vec![10u8, 11, 12]),
        ];
        let end = StreamEnd::default().with_patches(vec![(0, CowBytes::from(vec![1u8, 2, 3, 4]))]);
        let payload = assemble_buffered_finish(None, parts, end).unwrap();
        assert!(matches!(payload, WritePayload::Vectored(ref p) if p.len() == 2));
        assert_eq!(
            payload.into_contiguous().as_slice(),
            &[1, 2, 3, 4, 10, 11, 12]
        );

        // General path: multiple patches and cross-part patch
        let parts = vec![CowBytes::from(vec![0u8; 4]), CowBytes::from(vec![0u8; 4])];
        let end = StreamEnd::default()
            .with_suffix(Some(BytePayload::from(vec![99u8, 100])))
            .with_patches(vec![
                (2, CowBytes::from(vec![20u8, 21, 22, 23])),
                (8, CowBytes::from(vec![88u8])),
            ]);
        let payload = assemble_buffered_finish(None, parts, end).unwrap();
        assert_eq!(
            payload.into_contiguous().as_slice(),
            &[0, 0, 20, 21, 22, 23, 0, 0, 88, 100]
        );

        // Out-of-bounds patch returns Err
        let parts = vec![CowBytes::from(vec![0u8; 4])];
        let end = StreamEnd::default().with_patches(vec![(3, CowBytes::from(vec![1u8, 2]))]);
        assert!(assemble_buffered_finish(None, parts, end).is_err());
    }
}
