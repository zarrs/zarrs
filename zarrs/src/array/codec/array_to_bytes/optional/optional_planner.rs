use std::num::NonZeroU64;
use std::sync::Arc;

use smallvec::SmallVec;
use zarrs_chunk_grid::{ArrayIndices, ArraySubset, Indexer, IndexerError, IndexerIterator};
use zarrs_codec::byte_range::ByteRange;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, MissingDecoder, Outcome, PlanIndexer, PrepareDecode,
    PreparedDecoder, Reads, StepHint, Task, TaskTarget, TaskValue, place_decoded, place_fill_value,
    plan_decode_whole,
};
use zarrs_codec::{
    ArrayBytesMask, ArrayToBytesCodecTraits, BytesRepresentation, CodecError, CodecOptions,
    CowBytes, InvalidBytesLengthError, InvalidNumberOfElementsError,
    decode_into_array_bytes_target,
};
use zarrs_metadata::ChunkShape;

use super::optional_codec::OptionalCodecBound;

/// Byte length of the `[mask_len (u64 LE) | data_len (u64 LE)]` header.
const HEADER_SIZE: u64 = 16;

/// Lightweight 1D indexer over sparse element positions, run-length-encoding consecutive indices.
#[derive(Debug)]
struct SparseIndices1D {
    indices: Vec<u64>,
}

impl Indexer for SparseIndices1D {
    fn dimensionality(&self) -> usize {
        1
    }

    fn len(&self) -> u64 {
        self.indices.len() as u64
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.indices.len() as u64]
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        let indices = self.indices.clone();
        Box::new(
            indices
                .into_iter()
                .map(|i| ArrayIndices::from([i].as_slice())),
        )
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        self.validate(array_shape)?;
        Ok(Box::new(self.indices.clone().into_iter()))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        self.validate(array_shape)?;
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for &idx in &self.indices {
            if let Some(last) = runs.last_mut()
                && last.0.checked_add(last.1) == Some(idx)
            {
                last.1 += 1;
            } else {
                runs.push((idx, 1));
            }
        }
        Ok(Box::new(runs.into_iter()))
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        if array_shape.len() != 1 {
            return Err(IndexerError::new_incompatible_dimensionality(
                1,
                array_shape.len(),
            ));
        }
        let limit = array_shape[0];
        for &idx in &self.indices {
            if idx >= limit {
                return Err(IndexerError::new_oob(vec![idx], array_shape.to_vec()));
            }
        }
        Ok(())
    }
}

/// Build a 1D [`PlanIndexer`] for `sparse_indices`, using [`ArraySubset`] when they form a single
/// contiguous ascending range.
fn build_sparse_indexer(sparse_indices: Vec<u64>) -> PlanIndexer<'static> {
    if let Some(&first) = sparse_indices.first() {
        let len = sparse_indices.len() as u64;
        if sparse_indices
            .windows(2)
            .all(|w| w[0].checked_add(1) == Some(w[1]))
            && let Some(end) = first.checked_add(len)
        {
            return PlanIndexer::Subset(ArraySubset::new_with_ranges(&[first..end]));
        }
    }
    PlanIndexer::Shared(Arc::new(SparseIndices1D {
        indices: sparse_indices,
    }))
}

fn parse_header(header: &[u8], total_size: Option<u64>) -> Result<(u64, u64), CodecError> {
    if header.len() < HEADER_SIZE as usize {
        return Err(InvalidBytesLengthError::new(header.len(), HEADER_SIZE as usize).into());
    }
    let mask_len = u64::from_le_bytes(header[0..8].try_into().expect("8-byte slice"));
    let data_len = u64::from_le_bytes(header[8..16].try_into().expect("8-byte slice"));
    let expected_total = HEADER_SIZE
        .checked_add(mask_len)
        .and_then(|s| s.checked_add(data_len))
        .ok_or_else(|| CodecError::Other("optional codec header length overflow".to_string()))?;
    if let Some(actual_total) = total_size
        && actual_total != expected_total
    {
        return Err(InvalidBytesLengthError::new(
            usize::try_from(actual_total).unwrap_or(usize::MAX),
            usize::try_from(expected_total).unwrap_or(usize::MAX),
        )
        .into());
    }
    Ok((mask_len, data_len))
}

/// Extract the requested mask bytes and corresponding 1D sparse data indices via mask prefix
/// popcount.
fn extract_mask_and_sparse_indices(
    mask: &[u8],
    valid_count: usize,
    shape_u64: &[u64],
    indexer: &dyn Indexer,
) -> Result<(Vec<u8>, Vec<u64>), CodecError> {
    let req_len = usize::try_from(indexer.len())
        .map_err(|_| CodecError::Other("requested element count exceeds usize".to_string()))?;
    if valid_count == 0 {
        return Ok((vec![0u8; req_len], Vec::new()));
    }

    if let Some(subset) = indexer.as_array_subset() {
        let mut req_mask = Vec::with_capacity(req_len);
        let mut sparse_indices = Vec::new();
        let mut cursor = 0usize;
        let mut running_valid = 0u64;
        for (start, len) in subset.iter_contiguous_linearised_indices(shape_u64)? {
            let start = usize::try_from(start)
                .map_err(|_| CodecError::Other("index exceeds usize".to_string()))?;
            let len = usize::try_from(len)
                .map_err(|_| CodecError::Other("run length exceeds usize".to_string()))?;
            running_valid += mask[cursor..start]
                .iter()
                .map(|&b| u64::from(b != 0))
                .sum::<u64>();
            let slice = &mask[start..start + len];
            req_mask.extend_from_slice(slice);
            for &b in slice {
                if b != 0 {
                    sparse_indices.push(running_valid);
                    running_valid += 1;
                }
            }
            cursor = start + len;
        }
        return Ok((req_mask, sparse_indices));
    }

    // General path: arbitrary ordering and possible duplicate indices.
    let mut prefix = Vec::with_capacity(mask.len());
    let mut running = 0u64;
    for &b in mask {
        prefix.push(running);
        running += u64::from(b != 0);
    }

    let mut req_mask = Vec::with_capacity(req_len);
    let mut sparse_indices = Vec::new();
    for idx in indexer.iter_linearised_indices(shape_u64)? {
        let idx = usize::try_from(idx)
            .map_err(|_| CodecError::Other("index exceeds usize".to_string()))?;
        let m = mask[idx];
        req_mask.push(m);
        if m != 0 {
            sparse_indices.push(prefix[idx]);
        }
    }
    Ok((req_mask, sparse_indices))
}

fn validate_request_target(request: &DecodeRequest<'_>) -> Result<(), CodecError> {
    if let Some(target) = request.target.as_target() {
        let expected = request.indexer.as_indexer().len();
        if target.num_elements() != expected {
            return Err(InvalidNumberOfElementsError::new(target.num_elements(), expected).into());
        }
    }
    Ok(())
}

/// Given an already-decoded chunk mask and the data slice [`ByteSource`], produce the final
/// [`Outcome`] for `request` — skipping data I/O completely when all requested elements are null,
/// or chaining `Outcome::Next(data_codecs.plan_decode(...))` over the 1D sparse indices.
fn finish_with_decoded_mask<'a>(
    codec: &OptionalCodecBound,
    shape: &[NonZeroU64],
    mask: &[u8],
    valid_count: usize,
    data_source: Option<ByteSource<'a>>,
    request: DecodeRequest<'a>,
    options: &CodecOptions,
) -> Result<Outcome<'a>, CodecError> {
    let opt = codec.data_type.as_optional().ok_or_else(|| {
        CodecError::Other("optional codec requires an optional data type".to_string())
    })?;
    let inner_type = opt.data_type().clone();
    let shape_u64: &[u64] = bytemuck::must_cast_slice(shape);
    let (req_mask, sparse_indices) = extract_mask_and_sparse_indices(
        mask,
        valid_count,
        shape_u64,
        request.indexer.as_indexer(),
    )?;

    if sparse_indices.is_empty() {
        let null_data = OptionalCodecBound::create_null_dense_data(req_mask.len(), &inner_type)?;
        // SAFETY: `req_mask` bytes were copied from a validated `ArrayBytesMask` or zero-filled.
        let req_mask = unsafe { ArrayBytesMask::new_unchecked(req_mask) };
        let result = null_data.with_optional_mask(req_mask);
        return place_decoded(result, request.target);
    }

    let data_source = data_source.ok_or_else(|| {
        CodecError::Other("optional codec has valid elements but no data source".to_string())
    })?;
    let data_shape = [NonZeroU64::new(valid_count as u64).ok_or_else(|| {
        CodecError::Other("optional codec sparse data length is zero".to_string())
    })?];
    let sparse_indexer = build_sparse_indexer(sparse_indices);
    let inner_task = codec.data_codecs.clone().plan_decode(
        data_source,
        &data_shape,
        DecodeRequest {
            indexer: sparse_indexer,
            target: TaskTarget::Value,
        },
        options,
    )?;

    let mut target = request.target;
    let expanded_task = inner_task.and_then(move |value, _ctx| {
        let TaskValue::Array(sparse_bytes) = value else {
            return Err(CodecError::Other(
                "expected decoded sparse array from optional data codecs".to_string(),
            ));
        };
        let dense_data = OptionalCodecBound::expand_to_dense(sparse_bytes, &req_mask, &inner_type)?;
        // SAFETY: `req_mask` bytes were copied directly from a validated `ArrayBytesMask`.
        let req_mask = unsafe { ArrayBytesMask::new_unchecked(req_mask) };
        let result = dense_data.with_optional_mask(req_mask);
        if let Some(res) = target.with_target_mut(|t| decode_into_array_bytes_target(&result, t)) {
            res?;
            Ok(TaskValue::None)
        } else {
            Ok(TaskValue::Array(result))
        }
    });
    Ok(Outcome::Next(Box::new(expanded_task)))
}

fn fixed_mask_encoded_len(
    codec: &OptionalCodecBound,
    shape: &[NonZeroU64],
) -> Result<Option<u64>, CodecError> {
    match codec.mask_codecs.encoded_representation(shape)? {
        BytesRepresentation::FixedSize(len) => Ok(Some(len)),
        BytesRepresentation::BoundedSize(_) | BytesRepresentation::UnboundedSize => Ok(None),
    }
}

fn initial_header_read_len(fixed_mask_len: Option<u64>, source_len: Option<u64>) -> u64 {
    match (fixed_mask_len, source_len) {
        (Some(ml), Some(sz)) => HEADER_SIZE
            .checked_add(ml)
            .filter(|&total| total <= sz)
            .unwrap_or(HEADER_SIZE),
        (Some(ml), None) => HEADER_SIZE.checked_add(ml).unwrap_or(HEADER_SIZE),
        (None, _) => HEADER_SIZE,
    }
}

/// Reusable prepared decoder for an `optional` chunk caching the decoded validity mask and header.
#[derive(Debug)]
struct OptionalPreparedDecoder {
    codec: Arc<OptionalCodecBound>,
    shape: ChunkShape,
    mask: ArrayBytesMask<'static>,
    valid_count: usize,
    data_source: Option<ByteSource<'static>>,
}

impl PreparedDecoder for OptionalPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.indexer.validate(&self.shape)?;
        validate_request_target(&request)?;

        if request.indexer.as_indexer().is_empty() {
            let opt = self.codec.data_type.as_optional().ok_or_else(|| {
                CodecError::Other("optional codec requires an optional data type".to_string())
            })?;
            let empty_data = OptionalCodecBound::create_null_dense_data(0, opt.data_type())?;
            let empty_mask = ArrayBytesMask::new(Vec::new())?;
            let outcome = place_decoded(empty_data.with_optional_mask(empty_mask), request.target)?;
            return Ok(Task::ready(outcome));
        }

        let outcome = finish_with_decoded_mask(
            &self.codec,
            &self.shape,
            &self.mask,
            self.valid_count,
            self.data_source.clone(),
            request,
            options,
        )?;
        Ok(Task::ready(outcome))
    }

    fn exists(&self) -> Option<bool> {
        Some(true)
    }

    fn size_held(&self) -> usize {
        let data_held = self.data_source.as_ref().map_or(0, ByteSource::size_held);
        self.mask.len().saturating_add(data_held)
    }

    fn needs_external_io(&self) -> bool {
        self.data_source
            .as_ref()
            .is_some_and(ByteSource::is_external)
    }
}

impl OptionalCodecBound {
    pub(super) fn plan_decode_optional<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.indexer.validate(shape)?;
        validate_request_target(&request)?;

        if request.indexer.as_indexer().is_empty() {
            let opt = self.data_type.as_optional().ok_or_else(|| {
                CodecError::Other("optional codec requires an optional data type".to_string())
            })?;
            let empty_data = Self::create_null_dense_data(0, opt.data_type())?;
            let empty_mask = ArrayBytesMask::new(Vec::new())?;
            let outcome = place_decoded(empty_data.with_optional_mask(empty_mask), request.target)?;
            return Ok(Task::ready(outcome));
        }

        if request.indexer.is_whole(shape) {
            return plan_decode_whole(self, source, shape, request, options);
        }

        let fixed_mask_len = fixed_mask_encoded_len(&self, shape)?;
        let initial_len = initial_header_read_len(fixed_mask_len, source.known_len());
        let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;
        let mask_hint = StepHint {
            compute_bytes: shape
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
                .unwrap_or(u64::MAX),
        };

        let source_for_step = source.clone();
        Ok(Task::read_with_size(
            source,
            [ByteRange::FromStart(0, Some(initial_len))],
            move |reads, ctx| {
                let (raw, total_size) = match reads {
                    Reads::Missing => {
                        let fill_value = self
                            .fill_value
                            .as_ref()
                            .ok_or(CodecError::UndefinedFillValue)?;
                        return place_fill_value(&self.data_type, fill_value, request);
                    }
                    Reads::Present {
                        mut slices,
                        total_size,
                    } => {
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "driver supplied empty reads for optional header".to_string(),
                            )
                        })?;
                        (raw, total_size)
                    }
                };

                let (mask_len, data_len) = parse_header(&raw, total_size)?;
                let data_offset = HEADER_SIZE + mask_len;

                // Fast path: fixed-size mask was fetched together with the 16-byte header.
                if (raw.len() as u64) == data_offset {
                    let encoded_mask = CowBytes::from(&raw[HEADER_SIZE as usize..]);
                    let decoded_mask = self.mask_codecs.decode(
                        encoded_mask,
                        &shape_small,
                        &options,
                        ctx.resources(),
                    )?;
                    let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?.into_static())?;
                    let valid_count = mask.num_present();
                    let data_source = if valid_count > 0 {
                        Some(source_for_step.interval(data_offset, data_len)?)
                    } else {
                        None
                    };
                    return finish_with_decoded_mask(
                        &self,
                        &shape_small,
                        &mask,
                        valid_count,
                        data_source,
                        request,
                        &options,
                    );
                }

                // General path (variable/compressed mask): fetch the mask interval next.
                let mask_source = source_for_step.interval(HEADER_SIZE, mask_len)?;
                let data_source_root = source_for_step;
                let mask_task = Task::read(
                    mask_source,
                    [ByteRange::FromStart(0, Some(mask_len))],
                    move |mask_reads, ctx| {
                        let encoded_mask = match mask_reads {
                            Reads::Missing => {
                                let fill_value = self
                                    .fill_value
                                    .as_ref()
                                    .ok_or(CodecError::UndefinedFillValue)?;
                                return place_fill_value(&self.data_type, fill_value, request);
                            }
                            Reads::Present { mut slices, .. } => slices.pop().ok_or_else(|| {
                                CodecError::Other(
                                    "driver supplied empty reads for optional mask".to_string(),
                                )
                            })?,
                        };
                        let decoded_mask = self.mask_codecs.decode(
                            encoded_mask,
                            &shape_small,
                            &options,
                            ctx.resources(),
                        )?;
                        let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?.into_static())?;
                        let valid_count = mask.num_present();
                        let data_source = if valid_count > 0 {
                            Some(data_source_root.interval(data_offset, data_len)?)
                        } else {
                            None
                        };
                        finish_with_decoded_mask(
                            &self,
                            &shape_small,
                            &mask,
                            valid_count,
                            data_source,
                            request,
                            &options,
                        )
                    },
                )
                .with_hint(mask_hint);
                Ok(Outcome::Next(Box::new(mask_task)))
            },
        )
        .with_hint(mask_hint))
    }

    pub(super) fn prepare_decode_optional(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        let fixed_mask_len = fixed_mask_encoded_len(&self, shape)?;
        let initial_len = initial_header_read_len(fixed_mask_len, source.known_len());
        let shape_vec: ChunkShape = shape.to_vec();
        let options = *options;
        let mask_hint = StepHint {
            compute_bytes: shape
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(d.get()))
                .unwrap_or(u64::MAX),
        };

        let source_for_step = source.clone();
        let task = Task::read_with_size(
            source,
            [ByteRange::FromStart(0, Some(initial_len))],
            move |reads, ctx| {
                let (raw, total_size) = match reads {
                    Reads::Missing => {
                        let missing: Arc<dyn PreparedDecoder> = Arc::new(MissingDecoder::new(
                            self.data_type.clone(),
                            self.fill_value.clone(),
                            &shape_vec,
                        ));
                        return Ok(Outcome::Value(TaskValue::Prepared(missing)));
                    }
                    Reads::Present {
                        mut slices,
                        total_size,
                    } => {
                        let raw = slices.pop().ok_or_else(|| {
                            CodecError::Other(
                                "driver supplied empty reads for optional header".to_string(),
                            )
                        })?;
                        (raw, total_size)
                    }
                };

                let (mask_len, data_len) = parse_header(&raw, total_size)?;
                let data_offset = HEADER_SIZE + mask_len;

                if (raw.len() as u64) == data_offset {
                    let encoded_mask = CowBytes::from(&raw[HEADER_SIZE as usize..]);
                    let decoded_mask = self.mask_codecs.decode(
                        encoded_mask,
                        &shape_vec,
                        &options,
                        ctx.resources(),
                    )?;
                    let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?.into_static())?;
                    let valid_count = mask.num_present();
                    let data_source = if valid_count > 0 {
                        Some(source_for_step.interval(data_offset, data_len)?)
                    } else {
                        None
                    };
                    let prepared: Arc<dyn PreparedDecoder> = Arc::new(OptionalPreparedDecoder {
                        codec: self,
                        shape: shape_vec,
                        mask,
                        valid_count,
                        data_source,
                    });
                    return Ok(Outcome::Value(TaskValue::Prepared(prepared)));
                }

                let mask_source = source_for_step.interval(HEADER_SIZE, mask_len)?;
                let data_source_root = source_for_step;
                let mask_task = Task::read(
                    mask_source,
                    [ByteRange::FromStart(0, Some(mask_len))],
                    move |mask_reads, ctx| {
                        let encoded_mask = match mask_reads {
                            Reads::Missing => {
                                let missing: Arc<dyn PreparedDecoder> =
                                    Arc::new(MissingDecoder::new(
                                        self.data_type.clone(),
                                        self.fill_value.clone(),
                                        &shape_vec,
                                    ));
                                return Ok(Outcome::Value(TaskValue::Prepared(missing)));
                            }
                            Reads::Present { mut slices, .. } => slices.pop().ok_or_else(|| {
                                CodecError::Other(
                                    "driver supplied empty reads for optional mask".to_string(),
                                )
                            })?,
                        };
                        let decoded_mask = self.mask_codecs.decode(
                            encoded_mask,
                            &shape_vec,
                            &options,
                            ctx.resources(),
                        )?;
                        let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?.into_static())?;
                        let valid_count = mask.num_present();
                        let data_source = if valid_count > 0 {
                            Some(data_source_root.interval(data_offset, data_len)?)
                        } else {
                            None
                        };
                        let prepared: Arc<dyn PreparedDecoder> =
                            Arc::new(OptionalPreparedDecoder {
                                codec: self,
                                shape: shape_vec,
                                mask,
                                valid_count,
                                data_source,
                            });
                        Ok(Outcome::Value(TaskValue::Prepared(prepared)))
                    },
                )
                .with_hint(mask_hint);
                Ok(Outcome::Next(Box::new(mask_task)))
            },
        )
        .with_hint(mask_hint);
        Ok(PrepareDecode::Plan(task))
    }
}
