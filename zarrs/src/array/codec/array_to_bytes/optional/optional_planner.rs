use std::num::NonZeroU64;
use std::sync::Arc;

use smallvec::SmallVec;
use zarrs_chunk_grid::{
    ArrayIndices, ArraySubset, ChunkGrid, Indexer, IndexerError, IndexerIterator,
};
use zarrs_codec::byte_range::ByteRange;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, MissingDecoder, Outcome, PlanIndexer, PrepareDecode,
    PreparedDecoder, Reads, Task, TaskTarget, TaskValue, place_decoded, place_fill_value,
    plan_decode_whole,
};
use zarrs_codec::{
    ArrayBytesMask, ArrayToBytesCodecTraits, BytesRepresentation, CodecError, CodecOptions,
    ComputeResources, CowBytes, InvalidBytesLengthError, decode_into_array_bytes_target,
};
use zarrs_metadata::ChunkShape;
use zarrs_plugin::MaybeSend;

use super::optional_codec::OptionalCodecBound;
use crate::array::DataType;

/// Byte length of the `[mask_len (u64 LE) | data_len (u64 LE)]` header.
pub(super) const HEADER_SIZE: u64 = 16;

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

pub(super) fn parse_header(
    header: &[u8],
    total_size: Option<u64>,
) -> Result<(u64, u64), CodecError> {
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

const PREFIX_BLOCK_SIZE: usize = 64;

/// Build a 64-byte-block cumulative popcount table for `mask`.
///
/// Returns an empty `Vec` when `valid_count == 0` or `mask.len() <= PREFIX_BLOCK_SIZE`.
fn build_block_prefix(mask: &[u8], valid_count: usize) -> Vec<u64> {
    if valid_count == 0 || mask.len() <= PREFIX_BLOCK_SIZE {
        return Vec::new();
    }
    let mut block_prefix = Vec::with_capacity(mask.len().div_ceil(PREFIX_BLOCK_SIZE));
    let mut running = 0u64;
    for block in mask.chunks(PREFIX_BLOCK_SIZE) {
        block_prefix.push(running);
        running += block.iter().map(|&b| u64::from(b != 0)).sum::<u64>();
    }
    block_prefix
}

/// Count valid elements in `mask[..idx]` using a precomputed [`PREFIX_BLOCK_SIZE`]-byte prefix table.
#[inline]
fn prefix_rank(mask: &[u8], block_prefix: &[u64], idx: usize) -> u64 {
    let block_idx = idx / PREFIX_BLOCK_SIZE;
    let block_start = block_idx * PREFIX_BLOCK_SIZE;
    let in_block: u64 = mask[block_start..idx]
        .iter()
        .map(|&b| u64::from(b != 0))
        .sum();
    block_prefix[block_idx] + in_block
}

/// Gather the mask bytes of the elements of `indexer`, and the `rank` of each valid element.
///
/// `rank` returns the number of valid elements before an in-bounds element of `mask`.
#[inline]
fn gather_mask_and_ranks(
    indexer: &dyn Indexer,
    shape_u64: &[u64],
    mask: &[u8],
    req_len: usize,
    rank: impl Fn(usize) -> u64,
) -> Result<(Vec<u8>, Vec<u64>), CodecError> {
    let mut req_mask = Vec::with_capacity(req_len);
    let mut sparse_indices = Vec::new();
    for idx in indexer.iter_linearised_indices(shape_u64)? {
        let idx = usize::try_from(idx)
            .map_err(|_| CodecError::Other("index exceeds usize".to_string()))?;
        let m = *mask
            .get(idx)
            .ok_or_else(|| CodecError::Other("index out of bounds of optional mask".to_string()))?;
        req_mask.push(m);
        if m != 0 {
            sparse_indices.push(rank(idx));
        }
    }
    Ok((req_mask, sparse_indices))
}

/// Extract the requested mask bytes and corresponding 1D sparse data indices via mask prefix
/// popcount.
///
/// When `cached_block_prefix` is non-empty, both subset and generic-indexer queries avoid
/// rescanning the full mask and allocating per-query prefix tables.
fn extract_mask_and_sparse_indices(
    mask: &[u8],
    valid_count: usize,
    cached_block_prefix: Option<&[u64]>,
    shape_u64: &[u64],
    indexer: &dyn Indexer,
) -> Result<(Vec<u8>, Vec<u64>), CodecError> {
    let req_len = usize::try_from(indexer.len())
        .map_err(|_| CodecError::Other("requested element count exceeds usize".to_string()))?;
    if valid_count == 0 {
        return Ok((vec![0u8; req_len], Vec::new()));
    }
    let cached_block_prefix = cached_block_prefix.filter(|bp| !bp.is_empty());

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
            if let Some(bp) = cached_block_prefix
                && start.saturating_sub(cursor) > PREFIX_BLOCK_SIZE
            {
                running_valid = prefix_rank(mask, bp, start);
            } else {
                running_valid += mask[cursor..start]
                    .iter()
                    .map(|&b| u64::from(b != 0))
                    .sum::<u64>();
            }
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
    if let Some(bp) = cached_block_prefix
        && req_len.saturating_mul(16) < mask.len()
    {
        return gather_mask_and_ranks(indexer, shape_u64, mask, req_len, |idx| {
            prefix_rank(mask, bp, idx)
        });
    }

    // One-shot general path (no cached prefix table):
    // For huge masks with sparse requests, use a 64-byte block prefix table (64x smaller than a
    // full u64 table); otherwise use a flat O(1) prefix table so dense subchunk lookups stay fast.
    if mask.len() > 65_536 && req_len.saturating_mul(32) < mask.len() {
        let block_prefix = build_block_prefix(mask, valid_count);
        gather_mask_and_ranks(indexer, shape_u64, mask, req_len, |idx| {
            prefix_rank(mask, &block_prefix, idx)
        })
    } else if u32::try_from(valid_count).is_ok() {
        let mut prefix = Vec::with_capacity(mask.len());
        let mut running = 0u32;
        for &b in mask {
            prefix.push(running);
            running += u32::from(b != 0);
        }
        gather_mask_and_ranks(indexer, shape_u64, mask, req_len, |idx| {
            u64::from(prefix[idx])
        })
    } else {
        let mut prefix = Vec::with_capacity(mask.len());
        let mut running = 0u64;
        for &b in mask {
            prefix.push(running);
            running += u64::from(b != 0);
        }
        gather_mask_and_ranks(indexer, shape_u64, mask, req_len, |idx| prefix[idx])
    }
}

/// Place the empty result of an empty selection of an `optional` data type.
fn place_empty_optional<'a>(
    data_type: &DataType,
    target: TaskTarget<'a>,
) -> Result<Outcome<'a>, CodecError> {
    let opt = data_type.as_optional().ok_or_else(|| {
        CodecError::Other("optional codec requires an optional data type".to_string())
    })?;
    let empty_data = OptionalCodecBound::create_null_dense_data(0, opt.data_type())?;
    let empty_mask = ArrayBytesMask::new(Vec::new())?;
    place_decoded(empty_data.with_optional_mask(empty_mask), target)
}

/// How to decode the sparse data of an `optional` chunk.
enum SparseData<'a> {
    /// Decode the encoded data from a source.
    Source(ByteSource<'a>),
    /// Decode with a prepared decoder.
    Prepared(Arc<dyn PreparedDecoder>),
}

/// Return the shape of the sparse data of a chunk with `valid_count` present elements.
fn sparse_data_shape(valid_count: usize) -> Result<[NonZeroU64; 1], CodecError> {
    let len = NonZeroU64::new(valid_count as u64).ok_or_else(|| {
        CodecError::Other("optional codec sparse data length is zero".to_string())
    })?;
    Ok([len])
}

/// Given an already-decoded chunk mask and its [`SparseData`], produce the final
/// [`Outcome`] for `request` — skipping data I/O completely when all requested elements are null,
/// or chaining the planned decode of the data over the 1D sparse indices.
#[allow(clippy::too_many_arguments)]
fn finish_with_decoded_mask<'a>(
    codec: &OptionalCodecBound,
    shape: &[NonZeroU64],
    mask: &[u8],
    valid_count: usize,
    cached_block_prefix: Option<&[u64]>,
    data: Option<SparseData<'a>>,
    request: DecodeRequest<'a>,
    options: &CodecOptions,
) -> Result<Outcome<'a>, CodecError> {
    let opt = codec.data_type.as_optional().ok_or_else(|| {
        CodecError::Other("optional codec requires an optional data type".to_string())
    })?;
    let inner_type = opt.data_type().clone();
    let shape_u64: &[u64] = bytemuck::must_cast_slice(shape);
    let (req_mask, data_indexer) = if request.indexer.is_whole(shape) {
        let data_indexer = (valid_count > 0)
            .then(|| PlanIndexer::Subset(ArraySubset::new_with_shape(vec![valid_count as u64])));
        (mask.to_vec(), data_indexer)
    } else {
        let (req_mask, sparse_indices) = extract_mask_and_sparse_indices(
            mask,
            valid_count,
            cached_block_prefix,
            shape_u64,
            request.indexer.as_indexer(),
        )?;
        let data_indexer =
            (!sparse_indices.is_empty()).then(|| build_sparse_indexer(sparse_indices));
        (req_mask, data_indexer)
    };

    let Some(data_indexer) = data_indexer else {
        let null_data = OptionalCodecBound::create_null_dense_data(req_mask.len(), &inner_type)?;
        // SAFETY: `req_mask` bytes were copied from a validated `ArrayBytesMask` or zero-filled.
        let req_mask = unsafe { ArrayBytesMask::new_unchecked(req_mask) };
        let result = null_data.with_optional_mask(req_mask);
        return place_decoded(result, request.target);
    };

    let data = data.ok_or_else(|| {
        CodecError::Other("optional codec has valid elements but no data source".to_string())
    })?;
    let data_request = DecodeRequest {
        indexer: data_indexer,
        target: TaskTarget::Value,
    };
    let inner_task = match data {
        SparseData::Source(source) => codec.data_codecs.clone().plan_decode(
            source,
            &sparse_data_shape(valid_count)?,
            data_request,
            options,
        )?,
        SparseData::Prepared(prepared) => prepared.plan_decode(data_request, options)?,
    };

    let mut target = request.target;
    let data_type = codec.data_type.clone();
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
        if let Some(res) =
            target.with_target_mut(|t| decode_into_array_bytes_target(&data_type, &result, t))
        {
            res?;
            Ok(TaskValue::None)
        } else {
            Ok(TaskValue::Array(result))
        }
    });
    Ok(expanded_task.into_outcome())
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

/// Reusable prepared decoder for an `optional` chunk holding the decoded validity mask and a prepared decoder of the data.
#[derive(Debug)]
struct OptionalPreparedDecoder {
    codec: Arc<OptionalCodecBound>,
    shape: ChunkShape,
    mask: ArrayBytesMask<'static>,
    valid_count: usize,
    block_prefix: Vec<u64>,
    /// The prepared decoder of the sparse data, or [`None`] if every element is null.
    data: Option<Arc<dyn PreparedDecoder>>,
}

impl PreparedDecoder for OptionalPreparedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.validate(&self.shape)?;

        if request.indexer.as_indexer().is_empty() {
            return Ok(Task::ready(place_empty_optional(
                &self.codec.data_type,
                request.target,
            )?));
        }

        let outcome = finish_with_decoded_mask(
            &self.codec,
            &self.shape,
            &self.mask,
            self.valid_count,
            Some(&self.block_prefix),
            self.data.clone().map(SparseData::Prepared),
            request,
            options,
        )?;
        Ok(Task::ready(outcome))
    }

    fn exists(&self) -> Option<bool> {
        Some(true)
    }

    fn size_held(&self) -> usize {
        let data_held = self.data.as_ref().map_or(0, |data| data.size_held());
        let prefix_held = self.block_prefix.len().saturating_mul(size_of::<u64>());
        self.mask
            .len()
            .saturating_add(prefix_held)
            .saturating_add(data_held)
    }

    fn needs_external_io(&self) -> bool {
        self.data
            .as_ref()
            .is_some_and(|data| data.needs_external_io())
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        Ok(Vec::new())
    }
}

impl OptionalCodecBound {
    /// Decode `encoded_mask` and derive the sparse data [`ByteSource`] interval if any elements are
    /// valid.
    ///
    /// The length of the data is checked against the data codecs if the length of `source_root` is unknown, since [`parse_header`] could not check it.
    #[allow(clippy::type_complexity)]
    fn decode_mask_and_data_source<'a>(
        &self,
        encoded_mask: CowBytes<'a>,
        shape: &[NonZeroU64],
        source_root: &ByteSource<'a>,
        data_interval: (u64, u64),
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(ArrayBytesMask<'a>, usize, Option<ByteSource<'a>>), CodecError> {
        let decoded_mask = self
            .mask_codecs
            .decode(encoded_mask, shape, options, resources)?;
        let mask = ArrayBytesMask::new(decoded_mask.into_fixed()?)?;
        let valid_count = mask.num_present();
        let data_source = if valid_count > 0 {
            if source_root.known_len().is_none() {
                self.validate_data_len(valid_count, data_interval.1)?;
            }
            Some(source_root.interval(data_interval.0, data_interval.1)?)
        } else {
            None
        };
        Ok((mask, valid_count, data_source))
    }

    /// Check the encoded length of the sparse data of `valid_count` elements against the data codecs.
    ///
    /// Returns an error if the data codecs have a fixed encoded size that differs from `data_len`.
    fn validate_data_len(&self, valid_count: usize, data_len: u64) -> Result<(), CodecError> {
        if let BytesRepresentation::FixedSize(fixed_size) = self
            .data_codecs
            .encoded_representation(&sparse_data_shape(valid_count)?)?
            && fixed_size != data_len
        {
            return Err(CodecError::Other(format!(
                "The optional codec header has {data_len} bytes of data, but the encoded size of {valid_count} valid elements is {fixed_size} bytes. The chunk may be corrupted."
            )));
        }
        Ok(())
    }

    /// Two-stage header+mask read state machine shared by `plan_decode_optional` and
    /// `prepare_decode_optional`.
    fn plan_read_mask<'a, F>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: SmallVec<[NonZeroU64; 4]>,
        options: CodecOptions,
        on_result: F,
    ) -> Result<Task<'a>, CodecError>
    where
        F: FnOnce(
                Arc<Self>,
                SmallVec<[NonZeroU64; 4]>,
                Option<(ArrayBytesMask<'a>, usize, Option<ByteSource<'a>>)>,
            ) -> Result<Outcome<'a>, CodecError>
            + MaybeSend
            + 'a,
    {
        let fixed_mask_len = fixed_mask_encoded_len(&self, &shape)?;
        let known_len = source.known_len();
        let initial_len = initial_header_read_len(fixed_mask_len, known_len);
        let source_for_step = source.clone();
        let on_header = move |reads: Reads<'a>, ctx: &zarrs_codec::plan::ComputeCtx| {
            let Some(raw) = reads.into_single()? else {
                return on_result(self, shape, None);
            };
            // The size of an external chunk is not requested just to check the header
            let (mask_len, data_len) = parse_header(&raw, known_len)?;
            let data_offset = HEADER_SIZE + mask_len;

            // Fast path: fixed-size mask was fetched together with the 16-byte header.
            if (raw.len() as u64) == data_offset {
                let encoded_mask = raw.slice(HEADER_SIZE as usize..);
                let decoded = self.decode_mask_and_data_source(
                    encoded_mask,
                    &shape,
                    &source_for_step,
                    (data_offset, data_len),
                    &options,
                    ctx.resources(),
                )?;
                return on_result(self, shape, Some(decoded));
            }

            // General path (variable/compressed mask): fetch the mask interval next.
            let mask_source = source_for_step.interval(HEADER_SIZE, mask_len)?;
            let data_source_root = source_for_step;
            let mask_task = Task::read(
                mask_source,
                [ByteRange::FromStart(0, Some(mask_len))],
                move |mask_reads, ctx| {
                    let Some(encoded_mask) = mask_reads.into_single()? else {
                        return on_result(self, shape, None);
                    };
                    let decoded = self.decode_mask_and_data_source(
                        encoded_mask,
                        &shape,
                        &data_source_root,
                        (data_offset, data_len),
                        &options,
                        ctx.resources(),
                    )?;
                    on_result(self, shape, Some(decoded))
                },
            );
            Ok(mask_task.into_outcome())
        };

        Ok(Task::read(
            source,
            [ByteRange::FromStart(0, Some(initial_len))],
            on_header,
        ))
    }

    pub(super) fn plan_decode_optional<'a>(
        self: Arc<Self>,
        source: ByteSource<'a>,
        shape: &[NonZeroU64],
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.validate(shape)?;

        if request.indexer.as_indexer().is_empty() {
            if self.fill_value.is_some() {
                return Ok(Task::ready(place_empty_optional(
                    &self.data_type,
                    request.target,
                )?));
            }
            // A missing chunk without a fill value is an error, even for an empty selection.
            let target = request.target;
            return Ok(Task::exists(source, move |reads, _ctx| match reads {
                Reads::Missing => Err(CodecError::UndefinedFillValue),
                Reads::Present { .. } => place_empty_optional(&self.data_type, target),
            }));
        }

        if request.indexer.is_whole(shape) {
            return plan_decode_whole(self, source, shape, request, options);
        }

        let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;
        self.plan_read_mask(source, shape_small, options, move |codec, shape, result| {
            let Some((mask, valid_count, data_source)) = result else {
                let fill_value = codec
                    .fill_value
                    .as_ref()
                    .ok_or(CodecError::UndefinedFillValue)?;
                return place_fill_value(&codec.data_type, fill_value, request);
            };
            finish_with_decoded_mask(
                &codec,
                &shape,
                &mask,
                valid_count,
                None,
                data_source.map(SparseData::Source),
                request,
                &options,
            )
        })
    }

    pub(super) fn prepare_decode_optional(
        self: Arc<Self>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<PrepareDecode, CodecError> {
        let shape_small: SmallVec<[NonZeroU64; 4]> = shape.into();
        let options = *options;
        let task =
            self.plan_read_mask(source, shape_small, options, move |codec, shape, result| {
                let Some((mask, valid_count, data_source)) = result else {
                    return Ok(Outcome::Value(TaskValue::Prepared(Arc::new(
                        MissingDecoder::new(
                            codec.data_type.clone(),
                            codec.fill_value.clone(),
                            &shape,
                        ),
                    ))));
                };
                let block_prefix = build_block_prefix(&mask, valid_count);
                let data_codecs = codec.data_codecs.clone();
                let with_data = move |data| -> Arc<dyn PreparedDecoder> {
                    Arc::new(OptionalPreparedDecoder {
                        codec,
                        shape: shape.into_vec(),
                        mask,
                        valid_count,
                        block_prefix,
                        data,
                    })
                };
                let Some(data_source) = data_source else {
                    return Ok(Outcome::Value(TaskValue::Prepared(with_data(None))));
                };
                // Data codecs that decode whole inputs do so once here, rather than for each request.
                Ok(data_codecs
                    .prepare_decode(data_source, &sparse_data_shape(valid_count)?, &options)?
                    .map_prepared(move |data| with_data(Some(data)))
                    .into_outcome())
            })?;
        Ok(PrepareDecode::Plan(task))
    }
}
