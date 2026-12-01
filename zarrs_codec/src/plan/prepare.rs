//! Reusable prepared decoders for repeated partial decodes of a single chunk.

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::ChunkGrid;
use zarrs_data_type::{DataType, FillValue};
use zarrs_metadata::ChunkShape;
use zarrs_plugin::{MaybeSend, MaybeSync};
use zarrs_storage::byte_range::ByteRange;

use super::decode::{DecodeRequest, TaskTarget, place_fill_value, whole_chunk_hint};
use super::source::ByteSource;
use super::task::{Outcome, Reads, Task, TaskValue};
use crate::{
    ArrayBytes, ArrayToBytesCodecTraits, CodecError, CodecOptions, InvalidNumberOfElementsError,
    decode_into_array_bytes_target,
};

/// Reusable prepared state for repeated partial decodes of one chunk.
///
/// Examples include a parsed container/subchunk index, decompressed chunk bytes in memory,
/// a cached decoded array, or a known-missing chunk.
pub trait PreparedDecoder: core::fmt::Debug + MaybeSend + MaybeSync {
    /// Plan a partial decode against this prepared decoder.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `request` is incompatible with the chunk shape or planning fails.
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError>;

    /// Return whether the underlying chunk exists, if already known from preparation.
    ///
    /// Returns `None` when existence cannot be determined without external I/O.
    fn exists(&self) -> Option<bool>;

    /// Return the approximate number of bytes retained in memory by this prepared decoder.
    fn size_held(&self) -> usize;

    /// Returns `true` if [`plan_decode`](Self::plan_decode) may still issue reads against an
    /// external byte source.
    ///
    /// Prepared decoders that have already materialized all chunk state in memory (or established
    /// that the chunk is missing) return `false`, allowing drivers to release external storage
    /// handles after preparation.
    fn needs_external_io(&self) -> bool {
        true
    }

    /// Return the chunk-local subchunk grid hierarchy ordered from outermost to innermost.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the local grid hierarchy cannot be resolved.
    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        Ok(Vec::new())
    }
}

/// Result of [`ArrayToBytesCodecTraits::prepare_decode`].
#[derive(Debug)]
pub enum PrepareDecode {
    /// Prepared immediately with zero I/O.
    Ready(Arc<dyn PreparedDecoder>),
    /// A sans-I/O [`Task`] whose terminal value is [`TaskValue::Prepared`].
    Plan(Task<'static>),
}

/// A [`PreparedDecoder`] that delegates each partial decode to a codec over a [`ByteSource`].
#[derive(Debug)]
pub struct SourceDecoder {
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'static>,
    shape: ChunkShape,
}

impl SourceDecoder {
    /// Construct a [`SourceDecoder`] delegating to `codec` over `source` for chunks of `shape`.
    #[must_use]
    pub fn new(
        codec: Arc<dyn ArrayToBytesCodecTraits>,
        source: ByteSource<'static>,
        shape: &[NonZeroU64],
    ) -> Self {
        Self {
            codec,
            source,
            shape: shape.to_vec(),
        }
    }
}

impl PreparedDecoder for SourceDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        self.codec
            .clone()
            .plan_decode(self.source.clone(), &self.shape, request, options)
    }

    fn exists(&self) -> Option<bool> {
        if self.source.is_external() {
            None
        } else {
            Some(true)
        }
    }

    fn size_held(&self) -> usize {
        self.source.size_held()
    }

    fn needs_external_io(&self) -> bool {
        self.source.is_external()
    }
}

/// A [`PreparedDecoder`] for a chunk known to be absent from storage.
#[derive(Debug)]
pub struct MissingDecoder {
    data_type: DataType,
    fill_value: Option<FillValue>,
    shape: ChunkShape,
}

impl MissingDecoder {
    /// Construct a [`MissingDecoder`] for a missing chunk of `shape` and `data_type`.
    #[must_use]
    pub fn new(data_type: DataType, fill_value: Option<FillValue>, shape: &[NonZeroU64]) -> Self {
        Self {
            data_type,
            fill_value,
            shape: shape.to_vec(),
        }
    }
}

impl PreparedDecoder for MissingDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        _options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.indexer.validate(&self.shape)?;
        let fill_value = self
            .fill_value
            .as_ref()
            .ok_or(CodecError::UndefinedFillValue)?;
        Ok(Task::ready(place_fill_value(
            &self.data_type,
            fill_value,
            request,
        )?))
    }

    fn exists(&self) -> Option<bool> {
        Some(false)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn needs_external_io(&self) -> bool {
        false
    }
}

/// A [`PreparedDecoder`] backed by an already-decoded chunk in memory.
#[derive(Debug)]
pub struct DecodedDecoder {
    bytes: ArrayBytes<'static>,
    shape: ChunkShape,
    data_type: DataType,
    local_subchunk_grids: Vec<Option<ChunkGrid>>,
}

impl DecodedDecoder {
    /// Construct a [`DecodedDecoder`] holding `bytes` for a chunk of `shape` and `data_type`.
    #[must_use]
    pub fn new(bytes: ArrayBytes<'static>, shape: &[NonZeroU64], data_type: DataType) -> Self {
        Self {
            bytes,
            shape: shape.to_vec(),
            data_type,
            local_subchunk_grids: Vec::new(),
        }
    }

    /// Attach chunk-local subchunk grids to this decoded chunk.
    #[must_use]
    pub fn with_local_subchunk_grids(mut self, grids: Vec<Option<ChunkGrid>>) -> Self {
        self.local_subchunk_grids = grids;
        self
    }
}

impl PreparedDecoder for DecodedDecoder {
    fn plan_decode<'a>(
        self: Arc<Self>,
        request: DecodeRequest<'a>,
        _options: &CodecOptions,
    ) -> Result<Task<'a>, CodecError> {
        request.indexer.validate(&self.shape)?;
        let whole = request.indexer.is_whole(&self.shape);
        let DecodeRequest { indexer, target } = request;
        let indexer = indexer.as_indexer();
        let shape_u64 = bytemuck::must_cast_slice(&self.shape);
        match target {
            TaskTarget::Into(mut target) => {
                if target.num_elements() != indexer.len() {
                    return Err(InvalidNumberOfElementsError::new(
                        target.num_elements(),
                        indexer.len(),
                    )
                    .into());
                }
                if whole {
                    decode_into_array_bytes_target(&self.bytes, &mut target)?;
                } else if let Some(subset) = indexer.as_array_subset() {
                    let runs = subset.contiguous_linearised_indices(shape_u64)?;
                    self.bytes.extract_runs_into(&runs, &mut target)?;
                } else {
                    let extracted =
                        self.bytes
                            .extract_array_subset(indexer, shape_u64, &self.data_type)?;
                    decode_into_array_bytes_target(&extracted, &mut target)?;
                }
                Ok(Task::done())
            }
            TaskTarget::Value => {
                let bytes = if whole {
                    self.bytes.clone()
                } else {
                    self.bytes
                        .extract_array_subset(indexer, shape_u64, &self.data_type)?
                        .into_owned()
                };
                Ok(Task::value(TaskValue::Array(bytes)))
            }
        }
    }

    fn exists(&self) -> Option<bool> {
        Some(true)
    }

    fn size_held(&self) -> usize {
        self.bytes.size()
    }

    fn needs_external_io(&self) -> bool {
        false
    }

    fn local_subchunk_grids(&self) -> Result<Vec<Option<ChunkGrid>>, CodecError> {
        Ok(self.local_subchunk_grids.clone())
    }
}

/// Default preparation plan: read and decode the entire chunk once into a [`DecodedDecoder`],
/// or return a [`MissingDecoder`] if the chunk does not exist.
///
/// # Errors
/// Returns a [`CodecError`] if planning fails.
pub fn prepare_decode_default(
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    source: ByteSource<'static>,
    shape: &[NonZeroU64],
    options: &CodecOptions,
) -> Result<PrepareDecode, CodecError> {
    let shape_owned: ChunkShape = shape.to_vec();
    let hint = whole_chunk_hint(&*codec, shape);
    let options = *options;
    let task = Task::read(
        source,
        [ByteRange::FromStart(0, None)],
        move |reads, ctx| {
            let Reads::Present { mut slices, .. } = reads else {
                let prepared: Arc<dyn PreparedDecoder> = Arc::new(MissingDecoder::new(
                    codec.data_type().clone(),
                    codec.fill_value().cloned(),
                    &shape_owned,
                ));
                return Ok(Outcome::Value(TaskValue::Prepared(prepared)));
            };
            let raw = slices.pop().ok_or_else(|| {
                CodecError::Other("expected whole-chunk read slice for prepare_decode".to_string())
            })?;
            let decoded = codec
                .decode(raw, &shape_owned, &options, ctx.resources())?
                .into_owned();
            let prepared: Arc<dyn PreparedDecoder> = Arc::new(DecodedDecoder::new(
                decoded,
                &shape_owned,
                codec.data_type().clone(),
            ));
            Ok(Outcome::Value(TaskValue::Prepared(prepared)))
        },
    )
    .with_hint(hint);
    Ok(PrepareDecode::Plan(task))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{PlanIndexer, TaskStep};
    use crate::{ArrayBytesFixedDisjointView, ArrayBytesTarget};
    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs_chunk_grid::ArraySubset;
    use zarrs_data_type::{
        DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits, FixedDataTypeTraits,
    };

    #[derive(Debug)]
    struct TestU16DataType;

    zarrs_plugin::impl_extension_aliases!(TestU16DataType, v3: "test_u16");

    impl DataTypeTraits for TestU16DataType {
        fn into_data_type(self: Arc<Self>) -> DataType {
            DataType::Fixed(self)
        }

        fn configuration(
            &self,
            _version: zarrs_plugin::ZarrVersion,
        ) -> zarrs_metadata::Configuration {
            zarrs_metadata::Configuration::default()
        }

        fn fill_value(
            &self,
            metadata: &zarrs_metadata::FillValueMetadata,
            _version: zarrs_plugin::ZarrVersion,
        ) -> Result<FillValue, DataTypeFillValueMetadataError> {
            metadata
                .as_bytes()
                .filter(|bytes| bytes.len() == 2)
                .map(FillValue::new)
                .ok_or(DataTypeFillValueMetadataError)
        }

        fn metadata_fill_value(
            &self,
            fill_value: &FillValue,
        ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
            (fill_value.size() == 2)
                .then(|| fill_value.as_ne_bytes().to_vec().into())
                .ok_or(DataTypeFillValueError)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl FixedDataTypeTraits for TestU16DataType {
        fn size(&self) -> usize {
            2
        }
    }

    fn test_u16_dtype() -> DataType {
        DataType::Fixed(Arc::new(TestU16DataType))
    }

    #[test]
    fn missing_decoder_fill_and_undefined() {
        let shape = [NonZeroU64::new(4).unwrap()];
        let subset = ArraySubset::new_with_ranges(&[1..3]);
        let missing = Arc::new(MissingDecoder::new(
            test_u16_dtype(),
            Some(FillValue::from(42u16)),
            &shape,
        ));
        assert_eq!(missing.exists(), Some(false));
        assert_eq!(missing.size_held(), 0);
        assert!(!missing.needs_external_io());

        let task = missing
            .plan_decode(
                DecodeRequest {
                    indexer: PlanIndexer::Borrowed(&subset),
                    target: TaskTarget::Value,
                },
                &CodecOptions::default(),
            )
            .unwrap();
        let TaskStep::Ready(Outcome::Value(TaskValue::Array(bytes))) = task.into_step() else {
            panic!("expected immediate array value");
        };
        assert_eq!(
            bytemuck::cast_slice::<u8, u16>(&bytes.into_fixed().unwrap()),
            &[42u16, 42u16]
        );

        let undef = Arc::new(MissingDecoder::new(test_u16_dtype(), None, &shape));
        assert!(matches!(
            undef.plan_decode(
                DecodeRequest {
                    indexer: PlanIndexer::Borrowed(&subset),
                    target: TaskTarget::Value,
                },
                &CodecOptions::default(),
            ),
            Err(CodecError::UndefinedFillValue)
        ));
    }

    #[test]
    fn decoded_decoder_value_and_into() {
        let shape = [NonZeroU64::new(2).unwrap(), NonZeroU64::new(3).unwrap()];
        let data: Vec<u16> = vec![10, 11, 12, 20, 21, 22];
        let raw = bytemuck::cast_slice::<u16, u8>(&data).to_vec();
        let decoder = Arc::new(DecodedDecoder::new(
            ArrayBytes::from(raw),
            &shape,
            test_u16_dtype(),
        ));
        assert_eq!(decoder.exists(), Some(true));
        assert_eq!(decoder.size_held(), 12);
        assert!(!decoder.needs_external_io());

        let subset = ArraySubset::new_with_ranges(&[0..2, 1..3]);
        let task = decoder
            .clone()
            .plan_decode(
                DecodeRequest {
                    indexer: PlanIndexer::Borrowed(&subset),
                    target: TaskTarget::Value,
                },
                &CodecOptions::default(),
            )
            .unwrap();
        let TaskStep::Ready(Outcome::Value(TaskValue::Array(bytes))) = task.into_step() else {
            panic!("expected immediate array value");
        };
        assert_eq!(
            bytemuck::cast_slice::<u8, u16>(&bytes.into_fixed().unwrap()),
            &[11u16, 12, 21, 22]
        );

        let mut out = vec![0u16; 4];
        {
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(bytemuck::cast_slice_mut::<u16, u8>(&mut out)),
                    2,
                    &[2, 2],
                    ArraySubset::new_with_ranges(&[0..2, 0..2]),
                )
                .unwrap()
            };
            let task = decoder
                .plan_decode(
                    DecodeRequest {
                        indexer: PlanIndexer::Borrowed(&subset),
                        target: TaskTarget::Into(ArrayBytesTarget::Fixed(view)),
                    },
                    &CodecOptions::default(),
                )
                .unwrap();
            assert!(matches!(
                task.into_step(),
                TaskStep::Ready(Outcome::Value(TaskValue::None))
            ));
        }
        assert_eq!(out, vec![11, 12, 21, 22]);
    }
}
