use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_chunk_grid::{
    ChunkGridTraits, IncompatibleDimensionalityError, ravel_indices, unravel_index,
};
use zarrs_codec::stream::{
    BytePayload, IncrementalEncoder, PlannedSubchunk, StreamCapabilities, StreamEnd, SubchunkPlan,
};
use zarrs_codec::{
    ArrayBytes, ArrayCodecTraits, ArrayToBytesCodecTraits, CodecError, CodecOptions,
    ComputeResources, EncodedSubchunk, RecommendedConcurrency,
};
use zarrs_metadata::ChunkShape;

use super::sharding_codec::{ShardingCodecBound, subchunk_order_iterator};
use super::{
    ShardingIndexLocation, SubchunkWriteOrder, shard_index_out_of_bounds,
    validate_subchunk_encoded_size,
};
use crate::array::ChunkShapeTraits;
use crate::array::chunk_grid::RegularBoundedChunkGrid;

/// Pure sans-I/O incremental encoder for [`ShardingCodecBound`].
#[derive(Debug)]
pub(super) struct ShardingIncrementalEncoder {
    codec: Arc<ShardingCodecBound>,
    subchunk_grid: RegularBoundedChunkGrid,
    index_shape: ChunkShape,
    prefix_len: usize,
    data_start: u64,
    num_chunks: usize,
    /// Whether every subchunk has the full subchunk shape, i.e. the shard shape is a multiple of it.
    uniform_subchunk_shape: bool,
    options: CodecOptions,
    shard_index: Vec<u64>,
    recorded: Vec<bool>,
    has_stored_subchunks: bool,
}

impl ShardingIncrementalEncoder {
    pub(super) fn create(
        codec: Arc<ShardingCodecBound>,
        shape: &[NonZeroU64],
        capabilities: StreamCapabilities,
        options: &CodecOptions,
    ) -> Result<Option<Box<dyn IncrementalEncoder>>, CodecError> {
        let layout = codec.encode_layout(shape, &codec.subchunk_shape)?;
        let (prefix_len, data_start) = match codec.index_location {
            ShardingIndexLocation::End => (0usize, 0u64),
            ShardingIndexLocation::Start => {
                if !capabilities
                    .patch
                    .supports_range(0, layout.index_encoded_size)
                {
                    return Ok(None);
                }
                let prefix_len = usize::try_from(layout.index_encoded_size).map_err(|_| {
                    CodecError::Other(
                        "shard index encoded size exceeds platform addressable memory".to_string(),
                    )
                })?;
                (prefix_len, layout.index_encoded_size)
            }
        };

        let uniform_subchunk_shape = shape
            .iter()
            .zip(&codec.subchunk_shape)
            .all(|(s, sub)| s.get().is_multiple_of(sub.get()));
        let shard_index = vec![u64::MAX; layout.index_shape.num_elements_usize()];
        let recorded = vec![false; layout.num_chunks];

        Ok(Some(Box::new(Self {
            codec,
            subchunk_grid: layout.subchunk_grid,
            index_shape: layout.index_shape,
            prefix_len,
            data_start,
            num_chunks: layout.num_chunks,
            uniform_subchunk_shape,
            options: *options,
            shard_index,
            recorded,
            has_stored_subchunks: false,
        })))
    }

    fn subchunk_out_of_bounds(&self, subchunk_indices: &[u64]) -> CodecError {
        CodecError::Other(format!(
            "subchunk indices {subchunk_indices:?} are out of bounds for chunks per shard {:?}",
            self.subchunk_grid.grid_shape()
        ))
    }

    fn validate_subchunk_indices(&self, subchunk_indices: &[u64]) -> Result<(), CodecError> {
        let grid_shape = self.subchunk_grid.grid_shape();
        if subchunk_indices.len() != grid_shape.len() {
            return Err(IncompatibleDimensionalityError::new(
                subchunk_indices.len(),
                grid_shape.len(),
            )
            .into());
        }
        if subchunk_indices
            .iter()
            .zip(grid_shape)
            .any(|(&idx, &limit)| idx >= limit)
        {
            return Err(self.subchunk_out_of_bounds(subchunk_indices));
        }
        Ok(())
    }

    fn ravel_subchunk_indices(&self, subchunk_indices: &[u64]) -> Result<usize, CodecError> {
        let grid_shape = self.subchunk_grid.grid_shape();
        if subchunk_indices.len() != grid_shape.len() {
            return Err(IncompatibleDimensionalityError::new(
                subchunk_indices.len(),
                grid_shape.len(),
            )
            .into());
        }
        let raveled = ravel_indices(subchunk_indices, grid_shape).ok_or_else(|| {
            CodecError::Other(format!(
                "subchunk indices {subchunk_indices:?} are out of bounds for chunks per shard {grid_shape:?}"
            ))
        })?;
        usize::try_from(raveled).map_err(|_| shard_index_out_of_bounds())
    }
}

impl IncrementalEncoder for ShardingIncrementalEncoder {
    fn prefix(&self) -> Option<BytePayload<'static>> {
        if self.prefix_len > 0 {
            Some(BytePayload::Single(vec![0u8; self.prefix_len].into()))
        } else {
            None
        }
    }

    fn subchunk_shape(&self, subchunk_indices: &[u64]) -> Result<ChunkShape, CodecError> {
        self.validate_subchunk_indices(subchunk_indices)?;
        if self.uniform_subchunk_shape {
            return Ok(self.codec.subchunk_shape.clone());
        }
        // Edge subchunks are clipped to the shard
        let array_shape = self.subchunk_grid.array_shape();
        subchunk_indices
            .iter()
            .zip(self.codec.subchunk_shape.iter().zip(array_shape))
            .map(|(&idx, (&sub, &dim))| {
                idx.checked_mul(sub.get())
                    .and_then(|start| dim.checked_sub(start))
                    .and_then(|remaining| NonZeroU64::new(sub.get().min(remaining)))
                    .ok_or_else(|| self.subchunk_out_of_bounds(subchunk_indices))
            })
            .collect()
    }

    fn subchunk_plan(&self) -> Option<SubchunkPlan> {
        let order = self.codec.options.subchunk_write_order();
        let grid_shape = self.subchunk_grid.grid_shape();
        let array_shape = self.subchunk_grid.array_shape();
        let subchunk_shape = &self.codec.subchunk_shape;
        let uniform = self.uniform_subchunk_shape;
        // Reused across subchunks, as the subsets are built from them
        let mut start = vec![0u64; grid_shape.len()];
        let mut shape = vec![0u64; grid_shape.len()];
        let make_planned = |chunk_index: usize| -> Option<PlannedSubchunk> {
            let indices = unravel_index(chunk_index as u64, grid_shape)?;
            for ((start, shape), (&idx, (&sub, &dim))) in start
                .iter_mut()
                .zip(shape.iter_mut())
                .zip(indices.iter().zip(subchunk_shape.iter().zip(array_shape)))
            {
                *start = idx.checked_mul(sub.get())?;
                *shape = if uniform {
                    sub.get()
                } else {
                    sub.get().min(dim.checked_sub(*start)?)
                };
            }
            let subset =
                zarrs_chunk_grid::ArraySubset::new_with_start_shape(&start, &shape).ok()?;
            Some(PlannedSubchunk { indices, subset })
        };
        // C and lexicographic orders are the linear chunk order, so only the others need the order iterator
        let subchunks = match order {
            SubchunkWriteOrder::C
            | SubchunkWriteOrder::Lexicographic
            | SubchunkWriteOrder::Unordered => (0..self.num_chunks)
                .map(make_planned)
                .collect::<Option<Vec<_>>>()?,
            SubchunkWriteOrder::Colexicographic | SubchunkWriteOrder::Morton => {
                subchunk_order_iterator(order, self.num_chunks, &self.subchunk_grid)
                    .into_iter()
                    .map(make_planned)
                    .collect::<Option<Vec<_>>>()?
            }
        };
        let ordered = !matches!(order, SubchunkWriteOrder::Unordered);
        Some(SubchunkPlan::new(subchunks, ordered))
    }

    fn recommended_subchunk_concurrency(&self) -> Result<RecommendedConcurrency, CodecError> {
        self.codec
            .inner_codecs
            .recommended_concurrency(&self.codec.subchunk_shape)
    }

    fn encode_subchunk(
        &self,
        subchunk_indices: &[u64],
        bytes: ArrayBytes<'_>,
        resources: &ComputeResources,
    ) -> Result<Option<BytePayload<'static>>, CodecError> {
        let clipped_shape;
        let subchunk_shape: &[NonZeroU64] = if self.uniform_subchunk_shape {
            self.validate_subchunk_indices(subchunk_indices)?;
            &self.codec.subchunk_shape
        } else {
            clipped_shape = self.subchunk_shape(subchunk_indices)?;
            &clipped_shape
        };
        bytes.validate(subchunk_shape.num_elements_u64(), self.codec.data_type())?;
        if bytes.is_fill_value(&self.codec.fill_value) {
            return Ok(None);
        }
        self.codec
            .inner_codecs
            .encode_payload(bytes, subchunk_shape, &self.options, resources)
            .map(|payload| Some(payload.into_static()))
    }

    fn validate_encoded_subchunk(
        &self,
        subchunk_indices: &[u64],
        encoded: &EncodedSubchunk,
    ) -> Result<(), CodecError> {
        let idx = self.ravel_subchunk_indices(subchunk_indices)?;
        if self.recorded[idx] {
            return Err(CodecError::Other(format!(
                "subchunk {subchunk_indices:?} has already been written"
            )));
        }
        let expected_shape = self.subchunk_shape(subchunk_indices)?;
        if encoded.shape() != expected_shape.as_slice() {
            return Err(CodecError::Other(format!(
                "encoded subchunk shape {:?} does not match expected subchunk shape {expected_shape:?}",
                encoded.shape(),
            )));
        }
        validate_subchunk_encoded_size(
            &self.codec.inner_codecs,
            &expected_shape,
            encoded.bytes().len() as u64,
        )?;
        Ok(())
    }

    fn record_subchunk(
        &mut self,
        subchunk_indices: &[u64],
        span: Option<(u64, u64)>,
    ) -> Result<(), CodecError> {
        let idx = self.ravel_subchunk_indices(subchunk_indices)?;
        if self.recorded[idx] {
            return Err(CodecError::Other(format!(
                "subchunk {subchunk_indices:?} has already been written"
            )));
        }
        if let Some((offset, byte_len)) = span {
            let is_sentinel = offset == u64::MAX && byte_len == u64::MAX;
            let overflows = offset.checked_add(byte_len).is_none();
            let overlaps_prefix = offset < self.data_start;
            if is_sentinel || overflows || overlaps_prefix {
                return Err(shard_index_out_of_bounds());
            }
            self.shard_index[idx * 2] = offset;
            self.shard_index[idx * 2 + 1] = byte_len;
            self.has_stored_subchunks = true;
        }
        self.recorded[idx] = true;
        Ok(())
    }

    fn finish(
        self: Box<Self>,
        resources: &ComputeResources,
    ) -> Result<StreamEnd<'static>, CodecError> {
        if !self.has_stored_subchunks && !self.options.store_empty_chunks() {
            return Ok(StreamEnd::erase());
        }
        let encoded_index = self.codec.encode_shard_index(
            self.shard_index,
            &self.index_shape,
            &self.options,
            resources,
        )?;
        Ok(match self.codec.index_location {
            ShardingIndexLocation::End => {
                StreamEnd::default().with_suffix(Some(BytePayload::Single(encoded_index)))
            }
            ShardingIndexLocation::Start => {
                StreamEnd::default().with_patches(vec![(0, encoded_index)])
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::codec::{BytesCodec, CodecChain, ShardingCodecBuilder, ShardingCodecOptions};
    use crate::array::{FillValue, data_type, transmute_to_bytes_vec};
    use zarrs_codec::stream::PatchSupport;
    use zarrs_codec::{
        ArrayToBytesCodecTraits, CodecSpecificOptions, UnboundArrayToBytesCodecTraits,
    };

    /// Drive an [`IncrementalEncoder`] in memory, returning `None` if `erase_instead`.
    fn drive_incremental(
        mut encoder: Box<dyn IncrementalEncoder>,
        subchunks: &[(&[u64], ArrayBytes<'_>)],
        resources: &ComputeResources,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let mut out = Vec::new();
        if let Some(prefix) = encoder.prefix() {
            out.extend_from_slice(&prefix.into_contiguous());
        }
        let align = encoder.part_alignment().max(1);
        for (indices, bytes) in subchunks {
            if let Some(payload) = encoder.encode_subchunk(indices, bytes.clone(), resources)? {
                let rem = (out.len() as u64) % align;
                if rem != 0 {
                    out.resize(out.len() + usize::try_from(align - rem).unwrap(), 0);
                }
                let offset = out.len() as u64;
                let byte_len = payload.len() as u64;
                encoder.record_subchunk(indices, Some((offset, byte_len)))?;
                for slice in payload.slices() {
                    out.extend_from_slice(slice);
                }
            } else {
                encoder.record_subchunk(indices, None)?;
            }
        }
        let end = encoder.finish(resources)?;
        if end.erase_instead {
            return Ok(None);
        }
        if let Some(suffix) = end.suffix {
            for slice in suffix.slices() {
                out.extend_from_slice(slice);
            }
        }
        for (offset, patch) in end.patches {
            let start = usize::try_from(offset).unwrap();
            let end_idx = start + patch.len();
            out[start..end_idx].copy_from_slice(&patch);
        }
        Ok(Some(out))
    }

    fn build_bound_sharding(
        subchunk_shape: Vec<NonZeroU64>,
        location: ShardingIndexLocation,
        order: SubchunkWriteOrder,
        compressed: bool,
    ) -> Arc<ShardingCodecBound> {
        let mut builder = ShardingCodecBuilder::new(subchunk_shape, &data_type::uint16());
        builder
            .index_location(location)
            .array_to_bytes_codec(Arc::new(BytesCodec::little()));
        #[cfg(feature = "zstd")]
        if compressed {
            builder.bytes_to_bytes_codecs(vec![Arc::new(crate::array::codec::ZstdCodec::new(
                0, false,
            ))]);
        }
        #[cfg(not(feature = "zstd"))]
        let _ = compressed;

        let bound = builder
            .build_arc()
            .with_context(
                data_type::uint16(),
                Some(FillValue::from(7u16)),
                &CodecSpecificOptions::default()
                    .with_option(ShardingCodecOptions::default().with_subchunk_write_order(order)),
            )
            .unwrap();
        let concrete = bound.as_any().downcast_ref::<ShardingCodecBound>().unwrap();
        Arc::new(concrete.clone())
    }

    #[test]
    fn incremental_deterministic_orders_byte_identical_to_encode() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        // Non-divisible 2D shard shape (10x9 with 3x4 subchunks -> 4x3 subchunks)
        let shard_shape = [nz(10), nz(9)];
        let subchunk_shape = vec![nz(3), nz(4)];
        let shard_shape_u64 = [10u64, 9u64];
        // First 3 rows are fill value so the top row of subchunks is omitted.
        let data: Vec<u16> = (0..90u16)
            .map(|i| if i < 27 { 7 } else { i + 10 })
            .collect();
        let shard_bytes = ArrayBytes::new_flen(transmute_to_bytes_vec(data));
        let options = CodecOptions::default();
        let resources = ComputeResources::default();

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            for order in [
                #[allow(deprecated)]
                SubchunkWriteOrder::C,
                SubchunkWriteOrder::Lexicographic,
                SubchunkWriteOrder::Colexicographic,
                SubchunkWriteOrder::Morton,
            ] {
                for compressed in [false, true] {
                    let codec =
                        build_bound_sharding(subchunk_shape.clone(), location, order, compressed);
                    let expected = codec
                        .encode(shard_bytes.clone(), &shard_shape, &options, &resources)
                        .unwrap();

                    let caps = StreamCapabilities::default().with_patch(PatchSupport::Anywhere);
                    let encoder = codec
                        .clone()
                        .create_incremental_encoder(&shard_shape, caps, &options)
                        .unwrap()
                        .expect("incremental encoder supported");
                    let plan = encoder.subchunk_plan().expect("subchunk plan");
                    assert!(plan.ordered);

                    let extracted: Vec<(zarrs_chunk_grid::ArrayIndices, ArrayBytes<'_>)> = plan
                        .subchunks
                        .iter()
                        .map(|sub| {
                            let bytes = shard_bytes
                                .extract_array_subset(
                                    &sub.subset,
                                    &shard_shape_u64,
                                    &data_type::uint16(),
                                )
                                .unwrap();
                            (sub.indices.clone(), bytes)
                        })
                        .collect();
                    let pairs: Vec<(&[u64], ArrayBytes<'_>)> = extracted
                        .iter()
                        .map(|(idx, b)| (idx.as_slice(), b.clone()))
                        .collect();

                    let actual = drive_incremental(encoder, &pairs, &resources)
                        .unwrap()
                        .expect("non-empty shard");
                    assert_eq!(
                        actual,
                        expected.as_slice(),
                        "location={location:?} order={order:?} compressed={compressed}"
                    );
                }
            }
        }
    }

    #[test]
    fn incremental_arbitrary_and_partial_write_order_decodes() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        let shard_shape = [nz(6), nz(6)];
        let subchunk_shape = vec![nz(3), nz(3)];
        let options = CodecOptions::default();
        let resources = ComputeResources::default();

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let codec = build_bound_sharding(
                subchunk_shape.clone(),
                location,
                SubchunkWriteOrder::Unordered,
                true,
            );
            let caps = StreamCapabilities::default().with_patch(PatchSupport::Anywhere);
            let encoder = codec
                .clone()
                .create_incremental_encoder(&shard_shape, caps, &options)
                .unwrap()
                .unwrap();
            let plan = encoder.subchunk_plan().unwrap();
            assert!(!plan.ordered);

            // Write only subchunks [1, 1] and [0, 1] in reverse order; omit [0, 0] and [1, 0].
            let s11 = ArrayBytes::new_flen(transmute_to_bytes_vec(vec![11u16; 9]));
            let s01 = ArrayBytes::new_flen(transmute_to_bytes_vec(vec![1u16; 9]));
            let encoded = drive_incremental(
                encoder,
                &[(&[1, 1][..], s11), (&[0, 1][..], s01)],
                &resources,
            )
            .unwrap()
            .unwrap();

            let decoded = codec
                .decode(encoded.into(), &shard_shape, &options, &resources)
                .unwrap();
            let decoded_vals: Vec<u16> =
                bytemuck::pod_collect_to_vec(&decoded.into_fixed().unwrap());
            let mut expected = vec![7u16; 36];
            for r in 0..3 {
                for c in 3..6 {
                    expected[r * 6 + c] = 1;
                }
            }
            for r in 3..6 {
                for c in 3..6 {
                    expected[r * 6 + c] = 11;
                }
            }
            assert_eq!(decoded_vals, expected);
        }
    }

    #[test]
    fn incremental_patch_capability_gating_for_start_index() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        let shard_shape = [nz(4), nz(4)];
        let subchunk_shape = vec![nz(2), nz(2)];
        let options = CodecOptions::default();

        // 2x2 subchunks -> 4 entries * 16 bytes = 64 bytes + 4 bytes crc32c = 68 bytes.
        let expected_index_size = 68u64;

        let start_codec = build_bound_sharding(
            subchunk_shape.clone(),
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        // Unsupported -> None
        assert!(
            start_codec
                .clone()
                .create_incremental_encoder(
                    &shard_shape,
                    StreamCapabilities::default().with_patch(PatchSupport::Unsupported),
                    &options,
                )
                .unwrap()
                .is_none()
        );
        // Prefix too small -> None
        assert!(
            start_codec
                .clone()
                .create_incremental_encoder(
                    &shard_shape,
                    StreamCapabilities::default()
                        .with_patch(PatchSupport::Prefix(expected_index_size - 1)),
                    &options,
                )
                .unwrap()
                .is_none()
        );
        // Prefix exact fit -> Some
        let enc = start_codec
            .clone()
            .create_incremental_encoder(
                &shard_shape,
                StreamCapabilities::default().with_patch(PatchSupport::Prefix(expected_index_size)),
                &options,
            )
            .unwrap()
            .expect("exact prefix covers start index");
        assert_eq!(
            enc.prefix().unwrap().len(),
            usize::try_from(expected_index_size).unwrap()
        );

        // End index always supported even with PatchSupport::Unsupported
        let end_codec = build_bound_sharding(
            subchunk_shape,
            ShardingIndexLocation::End,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let enc = end_codec
            .create_incremental_encoder(
                &shard_shape,
                StreamCapabilities::default().with_patch(PatchSupport::Unsupported),
                &options,
            )
            .unwrap()
            .expect("end index does not require patching");
        assert!(enc.prefix().is_none());
    }

    #[test]
    fn incremental_rejects_duplicate_out_of_bounds_and_invalid_spans() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        let shard_shape = [nz(4), nz(4)];
        let subchunk_shape = vec![nz(2), nz(2)];
        let options = CodecOptions::default();
        let resources = ComputeResources::default();
        let codec = build_bound_sharding(
            subchunk_shape,
            ShardingIndexLocation::Start,
            SubchunkWriteOrder::Lexicographic,
            false,
        );
        let caps = StreamCapabilities::default().with_patch(PatchSupport::Anywhere);

        let mut enc = codec
            .clone()
            .create_incremental_encoder(&shard_shape, caps, &options)
            .unwrap()
            .unwrap();
        let prefix_len = enc.prefix().unwrap().len() as u64;

        // Out-of-bounds and wrong dimensionality
        assert!(enc.subchunk_shape(&[2, 0]).is_err());
        assert!(enc.subchunk_shape(&[0]).is_err());
        assert!(enc.record_subchunk(&[2, 0], None).is_err());
        assert!(enc.record_subchunk(&[0], None).is_err());

        // Span overlapping start index or overflowing or sentinel
        assert!(enc.record_subchunk(&[0, 0], Some((0, 8))).is_err());
        assert!(
            enc.record_subchunk(&[0, 0], Some((u64::MAX - 1, 2)))
                .is_err()
        );
        assert!(
            enc.record_subchunk(&[0, 0], Some((u64::MAX, u64::MAX)))
                .is_err()
        );

        // Duplicate after non-empty write
        enc.record_subchunk(&[0, 0], Some((prefix_len, 8))).unwrap();
        assert!(
            enc.record_subchunk(&[0, 0], Some((prefix_len + 8, 8)))
                .is_err()
        );
        assert!(enc.record_subchunk(&[0, 0], None).is_err());

        // Duplicate after omitted (fill-value) write
        enc.record_subchunk(&[0, 1], None).unwrap();
        assert!(enc.record_subchunk(&[0, 1], None).is_err());
        assert!(
            enc.record_subchunk(&[0, 1], Some((prefix_len + 8, 8)))
                .is_err()
        );

        // Invalid element length on encode_subchunk
        let wrong_len = ArrayBytes::new_flen(vec![0u8; 2]);
        assert!(enc.encode_subchunk(&[1, 0], wrong_len, &resources).is_err());
    }

    #[test]
    fn incremental_all_omitted_erase_vs_store_empty() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        let shard_shape = [nz(4), nz(4)];
        let subchunk_shape = vec![nz(2), nz(2)];
        let resources = ComputeResources::default();
        let fill_subchunk = ArrayBytes::new_flen(transmute_to_bytes_vec(vec![7u16; 4]));
        let fill_shard = ArrayBytes::new_flen(transmute_to_bytes_vec(vec![7u16; 16]));

        for location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let codec = build_bound_sharding(
                subchunk_shape.clone(),
                location,
                SubchunkWriteOrder::Lexicographic,
                false,
            );
            let caps = StreamCapabilities::default().with_patch(PatchSupport::Anywhere);

            // Default (!store_empty_chunks): all-omitted -> erase_instead
            let opts_erase = CodecOptions::default();
            let enc = codec
                .clone()
                .create_incremental_encoder(&shard_shape, caps, &opts_erase)
                .unwrap()
                .unwrap();
            let res = drive_incremental(enc, &[(&[0, 0][..], fill_subchunk.clone())], &resources)
                .unwrap();
            assert!(res.is_none());

            // Zero writes at all -> erase_instead
            let enc = codec
                .clone()
                .create_incremental_encoder(&shard_shape, caps, &opts_erase)
                .unwrap()
                .unwrap();
            assert!(drive_incremental(enc, &[], &resources).unwrap().is_none());

            // store_empty_chunks == true -> byte-identical index-only shard
            let opts_store = CodecOptions::default().with_store_empty_chunks(true);
            let expected = codec
                .encode(fill_shard.clone(), &shard_shape, &opts_store, &resources)
                .unwrap();
            let enc = codec
                .clone()
                .create_incremental_encoder(&shard_shape, caps, &opts_store)
                .unwrap()
                .unwrap();
            let actual =
                drive_incremental(enc, &[(&[0, 0][..], fill_subchunk.clone())], &resources)
                    .unwrap()
                    .expect("store_empty_chunks keeps index-only shard");
            assert_eq!(actual, expected.as_slice());
        }
    }

    #[test]
    fn codec_chain_forwards_incremental_encoder_only_without_outer_codecs() {
        let nz = |v: u64| NonZeroU64::new(v).unwrap();
        let shard_shape = [nz(4), nz(4)];
        let sharding =
            ShardingCodecBuilder::new(vec![nz(2), nz(2)], &data_type::uint8()).build_arc();
        let caps = StreamCapabilities::default().with_patch(PatchSupport::Anywhere);
        let options = CodecOptions::default();

        // Bare sharding chain forwards
        let chain = CodecChain::new(vec![], sharding.clone(), vec![])
            .with_context(
                data_type::uint8(),
                Some(FillValue::from(0u8)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        assert!(
            chain
                .create_incremental_encoder(&shard_shape, caps, &options)
                .unwrap()
                .is_some()
        );

        // With rectangular array-to-array codec -> Some
        let a2a_chain = CodecChain::new(
            vec![Arc::new(crate::array::codec::ReshapeCodec::new(
                crate::metadata_ext::codec::reshape::ReshapeShape::new(vec![
                    crate::metadata_ext::codec::reshape::ReshapeDim::Size(nz(4)),
                    crate::metadata_ext::codec::reshape::ReshapeDim::Size(nz(4)),
                ])
                .unwrap(),
            ))],
            sharding.clone(),
            vec![],
        )
        .with_context(
            data_type::uint8(),
            Some(FillValue::from(0u8)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
        assert!(
            a2a_chain
                .create_incremental_encoder(&shard_shape, caps, &options)
                .unwrap()
                .is_some()
        );

        // With non-rectangular array-to-array reshape ([2, 6] -> [3, 4] with [3, 1] subchunks) -> None
        let non_rect_sharding =
            ShardingCodecBuilder::new(vec![nz(3), nz(1)], &data_type::uint8()).build_arc();
        let non_rect_chain = CodecChain::new(
            vec![Arc::new(crate::array::codec::ReshapeCodec::new(
                crate::metadata_ext::codec::reshape::ReshapeShape::new(vec![
                    crate::metadata_ext::codec::reshape::ReshapeDim::Size(nz(3)),
                    crate::metadata_ext::codec::reshape::ReshapeDim::Size(nz(4)),
                ])
                .unwrap(),
            ))],
            non_rect_sharding,
            vec![],
        )
        .with_context(
            data_type::uint8(),
            Some(FillValue::from(0u8)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
        assert!(
            non_rect_chain
                .create_incremental_encoder(&[nz(2), nz(6)], caps, &options)
                .unwrap()
                .is_none()
        );

        // With non-invertible array-to-array codec (numcodecs.packbits) -> None
        let packbits_chain = CodecChain::new(
            vec![Arc::new(crate::array::codec::NumcodecsPackBitsCodec::new())],
            ShardingCodecBuilder::new(vec![nz(1)], &data_type::uint8()).build_arc(),
            vec![],
        )
        .with_context(
            data_type::bool(),
            Some(FillValue::from(false)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
        assert!(
            packbits_chain
                .create_incremental_encoder(&[nz(4), nz(3)], caps, &options)
                .unwrap()
                .is_none()
        );

        // With bytes-to-bytes codec -> None
        #[cfg(feature = "crc32c")]
        {
            let b2b_chain = CodecChain::new(
                vec![],
                sharding,
                vec![Arc::new(crate::array::codec::Crc32cCodec::new())],
            )
            .with_context(
                data_type::uint8(),
                Some(FillValue::from(0u8)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
            assert!(
                b2b_chain
                    .create_incremental_encoder(&shard_shape, caps, &options)
                    .unwrap()
                    .is_none()
            );
        }
    }
}
