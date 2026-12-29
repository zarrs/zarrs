//! Internal utilities for handling array bytes.

use std::mem::MaybeUninit;
use std::num::NonZeroU64;
use std::sync::Arc;

use itertools::Itertools;
use unsafe_cell_slice::UnsafeCellSlice;

use super::iterators::ContiguousLinearisedIndices;
use super::{ArrayIndices, ArraySubset, DataType, ElementOrder, Indexer, IndexerError};
use zarrs_codec::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesMask, ArrayBytesOffsets,
    ArrayBytesOffsetsCreateError, ArrayBytesTarget, ArrayBytesVariableLength, CodecError,
    InvalidNumberOfElementsError,
};

pub(crate) fn offsets_from_usize(
    offsets: Vec<usize>,
) -> Result<ArrayBytesOffsets, ArrayBytesOffsetsCreateError> {
    if u32::try_from(offsets.iter().copied().max().unwrap_or(0)).is_ok() {
        #[cfg(target_pointer_width = "32")]
        let offsets = bytemuck::allocation::cast_vec::<usize, u32>(offsets);
        #[cfg(not(target_pointer_width = "32"))]
        let offsets = offsets
            .into_iter()
            .map(|offset| u32::try_from(offset).unwrap())
            .collect::<Vec<_>>();
        ArrayBytesOffsets::new(offsets)
    } else {
        #[cfg(target_pointer_width = "64")]
        let offsets = bytemuck::allocation::cast_vec::<usize, u64>(offsets);
        #[cfg(not(target_pointer_width = "64"))]
        let offsets = offsets
            .into_iter()
            .map(|offset| u64::try_from(offset).unwrap())
            .collect::<Vec<_>>();
        ArrayBytesOffsets::new(offsets)
    }
}

/// The innermost data type and nesting depth of (possibly nested) optional types.
/// Returns `(data_type, 0)` for non-optional types.
pub(crate) fn optional_innermost_with_depth(mut data_type: &DataType) -> (&DataType, usize) {
    let mut depth = 0;
    while let Some(inner) = data_type.optional_inner() {
        data_type = inner;
        depth += 1;
    }
    (data_type, depth)
}

/// The innermost data type of (possibly nested) optional types.
/// Returns `data_type` for non-optional types.
pub(crate) fn optional_innermost(data_type: &DataType) -> &DataType {
    optional_innermost_with_depth(data_type).0
}

/// Return an error if `output_target` does not have `expected` elements.
pub(crate) fn validate_target_num_elements(
    output_target: &ArrayBytesTarget<'_>,
    expected: u64,
) -> Result<(), CodecError> {
    if output_target.num_elements() != expected {
        return Err(
            InvalidNumberOfElementsError::new(output_target.num_elements(), expected).into(),
        );
    }
    Ok(())
}

/// Output buffers for decoding fixed length data (including optional data with fixed length inner data) into views.
#[derive(Clone)]
pub(crate) struct FixedDecodeBuffers {
    data: Box<[MaybeUninit<u8>]>,
    masks: Vec<Box<[MaybeUninit<u8>]>>,
    data_type_size: usize,
    shape: Vec<u64>,
}

impl FixedDecodeBuffers {
    /// Allocate uninitialised buffers for an array of `shape` and `data_type`.
    ///
    /// Returns [`None`] if the innermost data type is not fixed length.
    ///
    /// # Panics
    /// Panics if the number of elements in `shape` exceeds [`usize::MAX`].
    pub(crate) fn new(data_type: &DataType, shape: &[u64]) -> Option<Self> {
        let (DataType::Fixed(fixed), optional_depth) = optional_innermost_with_depth(data_type)
        else {
            return None;
        };
        Some(Self::with_size_and_depth(
            fixed.size(),
            optional_depth,
            shape,
        ))
    }

    pub(crate) fn with_size_and_depth(
        data_type_size: usize,
        optional_depth: usize,
        shape: &[u64],
    ) -> Self {
        let num_elements = usize::try_from(shape.iter().product::<u64>()).unwrap();
        Self {
            data: Box::new_uninit_slice(num_elements * data_type_size),
            masks: (0..optional_depth)
                .map(|_| Box::new_uninit_slice(num_elements))
                .collect(),
            data_type_size,
            shape: shape.to_vec(),
        }
    }

    /// Return a decode target covering the entire array.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the views cannot be created.
    pub(crate) fn target(&mut self) -> Result<ArrayBytesTarget<'_>, CodecError> {
        self.target_in_order(ElementOrder::C)
    }

    /// Return a decode target covering the entire array, with elements in `order`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the views cannot be created.
    pub(crate) fn target_in_order(
        &mut self,
        order: ElementOrder,
    ) -> Result<ArrayBytesTarget<'_>, CodecError> {
        let strides = order.strides(&self.shape);
        let data_view = unsafe {
            // SAFETY: the view is the only view of the data, and distinct indices of a compact layout address distinct elements
            ArrayBytesFixedDisjointView::new_strided(
                UnsafeCellSlice::new(&mut self.data),
                self.data_type_size,
                0,
                &self.shape,
                &strides,
            )?
        };
        let mask_views = self
            .masks
            .iter_mut()
            .map(|mask| unsafe {
                // SAFETY: the view is the only view of the mask, with the same layout as the data
                ArrayBytesFixedDisjointView::new_strided(
                    UnsafeCellSlice::new(mask),
                    1,
                    0,
                    &self.shape,
                    &strides,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ArrayBytesTarget::Fixed(data_view).with_optional_masks(mask_views)?)
    }

    /// Convert the buffers into array bytes.
    ///
    /// # Safety
    /// Every element of the target returned by [`target`](Self::target) or [`target_in_order`](Self::target_in_order) must have been written,
    /// following the [output requirements](ArrayBytesTarget#output-requirements).
    pub(crate) unsafe fn into_array_bytes(self) -> ArrayBytes<'static> {
        // SAFETY: the caller guarantees that every element, and so all of the data, is initialised
        let data = unsafe { self.data.assume_init() };
        let masks = self.masks.into_iter().map(|mask| {
            // SAFETY: the caller guarantees initialised masks satisfying the target's output requirements
            unsafe { ArrayBytesMask::new_unchecked(mask.assume_init().into_vec()) }
        });
        ArrayBytes::new_flen(data.into_vec()).with_optional_masks(masks)
    }
}

/// The elements of `bytes` at a strided grid of element indices, in C order of the grid.
///
/// The grid starts at element `offset` and has `shape` and `strides` (in elements).
///
/// # Errors
/// Returns a [`CodecError`] if `bytes` are incompatible with `data_type` or the grid addresses elements beyond them.
pub(crate) fn extract_strided(
    bytes: &ArrayBytes<'_>,
    data_type: &DataType,
    offset: u64,
    shape: &[u64],
    strides: &[u64],
) -> Result<ArrayBytes<'static>, CodecError> {
    let empty = shape.contains(&0);
    let runs = ContiguousLinearisedIndices::new_strided(
        if empty { 0 } else { offset },
        std::iter::zip(shape.iter().copied(), strides.iter().copied()),
    )
    .map_err(|error| CodecError::Other(error.to_string()))?;
    // Runs of single elements (e.g. reordering between C and F order) are gathered by a tiled copy rather than one run at a time
    if runs.contiguous_elements() == 1
        && let Some(bytes) = gather_strided(bytes, data_type, offset, shape, strides)
    {
        return Ok(bytes);
    }
    bytes.extract_runs(&runs, data_type)
}

/// The elements of `bytes` at a strided grid of element indices, in C order of the grid, gathered by a tiled copy.
///
/// Returns [`None`] if `bytes` are not fixed-length (or optional fixed-length) elements of a supported size, or the grid addresses elements beyond `bytes` or selects more elements than `bytes` holds.
/// The caller falls back to [`ArrayBytes::extract_runs`], which reports the error.
fn gather_strided(
    bytes: &ArrayBytes<'_>,
    data_type: &DataType,
    offset: u64,
    shape: &[u64],
    strides: &[u64],
) -> Option<ArrayBytes<'static>> {
    match (bytes, data_type) {
        (ArrayBytes::Fixed(bytes), DataType::Fixed(fixed)) => {
            gather_strided_fixed(bytes, fixed.size(), offset, shape, strides)
                .map(ArrayBytes::new_flen)
        }
        (ArrayBytes::Optional(optional), DataType::Optional(opt)) => {
            let data = gather_strided(optional.data(), opt.data_type(), offset, shape, strides)?;
            let mask = gather_strided_fixed(optional.mask(), 1, offset, shape, strides)?;
            // SAFETY: the bytes are gathered from a mask of 0 or 1
            let mask = unsafe { ArrayBytesMask::new_unchecked(mask) };
            Some(data.with_optional_mask(mask))
        }
        _ => None,
    }
}

/// Gather the elements of `element_size` bytes at a strided grid of element indices of `bytes`, in C order of the grid.
///
/// Returns [`None`] for an unsupported `element_size`, or a grid addressing elements beyond `bytes` or selecting more elements than `bytes` holds.
fn gather_strided_fixed(
    bytes: &[u8],
    element_size: usize,
    offset: u64,
    shape: &[u64],
    strides: &[u64],
) -> Option<Vec<u8>> {
    let num_elements =
        usize::try_from(shape.iter().try_fold(1u64, |n, &s| n.checked_mul(s))?).ok()?;
    if num_elements == 0 {
        return Some(Vec::new());
    }
    // Grids that repeat elements (zero strides) can select more elements than `bytes` holds
    if num_elements > bytes.len().checked_div(element_size)? {
        return None;
    }
    // The grid is in bounds if its last element is, since strides are non-negative
    let last = std::iter::zip(shape, strides).try_fold(offset, |last, (&n, &stride)| {
        last.checked_add((n - 1).checked_mul(stride)?)
    })?;
    let end = usize::try_from(last)
        .ok()?
        .checked_add(1)?
        .checked_mul(element_size)?;
    if end > bytes.len() {
        return None;
    }
    let src = bytes.get(usize::try_from(offset).ok()? * element_size..end)?;

    // Dimensions of one element neither move data nor contribute to tiling
    let (shape, strides): (Vec<usize>, Vec<usize>) = std::iter::zip(shape, strides)
        .filter(|&(&n, _)| n > 1)
        .map(|(&n, &stride)| Some((usize::try_from(n).ok()?, usize::try_from(stride).ok()?)))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .unzip();

    // The grid selects at most the elements of `bytes`, so this does not overflow
    let mut dst = vec![0u8; num_elements * element_size];
    // SAFETY: the dimensions of one element are dropped, `dst` holds the elements of the grid, and `src` ends after the last element of the grid
    match element_size {
        1 => unsafe { gather_tiled::<1>(src, &mut dst, &shape, &strides) },
        2 => unsafe { gather_tiled::<2>(src, &mut dst, &shape, &strides) },
        4 => unsafe { gather_tiled::<4>(src, &mut dst, &shape, &strides) },
        8 => unsafe { gather_tiled::<8>(src, &mut dst, &shape, &strides) },
        16 => unsafe { gather_tiled::<16>(src, &mut dst, &shape, &strides) },
        _ => return None,
    }
    Some(dst)
}

/// Copy the elements of `N` bytes of `src` at a strided grid (starting at element 0) into `dst` in C order of the grid.
///
/// The source-fastest dimension (smallest stride) is tiled against the destination-fastest (last) dimension, so the reads and writes of each tile stay within a few cache lines.
/// The other dimensions are iterated by an odometer.
///
/// # Safety
/// `shape` must have no dimensions of one element, `dst` must hold exactly the elements of the grid, and every element of the grid must be within `src`.
unsafe fn gather_tiled<const N: usize>(
    src: &[u8],
    dst: &mut [u8],
    shape: &[usize],
    strides: &[usize],
) {
    // Tile sizes (in elements) of the source-fastest and destination-fastest dimensions
    const TILE_SRC: usize = 64;
    const TILE_DST: usize = 16;

    // Both hold whole elements: `src` ends after the last element of the grid, and `dst` holds the elements of the grid
    let (src, _) = src.as_chunks::<N>();
    let (dst, _) = dst.as_chunks_mut::<N>();
    let ndim = shape.len();
    let Some(last) = ndim.checked_sub(1) else {
        // A single element
        dst[0] = src[0];
        return;
    };
    let mut dst_strides = vec![1; ndim];
    for i in (0..last).rev() {
        dst_strides[i] = dst_strides[i + 1] * shape[i + 1];
    }
    // The tiled dimensions `a` (source-fastest) and `last`, which coincide if the last dimension is source-fastest
    let a = (0..ndim).min_by_key(|&i| strides[i]).unwrap_or(last);
    let (sa, da) = (strides[a], dst_strides[a]);
    let (nl, sl) = (shape[last], strides[last]);
    // If the last dimension is source-fastest, each of its rows is copied as one tile
    let (na, tile_a, tile_l) = if a == last {
        (1, 1, nl)
    } else {
        (shape[a], TILE_SRC, TILE_DST)
    };
    let odometer: Vec<usize> = (0..last).filter(|&i| i != a).collect();
    let mut indices = vec![0; odometer.len()];
    let (mut src_base, mut dst_base) = (0, 0);
    loop {
        for ia in (0..na).step_by(tile_a) {
            for il in (0..nl).step_by(tile_l) {
                for l in il..(il + tile_l).min(nl) {
                    let mut s = src_base + l * sl + ia * sa;
                    let mut d = dst_base + l + ia * da;
                    for _ in ia..(ia + tile_a).min(na) {
                        debug_assert!(s < src.len() && d < dst.len());
                        // SAFETY: `d` indexes an element of the grid, which `dst` holds, and `s` an element of the grid within `src`
                        unsafe { *dst.get_unchecked_mut(d) = *src.get_unchecked(s) };
                        s += sa;
                        d += da;
                    }
                }
            }
        }
        // Advance the odometer, innermost dimension first
        let mut k = odometer.len();
        loop {
            let Some(next) = k.checked_sub(1) else {
                return;
            };
            k = next;
            let dim = odometer[k];
            indices[k] += 1;
            if indices[k] < shape[dim] {
                src_base += strides[dim];
                dst_base += dst_strides[dim];
                break;
            }
            indices[k] = 0;
            src_base -= strides[dim] * (shape[dim] - 1);
            dst_base -= dst_strides[dim] * (shape[dim] - 1);
        }
    }
}

/// Extract the elements of `subset` in C order from `bytes`, the elements of an array of `shape` in `order`.
///
/// # Errors
/// Returns a [`CodecError`] if `bytes` are incompatible with `data_type`, or `subset` is out-of-bounds of `shape`.
pub(crate) fn extract_array_subset_in_order<'a>(
    bytes: &'a ArrayBytes<'_>,
    data_type: &DataType,
    subset: &ArraySubset,
    shape: &[u64],
    order: ElementOrder,
) -> Result<ArrayBytes<'a>, CodecError> {
    if order.is_reordered(shape) {
        if !subset.inbounds_shape(shape) {
            return Err(IndexerError::new_oob(subset.end_exc().to_vec(), shape.to_vec()).into());
        }
        let strides = order.strides(shape);
        let offset = if subset.is_empty() {
            0
        } else {
            std::iter::zip(subset.start(), &strides)
                .map(|(start, stride)| start * stride)
                .sum()
        };
        extract_strided(bytes, data_type, offset, subset.shape(), &strides)
    } else {
        bytes.extract_array_subset(subset, shape, data_type)
    }
}

/// Reorder the elements of `bytes`, an array of `shape` with elements in `from` order, to `to` order.
///
/// # Errors
/// Returns a [`CodecError`] if `bytes` are incompatible with `data_type` or `shape`.
pub(crate) fn reorder<'a>(
    bytes: ArrayBytes<'a>,
    data_type: &DataType,
    shape: &[u64],
    from: ElementOrder,
    to: ElementOrder,
) -> Result<ArrayBytes<'a>, CodecError> {
    if from == to || !ElementOrder::F.is_reordered(shape) {
        return Ok(bytes);
    }
    reordered(&bytes, data_type, shape, from, to)
}

/// Copy the elements of `bytes`, an array of `shape` with elements in `from` order, in `to` order.
///
/// # Errors
/// Returns a [`CodecError`] if `bytes` are incompatible with `data_type` or `shape`.
pub(crate) fn reordered(
    bytes: &ArrayBytes<'_>,
    data_type: &DataType,
    shape: &[u64],
    from: ElementOrder,
    to: ElementOrder,
) -> Result<ArrayBytes<'static>, CodecError> {
    bytes.validate(shape.iter().product(), data_type)?;
    // Gather the elements of the source in the C order of the destination grid
    match to {
        ElementOrder::C => extract_strided(bytes, data_type, 0, shape, &from.strides(shape)),
        ElementOrder::F => {
            // The C order of the reversed shape is the F order of `shape`
            let reversed_shape: ArrayIndices = shape.iter().rev().copied().collect();
            let mut reversed_strides = from.strides(shape);
            reversed_strides.reverse();
            extract_strided(bytes, data_type, 0, &reversed_shape, &reversed_strides)
        }
    }
}

/// Split keyed optional array bytes into keyed inner data and keyed validity masks.
///
/// # Errors
/// Returns a [`CodecError`] if any array bytes are not optional.
#[expect(clippy::type_complexity)]
pub(crate) fn split_optional<K: Clone>(
    bytes_and_keys: Vec<(ArrayBytes<'_>, K)>,
) -> Result<(Vec<(ArrayBytes<'_>, K)>, Vec<(ArrayBytes<'_>, K)>), CodecError> {
    let mut data_and_keys = Vec::with_capacity(bytes_and_keys.len());
    let mut masks_and_keys = Vec::with_capacity(bytes_and_keys.len());
    for (bytes, key) in bytes_and_keys {
        let (data, mask) = bytes.into_optional()?.into_parts();
        data_and_keys.push((*data, key.clone()));
        masks_and_keys.push((ArrayBytes::new_flen(mask.into_bytes()), key));
    }
    Ok((data_and_keys, masks_and_keys))
}

/// Merge a set of chunks of any data type (fixed, variable, or optional) into an array subset.
///
/// Optional data is merged by independently merging its inner data and its validity mask.
///
/// # Errors
/// Returns a [`CodecError`] if the chunk bytes are incompatible with `data_type` or their subsets are out of bounds.
///
/// # Panics
/// Panics if the `array_shape` exceeds `usize::MAX` elements.
pub(crate) fn merge_chunks<'a>(
    chunk_bytes_and_subsets: Vec<(ArrayBytes<'_>, ArraySubset)>,
    array_shape: &[u64],
    data_type: &DataType,
) -> Result<ArrayBytes<'a>, CodecError> {
    if let Some(inner_data_type) = data_type.optional_inner() {
        let (data_and_subsets, masks_and_subsets) = split_optional(chunk_bytes_and_subsets)?;
        let data = merge_chunks(data_and_subsets, array_shape, inner_data_type)?;
        let mask = merge_chunks(masks_and_subsets, array_shape, &super::data_type::uint8())?;
        // SAFETY: the output is zero-initialised and receives only source mask values
        let mask = unsafe { ArrayBytesMask::new_unchecked(mask.into_fixed()?) };
        Ok(data.with_optional_mask(mask))
    } else if let DataType::Fixed(fixed) = data_type {
        let data_type_size = fixed.size();
        let num_elements = usize::try_from(array_shape.iter().product::<u64>()).unwrap();
        let mut output = vec![0; num_elements * data_type_size];
        let output_slice = UnsafeCellSlice::new(output.as_mut_slice());
        for (chunk_bytes, chunk_subset) in chunk_bytes_and_subsets {
            let mut output_view = unsafe {
                // SAFETY: chunks represent disjoint array subsets
                ArrayBytesFixedDisjointView::new(
                    output_slice,
                    data_type_size,
                    array_shape,
                    chunk_subset,
                )?
            };
            output_view.copy_from_slice(&chunk_bytes.into_fixed()?)?;
        }
        Ok(ArrayBytes::new_flen(output))
    } else {
        let chunk_bytes_and_subsets = chunk_bytes_and_subsets
            .into_iter()
            .map(|(chunk_bytes, chunk_subset)| Ok((chunk_bytes.into_variable()?, chunk_subset)))
            .collect::<Result<Vec<_>, CodecError>>()?;
        Ok(ArrayBytes::Variable(merge_chunks_vlen(
            chunk_bytes_and_subsets,
            array_shape,
        )))
    }
}

/// Merge a set of variable length chunks into an array subset.
///
/// # Panics
/// Panics if the `array_shape` exceeds `usize::MAX` elements.
pub(crate) fn merge_chunks_vlen<'a>(
    chunk_bytes_and_subsets: Vec<(ArrayBytesVariableLength<'_>, ArraySubset)>,
    array_shape: &[u64],
) -> ArrayBytesVariableLength<'a> {
    let num_elements = usize::try_from(array_shape.iter().product::<u64>()).unwrap();

    #[cfg(debug_assertions)]
    {
        // Validate the input
        let mut element_in_input = vec![0; num_elements];
        for (_, chunk_subset) in &chunk_bytes_and_subsets {
            // println!("{chunk_subset:?}");
            let indices = chunk_subset.linearised_indices(array_shape).unwrap();
            for idx in indices {
                let idx = usize::try_from(idx).unwrap();
                element_in_input[idx] += 1;
            }
        }
        assert!(element_in_input.iter().all(|v| *v == 1));
    }

    // Get the size of each element
    // TODO: Go parallel
    let mut element_sizes = vec![0; num_elements];
    for (chunk_bytes, chunk_subset) in &chunk_bytes_and_subsets {
        let chunk_offsets = chunk_bytes.offsets();
        debug_assert_eq!(chunk_offsets.len() as u64, chunk_subset.num_elements() + 1);
        let indices = chunk_subset.linearised_indices(array_shape).unwrap();
        for (subset_idx, range) in indices.iter().zip_eq(chunk_offsets.element_ranges()) {
            let subset_idx = usize::try_from(subset_idx).unwrap();
            element_sizes[subset_idx] = range.len();
        }
    }

    // Convert to offsets with a cumulative sum
    // TODO: Parallel cum sum
    let mut offsets = Vec::with_capacity(element_sizes.len() + 1);
    offsets.push(0); // first offset is always zero
    let mut offset = 0;
    for size in element_sizes {
        offset += size;
        offsets.push(offset);
    }
    let offsets = offsets_from_usize(offsets).unwrap();

    // Write bytes
    // TODO: Go parallel
    let mut bytes = vec![0; offsets.last()];
    for (chunk_bytes, chunk_subset) in chunk_bytes_and_subsets {
        let (chunk_bytes, chunk_offsets) = chunk_bytes.into_parts();
        let indices = chunk_subset.linearised_indices(array_shape).unwrap();
        for (subset_idx, chunk_range) in indices.iter().zip_eq(chunk_offsets.element_ranges()) {
            let subset_idx = usize::try_from(subset_idx).unwrap();
            bytes[offsets.element_range(subset_idx)].copy_from_slice(&chunk_bytes[chunk_range]);
        }
    }

    unsafe {
        // SAFETY: The last offset is equal to the length of the bytes
        ArrayBytesVariableLength::new_unchecked(bytes, offsets)
    }
}

/// Merge cached chunk bytes into an array subset.
///
/// # Errors
/// Returns a [`CodecError`] if the chunk bytes are incompatible with `data_type`.
///
/// # Panics
/// Panics if `array_shape` exceeds `usize::MAX` elements.
pub(crate) fn merge_cached_chunks(
    chunk_bytes_and_subsets: Vec<(Arc<ArrayBytes<'static>>, ArraySubset)>,
    array_shape: &[u64],
    data_type: &DataType,
) -> Result<ArrayBytes<'static>, CodecError> {
    let chunk_bytes_and_subsets = chunk_bytes_and_subsets
        .into_iter()
        .map(|(bytes, subset)| (Arc::unwrap_or_clone(bytes), subset))
        .collect();
    merge_chunks(chunk_bytes_and_subsets, array_shape, data_type)
}

/// Extract decoded variable-length regions from bytes and offsets using an indexer.
///
/// # Errors
/// Returns a [`CodecError`] if the indexer is incompatible with the array shape.
///
/// # Panics
/// Panics if indices in the indexer exceed [`usize::MAX`].
pub(crate) fn extract_decoded_regions_vlen<'a>(
    bytes: &[u8],
    offsets: &ArrayBytesOffsets,
    indexer: &dyn Indexer,
    array_shape: &[NonZeroU64],
) -> Result<ArrayBytesVariableLength<'a>, CodecError> {
    let indices = indexer.iter_linearised_indices(bytemuck::must_cast_slice(array_shape))?;
    let indices: Vec<_> = indices.into_iter().collect();
    let mut region_bytes_len = 0;
    for index in &indices {
        let index = usize::try_from(*index).unwrap();
        region_bytes_len += offsets.element_range(index).len();
    }
    let mut region_offsets = Vec::with_capacity(usize::try_from(indexer.len() + 1).unwrap());
    let mut region_bytes = Vec::with_capacity(region_bytes_len);
    for index in &indices {
        region_offsets.push(region_bytes.len());
        let index = usize::try_from(*index).unwrap();
        region_bytes.extend_from_slice(&bytes[offsets.element_range(index)]);
    }
    region_offsets.push(region_bytes.len());
    let region_offsets = offsets_from_usize(region_offsets).unwrap();
    let array_bytes = unsafe {
        // SAFETY: The last offset is equal to the length of the bytes
        ArrayBytesVariableLength::new_unchecked(region_bytes, region_offsets)
    };
    Ok(array_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{FillValue, data_type};
    use zarrs_codec::{
        copy_fill_value_into, copy_fill_value_into_elements, decode_into_array_bytes_target,
        decode_into_array_bytes_target_elements,
    };

    #[test]
    fn extract_strided_gathers_runs_of_single_elements() {
        // (array shape, grid start, grid shape, dimension order of the strides), in elements
        type Grid<'a> = (&'a [u64], &'a [u64], &'a [u64], &'a [usize]);
        let grids: &[Grid] = &[
            (&[7], &[2], &[3], &[0]),
            (&[5, 3], &[0, 0], &[5, 3], &[1, 0]),
            (&[130, 70], &[3, 1], &[100, 40], &[1, 0]),
            (&[37, 29, 21], &[1, 2, 3], &[35, 20, 17], &[2, 1, 0]),
            (&[37, 29, 21], &[1, 2, 3], &[35, 20, 17], &[1, 2, 0]),
            (&[37, 29, 21], &[1, 2, 3], &[35, 20, 17], &[2, 0, 1]),
            (&[37, 29, 21], &[0, 0, 4], &[37, 29, 1], &[2, 1, 0]),
            (&[37, 29, 21], &[5, 0, 0], &[1, 29, 21], &[2, 1, 0]),
            (&[37, 29, 21], &[5, 7, 0], &[1, 1, 21], &[2, 1, 0]),
            (&[37, 29, 21], &[5, 7, 9], &[1, 1, 1], &[2, 1, 0]),
            (&[9, 8, 7, 6], &[1, 2, 0, 1], &[8, 3, 7, 4], &[3, 2, 1, 0]),
            (&[9, 8, 7, 6], &[1, 2, 0, 1], &[8, 3, 7, 4], &[1, 3, 0, 2]),
            (&[9, 8, 7, 6], &[0, 0, 0, 0], &[0, 8, 7, 6], &[3, 2, 1, 0]),
        ];
        let data_types = [
            data_type::uint8(),
            data_type::uint16(),
            data_type::uint32(),
            data_type::uint64(),
            data_type::complex128(),
            data_type::uint16().to_optional(),
        ];
        for (array_shape, start, shape, order) in grids {
            // Strides of the array with its dimensions laid out in `order`, outermost first
            let mut strides = vec![0; array_shape.len()];
            let mut stride = 1;
            for &dim in order.iter().rev() {
                strides[dim] = stride;
                stride *= array_shape[dim];
            }
            let offset = std::iter::zip(*start, &strides).map(|(s, st)| s * st).sum();
            let num_elements = usize::try_from(array_shape.iter().product::<u64>()).unwrap();
            let runs = ContiguousLinearisedIndices::new_strided(
                if shape.contains(&0) { 0 } else { offset },
                std::iter::zip(shape.iter().copied(), strides.iter().copied()),
            )
            .unwrap();
            for data_type in &data_types {
                let size = data_type.as_fixed().map_or(2, |fixed| fixed.size());
                let data: Vec<u8> = (0..num_elements * size)
                    .map(|i| u8::try_from(i * 31 % 251).unwrap())
                    .collect();
                let bytes = if data_type.is_optional() {
                    ArrayBytes::new_flen(data).with_optional_mask(
                        (0..num_elements).map(|i| i % 3 == 0).collect::<Vec<_>>(),
                    )
                } else {
                    ArrayBytes::new_flen(data)
                };
                // The tiled gather (used for runs of single elements) matches copying the runs one at a time
                let expected = bytes.extract_runs(&runs, data_type).unwrap();
                let message = format!(
                    "array shape {array_shape:?} start {start:?} shape {shape:?} order {order:?} data type {data_type:?}"
                );
                assert_eq!(
                    gather_strided(&bytes, data_type, offset, shape, &strides).as_ref(),
                    Some(&expected),
                    "{message}"
                );
                assert_eq!(
                    extract_strided(&bytes, data_type, offset, shape, &strides).unwrap(),
                    expected,
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn extract_strided_copies_runs_of_unsupported_elements() {
        // A 2x3 array in C order, gathered in F order (runs of single elements)
        let (shape, strides) = ([3, 2], [1, 3]);
        let runs = ContiguousLinearisedIndices::new_strided(
            0,
            std::iter::zip(shape.iter().copied(), strides.iter().copied()),
        )
        .unwrap();
        assert_eq!(runs.contiguous_elements(), 1);

        // Fixed-length elements of a size without a tiled gather
        let raw_bits = data_type::raw_bits(3);
        let bytes = ArrayBytes::new_flen((0u8..18).collect::<Vec<u8>>());
        assert!(gather_strided(&bytes, &raw_bits, 0, &shape, &strides).is_none());
        assert_eq!(
            extract_strided(&bytes, &raw_bits, 0, &shape, &strides).unwrap(),
            bytes.extract_runs(&runs, &raw_bits).unwrap()
        );

        // Variable-length elements
        let string = data_type::string();
        let elements: Vec<String> = (0..6).map(|e| "x".repeat(e)).collect();
        let vlen = <String as crate::array::Element>::into_array_bytes(&string, elements).unwrap();
        assert!(gather_strided(&vlen, &string, 0, &shape, &strides).is_none());
        assert_eq!(
            extract_strided(&vlen, &string, 0, &shape, &strides).unwrap(),
            vlen.extract_runs(&runs, &string).unwrap()
        );
    }

    #[test]
    fn reorder_between_element_orders() {
        // A 2x3 array with elements 0..6 in C order
        let shape = [2, 3];
        let c_order = [0u8, 1, 2, 3, 4, 5];
        let f_order = [0u8, 3, 1, 4, 2, 5];
        let to_f = |bytes: ArrayBytes<'static>, data_type: &DataType| {
            reorder(bytes, data_type, &shape, ElementOrder::C, ElementOrder::F).unwrap()
        };
        let to_c = |bytes: ArrayBytes<'static>, data_type: &DataType| {
            reorder(bytes, data_type, &shape, ElementOrder::F, ElementOrder::C).unwrap()
        };

        // Fixed length
        let uint8 = data_type::uint8();
        let f = to_f(ArrayBytes::new_flen(c_order.to_vec()), &uint8);
        assert_eq!(f, ArrayBytes::new_flen(f_order.to_vec()));
        assert_eq!(to_c(f, &uint8), ArrayBytes::new_flen(c_order.to_vec()));

        // Fixed length elements of more than one byte
        let uint16 = data_type::uint16();
        let bytes = |order: &[u8]| -> Vec<u8> {
            order
                .iter()
                .flat_map(|&e| (u16::from(e) * 257).to_ne_bytes())
                .collect()
        };
        assert_eq!(
            to_f(ArrayBytes::new_flen(bytes(&c_order)), &uint16),
            ArrayBytes::new_flen(bytes(&f_order))
        );

        // Variable length
        let string = data_type::string();
        let vlen = |order: &[u8]| {
            let elements: Vec<String> = order.iter().map(|e| "x".repeat(usize::from(*e))).collect();
            <String as crate::array::Element>::into_array_bytes(&string, elements).unwrap()
        };
        let f = to_f(vlen(&c_order), &string);
        assert_eq!(f, vlen(&f_order));
        assert_eq!(to_c(f, &string), vlen(&c_order));

        // Optional
        let optional = data_type::uint8().to_optional();
        let mask = |order: &[u8]| order.iter().map(|e| e % 2 == 0).collect::<Vec<bool>>();
        let opt =
            |order: &[u8]| ArrayBytes::new_flen(order.to_vec()).with_optional_mask(mask(order));
        let f = to_f(opt(&c_order), &optional);
        assert_eq!(f, opt(&f_order));
        assert_eq!(to_c(f, &optional), opt(&c_order));

        // Arrays with at most one dimension of more than one element are not reordered
        for shape in [vec![6], vec![1, 6], vec![6, 1], vec![]] {
            let bytes = ArrayBytes::new_flen(vec![
                0u8;
                usize::try_from(shape.iter().product::<u64>())
                    .unwrap()
            ]);
            let reordered = reorder(
                bytes.clone(),
                &uint8,
                &shape,
                ElementOrder::C,
                ElementOrder::F,
            )
            .unwrap();
            assert_eq!(reordered, bytes);
        }

        // Bytes of the wrong length are rejected
        assert!(
            reorder(
                ArrayBytes::new_flen(vec![0u8; 5]),
                &uint8,
                &shape,
                ElementOrder::C,
                ElementOrder::F
            )
            .is_err()
        );
    }

    #[test]
    fn extract_strided_elements() {
        // The column 1 of a 3x4 array, and a 2x2 block in F order of a 3x4 F-order array
        let bytes = ArrayBytes::new_flen((0u8..12).collect::<Vec<u8>>());
        let uint8 = data_type::uint8();
        assert_eq!(
            extract_strided(&bytes, &uint8, 1, &[3], &[4]).unwrap(),
            ArrayBytes::new_flen(vec![1u8, 5, 9])
        );
        assert_eq!(
            extract_strided(&bytes, &uint8, 4, &[2, 2], &[1, 3]).unwrap(),
            ArrayBytes::new_flen(vec![4u8, 7, 5, 8])
        );
        // Out of bounds grids are rejected
        assert!(extract_strided(&bytes, &uint8, 4, &[3], &[4]).is_err());
        assert!(matches!(
            extract_strided(&bytes, &uint8, 1, &[2], &[u64::MAX]),
            Err(CodecError::Other(error)) if error == "linearised indices exceed u64::MAX"
        ));
        assert!(matches!(
            extract_strided(&bytes, &uint8, 0, &[2, 1 << 63], &[0, 1]),
            Err(CodecError::Other(error)) if error == "the number of elements exceeds u64::MAX"
        ));
        // Grids that repeat elements (zero strides) are rejected if they select more elements than the bytes hold
        assert!(extract_strided(&bytes, &uint8, 0, &[100], &[0]).is_err());
        assert!(gather_strided(&bytes, &uint8, 0, &[100], &[0]).is_none());
        assert!(
            extract_strided(
                &ArrayBytes::new_flen(vec![0u8; 8]),
                &data_type::uint64(),
                0,
                &[1 << 61],
                &[0]
            )
            .is_err()
        );
        assert!(extract_strided(&bytes, &uint8, 0, &[1 << 40], &[0]).is_err());
        // and gathered if they fit
        let runs =
            ContiguousLinearisedIndices::new_strided(0, [(2, 0), (3, 1)].into_iter()).unwrap();
        let expected = bytes.extract_runs(&runs, &uint8).unwrap();
        assert_eq!(expected, ArrayBytes::new_flen(vec![0u8, 1, 2, 0, 1, 2]));
        assert_eq!(
            extract_strided(&bytes, &uint8, 0, &[2, 3], &[0, 1]).unwrap(),
            expected
        );
        assert_eq!(
            gather_strided(&bytes, &uint8, 0, &[2, 3], &[0, 1]).unwrap(),
            expected
        );
        let string = data_type::string();
        let vlen = <String as crate::array::Element>::into_array_bytes(
            &string,
            vec!["a".to_string(), "b".to_string()],
        )
        .unwrap();
        assert!(extract_strided(&vlen, &string, 1, &[2], &[1]).is_err());
        // Empty grids extract nothing
        assert_eq!(
            extract_strided(&bytes, &uint8, 99, &[0, 2], &[1, 3]).unwrap(),
            ArrayBytes::new_flen(Vec::<u8>::new())
        );
        assert_eq!(
            extract_strided(
                &bytes,
                &uint8,
                u64::MAX,
                &[0, u64::MAX, 2],
                &[1, u64::MAX, 1]
            )
            .unwrap(),
            ArrayBytes::new_flen(Vec::<u8>::new())
        );
        // Empty subsets with large starts do not overflow offset calculation in F order
        let empty = ArraySubset::new_with_start_shape(vec![0, u64::MAX], vec![0, 1]).unwrap();
        assert_eq!(
            extract_array_subset_in_order(
                &ArrayBytes::new_flen(vec![0u8; 6]),
                &uint8,
                &empty,
                &[2, 3],
                ElementOrder::F,
            )
            .unwrap(),
            ArrayBytes::new_flen(Vec::<u8>::new())
        );
    }

    #[test]
    fn copy_fill_value_into_matches_materialised_fill() {
        let cases = [
            (data_type::uint16(), FillValue::from(0x1234u16)),
            (data_type::raw_bits(0), FillValue::from(())),
            (
                data_type::uint16().to_optional(),
                FillValue::from(None::<u16>),
            ),
            (
                data_type::uint16().to_optional(),
                FillValue::from(Some(0x1234u16)),
            ),
            (
                data_type::uint16().to_optional().to_optional(),
                FillValue::from(None::<Option<u16>>),
            ),
            (
                data_type::uint16().to_optional().to_optional(),
                FillValue::from(Some(None::<u16>)),
            ),
            (
                data_type::uint16().to_optional().to_optional(),
                FillValue::from(Some(Some(0x1234u16))),
            ),
            (
                data_type::uint16()
                    .to_optional()
                    .to_optional()
                    .to_optional(),
                FillValue::from(Some(Some(None::<u16>))),
            ),
        ];
        for (data_type, fill_value) in cases {
            for subset in [
                ArraySubset::new_with_shape(vec![3, 5]),
                ArraySubset::new_with_ranges(&[1..3, 1..4]),
                ArraySubset::new_with_start_shape(vec![99, 99], vec![0, 0]).unwrap(),
            ] {
                let mut outputs = Vec::new();
                // Fill the whole target, or its elements in two out-of-order batches
                for (direct, elements) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let mut buffers = FixedDecodeBuffers::new(&data_type, &[3, 5]).unwrap();
                    buffers.data.fill(MaybeUninit::new(0xa5));
                    for mask in &mut buffers.masks {
                        mask.fill(MaybeUninit::new(0xa5));
                    }
                    {
                        let shape = [3, 5];
                        // SAFETY: each view is the only view of its backing buffer.
                        let data_view = unsafe {
                            ArrayBytesFixedDisjointView::new(
                                UnsafeCellSlice::new(&mut buffers.data),
                                buffers.data_type_size,
                                &shape,
                                subset.clone(),
                            )
                            .unwrap()
                        };
                        let mask_views: Vec<_> = buffers
                            .masks
                            .iter_mut()
                            .map(|mask| unsafe {
                                ArrayBytesFixedDisjointView::new(
                                    UnsafeCellSlice::new(mask),
                                    1,
                                    &shape,
                                    subset.clone(),
                                )
                                .unwrap()
                            })
                            .collect();
                        let mut target = ArrayBytesTarget::from(data_view)
                            .with_optional_masks(mask_views)
                            .unwrap();
                        let fill = |num_elements: usize| {
                            ArrayBytes::new_fill_value(&data_type, num_elements as u64, &fill_value)
                                .unwrap()
                        };
                        let num_elements = subset.num_elements_usize();
                        if elements {
                            let positions: Vec<usize> = (0..num_elements).rev().collect();
                            let (first, second) = positions.split_at(num_elements / 2);
                            for positions in [first, second] {
                                if direct {
                                    copy_fill_value_into_elements(
                                        &data_type,
                                        &fill_value,
                                        positions,
                                        &mut target,
                                    )
                                    .unwrap();
                                } else {
                                    decode_into_array_bytes_target_elements(
                                        &data_type,
                                        &fill(positions.len()),
                                        positions,
                                        &mut target,
                                    )
                                    .unwrap();
                                }
                            }
                        } else if direct {
                            copy_fill_value_into(&data_type, &fill_value, &mut target).unwrap();
                        } else {
                            decode_into_array_bytes_target(
                                &data_type,
                                &fill(num_elements),
                                &mut target,
                            )
                            .unwrap();
                        }
                    }
                    // Compare raw data too, including placeholder bytes beneath null masks.
                    // SAFETY: the buffers were initialised above.
                    let assume_init =
                        |bytes: Box<[MaybeUninit<u8>]>| unsafe { bytes.assume_init() };
                    let masks: Vec<_> = buffers.masks.into_iter().map(assume_init).collect();
                    outputs.push((assume_init(buffers.data), masks));
                }
                for output in &outputs[1..] {
                    assert_eq!(&outputs[0], output, "{data_type:?} {fill_value} {subset:?}");
                }
            }
        }
    }

    #[test]
    fn optional_fill_value_representations() {
        let cases = [
            (
                data_type::uint16(),
                FillValue::from(None::<Option<u16>>),
                vec![0, 0],
                vec![0, 0],
            ),
            (
                data_type::uint16(),
                FillValue::from(Some(None::<u16>)),
                vec![0, 0],
                vec![1, 0],
            ),
            (
                data_type::uint16(),
                FillValue::from(Some(Some(0x1234u16))),
                0x1234u16.to_ne_bytes().to_vec(),
                vec![1, 1],
            ),
            (
                data_type::raw_bits(0),
                FillValue::from(None::<Option<()>>),
                vec![],
                vec![0, 0],
            ),
            (
                data_type::string(),
                FillValue::from(None::<Option<&str>>),
                vec![],
                vec![0, 0],
            ),
            (
                data_type::string(),
                FillValue::from(Some(None::<&str>)),
                vec![],
                vec![1, 0],
            ),
            (
                data_type::string(),
                FillValue::from(Some(Some("abc"))),
                b"abc".to_vec(),
                vec![1, 1],
            ),
        ];
        for (inner_type, fill_value, element_bytes, masks) in cases {
            let data_type = inner_type.to_optional().to_optional();
            for count in [0usize, 1, 3] {
                let bytes =
                    ArrayBytes::new_fill_value(&data_type, count as u64, &fill_value).unwrap();
                let mut data = &bytes;
                for &mask in &masks {
                    let ArrayBytes::Optional(optional) = data else {
                        panic!("expected optional bytes")
                    };
                    assert_eq!(optional.mask().as_ref(), vec![mask; count]);
                    data = optional.data();
                }
                let expected = element_bytes.repeat(count);
                match data {
                    ArrayBytes::Fixed(bytes) => assert_eq!(bytes.as_ref(), expected),
                    ArrayBytes::Variable(bytes) => {
                        assert_eq!(bytes.bytes().as_ref(), expected);
                        assert_eq!(
                            bytes.offsets().iter().collect::<Vec<_>>(),
                            (0..=count)
                                .map(|i| i * element_bytes.len())
                                .collect::<Vec<_>>()
                        );
                    }
                    ArrayBytes::Optional(_) => panic!("unexpected optional layer"),
                    _ => panic!("unsupported array byte layout"),
                }
            }
        }
    }

    #[test]
    fn copy_fill_value_into_rejects_incompatible_values_and_targets() {
        for (data_type, fill_value) in [
            (data_type::uint16(), FillValue::from(1u8)),
            (data_type::uint8(), FillValue::from(1u8)),
            (
                data_type::uint16().to_optional(),
                FillValue::from(Some(1u16)),
            ),
            (data_type::string(), FillValue::from("")),
        ] {
            let mut buffers = FixedDecodeBuffers::new(&data_type::uint16(), &[3]).unwrap();
            let mut target = buffers.target().unwrap();
            assert!(copy_fill_value_into(&data_type, &fill_value, &mut target).is_err());
        }

        let mut buffers =
            FixedDecodeBuffers::new(&data_type::uint16().to_optional(), &[3]).unwrap();
        let mut target = buffers.target().unwrap();
        assert!(
            copy_fill_value_into(&data_type::uint16(), &FillValue::from(1u16), &mut target)
                .is_err()
        );
    }

    #[test]
    fn offsets_from_usize_reuses_matching_allocation() {
        #[cfg(target_pointer_width = "64")]
        {
            let input = vec![0, u32::MAX as usize + 1];
            let input_ptr = input.as_ptr().cast::<u64>();
            let offsets = offsets_from_usize(input).unwrap();
            assert_eq!(offsets.as_u64().unwrap().as_ptr(), input_ptr);
        }

        #[cfg(target_pointer_width = "32")]
        {
            let input = vec![0, 1];
            let input_ptr = input.as_ptr().cast::<u32>();
            let offsets = offsets_from_usize(input).unwrap();
            assert_eq!(offsets.as_u32().unwrap().as_ptr(), input_ptr);
        }
    }

    #[test]
    fn validate_optional_masks() {
        use crate::array::ArrayBytesOffsets;

        let fixed = || ArrayBytes::new_flen(vec![7u8; 3]);
        let variable = || {
            ArrayBytes::new_vlen(b"abc", ArrayBytesOffsets::new(vec![0u32, 1, 2, 3]).unwrap())
                .unwrap()
        };
        let payloads: [(fn() -> ArrayBytes<'static>, DataType); 2] =
            [(fixed, data_type::uint8()), (variable, data_type::string())];
        for (payload, data_type) in payloads {
            let depth1 = data_type.to_optional();
            let depth2 = depth1.to_optional();
            assert!(
                payload()
                    .with_optional_mask(vec![true, false, true])
                    .validate(3, &depth1)
                    .is_ok()
            );
            assert!(
                payload()
                    .with_optional_mask(vec![true, false, true])
                    .with_optional_mask(vec![false, true, true])
                    .validate(3, &depth2)
                    .is_ok()
            );
            // Short, long and empty masks
            for mask in [vec![false; 2], vec![false; 4], vec![]] {
                assert!(
                    payload()
                        .with_optional_mask(mask.clone())
                        .validate(3, &depth1)
                        .is_err(),
                    "{mask:?}"
                );
                // At the outer layer
                assert!(
                    payload()
                        .with_optional_mask(vec![true, false, true])
                        .with_optional_mask(mask.clone())
                        .validate(3, &depth2)
                        .is_err()
                );
                // At the inner layer, including beneath null outer elements
                for outer_mask in [[true; 3], [true, false, true], [false; 3]] {
                    assert!(
                        payload()
                            .with_optional_mask(mask.clone())
                            .with_optional_mask(outer_mask.to_vec())
                            .validate(3, &depth2)
                            .is_err()
                    );
                }
            }
        }
        let empty = ArrayBytes::new_flen(vec![]).with_optional_mask(Vec::<bool>::new());
        assert!(empty.validate(0, &data_type::uint8().to_optional()).is_ok());
    }
}
