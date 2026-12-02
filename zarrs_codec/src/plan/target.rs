//! Take-once subdivided decode targets and shared fixed-size output buffers.

use std::cell::UnsafeCell;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_chunk_grid::ArraySubset;
use zarrs_data_type::DataType;

use crate::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesMask, ArrayBytesTarget, CodecError,
};

use super::decode::TaskTarget;

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<ArrayBytesTarget<'_>>();
};

/// Take-once atomic bitset tracking which slots of a [`SubdividedTarget`] have been claimed.
enum ClaimBits {
    Inline(AtomicU64),
    Heap(Box<[AtomicU64]>),
}

impl ClaimBits {
    fn new(len: usize) -> Self {
        if len <= 64 {
            Self::Inline(AtomicU64::new(0))
        } else {
            let words = len.div_ceil(64);
            Self::Heap((0..words).map(|_| AtomicU64::new(0)).collect())
        }
    }

    /// Atomically claim `index`, returning `true` iff this caller was the first to claim it.
    fn claim(&self, index: usize) -> bool {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        let atomic = match self {
            Self::Inline(w) => w,
            Self::Heap(words) => &words[word],
        };
        (atomic.fetch_or(bit, Ordering::AcqRel) & bit) == 0
    }
}

/// Backing storage for an [`OwnedOutput`], kept at a stable heap address inside an [`Arc`] so
/// disjoint [`ArrayBytesTarget`] views can safely write into it across threads without moving
/// the backing [`Vec`]s while views exist.
struct OwnedOutputInner {
    data: UnsafeCell<Vec<MaybeUninit<u8>>>,
    masks: Box<[UnsafeCell<Vec<MaybeUninit<u8>>>]>,
}

// SAFETY: `OwnedOutputInner` is only mutated through disjoint `ArrayBytesTarget` views created by
// `SubdividedTarget::new_owned` (and only reclaimed via `Arc::try_unwrap` once all views and the
// `SubdividedTarget` have been dropped).
unsafe impl Send for OwnedOutputInner {}
unsafe impl Sync for OwnedOutputInner {}

/// A preallocated fixed-length (or nested optional fixed-length) output buffer shared with a
/// [`SubdividedTarget<'static>`].
///
/// Paired with [`SubdividedTarget::new_owned`], parallel child tasks write disjoint regions directly
/// into the output buffer, and the join step converts the buffer into [`ArrayBytes<'static>`] with
/// zero copies.
pub struct OwnedOutput {
    inner: Arc<OwnedOutputInner>,
}

impl std::fmt::Debug for OwnedOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedOutput").finish_non_exhaustive()
    }
}

impl OwnedOutput {
    /// Allocate a fixed-length (or nested optional fixed-length) C-ordered output buffer of
    /// `shape` for `data_type`, returning `(OwnedOutput, OwnedFixedTarget)`.
    ///
    /// Returns `Ok(None)` if `data_type` is variable-length (not fixed or optional-fixed).
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the element count or output byte length overflows `usize`.
    pub fn new(
        data_type: &DataType,
        shape: &[u64],
    ) -> Result<Option<(Self, OwnedFixedTarget)>, CodecError> {
        let Some((data_type_size, optional_depth)) = fixed_layout(data_type) else {
            return Ok(None);
        };
        let (inner, num_elements) = alloc_owned_inner(data_type_size, optional_depth, shape)?;
        let _ = num_elements;
        let whole = ArraySubset::new_with_shape(shape);
        // SAFETY: `inner` is heap-allocated behind `Arc` and kept alive by both `OwnedOutput` and
        // `OwnedFixedTarget._keepalive`; no other references to `inner.data` or `inner.masks` exist.
        let data_slice: &'static mut [MaybeUninit<u8>] = unsafe {
            let v = &mut *inner.data.get();
            std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.len())
        };
        let data_view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(data_slice),
                data_type_size,
                shape,
                whole.clone(),
            )
        }?;
        let mut mask_views = Vec::with_capacity(optional_depth);
        for mask_cell in &inner.masks {
            let mask_slice: &'static mut [MaybeUninit<u8>] = unsafe {
                let v = &mut *mask_cell.get();
                std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.len())
            };
            let mask_view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(mask_slice),
                    1,
                    shape,
                    whole.clone(),
                )
            }?;
            mask_views.push(mask_view);
        }
        let target = ArrayBytesTarget::from(data_view)
            .with_optional_masks(mask_views)
            .map_err(crate::IncompatibleOptionalMaskError::from)?;
        let owned_target = OwnedFixedTarget {
            target,
            _keepalive: Arc::clone(&inner),
        };
        Ok(Some((Self { inner }, owned_target)))
    }

    /// Allocate a fixed-length (or nested optional fixed-length) strided output buffer of `shape`
    /// and element `strides` (e.g. Fortran order) for `data_type`, returning
    /// `(OwnedOutput, OwnedFixedTarget)`.
    ///
    /// Returns `Ok(None)` if `data_type` is variable-length (not fixed or optional-fixed).
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the element count or output byte length overflows `usize`, or
    /// if `strides` are incompatible with `shape`.
    ///
    /// # Safety
    /// Distinct indices within `shape` must map via `strides` to distinct element offsets within
    /// `0..shape.iter().product::<u64>()`.
    pub unsafe fn new_strided(
        data_type: &DataType,
        shape: &[u64],
        strides: &[u64],
    ) -> Result<Option<(Self, OwnedFixedTarget)>, CodecError> {
        let Some((data_type_size, optional_depth)) = fixed_layout(data_type) else {
            return Ok(None);
        };
        let (inner, _num_elements) = alloc_owned_inner(data_type_size, optional_depth, shape)?;
        // SAFETY: `inner` is heap-allocated behind `Arc` and kept alive by both `OwnedOutput` and
        // `OwnedFixedTarget._keepalive`; caller guarantees distinct indices address distinct elements.
        let data_slice: &'static mut [MaybeUninit<u8>] = unsafe {
            let v = &mut *inner.data.get();
            std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.len())
        };
        let data_view = unsafe {
            ArrayBytesFixedDisjointView::new_strided(
                UnsafeCellSlice::new(data_slice),
                data_type_size,
                0,
                shape,
                strides,
            )
        }?;
        let mut mask_views = Vec::with_capacity(optional_depth);
        for mask_cell in &inner.masks {
            let mask_slice: &'static mut [MaybeUninit<u8>] = unsafe {
                let v = &mut *mask_cell.get();
                std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.len())
            };
            let mask_view = unsafe {
                ArrayBytesFixedDisjointView::new_strided(
                    UnsafeCellSlice::new(mask_slice),
                    1,
                    0,
                    shape,
                    strides,
                )
            }?;
            mask_views.push(mask_view);
        }
        let target = ArrayBytesTarget::from(data_view)
            .with_optional_masks(mask_views)
            .map_err(crate::IncompatibleOptionalMaskError::from)?;
        let owned_target = OwnedFixedTarget {
            target,
            _keepalive: Arc::clone(&inner),
        };
        Ok(Some((Self { inner }, owned_target)))
    }

    /// Unwrap the backing buffers into [`ArrayBytes<'static>`] without copying.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the paired [`SubdividedTarget`] or any [`OwnedFixedTarget`]
    /// handle to the backing buffer is still alive.
    ///
    /// # Safety
    /// - Every element of the output (including every optional validity mask byte, which must be
    ///   `0` or `1` per [`ArrayBytesMask`]) must have been initialized through the views taken
    ///   from the paired [`OwnedFixedTarget`] or [`SubdividedTarget`].
    /// - Every [`ArrayBytesTarget`] derived from the paired target must already have been dropped.
    pub unsafe fn into_array_bytes(self) -> Result<ArrayBytes<'static>, CodecError> {
        let inner = Arc::try_unwrap(self.inner).map_err(|_| {
            CodecError::Other(
                "cannot finalize owned output while target views are still alive".to_string(),
            )
        })?;
        // SAFETY: caller guarantees all elements and mask bytes were initialized and no views remain.
        let data = unsafe { assume_init_vec(inner.data.into_inner()) };
        let mut bytes = ArrayBytes::new_flen(data);
        // Masks are stored outermost to innermost; wrap from innermost to outermost.
        for mask_cell in inner.masks.into_vec().into_iter().rev() {
            let mask = unsafe { assume_init_vec(mask_cell.into_inner()) };
            // SAFETY: `ArrayBytesTarget` guarantees every written mask byte is `0` or `1`.
            let mask = unsafe { ArrayBytesMask::new_unchecked(mask) };
            bytes = bytes.with_optional_mask(mask);
        }
        Ok(bytes)
    }
}

/// Allocate `OwnedOutputInner` inside an `Arc` so the backing `Vec`s sit at a stable heap address.
fn alloc_owned_inner(
    data_type_size: usize,
    optional_depth: usize,
    shape: &[u64],
) -> Result<(Arc<OwnedOutputInner>, usize), CodecError> {
    let num_elements_u64 = if shape.contains(&0) {
        0u64
    } else {
        shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| CodecError::Other("output element count overflows u64".to_string()))?
    };
    let num_elements = usize::try_from(num_elements_u64)
        .map_err(|_| CodecError::Other("output element count overflows usize".to_string()))?;
    let data_bytes_len = num_elements
        .checked_mul(data_type_size)
        .ok_or_else(|| CodecError::Other("output byte length overflows usize".to_string()))?;
    let inner = Arc::new(OwnedOutputInner {
        data: UnsafeCell::new(uninit_vec(data_bytes_len)),
        masks: (0..optional_depth)
            .map(|_| UnsafeCell::new(uninit_vec(num_elements)))
            .collect(),
    });
    Ok((inner, num_elements))
}

/// A `'static` preallocated fixed-length (or nested optional fixed-length) decode target backed by
/// a shared [`OwnedOutput`] allocation.
///
/// Unlike a borrowed [`ArrayBytesTarget<'a>`], an [`OwnedFixedTarget`] keeps its backing buffers
/// alive via an [`Arc`], so it can be moved into a `Task<'static>` and safely decoded on a worker
/// pool (such as Rayon) even if the caller cancels an asynchronous drive.
pub struct OwnedFixedTarget {
    target: ArrayBytesTarget<'static>,
    // Declared last so `target` is dropped before the backing allocation is released.
    _keepalive: Arc<OwnedOutputInner>,
}

const _: fn() = || {
    fn assert_send_static<T: Send + 'static>() {}
    assert_send_static::<OwnedFixedTarget>();
};

impl std::fmt::Debug for OwnedFixedTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedFixedTarget")
            .field("shape", &self.target.shape())
            .finish_non_exhaustive()
    }
}

impl OwnedFixedTarget {
    /// Return a shared reference to the underlying [`ArrayBytesTarget`].
    #[must_use]
    pub fn target(&self) -> &ArrayBytesTarget<'static> {
        &self.target
    }

    /// Return a mutable reference to the underlying [`ArrayBytesTarget`].
    #[must_use]
    pub fn target_mut(&mut self) -> &mut ArrayBytesTarget<'static> {
        &mut self.target
    }

    /// Return the number of elements covered by this target.
    #[must_use]
    pub fn num_elements(&self) -> u64 {
        self.target.num_elements()
    }

    /// Return the shape of this target.
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        self.target.shape()
    }

    /// Permute the target's axes in place without reallocating.
    pub fn permute_axes_in_place(&mut self, order: &[usize]) -> bool {
        self.target.permute_axes_in_place(order)
    }

    /// Reshape the target in place without reallocating.
    pub fn reshape_in_place(&mut self, shape: &[u64]) -> bool {
        self.target.reshape_in_place(shape)
    }

    /// Create a disjoint sub-target covering `subset` of this target, sharing ownership of the
    /// backing [`OwnedOutput`] allocation.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `subset` has incompatible dimensionality with, or is
    /// out-of-bounds of, this target.
    ///
    /// # Safety
    /// The caller must ensure that all concurrently accessed sub-targets derived from the same
    /// [`OwnedOutput`] cover pairwise disjoint subsets, and that this parent target is not written
    /// concurrently with any derived sub-target.
    pub unsafe fn subdivide(&self, subset: ArraySubset) -> Result<Self, CodecError> {
        // SAFETY: caller guarantees pairwise disjointness across active views.
        let target = unsafe { self.target.subdivide(subset) }?;
        Ok(Self {
            target,
            _keepalive: Arc::clone(&self._keepalive),
        })
    }

    /// Subdivide this target into a take-once [`SubdividedTarget<'static>`], preserving ownership
    /// of the backing [`OwnedOutput`] allocation.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if any `Some(subset)` has incompatible dimensionality with, or is
    /// out-of-bounds of, this target.
    ///
    /// # Safety
    /// All `Some(subset)` items yielded by `subsets` must be pairwise disjoint within this target,
    /// and no other views aliasing this target's elements may be accessed concurrently while the
    /// returned [`SubdividedTarget`] or any target taken from it is in use.
    pub unsafe fn into_subdivided<'a, I>(
        self,
        subsets: I,
    ) -> Result<SubdividedTarget<'a>, CodecError>
    where
        I: IntoIterator<Item = Option<ArraySubset>>,
        I::IntoIter: ExactSizeIterator,
    {
        let Self { target, _keepalive } = self;
        let iter = subsets.into_iter();
        let len = iter.len();
        let mut slots = Vec::with_capacity(len);
        for subset in iter {
            let slot = match subset {
                Some(subset) => {
                    // SAFETY: caller guarantees all `Some(subset)` items are pairwise disjoint.
                    Some(unsafe { target.subdivide(subset) }?)
                }
                None => None,
            };
            slots.push(UnsafeCell::new(slot));
        }
        drop(target);
        Ok(SubdividedTarget {
            slots: SubdividedSlots::Owned {
                slots: slots.into_boxed_slice(),
                keepalive: _keepalive,
            },
            claims: ClaimBits::new(len),
        })
    }
}

/// Convert an initialized `Vec<MaybeUninit<u8>>` into `Vec<u8>` with zero copies.
///
/// # Safety
/// Every byte in `0..vec.len()` must be initialized.
unsafe fn assume_init_vec(vec: Vec<MaybeUninit<u8>>) -> Vec<u8> {
    let mut vec = ManuallyDrop::new(vec);
    // SAFETY: `MaybeUninit<u8>` has identical size and alignment to `u8`, and caller guarantees init.
    unsafe { Vec::from_raw_parts(vec.as_mut_ptr().cast::<u8>(), vec.len(), vec.capacity()) }
}

/// Allocate an uninitialized `Vec<MaybeUninit<u8>>` of exact length `len`.
fn uninit_vec(len: usize) -> Vec<MaybeUninit<u8>> {
    let mut vec = Vec::<MaybeUninit<u8>>::with_capacity(len);
    // SAFETY: `MaybeUninit<u8>` requires no initialization.
    unsafe { vec.set_len(len) };
    vec
}

/// Inspect a `DataType` for its innermost fixed element size and optional nesting depth.
///
/// Returns `None` if the innermost data type is variable-length or unsupported.
fn fixed_layout(mut data_type: &DataType) -> Option<(usize, usize)> {
    let mut depth = 0usize;
    loop {
        match data_type {
            DataType::Fixed(fixed) => return Some((fixed.size(), depth)),
            DataType::Optional(optional) => {
                depth += 1;
                data_type = optional.data_type();
            }
            _ => return None,
        }
    }
}

/// Backing slots for [`SubdividedTarget`], distinguishing borrowed caller views from views backed
/// by an [`OwnedOutputInner`] so [`SubdividedTarget::take_target`] can attach an ownership
/// keepalive without `transmute`.
enum SubdividedSlots<'a> {
    Borrowed(Box<[UnsafeCell<Option<ArrayBytesTarget<'a>>>]>),
    Owned {
        slots: Box<[UnsafeCell<Option<ArrayBytesTarget<'static>>>]>,
        // Declared last so every slot is dropped before the backing allocation is released.
        keepalive: Arc<OwnedOutputInner>,
    },
}

impl SubdividedSlots<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Borrowed(slots) => slots.len(),
            Self::Owned { slots, .. } => slots.len(),
        }
    }
}

/// A collection of disjoint [`ArrayBytesTarget`]s obtained by subdividing a single target, where
/// each slot can be taken at most once across threads.
///
/// Slots are guarded by atomic take-once claim bits so parallel [`IndexedTasks`](super::IndexedTasks)
/// can each claim their own target safely via `&self` without synchronization overhead beyond a
/// single atomic bitwise OR per slot.
pub struct SubdividedTarget<'a> {
    slots: SubdividedSlots<'a>,
    claims: ClaimBits,
}

// SAFETY: `ArrayBytesTarget<'a>` is `Send` (asserted above) and `Arc<OwnedOutputInner>` is
// `Send + Sync`. Each slot is guarded by an atomic take-once bit in `claims`, so at most one thread
// can ever access the `UnsafeCell` at any given index. Concurrent `take` calls on distinct indices
// access disjoint `UnsafeCell`s and disjoint backing memory regions (upheld by the caller).
unsafe impl Sync for SubdividedTarget<'_> {}

impl std::fmt::Debug for SubdividedTarget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubdividedTarget")
            .field("len", &self.slots.len())
            .finish_non_exhaustive()
    }
}

impl<'a> SubdividedTarget<'a> {
    /// Subdivide `target` into one slot per item yielded by `subsets`, consuming `target`.
    ///
    /// A `None` item produces an empty slot (for which [`take`](Self::take) returns `Err`).
    /// Consumes `subsets` directly as an [`ExactSizeIterator`] without allocating an intermediate
    /// `Vec<Option<ArraySubset>>`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if any `Some(subset)` has incompatible dimensionality with, or is
    /// out-of-bounds of, `target`.
    ///
    /// # Safety
    /// All `Some(subset)` items yielded by `subsets` must be pairwise disjoint within `target`,
    /// and no other views aliasing `target`'s backing buffers may be accessed concurrently while
    /// this [`SubdividedTarget`] or any target taken from it is in use.
    pub unsafe fn new<I>(target: ArrayBytesTarget<'a>, subsets: I) -> Result<Self, CodecError>
    where
        I: IntoIterator<Item = Option<ArraySubset>>,
        I::IntoIter: ExactSizeIterator,
    {
        let iter = subsets.into_iter();
        let len = iter.len();
        let mut slots = Vec::with_capacity(len);
        for subset in iter {
            let slot = match subset {
                Some(subset) => {
                    // SAFETY: caller guarantees all `Some(subset)` items are pairwise disjoint.
                    Some(unsafe { target.subdivide(subset) }?)
                }
                None => None,
            };
            slots.push(UnsafeCell::new(slot));
        }
        drop(target);
        Ok(Self {
            slots: SubdividedSlots::Borrowed(slots.into_boxed_slice()),
            claims: ClaimBits::new(len),
        })
    }

    /// Return the total number of slots (including any `None` slots).
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Return `true` if this subdivided target has zero slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.len() == 0
    }

    /// Atomically claim and take the [`ArrayBytesTarget`] at `index`.
    ///
    /// Each slot may be taken at most once; subsequent calls for the same `index` return `Err`.
    /// Callers that move the taken view into a task that may outlive `self` (such as an
    /// `Outcome::Next` hop under async compute offload) should use [`take_target`](Self::take_target)
    /// so owned backing buffers remain alive.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `index` is out of bounds, has already been taken, or was
    /// initialized from `None`.
    pub fn take(&self, index: usize) -> Result<ArrayBytesTarget<'a>, CodecError> {
        let len = self.slots.len();
        if index >= len {
            return Err(CodecError::Other(format!(
                "subdivided target index {index} out of bounds for length {len}"
            )));
        }
        if !self.claims.claim(index) {
            return Err(CodecError::Other(format!(
                "subdivided target slot {index} has already been taken"
            )));
        }
        // SAFETY: `self.claims.claim(index)` succeeded via an atomic `AcqRel` RMW, guaranteeing
        // exclusive access to `slot` for the lifetime of `self`.
        let taken: Option<ArrayBytesTarget<'a>> = match &self.slots {
            SubdividedSlots::Borrowed(slots) => unsafe { (*slots[index].get()).take() },
            SubdividedSlots::Owned { slots, .. } => unsafe { (*slots[index].get()).take() },
        };
        taken.ok_or_else(|| CodecError::Other(format!("subdivided target slot {index} is empty")))
    }

    /// Atomically claim and take the slot at `index` as a [`TaskTarget`].
    ///
    /// When `self` is backed by an [`OwnedOutput`] (via [`new_owned`](Self::new_owned) or
    /// [`OwnedFixedTarget::into_subdivided`]), returns [`TaskTarget::Owned`] carrying a cloned
    /// keepalive reference to the backing buffer so the target remains valid even if `self` is
    /// dropped before the child task finishes. Otherwise returns [`TaskTarget::Into`].
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `index` is out of bounds, has already been taken, or was
    /// initialized from `None`.
    pub fn take_target(&self, index: usize) -> Result<TaskTarget<'a>, CodecError> {
        let len = self.slots.len();
        if index >= len {
            return Err(CodecError::Other(format!(
                "subdivided target index {index} out of bounds for length {len}"
            )));
        }
        if !self.claims.claim(index) {
            return Err(CodecError::Other(format!(
                "subdivided target slot {index} has already been taken"
            )));
        }
        match &self.slots {
            SubdividedSlots::Borrowed(slots) => {
                // SAFETY: `self.claims.claim(index)` guarantees exclusive access to `slots[index]`.
                let taken = unsafe { (*slots[index].get()).take() }.ok_or_else(|| {
                    CodecError::Other(format!("subdivided target slot {index} is empty"))
                })?;
                Ok(TaskTarget::Into(taken))
            }
            SubdividedSlots::Owned { slots, keepalive } => {
                // SAFETY: `self.claims.claim(index)` guarantees exclusive access to `slots[index]`.
                let taken = unsafe { (*slots[index].get()).take() }.ok_or_else(|| {
                    CodecError::Other(format!("subdivided target slot {index} is empty"))
                })?;
                Ok(TaskTarget::Owned(OwnedFixedTarget {
                    target: taken,
                    _keepalive: Arc::clone(keepalive),
                }))
            }
        }
    }
}

impl SubdividedTarget<'static> {
    /// Allocate a fixed-length (or nested optional fixed-length) output buffer of `shape` for
    /// `data_type` and subdivide it across `subsets`.
    ///
    /// Returns `Ok(None)` if `data_type` is variable-length (not fixed or optional-fixed).
    /// Otherwise returns `Ok(Some((owned_output, subdivided_target)))`.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the output byte size overflows `usize`, or if any `Some(subset)`
    /// is out-of-bounds of `shape`.
    ///
    /// # Safety
    /// All `Some(subset)` items yielded by `subsets` must be pairwise disjoint within `shape`.
    pub unsafe fn new_owned<I>(
        data_type: &DataType,
        shape: &[u64],
        subsets: I,
    ) -> Result<Option<(OwnedOutput, Self)>, CodecError>
    where
        I: IntoIterator<Item = Option<ArraySubset>>,
        I::IntoIter: ExactSizeIterator,
    {
        let Some((owned, root_target)) = OwnedOutput::new(data_type, shape)? else {
            return Ok(None);
        };
        // SAFETY: caller guarantees all `Some(subset)` items are pairwise disjoint within `shape`.
        let subdivided = unsafe { root_target.into_subdivided(subsets) }?;
        Ok(Some((owned, subdivided)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{copy_fill_value_into, decode_into_array_bytes_target};
    use zarrs_data_type::{
        DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeTraits, FillValue,
        FixedDataTypeTraits, VariableDataTypeTraits,
    };

    #[derive(Debug)]
    struct TestFixed(usize);

    zarrs_plugin::impl_extension_aliases!(TestFixed, v3: "test.target.fixed");

    impl DataTypeTraits for TestFixed {
        fn into_data_type(self: Arc<Self>) -> DataType {
            DataType::Fixed(self)
        }

        fn configuration(&self, _: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
            zarrs_metadata::Configuration::default()
        }

        fn fill_value(
            &self,
            metadata: &zarrs_metadata::FillValueMetadata,
            _: zarrs_plugin::ZarrVersion,
        ) -> Result<FillValue, DataTypeFillValueMetadataError> {
            metadata
                .as_bytes()
                .filter(|b| b.len() == self.0)
                .map(FillValue::new)
                .ok_or(DataTypeFillValueMetadataError)
        }

        fn metadata_fill_value(
            &self,
            fill_value: &FillValue,
        ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
            (fill_value.size() == self.0)
                .then(|| fill_value.as_ne_bytes().to_vec().into())
                .ok_or(DataTypeFillValueError)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl FixedDataTypeTraits for TestFixed {
        fn size(&self) -> usize {
            self.0
        }
    }

    #[derive(Debug)]
    struct TestVar;

    zarrs_plugin::impl_extension_aliases!(TestVar, v3: "test.target.var");

    impl DataTypeTraits for TestVar {
        fn into_data_type(self: Arc<Self>) -> DataType {
            DataType::Variable(self)
        }

        fn configuration(&self, _: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
            zarrs_metadata::Configuration::default()
        }

        fn fill_value(
            &self,
            metadata: &zarrs_metadata::FillValueMetadata,
            _: zarrs_plugin::ZarrVersion,
        ) -> Result<FillValue, DataTypeFillValueMetadataError> {
            metadata
                .as_bytes()
                .map(FillValue::new)
                .ok_or(DataTypeFillValueMetadataError)
        }

        fn metadata_fill_value(
            &self,
            fill_value: &FillValue,
        ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
            Ok(fill_value.as_ne_bytes().to_vec().into())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl VariableDataTypeTraits for TestVar {}

    fn fixed_dt(size: usize) -> DataType {
        DataType::Fixed(Arc::new(TestFixed(size)))
    }

    fn var_dt() -> DataType {
        DataType::Variable(Arc::new(TestVar))
    }

    #[test]
    fn subdivided_target_concurrent_take_and_errors() {
        let shape = [4u64, 4];
        let mut data = vec![0u8; 16 * 2];
        let mut mask = vec![0u8; 16];
        {
            let whole = ArraySubset::new_with_shape(shape);
            // SAFETY: sole view of each buffer.
            let data_view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut data),
                    2,
                    &shape,
                    whole.clone(),
                )
                .unwrap()
            };
            let mask_view = unsafe {
                ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(&mut mask), 1, &shape, whole)
                    .unwrap()
            };
            let target = ArrayBytesTarget::from(data_view)
                .with_optional_mask(mask_view)
                .unwrap();

            let subsets = [
                Some(ArraySubset::new_with_ranges(&[0..2, 0..2])),
                None,
                Some(ArraySubset::new_with_ranges(&[0..2, 2..4])),
                Some(ArraySubset::new_with_ranges(&[2..4, 0..2])),
                Some(ArraySubset::new_with_ranges(&[2..4, 2..4])),
            ];
            // SAFETY: all `Some` subsets are pairwise disjoint.
            let subdivided = Arc::new(unsafe { SubdividedTarget::new(target, subsets) }.unwrap());
            assert_eq!(subdivided.len(), 5);
            assert!(!subdivided.is_empty());

            // `None` slot returns error, OOB returns error.
            assert!(subdivided.take(1).is_err());
            assert!(subdivided.take(5).is_err());

            // Concurrent disjoint writes across threads.
            std::thread::scope(|s| {
                for (slot, val) in [(0usize, 1u8), (2, 2), (3, 3), (4, 4)] {
                    let sub = Arc::clone(&subdivided);
                    s.spawn(move || {
                        let mut t = sub.take(slot).unwrap();
                        let fill =
                            ArrayBytes::new_flen(vec![val; 8]).with_optional_mask(vec![true; 4]);
                        decode_into_array_bytes_target(&fill, &mut t).unwrap();
                        // Duplicate take must fail.
                        assert!(sub.take(slot).is_err());
                    });
                }
            });
        }
        assert_eq!(mask, vec![1u8; 16]);
        assert_eq!(
            data,
            vec![
                1, 1, 1, 1, 2, 2, 2, 2, //
                1, 1, 1, 1, 2, 2, 2, 2, //
                3, 3, 3, 3, 4, 4, 4, 4, //
                3, 3, 3, 3, 4, 4, 4, 4, //
            ]
        );
    }

    #[test]
    fn subdivided_target_heap_claim_bits_over_64_slots() {
        let len = 100usize;
        let shape = [len as u64];
        let mut data = vec![0u8; len];
        {
            let whole = ArraySubset::new_with_shape(shape);
            // SAFETY: sole view of `data`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(&mut data), 1, &shape, whole)
                    .unwrap()
            };
            let target = ArrayBytesTarget::from(view);
            let iter =
                (0..len).map(|i| Some(ArraySubset::new_with_ranges(&[i as u64..i as u64 + 1])));
            // SAFETY: single-element disjoint ranges.
            let subdivided = Arc::new(unsafe { SubdividedTarget::new(target, iter) }.unwrap());
            assert_eq!(subdivided.len(), len);

            std::thread::scope(|s| {
                for half in [0usize..50, 50..len] {
                    let sub = Arc::clone(&subdivided);
                    s.spawn(move || {
                        for i in half {
                            let mut t = sub.take(i).unwrap();
                            decode_into_array_bytes_target(
                                &ArrayBytes::new_flen(vec![i as u8]),
                                &mut t,
                            )
                            .unwrap();
                            assert!(sub.take(i).is_err());
                        }
                    });
                }
            });
        }
        assert_eq!(data, (0u8..len as u8).collect::<Vec<_>>());
    }

    #[test]
    fn owned_output_concurrent_fixed_and_optional() {
        // Nested optional uint16
        let dt = fixed_dt(2).to_optional().to_optional();
        let shape = [2u64, 4];
        let subsets = [
            Some(ArraySubset::new_with_ranges(&[0..2, 0..2])),
            Some(ArraySubset::new_with_ranges(&[0..2, 2..4])),
        ];
        // SAFETY: left and right halves are pairwise disjoint.
        let (owned, subdivided) = unsafe { SubdividedTarget::new_owned(&dt, &shape, subsets) }
            .unwrap()
            .unwrap();
        let subdivided = Arc::new(subdivided);

        let dt_ref = &dt;
        std::thread::scope(|s| {
            let sub0 = Arc::clone(&subdivided);
            s.spawn(move || {
                let mut t = sub0.take(0).unwrap();
                // Some(Some(0x1234u16)) fill value bytes: [inner_bytes..., inner_valid=1, outer_valid=1]
                let mut fv = 0x1234u16.to_ne_bytes().to_vec();
                fv.push(1);
                fv.push(1);
                let fill = FillValue::new(fv);
                copy_fill_value_into(dt_ref, &fill, &mut t).unwrap();
            });
            let sub1 = Arc::clone(&subdivided);
            s.spawn(move || {
                let mut t = sub1.take(1).unwrap();
                // None::<Option<u16>> fill value bytes: [0]
                let fill = FillValue::new(vec![0u8]);
                copy_fill_value_into(dt_ref, &fill, &mut t).unwrap();
            });
        });

        // Still alive while `subdivided` exists.
        assert!(Arc::strong_count(&owned.inner) == 2);
        drop(subdivided);

        // SAFETY: all 8 elements and both mask layers were initialized and all views dropped.
        let bytes = unsafe { owned.into_array_bytes() }.unwrap();
        let (inner, outer_mask) = bytes.into_optional().unwrap().into_parts();
        let (data, inner_mask) = inner.into_optional().unwrap().into_parts();
        assert_eq!(outer_mask.as_ref(), &[1, 1, 0, 0, 1, 1, 0, 0]);
        assert_eq!(inner_mask.as_ref(), &[1, 1, 0, 0, 1, 1, 0, 0]);
        let expected_le = 0x1234u16.to_ne_bytes();
        let data = data.into_fixed().unwrap();
        for row in 0..2 {
            for col in 0..4 {
                let idx = (row * 4 + col) * 2;
                if col < 2 {
                    assert_eq!(&data[idx..idx + 2], &expected_le);
                } else {
                    assert_eq!(&data[idx..idx + 2], &[0, 0]);
                }
            }
        }
    }

    #[test]
    fn owned_output_rejects_variable_length_and_live_target() {
        assert!(
            unsafe {
                SubdividedTarget::new_owned(
                    &var_dt(),
                    &[4],
                    [Some(ArraySubset::new_with_ranges(&[0..4]))],
                )
            }
            .unwrap()
            .is_none()
        );

        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(
                &fixed_dt(1),
                &[2],
                [Some(ArraySubset::new_with_ranges(&[0..2]))],
            )
        }
        .unwrap()
        .unwrap();
        assert!(unsafe { owned.into_array_bytes() }.is_err());
        drop(subdivided);
    }

    #[test]
    fn owned_fixed_target_subdivide_and_cancellation_keepalive() {
        let dt = fixed_dt(2);
        let shape = [2u64, 4];
        let (owned, root) = OwnedOutput::new(&dt, &shape).unwrap().unwrap();

        // SAFETY: left and right halves are pairwise disjoint.
        let mut left =
            unsafe { root.subdivide(ArraySubset::new_with_ranges(&[0..2, 0..2])) }.unwrap();
        let right = unsafe { root.subdivide(ArraySubset::new_with_ranges(&[0..2, 2..4])) }.unwrap();
        // Drop root early; left and right keep the buffer alive.
        drop(root);

        // Subdivide `right` further and take a `TaskTarget::Owned`, then drop `SubdividedTarget`
        // BEFORE writing through the taken target (simulates async cancellation mid-offload!).
        // SAFETY: top and bottom rows of `right` are disjoint.
        let sub_right = unsafe {
            right.into_subdivided([
                Some(ArraySubset::new_with_ranges(&[0..1, 0..2])),
                Some(ArraySubset::new_with_ranges(&[1..2, 0..2])),
            ])
        }
        .unwrap();
        let mut r0 = sub_right.take_target(0).unwrap();
        let mut r1 = sub_right.take_target(1).unwrap();
        drop(sub_right);

        std::thread::scope(|s| {
            s.spawn(move || {
                decode_into_array_bytes_target(
                    &ArrayBytes::new_flen(vec![1u8; 8]),
                    left.target_mut(),
                )
                .unwrap();
            });
            s.spawn(move || {
                r0.with_target_mut(|t| {
                    decode_into_array_bytes_target(&ArrayBytes::new_flen(vec![2u8; 4]), t)
                })
                .unwrap()
                .unwrap();
                r1.with_target_mut(|t| {
                    decode_into_array_bytes_target(&ArrayBytes::new_flen(vec![3u8; 4]), t)
                })
                .unwrap()
                .unwrap();
            });
        });

        // SAFETY: every element initialized and all targets dropped.
        let bytes = unsafe { owned.into_array_bytes() }.unwrap();
        assert_eq!(
            bytes.into_fixed().unwrap().as_ref(),
            &[
                1, 1, 1, 1, 2, 2, 2, 2, // row 0
                1, 1, 1, 1, 3, 3, 3, 3, // row 1
            ]
        );

        // Cancellation test: drop `OwnedOutput` before worker finishes writing to `OwnedFixedTarget`!
        let (owned2, mut root2) = OwnedOutput::new(&dt, &[4]).unwrap().unwrap();
        drop(owned2);
        let handle = std::thread::spawn(move || {
            decode_into_array_bytes_target(&ArrayBytes::new_flen(vec![9u8; 8]), root2.target_mut())
                .unwrap();
        });
        handle.join().unwrap();
    }

    #[test]
    fn owned_output_new_strided_f_order() {
        let dt = fixed_dt(1);
        let shape = [2u64, 3];
        // F-order strides for [2, 3]: [1, 2]
        // SAFETY: F-order strides are bijective on [2, 3].
        let (owned, mut target) = unsafe { OwnedOutput::new_strided(&dt, &shape, &[1, 2]) }
            .unwrap()
            .unwrap();
        // Write C-order [0, 1, 2, 3, 4, 5] into F-order buffer -> stored as [0, 3, 1, 4, 2, 5].
        decode_into_array_bytes_target(
            &ArrayBytes::new_flen(vec![0u8, 1, 2, 3, 4, 5]),
            target.target_mut(),
        )
        .unwrap();
        drop(target);
        // SAFETY: all 6 elements written and target dropped.
        let bytes = unsafe { owned.into_array_bytes() }.unwrap();
        assert_eq!(bytes.into_fixed().unwrap().as_ref(), &[0, 3, 1, 4, 2, 5]);
    }
}
