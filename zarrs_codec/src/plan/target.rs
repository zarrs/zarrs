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
use super::task::Task;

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

    /// Claim every unclaimed index below `len` and call `f` with each of them.
    fn claim_rest(&mut self, len: usize, mut f: impl FnMut(usize)) {
        let words = match self {
            Self::Inline(word) => std::slice::from_mut(word),
            Self::Heap(words) => &mut words[..],
        };
        for (w, word) in words.iter_mut().enumerate() {
            let mut unclaimed = !std::mem::replace(word.get_mut(), u64::MAX);
            while unclaimed != 0 {
                let index = w * 64 + unclaimed.trailing_zeros() as usize;
                if index >= len {
                    return;
                }
                f(index);
                unclaimed &= unclaimed - 1;
            }
        }
    }
}

/// Backing storage for an [`OwnedOutput`], kept at a stable heap address inside an [`Arc`] so
/// disjoint [`ArrayBytesTarget`] views can safely write into it across threads without moving
/// the backing [`Vec`]s while views exist.
///
/// Elements are initialized in one of these ways, and `initialized` counts them:
/// - zeroed on allocation;
/// - zeroed when the slot of a [`SubdividedTarget::new_owned`] covering them is claimed with
///   [`take`](SubdividedTarget::take) or [`take_target`](SubdividedTarget::take_target), or
///   dropped unclaimed;
/// - written through the slot of a [`SubdividedTarget::new_owned`] claimed with
///   [`take_uninit`](SubdividedTarget::take_uninit) or
///   [`take_target_uninit`](SubdividedTarget::take_target_uninit), whose writer vouches for them
///   with [`SlotInit::assume_init`].
///
/// Views never write uninitialized values (see [`ArrayBytesFixedDisjointView::as_mut_slice`]), so
/// initialized elements remain initialized whether or not a view writes them.
struct OwnedOutputInner {
    data: UnsafeCell<Vec<MaybeUninit<u8>>>,
    masks: Box<[UnsafeCell<Vec<MaybeUninit<u8>>>]>,
    num_elements: u64,
    initialized: AtomicU64,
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
        Self::new_with_init(data_type, shape, Init::Zeroed)
    }

    /// Build an [`OwnedOutput`] and its paired [`OwnedFixedTarget`] using `make_view` to construct
    /// the data and optional mask views over the allocated backing buffers.
    fn build_with_view(
        data_type: &DataType,
        shape: &[u64],
        init: Init,
        make_view: impl Fn(
            UnsafeCellSlice<'static, MaybeUninit<u8>>,
            usize,
        ) -> Result<
            ArrayBytesFixedDisjointView<'static>,
            crate::ArrayBytesFixedDisjointViewCreateError,
        >,
    ) -> Result<Option<(Self, OwnedFixedTarget)>, CodecError> {
        let Some((data_type_size, optional_depth)) = fixed_layout(data_type) else {
            return Ok(None);
        };
        let inner = alloc_owned_inner(data_type_size, optional_depth, shape, init)?;
        // SAFETY: `inner` is heap-allocated behind `Arc` and kept alive by both `OwnedOutput` and
        // `OwnedFixedTarget._keepalive`; no other references to `inner.data` or `inner.masks` exist.
        let data_slice = unsafe { view_bytes(&inner.data) };
        let data_view = make_view(UnsafeCellSlice::new(data_slice), data_type_size)?;
        let mut mask_views = Vec::with_capacity(optional_depth);
        for mask_cell in &inner.masks {
            // SAFETY: as for `data_slice`.
            let mask_slice = unsafe { view_bytes(mask_cell) };
            mask_views.push(make_view(UnsafeCellSlice::new(mask_slice), 1)?);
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

    /// As [`new`](Self::new), but with [`Init::Lazy`] the buffers are left uninitialized and the
    /// target must only be used as the parent of a [`SubdividedTarget::new_owned`].
    fn new_with_init(
        data_type: &DataType,
        shape: &[u64],
        init: Init,
    ) -> Result<Option<(Self, OwnedFixedTarget)>, CodecError> {
        let whole = ArraySubset::new_with_shape(shape);
        Self::build_with_view(data_type, shape, init, |slice, elem_size| {
            // SAFETY: `slice` exclusively covers the newly allocated backing buffer.
            unsafe { ArrayBytesFixedDisjointView::new(slice, elem_size, shape, whole.clone()) }
        })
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
        Self::build_with_view(data_type, shape, Init::Zeroed, |slice, elem_size| {
            // SAFETY: `slice` exclusively covers the newly allocated backing buffer, and the
            // caller guarantees distinct indices address distinct elements via `strides`.
            unsafe { ArrayBytesFixedDisjointView::new_strided(slice, elem_size, 0, shape, strides) }
        })
    }

    /// Unwrap the backing buffers into [`ArrayBytes<'static>`] without copying.
    ///
    /// Elements that were not written through a view are zero, and optional elements that were not
    /// written are null.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the paired [`SubdividedTarget`] or any [`OwnedFixedTarget`]
    /// handle to the backing buffer is still alive, if the slots of a
    /// [`SubdividedTarget::new_owned`] do not cover every element, or if an optional validity mask
    /// byte is not `0` or `1`.
    pub fn into_array_bytes(self) -> Result<ArrayBytes<'static>, CodecError> {
        let inner = Arc::try_unwrap(self.inner).map_err(|_| {
            CodecError::Other(
                "cannot finalize owned output while target views are still alive".to_string(),
            )
        })?;
        if inner.initialized.into_inner() != inner.num_elements {
            return Err(CodecError::Other(
                "cannot finalize owned output whose slots do not cover every element".to_string(),
            ));
        }
        // SAFETY: the slots are disjoint, so the count covers every element of the data and of each
        // mask only if each was initialized (see `OwnedOutputInner`), and views only write
        // initialized values.
        let data = unsafe { assume_init_vec(inner.data.into_inner()) };
        let mut bytes = ArrayBytes::new_flen(data);
        // Masks are stored outermost to innermost; wrap from innermost to outermost.
        for mask_cell in inner.masks.into_vec().into_iter().rev() {
            // SAFETY: as for `data`.
            let mask = unsafe { assume_init_vec(mask_cell.into_inner()) };
            bytes = bytes.with_optional_mask(ArrayBytesMask::new(mask)?);
        }
        Ok(bytes)
    }
}

/// How the buffers of an [`OwnedOutputInner`] are initialized.
#[derive(Clone, Copy)]
enum Init {
    /// Zeroed on allocation.
    Zeroed,
    /// Initialized slot by slot by a [`SubdividedTarget`] with `zero_slots`.
    Lazy,
}

/// Allocate `OwnedOutputInner` inside an `Arc` so the backing `Vec`s sit at a stable heap address.
fn alloc_owned_inner(
    data_type_size: usize,
    optional_depth: usize,
    shape: &[u64],
    init: Init,
) -> Result<Arc<OwnedOutputInner>, CodecError> {
    let num_elements_u64 = crate::array_bytes_fixed_disjoint_view::checked_num_elements(shape)
        .ok_or_else(|| CodecError::Other("output element count overflows u64".to_string()))?;
    let num_elements = usize::try_from(num_elements_u64)
        .map_err(|_| CodecError::Other("output element count overflows usize".to_string()))?;
    let data_bytes_len = num_elements
        .checked_mul(data_type_size)
        .ok_or_else(|| CodecError::Other("output byte length overflows usize".to_string()))?;
    let alloc = match init {
        Init::Zeroed => zeroed_vec,
        Init::Lazy => uninit_vec,
    };
    let initialized = match init {
        Init::Zeroed => num_elements_u64,
        Init::Lazy => 0,
    };
    Ok(Arc::new(OwnedOutputInner {
        data: UnsafeCell::new(alloc(data_bytes_len)),
        masks: (0..optional_depth)
            .map(|_| UnsafeCell::new(alloc(num_elements)))
            .collect(),
        num_elements: num_elements_u64,
        initialized: AtomicU64::new(initialized),
    }))
}

/// Allocate a zeroed `Vec<MaybeUninit<u8>>` of length `len`.
fn zeroed_vec(len: usize) -> Vec<MaybeUninit<u8>> {
    let mut vec = ManuallyDrop::new(vec![0u8; len]);
    // SAFETY: `MaybeUninit<u8>` has the size and alignment of `u8`, and the allocation is taken
    // over from `vec`, which is not dropped.
    unsafe {
        Vec::from_raw_parts(
            vec.as_mut_ptr().cast::<MaybeUninit<u8>>(),
            vec.len(),
            vec.capacity(),
        )
    }
}

/// Allocate an uninitialized `Vec<MaybeUninit<u8>>` of length `len`.
fn uninit_vec(len: usize) -> Vec<MaybeUninit<u8>> {
    let mut vec = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit<u8>` requires no initialization, and the capacity is at least `len`.
    unsafe { vec.set_len(len) };
    vec
}

/// Convert an initialized `Vec<MaybeUninit<u8>>` into a `Vec<u8>` without copying.
///
/// # Safety
/// Every byte of `vec` must be initialized.
unsafe fn assume_init_vec(vec: Vec<MaybeUninit<u8>>) -> Vec<u8> {
    let mut vec = ManuallyDrop::new(vec);
    // SAFETY: `MaybeUninit<u8>` has the size and alignment of `u8`, the caller guarantees that the
    // bytes are initialized, and the allocation is taken over from `vec`, which is not dropped.
    unsafe { Vec::from_raw_parts(vec.as_mut_ptr().cast::<u8>(), vec.len(), vec.capacity()) }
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
    /// Return a shared reference to the underlying [`ArrayBytesTarget`] bound to this borrow.
    ///
    /// This target keeps the backing buffers alive, so the returned view cannot outlive it (even via [`ArrayBytesTarget::subdivide`]):
    /// ```compile_fail,E0515
    /// use zarrs_chunk_grid::ArraySubset;
    /// use zarrs_codec::ArrayBytesTarget;
    /// use zarrs_codec::plan::OwnedFixedTarget;
    /// fn escape(owned: OwnedFixedTarget) -> ArrayBytesTarget<'static> {
    ///     unsafe { owned.target().subdivide(ArraySubset::new_with_shape(vec![4])).unwrap() }
    /// }
    /// ```
    #[must_use]
    pub fn target(&self) -> &ArrayBytesTarget<'_> {
        &self.target
    }

    /// Return a mutable view of the underlying [`ArrayBytesTarget`] that borrows this target.
    ///
    /// This target keeps the backing buffers alive, so the view cannot outlive it:
    /// ```compile_fail,E0515
    /// use zarrs_codec::ArrayBytesTarget;
    /// use zarrs_codec::plan::OwnedFixedTarget;
    /// fn escape(mut owned: OwnedFixedTarget) -> ArrayBytesTarget<'static> {
    ///     owned.target_mut()
    /// }
    /// ```
    #[must_use]
    pub fn target_mut(&mut self) -> ArrayBytesTarget<'_> {
        self.target.reborrow()
    }

    /// Invoke `f` on the stored target, so in-place layout changes (such as
    /// [`permute_axes_in_place`](ArrayBytesTarget::permute_axes_in_place)) persist.
    ///
    /// `f` is generic over the target lifetime, so it cannot move a view out of the stored target.
    pub(crate) fn with_stored_target<R>(
        &mut self,
        f: impl FnOnce(&mut ArrayBytesTarget<'_>) -> R,
    ) -> R {
        f(&mut self.target)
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

    /// Subdivide this target into a take-once [`SubdividedTarget`] of `len` slots, preserving
    /// ownership of the backing [`OwnedOutput`] allocation.
    ///
    /// Slot `index` covers `subsets(index)`, which is called when the slot is taken.
    ///
    /// # Safety
    /// See [`SubdividedTarget::new`].
    pub unsafe fn into_subdivided<'a, F>(self, len: usize, subsets: F) -> SubdividedTarget<'a>
    where
        F: Fn(usize) -> Option<ArraySubset> + Send + Sync + 'a,
    {
        let Self { target, _keepalive } = self;
        SubdividedTarget {
            parent: SubdividedParent::Owned {
                target,
                keepalive: _keepalive,
                zero_slots: false,
            },
            subsets: Box::new(subsets),
            len,
            claims: ClaimBits::new(len),
        }
    }
}

/// Return the bytes of a backing buffer of an [`OwnedOutputInner`] as a `'static` view slice.
///
/// # Safety
/// No other reference to the buffer may exist, and the returned slice must only be accessed
/// through disjoint views while the [`Arc`] holding `cell` is alive.
unsafe fn view_bytes(cell: &UnsafeCell<Vec<MaybeUninit<u8>>>) -> &'static mut [MaybeUninit<u8>] {
    // SAFETY: the caller guarantees exclusive access to the buffer.
    let vec = unsafe { &mut *cell.get() };
    // SAFETY: the caller keeps the allocation alive while the slice is accessed.
    unsafe { std::slice::from_raw_parts_mut(vec.as_mut_ptr(), vec.len()) }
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

/// The parent target of a [`SubdividedTarget`], distinguishing borrowed caller views from views
/// backed by an [`OwnedOutputInner`] so [`SubdividedTarget::take_target`] can attach an ownership
/// keepalive without `transmute`.
enum SubdividedParent<'a> {
    Borrowed(ArrayBytesTarget<'a>),
    Owned {
        target: ArrayBytesTarget<'static>,
        // Declared after `target` so the parent view is dropped before the backing allocation is
        // released.
        keepalive: Arc<OwnedOutputInner>,
        /// Whether the buffers are uninitialized (see [`Init::Lazy`]), so each slot is zeroed when
        /// it is claimed (or counted by its [`SlotInit`] if claimed uninitialized), and unclaimed
        /// slots are zeroed on drop.
        zero_slots: bool,
    },
}

/// Zero every element of `slot` and count them as initialized in `inner`.
fn zero_slot(slot: &mut ArrayBytesTarget<'_>, inner: &OwnedOutputInner) {
    slot.fill_zero();
    // `OwnedOutput::into_array_bytes` reads the count after `Arc::try_unwrap`, which synchronizes
    // with every drop of the `Arc`.
    inner
        .initialized
        .fetch_add(slot.num_elements(), Ordering::Relaxed);
}

/// Computes the subset of the parent target covered by a slot of a [`SubdividedTarget`].
type SlotSubsetFn<'a> = Box<dyn Fn(usize) -> Option<ArraySubset> + Send + Sync + 'a>;

/// A collection of disjoint [`ArrayBytesTarget`]s subdividing a single target, where each slot
/// can be taken at most once across threads.
///
/// Slots are guarded by atomic take-once claim bits so parallel [`IndexedTasks`](super::IndexedTasks)
/// can each claim their own target safely via `&self` without synchronization overhead beyond a
/// single atomic bitwise OR per slot.
/// A slot's view is created when it is taken, so parallel children subdivide the target
/// concurrently rather than the planner subdividing it up front.
pub struct SubdividedTarget<'a> {
    parent: SubdividedParent<'a>,
    subsets: SlotSubsetFn<'a>,
    len: usize,
    claims: ClaimBits,
}

// SAFETY: `ArrayBytesTarget<'a>` is `Send` (asserted above), `subsets` is `Send + Sync`, and
// `Arc<OwnedOutputInner>` is `Send + Sync`. Shared access to `parent` only reads its layout through
// `ArrayBytesTarget::subdivide`. Each slot is guarded by an atomic take-once bit in `claims`, so
// at most one view is ever created per slot, and the constructors' callers guarantee that slot
// subsets are pairwise disjoint, so views handed to different threads never alias.
unsafe impl Sync for SubdividedTarget<'_> {}

impl std::fmt::Debug for SubdividedTarget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubdividedTarget")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<'a> SubdividedTarget<'a> {
    /// Subdivide `target` into `len` take-once slots, consuming `target`.
    ///
    /// Slot `index` covers `subsets(index)`, which is called at most once per slot, by the
    /// thread taking it.
    /// A slot for which `subsets` returns `None` is empty, and [`take`](Self::take) returns `Err`.
    ///
    /// # Safety
    /// For any distinct indices `i` and `j` below `len`, `subsets(i)` and `subsets(j)` must be
    /// disjoint within `target` when both are `Some`, and no other views aliasing `target`'s
    /// backing buffers may be accessed concurrently while this [`SubdividedTarget`] or any target
    /// taken from it is in use.
    pub unsafe fn new<F>(target: ArrayBytesTarget<'a>, len: usize, subsets: F) -> Self
    where
        F: Fn(usize) -> Option<ArraySubset> + Send + Sync + 'a,
    {
        Self {
            parent: SubdividedParent::Borrowed(target),
            subsets: Box::new(subsets),
            len,
            claims: ClaimBits::new(len),
        }
    }

    /// Return the total number of slots (including any empty slots).
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if this subdivided target has zero slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Claim slot `index` and return its subset.
    fn claim_subset(&self, index: usize) -> Result<ArraySubset, CodecError> {
        let len = self.len;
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
        (self.subsets)(index)
            .ok_or_else(|| CodecError::Other(format!("subdivided target slot {index} is empty")))
    }

    /// Atomically claim and take the [`ArrayBytesTarget`] at `index`.
    ///
    /// Each slot may be taken at most once; subsequent calls for the same `index` return `Err`.
    /// The view borrows `self`, which may keep the backing buffers alive, so it cannot outlive `self`:
    /// ```compile_fail,E0515
    /// use zarrs_codec::ArrayBytesTarget;
    /// use zarrs_codec::plan::SubdividedTarget;
    /// fn escape(subdivided: SubdividedTarget<'static>) -> ArrayBytesTarget<'static> {
    ///     subdivided.take(0).unwrap()
    /// }
    /// ```
    /// Callers that move the taken slot into a task that may outlive `self` (such as an
    /// `Outcome::Next` hop under async compute offload) should use [`take_target`](Self::take_target),
    /// which carries ownership of owned backing buffers.
    ///
    /// The slot of a [`new_owned`](Self::new_owned) target is zeroed, so an [`OwnedOutput`] counts it
    /// as initialized whether or not it is written.
    /// Use [`take_uninit`](Self::take_uninit) to skip zeroing a slot that the caller initializes.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `index` is out of bounds, has already been taken, or is empty,
    /// or if its subset has incompatible dimensionality with, or is out-of-bounds of, the target.
    pub fn take(&self, index: usize) -> Result<ArrayBytesTarget<'_>, CodecError> {
        let (slot, _) = self.take_impl(index, true)?;
        Ok(slot)
    }

    /// As [`take`](Self::take), but the slot of a [`new_owned`](Self::new_owned) target is not
    /// zeroed, and is counted as initialized only by [`SlotInit::assume_init`].
    ///
    /// # Errors
    /// See [`take`](Self::take).
    pub fn take_uninit(
        &self,
        index: usize,
    ) -> Result<(ArrayBytesTarget<'_>, SlotInit), CodecError> {
        self.take_impl(index, false)
    }

    /// Claim and take the slot at `index`, zeroing it if `zero` and it is lazily initialized.
    fn take_impl(
        &self,
        index: usize,
        zero: bool,
    ) -> Result<(ArrayBytesTarget<'_>, SlotInit), CodecError> {
        let subset = self.claim_subset(index)?;
        // SAFETY: the claim makes this the only view created for `index`, and the constructor's
        // caller guarantees that the subsets of distinct slots are disjoint.
        match &self.parent {
            SubdividedParent::Borrowed(target) => {
                Ok((unsafe { target.subdivide(subset) }?, SlotInit::NONE))
            }
            SubdividedParent::Owned {
                target,
                keepalive,
                zero_slots,
            } => {
                let mut slot = unsafe { target.subdivide(subset) }?;
                let init = SlotInit::new(&mut slot, keepalive, *zero_slots, zero);
                Ok((slot, init))
            }
        }
    }

    /// Atomically claim and take the slot at `index` as a [`TaskTarget`].
    ///
    /// When `self` is backed by an [`OwnedOutput`] (via [`new_owned`](Self::new_owned) or
    /// [`OwnedFixedTarget::into_subdivided`]), returns [`TaskTarget::Owned`] carrying a cloned
    /// keepalive reference to the backing buffer so the target remains valid even if `self` is
    /// dropped before the child task finishes. Otherwise returns [`TaskTarget::Into`].
    ///
    /// The slot of a [`new_owned`](Self::new_owned) target is zeroed, as in [`take`](Self::take).
    /// Use [`take_target_uninit`](Self::take_target_uninit) to skip zeroing a slot that the caller
    /// initializes.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if `index` is out of bounds, has already been taken, or is empty,
    /// or if its subset has incompatible dimensionality with, or is out-of-bounds of, the target.
    pub fn take_target(&self, index: usize) -> Result<TaskTarget<'a>, CodecError> {
        let (target, _) = self.take_target_impl(index, true)?;
        Ok(target)
    }

    /// As [`take_target`](Self::take_target), but the slot of a [`new_owned`](Self::new_owned)
    /// target is not zeroed, and is counted as initialized only by [`SlotInit::assume_init`] or
    /// [`SlotInit::assume_init_after`].
    ///
    /// # Errors
    /// See [`take_target`](Self::take_target).
    pub fn take_target_uninit(
        &self,
        index: usize,
    ) -> Result<(TaskTarget<'a>, SlotInit), CodecError> {
        self.take_target_impl(index, false)
    }

    /// Claim and take the slot at `index` as a [`TaskTarget`], zeroing it if `zero` and it is
    /// lazily initialized.
    fn take_target_impl(
        &self,
        index: usize,
        zero: bool,
    ) -> Result<(TaskTarget<'a>, SlotInit), CodecError> {
        let subset = self.claim_subset(index)?;
        match &self.parent {
            SubdividedParent::Borrowed(target) => {
                // SAFETY: as in `take_impl`.
                let target = unsafe { target.subdivide(subset) }?;
                Ok((TaskTarget::Into(target), SlotInit::NONE))
            }
            SubdividedParent::Owned {
                target,
                keepalive,
                zero_slots,
            } => {
                // SAFETY: as in `take_impl`.
                let mut target = unsafe { target.subdivide(subset) }?;
                let init = SlotInit::new(&mut target, keepalive, *zero_slots, zero);
                let target = TaskTarget::Owned(OwnedFixedTarget {
                    target,
                    _keepalive: Arc::clone(keepalive),
                });
                Ok((target, init))
            }
        }
    }
}

/// Whether the slot of a [`SubdividedTarget`] taken with [`take_uninit`](SubdividedTarget::take_uninit)
/// or [`take_target_uninit`](SubdividedTarget::take_target_uninit) is initialized.
///
/// An [`OwnedOutput`] of [`SubdividedTarget::new_owned`] counts the slot as initialized only once
/// [`assume_init`](Self::assume_init) is called, and otherwise
/// [`OwnedOutput::into_array_bytes`] fails.
/// For other targets, the slot is not counted, and these methods do nothing.
#[must_use = "a slot is counted as initialized only by `assume_init` or `assume_init_after`"]
pub struct SlotInit {
    /// The backing allocation counting initialized elements, if the slot is lazily initialized.
    owned: Option<Arc<OwnedOutputInner>>,
    num_elements: u64,
}

impl std::fmt::Debug for SlotInit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotInit")
            .field("counted", &self.owned.is_some())
            .field("num_elements", &self.num_elements)
            .finish()
    }
}

impl SlotInit {
    /// A slot that is not counted.
    const NONE: Self = Self {
        owned: None,
        num_elements: 0,
    };

    /// Track the initialization of `slot` of `inner`.
    ///
    /// A slot of a target that is not lazily initialized (`!lazy`) is not counted.
    /// Otherwise, it is zeroed and counted if `zero`, or else counted by the returned [`SlotInit`].
    fn new(
        slot: &mut ArrayBytesTarget<'_>,
        inner: &Arc<OwnedOutputInner>,
        lazy: bool,
        zero: bool,
    ) -> Self {
        if !lazy {
            Self::NONE
        } else if zero {
            zero_slot(slot, inner);
            Self::NONE
        } else {
            Self {
                owned: Some(Arc::clone(inner)),
                num_elements: slot.num_elements(),
            }
        }
    }

    /// Count the slot as initialized.
    ///
    /// # Safety
    /// Every element of the slot (its data and every optional mask) must have been initialized, with
    /// mask bytes of 0 or 1.
    pub unsafe fn assume_init(self) {
        if let Some(inner) = self.owned {
            // `OwnedOutput::into_array_bytes` reads the count after `Arc::try_unwrap`, which
            // synchronizes with the drop of `inner` after this increment.
            inner
                .initialized
                .fetch_add(self.num_elements, Ordering::Relaxed);
        }
    }

    /// Return `task`, which counts the slot as initialized once it completes with `Ok`.
    ///
    /// `task` is returned unchanged if the slot is not counted.
    ///
    /// # Safety
    /// `task` must initialize every element of the slot (its data and every optional mask), with
    /// mask bytes of 0 or 1, before it completes with `Ok`.
    pub unsafe fn assume_init_after<'a>(self, task: Task<'a>) -> Task<'a> {
        if self.owned.is_none() {
            return task;
        }
        task.and_then(move |value, _ctx| {
            // SAFETY: the caller guarantees that `task` initialized the slot.
            unsafe { self.assume_init() };
            Ok(value)
        })
    }
}

impl Drop for SubdividedTarget<'_> {
    fn drop(&mut self) {
        let SubdividedParent::Owned {
            target,
            keepalive,
            zero_slots: true,
        } = &self.parent
        else {
            return;
        };
        let subsets = &self.subsets;
        self.claims.claim_rest(self.len, |index| {
            // A slot that fails to subdivide is not counted, so finalization fails.
            if let Some(subset) = subsets(index)
                // SAFETY: the slot was unclaimed, so this is the only view created for it, and
                // the constructor's caller guarantees that the subsets of distinct slots are
                // disjoint.
                && let Ok(mut slot) = unsafe { target.subdivide(subset) }
            {
                zero_slot(&mut slot, keepalive);
            }
        });
    }
}

impl SubdividedTarget<'static> {
    /// Allocate a fixed-length (or nested optional fixed-length) output buffer of `shape` for
    /// `data_type` and subdivide it into `len` slots covering `subsets`.
    ///
    /// Returns `Ok(None)` if `data_type` is variable-length (not fixed or optional-fixed).
    /// Otherwise returns `Ok(Some((owned_output, subdivided_target)))`.
    ///
    /// The buffer is not zeroed up front.
    /// Instead, the region of a slot is zeroed when it is taken (on the taking thread, just before
    /// it is written), and the regions of slots that were never taken are zeroed when the
    /// [`SubdividedTarget`] is dropped.
    /// [`OwnedOutput::into_array_bytes`] fails unless the slots cover every element.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if the output byte size overflows `usize`.
    ///
    /// # Safety
    /// For any distinct indices `i` and `j` below `len`, `subsets(i)` and `subsets(j)` must be
    /// disjoint within `shape` when both are `Some`.
    pub unsafe fn new_owned<F>(
        data_type: &DataType,
        shape: &[u64],
        len: usize,
        subsets: F,
    ) -> Result<Option<(OwnedOutput, Self)>, CodecError>
    where
        F: Fn(usize) -> Option<ArraySubset> + Send + Sync + 'static,
    {
        let Some((owned, root_target)) = OwnedOutput::new_with_init(data_type, shape, Init::Lazy)?
        else {
            return Ok(None);
        };
        let OwnedFixedTarget { target, _keepalive } = root_target;
        // The caller guarantees that the subsets of distinct slots are disjoint, and every slot is
        // zeroed before a view of it is handed out.
        let subdivided = SubdividedTarget {
            parent: SubdividedParent::Owned {
                target,
                keepalive: _keepalive,
                zero_slots: true,
            },
            subsets: Box::new(subsets),
            len,
            claims: ClaimBits::new(len),
        };
        Ok(Some((owned, subdivided)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copy_fill_value_into;
    use crate::plan::{ComputeCtx, Reads, TaskStep};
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
            let subdivided = Arc::new(unsafe {
                SubdividedTarget::new(target, subsets.len(), move |i| subsets[i].clone())
            });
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
                        crate::array_bytes::decode_into_array_bytes_target_layout(&fill, &mut t)
                            .unwrap();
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
            // SAFETY: single-element disjoint ranges.
            let subdivided = Arc::new(unsafe {
                SubdividedTarget::new(target, len, |i| {
                    Some(ArraySubset::new_with_ranges(&[i as u64..i as u64 + 1]))
                })
            });
            assert_eq!(subdivided.len(), len);

            std::thread::scope(|s| {
                for half in [0usize..50, 50..len] {
                    let sub = Arc::clone(&subdivided);
                    s.spawn(move || {
                        for i in half {
                            let mut t = sub.take(i).unwrap();
                            crate::array_bytes::decode_into_array_bytes_target_layout(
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
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&dt, &shape, subsets.len(), move |i| subsets[i].clone())
        }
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

        let bytes = owned.into_array_bytes().unwrap();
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
                SubdividedTarget::new_owned(&var_dt(), &[4], 1, |_| {
                    Some(ArraySubset::new_with_ranges(&[0..4]))
                })
            }
            .unwrap()
            .is_none()
        );

        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&fixed_dt(1), &[2], 1, |_| {
                Some(ArraySubset::new_with_ranges(&[0..2]))
            })
        }
        .unwrap()
        .unwrap();
        assert!(owned.into_array_bytes().is_err());
        drop(subdivided);
    }

    #[test]
    fn owned_output_early_join_zero_fills_and_nulls() {
        // Nested optional uint16, where only the left half is written.
        let dt = fixed_dt(2).to_optional().to_optional();
        let subsets = [
            Some(ArraySubset::new_with_ranges(&[0..2, 0..2])),
            Some(ArraySubset::new_with_ranges(&[0..2, 2..4])),
        ];
        // SAFETY: left and right halves are pairwise disjoint.
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&dt, &[2, 4], subsets.len(), move |i| subsets[i].clone())
        }
        .unwrap()
        .unwrap();
        let mut fv = 0x1234u16.to_ne_bytes().to_vec();
        fv.extend([1, 1]);
        copy_fill_value_into(&dt, &FillValue::new(fv), &mut subdivided.take(0).unwrap()).unwrap();
        drop(subdivided);

        let bytes = owned.into_array_bytes().unwrap();
        let (inner, outer_mask) = bytes.into_optional().unwrap().into_parts();
        let (data, inner_mask) = inner.into_optional().unwrap().into_parts();
        assert_eq!(outer_mask.as_ref(), &[1, 1, 0, 0, 1, 1, 0, 0]);
        assert_eq!(inner_mask.as_ref(), &[1, 1, 0, 0, 1, 1, 0, 0]);
        let [a, b] = 0x1234u16.to_ne_bytes();
        assert_eq!(
            data.into_fixed().unwrap().as_ref(),
            &[a, b, a, b, 0, 0, 0, 0, a, b, a, b, 0, 0, 0, 0]
        );

        // A slot taken but never written is zero, as is a slot that was never taken.
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&dt, &[3], 2, |i| {
                Some(ArraySubset::new_with_ranges(&[
                    i as u64..i as u64 + 1 + i as u64
                ]))
            })
        }
        .unwrap()
        .unwrap();
        drop(subdivided.take(0).unwrap());
        drop(subdivided);
        let bytes = owned.into_array_bytes().unwrap();
        let (inner, outer_mask) = bytes.into_optional().unwrap().into_parts();
        let (data, inner_mask) = inner.into_optional().unwrap().into_parts();
        assert_eq!(outer_mask.as_ref(), &[0, 0, 0]);
        assert_eq!(inner_mask.as_ref(), &[0, 0, 0]);
        assert_eq!(data.into_fixed().unwrap().as_ref(), &[0; 6]);

        // Slots that do not cover every element prevent finalization.
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&dt, &[4], 2, |i| {
                (i == 0).then(|| ArraySubset::new_with_ranges(&[0..2]))
            })
        }
        .unwrap()
        .unwrap();
        drop(subdivided.take(0).unwrap());
        drop(subdivided);
        assert!(owned.into_array_bytes().is_err());

        // A live slot handle prevents finalization, even after the subdivision is dropped.
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&dt, &[2], 1, |_| {
                Some(ArraySubset::new_with_ranges(&[0..2]))
            })
        }
        .unwrap()
        .unwrap();
        let slot = subdivided.take_target(0).unwrap();
        drop(subdivided);
        assert!(owned.into_array_bytes().is_err());
        drop(slot);
    }

    /// Run a task that completes after one compute step.
    fn run_compute_task(task: Task<'_>) -> Result<(), CodecError> {
        let TaskStep::Deferred(step) = task.into_step() else {
            panic!("expected a deferred task");
        };
        let ctx = ComputeCtx::new(crate::ComputeResources::default());
        step.run(Reads::Missing, &ctx).map(|_| ())
    }

    #[test]
    fn owned_output_uninit_slots_count_only_after_assume_init() {
        let dt = fixed_dt(2).to_optional();
        let new = || {
            // SAFETY: single-element disjoint ranges.
            unsafe {
                SubdividedTarget::new_owned(&dt, &[3], 3, |i| {
                    Some(ArraySubset::new_with_ranges(&[i as u64..i as u64 + 1]))
                })
            }
            .unwrap()
            .unwrap()
        };
        let write = |target: &mut ArrayBytesTarget<'_>, v: u8| {
            let bytes = ArrayBytes::new_flen(vec![v, v]).with_optional_mask(vec![true]);
            crate::array_bytes::decode_into_array_bytes_target_layout(&bytes, target).unwrap();
        };

        // A written slot without `assume_init` is not counted.
        let (owned, subdivided) = new();
        let (mut slot, init) = subdivided.take_uninit(0).unwrap();
        write(&mut slot, 1);
        drop((slot, init));
        drop(subdivided);
        assert!(owned.into_array_bytes().is_err());

        // Written slots counted by `assume_init` (directly or after a task), next to a never-taken
        // slot, which is still zeroed.
        let (owned, subdivided) = new();
        let (mut slot, init) = subdivided.take_uninit(0).unwrap();
        write(&mut slot, 1);
        drop(slot);
        // SAFETY: the slot was written.
        unsafe { init.assume_init() };
        let (target, init) = subdivided.take_target_uninit(2).unwrap();
        let task = Task::compute(move |_| {
            let bytes = ArrayBytes::new_flen(vec![3, 3]).with_optional_mask(vec![true]);
            crate::plan::place_decoded(bytes, target)
        });
        // SAFETY: the task writes the slot.
        run_compute_task(unsafe { init.assume_init_after(task) }).unwrap();
        drop(subdivided);
        let bytes = owned.into_array_bytes().unwrap();
        let (data, mask) = bytes.into_optional().unwrap().into_parts();
        assert_eq!(mask.as_ref(), &[1, 0, 1]);
        assert_eq!(data.into_fixed().unwrap().as_ref(), &[1, 1, 0, 0, 3, 3]);

        // A failed task does not count its slot.
        let (owned, subdivided) = new();
        let (target, init) = subdivided.take_target_uninit(0).unwrap();
        let task = Task::compute(|_| Err(CodecError::Other("fail".to_string())));
        // SAFETY: the task never completes with `Ok`.
        assert!(run_compute_task(unsafe { init.assume_init_after(task) }).is_err());
        drop(target);
        drop(subdivided);
        assert!(owned.into_array_bytes().is_err());
    }

    #[test]
    fn subdivided_target_uninit_slots_of_borrowed_targets() {
        // Borrowed targets are not counted, so `SlotInit` does nothing.
        let mut data = vec![0u8; 2];
        {
            let whole = ArraySubset::new_with_shape([2]);
            // SAFETY: sole view of `data`.
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(&mut data), 1, &[2], whole)
                    .unwrap()
            };
            // SAFETY: single-element disjoint ranges.
            let subdivided = unsafe {
                SubdividedTarget::new(ArrayBytesTarget::from(view), 2, |i| {
                    Some(ArraySubset::new_with_ranges(&[i as u64..i as u64 + 1]))
                })
            };
            let (mut slot, init) = subdivided.take_uninit(0).unwrap();
            crate::array_bytes::decode_into_array_bytes_target_layout(
                &ArrayBytes::new_flen(vec![7]),
                &mut slot,
            )
            .unwrap();
            // SAFETY: the slot was written.
            unsafe { init.assume_init() };
            let (target, _init) = subdivided.take_target_uninit(1).unwrap();
            assert!(matches!(target, TaskTarget::Into(_)));
        }
        assert_eq!(data, [7, 0]);
    }

    #[test]
    fn owned_output_zeroes_unclaimed_slots_over_64_slots() {
        let len = 130usize;
        // SAFETY: single-element disjoint ranges.
        let (owned, subdivided) = unsafe {
            SubdividedTarget::new_owned(&fixed_dt(1), &[len as u64], len, |i| {
                Some(ArraySubset::new_with_ranges(&[i as u64..i as u64 + 1]))
            })
        }
        .unwrap()
        .unwrap();
        for i in (0..len).step_by(3) {
            crate::array_bytes::decode_into_array_bytes_target_layout(
                &ArrayBytes::new_flen(vec![1]),
                &mut subdivided.take(i).unwrap(),
            )
            .unwrap();
        }
        drop(subdivided);
        let bytes = owned.into_array_bytes().unwrap();
        let expected: Vec<u8> = (0..len).map(|i| u8::from(i % 3 == 0)).collect();
        assert_eq!(bytes.into_fixed().unwrap().as_ref(), expected.as_slice());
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
            right.into_subdivided(2, |i| {
                Some(ArraySubset::new_with_ranges(&[
                    i as u64..i as u64 + 1,
                    0..2,
                ]))
            })
        };
        let mut r0 = sub_right.take_target(0).unwrap();
        let mut r1 = sub_right.take_target(1).unwrap();
        drop(sub_right);

        std::thread::scope(|s| {
            s.spawn(move || {
                crate::array_bytes::decode_into_array_bytes_target_layout(
                    &ArrayBytes::new_flen(vec![1u8; 8]),
                    &mut left.target_mut(),
                )
                .unwrap();
            });
            s.spawn(move || {
                r0.with_target_mut(|t| {
                    crate::array_bytes::decode_into_array_bytes_target_layout(
                        &ArrayBytes::new_flen(vec![2u8; 4]),
                        t,
                    )
                })
                .unwrap()
                .unwrap();
                r1.with_target_mut(|t| {
                    crate::array_bytes::decode_into_array_bytes_target_layout(
                        &ArrayBytes::new_flen(vec![3u8; 4]),
                        t,
                    )
                })
                .unwrap()
                .unwrap();
            });
        });

        let bytes = owned.into_array_bytes().unwrap();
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
            crate::array_bytes::decode_into_array_bytes_target_layout(
                &ArrayBytes::new_flen(vec![9u8; 8]),
                &mut root2.target_mut(),
            )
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
        crate::array_bytes::decode_into_array_bytes_target_layout(
            &ArrayBytes::new_flen(vec![0u8, 1, 2, 3, 4, 5]),
            &mut target.target_mut(),
        )
        .unwrap();
        drop(target);
        let bytes = owned.into_array_bytes().unwrap();
        assert_eq!(bytes.into_fixed().unwrap().as_ref(), &[0, 3, 1, 4, 2, 5]);
    }
}
