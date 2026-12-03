//! Deadlock-free per-drive in-flight fetched byte budget.
//!
//! Uses a lock-free atomic fast path (`compare_exchange_weak` on `in_flight` and atomic bitset
//! marks) so uncontended drives never acquire a mutex, allocate waiters, or invoke `Condvar`
//! notifications. Only when `in_flight + bytes > limit` does a task enter the slow path.
//!
//! Enforces two invariants so arbitrarily small budgets (including 1 byte) can never deadlock:
//! 1. Nested reads spawned inside an already-admitted child never wait on an outer budget; they
//!    still charge ancestor budgets non-blockingly so outer siblings observe actual resident bytes.
//! 2. The lowest unfinished child index (`next_unfinished`) always bypasses the budget so ordered
//!    async streams (`FuturesOrdered` / `.buffered(n)`) can never head-of-line deadlock, and sync
//!    Rayon forks also admit whenever `in_flight == 0` so worker threads can never starve.

#[cfg(feature = "async")]
use std::future::Future;
#[cfg(feature = "async")]
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
#[cfg(feature = "async")]
use std::task::{Context, Poll, Waker};

#[cfg(feature = "async")]
use smallvec::SmallVec;
use zarrs_storage::byte_range::ByteRange;

use super::ExternalFetch;

/// Compact atomic finished-child bitset with zero heap allocation for `len <= 64`.
#[derive(Debug)]
enum AtomicFinishedBits {
    Inline(AtomicU64),
    Heap(Box<[AtomicU64]>),
}

impl AtomicFinishedBits {
    fn new(len: usize) -> Self {
        if len <= 64 {
            Self::Inline(AtomicU64::new(0))
        } else {
            let words = len.div_ceil(64);
            let mut vec = Vec::with_capacity(words);
            vec.resize_with(words, || AtomicU64::new(0));
            Self::Heap(vec.into_boxed_slice())
        }
    }

    fn is_set(&self, index: usize) -> bool {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        match self {
            Self::Inline(bits) => word == 0 && (bits.load(Ordering::SeqCst) & bit) != 0,
            Self::Heap(words) => words
                .get(word)
                .is_some_and(|w| (w.load(Ordering::SeqCst) & bit) != 0),
        }
    }

    fn mark(&self, index: usize) {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        match self {
            Self::Inline(bits) => {
                if word == 0 {
                    bits.fetch_or(bit, Ordering::SeqCst);
                }
            }
            Self::Heap(words) => {
                if let Some(w) = words.get(word) {
                    w.fetch_or(bit, Ordering::SeqCst);
                }
            }
        }
    }
}

#[derive(Debug)]
struct SlowState {
    next_unfinished: usize,
    #[cfg(feature = "async")]
    next_waiter_id: u64,
    #[cfg(feature = "async")]
    waiters: Vec<(u64, Waker)>,
}

/// Per-fork fetched byte budget coordinating in-flight encoded reads across sibling children.
#[derive(Debug)]
pub(super) struct ByteBudget<'parent> {
    limit: usize,
    len: usize,
    parent: Option<&'parent ByteBudget<'parent>>,
    in_flight: AtomicUsize,
    /// Number of tasks/threads currently in the slow wait path (Dekker-paired with `in_flight` and
    /// `finished` using `Ordering::SeqCst` to prevent lost wakeups).
    waiters: AtomicUsize,
    finished: AtomicFinishedBits,
    slow: Mutex<SlowState>,
    condvar: Condvar,
}

impl<'parent> ByteBudget<'parent> {
    /// Construct a new budget with `limit` bytes for a fork of `len` children and optional parent.
    pub(super) fn new(
        limit: usize,
        len: usize,
        parent: Option<&'parent ByteBudget<'parent>>,
    ) -> Self {
        Self {
            limit,
            len,
            parent,
            in_flight: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            finished: AtomicFinishedBits::new(len),
            slow: Mutex::new(SlowState {
                next_unfinished: 0,
                #[cfg(feature = "async")]
                next_waiter_id: 0,
                #[cfg(feature = "async")]
                waiters: Vec::new(),
            }),
            condvar: Condvar::new(),
        }
    }

    /// Configured byte limit for this budget.
    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    fn lock_slow(&self) -> MutexGuard<'_, SlowState> {
        self.slow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn advance_next_unfinished(&self, slow: &mut SlowState) -> usize {
        while slow.next_unfinished < self.len && self.finished.is_set(slow.next_unfinished) {
            slow.next_unfinished += 1;
        }
        slow.next_unfinished
    }

    #[cold]
    #[inline(never)]
    fn wake_slow(&self) {
        #[cfg(feature = "async")]
        let wakers: SmallVec<[Waker; 8]> = {
            let mut slow = self.lock_slow();
            slow.waiters.drain(..).map(|(_, w)| w).collect()
        };
        #[cfg(not(feature = "async"))]
        {
            let _slow = self.lock_slow();
        }
        self.condvar.notify_all();
        #[cfg(feature = "async")]
        for waker in wakers {
            waker.wake();
        }
    }

    /// Non-blockingly charge `bytes` against this budget and every ancestor budget (Invariant 1).
    #[cold]
    #[inline(never)]
    fn charge_nested_chain(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut cur = Some(self);
        while let Some(b) = cur {
            b.in_flight.fetch_add(bytes, Ordering::SeqCst);
            cur = b.parent;
        }
    }

    /// Fast release for the common non-nested uncontended case; delegates wakes and ancestor
    /// propagation to `release_slow`.
    #[inline]
    fn release_fast(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.in_flight.fetch_sub(bytes, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 || self.parent.is_some() {
            self.release_slow(bytes);
        }
    }

    /// Cold release path for waking waiters on `self` and releasing `bytes` from ancestor budgets.
    #[cold]
    #[inline(never)]
    fn release_slow(&self, bytes: usize) {
        if self.waiters.load(Ordering::SeqCst) != 0 {
            self.wake_slow();
        }
        let mut cur = self.parent;
        while let Some(b) = cur {
            b.in_flight.fetch_sub(bytes, Ordering::SeqCst);
            if b.waiters.load(Ordering::SeqCst) != 0 {
                b.wake_slow();
            }
            cur = b.parent;
        }
    }

    /// Lock-free fast-path acquisition: reserves `bytes` iff `in_flight + bytes <= limit`.
    #[inline]
    pub(super) fn try_acquire_fast(&self, bytes: usize) -> Option<BudgetPermit<'_>> {
        if bytes == 0 {
            return Some(BudgetPermit::empty());
        }
        if bytes > self.limit {
            return None;
        }
        let mut cur = self.in_flight.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.limit {
                return None;
            }
            match self.in_flight.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if let Some(parent) = self.parent {
                        parent.charge_nested_chain(bytes);
                    }
                    return Some(BudgetPermit {
                        budget: Some(self),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Try to admit a waiter under the slow lock using exact `SeqCst` checks.
    fn try_admit_slow(
        &self,
        slow: &mut SlowState,
        index: usize,
        bytes: usize,
        allow_idle_bypass: bool,
    ) -> Option<BudgetPermit<'_>> {
        let next_unfinished = self.advance_next_unfinished(slow);
        if index == next_unfinished {
            self.in_flight.fetch_add(bytes, Ordering::SeqCst);
            if let Some(parent) = self.parent {
                parent.charge_nested_chain(bytes);
            }
            return Some(BudgetPermit {
                budget: Some(self),
                bytes,
            });
        }
        let mut cur = self.in_flight.load(Ordering::SeqCst);
        loop {
            let can_fit = cur
                .checked_add(bytes)
                .is_some_and(|next| next <= self.limit);
            let idle_bypass = allow_idle_bypass && cur == 0;
            if !can_fit && !idle_bypass {
                return None;
            }
            let next = cur.saturating_add(bytes);
            match self.in_flight.compare_exchange_weak(
                cur,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    if let Some(parent) = self.parent {
                        parent.charge_nested_chain(bytes);
                    }
                    return Some(BudgetPermit {
                        budget: Some(self),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Acquire a permit for child `index` synchronously, taking the lock-free fast path first.
    #[inline]
    pub(super) fn acquire_sync(&self, index: usize, bytes: usize) -> BudgetPermit<'_> {
        if let Some(permit) = self.try_acquire_fast(bytes) {
            return permit;
        }
        self.acquire_sync_slow(index, bytes)
    }

    /// Non-blockingly try to acquire a permit for child `index`, returning `None` when the budget
    /// is full and `index` is not eligible for bypass.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn try_acquire_sync(&self, index: usize, bytes: usize) -> Option<BudgetPermit<'_>> {
        if let Some(permit) = self.try_acquire_fast(bytes) {
            return Some(permit);
        }
        let mut slow = self.lock_slow();
        self.try_admit_slow(&mut slow, index, bytes, true)
    }

    #[cold]
    #[inline(never)]
    fn acquire_sync_slow(&self, index: usize, bytes: usize) -> BudgetPermit<'_> {
        let mut slow = self.lock_slow();
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let permit = loop {
            if let Some(permit) = self.try_admit_slow(&mut slow, index, bytes, true) {
                break permit;
            }
            slow = self
                .condvar
                .wait(slow)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        drop(slow);
        permit
    }

    /// Acquire a permit for child `index` asynchronously on the slow path (after `try_acquire_fast`
    /// returned `None`).
    #[cfg(feature = "async")]
    #[cold]
    #[inline(never)]
    pub(super) fn acquire_async_slow<'a>(
        &'a self,
        index: usize,
        bytes: usize,
    ) -> AcquireFuture<'a> {
        AcquireFuture {
            budget: self,
            index,
            bytes,
            waiter_id: None,
            registered: false,
        }
    }

    /// Mark child `index` finished with a single atomic bit-set, only locking to wake if waiters
    /// are currently registered.
    #[inline]
    pub(super) fn finish_child(&self, index: usize) {
        self.finished.mark(index);
        if self.waiters.load(Ordering::SeqCst) != 0 {
            self.wake_slow();
        }
    }
}

/// Async future resolving to a [`BudgetPermit`] once `bytes` fits in the budget or `index` becomes
/// `next_unfinished`.
#[cfg(feature = "async")]
pub(super) struct AcquireFuture<'a> {
    budget: &'a ByteBudget<'a>,
    index: usize,
    bytes: usize,
    waiter_id: Option<u64>,
    registered: bool,
}

#[cfg(feature = "async")]
impl<'a> Future for AcquireFuture<'a> {
    type Output = BudgetPermit<'a>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let bytes = self.bytes;
        if bytes == 0 {
            return Poll::Ready(BudgetPermit::empty());
        }
        let budget = self.budget;
        let index = self.index;
        let mut slow = budget.lock_slow();
        if !self.registered {
            budget.waiters.fetch_add(1, Ordering::SeqCst);
            self.registered = true;
        }
        if let Some(permit) = budget.try_admit_slow(&mut slow, index, bytes, false) {
            if let Some(id) = self.waiter_id.take() {
                slow.waiters.retain(|(wid, _)| *wid != id);
            }
            if self.registered {
                budget.waiters.fetch_sub(1, Ordering::SeqCst);
                self.registered = false;
            }
            return Poll::Ready(permit);
        }
        let waker = cx.waker().clone();
        if let Some(id) = self.waiter_id {
            if let Some((_, slot)) = slow.waiters.iter_mut().find(|(wid, _)| *wid == id) {
                *slot = waker;
            } else {
                slow.waiters.push((id, waker));
            }
        } else {
            let id = slow.next_waiter_id;
            slow.next_waiter_id = slow.next_waiter_id.wrapping_add(1);
            self.waiter_id = Some(id);
            slow.waiters.push((id, waker));
        }
        Poll::Pending
    }
}

#[cfg(feature = "async")]
impl Drop for AcquireFuture<'_> {
    fn drop(&mut self) {
        if self.registered || self.waiter_id.is_some() {
            let mut slow = self.budget.lock_slow();
            if let Some(id) = self.waiter_id.take() {
                slow.waiters.retain(|(wid, _)| *wid != id);
            }
            if self.registered {
                self.budget.waiters.fetch_sub(1, Ordering::SeqCst);
                self.registered = false;
            }
        }
    }
}

/// RAII permit holding `bytes` charged against a [`ByteBudget`] (and its ancestors).
pub(super) struct BudgetPermit<'a> {
    budget: Option<&'a ByteBudget<'a>>,
    bytes: usize,
}

impl BudgetPermit<'_> {
    #[inline]
    pub(super) fn empty() -> Self {
        Self {
            budget: None,
            bytes: 0,
        }
    }

    #[inline]
    pub(super) fn is_active(&self) -> bool {
        self.budget.is_some()
    }
}

impl Drop for BudgetPermit<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(budget) = self.budget.take() {
            budget.release_fast(self.bytes);
        }
    }
}

/// RAII guard marking a fork child finished on completion, error, or cancellation.
pub(super) struct ChildFinishGuard<'a> {
    budget: Option<&'a ByteBudget<'a>>,
    index: usize,
}

impl<'a> ChildFinishGuard<'a> {
    #[inline]
    pub(super) fn new(budget: Option<&'a ByteBudget<'a>>, index: usize) -> Self {
        Self { budget, index }
    }
}

impl Drop for ChildFinishGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(budget) = self.budget.take() {
            budget.finish_child(self.index);
        }
    }
}

/// Budget context passed from a fork into each child task or nested drive.
#[derive(Copy, Clone, Debug)]
pub(super) enum BudgetContext<'a> {
    /// No fetched byte budget is active.
    None,
    /// Direct child `index` of `budget` (waits on `budget` unless `index == next_unfinished`).
    Child {
        budget: &'a ByteBudget<'a>,
        index: usize,
    },
    /// Nested read inside an already-admitted child (never waits on `budget`; charges only).
    Nested(&'a ByteBudget<'a>),
}

impl<'a> BudgetContext<'a> {
    /// Return the active [`ByteBudget`], if any (used as `parent` for a nested fork's budget).
    #[inline]
    pub(super) fn budget(&self) -> Option<&'a ByteBudget<'a>> {
        match *self {
            Self::None => None,
            Self::Child { budget, .. } | Self::Nested(budget) => Some(budget),
        }
    }

    /// Transition to a non-waiting nested context (Invariant 1) when an admitted child spawns
    /// nested reads.
    #[inline]
    pub(super) fn into_nested(self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Child { budget, .. } | Self::Nested(budget) => Self::Nested(budget),
        }
    }

    /// Return the budget's byte limit, if a budget is active.
    #[inline]
    pub(super) fn limit(&self) -> Option<usize> {
        self.budget().map(ByteBudget::limit)
    }

    /// Acquire a permit synchronously for `bytes` according to this context.
    #[inline]
    pub(super) fn acquire_sync(&self, bytes: usize) -> BudgetPermit<'a> {
        if bytes == 0 {
            return BudgetPermit::empty();
        }
        match *self {
            Self::None => BudgetPermit::empty(),
            Self::Child { budget, index } => budget.acquire_sync(index, bytes),
            Self::Nested(budget) => {
                budget.charge_nested_chain(bytes);
                BudgetPermit {
                    budget: Some(budget),
                    bytes,
                }
            }
        }
    }

    /// Non-blockingly try to acquire a permit synchronously for `bytes` according to this context.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn try_acquire_sync(&self, bytes: usize) -> Option<BudgetPermit<'a>> {
        if bytes == 0 {
            return Some(BudgetPermit::empty());
        }
        match *self {
            Self::None => Some(BudgetPermit::empty()),
            Self::Child { budget, index } => budget.try_acquire_sync(index, bytes),
            Self::Nested(budget) => {
                budget.charge_nested_chain(bytes);
                Some(BudgetPermit {
                    budget: Some(budget),
                    bytes,
                })
            }
        }
    }

    /// Lock-free synchronous fast-path acquisition for async callers; returns `None` only when the
    /// caller must await the slow path.
    #[cfg(feature = "async")]
    #[inline]
    pub(super) fn try_acquire_fast(&self, bytes: usize) -> Option<BudgetPermit<'a>> {
        if bytes == 0 {
            return Some(BudgetPermit::empty());
        }
        match *self {
            Self::None => Some(BudgetPermit::empty()),
            Self::Child { budget, .. } => budget.try_acquire_fast(bytes),
            Self::Nested(budget) => {
                budget.charge_nested_chain(bytes);
                Some(BudgetPermit {
                    budget: Some(budget),
                    bytes,
                })
            }
        }
    }

    /// Acquire a permit asynchronously, using the lock-free fast path and only boxing/awaiting the
    /// slow future when over budget.
    #[cfg(feature = "async")]
    #[inline]
    pub(super) async fn acquire_async(&self, bytes: usize) -> BudgetPermit<'a> {
        if let Some(permit) = self.try_acquire_fast(bytes) {
            return permit;
        }
        match *self {
            Self::Child { budget, index } => {
                Box::pin(budget.acquire_async_slow(index, bytes)).await
            }
            Self::None | Self::Nested(_) => BudgetPermit::empty(),
        }
    }
}

/// Estimate the byte length of a single storage [`ByteRange`] for budget accounting.
#[inline]
pub(super) fn estimate_range_bytes(range: ByteRange, limit: usize) -> usize {
    match range {
        ByteRange::FromStart(_, Some(len)) | ByteRange::Suffix(len) => {
            usize::try_from(len).unwrap_or(usize::MAX)
        }
        // Unbounded full-object reads conservatively reserve the budget limit so concurrent
        // unbounded reads do not bypass the budget while `next_unfinished` still makes progress.
        ByteRange::FromStart(_, None) => limit.max(1),
    }
}

/// Estimate the total byte length of a slice of storage [`ByteRange`]s.
#[inline]
pub(super) fn estimate_ranges_bytes(ranges: &[ByteRange], limit: usize) -> usize {
    ranges.iter().fold(0usize, |acc, &r| {
        acc.saturating_add(estimate_range_bytes(r, limit))
    })
}

/// Estimate the total external bytes fetched by an [`ExternalFetch`].
#[inline]
pub(super) fn estimate_fetch_bytes(fetch: &ExternalFetch<'_>, limit: usize) -> usize {
    match fetch {
        ExternalFetch::SizeOnly => 0,
        ExternalFetch::Single(resolved) => estimate_range_bytes(resolved.external_range(), limit),
        ExternalFetch::ManyPlain(ranges) => estimate_ranges_bytes(ranges, limit),
        ExternalFetch::CoalescedPlain { coalesced, .. }
        | ExternalFetch::Coalesced { coalesced, .. } => {
            estimate_ranges_bytes(&coalesced.fetch_ranges, limit)
        }
        ExternalFetch::Many { ext_ranges, .. } => estimate_ranges_bytes(ext_ranges, limit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finished_bits_inline_and_heap() {
        for len in [1, 64, 65, 130] {
            let bits = AtomicFinishedBits::new(len);
            for i in 0..len {
                assert!(!bits.is_set(i));
            }
            bits.mark(0);
            bits.mark(len - 1);
            assert!(bits.is_set(0));
            assert!(bits.is_set(len - 1));
            if len > 2 {
                assert!(!bits.is_set(1));
            }
        }
    }

    #[cfg(feature = "async")]
    #[test]
    fn one_byte_budget_ordered_async_no_deadlock() {
        use futures::stream::{FuturesOrdered, StreamExt};

        futures::executor::block_on(async {
            let budget = ByteBudget::new(1, 8, None);
            let mut pending = FuturesOrdered::new();
            for idx in 0..8 {
                let budget = &budget;
                pending.push_back(async move {
                    let _finish = ChildFinishGuard::new(Some(budget), idx);
                    let ctx = BudgetContext::Child { budget, index: idx };
                    let _permit = ctx.acquire_async(1024).await;
                    idx
                });
            }
            let mut results = Vec::new();
            while let Some(idx) = pending.next().await {
                results.push(idx);
            }
            assert_eq!(results, (0..8).collect::<Vec<_>>());
            assert_eq!(budget.in_flight.load(Ordering::SeqCst), 0);
            assert_eq!(budget.waiters.load(Ordering::SeqCst), 0);
        });
    }

    #[cfg(feature = "async")]
    #[test]
    fn nested_reads_never_wait_on_outer_budget() {
        futures::executor::block_on(async {
            let outer = ByteBudget::new(1, 2, None);
            let _outer_guard = ChildFinishGuard::new(Some(&outer), 0);
            let outer_ctx = BudgetContext::Child {
                budget: &outer,
                index: 0,
            };
            let outer_permit = outer_ctx.acquire_async(1024).await;
            let inner = ByteBudget::new(1, 3, Some(&outer));
            for j in 0..3 {
                let _inner_guard = ChildFinishGuard::new(Some(&inner), j);
                let inner_ctx = BudgetContext::Child {
                    budget: &inner,
                    index: j,
                };
                let inner_permit = inner_ctx.acquire_async(512).await;
                assert_eq!(outer.in_flight.load(Ordering::SeqCst), 1024 + 512);
                drop(inner_permit);
                assert_eq!(outer.in_flight.load(Ordering::SeqCst), 1024);
            }
            drop(outer_permit);
            assert_eq!(outer.in_flight.load(Ordering::SeqCst), 0);
            assert_eq!(outer.waiters.load(Ordering::SeqCst), 0);
        });
    }
}
