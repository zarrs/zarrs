//! Lazy thread pool and pipelined fork executor for blocking synchronous storage I/O.
//!
//! When a synchronous drive encounters a high-latency store whose `io_target` exceeds the
//! available compute concurrency (for example, sharded partial reads where multiple shards share
//! Rayon threads or a single shard fetches more subchunks than CPU cores), blocking reads are
//! dispatched onto a lazily spawned background I/O pool while compute runs on the calling/Rayon
//! threads. Fast stores (below [`Resources::sync_io_pool_threshold`]) remain inline with zero
//! background threads spawned.
//!
//! Synchronous multi-chunk array reads use the same pool: their chunks run inline under a
//! [`ChunkIoProbe`] until a chunk fetch is found to be slow, and the rest run with
//! [`drive_chunks_on_pool`].

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use rayon::prelude::*;
use smallvec::SmallVec;
use zarrs_codec::plan::{
    ByteSource, ChildStep, ComputeCtx, DeferredStep, IndexedTasks, Outcome, ReadIntent, Reads,
    TaskStep, TaskValue,
};
use zarrs_codec::{CodecError, CodecOptions, CowBytes};
use zarrs_storage::ReadCoalescing;

use super::budget::{
    BudgetContext, BudgetPermit, ByteBudget, ChildFinishGuard, estimate_fetch_bytes,
    estimate_ranges_bytes,
};
use super::coalesce::CoalescedForkGroup;
use super::prefetch::DriveState;
use super::{
    CoalescedIndexedMember, ExternalFetch, IndexedForkWork, PreparedFetch,
    SyncBytesPartialDecoderTraits, advance_planning_step, finish_outcome_sync, io_limit,
    prepare_read_intent, prepare_step, run_coalesced_member_sync, run_group_members_sync,
    sync_fetch_range_slice, sync_fetch_shared_external, with_split_io_target,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::Resources;
use crate::array::codec::CodecIoError;

/// Upper bound on lazily spawned worker threads in the global synchronous I/O pool.
const MAX_GLOBAL_IO_THREADS: usize = 128;

/// Idle duration after which an unused I/O pool worker exits cleanly.
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

type Job = Box<dyn FnOnce() + Send + 'static>;

static NEXT_POOL_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    /// Identity of the [`IoPool`] owning the current thread, or `0` if not an I/O pool worker.
    static CURRENT_POOL_ID: Cell<usize> = const { Cell::new(0) };
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct PoolState {
    queue: VecDeque<Job>,
    threads: usize,
    idle: usize,
    shutdown: bool,
}

/// Lazily spawned thread pool dedicated strictly to blocking storage I/O calls.
///
/// Worker threads never invoke Rayon or nested `IoPool` scopes, preventing pool starvation or
/// lock-order deadlocks.
pub(super) struct IoPool {
    id: usize,
    max_threads: usize,
    inner: Arc<(Mutex<PoolState>, Condvar)>,
}

impl IoPool {
    /// Create a pool that lazily spawns up to `max_threads` (at least 1) worker threads on demand.
    pub(super) fn new(max_threads: usize) -> Self {
        let id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            max_threads: max_threads.max(1),
            inner: Arc::new((
                Mutex::new(PoolState {
                    queue: VecDeque::new(),
                    threads: 0,
                    idle: 0,
                    shutdown: false,
                }),
                Condvar::new(),
            )),
        }
    }

    /// Return the process-wide lazy I/O pool.
    ///
    /// No threads are spawned until a job is actually enqueued.
    pub(super) fn global() -> &'static Self {
        static GLOBAL: OnceLock<IoPool> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(MAX_GLOBAL_IO_THREADS))
    }

    /// Returns `true` if the current thread is a worker of any [`IoPool`].
    ///
    /// Does not initialize [`IoPool::global`].
    #[inline]
    pub(super) fn in_any_pool() -> bool {
        CURRENT_POOL_ID.get() != 0
    }

    fn spawn_worker(&self, index: usize) -> std::io::Result<()> {
        let inner = Arc::clone(&self.inner);
        let id = self.id;
        std::thread::Builder::new()
            .name(format!("zarrs-io-{index}"))
            .spawn(move || {
                struct PoolIdGuard;
                impl Drop for PoolIdGuard {
                    fn drop(&mut self) {
                        CURRENT_POOL_ID.set(0);
                    }
                }
                CURRENT_POOL_ID.set(id);
                let _id_guard = PoolIdGuard;
                loop {
                    let job = {
                        let mut state = lock(&inner.0);
                        loop {
                            if let Some(job) = state.queue.pop_front() {
                                break Some(job);
                            }
                            if state.shutdown {
                                state.threads -= 1;
                                break None;
                            }
                            state.idle += 1;
                            let (guard, timeout) = inner
                                .1
                                .wait_timeout(state, IDLE_TIMEOUT)
                                .unwrap_or_else(PoisonError::into_inner);
                            state = guard;
                            state.idle -= 1;
                            if timeout.timed_out() && state.queue.is_empty() {
                                state.threads -= 1;
                                break None;
                            }
                        }
                    };
                    match job {
                        Some(job) => job(),
                        None => break,
                    }
                }
            })
            .map(|_| ())
    }

    fn enqueue(&self, job: Job) {
        let mut state = lock(&self.inner.0);
        state.queue.push_back(job);
        let need_spawn = state.idle == 0 && state.threads < self.max_threads && !state.shutdown;
        if need_spawn {
            state.threads += 1;
            let idx = state.threads - 1;
            drop(state);
            if self.spawn_worker(idx).is_err() {
                // Fall back gracefully without panicking if the OS refuses to spawn more threads.
                let stranded = {
                    let mut state = lock(&self.inner.0);
                    state.threads -= 1;
                    if state.threads == 0 {
                        std::mem::take(&mut state.queue)
                    } else {
                        self.inner.1.notify_one();
                        VecDeque::new()
                    }
                };
                for orphan in stranded {
                    orphan();
                }
            }
        } else {
            self.inner.1.notify_one();
        }
    }

    /// Execute `f` within a scoped borrow window whose spawned jobs are guaranteed to complete
    /// (and be dropped) before this method returns, even on panic.
    pub(super) fn scope<'env, F, R>(&self, f: F) -> R
    where
        F: for<'scope> FnOnce(&'scope IoScope<'scope, 'env>) -> R,
    {
        struct ScopeWaitGuard(Arc<ScopeState>);
        impl Drop for ScopeWaitGuard {
            fn drop(&mut self) {
                self.0.wait();
            }
        }

        let state = Arc::new(ScopeState::default());
        let wait_guard = ScopeWaitGuard(Arc::clone(&state));
        let scope = IoScope {
            pool: self,
            state: Arc::clone(&state),
            _scope: PhantomData,
            _env: PhantomData,
        };
        let result = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        // Block until every spawned job has completed and been dropped before `'scope` ends.
        drop(wait_guard);
        if let Some(panic) = lock(&state.panic).take() {
            resume_unwind(panic);
        }
        match result {
            Ok(result) => result,
            Err(panic) => resume_unwind(panic),
        }
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        let mut state = lock(&self.inner.0);
        state.shutdown = true;
        self.inner.1.notify_all();
    }
}

#[derive(Default)]
struct ScopeState {
    pending: Mutex<usize>,
    completed: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl ScopeState {
    fn start(&self) {
        *lock(&self.pending) += 1;
    }

    fn finish(&self, panic: Option<Box<dyn Any + Send>>) {
        if let Some(p) = panic {
            let mut slot = lock(&self.panic);
            if slot.is_none() {
                *slot = Some(p);
            }
        }
        let mut pending = lock(&self.pending);
        *pending -= 1;
        if *pending == 0 {
            self.completed.notify_all();
        }
    }

    fn wait(&self) {
        let mut pending = lock(&self.pending);
        while *pending > 0 {
            pending = self
                .completed
                .wait(pending)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Scoped handle for spawning borrowed blocking I/O jobs onto an [`IoPool`].
pub(super) struct IoScope<'scope, 'env: 'scope> {
    pool: &'scope IoPool,
    state: Arc<ScopeState>,
    _scope: PhantomData<&'scope mut &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}

impl<'scope, 'env: 'scope> IoScope<'scope, 'env> {
    /// Spawn a blocking job borrowing from `'scope` / `'env` onto the pool.
    pub(super) fn spawn<F>(&self, job: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        struct ScopeJobGuard {
            state: Arc<ScopeState>,
            finished: bool,
        }
        impl ScopeJobGuard {
            fn finish(&mut self, panic: Option<Box<dyn Any + Send>>) {
                if !self.finished {
                    self.finished = true;
                    self.state.finish(panic);
                }
            }
        }
        impl Drop for ScopeJobGuard {
            fn drop(&mut self) {
                if !self.finished {
                    self.finished = true;
                    self.state.finish(None);
                }
            }
        }

        self.state.start();
        let mut guard = ScopeJobGuard {
            state: Arc::clone(&self.state),
            finished: false,
        };
        let wrapped: Box<dyn FnOnce() + Send + 'scope> = Box::new(move || {
            let res = catch_unwind(AssertUnwindSafe(move || {
                // Move `job` inside `catch_unwind` so even a panicking Drop of captured values
                // finishes and is caught before `guard.finish` unblocks `IoPool::scope`.
                let job = job;
                job();
            }));
            guard.finish(res.err());
        });
        // SAFETY: `IoPool::scope` waits until `state.pending == 0` (even when `f` or any job
        // panics) before returning, guaranteeing every job has completed and been dropped before
        // `'scope` ends.
        let erased: Job =
            unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'scope>, Job>(wrapped) };
        self.pool.enqueue(erased);
    }
}

/// Decision for how a synchronous fork should dispatch its storage reads.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum SyncIoDispatch {
    /// Run all reads inline on the calling / Rayon compute threads.
    Inline,
    /// Dispatch blocking reads onto [`IoPool::global`] pipelined with compute.
    IoPool,
    /// No storage request latency has been observed yet; probe the first external read inline.
    ProbeFirst { threshold_ns: u64 },
}

/// Decide whether a synchronous fork with `io_outer` concurrent I/O slots and `compute_outer`
/// compute slots should offload blocking reads to [`IoPool::global`], given the storage request
/// latency measured so far.
#[inline]
pub(super) fn classify_sync_io_dispatch(
    io_outer: usize,
    compute_outer: usize,
    resources: &Resources,
    measured_io_ns: Option<u64>,
) -> SyncIoDispatch {
    if io_outer <= 1 {
        return SyncIoDispatch::Inline;
    }
    let effective_compute = compute_outer.min(rayon::current_num_threads()).max(1);
    if io_outer <= effective_compute {
        return SyncIoDispatch::Inline;
    }
    let Some(threshold) = resources.sync_io_pool_threshold() else {
        return SyncIoDispatch::Inline;
    };
    if IoPool::in_any_pool() {
        return SyncIoDispatch::Inline;
    }
    let threshold_ns = u64::try_from(threshold.as_nanos()).unwrap_or(u64::MAX);
    if threshold_ns == 0 {
        return SyncIoDispatch::IoPool;
    }
    match measured_io_ns {
        Some(ns) if ns >= threshold_ns => SyncIoDispatch::IoPool,
        Some(_) => SyncIoDispatch::Inline,
        None => SyncIoDispatch::ProbeFirst { threshold_ns },
    }
}

/// Fork-wide arguments for [`drive_fork_adaptive`].
pub(super) struct AdaptiveFork<'r, 'a, 'b, H: ?Sized> {
    /// Indexed children (required for [`IndexedForkWork::SingleChild`] and indexed group members).
    pub(super) indexed: Option<&'r (dyn IndexedTasks<'a> + 'a)>,
    pub(super) coalescing: Option<ReadCoalescing>,
    pub(super) wants_values: bool,
    pub(super) compute_outer: usize,
    /// Per-child resources from [`super::split_fork_resources`].
    pub(super) base_resources: &'r Resources,
    pub(super) parent_io_target: usize,
    pub(super) input: &'r H,
    pub(super) options: &'r CodecOptions,
    pub(super) state: &'r DriveState,
    pub(super) parent_budget: BudgetContext<'b>,
}

/// Values produced by one fork work unit, tagged with their child index.
pub(super) type UnitValues<'a> = SmallVec<[(usize, TaskValue<'a>); 1]>;

/// Decide how a synchronous fork runs its remaining `items`, probing storage latency first if this
/// drive has no sample yet.
///
/// Returns `Break(values)`  once every item has run on [`IoPool::global`], or `Continue(prefix)` with
/// the values of any probed items when the caller should run the items left in `items` inline.
#[inline]
pub(super) fn drive_fork_adaptive<'a, T, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fork: &AdaptiveFork<'_, 'a, '_, H>,
    items: &mut impl ExactSizeIterator<Item = T>,
    into_unit: impl FnMut(T) -> Result<IndexedForkWork<'a>, CodecError>,
) -> Result<ControlFlow<Vec<UnitValues<'a>>, Vec<UnitValues<'a>>>, CodecIoError> {
    let io_outer = io_limit(items.len(), fork.parent_io_target);
    match classify_sync_io_dispatch(
        io_outer,
        fork.compute_outer,
        fork.base_resources,
        fork.state.measured_io_ns(),
    ) {
        SyncIoDispatch::Inline => Ok(ControlFlow::Continue(Vec::new())),
        SyncIoDispatch::IoPool => drive_fork_offloaded(fork, None, items, into_unit),
        SyncIoDispatch::ProbeFirst { threshold_ns } => {
            drive_fork_offloaded(fork, Some(threshold_ns), items, into_unit)
        }
    }
}

/// The non-inline part of [`drive_fork_adaptive`]: probe against `probe_threshold_ns` if given,
/// then run the remaining items on the pool.
#[inline(never)]
fn drive_fork_offloaded<'a, T, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fork: &AdaptiveFork<'_, 'a, '_, H>,
    probe_threshold_ns: Option<u64>,
    items: &mut impl ExactSizeIterator<Item = T>,
    mut into_unit: impl FnMut(T) -> Result<IndexedForkWork<'a>, CodecError>,
) -> Result<ControlFlow<Vec<UnitValues<'a>>, Vec<UnitValues<'a>>>, CodecIoError> {
    let mut values = Vec::new();
    if let Some(threshold_ns) = probe_threshold_ns {
        // Run items one at a time until one of them times a storage request.
        let probe = UnitRunner::new(fork, 1, 1);
        while fork.state.measured_io_ns().is_none()
            && let Some(item) = items.next()
        {
            let unit_values = probe.run_inline(into_unit(item)?, fork.parent_budget)?;
            if fork.wants_values {
                values.push(unit_values);
            }
        }
        if items.len() < 2
            || fork
                .state
                .measured_io_ns()
                .is_none_or(|ns| ns < threshold_ns)
        {
            return Ok(ControlFlow::Continue(values));
        }
    }

    let units = items.map(into_unit).collect::<Result<Vec<_>, _>>()?;
    drive_units_on_pool(fork, units, &mut values)?;
    Ok(ControlFlow::Break(values))
}

/// Run fork work `units` with blocking fetches on [`IoPool::global`] pipelined with compute,
/// appending their values to `values`.
fn drive_units_on_pool<'a, H: SyncBytesPartialDecoderTraits + ?Sized>(
    fork: &AdaptiveFork<'_, 'a, '_, H>,
    units: Vec<IndexedForkWork<'a>>,
    values: &mut Vec<UnitValues<'a>>,
) -> Result<(), CodecIoError> {
    let remaining = units.len();
    let io_outer = io_limit(remaining, fork.parent_io_target);
    let member_outer = (fork.compute_outer / remaining.min(fork.compute_outer).max(1)).max(1);
    let runner = UnitRunner::new(fork, io_outer, member_outer);
    let local_budget = (io_outer > 1)
        .then(|| {
            fork.base_resources
                .fetched_bytes_limit()
                .map(|limit| ByteBudget::new(limit, remaining, fork.parent_budget.budget()))
        })
        .flatten();
    let budget_limit = local_budget
        .as_ref()
        .map(ByteBudget::limit)
        .or_else(|| fork.parent_budget.limit());
    run_pipelined_on_pool(
        IoPool::global(),
        units.into_iter(),
        io_outer,
        fork.compute_outer,
        local_budget.as_ref(),
        fork.parent_budget,
        |unit| runner.prepare(unit, budget_limit),
        &|job| runner.fetch(job),
        &|ready, permit, budget| runner.compute(ready, permit, budget),
        |unit_values| {
            if fork.wants_values {
                values.push(unit_values);
            }
        },
    )
}

/// A chunk of a multi-chunk array read, prepared on the calling thread for
/// [`drive_chunks_on_pool`].
pub(crate) enum ChunkWork<F, P> {
    /// A blocking storage fetch, whose result is computed on the calling/Rayon threads.
    Fetch { job: F, budget_bytes: usize },
    /// A retrieval run entirely on an I/O pool worker (fetch and decode).
    Pool { job: P, budget_bytes: usize },
}

const PROBE_UNSAMPLED: u8 = 0;
const PROBE_FAST: u8 = 1;
const PROBE_SLOW: u8 = 2;

/// Samples the storage latency of the chunks of a synchronous multi-chunk read as they run inline,
/// and stops them once the store is found to be slow, so the rest can run with
/// [`drive_chunks_on_pool`].
pub(crate) struct ChunkIoProbe {
    state: AtomicU8,
    threshold_ns: u64,
}

impl ChunkIoProbe {
    /// Create a probe for a read of `num_chunks` chunks, or `None` if the I/O pool cannot help it
    /// (`io_outer <= compute_outer`, no [`Resources::sync_io_pool_threshold`], or already on a pool
    /// worker).
    pub(crate) fn new(
        num_chunks: usize,
        io_outer: usize,
        compute_outer: usize,
        resources: &Resources,
    ) -> Option<Self> {
        if num_chunks < 2 {
            return None;
        }
        match classify_sync_io_dispatch(io_outer.min(num_chunks), compute_outer, resources, None) {
            SyncIoDispatch::Inline => None,
            SyncIoDispatch::IoPool => Some(Self {
                state: AtomicU8::new(PROBE_SLOW),
                threshold_ns: 0,
            }),
            SyncIoDispatch::ProbeFirst { threshold_ns } => Some(Self {
                state: AtomicU8::new(PROBE_UNSAMPLED),
                threshold_ns,
            }),
        }
    }

    /// Start running a chunk inline, or return `None` if the store has been found to be slow and
    /// the chunk should be deferred.
    ///
    /// Until the store has been sampled, the returned sample is timed: finish it with
    /// [`ChunkIoProbe::end_fetch`] or [`ChunkIoProbe::end_run`].
    #[inline]
    pub(crate) fn begin(&self) -> Option<ChunkIoSample> {
        match self.state.load(Ordering::Relaxed) {
            PROBE_FAST => Some(ChunkIoSample(None)),
            PROBE_SLOW => None,
            _ => Some(ChunkIoSample(Some(std::time::Instant::now()))),
        }
    }

    /// Finish a sample that timed a single storage request.
    #[inline]
    pub(crate) fn end_fetch(&self, sample: ChunkIoSample) {
        if let ChunkIoSample(Some(start)) = sample {
            self.record(start, true);
        }
    }

    /// Finish a sample that timed a whole chunk retrieval.
    ///
    /// Its time bounds the chunk's request latency from above, so it can show the store is fast but
    /// not that it is slow, since decoding may have taken the time.
    #[inline]
    pub(crate) fn end_run(&self, sample: ChunkIoSample) {
        if let ChunkIoSample(Some(start)) = sample {
            self.record(start, false);
        }
    }

    #[cold]
    fn record(&self, start: std::time::Instant, may_be_slow: bool) {
        let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let state = if elapsed_ns < self.threshold_ns {
            PROBE_FAST
        } else if may_be_slow {
            PROBE_SLOW
        } else {
            return;
        };
        let _ = self.state.compare_exchange(
            PROBE_UNSAMPLED,
            state,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }
}

/// A chunk started with [`ChunkIoProbe::begin`], timed if the store is yet to be sampled.
#[derive(Copy, Clone)]
pub(crate) struct ChunkIoSample(Option<std::time::Instant>);

impl ChunkIoSample {
    /// Restart the timer of a timed sample, to time only what follows.
    #[inline]
    pub(crate) fn restart(self) -> Self {
        Self(self.0.map(|_| std::time::Instant::now()))
    }

    /// Returns `true` if the chunk is being timed.
    #[inline]
    pub(crate) fn is_timed(self) -> bool {
        self.0.is_some()
    }
}

/// A chunk job run on an [`IoPool`] worker.
enum ChunkJob<F, P> {
    Fetch(F),
    Run(P),
}

/// A chunk whose pool job has finished.
enum ChunkReady<Fetched, Out> {
    Fetched(Fetched),
    Done(Out),
}

/// Run the chunks `items` of a synchronous multi-chunk read with up to `io_outer` blocking requests
/// in flight on [`IoPool::global`], pipelined with up to `compute_outer` concurrent computes.
///
/// Each chunk is prepared on the calling thread. A [`ChunkWork::Fetch`] runs `fetch` on the pool and
/// `compute` on the calling/Rayon threads, and a [`ChunkWork::Pool`] runs `run` on the pool. Fetched
/// chunks are held under a [`Resources::fetched_bytes_limit`] budget.
#[expect(clippy::too_many_arguments)]
pub(crate) fn drive_chunks_on_pool<Item, F, P, Fetched, Out, E>(
    items: Vec<Item>,
    io_outer: usize,
    compute_outer: usize,
    resources: &Resources,
    mut prepare: impl FnMut(Item) -> Result<ChunkWork<F, P>, E>,
    fetch: &(impl Fn(F) -> Result<Fetched, E> + Sync),
    compute: &(impl Fn(Fetched) -> Result<Out, E> + Sync),
    run: &(impl Fn(P) -> Result<Out, E> + Sync),
    on_output: impl FnMut(Out),
) -> Result<(), E>
where
    F: Send,
    P: Send,
    Fetched: Send,
    Out: Send,
    E: Send,
{
    let io_outer = io_outer.min(items.len()).max(1);
    let local_budget = resources
        .fetched_bytes_limit()
        .map(|limit| ByteBudget::new(limit, items.len(), None));
    run_pipelined_on_pool(
        IoPool::global(),
        items.into_iter(),
        io_outer,
        compute_outer,
        local_budget.as_ref(),
        BudgetContext::None,
        |item| {
            Ok(match prepare(item)? {
                ChunkWork::Fetch { job, budget_bytes } => PoolWorkItem::Fetch {
                    budget_bytes,
                    job: ChunkJob::Fetch(job),
                },
                ChunkWork::Pool { job, budget_bytes } => PoolWorkItem::Fetch {
                    budget_bytes,
                    job: ChunkJob::Run(job),
                },
            })
        },
        &|job| match job {
            ChunkJob::Fetch(job) => fetch(job).map(ChunkReady::Fetched),
            ChunkJob::Run(job) => run(job).map(ChunkReady::Done),
        },
        &|ready, permit, _budget| {
            let out = match ready {
                ChunkReady::Fetched(fetched) => compute(fetched),
                ChunkReady::Done(out) => Ok(out),
            };
            drop(permit);
            out
        },
        on_output,
    )
}

/// Result of preparing one work item prior to deciding whether it needs blocking I/O.
enum PoolWorkItem<Job, Ready> {
    /// Item requires no external storage read (skip or in-memory/prefetched hit).
    Ready(Ready),
    /// Item requires a blocking storage fetch with estimated `budget_bytes` on the I/O pool.
    Fetch { budget_bytes: usize, job: Job },
}

struct CompletedFetch<'b, Ready, E> {
    work_idx: usize,
    result: Option<Result<Ready, E>>,
    permit: BudgetPermit<'b>,
}

/// Execute `items` with up to `io_outer` concurrent blocking I/O fetches on `pool` pipelined with up
/// to `compute_outer` concurrent compute steps (inline when `compute_outer <= 1`, or on Rayon when
/// `compute_outer > 1`), respecting `local_budget` / `parent_budget` without deadlocking.
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_pipelined_on_pool<'env, Item, Job, Ready, Out, E>(
    pool: &IoPool,
    items: impl ExactSizeIterator<Item = Item>,
    io_outer: usize,
    compute_outer: usize,
    local_budget: Option<&'env ByteBudget<'env>>,
    parent_budget: BudgetContext<'env>,
    mut prepare: impl FnMut(Item) -> Result<PoolWorkItem<Job, Ready>, E>,
    fetch: &(impl Fn(Job) -> Result<Ready, E> + Sync),
    compute: &(impl Fn(Ready, BudgetPermit<'env>, BudgetContext<'env>) -> Result<Out, E> + Sync),
    mut on_output: impl FnMut(Out),
) -> Result<(), E>
where
    Job: Send + 'env,
    Ready: Send + 'env,
    Out: Send,
    E: Send + 'env,
{
    let mut items = items.enumerate();
    let nested_budget =
        local_budget.map_or_else(|| parent_budget.into_nested(), BudgetContext::Nested);
    let events: (Mutex<VecDeque<CompletedFetch<'env, Ready, E>>>, Condvar) =
        (Mutex::new(VecDeque::new()), Condvar::new());
    let cancelled = AtomicBool::new(false);

    let first_err = pool.scope(|io_scope| {
        let mut pending_fetch: Option<(usize, usize, Job)> = None;
        let mut io_in_flight: usize = 0;
        let mut first_err: Option<E> = None;

        macro_rules! refill_io {
            ($allow_idle_block:expr) => {
                while first_err.is_none() && io_in_flight < io_outer {
                    let (work_idx, budget_bytes, job) = if let Some(pending) = pending_fetch.take()
                    {
                        pending
                    } else if let Some((work_idx, item)) = items.next() {
                        match prepare(item) {
                            Ok(PoolWorkItem::Ready(ready)) => {
                                let _finish = ChildFinishGuard::new(local_budget, work_idx);
                                match compute(ready, BudgetPermit::empty(), nested_budget) {
                                    Ok(out) => {
                                        on_output(out);
                                        continue;
                                    }
                                    Err(err) => {
                                        first_err = Some(err);
                                        cancelled.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                            Ok(PoolWorkItem::Fetch { budget_bytes, job }) => {
                                (work_idx, budget_bytes, job)
                            }
                            Err(err) => {
                                if let Some(budget) = local_budget {
                                    budget.finish_child(work_idx);
                                }
                                first_err = Some(err);
                                cancelled.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    } else {
                        break;
                    };

                    let item_budget = local_budget.map_or(parent_budget, |budget| {
                        BudgetContext::Child {
                            budget,
                            index: work_idx,
                        }
                    });
                    let permit = if let Some(permit) = item_budget.try_acquire_sync(budget_bytes) {
                        permit
                    } else if $allow_idle_block && io_in_flight == 0 {
                        // Only safe when no `ready_batch` permits are held on this thread:
                        // every prior index has already finished, so Invariant 2 admits immediately.
                        item_budget.acquire_sync(budget_bytes)
                    } else {
                        pending_fetch = Some((work_idx, budget_bytes, job));
                        break;
                    };

                    io_in_flight += 1;
                    let events_ref = &events;
                    let cancelled_ref = &cancelled;
                    io_scope.spawn(move || {
                        let (result, permit) = if cancelled_ref.load(Ordering::Relaxed) {
                            drop(permit);
                            (None, BudgetPermit::empty())
                        } else {
                            (Some(fetch(job)), permit)
                        };
                        let mut q = lock(&events_ref.0);
                        q.push_back(CompletedFetch {
                            work_idx,
                            result,
                            permit,
                        });
                        events_ref.1.notify_one();
                    });
                }
            };
        }

        let run_completed = |done: CompletedFetch<'env, Ready, E>| -> Result<Option<Out>, E> {
            let _finish = ChildFinishGuard::new(local_budget, done.work_idx);
            match done.result {
                None => Ok(None),
                Some(Err(err)) => {
                    cancelled.store(true, Ordering::Relaxed);
                    Err(err)
                }
                Some(Ok(ready)) => compute(ready, done.permit, nested_budget)
                    .map(Some)
                    .inspect_err(|_| cancelled.store(true, Ordering::Relaxed)),
            }
        };

        loop {
            refill_io!(true);

            if first_err.is_some() {
                break;
            }
            if io_in_flight == 0 {
                if pending_fetch.is_none() {
                    break;
                }
                continue;
            }

            let all_submitted = pending_fetch.is_none() && items.len() == 0;
            let batch_cap = if compute_outer <= 1 {
                1
            } else if all_submitted {
                io_in_flight
            } else {
                compute_outer
            };

            let mut ready_batch: SmallVec<[CompletedFetch<'env, Ready, E>; 4]> = SmallVec::new();
            {
                let mut q = lock(&events.0);
                while q.is_empty() {
                    q = events.1.wait(q).unwrap_or_else(PoisonError::into_inner);
                }
                while ready_batch.len() < batch_cap {
                    let Some(done) = q.pop_front() else {
                        break;
                    };
                    ready_batch.push(done);
                }
            }
            io_in_flight -= ready_batch.len();

            // Overlap the next I/O wave with CPU compute whenever budget permits, without blocking
            // while `ready_batch` still holds permits on this thread.
            refill_io!(false);

            if first_err.is_some() {
                break;
            }

            if ready_batch.len() == 1 || compute_outer <= 1 {
                for done in ready_batch {
                    match run_completed(done) {
                        Ok(Some(out)) => on_output(out),
                        Ok(None) => {}
                        Err(err) => {
                            first_err = Some(err);
                            break;
                        }
                    }
                }
            } else {
                let results: Vec<Result<Option<Out>, E>> = ready_batch
                    .into_vec()
                    .concurrent_limit(compute_outer)
                    .map(run_completed)
                    .collect();
                for res in results {
                    match res {
                        Ok(Some(out)) => on_output(out),
                        Ok(None) => {}
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
            }
        }

        first_err
    });

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// A fork work unit's blocking storage fetch, run on an [`IoPool`] worker.
enum UnitJob<'a> {
    Read {
        child_idx: usize,
        source: ByteSource<'a>,
        intent: ReadIntent,
    },
    Step {
        child_idx: usize,
        step: DeferredStep<'a>,
    },
    Group {
        group: CoalescedForkGroup,
        members: SmallVec<[CoalescedIndexedMember<'a>; 1]>,
    },
}

/// A fork work unit whose reads are resolved, ready for compute.
enum UnitReady<'a, 'r> {
    Skip,
    Child {
        child_idx: usize,
        reads: Reads<'a>,
    },
    Outcome {
        child_idx: usize,
        outcome: Outcome<'a>,
    },
    Step {
        child_idx: usize,
        step: DeferredStep<'a>,
        reads: Reads<'a>,
    },
    Group {
        group: CoalescedForkGroup,
        members: SmallVec<[CoalescedIndexedMember<'a>; 1]>,
        raw: Option<SmallVec<[CowBytes<'r>; 1]>>,
    },
}

/// Runs [`IndexedForkWork`] units split into prepare (caller), fetch (I/O pool) and compute phases.
struct UnitRunner<'r, 'a, H: ?Sized> {
    indexed: Option<&'r (dyn IndexedTasks<'a> + 'a)>,
    coalescing: Option<ReadCoalescing>,
    wants_values: bool,
    input: &'r H,
    options: &'r CodecOptions,
    state: &'r DriveState,
    unit_resources: Resources,
    member_resources: Resources,
    member_outer: usize,
}

impl<'r, 'a, H: SyncBytesPartialDecoderTraits + ?Sized> UnitRunner<'r, 'a, H> {
    fn new(fork: &AdaptiveFork<'r, 'a, '_, H>, unit_outer: usize, member_outer: usize) -> Self {
        let unit_resources = with_split_io_target(
            fork.base_resources.clone(),
            fork.parent_io_target,
            unit_outer,
        );
        let member_resources = with_split_io_target(
            unit_resources.clone(),
            unit_resources.io_target(),
            member_outer,
        );
        Self {
            indexed: fork.indexed,
            coalescing: fork.coalescing,
            wants_values: fork.wants_values,
            input: fork.input,
            options: fork.options,
            state: fork.state,
            unit_resources,
            member_resources,
            member_outer,
        }
    }

    fn indexed(&self) -> Result<&'r (dyn IndexedTasks<'a> + 'a), CodecError> {
        self.indexed
            .ok_or_else(|| CodecError::Other("indexed fork unit without indexed tasks".to_string()))
    }

    /// Run a unit to completion on the calling thread.
    fn run_inline(
        &self,
        unit: IndexedForkWork<'a>,
        budget: BudgetContext<'_>,
    ) -> Result<UnitValues<'a>, CodecIoError> {
        match self.prepare(unit, budget.limit())? {
            PoolWorkItem::Ready(ready) => self.compute(ready, BudgetPermit::empty(), budget),
            PoolWorkItem::Fetch { budget_bytes, job } => {
                let permit = budget.acquire_sync(budget_bytes);
                let ready = self.fetch(job)?;
                let budget = if permit.is_active() {
                    budget.into_nested()
                } else {
                    budget
                };
                self.compute(ready, permit, budget)
            }
        }
    }

    /// Resolve a unit's reads without blocking I/O where possible, otherwise return its fetch job.
    fn prepare(
        &self,
        unit: IndexedForkWork<'a>,
        budget_limit: Option<usize>,
    ) -> Result<PoolWorkItem<UnitJob<'a>, UnitReady<'a, 'r>>, CodecIoError> {
        match unit {
            IndexedForkWork::SingleChild { child_idx, step } => match step {
                ChildStep::Skip => Ok(PoolWorkItem::Ready(UnitReady::Skip)),
                ChildStep::Compute { hint } if hint.compute_bytes == 0 => {
                    // Advance zero-cost planning hops (e.g. partial subchunk or crc32c framing) so
                    // the underlying external read is exposed to the pool.
                    let ctx = ComputeCtx::new(self.unit_resources.compute().clone());
                    let outcome = self.indexed()?.compute(child_idx, Reads::Missing, &ctx)?;
                    let step = advance_planning_step(TaskStep::Ready(outcome), &ctx)?;
                    self.prepare_task(child_idx, step, budget_limit)
                }
                ChildStep::Compute { .. } => Ok(PoolWorkItem::Ready(UnitReady::Child {
                    child_idx,
                    reads: Reads::Missing,
                })),
                ChildStep::Read { source, intent, .. } => {
                    match prepare_read_intent(Some(&source), &intent, self.coalescing)? {
                        PreparedFetch::Immediate(reads) => {
                            Ok(PoolWorkItem::Ready(UnitReady::Child { child_idx, reads }))
                        }
                        PreparedFetch::External { fetch, size_source } => {
                            if let Some(reads) = self.try_serve(&fetch, size_source)? {
                                return Ok(PoolWorkItem::Ready(UnitReady::Child {
                                    child_idx,
                                    reads,
                                }));
                            }
                            Ok(PoolWorkItem::Fetch {
                                budget_bytes: budget_limit
                                    .map_or(0, |limit| estimate_fetch_bytes(&fetch, limit)),
                                job: UnitJob::Read {
                                    child_idx,
                                    source,
                                    intent,
                                },
                            })
                        }
                    }
                }
            },
            IndexedForkWork::SingleTask { child_idx, step } => {
                self.prepare_task(child_idx, step, budget_limit)
            }
            IndexedForkWork::Group { group, members } => Ok(PoolWorkItem::Fetch {
                budget_bytes: budget_limit
                    .map_or(0, |limit| estimate_ranges_bytes(&group.fetch_ranges, limit)),
                job: UnitJob::Group { group, members },
            }),
        }
    }

    fn prepare_task(
        &self,
        child_idx: usize,
        step: TaskStep<'a>,
        budget_limit: Option<usize>,
    ) -> Result<PoolWorkItem<UnitJob<'a>, UnitReady<'a, 'r>>, CodecIoError> {
        let step = match step {
            TaskStep::Ready(outcome) => {
                return Ok(PoolWorkItem::Ready(UnitReady::Outcome {
                    child_idx,
                    outcome,
                }));
            }
            TaskStep::Deferred(step) => step,
        };
        match prepare_step(&step, self.coalescing)? {
            PreparedFetch::Immediate(reads) => Ok(PoolWorkItem::Ready(UnitReady::Step {
                child_idx,
                step,
                reads,
            })),
            PreparedFetch::External { fetch, size_source } => {
                if let Some(reads) = self.try_serve(&fetch, size_source)? {
                    return Ok(PoolWorkItem::Ready(UnitReady::Step {
                        child_idx,
                        step,
                        reads,
                    }));
                }
                let budget_bytes =
                    budget_limit.map_or(0, |limit| estimate_fetch_bytes(&fetch, limit));
                Ok(PoolWorkItem::Fetch {
                    budget_bytes,
                    job: UnitJob::Step { child_idx, step },
                })
            }
        }
    }

    /// Serve an external fetch from the drive's prefetched window, if possible.
    fn try_serve(
        &self,
        fetch: &ExternalFetch<'_>,
        size_source: Option<&ByteSource<'a>>,
    ) -> Result<Option<Reads<'a>>, CodecError> {
        if self.state.is_inactive() {
            return Ok(None);
        }
        self.state.try_serve_fetch(fetch, size_source)
    }

    /// Perform a unit's blocking storage fetch.
    fn fetch(&self, job: UnitJob<'a>) -> Result<UnitReady<'a, 'r>, CodecIoError> {
        let (input, options, resources, state) =
            (self.input, self.options, &self.unit_resources, self.state);
        let expected_external =
            || CodecError::Other("expected an external fetch for an I/O pool job".to_string());
        match job {
            UnitJob::Read {
                child_idx,
                source,
                intent,
            } => {
                let PreparedFetch::External { fetch, size_source } =
                    prepare_read_intent(Some(&source), &intent, self.coalescing)?
                else {
                    return Err(expected_external().into());
                };
                let reads = sync_fetch_shared_external(
                    fetch,
                    size_source,
                    input,
                    options,
                    resources,
                    state,
                )?;
                Ok(UnitReady::Child { child_idx, reads })
            }
            UnitJob::Step { child_idx, step } => {
                let PreparedFetch::External { fetch, size_source } =
                    prepare_step(&step, self.coalescing)?
                else {
                    return Err(expected_external().into());
                };
                let reads = sync_fetch_shared_external(
                    fetch,
                    size_source,
                    input,
                    options,
                    resources,
                    state,
                )?;
                Ok(UnitReady::Step {
                    child_idx,
                    step,
                    reads,
                })
            }
            UnitJob::Group { group, members } => {
                let raw =
                    sync_fetch_range_slice(&group.fetch_ranges, input, options, resources, state)?;
                Ok(UnitReady::Group {
                    group,
                    members,
                    raw,
                })
            }
        }
    }

    /// Compute a unit from its resolved reads, releasing `permit` once its fetched bytes are
    /// consumed, then drive any continuation under `budget`.
    fn compute(
        &self,
        ready: UnitReady<'a, 'r>,
        permit: BudgetPermit<'_>,
        budget: BudgetContext<'_>,
    ) -> Result<UnitValues<'a>, CodecIoError> {
        let (input, options, resources, state) =
            (self.input, self.options, &self.unit_resources, self.state);
        let ctx = || ComputeCtx::new(resources.compute().clone());
        let (child_idx, outcome) = match ready {
            UnitReady::Skip => return Ok(SmallVec::new()),
            UnitReady::Child { child_idx, reads } => (
                child_idx,
                self.indexed()?.compute(child_idx, reads, &ctx())?,
            ),
            UnitReady::Outcome { child_idx, outcome } => (child_idx, outcome),
            UnitReady::Step {
                child_idx,
                step,
                reads,
            } => (child_idx, step.run(reads, &ctx())?),
            UnitReady::Group {
                group,
                members,
                raw,
            } => {
                let member_reads = group.split_reads(raw)?;
                let values = run_group_members_sync(
                    members,
                    member_reads,
                    self.member_outer,
                    self.wants_values,
                    |member, reads| {
                        run_coalesced_member_sync(
                            self.indexed,
                            member,
                            reads,
                            input,
                            options,
                            &self.member_resources,
                            state,
                            budget,
                        )
                    },
                )?;
                drop(permit);
                return Ok(values);
            }
        };
        drop(permit);
        let value = finish_outcome_sync(outcome, input, options, resources, state, budget)?;
        Ok(if self.wants_values {
            SmallVec::from_buf([(child_idx, value)])
        } else {
            SmallVec::new()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn io_pool_runs_more_concurrent_jobs_than_compute_threads() {
        let pool = IoPool::new(8);
        let barrier = Arc::new(Barrier::new(8));
        let in_flight = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);

        pool.scope(|scope| {
            for _ in 0..8 {
                let barrier = Arc::clone(&barrier);
                let in_flight = &in_flight;
                let peak = &peak;
                scope.spawn(move || {
                    let cur = in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                    peak.fetch_max(cur, Ordering::Relaxed);
                    barrier.wait();
                    in_flight.fetch_sub(1, Ordering::Relaxed);
                });
            }
        });

        assert_eq!(peak.load(Ordering::Relaxed), 8);
        assert_eq!(in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn io_pool_scope_resumes_panic_after_waiting_for_borrowed_jobs() {
        let pool = IoPool::new(4);
        let completed = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            let local_counter = &completed;
            pool.scope(|scope| {
                scope.spawn(move || {
                    std::thread::sleep(Duration::from_millis(10));
                    local_counter.fetch_add(1, Ordering::SeqCst);
                });
                scope.spawn(move || {
                    panic!("deliberate io job panic");
                });
            });
        }));
        assert!(result.is_err());
        // The sibling job borrowing `completed` MUST have finished before `scope` unwound.
        assert_eq!(completed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn chunk_io_probe_defers_chunks_once_slow() {
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(Duration::from_secs(3600)));

        // The pool cannot help
        assert!(ChunkIoProbe::new(1, 8, 1, &resources).is_none());
        assert!(ChunkIoProbe::new(8, 1, 1, &resources).is_none());
        let disabled = resources.clone().with_sync_io_pool_threshold(None);
        assert!(ChunkIoProbe::new(8, 8, 1, &disabled).is_none());

        // A fast first chunk keeps every chunk inline
        let fast = ChunkIoProbe::new(8, 8, 1, &resources).unwrap();
        let sample = fast.begin().unwrap();
        assert!(sample.is_timed());
        fast.end_run(sample);
        let sample = fast.begin().unwrap();
        assert!(!sample.is_timed());

        // A slow whole retrieval is inconclusive, but a slow fetch defers the chunks after it
        let threshold = resources
            .clone()
            .with_sync_io_pool_threshold(Some(Duration::from_micros(1)));
        let slow = ChunkIoProbe::new(8, 8, 1, &threshold).unwrap();
        let sample = slow.begin().unwrap();
        std::thread::sleep(Duration::from_millis(1));
        slow.end_run(sample);
        let sample = slow.begin().unwrap();
        assert!(sample.is_timed());
        std::thread::sleep(Duration::from_millis(1));
        slow.end_fetch(sample);
        assert!(slow.begin().is_none());

        // A zero threshold defers every chunk
        let forced = resources.with_sync_io_pool_threshold(Some(Duration::ZERO));
        let forced = ChunkIoProbe::new(8, 8, 1, &forced).unwrap();
        assert!(forced.begin().is_none());
    }

    #[test]
    fn io_pool_detects_in_any_pool_on_workers() {
        assert!(!IoPool::in_any_pool());
        let pool = IoPool::new(2);
        let seen = AtomicBool::new(false);
        pool.scope(|scope| {
            let seen = &seen;
            scope.spawn(move || {
                seen.store(IoPool::in_any_pool(), Ordering::SeqCst);
            });
        });
        assert!(seen.load(Ordering::SeqCst));
        assert!(!IoPool::in_any_pool());
    }
}
