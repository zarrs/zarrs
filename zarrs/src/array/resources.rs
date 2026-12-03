//! Resources available to an operation.

use std::time::Duration;

use zarrs_codec::ComputeResources;
use zarrs_storage::ReadCoalescing;

/// The default per-operation I/O concurrency target.
const DEFAULT_IO_TARGET: usize = 32;

/// The default per-drive in-flight fetched byte budget (256 MiB).
const DEFAULT_FETCHED_BYTES_LIMIT: Option<usize> = Some(256 * 1024 * 1024);

/// The default minimum decoded chunk size in bytes for streamed whole-chunk writes (1 MiB).
const DEFAULT_STREAM_ENCODE_MIN_BYTES: Option<u64> = Some(1024 * 1024);

/// The default decoded-byte threshold at which async compute steps are offloaded to Rayon.
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_COMPUTE_OFFLOAD_THRESHOLD: Option<u64> = Some(64 * 1024);

/// On `wasm32`, Rayon is unavailable so async compute offload is disabled by default.
#[cfg(target_arch = "wasm32")]
const DEFAULT_COMPUTE_OFFLOAD_THRESHOLD: Option<u64> = None;

/// The default storage request latency threshold at which blocking sync fork reads are dispatched
/// onto the shared I/O thread pool so in-flight requests can exceed the compute thread count.
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_SYNC_IO_POOL_THRESHOLD: Option<Duration> = Some(Duration::from_micros(100));

/// On `wasm32`, spawning background I/O threads is unavailable.
#[cfg(target_arch = "wasm32")]
const DEFAULT_SYNC_IO_POOL_THRESHOLD: Option<Duration> = None;

/// Resources available to an array operation.
///
/// These are passed at each call and control how much of the system an operation may use.
/// They are distinct from [`CodecOptions`](super::CodecOptions), which control the behaviour of an operation.
///
/// Codecs only receive the [`ComputeResources`].
///
/// The default values are:
/// - `compute_target`: number of threads available to Rayon (`1` on `wasm32`)
/// - `io_target`: `32`
/// - `read_coalescing`: `None` (use the store's [`ReadHints::coalescing`](zarrs_storage::ReadHints::coalescing) hint)
/// - `compute_offload_threshold`: `Some(65536)` (`None` on `wasm32`)
/// - `fetched_bytes_limit`: `Some(268_435_456)` (256 MiB)
/// - `stream_encode_min_bytes`: `Some(1_048_576)` (1 MiB)
/// - `sync_io_pool_threshold`: `Some(100 µs)` (`None` on `wasm32`)
#[derive(Debug, Clone)]
pub struct Resources {
    compute: ComputeResources,
    io_target: usize,
    read_coalescing: Option<ReadCoalescing>,
    compute_offload_threshold: Option<u64>,
    fetched_bytes_limit: Option<usize>,
    stream_encode_min_bytes: Option<u64>,
    sync_io_pool_threshold: Option<Duration>,
}

impl Default for Resources {
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let compute_target = rayon::current_num_threads();
        #[cfg(target_arch = "wasm32")]
        let compute_target = 1;
        ComputeResources::new(compute_target).into()
    }
}

impl From<ComputeResources> for Resources {
    /// Resources with `compute` and default I/O settings.
    fn from(compute: ComputeResources) -> Self {
        Self {
            compute,
            io_target: DEFAULT_IO_TARGET,
            read_coalescing: None,
            compute_offload_threshold: DEFAULT_COMPUTE_OFFLOAD_THRESHOLD,
            fetched_bytes_limit: DEFAULT_FETCHED_BYTES_LIMIT,
            stream_encode_min_bytes: DEFAULT_STREAM_ENCODE_MIN_BYTES,
            sync_io_pool_threshold: DEFAULT_SYNC_IO_POOL_THRESHOLD,
        }
    }
}

impl Resources {
    /// Return the compute resources, which are passed to codecs.
    #[must_use]
    pub fn compute(&self) -> &ComputeResources {
        &self.compute
    }

    /// Set the compute resources.
    pub fn set_compute(&mut self, compute: ComputeResources) -> &mut Self {
        self.compute = compute;
        self
    }

    /// Set the compute resources.
    #[must_use]
    pub fn with_compute(mut self, compute: ComputeResources) -> Self {
        self.compute = compute;
        self
    }

    /// Return the compute target.
    ///
    /// This is the number of concurrent compute (encoding/decoding) operations to target for an operation.
    /// Limiting concurrent operations is needed to reduce memory usage and improve performance.
    /// Concurrency is unconstrained if the compute target is set to zero.
    #[must_use]
    pub fn compute_target(&self) -> usize {
        self.compute.compute_target()
    }

    /// Set the compute target.
    pub fn set_compute_target(&mut self, compute_target: usize) -> &mut Self {
        self.compute.set_compute_target(compute_target);
        self
    }

    /// Set the compute target.
    #[must_use]
    pub fn with_compute_target(mut self, compute_target: usize) -> Self {
        self.compute.set_compute_target(compute_target);
        self
    }

    /// Return the I/O concurrency target.
    ///
    /// This is the maximum number of concurrent storage requests targeted by an operation.
    /// Concurrency is unconstrained if the I/O target is set to zero.
    #[must_use]
    pub fn io_target(&self) -> usize {
        self.io_target
    }

    /// Set the I/O concurrency target.
    pub fn set_io_target(&mut self, io_target: usize) -> &mut Self {
        self.io_target = io_target;
        self
    }

    /// Set the I/O concurrency target.
    #[must_use]
    pub fn with_io_target(mut self, io_target: usize) -> Self {
        self.io_target = io_target;
        self
    }

    /// Return the read coalescing override, if set.
    ///
    /// Nearby byte ranges of the same key are coalesced into one storage request as hinted by
    /// [`ReadHints::coalescing`](zarrs_storage::ReadHints::coalescing), unless overridden here.
    /// Set a [`ReadCoalescing`] with `max_coalesced_bytes == 0` to disable coalescing.
    #[must_use]
    pub fn read_coalescing(&self) -> Option<ReadCoalescing> {
        self.read_coalescing
    }

    /// Set the read coalescing override.
    pub fn set_read_coalescing(&mut self, read_coalescing: Option<ReadCoalescing>) -> &mut Self {
        self.read_coalescing = read_coalescing;
        self
    }

    /// Set the read coalescing override.
    #[must_use]
    pub fn with_read_coalescing(mut self, read_coalescing: Option<ReadCoalescing>) -> Self {
        self.read_coalescing = read_coalescing;
        self
    }

    /// Return the async compute offload threshold in bytes, if enabled.
    ///
    /// When `Some(threshold)`, asynchronous read drivers offload eligible `'static` compute steps
    /// whose estimated compute size is at least `threshold` bytes onto Rayon so they do not block
    /// the async executor. When `None` (or on `wasm32`, or when polled on a Rayon thread), compute
    /// steps run inline on the polling task.
    #[must_use]
    pub fn compute_offload_threshold(&self) -> Option<u64> {
        self.compute_offload_threshold
    }

    /// Set the async compute offload threshold in bytes (`None` disables offloading).
    pub fn set_compute_offload_threshold(&mut self, threshold: Option<u64>) -> &mut Self {
        self.compute_offload_threshold = threshold;
        self
    }

    /// Set the async compute offload threshold in bytes (`None` disables offloading).
    #[must_use]
    pub fn with_compute_offload_threshold(mut self, threshold: Option<u64>) -> Self {
        self.compute_offload_threshold = threshold;
        self
    }

    /// Return the per-drive in-flight fetched byte budget, if enabled.
    ///
    /// When `Some(limit)`, parallel read forks bound the total encoded bytes fetched concurrently
    /// before decoding to approximately `limit` bytes. The lowest unfinished child index always
    /// bypasses the limit (and nested reads never wait on an outer budget) so arbitrarily small
    /// budgets and single reads larger than `limit` cannot deadlock.
    ///
    /// When `None`, in-flight fetched bytes are unconstrained (bounded only by `io_target` and
    /// `compute_target`).
    #[must_use]
    pub fn fetched_bytes_limit(&self) -> Option<usize> {
        self.fetched_bytes_limit
    }

    /// Set the per-drive in-flight fetched byte budget (`None` disables the limit).
    pub fn set_fetched_bytes_limit(&mut self, limit: Option<usize>) -> &mut Self {
        self.fetched_bytes_limit = limit;
        self
    }

    /// Set the per-drive in-flight fetched byte budget (`None` disables the limit).
    #[must_use]
    pub fn with_fetched_bytes_limit(mut self, limit: Option<usize>) -> Self {
        self.fetched_bytes_limit = limit;
        self
    }

    /// Return the minimum decoded chunk size in bytes for streamed whole-chunk writes, if enabled.
    ///
    /// When `Some(min_bytes)`, whole-chunk writes (`store_chunk`, `async_store_chunk`) with a
    /// decoded size of at least `min_bytes` bytes stream subchunks incrementally through
    /// [`IncrementalEncoder`](zarrs_codec::stream::IncrementalEncoder) and the store's multipart
    /// writer when supported by the store and codec chain. When `None`, whole-chunk writes always
    /// use the buffered `encode_payload` + `set_payload` path.
    #[must_use]
    pub fn stream_encode_min_bytes(&self) -> Option<u64> {
        self.stream_encode_min_bytes
    }

    /// Set the minimum decoded chunk size in bytes for streamed whole-chunk writes (`None` disables
    /// streaming).
    pub fn set_stream_encode_min_bytes(&mut self, min_bytes: Option<u64>) -> &mut Self {
        self.stream_encode_min_bytes = min_bytes;
        self
    }

    /// Set the minimum decoded chunk size in bytes for streamed whole-chunk writes (`None` disables
    /// streaming).
    #[must_use]
    pub fn with_stream_encode_min_bytes(mut self, min_bytes: Option<u64>) -> Self {
        self.stream_encode_min_bytes = min_bytes;
        self
    }

    /// Return the storage request latency threshold at which blocking synchronous fork reads are
    /// dispatched onto the shared I/O thread pool, if enabled.
    ///
    /// When `Some(threshold)` (on non-`wasm32` targets), synchronous task forks whose I/O target
    /// exceeds the available compute concurrency dispatch blocking reads onto a lazily spawned
    /// background I/O pool once observed storage request latency reaches `threshold`. Set
    /// `Some(Duration::ZERO)` to always use the I/O pool when `io_target` exceeds compute
    /// concurrency, or `None` to keep all synchronous reads inline on the calling/Rayon threads.
    #[must_use]
    pub fn sync_io_pool_threshold(&self) -> Option<Duration> {
        self.sync_io_pool_threshold
    }

    /// Set the storage request latency threshold for synchronous I/O pool dispatch (`None`
    /// disables I/O pool dispatch).
    pub fn set_sync_io_pool_threshold(&mut self, threshold: Option<Duration>) -> &mut Self {
        self.sync_io_pool_threshold = threshold;
        self
    }

    /// Set the storage request latency threshold for synchronous I/O pool dispatch (`None`
    /// disables I/O pool dispatch).
    #[must_use]
    pub fn with_sync_io_pool_threshold(mut self, threshold: Option<Duration>) -> Self {
        self.sync_io_pool_threshold = threshold;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_unconstrained_targets() {
        let resources = Resources::default();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(resources.compute_target(), rayon::current_num_threads());
        #[cfg(target_arch = "wasm32")]
        assert_eq!(resources.compute_target(), 1);
        assert_eq!(
            resources.compute().compute_target(),
            resources.compute_target()
        );
        assert_eq!(resources.io_target(), DEFAULT_IO_TARGET);
        assert_eq!(resources.read_coalescing(), None);
        assert_eq!(
            resources.compute_offload_threshold(),
            DEFAULT_COMPUTE_OFFLOAD_THRESHOLD
        );
        assert_eq!(resources.fetched_bytes_limit(), DEFAULT_FETCHED_BYTES_LIMIT);
        assert_eq!(
            resources.stream_encode_min_bytes(),
            DEFAULT_STREAM_ENCODE_MIN_BYTES
        );
        assert_eq!(
            resources.sync_io_pool_threshold(),
            DEFAULT_SYNC_IO_POOL_THRESHOLD
        );

        let resources = resources
            .with_compute_target(0)
            .with_io_target(0)
            .with_compute_offload_threshold(None)
            .with_fetched_bytes_limit(None)
            .with_stream_encode_min_bytes(None)
            .with_sync_io_pool_threshold(None);
        assert_eq!(resources.compute_target(), 0);
        assert_eq!(resources.compute().compute_target(), 0);
        assert_eq!(resources.io_target(), 0);
        assert_eq!(resources.compute_offload_threshold(), None);
        assert_eq!(resources.fetched_bytes_limit(), None);
        assert_eq!(resources.stream_encode_min_bytes(), None);
        assert_eq!(resources.sync_io_pool_threshold(), None);
    }

    #[test]
    fn compute_setters_and_overrides() {
        let compute = ComputeResources::new(12);
        let mut resources = Resources::from(compute.clone());
        assert_eq!(resources.compute(), &compute);
        assert_eq!(resources.io_target(), DEFAULT_IO_TARGET);
        let clone = resources.clone();
        let coalescing = ReadCoalescing::new(4096, 1024 * 1024);
        resources
            .set_compute(ComputeResources::new(3))
            .set_compute_target(2)
            .set_io_target(8)
            .set_read_coalescing(Some(coalescing))
            .set_compute_offload_threshold(Some(16 * 1024))
            .set_fetched_bytes_limit(Some(4 * 1024 * 1024))
            .set_stream_encode_min_bytes(Some(512 * 1024))
            .set_sync_io_pool_threshold(Some(Duration::from_millis(1)));
        assert_eq!(resources.compute_target(), 2);
        assert_eq!(resources.io_target(), 8);
        assert_eq!(resources.read_coalescing(), Some(coalescing));
        assert_eq!(resources.compute_offload_threshold(), Some(16 * 1024));
        assert_eq!(resources.fetched_bytes_limit(), Some(4 * 1024 * 1024));
        assert_eq!(resources.stream_encode_min_bytes(), Some(512 * 1024));
        assert_eq!(
            resources.sync_io_pool_threshold(),
            Some(Duration::from_millis(1))
        );
        assert_eq!(clone.compute_target(), 12);
        assert_eq!(clone.io_target(), DEFAULT_IO_TARGET);
        assert_eq!(clone.read_coalescing(), None);
        assert_eq!(
            clone.compute_offload_threshold(),
            DEFAULT_COMPUTE_OFFLOAD_THRESHOLD
        );
        assert_eq!(clone.fetched_bytes_limit(), DEFAULT_FETCHED_BYTES_LIMIT);
        assert_eq!(
            clone.sync_io_pool_threshold(),
            DEFAULT_SYNC_IO_POOL_THRESHOLD
        );
        let mut compute = compute;
        compute.set_compute_target(5);
        let updated = resources
            .with_compute(compute)
            .with_io_target(16)
            .with_read_coalescing(None)
            .with_fetched_bytes_limit(Some(1024))
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
        assert_eq!(updated.compute_target(), 5);
        assert_eq!(updated.io_target(), 16);
        assert_eq!(updated.read_coalescing(), None);
        assert_eq!(updated.fetched_bytes_limit(), Some(1024));
        assert_eq!(updated.sync_io_pool_threshold(), Some(Duration::ZERO));
    }
}
