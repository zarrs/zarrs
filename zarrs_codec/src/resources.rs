//! Compute resources available to an operation.

/// Compute resources available to an encode or decode.
///
/// These are passed to the encode and decode methods of codecs, which never read storage.
///
/// The default compute target is the host parallelism reported by
/// [`std::thread::available_parallelism`], falling back to `1`.
/// It is queried once per process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeResources {
    compute_target: usize,
}

impl Default for ComputeResources {
    fn default() -> Self {
        // `available_parallelism` reads cgroup quotas on Linux, which allocates and is slow.
        static HOST_PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        Self {
            compute_target: *HOST_PARALLELISM.get_or_init(|| {
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
            }),
        }
    }
}

impl ComputeResources {
    /// Create compute resources with the given compute target.
    ///
    /// Concurrency is unconstrained if `compute_target` is set to zero.
    #[must_use]
    pub const fn new(compute_target: usize) -> Self {
        Self { compute_target }
    }

    /// Return the compute target.
    ///
    /// This is the number of concurrent compute (encoding/decoding) operations to target.
    /// Concurrency is unconstrained if the compute target is set to zero.
    #[must_use]
    pub fn compute_target(&self) -> usize {
        self.compute_target
    }

    /// Set the compute target.
    pub fn set_compute_target(&mut self, compute_target: usize) -> &mut Self {
        self.compute_target = compute_target;
        self
    }

    /// Set the compute target.
    #[must_use]
    pub fn with_compute_target(mut self, compute_target: usize) -> Self {
        self.compute_target = compute_target;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_unconstrained_targets() {
        let compute = ComputeResources::default();
        let expected = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        assert_eq!(compute.compute_target(), expected);

        let unconstrained = compute.with_compute_target(0);
        assert_eq!(unconstrained.compute_target(), 0);
    }

    #[test]
    fn compute_setters_and_overrides() {
        let mut compute = ComputeResources::new(12);
        assert_eq!(compute.compute_target(), 12);
        let clone = compute.clone();
        compute.set_compute_target(5);
        assert_eq!(compute.compute_target(), 5);
        assert_eq!(clone.compute_target(), 12);
        assert_eq!(compute.with_compute_target(3).compute_target(), 3);
    }
}
