//! Storage capability and optimization hints.

/// Patch capability of a store's multipart writer before `finish`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub enum MultipartPatch {
    /// Patching already-written bytes is not supported.
    #[default]
    Unsupported,
    /// Patching is supported within the first `u64` bytes written (e.g. via first-part holdback).
    ///
    /// This bound is independent of [`MultipartCapabilities::min_part_size`].
    Prefix(u64),
    /// Patching is supported at any offset within the bytes already written.
    Anywhere,
}

impl MultipartPatch {
    /// Return `true` if a patch of `len` bytes starting at `offset` is allowed by this patch capability.
    #[must_use]
    pub fn supports_range(self, offset: u64, len: u64) -> bool {
        match self {
            Self::Unsupported => false,
            Self::Prefix(max_prefix) => {
                offset.checked_add(len).is_some_and(|end| end <= max_prefix)
            }
            Self::Anywhere => offset.checked_add(len).is_some(),
        }
    }
}

/// Multipart streaming write capabilities of a store.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct MultipartCapabilities {
    /// True if native streaming multipart writes are supported and beneficial over whole-value `set`.
    pub supported: bool,
    /// Whether and where `patch(offset, bytes)` is supported before `finish`.
    pub patch: MultipartPatch,
    /// Minimum intermediate part size required by the backend (0 on local filesystems or Azure; 5 MiB on S3/GCS).
    pub min_part_size: u64,
    /// Preferred upload/write buffering size (e.g. 1 MiB on local filesystems; 5–16 MiB on cloud object stores).
    pub preferred_part_size: u64,
}

impl MultipartCapabilities {
    /// Set whether native streaming multipart writes are supported.
    #[must_use]
    pub const fn with_supported(mut self, supported: bool) -> Self {
        self.supported = supported;
        self
    }

    /// Set the multipart patch capability.
    #[must_use]
    pub const fn with_patch(mut self, patch: MultipartPatch) -> Self {
        self.patch = patch;
        self
    }

    /// Set the minimum intermediate part size in bytes.
    #[must_use]
    pub const fn with_min_part_size(mut self, min_part_size: u64) -> Self {
        self.min_part_size = min_part_size;
        self
    }

    /// Set the preferred part buffering size in bytes.
    #[must_use]
    pub const fn with_preferred_part_size(mut self, preferred_part_size: u64) -> Self {
        self.preferred_part_size = preferred_part_size;
        self
    }
}

/// Consolidated write and multipart capabilities of a store.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct WriteHints {
    /// True if `set_partial` / `set_partial_many` updates in place without read-modify-write.
    pub supports_set_partial: bool,
    /// True if whole-value `set`, `set_payload`, and finished multipart writes replace the key atomically.
    pub atomic_replace: bool,
    /// Multipart streaming capabilities of this store.
    pub multipart: MultipartCapabilities,
}

impl WriteHints {
    /// Set whether partial writes update in place.
    #[must_use]
    pub const fn with_supports_set_partial(mut self, supports_set_partial: bool) -> Self {
        self.supports_set_partial = supports_set_partial;
        self
    }

    /// Set whether whole-value writes replace the key atomically.
    #[must_use]
    pub const fn with_atomic_replace(mut self, atomic_replace: bool) -> Self {
        self.atomic_replace = atomic_replace;
        self
    }

    /// Set the multipart streaming capabilities.
    #[must_use]
    pub const fn with_multipart(mut self, multipart: MultipartCapabilities) -> Self {
        self.multipart = multipart;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_patch_supports_range() {
        assert!(!MultipartPatch::Unsupported.supports_range(0, 0));
        assert!(!MultipartPatch::Unsupported.supports_range(0, 4));

        let prefix = MultipartPatch::Prefix(1024);
        assert!(prefix.supports_range(0, 0));
        assert!(prefix.supports_range(0, 1024));
        assert!(prefix.supports_range(100, 924));
        assert!(!prefix.supports_range(100, 925));
        assert!(!prefix.supports_range(u64::MAX, 1));

        assert!(MultipartPatch::Anywhere.supports_range(0, 1024));
        assert!(MultipartPatch::Anywhere.supports_range(1_000_000, 4096));
        assert!(!MultipartPatch::Anywhere.supports_range(u64::MAX, 1));
    }

    #[test]
    fn write_hints_builders() {
        let hints = WriteHints::default()
            .with_supports_set_partial(true)
            .with_atomic_replace(true)
            .with_multipart(
                MultipartCapabilities::default()
                    .with_supported(true)
                    .with_patch(MultipartPatch::Prefix(5 * 1024 * 1024))
                    .with_min_part_size(5 * 1024 * 1024)
                    .with_preferred_part_size(8 * 1024 * 1024),
            );
        assert!(hints.supports_set_partial);
        assert!(hints.atomic_replace);
        assert!(hints.multipart.supported);
        assert_eq!(
            hints.multipart.patch,
            MultipartPatch::Prefix(5 * 1024 * 1024)
        );
        assert_eq!(hints.multipart.min_part_size, 5 * 1024 * 1024);
        assert_eq!(hints.multipart.preferred_part_size, 8 * 1024 * 1024);
    }
}
