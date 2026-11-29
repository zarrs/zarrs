//! Metadata and conditional options for partial storage reads.

use std::fmt;
use std::sync::Arc;

/// Opaque storage version or ETag token for conditional multi-request read consistency.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ObjectVersion(Arc<str>);

impl ObjectVersion {
    /// Create a new [`ObjectVersion`] from an opaque version or ETag string.
    #[must_use]
    pub fn new(version: impl Into<Arc<str>>) -> Self {
        Self(version.into())
    }

    /// Return the version token as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for ObjectVersion {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ObjectVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ObjectVersion {
    fn from(value: String) -> Self {
        Self(Arc::from(value))
    }
}

impl From<&str> for ObjectVersion {
    fn from(value: &str) -> Self {
        Self(Arc::from(value))
    }
}

impl From<Arc<str>> for ObjectVersion {
    fn from(value: Arc<str>) -> Self {
        Self(value)
    }
}

/// Optional metadata returned alongside a partial read when available at zero extra I/O cost.
#[non_exhaustive]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PartialReadMeta {
    /// Total byte length of the stored value, if known from the read response.
    pub total_size: Option<u64>,
    /// Opaque version or ETag of the stored value read.
    pub version: Option<ObjectVersion>,
}

impl PartialReadMeta {
    /// Set the total byte length of the stored value.
    #[must_use]
    pub const fn with_total_size(mut self, total_size: Option<u64>) -> Self {
        self.total_size = total_size;
        self
    }

    /// Set the opaque version or ETag of the stored value.
    #[must_use]
    pub fn with_version(mut self, version: Option<ObjectVersion>) -> Self {
        self.version = version;
        self
    }
}

/// Options for conditional partial reads.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PartialReadOptions<'a> {
    /// If set, fail with [`StorageError::PreconditionFailed`](crate::StorageError::PreconditionFailed)
    /// if the stored object's version differs.
    pub if_match: Option<&'a ObjectVersion>,
}

impl<'a> PartialReadOptions<'a> {
    /// Set the required object version for a conditional read.
    #[must_use]
    pub const fn with_if_match(mut self, if_match: Option<&'a ObjectVersion>) -> Self {
        self.if_match = if_match;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_version_and_meta() {
        let v1 = ObjectVersion::new("etag-1");
        let v2 = ObjectVersion::from("etag-1".to_string());
        assert_eq!(v1, v2);
        assert_eq!(v1.as_str(), "etag-1");
        assert_eq!(v1.as_ref(), "etag-1");
        assert_eq!(v1.to_string(), "etag-1");

        let meta = PartialReadMeta::default()
            .with_total_size(Some(42))
            .with_version(Some(v1.clone()));
        assert_eq!(meta.total_size, Some(42));
        assert_eq!(meta.version, Some(v1.clone()));

        let opts = PartialReadOptions::default().with_if_match(Some(&v1));
        assert_eq!(opts.if_match, Some(&v1));
    }
}
