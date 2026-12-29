//! Ranges along a single dimension.

use std::ops::{
    Bound, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
};

/// A range of indices along one dimension, which may extend to the end of the dimension.
///
/// This is the common form of all of the range expressions, so ranges of different types can be in the same list (see [`subset!`](crate::subset)).
/// Convert a range into a [`DimensionRange`] with [`From`], or with [`DimensionRange::new`] for any [`RangeBounds`].
///
/// Only an open end (`..` or `start..`) depends on the size of the dimension.
/// Explicit bounds are not clamped to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DimensionRange {
    start: u64,
    /// The exclusive end, or [`None`] for the end of the dimension.
    end: Option<u64>,
}

impl DimensionRange {
    /// Create a new dimension range from a [`RangeBounds<u64>`].
    ///
    /// An inclusive end of [`u64::MAX`] saturates, since no array has an element at that index.
    pub fn new(bounds: impl RangeBounds<u64>) -> Self {
        let start = match bounds.start_bound() {
            Bound::Included(&start) => start,
            Bound::Excluded(&start) => start.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let end = match bounds.end_bound() {
            Bound::Included(&end) => Some(end.saturating_add(1)),
            Bound::Excluded(&end) => Some(end),
            Bound::Unbounded => None,
        };
        Self { start, end }
    }

    /// Return the range along a dimension of `size`.
    ///
    /// The range is empty if it starts at or after its end, such as `5..` along a dimension with a `size` of 3.
    #[must_use]
    pub fn resolve(&self, size: u64) -> Range<u64> {
        self.start..self.end.unwrap_or(size).max(self.start)
    }

    /// Return true if the range extends to the end of the dimension, so that it depends on the size of the dimension.
    pub(crate) fn is_open(&self) -> bool {
        self.end.is_none()
    }
}

macro_rules! impl_from_range {
    ($($range:ty),* $(,)?) => {
        $(
            impl From<$range> for DimensionRange {
                fn from(range: $range) -> Self {
                    Self::new(range)
                }
            }
        )*
    };
}

impl_from_range!(
    Range<u64>,
    RangeFrom<u64>,
    RangeFull,
    RangeInclusive<u64>,
    RangeTo<u64>,
    RangeToInclusive<u64>,
);

/// Create an array of [`DimensionRange`]s from a range per dimension.
///
/// The ranges can have different types, unlike the elements of an array.
/// A range without an end extends to the end of its dimension.
///
/// ```rust
/// # use zarrs_chunk_grid::{ArraySubset, ResolveArraySubset, subset};
/// let subset = subset![0..5, .., 2.., ..=3];
/// assert_eq!(
///     subset.resolve_array_subset(&[10, 20, 30, 40])?.as_ref(),
///     &ArraySubset::new_with_ranges(&[0..5, 0..20, 2..30, 0..4])
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[macro_export]
macro_rules! subset {
    () => {
        [] as [$crate::DimensionRange; 0]
    };
    ($($range:expr),+ $(,)?) => {
        [$($crate::DimensionRange::from($range)),+]
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_forms() {
        for (range, resolved) in [
            (DimensionRange::from(2..5), 2..5),
            (DimensionRange::from(2..), 2..10),
            (DimensionRange::from(..), 0..10),
            (DimensionRange::from(2..=5), 2..6),
            (DimensionRange::from(..5), 0..5),
            (DimensionRange::from(..=5), 0..6),
            (
                DimensionRange::new((Bound::Excluded(2), Bound::Included(5))),
                3..6,
            ),
            (
                DimensionRange::new((Bound::Excluded(2), Bound::Unbounded)),
                3..10,
            ),
        ] {
            assert_eq!(range.resolve(10), resolved, "{range:?}");
        }
        assert_eq!(DimensionRange::from(..5), DimensionRange::from(0..5));
        assert_eq!(DimensionRange::from(..), DimensionRange::from(0..));
    }

    #[test]
    fn explicit_bounds_are_not_clamped() {
        assert_eq!(DimensionRange::from(..10).resolve(3), 0..10);
        assert_eq!(DimensionRange::from(2..=10).resolve(3), 2..11);
    }

    #[test]
    fn empty() {
        assert!(DimensionRange::from(..).resolve(0).is_empty());
        assert!(DimensionRange::from(3..).resolve(3).is_empty());
        assert_eq!(DimensionRange::from(5..).resolve(3), 5..5);
        #[expect(clippy::reversed_empty_ranges)]
        let reversed = DimensionRange::from(5..3);
        assert_eq!(reversed.resolve(10), 5..5);
    }

    #[test]
    fn inclusive_end_saturates() {
        assert_eq!(DimensionRange::from(..=u64::MAX).resolve(3), 0..u64::MAX);
        assert_eq!(DimensionRange::from(2..=u64::MAX).resolve(3), 2..u64::MAX);
        assert_eq!(
            DimensionRange::new((Bound::Excluded(u64::MAX), Bound::Unbounded)).resolve(3),
            u64::MAX..u64::MAX
        );
    }

    #[test]
    fn subset_macro() {
        let empty: [DimensionRange; 0] = subset![];
        assert!(empty.is_empty());
        assert_eq!(subset![..], [DimensionRange::from(..)]);
        let range = 1..3;
        assert_eq!(
            subset![0..5, .., 2.., range, DimensionRange::from(..=4),],
            [
                DimensionRange::new(0..5),
                DimensionRange::new(..),
                DimensionRange::new(2..),
                DimensionRange::new(1..3),
                DimensionRange::new(..5),
            ]
        );
    }
}
