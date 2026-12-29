//! Array subsets and indexers that are resolved against an array shape.

use std::borrow::Cow;
use std::ops::{Deref, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

use crate::{
    ArraySubset, DimensionRange, IncompatibleDimensionalityError, Indexer, MaybeSend, MaybeSync,
};

/// An array subset that may depend on the shape of the array it is a subset of.
///
/// This is implemented for:
/// - `..`, which is the whole array,
/// - arrays, slices, and [`Vec`]s of any type of range (e.g. `[2.., 5..]`), or of [`DimensionRange`]s for ranges of different types (see [`subset!`](crate::subset)), and
/// - every [`ArraySubsetTraits`](crate::ArraySubsetTraits), such as [`ArraySubset`].
///
/// Only the end of a range without an end comes from the array shape.
/// Explicit bounds are not clamped to the array shape, so `..10` is equivalent to `0..10`.
/// A range that starts at or after its end is empty, such as `5..` along a dimension with a size of 3.
pub trait ResolveArraySubset: MaybeSend + MaybeSync {
    /// Return the array subset of an array with `array_shape`.
    ///
    /// An array subset that does not depend on an array shape is returned without checking it against `array_shape`.
    ///
    /// # Errors
    /// Returns [`IncompatibleDimensionalityError`] if the array subset depends on an array shape and does not have the dimensionality of `array_shape`.
    fn resolve_array_subset(
        &self,
        array_shape: &[u64],
    ) -> Result<Cow<'_, ArraySubset>, IncompatibleDimensionalityError>;
}

/// An [`Indexer`] that may depend on the shape of the array it indexes.
///
/// This is implemented for:
/// - `..` and lists of ranges, as for [`ResolveArraySubset`], and
/// - every [`Indexer`].
pub trait ResolveIndexer: MaybeSend + MaybeSync {
    /// Return the indexer itself, or [`None`] if it must be resolved against an array shape.
    fn as_indexer(&self) -> Option<&dyn Indexer>;

    /// Return the indexer of an array with `array_shape`.
    ///
    /// An indexer that does not depend on an array shape is returned without checking it against `array_shape`.
    ///
    /// # Errors
    /// Returns [`IncompatibleDimensionalityError`] if the indexer depends on an array shape and does not have the dimensionality of `array_shape`.
    fn resolve_indexer(
        &self,
        array_shape: &[u64],
    ) -> Result<ResolvedIndexer<'_>, IncompatibleDimensionalityError>;
}

/// An [`Indexer`] resolved by [`ResolveIndexer::resolve_indexer`].
pub enum ResolvedIndexer<'a> {
    /// An indexer that does not depend on an array shape.
    Indexer(&'a dyn Indexer),
    /// An array subset resolved against an array shape.
    ArraySubset(ArraySubset),
}

impl<'a> Deref for ResolvedIndexer<'a> {
    type Target = dyn Indexer + 'a;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Indexer(indexer) => *indexer,
            Self::ArraySubset(array_subset) => array_subset,
        }
    }
}

impl<T: Indexer> ResolveIndexer for T {
    fn as_indexer(&self) -> Option<&dyn Indexer> {
        Some(self)
    }

    fn resolve_indexer(
        &self,
        _array_shape: &[u64],
    ) -> Result<ResolvedIndexer<'_>, IncompatibleDimensionalityError> {
        Ok(ResolvedIndexer::Indexer(self))
    }
}

/// Return the array subset of `ranges` of an array with `array_shape`.
fn resolve_ranges<R: Clone + Into<DimensionRange>>(
    ranges: &[R],
    array_shape: &[u64],
) -> Result<ArraySubset, IncompatibleDimensionalityError> {
    let ranges = ranges.iter().cloned().map(Into::into);
    if ranges.len() == array_shape.len() {
        Ok(std::iter::zip(ranges, array_shape)
            .map(|(range, &size)| range.resolve(size))
            .into())
    } else if ranges.clone().any(|range| range.is_open()) {
        Err(IncompatibleDimensionalityError::new(
            ranges.len(),
            array_shape.len(),
        ))
    } else {
        // The size of a dimension is not used by a range with an end
        Ok(ranges.map(|range| range.resolve(0)).into())
    }
}

impl ResolveArraySubset for ArraySubset {
    fn resolve_array_subset(
        &self,
        _array_shape: &[u64],
    ) -> Result<Cow<'_, ArraySubset>, IncompatibleDimensionalityError> {
        Ok(Cow::Borrowed(self))
    }
}

impl ResolveArraySubset for RangeFull {
    fn resolve_array_subset(
        &self,
        array_shape: &[u64],
    ) -> Result<Cow<'_, ArraySubset>, IncompatibleDimensionalityError> {
        Ok(Cow::Owned(ArraySubset::new_with_shape(array_shape)))
    }
}

macro_rules! impl_resolve_array_subset_for_ranges {
    ($ty:ty $(, const $n:ident)?) => {
        impl<R: Clone + Into<DimensionRange> + MaybeSend + MaybeSync $(, const $n: usize)?>
            ResolveArraySubset for $ty
        {
            fn resolve_array_subset(
                &self,
                array_shape: &[u64],
            ) -> Result<Cow<'_, ArraySubset>, IncompatibleDimensionalityError> {
                resolve_ranges(self, array_shape).map(Cow::Owned)
            }
        }
    };
}

impl_resolve_array_subset_for_ranges!([R; N], const N);
impl_resolve_array_subset_for_ranges!(Vec<R>);
impl_resolve_array_subset_for_ranges!(&[R]);

/// Implement [`ResolveIndexer`] for a type which implements [`ResolveArraySubset`] but not [`Indexer`].
macro_rules! impl_resolve_indexer {
    ($ty:ty $(, const $n:ident)?) => {
        impl $(<const $n: usize>)? ResolveIndexer for $ty {
            fn as_indexer(&self) -> Option<&dyn Indexer> {
                None
            }

            fn resolve_indexer(
                &self,
                array_shape: &[u64],
            ) -> Result<ResolvedIndexer<'_>, IncompatibleDimensionalityError> {
                self.resolve_array_subset(array_shape)
                    .map(|array_subset| ResolvedIndexer::ArraySubset(array_subset.into_owned()))
            }
        }
    };
}

/// Implement [`ResolveIndexer`] for lists of ranges.
///
/// The implementation cannot be generic over the type of the range, since it would overlap with that for every [`Indexer`].
/// Lists of [`Range<u64>`](std::ops::Range) implement [`Indexer`].
macro_rules! impl_resolve_indexer_for_ranges {
    ($($range:ty),* $(,)?) => {
        $(
            impl_resolve_indexer!([$range; N], const N);
            impl_resolve_indexer!(Vec<$range>);
            impl_resolve_indexer!(&[$range]);
        )*
    };
}

impl_resolve_indexer!(RangeFull);
impl_resolve_indexer_for_ranges!(
    DimensionRange,
    RangeFrom<u64>,
    RangeFull,
    RangeInclusive<u64>,
    RangeTo<u64>,
    RangeToInclusive<u64>,
);

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::{ArrayIndices, ArraySubsetTraits, subset};

    const SHAPE: [u64; 2] = [4, 6];

    /// Resolve `subset` as an array subset and as an indexer, which must match.
    fn resolve<T: ResolveArraySubset + ResolveIndexer>(
        subset: &T,
        array_shape: &[u64],
    ) -> Result<ArraySubset, IncompatibleDimensionalityError> {
        let indexer = subset.resolve_indexer(array_shape).map(|indexer| {
            indexer
                .as_array_subset()
                .expect("an array subset")
                .to_array_subset()
        });
        let subset = subset
            .resolve_array_subset(array_shape)
            .map(Cow::into_owned);
        match (&subset, &indexer) {
            (Ok(subset), Ok(indexer)) => assert_eq!(subset, indexer),
            (Err(_), Err(_)) => {}
            _ => panic!("{subset:?} does not match {indexer:?}"),
        }
        subset
    }

    #[track_caller]
    fn assert_resolves<T: ResolveArraySubset + ResolveIndexer>(
        subset: &T,
        ranges: [Range<u64>; 2],
    ) {
        assert_eq!(
            resolve(subset, &SHAPE).unwrap(),
            ArraySubset::new_with_ranges(&ranges)
        );
    }

    #[test]
    fn resolve_range_forms() {
        assert_resolves(&.., [0..4, 0..6]);
        assert_resolves(&[.., ..], [0..4, 0..6]);
        assert_resolves(&[1.., 2..], [1..4, 2..6]);
        assert_resolves(&[..1, ..2], [0..1, 0..2]);
        assert_resolves(&[1..=2, 2..=2], [1..3, 2..3]);
        assert_resolves(&[..=1, ..=2], [0..2, 0..3]);
        assert_resolves(&[1..2, 2..3], [1..2, 2..3]);
        assert_resolves(&subset![1..2, ..], [1..2, 0..6]);
        assert_resolves(&subset![.., 2..], [0..4, 2..6]);
        assert_resolves(&vec![1.., 2..], [1..4, 2..6]);
        assert_resolves(&vec![1.., 2..].as_slice(), [1..4, 2..6]);
        assert_resolves(&vec![1..2, 2..3], [1..2, 2..3]);
        assert_resolves(&subset![.., 2..].to_vec(), [0..4, 2..6]);
        assert_resolves(&subset![.., 2..].as_slice(), [0..4, 2..6]);
        assert_resolves(&ArraySubset::new_with_ranges(&[1..2, 2..3]), [1..2, 2..3]);
    }

    #[test]
    fn resolve_zero_dimensional() {
        let scalar = ArraySubset::new_with_shape([]);
        assert_eq!(resolve(&.., &[]).unwrap(), scalar);
        assert_eq!(resolve(&subset![], &[]).unwrap(), scalar);
    }

    #[test]
    fn resolve_zero_sized() {
        let subset = resolve(&.., &[4, 0]).unwrap();
        assert_eq!(subset, ArraySubset::new_with_ranges(&[0..4, 0..0]));
        assert!(subset.is_empty());
    }

    #[test]
    fn resolve_start_past_the_end() {
        let subset = resolve(&[5.., 0..], &SHAPE).unwrap();
        assert!(subset.is_empty());
        assert!(subset.inbounds_shape(&SHAPE));
    }

    #[test]
    fn resolve_explicit_bounds_are_not_clamped() {
        assert_resolves(&subset![..10, ..], [0..10, 0..6]);
        assert_resolves(&[..10, ..2], [0..10, 0..2]);
        assert_resolves(&subset![..=u64::MAX, ..], [0..u64::MAX, 0..6]);
    }

    #[test]
    fn resolve_incompatible_dimensionality() {
        for array_shape in [&[][..], &[4], &[4, 6, 8]] {
            assert!(resolve(&[.., ..], array_shape).is_err());
            assert!(resolve(&[1.., 2..], array_shape).is_err());
            assert!(resolve(&subset![0..1, ..], array_shape).is_err());

            // Subsets that do not depend on the array shape are validated by their consumers
            let explicit = ArraySubset::new_with_ranges(&[0..1, 0..2]);
            assert_eq!(resolve(&explicit, array_shape).unwrap(), explicit);
            assert_eq!(resolve(&[0..1, 0..2], array_shape).unwrap(), explicit);
            assert_eq!(resolve(&[..1, ..2], array_shape).unwrap(), explicit);
            assert_eq!(
                resolve(&subset![..1, 0..=1], array_shape).unwrap(),
                explicit
            );
        }
    }

    #[test]
    fn resolve_concrete_is_borrowed() {
        let subset = ArraySubset::new_with_ranges(&[1..2, 2..3]);
        assert!(matches!(
            subset.resolve_array_subset(&SHAPE).unwrap(),
            Cow::Borrowed(resolved) if std::ptr::eq(resolved, &raw const subset)
        ));

        fn assert_is_indexer(indexer: &dyn ResolveIndexer) {
            assert!(indexer.as_indexer().is_some());
            assert!(matches!(
                indexer.resolve_indexer(&SHAPE).unwrap(),
                ResolvedIndexer::Indexer(_)
            ));
        }
        assert_is_indexer(&subset);
        assert_is_indexer(&&subset);
        assert_is_indexer(&[1..2, 2..3]);
        assert_is_indexer(&vec![vec![0, 1], vec![2, 3]]);
        assert_is_indexer(&[ArrayIndices::from([0, 1].as_slice())]);
        assert_is_indexer(&vec![subset.clone(), subset.clone()]);

        assert!((..).as_indexer().is_none());
        assert!([.., ..].as_indexer().is_none());
        assert!([1.., 2..].as_indexer().is_none());
        assert!(subset![0..1, ..].as_indexer().is_none());
    }

    #[test]
    fn upcast() {
        fn resolve_array_subset(subset: &dyn ResolveArraySubset) -> ArraySubset {
            subset.resolve_array_subset(&SHAPE).unwrap().into_owned()
        }
        fn resolve_indexer(indexer: &dyn ResolveIndexer) -> u64 {
            indexer.resolve_indexer(&SHAPE).unwrap().len()
        }

        let subset = ArraySubset::new_with_ranges(&[1..2, 2..5]);
        let array_subset: &dyn ArraySubsetTraits = &subset;
        let indexer: &dyn Indexer = &subset;
        assert_eq!(resolve_array_subset(array_subset), subset);
        assert_eq!(resolve_indexer(array_subset), 3);
        assert_eq!(resolve_indexer(indexer), 3);
        assert_eq!(resolve_indexer(&..), 24);
        assert_eq!(resolve_indexer(&vec![vec![0, 1], vec![2, 3]]), 2);
    }
}
