//! Generic indexer support.

use std::ops::Range;
use thiserror::Error;

use crate::array_subset_traits::inbounds_start_shape;
use crate::{
    ArrayIndices, ArrayShape, ArraySubsetTraits, IncompatibleDimensionalityError, MaybeSend,
    MaybeSync, ResolveIndexer, ravel_indices,
};

/// An incompatible indexer and array shape error.
///
/// Raised if an indexer references an out-of-bounds element or the dimensionality differs.
#[derive(Clone, Debug, Error)]
pub enum IndexerError {
    /// The indexer dimensionality is incompatible.
    #[error("indexer is incompatible with array shape {_0:?}")]
    IncompatibleDimensionality(#[from] IncompatibleDimensionalityError),
    /// The indexer references out-of-bounds array indices.
    #[error(
        "indexer references array indices {_0:?} which are out-of-bounds of array shape {_1:?}"
    )]
    OutOfBounds(Vec<u64>, ArrayShape),
    /// The indexer has an incompatible length.
    #[error("indexer has an incompatible length {_0}, expected {_1}")]
    IncompatibleLength(u64, u64),
    /// The number of indices/elements of the indexer exceeds [`u64::MAX`].
    #[error("indexer length exceeds u64::MAX")]
    LengthOverflow,
}

impl IndexerError {
    /// Create a new [`IndexerError`] where the dimensionality is incompatible.
    #[must_use]
    pub fn new_incompatible_dimensionality(got: usize, expected: usize) -> Self {
        IncompatibleDimensionalityError::new(got, expected).into()
    }

    /// Create a new [`IndexerError`] representing out-of-bounds indices.
    #[must_use]
    pub fn new_oob(indices: Vec<u64>, shape: ArrayShape) -> Self {
        Self::OutOfBounds(indices, shape)
    }

    /// Create a new [`IndexerError`] where the length is incompatible.
    #[must_use]
    pub fn new_incompatible_length(got: u64, expected: u64) -> Self {
        Self::IncompatibleLength(got, expected)
    }
}

/// Return the number of elements of a region with `shape`, or [`None`] if it exceeds [`u64::MAX`].
pub(crate) fn checked_num_elements(shape: &[u64]) -> Option<u64> {
    match shape
        .iter()
        .try_fold(1u64, |acc, &size| acc.checked_mul(size))
    {
        // A zero-sized dimension after an overflowing product still makes the region empty
        None if shape.contains(&0) => Some(0),
        num_elements => num_elements,
    }
}

/// Validate a collection of `indexers` against an array with `array_shape`, including that their total length fits in a [`u64`].
fn validate_collection<T: Indexer>(
    indexers: &[T],
    array_shape: &[u64],
) -> Result<(), IndexerError> {
    indexers.iter().try_fold(0u64, |len, indexer| {
        indexer.validate(array_shape)?;
        len.checked_add(indexer.len())
            .ok_or(IndexerError::LengthOverflow)
    })?;
    Ok(())
}

/// Return the total length of a collection of `indexers`, saturating at [`u64::MAX`].
fn collection_len<T: Indexer>(indexers: &[T]) -> u64 {
    indexers
        .iter()
        .fold(0u64, |len, indexer| len.saturating_add(indexer.len()))
}

/// Validate an array subset shaped indexer against an array with `array_shape`.
///
/// # Errors
/// Returns [`IndexerError`] if the `array_shape` has an incompatible dimensionality or does not encapsulate the array subset.
pub(crate) fn validate_array_subset(
    subset: &(impl ArraySubsetTraits + ?Sized),
    array_shape: &[u64],
) -> Result<(), IndexerError> {
    validate_start_shape(&subset.start(), &subset.shape(), array_shape)
}

/// Validate the region with `start` and `shape` against `array_shape`, including that its number of elements fits in a [`u64`].
pub(crate) fn validate_start_shape(
    start: &[u64],
    shape: &[u64],
    array_shape: &[u64],
) -> Result<(), IndexerError> {
    if start.len() != array_shape.len() {
        Err(IndexerError::new_incompatible_dimensionality(
            start.len(),
            array_shape.len(),
        ))
    } else if shape.len() != array_shape.len() {
        Err(IndexerError::new_incompatible_dimensionality(
            shape.len(),
            array_shape.len(),
        ))
    } else if !inbounds_start_shape(start, shape, array_shape) {
        // The end saturates so that an end beyond `u64::MAX` is reported rather than wrapping
        let end_exc = std::iter::zip(start, shape)
            .map(|(&start, &size)| start.saturating_add(size))
            .collect();
        Err(IndexerError::new_oob(end_exc, array_shape.to_vec()))
    } else if checked_num_elements(shape).is_none() {
        Err(IndexerError::LengthOverflow)
    } else {
        Ok(())
    }
}

/// This trait combines `MaybeSend` and `MaybeSync`
/// for an iterator over generic items.
pub trait IndexerIterator: Iterator + MaybeSend + MaybeSync {}
impl<T: Iterator + MaybeSend + MaybeSync> IndexerIterator for T {}

/// A trait for a generic indexer.
///
/// [`ResolveIndexer`] is implemented for every [`Indexer`], so implementations do not need to implement it.
pub trait Indexer: ResolveIndexer + MaybeSend + MaybeSync {
    /// Return the dimensionality of the indexer.
    #[must_use]
    fn dimensionality(&self) -> usize;

    /// The number of indices/elements.
    ///
    /// Saturates at [`u64::MAX`].
    /// [`Indexer::validate`] rejects an indexer whose length exceeds [`u64::MAX`], so the length of a validated indexer is exact.
    #[must_use]
    fn len(&self) -> u64;

    /// Returns if the indexer is empty (i.e. has a zero length).
    #[must_use]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the output shape of the indexer.
    #[must_use]
    fn output_shape(&self) -> Vec<u64>;

    /// Validate the indexer against an array with `array_shape`.
    ///
    /// An indexer is in-bounds if every index it references is within `array_shape`.
    /// An empty indexer references no indices, so it is in-bounds of any `array_shape` with a
    /// matching dimensionality.
    ///
    /// # Errors
    /// Returns [`IndexerError`] if the `array_shape` has an incompatible dimensionality or does not encapsulate the indices, or if the length of the indexer exceeds [`u64::MAX`].
    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError>;

    /// Return the indexer as an [`ArraySubsetTraits`].
    ///
    /// Returns [`None`] if the indexer does not represent a contiguous array subset.
    fn as_array_subset(&self) -> Option<&dyn ArraySubsetTraits> {
        None
    }

    /// Returns true if the indexer references every element of an array with `array_shape` exactly once, in C order.
    ///
    /// The indexer is then equivalent to the whole array, so callers may use bytes for the indexer as the bytes of the whole array.
    /// An indexer that references every element in another order (e.g. a permutation) must return false.
    ///
    /// The default implementation only recognises indexers that represent an array subset (see [`Indexer::as_array_subset`]), and is otherwise false.
    /// A false result is conservative: callers may still assume that some elements are not referenced.
    #[must_use]
    fn covers_array(&self, array_shape: &[u64]) -> bool {
        self.as_array_subset()
            .is_some_and(|subset| subset.is_whole(array_shape))
    }

    /// Returns an iterator over the indices of elements.
    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>>;

    /// Returns an iterator over the linearised indices of elements.
    ///
    /// # Errors
    /// Returns [`IndexerError`] if the `array_shape` has an incompatible dimensionality or does not encapsulate the indices.
    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError>;

    /// Returns an iterator over contiguous sequences of linearised element indices.
    ///
    /// # Errors
    /// Returns [`IndexerError`] if the `array_shape` has an incompatible dimensionality or does not encapsulate the indices.
    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError>;

    /// Return the byte ranges of the indexer in an array with `array_shape` and a fixed element size of `element_size`.
    ///
    /// # Errors
    /// Returns [`IndexerError`] if the `array_shape` has an incompatible dimensionality or does not encapsulate indices of the indexer.
    fn iter_contiguous_byte_ranges(
        &self,
        array_shape: &[u64],
        element_size: usize,
    ) -> Result<Box<dyn IndexerIterator<Item = std::ops::Range<u64>>>, IndexerError> {
        let element_size_u64 = element_size as u64;
        let byte_ranges = self.iter_contiguous_linearised_indices(array_shape)?.map(
            move |(array_index, contiguous_elements)| {
                let byte_index = array_index * element_size_u64;
                byte_index..byte_index + contiguous_elements * element_size_u64
            },
        );
        Ok(Box::new(byte_ranges))
    }
}

impl<T: Indexer> Indexer for &T {
    fn dimensionality(&self) -> usize {
        (**self).dimensionality()
    }

    fn len(&self) -> u64 {
        (**self).len()
    }

    fn output_shape(&self) -> Vec<u64> {
        (**self).output_shape()
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        (**self).validate(array_shape)
    }

    fn as_array_subset(&self) -> Option<&dyn ArraySubsetTraits> {
        (**self).as_array_subset()
    }

    fn covers_array(&self, array_shape: &[u64]) -> bool {
        (**self).covers_array(array_shape)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        (**self).iter_indices()
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        (**self).iter_linearised_indices(array_shape)
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        (**self).iter_contiguous_linearised_indices(array_shape)
    }
}

impl<T: Indexer> Indexer for &[T] {
    fn dimensionality(&self) -> usize {
        self.first().map_or(0, T::dimensionality)
    }

    fn len(&self) -> u64 {
        collection_len(self)
    }

    fn output_shape(&self) -> Vec<u64> {
        // flatten a slice of array subsets on output
        vec![self.len()]
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        validate_collection(self, array_shape)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        let indices = self.iter().map(Indexer::iter_indices).collect::<Vec<_>>();

        Box::new(indices.into_iter().flat_map(IntoIterator::into_iter))
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        let mut linearised_indices = Vec::with_capacity(self.iter().size_hint().0);
        for indexer in *self {
            linearised_indices.push(indexer.iter_linearised_indices(array_shape)?);
        }

        Ok(Box::new(
            linearised_indices
                .into_iter()
                .flat_map(IntoIterator::into_iter),
        ))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        let mut contiguous_linearised_indices = Vec::with_capacity(self.iter().size_hint().0);
        for indexer in *self {
            contiguous_linearised_indices
                .push(indexer.iter_contiguous_linearised_indices(array_shape)?);
        }

        Ok(Box::new(
            contiguous_linearised_indices
                .into_iter()
                .flat_map(IntoIterator::into_iter),
        ))
    }
}

impl<T: Indexer> Indexer for Vec<T> {
    fn dimensionality(&self) -> usize {
        self.as_slice().dimensionality()
    }

    fn len(&self) -> u64 {
        collection_len(self)
    }

    fn is_empty(&self) -> bool {
        self.is_empty()
    }

    fn output_shape(&self) -> Vec<u64> {
        self.as_slice().output_shape()
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        self.as_slice().validate(array_shape)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        self.as_slice().iter_indices()
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        self.as_slice().iter_linearised_indices(array_shape)
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        self.as_slice()
            .iter_contiguous_linearised_indices(array_shape)
    }
}

impl<T: Indexer, const N: usize> Indexer for [T; N] {
    fn dimensionality(&self) -> usize {
        self.as_slice().dimensionality()
    }

    fn len(&self) -> u64 {
        collection_len(self)
    }

    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    fn output_shape(&self) -> Vec<u64> {
        self.as_slice().output_shape()
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        self.as_slice().validate(array_shape)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        self.as_slice().iter_indices()
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        self.as_slice().iter_linearised_indices(array_shape)
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        self.as_slice()
            .iter_contiguous_linearised_indices(array_shape)
    }
}

/// Implement [`Indexer`] for a list of the indices of elements, with `$indices` the indices of an element.
macro_rules! impl_indexer_for_indices {
    ($indices:ty) => {
        impl Indexer for &[$indices] {
            fn dimensionality(&self) -> usize {
                self.first().map_or(0, |indices| indices.len())
            }

            fn len(&self) -> u64 {
                <[$indices]>::len(self) as u64
            }

            fn is_empty(&self) -> bool {
                <[$indices]>::is_empty(self)
            }

            fn output_shape(&self) -> Vec<u64> {
                vec![self.len()]
            }

            fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
                self.iter().try_for_each(|indices| {
                    if indices.len() != array_shape.len() {
                        Err(IncompatibleDimensionalityError::new(
                            self.dimensionality(),
                            array_shape.len(),
                        )
                        .into())
                    } else if std::iter::zip(indices.iter(), array_shape)
                        .any(|(index, size)| index >= size)
                    {
                        Err(IndexerError::new_oob(
                            indices.to_vec(),
                            array_shape.to_vec(),
                        ))
                    } else {
                        Ok(())
                    }
                })
            }

            fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
                let indices: Vec<ArrayIndices> = self
                    .iter()
                    .map(|indices| ArrayIndices::from(&indices[..]))
                    .collect();
                Box::new(indices.into_iter())
            }

            fn iter_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
                let mut linearised_indices = Vec::with_capacity(self.iter().size_hint().0);
                for indices in *self {
                    if indices.len() == array_shape.len() {
                        let index = ravel_indices(indices, array_shape).ok_or_else(|| {
                            IndexerError::new_oob(indices.to_vec(), array_shape.to_vec())
                        })?;
                        linearised_indices.push(index);
                    } else {
                        return Err(IncompatibleDimensionalityError::new(
                            self.dimensionality(),
                            array_shape.len(),
                        )
                        .into());
                    }
                }
                Ok(Box::new(linearised_indices.into_iter()))
            }

            fn iter_contiguous_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
                Ok(Box::new(
                    self.iter_linearised_indices(array_shape)?
                        .map(|index| (index, 1)),
                ))
            }
        }

        impl Indexer for Vec<$indices> {
            fn dimensionality(&self) -> usize {
                self.as_slice().dimensionality()
            }

            fn len(&self) -> u64 {
                self.len() as u64
            }

            fn is_empty(&self) -> bool {
                self.is_empty()
            }

            fn output_shape(&self) -> Vec<u64> {
                self.as_slice().output_shape()
            }

            fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
                self.as_slice().validate(array_shape)
            }

            fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
                self.as_slice().iter_indices()
            }

            fn iter_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
                self.as_slice().iter_linearised_indices(array_shape)
            }

            fn iter_contiguous_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
                self.as_slice()
                    .iter_contiguous_linearised_indices(array_shape)
            }
        }

        impl<const N: usize> Indexer for [$indices; N] {
            fn dimensionality(&self) -> usize {
                self.as_slice().dimensionality()
            }

            fn len(&self) -> u64 {
                self.as_slice().len() as u64
            }

            fn is_empty(&self) -> bool {
                self.as_slice().is_empty()
            }

            fn output_shape(&self) -> Vec<u64> {
                self.as_slice().output_shape()
            }

            fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
                self.as_slice().validate(array_shape)
            }

            fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
                self.as_slice().iter_indices()
            }

            fn iter_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
                self.as_slice().iter_linearised_indices(array_shape)
            }

            fn iter_contiguous_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
                self.as_slice()
                    .iter_contiguous_linearised_indices(array_shape)
            }
        }
    };
}

impl_indexer_for_indices!(ArrayIndices);
impl_indexer_for_indices!(Vec<u64>);

// specialisation?
// impl<T> Indexer for T where T: Iterator<Item = ArrayIndices> {}

macro_rules! impl_indexer_for_ranges {
    ($ty:ty) => {
        impl Indexer for $ty {
            fn dimensionality(&self) -> usize {
                (*self).len()
            }

            fn len(&self) -> u64 {
                ArraySubsetTraits::num_elements(self)
            }

            fn output_shape(&self) -> Vec<u64> {
                self.iter().map(|r| r.end.saturating_sub(r.start)).collect()
            }

            fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
                validate_array_subset(self, array_shape)
            }

            fn as_array_subset(&self) -> Option<&dyn ArraySubsetTraits> {
                Some(self)
            }

            fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
                Box::new(self.to_array_subset().indices().into_iter())
            }

            fn iter_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
                Ok(Box::new(
                    self.to_array_subset()
                        .linearised_indices(array_shape)?
                        .into_iter(),
                ))
            }

            fn iter_contiguous_linearised_indices(
                &self,
                array_shape: &[u64],
            ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
                Ok(Box::new(
                    self.to_array_subset()
                        .contiguous_linearised_indices(array_shape)?
                        .into_iter(),
                ))
            }
        }
    };
}

impl_indexer_for_ranges!(&[Range<u64>]);
impl_indexer_for_ranges!(Vec<Range<u64>>);

impl<const N: usize> Indexer for [Range<u64>; N] {
    fn dimensionality(&self) -> usize {
        N
    }

    fn len(&self) -> u64 {
        ArraySubsetTraits::num_elements(self)
    }

    fn output_shape(&self) -> Vec<u64> {
        self.iter().map(|r| r.end.saturating_sub(r.start)).collect()
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        validate_array_subset(self, array_shape)
    }

    fn as_array_subset(&self) -> Option<&dyn ArraySubsetTraits> {
        Some(self)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        Box::new(self.to_array_subset().indices().into_iter())
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        Ok(Box::new(
            self.to_array_subset()
                .linearised_indices(array_shape)?
                .into_iter(),
        ))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        Ok(Box::new(
            self.to_array_subset()
                .contiguous_linearised_indices(array_shape)?
                .into_iter(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArraySubset;

    #[test]
    fn length_overflow() {
        let shape = [1u64 << 32, 1 << 32];
        let ranges = [0..1u64 << 32, 0..1 << 32];
        let subset = ArraySubset::new_with_shape(shape);
        for indexer in [&ranges as &dyn Indexer, &subset as &dyn Indexer] {
            assert_eq!(indexer.len(), u64::MAX);
            assert!(matches!(
                indexer.validate(&shape),
                Err(IndexerError::LengthOverflow)
            ));
        }

        // A zero-sized dimension makes the region empty, even after an overflowing product
        let empty = [0..1u64 << 32, 0..1 << 32, 0..0];
        assert_eq!(empty.len(), 0);
        assert!(empty.validate(&[1 << 32, 1 << 32, 0]).is_ok());

        // Each subset is valid, but four of them are too long in total
        let quarter = ArraySubset::new_with_shape([1u64 << 32, 1 << 30]);
        let subsets = vec![quarter; 4];
        assert_eq!(Indexer::len(&subsets), u64::MAX);
        assert!(matches!(
            subsets.validate(&shape),
            Err(IndexerError::LengthOverflow)
        ));
        let three = &subsets[..3];
        assert_eq!(Indexer::len(&three), 3 << 62);
        assert!(three.validate(&shape).is_ok());
    }

    #[test]
    fn collection_order_empty_and_large() {
        for count in [0, 1, 1024] {
            let indices: Vec<Vec<u64>> = (0..count).rev().map(|i| vec![i]).collect();
            let subsets: Vec<_> = (0..count)
                .rev()
                .map(|i| ArraySubset::new_with_ranges(&[i..i + 1]))
                .collect();
            for indexer in [&indices as &dyn Indexer, &subsets as &dyn Indexer] {
                assert_eq!(
                    indexer
                        .iter_linearised_indices(&[1024])
                        .unwrap()
                        .collect::<Vec<_>>(),
                    (0..count).rev().collect::<Vec<_>>()
                );
                assert_eq!(
                    indexer
                        .iter_contiguous_linearised_indices(&[1024])
                        .unwrap()
                        .collect::<Vec<_>>(),
                    (0..count).rev().map(|i| (i, 1)).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn covers_array() {
        let whole = ArraySubset::new_with_ranges(&[0..2, 0..3]);
        assert!(Indexer::covers_array(&whole, &[2, 3]));
        assert!(Indexer::covers_array(&&whole, &[2, 3]));
        assert!([0..2, 0..3].covers_array(&[2, 3]));
        assert!(!Indexer::covers_array(&whole, &[2, 4]));
        assert!(!ArraySubset::new_with_ranges(&[1..2, 0..3]).covers_array(&[2, 3]));

        // Indexers that are not array subsets are conservatively not whole
        let indices: Vec<Vec<u64>> = vec![vec![0], vec![1]];
        assert!(!indices.covers_array(&[2]));
    }

    #[test]
    fn validate_start_shape_dimensionality() {
        assert!(validate_start_shape(&[0, 0], &[1, 1], &[2, 2]).is_ok());
        for (start, shape) in [(&[0][..], &[1, 1][..]), (&[0, 0], &[1])] {
            assert!(matches!(
                validate_start_shape(start, shape, &[2, 2]),
                Err(IndexerError::IncompatibleDimensionality(_))
            ));
        }
    }

    #[test]
    fn collection_first_error() {
        let indices: Vec<Vec<u64>> = vec![vec![0], vec![4], vec![0, 0]];
        let subsets = vec![
            ArraySubset::new_with_ranges(&[0..1]),
            ArraySubset::new_with_ranges(&[4..5]),
            ArraySubset::new_with_ranges(&[0..1, 0..1]),
        ];
        for indexer in [&indices as &dyn Indexer, &subsets as &dyn Indexer] {
            assert!(matches!(
                indexer.iter_linearised_indices(&[4]),
                Err(IndexerError::OutOfBounds(..))
            ));
            assert!(matches!(
                indexer.iter_contiguous_linearised_indices(&[4]),
                Err(IndexerError::OutOfBounds(..))
            ));
        }
        let indices = vec![vec![0], vec![0, 0], vec![4]];
        assert!(matches!(
            indices.iter_linearised_indices(&[4]),
            Err(IndexerError::IncompatibleDimensionality(..))
        ));
        assert!(matches!(
            indices.iter_contiguous_linearised_indices(&[4]),
            Err(IndexerError::IncompatibleDimensionality(..))
        ));
    }

    #[test]
    fn optional_chunk_shape() {
        for count in [0, 1, 1024] {
            let subset = ArraySubset::new_with_shape(vec![2; count]);
            assert_eq!(
                subset.chunk_shape().unwrap(),
                vec![std::num::NonZeroU64::new(2).unwrap(); count]
            );
        }
        assert!(
            ArraySubset::new_with_shape(vec![2, 0, 3])
                .chunk_shape()
                .is_none()
        );
    }

    /// Test `as_array_subset` is Some for types implementing `ArraySubsetTraits`.
    #[test]
    fn test_as_array_subset() {
        let subset = ArraySubset::new_with_shape(vec![10, 10]);

        // Direct call on concrete type
        assert!(subset.as_array_subset().is_some());

        // Call through &ArraySubset (via impl<T: Indexer> Indexer for &T)
        let ref_subset: &ArraySubset = &subset;
        assert!(ref_subset.as_array_subset().is_some());

        // Call through &dyn ArraySubsetTraits
        let dyn_ref: &dyn ArraySubsetTraits = &subset;
        assert!(dyn_ref.as_array_subset().is_some());

        // Call through &dyn Indexer from ArraySubset
        let indexer_ref: &dyn Indexer = &subset;
        assert!(indexer_ref.as_array_subset().is_some());

        // Range array also supports as_array_subset
        let ranges: [Range<u64>; 2] = [0..10, 0..10];
        assert!(ranges.as_array_subset().is_some());

        // Reference to range array
        let ranges_ref: &[Range<u64>; 2] = &ranges;
        assert!(ranges_ref.as_array_subset().is_some());

        // Vec of ranges
        let ranges_vec: Vec<Range<u64>> = vec![0..10, 0..10];
        assert!(ranges_vec.as_array_subset().is_some());

        // Slice of ranges
        let ranges_slice: &[Range<u64>] = ranges_vec.as_slice();
        assert!(ranges_slice.as_array_subset().is_some());

        // ... and through `&dyn Indexer`
        let indexer_ref: &dyn Indexer = &ranges_vec;
        assert!(indexer_ref.as_array_subset().is_some());
        let indexer_ref: &dyn Indexer = &ranges_slice;
        assert!(indexer_ref.as_array_subset().is_some());
    }

    /// `validate` must agree with the validation performed by the linearised indices iterators.
    fn assert_validate_matches_linearised(indexer: &dyn Indexer) {
        for array_shape in [
            vec![4, 4],
            vec![2, 8],
            vec![8, 2],
            vec![4],
            vec![4, 4, 4],
            vec![0, 0],
        ] {
            assert_eq!(
                indexer.validate(&array_shape).is_err(),
                indexer.iter_linearised_indices(&array_shape).is_err(),
                "{indexer:?} with array shape {array_shape:?}",
                indexer = indexer.output_shape()
            );
            assert_eq!(
                indexer.validate(&array_shape).is_err(),
                indexer
                    .iter_contiguous_linearised_indices(&array_shape)
                    .is_err(),
                "{indexer:?} with array shape {array_shape:?}",
                indexer = indexer.output_shape()
            );
        }
    }

    #[test]
    fn indexer_validate() {
        let shape = [4, 4];

        // Array subset shaped indexers
        let subset = ArraySubset::new_with_shape(vec![2, 2]);
        assert!(subset.validate(&shape).is_ok());
        assert!(matches!(
            ArraySubset::new_with_ranges(&[0..5, 0..2]).validate(&shape),
            Err(IndexerError::OutOfBounds(..))
        ));
        assert!(matches!(
            ArraySubset::new_with_shape(vec![2]).validate(&shape),
            Err(IndexerError::IncompatibleDimensionality(_))
        ));
        assert!([0..2, 0..2].validate(&shape).is_ok());
        assert!(vec![0..2, 0..2].validate(&shape).is_ok());
        assert!(vec![0..2, 0..2].as_slice().validate(&shape).is_ok());
        assert!(matches!(
            [0..2, 0..5].validate(&shape),
            Err(IndexerError::OutOfBounds(..))
        ));
        assert!(matches!(
            vec![0..5, 0..2].validate(&shape),
            Err(IndexerError::OutOfBounds(..))
        ));
        assert!(matches!(
            vec![0..2].as_slice().validate(&shape),
            Err(IndexerError::IncompatibleDimensionality(_))
        ));

        // Lists of indices
        let indices = vec![vec![0, 1], vec![3, 3]];
        assert!(indices.validate(&shape).is_ok());
        assert!(indices.as_slice().validate(&shape).is_ok());
        assert!([vec![0, 1], vec![3, 3]].validate(&shape).is_ok());
        assert!(matches!(
            vec![vec![0, 1], vec![4, 0]].validate(&shape),
            Err(IndexerError::OutOfBounds(..))
        ));
        assert!(matches!(
            vec![vec![0]].validate(&shape),
            Err(IndexerError::IncompatibleDimensionality(_))
        ));

        // Composites
        let subsets = vec![
            ArraySubset::new_with_shape(vec![2, 2]),
            ArraySubset::new_with_ranges(&[2..4, 2..4]),
        ];
        assert!(subsets.validate(&shape).is_ok());
        assert!(matches!(
            vec![
                ArraySubset::new_with_shape(vec![2, 2]),
                ArraySubset::new_with_ranges(&[2..5, 2..4]),
            ]
            .validate(&shape),
            Err(IndexerError::OutOfBounds(..))
        ));

        // ... and all of them agree with `iter_linearised_indices`
        assert_validate_matches_linearised(&subset);
        assert_validate_matches_linearised(&&subset);
        assert_validate_matches_linearised(&[0..2, 0..5]);
        assert_validate_matches_linearised(&vec![0..2, 0..2]);
        assert_validate_matches_linearised(&vec![0..2, 0..2].as_slice());
        assert_validate_matches_linearised(&indices);
        assert_validate_matches_linearised(&indices.as_slice());
        assert_validate_matches_linearised(&[vec![0, 1], vec![4, 4]]);
        assert_validate_matches_linearised(&ArraySubset::new_with_ranges(&[4..4, 0..2]));
        assert_validate_matches_linearised(&ArraySubset::new_with_ranges(&[5..5, 0..2]));
        assert_validate_matches_linearised(&ArraySubset::new_empty(2));
        assert_validate_matches_linearised(&[4..4, 0..2]);
        assert_validate_matches_linearised(&subsets);
        assert_validate_matches_linearised(&subsets.as_slice());
    }
}
