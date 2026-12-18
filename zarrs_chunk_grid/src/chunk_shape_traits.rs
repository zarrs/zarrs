use std::num::{NonZeroU64, NonZeroUsize};

use zarrs_metadata::ArrayShape;

mod sealed {
    pub trait Sealed {}
}
impl<T> sealed::Sealed for T where T: AsRef<[NonZeroU64]> {}

/// A trait for chunk shapes.
pub trait ChunkShapeTraits: AsRef<[NonZeroU64]> + sealed::Sealed {
    /// Convert a chunk shape to an array shape.
    #[must_use]
    fn to_array_shape(&self) -> ArrayShape {
        self.as_ref().iter().map(|i| i.get()).collect()
    }

    /// Return the number of elements.
    ///
    /// Equal to the product of the components of its shape, saturating at [`u64::MAX`].
    #[must_use]
    fn num_elements(&self) -> NonZeroU64 {
        unsafe {
            // SAFETY: a saturating product of nonzero components is nonzero
            NonZeroU64::new_unchecked(self.num_elements_u64())
        }
    }

    /// Return the number of elements as a nonzero usize.
    ///
    /// Equal to the product of the components of its shape.
    ///
    /// # Panics
    /// Panics if the number of elements exceeds [`usize::MAX`].
    #[must_use]
    fn num_elements_nonzero_usize(&self) -> NonZeroUsize {
        unsafe {
            // SAFETY: a saturating product of nonzero components is nonzero
            NonZeroUsize::new_unchecked(usize::try_from(self.num_elements_u64()).unwrap())
        }
    }

    /// Return the number of elements as a u64.
    ///
    /// Equal to the product of the components of its shape, saturating at [`u64::MAX`].
    #[must_use]
    fn num_elements_u64(&self) -> u64 {
        self.as_ref()
            .iter()
            .fold(1u64, |acc, size| acc.saturating_mul(size.get()))
    }

    /// Return the number of elements as a usize.
    ///
    /// Equal to the product of the components of its shape.
    ///
    /// # Panics
    /// Panics if the number of elements exceeds [`usize::MAX`].
    #[must_use]
    fn num_elements_usize(&self) -> usize {
        usize::try_from(self.num_elements_u64()).unwrap()
    }
}

impl<T> ChunkShapeTraits for T where T: AsRef<[NonZeroU64]> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_elements_saturates() {
        let shape = [NonZeroU64::new(1 << 32).unwrap(); 2];
        assert_eq!(shape.num_elements_u64(), u64::MAX);
        assert_eq!(shape.num_elements().get(), u64::MAX);
        let shape = [NonZeroU64::new(3).unwrap(), NonZeroU64::new(5).unwrap()];
        assert_eq!(shape.num_elements().get(), 15);
    }
}
