use zarrs_byte_range::ByteRange;
use zarrs_storage::byte_range::ByteRangeIterator;

/// The number of byte ranges mapped into an inline array rather than a `Vec`.
const INLINE_BYTE_RANGES: usize = 4;

/// Map the byte ranges a partial decoder passes to its input, before the input reads any of them.
///
/// Up to a few byte ranges are mapped into an inline array without allocating a `Vec`.
/// The returned iterator has an exact size hint.
///
/// # Errors
/// Returns the first error of `map`.
pub fn map_byte_ranges<E>(
    byte_ranges: impl IntoIterator<Item = ByteRange>,
    mut map: impl FnMut(ByteRange) -> Result<ByteRange, E>,
) -> Result<ByteRangeIterator<'static>, E> {
    let mut byte_ranges = byte_ranges.into_iter();
    let mut inline = [ByteRange::FromStart(0, None); INLINE_BYTE_RANGES];
    let mut len = 0;
    for slot in &mut inline {
        let Some(byte_range) = byte_ranges.next() else {
            break;
        };
        *slot = map(byte_range)?;
        len += 1;
    }
    if len < INLINE_BYTE_RANGES {
        return Ok(Box::new(inline.into_iter().take(len)));
    }
    let Some(byte_range) = byte_ranges.next() else {
        return Ok(Box::new(inline.into_iter()));
    };

    let mut mapped =
        Vec::with_capacity((INLINE_BYTE_RANGES + 1).saturating_add(byte_ranges.size_hint().0));
    mapped.extend(inline);
    mapped.push(map(byte_range)?);
    for byte_range in byte_ranges {
        mapped.push(map(byte_range)?);
    }
    Ok(Box::new(mapped.into_iter()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double(byte_range: ByteRange) -> Result<ByteRange, u64> {
        match byte_range {
            ByteRange::FromStart(offset, length) if offset < 100 => {
                Ok(ByteRange::FromStart(offset * 2, length))
            }
            ByteRange::FromStart(offset, _) | ByteRange::Suffix(offset) => Err(offset),
        }
    }

    #[test]
    fn map_byte_ranges_valid() {
        for n in 0..10 {
            let byte_ranges = (0..n).map(|i| ByteRange::FromStart(i, Some(1)));
            let mapped = map_byte_ranges(byte_ranges, double).unwrap();
            assert_eq!(mapped.size_hint(), (n as usize, Some(n as usize)));
            assert_eq!(
                mapped.collect::<Vec<_>>(),
                (0..n)
                    .map(|i| ByteRange::FromStart(i * 2, Some(1)))
                    .collect::<Vec<_>>()
            );

            // An inexact size hint
            let byte_ranges = (0..n * 2)
                .filter(|i| i % 2 == 0)
                .map(|i| ByteRange::FromStart(i / 2, None));
            let mapped = map_byte_ranges(byte_ranges, double).unwrap();
            assert_eq!(mapped.size_hint(), (n as usize, Some(n as usize)));
            assert_eq!(mapped.count(), n as usize);
        }
    }

    #[test]
    fn map_byte_ranges_first_error() {
        for n in 1..10 {
            for invalid in 0..n {
                let byte_ranges = (0..n).map(|i| {
                    if i < invalid {
                        ByteRange::FromStart(i, None)
                    } else {
                        ByteRange::Suffix(i)
                    }
                });
                assert_eq!(map_byte_ranges(byte_ranges, double).err(), Some(invalid));
            }
        }
    }
}
