use bytemuck::{cast_slice, cast_slice_mut};
use dashu_int::{UBig, Word};

/// `value`, below `2^(64 L)`, as `L` little-endian 64-bit words, on a target of either `dashu` [`Word`] width.
///
/// # Panics
///
/// If `value` does not fit.
pub fn le_words<const L: usize>(value: &UBig) -> [u64; L] {
    let mut words: [u64; L] = [0; L];
    let value: &[Word] = value.as_words();
    cast_slice_mut::<u64, Word>(&mut words)[..value.len()].copy_from_slice(value);
    words
}

/// The integer of the little-endian 64-bit `words`, on a target of either `dashu` [`Word`] width.
pub fn from_le_words(words: &[u64]) -> UBig {
    UBig::from_words(cast_slice::<u64, Word>(words))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_round_trip() {
        for words in [
            [0, 0, 0],
            [1, 0, 0],
            [u64::MAX; 3],
            [0, 1 << 63, 0],
            [0x0123_4567_89ab_cdef, 1 << 32, 7],
        ] {
            let value: UBig = from_le_words(&words);
            let expected: UBig = words
                .iter()
                .rev()
                .fold(UBig::ZERO, |value, &word| (value << 64) + UBig::from(word));
            assert_eq!(value, expected);
            assert_eq!(le_words::<3>(&value), words);
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn a_value_that_does_not_fit_is_refused() {
        le_words::<1>(&(UBig::ONE << 64));
    }
}
