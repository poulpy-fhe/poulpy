use poulpy_hal::source::Source;
use rand::Rng;

/// Draws one centered digit of width `base2k` per coefficient, consuming one word each.
pub fn znx_fill_uniform_portable(base2k: usize, res: &mut [i64], source: &mut Source) {
    znx_fill_uniform_words_portable(base2k, res, || source.next_u64());
}

pub(crate) fn znx_fill_uniform_words_portable(base2k: usize, res: &mut [i64], mut next: impl FnMut() -> u64) {
    let pow2k: u64 = 1 << base2k;
    let mask: u64 = pow2k - 1;
    let pow2k_half: i64 = (pow2k >> 1) as i64;
    res.iter_mut().for_each(|xi| *xi = (next() & mask) as i64 - pow2k_half);
}
