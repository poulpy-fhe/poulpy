//! The cosine and the sine of a `Quad`, as `CKKSFloat::ckks_sin_cos` computes them.
//!
//! The host evaluates both to 192 bits and rounds the results once. The kernels compute on fixed-point integers of
//! 32-bit words, low word first, to about 180 bits, and round once. The two agree on every value whose distance to
//! the middle of two neighboring `Quad` is above that error.

use cubecl::prelude::*;

use crate::float::{Format, Soft, Words, choose, negate_if, normalize_round_words};

const F128: Format = Format::F128;

/// The words of a fraction of the series.
const SERIES: usize = 6;
/// The fraction words of the reduction, which keep `SERIES` words of an angle next to a multiple of `pi / 2`.
const FRACTION: usize = 10;
/// The terms of a series below `(pi / 4)^2`, past which nothing is left of 192 bits.
const TERMS: u32 = 22;

/// `pi / 2`, with `FRACTION` fraction words.
#[cube]
fn half_pi() -> Array<u32> {
    let mut words = Array::<u32>::new(comptime!(FRACTION + 1));
    words[0] = 0x1C68_09BCu32;
    words[1] = 0xA294_10F3u32;
    words[2] = 0x7627_3644u32;
    words[3] = 0x0417_7D4Cu32;
    words[4] = 0x14CF_98E8u32;
    words[5] = 0x5204_9C11u32;
    words[6] = 0x01B8_39A2u32;
    words[7] = 0x898C_C517u32;
    words[8] = 0x42D1_8469u32;
    words[9] = 0x921F_B544u32;
    words[10] = 1u32;
    words
}

/// The words of `|x|`, with `FRACTION` fraction words, for `x` zero or of magnitude from `2^-190` to `2^31`.
#[cube]
fn fixed(x: &Soft) -> Array<u32> {
    let mut words = Array::<u32>::new(comptime!(FRACTION + 1));
    let shift = select(x.mant == 0u64, 0i32, x.exp - 127i32 + comptime!(32 * FRACTION as i32));
    let skip = u32::cast_from(shift >> 5i32);
    let bits = u64::cast_from(shift & 31i32);
    #[unroll]
    for i in 0..comptime!(FRACTION + 1) {
        // Below the significand, `at` wraps above it.
        let at = i as u32 - skip;
        let mut word = 0u32;
        let mut below = 0u32;
        if at < 4u32 {
            word = significand_word(x, at);
        }
        if at - 1u32 < 4u32 {
            below = significand_word(x, at - 1u32);
        }
        let both = (u64::cast_from(word) << 32u64) | u64::cast_from(below);
        words[i] = u32::cast_from((both << bits) >> 32u64);
    }
    words
}

/// Word `at`, below 4, of the significand of `x`.
#[cube]
fn significand_word(x: &Soft, at: u32) -> u32 {
    let word = select(at < 2u32, x.low, x.mant);
    u32::cast_from(word >> u64::cast_from(32u32 * (at & 1u32)))
}

/// The high words of the product of two fractions.
#[cube]
fn times(x: &Array<u32>, y: &Array<u32>) -> Array<u32> {
    let product = full_product(x, y);
    let mut high = Array::<u32>::new(SERIES);
    #[unroll]
    for i in 0..SERIES {
        high[i] = product[i + SERIES];
    }
    high
}

#[cube]
fn full_product(x: &Array<u32>, y: &Array<u32>) -> Array<u32> {
    let mut product = Array::<u32>::new(comptime!(2 * SERIES));
    #[unroll]
    for i in 0..comptime!(2 * SERIES) {
        product[i] = 0u32;
    }
    #[unroll]
    for i in 0..SERIES {
        let mut carry = 0u64;
        let word = u64::cast_from(x[i]);
        #[unroll]
        for j in 0..SERIES {
            let sum = word * u64::cast_from(y[j]) + u64::cast_from(product[i + j]) + carry;
            product[i + j] = u32::cast_from(sum);
            carry = sum >> 32u64;
        }
        product[i + SERIES] = u32::cast_from(carry);
    }
    product
}

/// `1 - x`, less one unit.
#[cube]
fn complement(x: &Array<u32>) -> Array<u32> {
    let mut out = Array::<u32>::new(SERIES);
    #[unroll]
    for i in 0..SERIES {
        out[i] = !x[i];
    }
    out
}

/// The sum `t` of the series `1 - t = 1 - z / (a (a + 1)) (1 - z / ((a + 2) (a + 3)) (1 - ...))`: that of the cosine
/// of the root of `z` from `a = 1`, and that of its sine, divided by the root, from `a = 2`.
#[cube]
fn series(z: &Array<u32>, first: u32) -> Array<u32> {
    let mut sum = Array::<u32>::new(SERIES);
    #[unroll]
    for i in 0..SERIES {
        sum[i] = 0u32;
    }
    let mut left = TERMS.runtime();
    while left != 0u32 {
        left -= 1u32;
        let a = first + 2u32 * left;
        let divisor = a * (a + 1u32);
        let term = times(z, &complement(&sum));
        // Half a word at a time: the remainder is below 2^11.
        let mut rest = 0u32;
        #[unroll]
        for i in 0..SERIES {
            let word = term[comptime!(SERIES - 1 - i)];
            let high = (rest << 16u32) | (word >> 16u32);
            let low = ((high % divisor) << 16u32) | (word & 0xFFFFu32);
            rest = low % divisor;
            sum[comptime!(SERIES - 1 - i)] = ((high / divisor) << 16u32) | (low / divisor);
        }
    }
    sum
}

#[cube]
fn join(high: u32, low: u32) -> u64 {
    (u64::cast_from(high) << 32u64) | u64::cast_from(low)
}

/// The cosine and the sine of `x`, zero or of magnitude from `2^-61` to `2^7`.
#[cube]
pub(crate) fn cos_sin(x: &Soft) -> (Soft, Soft) {
    // `|x| = n pi / 2 + r`, with `n` the nearest integer up to the error of the constant.
    let mut r = fixed(x);
    let top = join(r[FRACTION], r[comptime!(FRACTION - 1)]);
    let n = u32::cast_from((top * 0xA2_F983u64 + (1u64 << 55u64)) >> 56u64);
    let quarter = half_pi();
    let mut borrow = 0u64;
    #[unroll]
    for i in 0..comptime!(FRACTION + 1) {
        let take = u64::cast_from(n) * u64::cast_from(quarter[i]) + borrow;
        let word = u64::cast_from(r[i]);
        let low = take & 0xFFFF_FFFFu64;
        r[i] = u32::cast_from(word - low);
        borrow = (take >> 32u64) + u64::cast_from(word < low);
    }
    let negative = r[FRACTION] >> 31u32;
    let mask = 0u32 - negative;
    let mut carry = u64::cast_from(negative);
    #[unroll]
    for i in 0..comptime!(FRACTION + 1) {
        let word = u64::cast_from(r[i] ^ mask) + carry;
        r[i] = u32::cast_from(word);
        carry = word >> 32u64;
    }

    // The square, from the top words of the fraction.
    let mut head = Array::<u32>::new(SERIES);
    #[unroll]
    for i in 0..SERIES {
        head[i] = r[comptime!(FRACTION - SERIES) + i];
    }
    let z = times(&head, &head);

    // The significand of `r`, below `2^-zeros`.
    let mut zeros = 0u32;
    let mut found = false;
    #[unroll]
    for i in 0..FRACTION {
        let word = r[comptime!(FRACTION - 1 - i)];
        if !found {
            zeros += word.leading_zeros();
            found = word != 0u32;
        }
    }
    let skip = zeros >> 5u32;
    let bits = u64::cast_from(zeros & 31u32);
    #[unroll]
    for i in 0..SERIES {
        let at = comptime!((FRACTION - SERIES) as u32) + i as u32;
        let mut word = 0u32;
        let mut below = 0u32;
        if at >= skip {
            word = r[(at - skip) as usize];
        }
        if at > skip {
            below = r[(at - skip - 1u32) as usize];
        }
        head[i] = u32::cast_from((join(word, below) << bits) >> 32u64);
    }

    let product = full_product(&head, &complement(&series(&z, 2u32)));
    let sin = normalize_round_words(
        negative,
        0u32,
        -1i32 - i32::cast_from(zeros),
        &Words {
            w3: join(product[11], product[10]),
            w2: join(product[9], product[8]),
            w1: join(product[7], product[6]),
            w0: join(product[5], product[4]),
        },
        F128,
    );
    // `1 - t` exactly, one when `t` is zero.
    let sum = series(&z, 1u32);
    let s2 = join(sum[5], sum[4]);
    let s1 = join(sum[3], sum[2]);
    let s0 = join(sum[1], sum[0]);
    let w0 = 0u64 - s0;
    let borrow0 = u64::cast_from(s0 != 0u64);
    let w1 = 0u64 - s1 - borrow0;
    let borrow1 = u64::cast_from((s1 | s0) != 0u64);
    let w2 = 0u64 - s2 - borrow1;
    let one = (s2 | s1 | s0) == 0u64;
    let cos = normalize_round_words(
        0u32,
        0u32,
        select(one, 0i32, -1i32),
        &Words {
            w3: select(one, 1u64 << 63u64, w2),
            w2: w1,
            w1: w0,
            w0: 0u64,
        },
        F128,
    );

    let odd = n & 1u32;
    let half_turn = (n >> 1u32) & 1u32;
    (
        negate_if(&choose(odd == 0u32, &cos, &sin), odd ^ half_turn),
        negate_if(&choose(odd == 0u32, &sin, &cos), half_turn ^ x.sign),
    )
}
