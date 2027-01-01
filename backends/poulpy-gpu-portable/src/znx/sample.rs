//! Sampling on the device, from a seed: secrets and noise by the sampling laws
//! of `poulpy_hal::api`, and the mask as the contract of
//! `vec_znx_fill_uniform_source` fixes it. A seed gives the same values on
//! every backend sampling under ChaCha8.
//!
//! The generator is ChaCha8, keyed by the seed, and a thread holds its state
//! in 18 words: the 16 words of its current block, the index of its next word
//! and its block counter. `rng_at_block` places a thread at the first word of
//! any block of any stream, `rng_at` at any 32-bit word, and `w64_at` reads
//! one 64-bit word of a stream, so a thread starts at its first word without
//! reading the words before it.
//!
//! The mask runs one thread per ChaCha8 block of its one stream. The laws of
//! fixed size (uniform noise, a centered binomial, a Gaussian of bound up to
//! 64, the probability secrets) run one thread per coefficient, the laws of variable size (a
//! Gaussian of bound above 64, the block secret) one thread per chunk of
//! `STREAM_CHUNK` coefficients. A fixed-weight secret draws its positions into
//! two bitmaps block by block, a block being the steps `j` of one bitmap word
//! `j / 64`: one launch zeroes its temporary and draws the first block, then
//! each block takes a launch of one thread per word below its own, when
//! there is one, and a launch of one thread, and one thread per 64
//! coefficients writes the bitmaps out.
//!
//! Every launcher wipes its host copy of the key words once the launch is
//! recorded: a mask may be a secret share. A fixed-weight draw passes them
//! to its first launch only, which keeps them in the temporary. The scalars
//! of a launch, the key words among them, pass through the buffers of the
//! device framework, which these wipes do not reach.

use cubecl::prelude::*;
use poulpy_hal::{prng::STREAM_CHUNK, wipe_bytes};

use super::Column;
#[cfg(feature = "enable-bin-fhe")]
use super::Columns;
use crate::runtime::{Binding, GpuRuntime, Label, Word, launch_words};

/// Words of a thread's generator: the 16 words of its current block, the
/// index of its next word and its block counter.
const RNG_WORDS: usize = 18;
const NEXT: usize = 16;
const COUNTER: usize = 17;

const CHUNK: u32 = STREAM_CHUNK as u32;

#[cube]
fn rotl(v: u32, #[comptime] by: u32) -> u32 {
    (v << by) | (v >> comptime!(32 - by))
}

#[cube]
fn quarter(x: &mut Array<u32>, #[comptime] a: usize, #[comptime] b: usize, #[comptime] c: usize, #[comptime] d: usize) {
    x[a] += x[b];
    x[d] = rotl(x[d] ^ x[a], 16u32);
    x[c] += x[d];
    x[b] = rotl(x[b] ^ x[c], 12u32);
    x[a] += x[b];
    x[d] = rotl(x[d] ^ x[a], 8u32);
    x[c] += x[d];
    x[b] = rotl(x[b] ^ x[c], 7u32);
}

/// The next ChaCha8 block of the keystream `stream` under `key`, at the
/// generator's counter: words 0 to 3 the constants, 4 to 11 the key, 12 and 13
/// the block counter and 14 and 15 the stream, as `rand_chacha` lays them out.
#[cube]
fn refill(rng: &mut Array<u32>, key: &Array<u32>, stream: u32) {
    let mut init = Array::<u32>::new(16usize);
    init[0] = 0x6170_7865u32;
    init[1] = 0x3320_646eu32;
    init[2] = 0x7962_2d32u32;
    init[3] = 0x6b20_6574u32;
    #[unroll]
    for i in 0..8usize {
        init[4 + i] = key[i];
    }
    init[12] = rng[COUNTER];
    init[13] = 0u32;
    init[14] = stream;
    init[15] = 0u32;
    let mut x = Array::<u32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        x[i] = init[i];
    }
    #[unroll]
    for _ in 0..4usize {
        quarter(&mut x, 0usize, 4usize, 8usize, 12usize);
        quarter(&mut x, 1usize, 5usize, 9usize, 13usize);
        quarter(&mut x, 2usize, 6usize, 10usize, 14usize);
        quarter(&mut x, 3usize, 7usize, 11usize, 15usize);
        quarter(&mut x, 0usize, 5usize, 10usize, 15usize);
        quarter(&mut x, 1usize, 6usize, 11usize, 12usize);
        quarter(&mut x, 2usize, 7usize, 8usize, 13usize);
        quarter(&mut x, 3usize, 4usize, 9usize, 14usize);
    }
    #[unroll]
    for i in 0..16usize {
        rng[i] = x[i] + init[i];
    }
    rng[NEXT] = 0u32;
    rng[COUNTER] += 1u32;
}

#[cube]
fn new_rng() -> Array<u32> {
    let mut rng = Array::<u32>::new(RNG_WORDS);
    rng[NEXT] = 16u32;
    rng[COUNTER] = 0u32;
    rng
}

/// A generator of the keystream `stream` under `key` positioned at the first
/// word of its block `block`.
#[cube]
fn rng_at_block(key: &Array<u32>, stream: u32, block: u32) -> Array<u32> {
    let mut rng = Array::<u32>::new(RNG_WORDS);
    rng[COUNTER] = block;
    refill(&mut rng, key, stream);
    rng
}

/// A generator of the keystream `stream` under `key` positioned at its 32-bit
/// word `word`: the next [`next_u32`] returns that word.
#[cube]
fn rng_at(key: &Array<u32>, stream: u32, word: u32) -> Array<u32> {
    let mut rng = rng_at_block(key, stream, word / 16u32);
    rng[NEXT] = word % 16u32;
    rng
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn new_key(k0: u32, k1: u32, k2: u32, k3: u32, k4: u32, k5: u32, k6: u32, k7: u32) -> Array<u32> {
    let mut key = Array::<u32>::new(8usize);
    key[0] = k0;
    key[1] = k1;
    key[2] = k2;
    key[3] = k3;
    key[4] = k4;
    key[5] = k5;
    key[6] = k6;
    key[7] = k7;
    key
}

/// The key stored from word `at` of `seeds`.
#[cfg(feature = "enable-bin-fhe")]
#[cube]
fn stored_key<W: Word>(seeds: &[W], at: u32) -> Array<u32> {
    let mut key = Array::<u32>::new(8usize);
    #[unroll]
    for i in 0..4usize {
        let word = seeds[at as usize + i];
        key[2 * i] = W::low(word);
        key[2 * i + 1] = W::high(word);
    }
    key
}

#[cube]
fn next_u32(rng: &mut Array<u32>, key: &Array<u32>, stream: u32) -> u32 {
    if rng[NEXT] == 16u32 {
        refill(rng, key, stream);
    }
    let value = rng[rng[NEXT] as usize];
    rng[NEXT] += 1u32;
    value
}

#[cube]
fn next_u64<W: Word>(rng: &mut Array<u32>, key: &Array<u32>, stream: u32) -> W {
    let lo = next_u32(rng, key, stream);
    let hi = next_u32(rng, key, stream);
    W::join(lo, hi)
}

/// `w64(S, t)` of the sampling laws, `S` the keystream `stream` under `key`.
#[cube]
fn w64_at<W: Word>(key: &Array<u32>, stream: u32, t: u32) -> W {
    let mut rng = rng_at(key, stream, 2u32 * t);
    next_u64::<W>(&mut rng, key, stream)
}

/// A uniform integer below `limit > 0`, by rejection on the bits of `limit - 1`.
#[cube]
fn below_u32(limit: u32, rng: &mut Array<u32>, key: &Array<u32>, stream: u32) -> u32 {
    let mut value = 0u32;
    if limit > 1u32 {
        let mask = u32::MAX >> (limit - 1u32).leading_zeros();
        value = next_u32(rng, key, stream) & mask;
        while value >= limit {
            value = next_u32(rng, key, stream) & mask;
        }
    }
    value
}

/// Adds the signed digit `digit` to word `index` of `res`, an `i64` or the
/// low word of an `i128`, wrapping.
#[cube]
fn add_digit<W: Word>(res: &mut [W], index: u32, words: u32, digit: W) {
    let lo = res[index as usize];
    let sum = lo + digit;
    res[index as usize] = sum;
    if words == 2u32 {
        // The high word takes the sign extension of the digit and the carry.
        let carry = W::of(u32::cast_from(sum < lo));
        let extension = W::of(0u32) - W::right(digit, 63u32);
        res[(index + 1u32) as usize] += extension + carry;
    }
}

// Fixed-width unsigned integers, little-endian `u32` limbs, `w` of them. The
// host sizes `w` so that no operation below overflows.

#[cube]
fn mw_set(dst: &mut Array<u32>, value: u32, #[comptime] w: usize) {
    dst[0] = value;
    #[unroll]
    for i in 1..w {
        dst[i] = 0u32;
    }
}

#[cube]
fn mw_copy(dst: &mut Array<u32>, src: &Array<u32>, #[comptime] w: usize) {
    #[unroll]
    for i in 0..w {
        dst[i] = src[i];
    }
}

/// `a < b`.
#[cube]
fn mw_lt(a: &Array<u32>, b: &Array<u32>, #[comptime] w: usize) -> bool {
    let mut lt = false;
    let mut decided = false;
    #[unroll]
    for k in 0..w {
        let i = w - 1 - k;
        if !decided && a[i] != b[i] {
            lt = a[i] < b[i];
            decided = true;
        }
    }
    lt
}

#[cube]
fn mw_is(a: &Array<u32>, value: u32, #[comptime] w: usize) -> bool {
    let mut equal = a[0] == value;
    #[unroll]
    for i in 1..w {
        equal = equal && a[i] == 0u32;
    }
    equal
}

/// `dst = a + b`.
#[cube]
fn mw_add<W: Word>(dst: &mut Array<u32>, a: &Array<u32>, b: &Array<u32>, #[comptime] w: usize) {
    let mut carry = W::of(0u32);
    #[unroll]
    for i in 0..w {
        let sum = W::of(a[i]) + W::of(b[i]) + carry;
        dst[i] = W::low(sum);
        carry = W::right(sum, 32u32);
    }
}

/// `dst = a - b`, `b <= a`.
#[cube]
fn mw_sub(dst: &mut Array<u32>, a: &Array<u32>, b: &Array<u32>, #[comptime] w: usize) {
    let mut borrow = 0u32;
    #[unroll]
    for i in 0..w {
        let x = a[i];
        let y = b[i];
        let d = x - y - borrow;
        borrow = u32::cast_from((x < y) || (x == y && borrow == 1u32));
        dst[i] = d;
    }
}

/// `dst = a * s`.
#[cube]
fn mw_mul_u32<W: Word>(dst: &mut Array<u32>, a: &Array<u32>, s: u32, #[comptime] w: usize) {
    let mut carry = W::of(0u32);
    #[unroll]
    for i in 0..w {
        let product = W::product(a[i], s) + carry;
        dst[i] = W::low(product);
        carry = W::right(product, 32u32);
    }
}

/// `dst = a * b`, the low `w` limbs. Not unrolled: a large sigma takes
/// many limbs, and the kernel stays linear in them.
#[cube]
fn mw_mul<W: Word>(dst: &mut Array<u32>, a: &Array<u32>, b: &Array<u32>, #[comptime] w: usize) {
    for i in 0..w {
        dst[i] = 0u32;
    }
    for i in 0..w {
        let mut carry = W::of(0u32);
        for j in 0..(w - i) {
            let acc = W::of(dst[i + j]) + W::product(a[i], b[j]) + carry;
            dst[i + j] = W::low(acc);
            carry = W::right(acc, 32u32);
        }
    }
}

/// A uniform integer below `limit > 0` into `dst`, by rejection on the bits of `limit - 1`.
#[cube]
fn mw_below(dst: &mut Array<u32>, limit: &Array<u32>, rng: &mut Array<u32>, key: &Array<u32>, stream: u32, #[comptime] w: usize) {
    let mut candidate = Array::<u32>::new(w);
    mw_set(&mut candidate, 0u32, w);
    if !mw_is(limit, 1u32, w) {
        // The bits of `limit - 1`.
        let mut one = Array::<u32>::new(w);
        mw_set(&mut one, 1u32, w);
        let mut top = Array::<u32>::new(w);
        mw_sub(&mut top, limit, &one, w);
        let mut bits = 0u32;
        #[unroll]
        for i in 0..w {
            if top[i] != 0u32 {
                bits = (i as u32) * 32u32 + 32u32 - top[i].leading_zeros();
            }
        }
        let words = bits.div_ceil(32u32);
        let mask = u32::MAX >> ((32u32 - bits % 32u32) % 32u32);
        let mut accepted = false;
        while !accepted {
            #[unroll]
            for i in 0..w {
                let mut word = 0u32;
                if (i as u32) < words {
                    word = next_u32(rng, key, stream);
                    if (i as u32) + 1u32 == words {
                        word &= mask;
                    }
                }
                candidate[i] = word;
            }
            accepted = mw_lt(&candidate, limit, w);
        }
    }
    mw_copy(dst, &candidate, w);
}

/// Bernoulli(exp(-num / den)) for `num <= den`: the series test of
/// Canonne, Kamath and Steinke, exactly.
#[cube]
fn bernoulli_exp_unit<W: Word>(
    num: &Array<u32>,
    den: &Array<u32>,
    rng: &mut Array<u32>,
    key: &Array<u32>,
    stream: u32,
    #[comptime] w: usize,
) -> bool {
    let mut limit = Array::<u32>::new(w);
    let mut draw = Array::<u32>::new(w);
    let mut j = 1u32;
    let mut done = false;
    let mut result = false;
    while !done {
        mw_mul_u32::<W>(&mut limit, den, j, w);
        mw_below(&mut draw, &limit, rng, key, stream, w);
        if mw_lt(&draw, num, w) {
            j += 1u32;
        } else {
            done = true;
            result = (j & 1u32) == 1u32;
        }
    }
    result
}

/// Bernoulli(exp(-1)): the series test on `1 / 1`, in words.
#[cube]
fn bernoulli_exp_one(rng: &mut Array<u32>, key: &Array<u32>, stream: u32) -> bool {
    let mut j = 1u32;
    while below_u32(j, rng, key, stream) == 0u32 {
        j += 1u32;
    }
    (j & 1u32) == 1u32
}

/// Writes the signed integer `value` (two's complement on `w` limbs), shifted
/// left by `shift`, as balanced radix-`2^base2k` digits added to limbs `first`
/// to `size - 1` of coefficient `i` of `res`, the last limb holding the least
/// significant digit.
#[cube]
#[allow(clippy::too_many_arguments)]
fn add_wide_digits<W: Word>(
    res: &mut [W],
    value: &mut Array<u32>,
    i: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    first: u32,
    size: u32,
    base2k: u32,
    shift: u32,
    #[comptime] w: usize,
) {
    // value <<= shift, shift < 64.
    let limb_shift = shift / 32u32;
    let bit_shift = shift % 32u32;
    #[unroll]
    for k in 0..w {
        let j = (w - 1 - k) as u32;
        let mut word = 0u32;
        if j >= limb_shift {
            word = value[(j - limb_shift) as usize] << bit_shift;
            if bit_shift != 0u32 && j > limb_shift {
                word |= value[(j - limb_shift - 1u32) as usize] >> (32u32 - bit_shift);
            }
        }
        value[j as usize] = word;
    }
    let mask = W::left(W::of(1u32), base2k) - W::of(1u32);
    let half = W::left(W::of(1u32), base2k - 1u32);
    let digit_limbs = base2k / 32u32;
    let digit_bits = base2k % 32u32;
    let mut limb = size;
    while limb > first {
        limb -= 1u32;
        let low = W::join(value[0], value[1]) & mask;
        let up = low >= half;
        let digit = low - ((W::of(0u32) - W::of(u32::cast_from(up))) & (mask + W::of(1u32)));
        // value = floor(value / 2^base2k) + up, arithmetically.
        let fill = 0u32 - (value[w - 1] >> 31u32);
        #[unroll]
        for j in 0..w {
            let at = j as u32 + digit_limbs;
            let mut a = fill;
            if at < w as u32 {
                a = value[at as usize];
            }
            let mut b = fill;
            if at + 1u32 < w as u32 {
                b = value[(at + 1u32) as usize];
            }
            let mut word = a;
            if digit_bits != 0u32 {
                word = (a >> digit_bits) | (b << (32u32 - digit_bits));
            }
            value[j] = word;
        }
        let mut carry = u32::cast_from(up);
        #[unroll]
        for j in 0..w {
            let sum = value[j] + carry;
            carry = u32::cast_from(carry == 1u32 && sum == 0u32);
            value[j] = sum;
        }
        add_digit::<W>(res, res_base + limb * res_stride + words * i, words, digit);
    }
}

/// `Noise::Uniform { bits }`, one thread per coefficient: at position `r` of
/// its chunk, the `m = ceil(bits / 64)` 64-bit words from `r * m` of the
/// stream of its chunk, least significant first, cut to `bits` bits and read
/// as a signed integer, placed as `add_uniform` of the portable sampler
/// places it: the bits consumed digit by digit, sign-extended, balanced.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn uniform_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    base2k: u32,
    shift: u32,
    bits: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let chunk = i / CHUNK;
        let mut rng = rng_at(&key, chunk, 2u32 * (i % CHUNK) * bits.div_ceil(64u32));
        if bits <= base2k - shift {
            let mask = W::left(W::of(1u32), bits) - W::of(1u32);
            let sign_bit = W::left(W::of(1u32), bits - 1u32);
            let word = next_u64::<W>(&mut rng, &key, chunk) & mask;
            let signed = (word ^ sign_bit) - sign_bit;
            add_digit::<W>(
                res,
                res_base + (size - 1u32) * res_stride + words * i,
                words,
                W::left(signed, shift),
            );
        } else {
            let mask = W::left(W::of(1u32), base2k) - W::of(1u32);
            let half = W::left(W::of(1u32), base2k - 1u32);
            // The `available` bits read and not yet consumed, least significant first.
            let mut pending = W::of(0u32);
            let mut available = 0u32;
            let mut remaining = bits;
            let mut padding = shift;
            let mut sign = W::of(0u32);
            let mut carry = W::of(0u32);
            let mut limb = size;
            while limb > 0u32 {
                limb -= 1u32;
                let mut width = base2k - padding;
                if remaining < width {
                    width = remaining;
                }
                let mut word = pending;
                if available < width {
                    let fresh = next_u64::<W>(&mut rng, &key, chunk);
                    word |= W::left(fresh, available);
                    pending = W::right(fresh, width - available);
                    available += 64u32 - width;
                } else {
                    pending = W::right(pending, width);
                    available -= width;
                }
                word &= W::left(W::of(1u32), width) - W::of(1u32);
                remaining -= width;
                if width != 0u32 {
                    sign = W::right(word, width - 1u32);
                }
                let extension = W::left(W::of(0u32) - sign, width + padding);
                let raw = (W::left(word, padding) | extension) & mask;
                let balanced = raw + carry + half;
                let digit = (balanced & mask) - half;
                carry = W::right(balanced, base2k);
                padding = 0u32;
                add_digit::<W>(res, res_base + limb * res_stride + words * i, words, digit);
            }
        }
    }
}

/// Adds a centered binomial of parameter `eta` to coefficient `i` of a column: at position `r` of its chunk, the
/// `2 eta` bits from bit `2 eta r` of the stream of its chunk under `key`, the ones among the first `eta` minus the
/// ones among the next `eta`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn binomial<W: Word>(
    res: &mut [W],
    key: &Array<u32>,
    i: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    first: u32,
    base2k: u32,
    shift: u32,
    raw: u32,
    eta: u32,
) {
    let chunk = i / CHUNK;
    let offset = 2u32 * eta * (i % CHUNK);
    let mut rng = rng_at(key, chunk, 2u32 * (offset / 64u32));
    let start = offset % 64u32;
    let mut bits = W::right(next_u64::<W>(&mut rng, key, chunk), start);
    // The `2 eta <= 64` bits cross into the next word only when `start >= 1`, so no shift is by 64.
    if start + 2u32 * eta > 64u32 {
        bits |= W::left(next_u64::<W>(&mut rng, key, chunk), 64u32 - start);
    }
    let mask = W::left(W::of(1u32), eta) - W::of(1u32);
    let ones = W::low(bits & mask).count_ones();
    let others = W::low(W::right(bits, eta) & mask).count_ones();
    let signed = ones - others;
    let extension = 0u32 - (signed >> 31u32);
    if raw != 0u32 {
        let sample = W::join(signed, extension);
        add_digit::<W>(
            res,
            res_base + (size - 1u32) * res_stride + words * i,
            words,
            W::left(sample, shift),
        );
    } else {
        let mut value = Array::<u32>::new(4usize);
        value[0] = signed;
        value[1] = extension;
        value[2] = extension;
        value[3] = extension;
        add_wide_digits::<W>(
            res, &mut value, i, res_base, res_stride, words, first, size, base2k, shift, 4usize,
        );
    }
}

/// `Noise::CenteredBinomial { eta }`, one thread per coefficient: see [`binomial`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn binomial_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    first: u32,
    base2k: u32,
    shift: u32,
    raw: u32,
    eta: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        binomial::<W>(
            res, &key, i, res_base, res_stride, words, size, first, base2k, shift, raw, eta,
        );
    }
}

/// [`binomial_kernel`] of `cols` columns `res_step` words apart, column `c` under the key of rank `c` from word
/// `seeds_base` of `seeds`.
#[cfg(feature = "enable-bin-fhe")]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn binomials_kernel<W: Word>(
    res: &mut [W],
    seeds: &[W],
    n: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    first: u32,
    base2k: u32,
    shift: u32,
    raw: u32,
    eta: u32,
    seeds_base: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * cols {
        let col = pos / n;
        let key = stored_key::<W>(seeds, seeds_base + SEED_WORDS * col);
        let base = res_base + col * res_step;
        binomial::<W>(
            res,
            &key,
            pos - col * n,
            base,
            res_stride,
            words,
            size,
            first,
            base2k,
            shift,
            raw,
            eta,
        );
    }
}

/// A Gaussian of bound at most 64 by a scan of its cumulative table, one
/// thread per coefficient: `table` holds `entries` 128-bit thresholds as four
/// `u32` words each, most significant first. Coefficient `i`, at place `e` of
/// batch `b` of its chunk, compares `w64(129b + e) * 2^64 + w64(129b + 64 + e)`
/// of the stream of its chunk with every threshold, and is negative when bit
/// `e` of `w64(129b + 128)` is set.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn table_kernel<W: Word>(
    res: &mut [W],
    table: &[u32],
    n: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    first: u32,
    base2k: u32,
    shift: u32,
    entries: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let chunk = i / CHUNK;
        let r = i % CHUNK;
        let batch = 129u32 * (r / 64u32);
        let place = r % 64u32;
        let high = w64_at::<W>(&key, chunk, batch + place);
        let low = w64_at::<W>(&key, chunk, batch + 64u32 + place);
        let sign = W::right(w64_at::<W>(&key, chunk, batch + 128u32), place) & W::of(1u32);
        let u0 = W::high(high);
        let u1 = W::low(high);
        let u2 = W::high(low);
        let u3 = W::low(low);
        // Every threshold is scanned, whatever the draw.
        let mut magnitude = W::of(0u32);
        for e in 0..entries {
            let t0 = table[(4u32 * e) as usize];
            let t1 = table[(4u32 * e + 1u32) as usize];
            let t2 = table[(4u32 * e + 2u32) as usize];
            let t3 = table[(4u32 * e + 3u32) as usize];
            let mut ge = u3 >= t3;
            ge = (u2 > t2) || (u2 == t2 && ge);
            ge = (u1 > t1) || (u1 == t1 && ge);
            ge = (u0 > t0) || (u0 == t0 && ge);
            magnitude += W::of(u32::cast_from(ge));
        }
        let negate = W::of(0u32) - sign;
        let signed = (magnitude ^ negate) - negate;
        let extension = 0u32 - (W::high(signed) >> 31u32);
        let mut value = Array::<u32>::new(4usize);
        value[0] = W::low(signed);
        value[1] = W::high(signed);
        value[2] = extension;
        value[3] = extension;
        add_wide_digits::<W>(
            res, &mut value, i, res_base, res_stride, words, first, size, base2k, shift, 4usize,
        );
    }
}

/// A Gaussian of bound above 64, exactly, by the rejection sampler of
/// Canonne, Kamath and Steinke (2020), Algorithm 3, on `w`-limb integers, one
/// thread per chunk: the coefficients of the chunk in increasing order, each
/// draw reading on in the stream of the chunk. `consts` holds `t`, the bound,
/// the numerator and denominator of the variance and the denominator of the
/// acceptance test, `w` limbs each.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rejection_kernel<W: Word>(
    res: &mut [W],
    consts: &[u32],
    n: u32,
    res_base: u32,
    res_stride: u32,
    words: u32,
    size: u32,
    base2k: u32,
    shift: u32,
    // `floor(bound / t)`: a larger `v` gives `y > bound`.
    v_max: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
    #[comptime] w: usize,
) {
    let chunk = ABSOLUTE_POS as u32;
    if chunk < n.div_ceil(CHUNK) {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let mut rng = new_rng();
        let mut last = (chunk + 1u32) * CHUNK;
        if n < last {
            last = n;
        }
        let mut t = Array::<u32>::new(w);
        let mut bound = Array::<u32>::new(w);
        let mut variance_num = Array::<u32>::new(w);
        let mut variance_den = Array::<u32>::new(w);
        let mut acceptance_den = Array::<u32>::new(w);
        #[unroll]
        for j in 0..w {
            t[j] = consts[j];
            bound[j] = consts[w + j];
            variance_num[j] = consts[2 * w + j];
            variance_den[j] = consts[3 * w + j];
            acceptance_den[j] = consts[4 * w + j];
        }
        let mut u = Array::<u32>::new(w);
        let mut y = Array::<u32>::new(w);
        let mut a = Array::<u32>::new(w);
        let mut b = Array::<u32>::new(w);
        for i in chunk * CHUNK..last {
            let mut negative = false;
            let mut accepted = false;
            while !accepted {
                let mut drawn = false;
                while !drawn {
                    mw_below(&mut u, &t, &mut rng, &key, chunk, w);
                    drawn = bernoulli_exp_unit::<W>(&u, &t, &mut rng, &key, chunk, w);
                }
                let mut v = 0u32;
                while bernoulli_exp_one(&mut rng, &key, chunk) {
                    v += 1u32;
                }
                negative = (next_u32(&mut rng, &key, chunk) & 1u32) == 1u32;
                let mut ok = v <= v_max;
                if ok {
                    mw_mul_u32::<W>(&mut a, &t, v, w);
                    mw_add::<W>(&mut y, &u, &a, w);
                    ok = !(negative && mw_is(&y, 0u32, w)) && !mw_lt(&bound, &y, w);
                }
                if ok {
                    // (y t vd - vn)^2 against the acceptance denominator.
                    mw_mul::<W>(&mut a, &y, &t, w);
                    mw_mul::<W>(&mut b, &a, &variance_den, w);
                    if mw_lt(&b, &variance_num, w) {
                        mw_sub(&mut a, &variance_num, &b, w);
                    } else {
                        mw_sub(&mut a, &b, &variance_num, w);
                    }
                    mw_mul::<W>(&mut b, &a, &a, w);
                    // Bernoulli(exp(-b / den)): exp(-1) once per whole unit, then the remainder.
                    let mut whole = 0u32;
                    while !mw_lt(&b, &acceptance_den, w) {
                        mw_sub(&mut a, &b, &acceptance_den, w);
                        mw_copy(&mut b, &a, w);
                        whole += 1u32;
                    }
                    let mut unit = 0u32;
                    while ok && unit < whole {
                        ok = bernoulli_exp_one(&mut rng, &key, chunk);
                        unit += 1u32;
                    }
                    if ok {
                        ok = bernoulli_exp_unit::<W>(&b, &acceptance_den, &mut rng, &key, chunk, w);
                    }
                }
                accepted = ok;
            }
            if negative {
                let mut carry = 1u32;
                #[unroll]
                for j in 0..w {
                    let sum = !y[j] + carry;
                    carry = u32::cast_from(carry == 1u32 && sum == 0u32);
                    y[j] = sum;
                }
            }
            add_wide_digits::<W>(res, &mut y, i, res_base, res_stride, words, 0u32, size, base2k, shift, w);
        }
    }
}

/// `BinaryProb` or `TernaryProb`, one thread per coefficient. Coefficient `i`,
/// at position `r` of its chunk and place `e` of batch `b`, is nonzero when
/// `always` is set or the 64-bit word `r` (ternary: `65b + e`) of the stream of
/// its chunk is below `threshold`; a nonzero ternary one is `-1` when bit `e`
/// of the word `65b + 64` is set.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn probability_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    res_base: u32,
    threshold_low: u32,
    threshold_high: u32,
    always: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
    #[comptime] ternary: bool,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let chunk = i / CHUNK;
        let r = i % CHUNK;
        let threshold = W::join(threshold_low, threshold_high);
        let value = if ternary {
            let batch = r / 64u32;
            let place = r % 64u32;
            let draw = w64_at::<W>(&key, chunk, 65u32 * batch + place);
            let nonzero = W::of(u32::cast_from(always == 1u32 || draw < threshold));
            // Read whatever the draw, so that the words read do not depend on the secret.
            let sign = W::right(w64_at::<W>(&key, chunk, 65u32 * batch + 64u32), place) & W::of(1u32);
            (W::of(0u32) - nonzero) & ((W::of(0u32) - sign) | W::of(1u32))
        } else {
            let draw = w64_at::<W>(&key, chunk, r);
            W::of(u32::cast_from(always == 1u32 || draw < threshold))
        };
        res[(res_base + i) as usize] = value;
    }
}

/// Words of the temporary of a fixed-weight draw past its three arrays of
/// `words` words: the positions of a block's 64 steps, the mask of their
/// signs, the stream word the next draw starts at and the 8 key words.
const FIXED_WEIGHT_TAIL: u32 = 74;

/// The first step of block `own` of a fixed-weight draw: its steps are the
/// steps `j` from `n - weight` to `n - 1` whose word `j / 64` is `own`.
#[cube]
fn fixed_weight_start(n: u32, weight: u32, own: u32) -> u32 {
    max(n - weight, 64u32 * own)
}

/// The number of steps of block `own` of a fixed-weight draw.
#[cube]
fn fixed_weight_steps(n: u32, weight: u32, own: u32) -> u32 {
    min(n, 64u32 * own + 64u32) - fixed_weight_start(n, weight, own)
}

/// The bit of position `t` in the bitmap word `w`, zero when `t` lies in
/// another word, without a branch on `t`.
#[cube]
fn fixed_weight_bit<W: Word>(w: u32, t: u32) -> W {
    W::left(W::of(1u32), t % 64u32) & (W::of(0u32) - W::of(u32::cast_from(w == t / 64u32)))
}

/// The words below the own word of block `own` of a fixed-weight draw, one
/// thread per word: the thread applies the block's steps in order to its word
/// of the two bitmaps and writes, in its word of the third array, the steps
/// whose position it found taken. A block writes at or below its own word: a
/// step `j` takes a position `t <= j`, or `j` when `t` is taken.
#[cube(launch_unchecked)]
fn fixed_weight_scan_kernel<W: Word>(bits: &mut [W], n: u32, words: u32, weight: u32, own: u32, #[comptime] ternary: bool) {
    let w = ABSOLUTE_POS as u32;
    if w < own {
        let negative = bits[(3u32 * words + 64u32) as usize];
        let mut occupied = bits[w as usize];
        let mut minus = W::of(0u32);
        if ternary {
            minus = bits[(words + w) as usize];
        }
        // Bit `b`: the position step `b` drew lies in `w` and was taken.
        let mut taken = W::of(0u32);
        for b in 0..fixed_weight_steps(n, weight, own) {
            let t = W::low(bits[(3u32 * words + b) as usize]);
            let bit = fixed_weight_bit::<W>(w, t);
            taken |= W::left(W::right(occupied & bit, t % 64u32) & W::of(1u32), b);
            let placed = bit ^ (bit & occupied);
            occupied |= placed;
            minus |= placed & (W::of(0u32) - (W::right(negative, b) & W::of(1u32)));
        }
        bits[w as usize] = occupied;
        if ternary {
            bits[(words + w) as usize] = minus;
        }
        bits[(2u32 * words + w) as usize] = taken;
    }
}

/// The sequential part of a fixed-weight draw, exactly `weight` nonzero
/// coefficients at uniform positions by Floyd's algorithm, on one thread. Bit
/// `i` of the first bitmap of `words` 64-bit words is set when coefficient
/// `i` is nonzero, of the second when it is `-1`. With `init` the thread
/// zeroes the temporary, stores the key words `k0` to `k7` in its tail, where
/// the later launches read them, and draws the first block. Otherwise it finishes
/// block `own` after [`fixed_weight_scan_kernel`]: it gathers the steps whose
/// position was taken, applies the block to its own word, where a taken
/// position sends the value to `j`, and draws the next block. It draws a
/// block's positions and signs into the tail of the temporary, which it
/// zeroes after the last block. Its branches and its addresses depend only on
/// the steps and on the rejections of the draws.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fixed_weight_draw_kernel<W: Word>(
    bits: &mut [W],
    n: u32,
    words: u32,
    weight: u32,
    own: u32,
    init: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
    #[comptime] ternary: bool,
) {
    if ABSOLUTE_POS == 0 {
        let tail = 3u32 * words;
        let mut next = own + 1u32;
        if init == 1u32 {
            for w in 0..tail + FIXED_WEIGHT_TAIL {
                bits[w as usize] = W::of(0u32);
            }
            let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
            for i in 0..8u32 {
                bits[(tail + 66u32 + i) as usize] = W::of(key[i as usize]);
            }
            next = (n - weight) / 64u32;
        } else {
            let start = fixed_weight_start(n, weight, own);
            let negative = bits[(tail + 64u32) as usize];
            let mut taken = W::of(0u32);
            for w in 0..own {
                taken |= bits[(2u32 * words + w) as usize];
            }
            let mut occupied = bits[own as usize];
            let mut minus = W::of(0u32);
            if ternary {
                minus = bits[(words + own) as usize];
            }
            for b in 0..fixed_weight_steps(n, weight, own) {
                let t = W::low(bits[(tail + b) as usize]);
                let bit = fixed_weight_bit::<W>(own, t);
                taken |= W::left(W::right(occupied & bit, t % 64u32) & W::of(1u32), b);
                // A taken position sends the value to `j`, free: every earlier step wrote below `j`.
                let moved = (W::of(0u32) - (W::right(taken, b) & W::of(1u32))) & W::left(W::of(1u32), (start + b) % 64u32);
                let placed = (bit ^ (bit & occupied)) | moved;
                occupied |= placed;
                minus |= placed & (W::of(0u32) - (W::right(negative, b) & W::of(1u32)));
            }
            bits[own as usize] = occupied;
            if ternary {
                bits[(words + own) as usize] = minus;
            }
        }
        if next < words {
            let mut key = Array::<u32>::new(8usize);
            for i in 0..8u32 {
                key[i as usize] = W::low(bits[(tail + 66u32 + i) as usize]);
            }
            let mut rng = rng_at(&key, 0u32, W::low(bits[(tail + 65u32) as usize]));
            let start = fixed_weight_start(n, weight, next);
            let mut negative = W::of(0u32);
            for b in 0..fixed_weight_steps(n, weight, next) {
                bits[(tail + b) as usize] = W::of(below_u32(start + b + 1u32, &mut rng, &key, 0u32));
                if ternary {
                    negative |= W::left(W::of(next_u32(&mut rng, &key, 0u32) & 1u32), b);
                }
            }
            bits[(tail + 64u32) as usize] = negative;
            bits[(tail + 65u32) as usize] = W::of(rng[COUNTER] * 16u32 + rng[NEXT] - 16u32);
        } else {
            for w in 0..FIXED_WEIGHT_TAIL {
                bits[(tail + w) as usize] = W::of(0u32);
            }
        }
    }
}

/// Overwrites the one-limb column `res` from the bitmaps of a fixed-weight
/// draw, one thread per word `w`: each coefficient from `64 w` to `64 w + 63`
/// below `n` is `1`, `-1` or `0`, written without a branch on the bits. The
/// thread zeroes its word of the three arrays of the temporary.
#[cube(launch_unchecked)]
fn fixed_weight_write_kernel<W: Word>(res: &mut [W], bits: &mut [W], n: u32, res_base: u32, words: u32) {
    let w = ABSOLUTE_POS as u32;
    if w < words {
        let occupied = bits[w as usize];
        let negative = bits[(words + w) as usize];
        bits[w as usize] = W::of(0u32);
        bits[(words + w) as usize] = W::of(0u32);
        bits[(2u32 * words + w) as usize] = W::of(0u32);
        let start = 64u32 * w;
        for b in 0..min(n - start, 64u32) {
            let nonzero = W::of(0u32) - (W::right(occupied, b) & W::of(1u32));
            let sign = W::of(0u32) - (W::right(negative, b) & W::of(1u32));
            res[(res_base + start + b) as usize] = nonzero & (sign | W::of(1u32));
        }
    }
}

/// `BinaryBlock`, one thread per chunk: the blocks of `block` coefficients
/// whose first coefficient lies in the chunk, in increasing order, each draw
/// reading on in the stream of the chunk. A block that crosses into the next
/// chunk is written whole by the thread of its first coefficient.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    res_base: u32,
    block: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    let chunk = ABSOLUTE_POS as u32;
    if chunk < n.div_ceil(CHUNK) {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let mut rng = new_rng();
        let mut last = (chunk + 1u32) * CHUNK;
        if n < last {
            last = n;
        }
        for a in (chunk * CHUNK).div_ceil(block)..last.div_ceil(block) {
            let index = below_u32(block + 1u32, &mut rng, &key, chunk);
            for j in 0..block {
                res[(res_base + a * block + j) as usize] = W::of(u32::cast_from(j == index));
            }
        }
    }
}

/// The ChaCha8 blocks a mask of `draws` coefficients takes.
#[cube]
fn mask_blocks(draws: u32) -> u32 {
    // CubeCL's `div_ceil` adds before it divides, so it wraps for `draws` near `u32::MAX`.
    draws / 8u32 + u32::cast_from(!draws.is_multiple_of(8u32))
}

/// The coefficients of a mask from block `block` of keystream 0 under `key`: 64-bit word `q` of
/// block `b` is draw `t = 8b + q`, coefficient `t mod n` of limb `floor(t / n)`,
/// for `t < draws`, its low `base2k` bits balanced, the low `pad` bits cleared
/// on limb `live - 1`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn mask_block<W: Word>(
    res: &mut [W],
    key: &Array<u32>,
    block: u32,
    n: u32,
    res_base: u32,
    res_stride: u32,
    live: u32,
    draws: u32,
    base2k: u32,
    pad: u32,
) {
    let mut rng = rng_at_block(key, 0u32, block);
    let mask = W::left(W::of(1u32), base2k) - W::of(1u32);
    let half = W::left(W::of(1u32), base2k - 1u32);
    let left = draws - block * 8u32;
    for q in 0..8u32 {
        let draw = next_u64::<W>(&mut rng, key, 0u32);
        if q < left {
            let t = block * 8u32 + q;
            let limb = t / n;
            let i = t - limb * n;
            let mut value = (draw & mask) - half;
            if limb + 1u32 == live {
                value &= W::left(W::join(u32::MAX, u32::MAX), pad);
            }
            res[(res_base + limb * res_stride + i) as usize] = value;
        }
    }
}

/// The mask, one thread per block: see [`mask_block`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mask_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    res_base: u32,
    res_stride: u32,
    live: u32,
    draws: u32,
    base2k: u32,
    pad: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    let block = ABSOLUTE_POS as u32;
    if block < mask_blocks(draws) {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        mask_block::<W>(res, &key, block, n, res_base, res_stride, live, draws, base2k, pad);
    }
}

/// [`mask_kernel`] of `cols` columns `res_step` words apart, column `c` under the key of rank `c` from word
/// `seeds_base` of `seeds`.
#[cfg(feature = "enable-bin-fhe")]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn masks_kernel<W: Word>(
    res: &mut [W],
    seeds: &[W],
    n: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    live: u32,
    draws: u32,
    base2k: u32,
    pad: u32,
    seeds_base: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    let blocks = mask_blocks(draws);
    if pos < cols * blocks {
        let col = pos / blocks;
        let key = stored_key::<W>(seeds, seeds_base + SEED_WORDS * col);
        let base = res_base + col * res_step;
        mask_block::<W>(res, &key, pos - col * blocks, n, base, res_stride, live, draws, base2k, pad);
    }
}

/// The key words of a seed.
fn key(seed: &[u8; 32]) -> [u32; 8] {
    std::array::from_fn(|i| u32::from_le_bytes(seed[4 * i..4 * i + 4].try_into().expect("four bytes")))
}

/// Where noise lands: the first `size` limbs of a column, at radix `2^base2k`,
/// the sample shifted left by `shift` bits of precision padding.
pub(crate) struct Placement {
    pub(crate) size: usize,
    pub(crate) base2k: usize,
    pub(crate) shift: usize,
}

/// Adds uniform noise of `bits` bits to the first `place.size` limbs of `res`.
pub(crate) fn add_uniform<RT: GpuRuntime>(res: &Column, place: &Placement, bits: usize, seed: &[u8; 32]) {
    // The kernel addresses the stream of a chunk by its 32-bit words, in 32 bits.
    assert!(
        bits.div_ceil(64)
            .checked_mul(2 * STREAM_CHUNK)
            .is_some_and(|words| u32::try_from(words).is_ok()),
        "uniform noise beyond the 32-bit keystream word range"
    );
    let mut k = key(seed);
    let units = res.n;
    launch_words!(
        RT, W, Label::SampleUniform, units * place.size * 16 * res.words as usize, uniform_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [res.binding => W];
        [
            res.n as u32,
            res.base,
            res.stride,
            res.words,
            place.size as u32,
            place.base2k as u32,
            place.shift as u32,
            bits as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        []
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Adds a centered binomial of parameter `eta` to limbs `first..place.size` of `res`.
pub(crate) fn add_binomial<RT: GpuRuntime>(
    res: &Column,
    place: &Placement,
    first: usize,
    raw: bool,
    eta: usize,
    seed: &[u8; 32],
) {
    let mut k = key(seed);
    let units = res.n;
    launch_words!(
        RT, W, Label::SampleBinomial, units * ((place.size - first) * 16 * res.words as usize + 16), binomial_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [res.binding => W];
        [
            res.n as u32,
            res.base,
            res.stride,
            res.words,
            place.size as u32,
            first as u32,
            place.base2k as u32,
            place.shift as u32,
            u32::from(raw),
            eta as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        []
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Adds a Gaussian through its cumulative `table` (`entries` thresholds) to
/// limbs `first..place.size` of `res`.
pub(crate) fn add_table<RT: GpuRuntime>(
    res: &Column,
    place: &Placement,
    first: usize,
    table: &Binding,
    entries: usize,
    seed: &[u8; 32],
) {
    let mut k = key(seed);
    let units = res.n;
    launch_words!(
        RT, W, Label::SampleTable, units * ((place.size - first) * 16 * res.words as usize + entries * 16), table_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [res.binding => W, table => u32];
        [
            res.n as u32,
            res.base,
            res.stride,
            res.words,
            place.size as u32,
            first as u32,
            place.base2k as u32,
            place.shift as u32,
            entries as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        []
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Adds an exact Gaussian by rejection to the first `place.size` limbs of
/// `res`; `consts` holds its constants on `limbs` limbs each.
pub(crate) fn add_rejection<RT: GpuRuntime>(
    res: &Column,
    place: &Placement,
    consts: &Binding,
    limbs: usize,
    v_max: u32,
    seed: &[u8; 32],
) {
    let mut k = key(seed);
    launch_words!(
        RT, W, Label::SampleRejection, res.n * (place.size * 16 * res.words as usize + limbs * 20), rejection_kernel::<W>, (res.n.div_ceil(STREAM_CHUNK), RT::GROUP, RT::GROUP);
        [res.binding => W, consts => u32];
        [
            res.n as u32,
            res.base,
            res.stride,
            res.words,
            place.size as u32,
            place.base2k as u32,
            place.shift as u32,
            v_max,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        [limbs]
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Overwrites the one-limb `i64` column `res` with a secret nonzero with
/// probability `threshold / 2^64` per coefficient (`None`: always).
pub(crate) fn fill_probability<RT: GpuRuntime>(res: &Column, threshold: Option<u64>, ternary: bool, seed: &[u8; 32]) {
    let mut k = key(seed);
    let units = res.n;
    launch_words!(
        RT, W, Label::SampleSecret, units * 8, probability_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [res.binding => W];
        [
            res.n as u32,
            res.base,
            threshold.unwrap_or(0) as u32,
            (threshold.unwrap_or(0) >> 32) as u32,
            threshold.is_none() as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        [ternary]
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Bytes of the device temporary [`fill_fixed_weight`] takes at degree `n`:
/// the two bitmaps and the taken steps, of `ceil(n / 64)` 64-bit words each,
/// and the tail of a block's draws.
pub(crate) fn fixed_weight_bytes(n: usize) -> usize {
    (3 * n.div_ceil(64) + FIXED_WEIGHT_TAIL as usize) * size_of::<u64>()
}

/// Overwrites the one-limb column `res` with `weight` coefficients `1`
/// (ternary: `-1` or `1` with probability 1/2, independently) at uniform
/// positions and zeroes elsewhere. `bits`, a view from the start of its
/// allocation, holds [`fixed_weight_bytes`] bytes, uninitialized, and is left
/// zeroed. One launch zeroes the temporary and draws the first block; each
/// block, the steps `j` of one word `j / 64`, then takes a launch of one
/// thread per word below its own, when there is one, and a launch of one
/// thread, so no launch grows with the weight.
pub(crate) fn fill_fixed_weight<RT: GpuRuntime>(res: &Column, bits: &Binding, weight: usize, ternary: bool, seed: &[u8; 32]) {
    let (n, words) = (res.n, res.n.div_ceil(64));
    assert!(
        bits.base::<u64>() == 0 && bits.len >= fixed_weight_bytes(n),
        "the temporary of a fixed-weight secret takes 3 * ceil(n / 64) + 74 words"
    );
    let draw = |own: usize, init: bool, k: &[u32; 8]| {
        launch_words!(
            RT, W, Label::SampleSecret, 8 * (if init { 3 * words } else { own }) + 1024, fixed_weight_draw_kernel::<W>,
            (1, RT::GROUP, RT::GROUP);
            [bits => W];
            [
                n as u32,
                words as u32,
                weight as u32,
                own as u32,
                init as u32,
                k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
            ];
            [ternary]
        );
    };
    let mut k = key(seed);
    draw(0, true, &k);
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
    for own in (n - weight) / 64..words {
        if own > 0 {
            launch_words!(
                RT, W, Label::SampleSecret, own * 560, fixed_weight_scan_kernel::<W>, (own, RT::GROUP, RT::GROUP);
                [bits => W];
                [n as u32, words as u32, weight as u32, own as u32];
                [ternary]
            );
        }
        draw(own, false, &[0; 8]);
    }
    launch_words!(
        RT, W, Label::SampleSecret, words * 40 + n * 8, fixed_weight_write_kernel::<W>, (words, RT::GROUP, RT::GROUP);
        [res.binding => W, bits => W];
        [n as u32, res.base, words as u32];
        []
    );
}

/// Overwrites the one-limb column `res` with at most one `1` per block of `block` coefficients, for a `block` that
/// divides `res.n`: the kernel writes whole blocks.
pub(crate) fn fill_block<RT: GpuRuntime>(res: &Column, block: usize, seed: &[u8; 32]) {
    let mut k = key(seed);
    launch_words!(
        RT, W, Label::SampleSecret, res.n * 8, block_kernel::<W>, (res.n.div_ceil(STREAM_CHUNK), RT::GROUP, RT::GROUP);
        [res.binding => W];
        [
            res.n as u32,
            res.base,
            block as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        []
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Overwrites limbs `0..live` of the `i64` column `res`, `live <= res.size`,
/// with the mask at radix `2^base2k`: coefficient `i` of limb `j` is the
/// 64-bit word `j * n + i` of keystream 0 under `seed`, its low `base2k` bits
/// balanced, the low `pad` bits of limb `live - 1` cleared.
pub(crate) fn fill_mask<RT: GpuRuntime>(res: &Column, live: usize, base2k: usize, pad: usize, seed: &[u8; 32]) {
    let draws = live * res.n;
    let mut k = key(seed);
    launch_words!(
        RT, W, Label::SampleMask, draws * 8, mask_kernel::<W>, (draws.div_ceil(8), RT::GROUP, RT::GROUP);
        [res.binding => W];
        [
            res.n as u32,
            res.base,
            res.stride,
            live as u32,
            draws as u32,
            base2k as u32,
            pad as u32,
            k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7],
        ];
        []
    );
    wipe_bytes(bytemuck::bytes_of_mut(&mut k));
}

/// Bytes of a stored seed.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) const SEED_BYTES: usize = 32;

/// 64-bit words of a stored seed.
#[cfg(feature = "enable-bin-fhe")]
const SEED_WORDS: u32 = (SEED_BYTES / size_of::<u64>()) as u32;

/// Seeds in device storage, [`SEED_BYTES`] each, those of a launch side by side.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) struct StoredSeeds {
    pub(crate) binding: Binding,
    /// Rank of the first.
    pub(crate) first: usize,
    pub(crate) count: usize,
}

#[cfg(feature = "enable-bin-fhe")]
impl StoredSeeds {
    /// The word the first starts at, for a launch over `cols` columns.
    fn base(&self, cols: usize) -> u32 {
        assert!(self.count == cols, "one seed per column");
        let base = self.binding.base::<u64>() as usize + self.first * SEED_WORDS as usize;
        assert!(
            (self.first + self.count) * SEED_BYTES <= self.binding.len,
            "seed selection out of range"
        );
        u32::try_from(base + cols * SEED_WORDS as usize).expect("seeds beyond the 32-bit word range");
        base as u32
    }
}

/// [`fill_mask`] of every column of `res`, column `c` under seed `c`.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn fill_masks<RT: GpuRuntime>(res: &Columns, live: usize, base2k: usize, pad: usize, seeds: &StoredSeeds) {
    let Columns { first, count, step } = res;
    let draws = live * first.n;
    let base = seeds.base(*count);
    launch_words!(
        RT, W, Label::SampleMasks, count * draws * 8, masks_kernel::<W>, (count * draws.div_ceil(8), RT::GROUP, RT::GROUP);
        [
            first.binding => W,
            seeds.binding => W,
        ];
        [
            first.n as u32,
            *count as u32,
            first.base,
            *step,
            first.stride,
            live as u32,
            draws as u32,
            base2k as u32,
            pad as u32,
            base,
        ];
        []
    );
}

/// [`add_binomial`] to every column of `res`, column `c` under seed `c`.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn add_binomials<RT: GpuRuntime>(
    res: &Columns,
    place: &Placement,
    first_limb: usize,
    raw: bool,
    eta: usize,
    seeds: &StoredSeeds,
) {
    let Columns { first, count, step } = res;
    let units = count * first.n;
    let base = seeds.base(*count);
    launch_words!(
        RT, W, Label::SampleBinomials, units * ((place.size - first_limb) * 16 * first.words as usize + 16), binomials_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            first.binding => W,
            seeds.binding => W,
        ];
        [
            first.n as u32,
            *count as u32,
            first.base,
            *step,
            first.stride,
            first.words,
            place.size as u32,
            first_limb as u32,
            place.base2k as u32,
            place.shift as u32,
            u32::from(raw),
            eta as u32,
            base,
        ];
        []
    );
}

/// The `words` words of keystream `stream` under `seed` from its word
/// `start`, for the test that the generator is ChaCha8 and starts at any word.
#[cfg(all(
    test,
    not(target_family = "wasm"),
    any(
        feature = "enable-cuda",
        feature = "enable-hip",
        feature = "enable-metal",
        feature = "enable-vulkan",
        feature = "enable-wgpu"
    )
))]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn keystream_kernel(
    out: &mut [u32],
    words: u32,
    stream: u32,
    start: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    k4: u32,
    k5: u32,
    k6: u32,
    k7: u32,
) {
    if ABSOLUTE_POS == 0 {
        let key = new_key(k0, k1, k2, k3, k4, k5, k6, k7);
        let mut rng = rng_at(&key, stream, start);
        for j in 0..words {
            out[j as usize] = next_u32(&mut rng, &key, stream);
        }
    }
}

#[cfg(all(
    test,
    not(target_family = "wasm"),
    any(
        feature = "enable-cuda",
        feature = "enable-hip",
        feature = "enable-metal",
        feature = "enable-vulkan",
        feature = "enable-wgpu"
    )
))]
pub(crate) fn keystream<RT: GpuRuntime>(seed: &[u8; 32], stream: u32, start: u32, words: usize) -> Vec<u32> {
    let out = crate::runtime::GpuBuf::<RT>::zeroed(words * 4);
    let binding = out.view().binding().expect("buffer holds storage");
    let k = key(seed);
    crate::runtime::launch!(
        RT, Label::SampleSecret, words * 4, keystream_kernel, (1, RT::GROUP, RT::GROUP);
        [binding => u32];
        [words as u32, stream, start, k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]];
        []
    );
    bytemuck::cast_slice(&out.to_host()[..words * 4]).to_vec()
}
