//! Host kernels for the secret distributions of [`poulpy_hal::sampling`].
//!
//! [`scalar_znx_fill_distribution_portable`] draws every sampleable variant of
//! [`Distribution`] by the secret laws of [`poulpy_hal::api`], on the CPU backend's own buffer,
//! which is host memory. A backend whose buffers are not host memory implements
//! [`HalSamplingImpl`](poulpy_hal::oep::HalSamplingImpl) some other way.

use poulpy_hal::{
    layouts::{HostDataMut, Ring, ScalarZnx, ZnxViewMut, ZnxWord},
    prng::{PRNG, STREAM_CHUNK},
    sampling::Distribution,
    source::PrivateSeed,
};

/// `(p == 1, floor(p * 2^64))`: a 64-bit word passes when the flag is set or the word is below the threshold.
fn threshold(prob: f64) -> (bool, u64) {
    (prob == 1.0, (prob * 18446744073709551616.0) as u64)
}

/// A uniform integer below `limit >= 1`: 32-bit words, least significant first, cut to the bit length of
/// `limit - 1`, drawn again until below `limit`.
fn below<P: PRNG>(limit: u64, source: &mut P) -> u64 {
    if limit == 1 {
        return 0;
    }
    let bits = u64::BITS - (limit - 1).leading_zeros();
    let mask = u64::MAX >> (u64::BITS - bits);
    loop {
        let mut value = source.next_u32() as u64;
        if bits > 32 {
            value |= (source.next_u32() as u64) << 32;
        }
        value &= mask;
        if value < limit {
            return value;
        }
    }
}

fn fill_binary_prob<P: PRNG, W: ZnxWord>(column: &mut [W], prob: f64, seed: &PrivateSeed) {
    let (always, tau) = threshold(prob);
    for (c, chunk) in column.chunks_mut(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        for x in chunk.iter_mut() {
            *x = W::from_i64((always | (source.next_u64() < tau)) as i64);
        }
    }
}

fn fill_ternary_prob<P: PRNG, W: ZnxWord>(column: &mut [W], prob: f64, seed: &PrivateSeed) {
    let (always, tau) = threshold(prob);
    let mut words = [0u64; 64];
    for (c, chunk) in column.chunks_mut(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        for batch in chunk.chunks_mut(64) {
            for word in words.iter_mut() {
                *word = source.next_u64();
            }
            let signs = source.next_u64();
            for (e, x) in batch.iter_mut().enumerate() {
                let nonzero = (always | (words[e] < tau)) as i64;
                *x = W::from_i64(nonzero * (1 - 2 * ((signs >> e) & 1) as i64));
            }
        }
    }
}

/// Floyd's algorithm: `hw` distinct positions, each uniform given the earlier ones. Step `j` draws `r <= j` and takes
/// `r`, or `j` when `r` is taken. A step scans the whole column, testing and writing every position through a mask,
/// so that neither the branches nor the memory accesses depend on the positions drawn.
fn fill_fixed_weight<P: PRNG, W: ZnxWord>(column: &mut [W], hw: usize, ternary: bool, seed: &PrivateSeed) {
    let n = column.len();
    column.fill(W::zero());
    let mut source = P::stream(seed, 0);
    for j in n - hw..n {
        let r = below(j as u64 + 1, &mut source) as usize;
        // The binary law reads no sign word.
        let value = if ternary { 1 - 2 * (source.next_u32() & 1) as i64 } else { 1 };
        let mut taken = 0i64;
        for (i, x) in column.iter_mut().enumerate() {
            let at_r = (i == r) as i64;
            let free = (*x == W::zero()) as i64;
            taken |= at_r & (1 - free);
            *x = *x + W::from_i64(at_r * free * value);
        }
        // Position `j` is free: every earlier step wrote below `j`.
        column[j] = column[j] + W::from_i64(taken * value);
    }
}

/// Each block is written through a mask over its positions, so that the memory accesses do not depend on the position
/// drawn.
fn fill_binary_block<P: PRNG, W: ZnxWord>(column: &mut [W], block_size: usize, seed: &PrivateSeed) {
    // A block reads the stream of the chunk holding its first coefficient, so a stream opens at the first block that
    // starts in its chunk, and block 0 starts in chunk 0.
    let mut chunk = 0;
    let mut source = P::stream(seed, 0);
    for (a, block) in column.chunks_mut(block_size).enumerate() {
        let block_chunk = a * block_size / STREAM_CHUNK;
        if block_chunk != chunk {
            chunk = block_chunk;
            source = P::stream(seed, chunk as u64);
        }
        let idx = below(block_size as u64 + 1, &mut source) as usize;
        for (i, x) in block.iter_mut().enumerate() {
            *x = W::from_i64((i == idx) as i64);
        }
    }
}

/// Overwrites column `res_col` of `res` with the draw of `dist` under `seed`, by the secret laws of
/// [`poulpy_hal::api`].
///
/// # Panics
///
/// Refuses through [`Distribution::check_fill`] before any write.
pub fn scalar_znx_fill_distribution_portable<P: PRNG, D: HostDataMut, W: ZnxWord, Rg: Ring>(
    res: &mut ScalarZnx<D, W, Rg>,
    res_col: usize,
    dist: Distribution,
    seed: &PrivateSeed,
) {
    dist.check_fill(1, res, res_col);
    let column = res.at_mut(res_col, 0);
    match dist {
        Distribution::TernaryFixed(hw) => fill_fixed_weight::<P, W>(column, hw, true, seed),
        Distribution::BinaryFixed(hw) => fill_fixed_weight::<P, W>(column, hw, false, seed),
        Distribution::TernaryProb(prob) => fill_ternary_prob::<P, W>(column, prob, seed),
        Distribution::BinaryProb(prob) => fill_binary_prob::<P, W>(column, prob, seed),
        Distribution::BinaryBlock(block_size) => fill_binary_block::<P, W>(column, block_size, seed),
        Distribution::ZERO => column.fill(W::zero()),
        Distribution::NONE | Distribution::ENCAPSULATED(_) => unreachable!(),
    }
}
