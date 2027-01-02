//! Normalization: `res = canon(a * 2^offset, res_base2k, res_k, res.size())`.
//!
//! The source limbs are `i64` or `i128`, or the output of an inverse transform:
//! four residues per coefficient, reconstructed in registers and summed with
//! an optional `i64` addend. Each thread owns one coefficient, or, reading
//! residues over the conjugate-invariant ring, a coefficient and its
//! reflection, whose basis change shares its products, and follows for each
//! the exact definition: the limbs of `a` are read from the least significant one
//! as a stream of bits (carrying across unnormalized limbs), the bits below
//! the output precision are dropped with one rounding bit and a sticky bit,
//! rounding ties to even, and the output digits are emitted from the least
//! significant one, each centered by the carry of the previous. A launch can
//! serve every column of a vector.
//!
//! A normalization that hands over the carry of its rounding follows the same
//! stream: the bits below the precision are read as the
//! limbs of the remainder, at the radix of the source and centered as they
//! come, and the digits past the output are those of the quotient. One that
//! hands over the sum it rounds, read from residues, writes each limb of it
//! as the stream reconstructs it, and the limbs the stream does not reach
//! after it. Long streams continue in bounded launches, saving only the
//! live registers to a device temporary between launches.

use cubecl::prelude::*;
use poulpy_hal::{layouts::rounding_remainder_size, wipe_bytes};

use super::{Column, Columns, products::const_term};
use crate::{
    module::GpuHandle,
    ntt4x30::{Consts, DftColumn, RingTables, crt_at, crt_pair_at},
    runtime::{Binding, Cell, GpuRuntime, Label, Word, launch_words, read_at, write_at},
};

/// A degree-one column leaves a single thread reading the entire source. Limit its serial
/// work to a few MiB of wide limbs per launch to stay below device watchdog times.
const LIMBS_PER_LAUNCH: u64 = 1 << 17;

/// Four stream positions and eight words per coefficient, including its possible reflection.
const STATE_WORDS: usize = 4 + 2 * 8;

/// `(lo, hi) >> a_base2k` for the 128-bit two's complement value `(lo, hi)`,
/// with `ab = a_base2k` and `ab_up = 64 - a_base2k`.
#[cube]
pub(crate) fn shift_right<W: Word>(lo: W, hi: W, ab: u32, ab_up: u32) -> (W, W) {
    let sign = W::of(0u32) - W::right(hi, 63u32);
    (W::right(lo, ab) | W::left(hi, ab_up), W::right(hi, ab) | W::left(sign, ab_up))
}

/// `(lo, hi) + y` for the `i64` `y`.
#[cube]
pub(crate) fn add_word<W: Word>(lo: W, hi: W, y: W) -> (W, W) {
    let sum = lo + y;
    let mut high = hi + (W::of(0u32) - W::right(y, 63u32));
    if sum < lo {
        high += W::of(1u32);
    }
    (sum, high)
}

/// The carry and the pending bits of a stream once limb `x` joins it:
/// `low = (x mod 2^a_base2k) + (carry mod 2^a_base2k)`, the carry becoming
/// `(x >> a_base2k) + shifted + (low >> a_base2k)`, `shifted = carry >> a_base2k`,
/// and the pending bits `low mod 2^a_base2k`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn absorb<W: Word>(x_lo: W, x_hi: W, carry_lo: W, shifted_lo: W, shifted_hi: W, ab: u32, ab_up: u32, mask: W) -> (W, W, W) {
    let low = (x_lo & mask) + (carry_lo & mask);
    let (xs_lo, xs_hi) = shift_right::<W>(x_lo, x_hi, ab, ab_up);
    let sum_lo = xs_lo + shifted_lo;
    let mut sum_hi = xs_hi + shifted_hi;
    if sum_lo < xs_lo {
        sum_hi += W::of(1u32);
    }
    let next_lo = sum_lo + W::right(low, ab);
    let mut next_hi = sum_hi;
    if next_lo < sum_lo {
        next_hi += W::of(1u32);
    }
    (next_lo, next_hi, low & mask)
}

/// Whether the 128-bit two's complement value `(lo, hi)` is 0 or -1.
#[cube]
fn sign_only<W: Word>(lo: W, hi: W) -> bool {
    let ones = W::join(u32::MAX, u32::MAX);
    (lo == W::of(0u32) && hi == W::of(0u32)) || (lo == ones && hi == ones)
}

/// The digit of field `field >= 2` and the carry into the next: its bits
/// `result` above `zeroes` zero bits plus `rounding`, the carry of the previous
/// field or, into the first digit, the rounding bit, rounding ties to even.
#[cube]
fn emit<W: Word>(result: W, rounding: W, sticky: W, field: u32, width: u32, zeroes: u32, precision_padding: u32) -> (W, W) {
    let mut value = W::left(result, zeroes);
    if field == 2u32 {
        // Ties to even: up past a half, and at a half onto an odd digit.
        let odd = value & W::of(1u32);
        let mut up = W::of(0u32);
        if sticky != W::of(0u32) || odd != W::of(0u32) {
            up = rounding;
        }
        value += up;
    } else {
        value += rounding;
    }
    // `1 << (w - 1)`, whose plain form overflows when the compiler folds it at a transient zero width.
    let carry = W::right(value + W::right(W::left(W::of(1u32), width), 1u32), width);
    let mut digit = value - W::left(carry, width);
    if field == 2u32 && precision_padding != 0u32 {
        digit = W::left(digit, precision_padding);
    }
    (digit, carry)
}

/// Whether the rounding of the first digit goes up: `rounding`, the rounding bit, past a half, and at a half
/// onto an odd digit, whose bits are `result` above `zeroes` zero bits.
#[cube]
fn round_up<W: Word>(result: W, rounding: W, sticky: W, zeroes: u32) -> W {
    let odd = W::left(result, zeroes) & W::of(1u32);
    let mut up = W::of(0u32);
    if sticky != W::of(0u32) || odd != W::of(0u32) {
        up = rounding;
    }
    up
}

/// The limb of a remainder of bits `value`, at most `2^ab`, centered, and the carry into the next, with
/// `half = 2^(ab - 1)`.
#[cube]
pub(crate) fn center<W: Word>(value: W, ab: u32, half: W) -> (W, W) {
    let carry = W::right(value + half, ab);
    (value - W::left(carry, ab), carry)
}

/// The first word and the stride of the residues of column `col`, which a tensor product holds among its diagonal columns
/// or the others.
#[cube]
#[allow(clippy::too_many_arguments)]
fn residue_column(
    col: u32,
    base: u32,
    step: u32,
    stride: u32,
    diagonals: u32,
    cross_base: u32,
    cross_step: u32,
    cross_stride: u32,
    #[comptime] tensor: bool,
) -> (u32, u32) {
    let mut first = base + col * step;
    let mut next = stride;
    if comptime!(tensor) {
        let before = (diagonals & ((1u32 << col) - 1u32)).count_ones();
        first = base + before * step;
        if (diagonals >> col) & 1u32 == 0u32 {
            first = cross_base + (col - before) * cross_step;
            next = cross_stride;
        }
    }
    (first, next)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
#[allow(
    clippy::collapsible_if,
    reason = "CubeCL removes the state reads at compile time before testing the launch index"
)]
fn normalize_kernel<W: Word, D: Cell>(
    res: &mut [W],
    // The source limbs, or the addend of a source held in `dft`.
    a: &[W],
    dft: &[D],
    basis: &[D],
    // The operands of a source that is a sum of constant products.
    ta0: &[W],
    ta1: &[W],
    ta2: &[W],
    ta3: &[W],
    tb0: &[W],
    tb1: &[W],
    tb2: &[W],
    tb3: &[W],
    // What a launch hands over beside its output: the limbs of the quotient and of the remainder of its
    // rounding, or, in `quotient`, the wide words of the sum it rounds.
    quotient: &mut [W],
    remainder: &mut [W],
    state: &mut [W],
    pass: u32,
    passes: u32,
    field_start: u32,
    field_end: u32,
    tail_start: u32,
    tail_size: u32,
    n: u32,
    // `n`, or `n / 2 + 1` reading residues over the conjugate-invariant ring.
    units: u32,
    // The columns the launch serves, and the words from each to the next in `res`, `a`, or the `a` of every product,
    // and `dft`.
    cols: u32,
    res_step: u32,
    a_step: u32,
    dft_step: u32,
    // The columns of a tensor product: those of `diagonals` follow each other at `dft_base`, the others here.
    diagonals: u32,
    cross_base: u32,
    cross_step: u32,
    cross_stride: u32,
    // The columns that read `a`: the first ones, or those from `a_from` of a grid. The others of a source of limbs are
    // zero.
    a_cols: u32,
    a_from: u32,
    // The destinations of a grid: `run` of them `res_step` words apart, `rows` such runs `row_step` apart, and the next
    // ones `block_step` apart.
    run: u32,
    rows: u32,
    row_step: u32,
    block_step: u32,
    // The words from the residues of a run of a grid to those of the next one.
    dft_row_step: u32,
    // The first columns, whose addend a mapped source takes before it is mapped too.
    bodies: u32,
    // The power `X` is mapped to once the digits are formed, or the inverse of the one the source is mapped by.
    automorphism: u32,
    res_base: u32,
    res_stride: u32,
    res_size: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    // 64-bit words per source coefficient: 1 for `i64`, 2 for `i128`.
    a_words: u32,
    a_base2k: u32,
    res_base2k: u32,
    // Limbs that carry precision, and the unused low bits of the last of them.
    active_size: u32,
    precision_padding: u32,
    // Bits of `a` below the output precision, and zero bits to insert
    // below `a`: one of the two is zero.
    drop: u32,
    insert_low: u32,
    insert_high: u32,
    dft_base: u32,
    dft_stride: u32,
    dft_size: u32,
    // Per product: `a` base in the first column, stride and size, `b` base, stride and size, offset, rotation.
    t0_a_base: u32,
    t0_a_stride: u32,
    t0_a_size: u32,
    t0_b_base: u32,
    t0_b_stride: u32,
    t0_b_size: u32,
    t0_offset: u32,
    t0_rotation: u32,
    t1_a_base: u32,
    t1_a_stride: u32,
    t1_a_size: u32,
    t1_b_base: u32,
    t1_b_stride: u32,
    t1_b_size: u32,
    t1_offset: u32,
    t1_rotation: u32,
    t2_a_base: u32,
    t2_a_stride: u32,
    t2_a_size: u32,
    t2_b_base: u32,
    t2_b_stride: u32,
    t2_b_size: u32,
    t2_offset: u32,
    t2_rotation: u32,
    t3_a_base: u32,
    t3_a_stride: u32,
    t3_a_size: u32,
    t3_b_base: u32,
    t3_b_stride: u32,
    t3_b_size: u32,
    t3_offset: u32,
    t3_rotation: u32,
    // The first limb of the source a carry is of: the limbs before it weigh an integer.
    a_first: u32,
    q_base: u32,
    q_stride: u32,
    q_size: u32,
    // The words from each column to the next of the quotient, or of the sum.
    q_step: u32,
    r_base: u32,
    r_stride: u32,
    r_size: u32,
    // The same of the remainder.
    r_step: u32,
    // The limbs of the remainder below its first, least significant first.
    rem_stream: u32,
    // Whether the remainder has a limb, the bits its first limb takes below the precision, and the zero bits
    // below the source in its last limb.
    rem_top: u32,
    rem_top_bits: u32,
    rem_pad: u32,
    #[comptime] c: Consts,
    #[comptime] origin: Origin,
    #[comptime] invariant: bool,
    // The source limbs are sums of this many constant products, `a_size` of them.
    #[comptime] products: u32,
    // The degree of their constants: 1, or 2.
    #[comptime] b_n: u32,
    // Some product is rotated.
    #[comptime] rotated: bool,
    #[comptime] mapping: Mapping,
    // The destinations are those of a grid.
    #[comptime] grid: bool,
    // The launch hands over the carry of its rounding.
    #[comptime] carry: bool,
    // The launch hands over the sum it rounds, which it reads from residues.
    #[comptime] sum: bool,
    // Whether the digits replace the limbs of the destination, or join them.
    #[comptime] store: Store,
    #[comptime] split: bool,
) {
    let residues = comptime!(origin != Origin::Limbs);
    let permuted = comptime!(mapping == Mapping::Output);
    let mapped = comptime!(mapping == Mapping::Source);
    // A unit then also streams the reflection `j = n - i` (the `_j` values) in lockstep with `i`.
    let pair = comptime!(residues && invariant);
    let unit = ABSOLUTE_POS as u32;
    if unit < units * cols {
        let col = unit / units;
        let i = unit - col * units;
        let j = (n - i) & (n - 1u32);
        let mut res_base = res_base;
        let mut a_col = col;
        if comptime!(grid) {
            let runs = col / run;
            let block = runs / rows;
            res_base += (col - runs * run) * res_step + (runs - block * rows) * row_step + block * block_step;
            // Columns below `a_from` wrap past `a_cols`.
            a_col = col - a_from;
        } else {
            res_base += col * res_step;
        }
        let a_base = a_base + a_col * a_step;
        let mut q_base = q_base;
        let mut r_base = r_base;
        if comptime!(carry || sum) {
            q_base += col * q_step;
            r_base += col * r_step;
        }
        let mut dft_col = col;
        let mut dft_base = dft_base;
        if comptime!(grid) {
            let runs = col / run;
            dft_col = col - runs * run;
            dft_base += runs * dft_row_step;
        }
        let (dft_base, dft_stride) = residue_column(
            dft_col,
            dft_base,
            dft_step,
            dft_stride,
            diagonals,
            cross_base,
            cross_step,
            cross_stride,
            comptime!(origin == Origin::Tensor),
        );
        // Where the digits of coefficient `i` go, negated when `i * automorphism` wraps past `n`.
        let mut to = i;
        let mut negate = false;
        if comptime!(permuted) {
            let power = (i * automorphism) & (2u32 * n - 1u32);
            to = power & (n - 1u32);
            negate = power >= n;
        }
        // Where the coefficient of the source mapped onto `i` is read, negated when `i * automorphism` wraps past `n`.
        let mut from = i;
        let mut opposite = false;
        if comptime!(mapped) {
            let power = (i * automorphism) & (2u32 * n - 1u32);
            from = power & (n - 1u32);
            opposite = power >= n;
        }
        // Every value is two's complement in unsigned registers, with the
        // arithmetic shifts and sign extensions written out: the runtimes do
        // not agree on signed 64-bit shifts.
        let ab = a_base2k;
        let ab_up = 64u32 - ab;
        let mask = W::left(W::of(1u32), ab) - W::of(1u32);
        let ones = W::join(u32::MAX, u32::MAX);

        // Bit stream over the limbs of `a`, least significant first. The
        // carry between limbs is a 128-bit two's complement value.
        let mut left = a_size;
        if residues {
            left = dft_size;
        } else if comptime!(products == 0) {
            if a_col >= a_cols {
                left = 0u32;
            }
        }
        // The limb the stream stops at: a carry is of the limbs that weigh less than one.
        let mut stop = 0u32;
        if comptime!(carry) {
            stop = a_first;
        }
        let mut carry_lo = W::of(0u32);
        let mut carry_hi = W::of(0u32);
        let mut pending = W::of(0u32);
        let mut carry_lo_j = W::of(0u32);
        let mut carry_hi_j = W::of(0u32);
        let mut pending_j = W::of(0u32);
        let mut available = 0u32;

        let mut rounding = W::of(0u32);
        let mut rounding_j = W::of(0u32);
        // Any one among the bits below the rounding bit.
        let mut sticky = W::of(0u32);
        let mut sticky_j = W::of(0u32);
        let mut padding = W::join(insert_low, insert_high);

        // Field 0 discards `drop - 1` bits, field 1 reads the rounding bit, and
        // each later field reads one output digit, least significant first.
        //
        // A launch that hands over a carry reads the bits below the precision as
        // the limbs of the remainder instead, one field each from the least
        // significant, the first limb last, and the digits of the quotient after
        // those of the output.
        let mut lead = 2u32;
        if comptime!(carry) {
            lead = rem_stream + rem_top;
        }
        // `2^(a_base2k - 1)`, which centers a limb of the remainder.
        let half = W::right(W::left(W::of(1u32), ab), 1u32);
        let mut rem_zeroes = rem_pad;
        // The bits of the limb of the remainder under the one in hand, the carry into the one in hand, and its
        // first limb before the rounding is taken off it.
        let mut below = W::of(0u32);
        let mut below_j = W::of(0u32);
        let mut rem_carry = W::of(0u32);
        let mut rem_carry_j = W::of(0u32);
        let mut top = W::of(0u32);
        let mut top_j = W::of(0u32);
        let at = unit as usize * STATE_WORDS;
        if comptime!(split) {
            if pass != 0u32 {
                left = W::low(state[at]);
                available = W::low(state[at + 1]);
                padding = state[at + 2];
                rem_zeroes = W::low(state[at + 3]);
                carry_lo = state[at + 4];
                carry_hi = state[at + 5];
                pending = state[at + 6];
                rounding = state[at + 7];
                sticky = state[at + 8];
                below = state[at + 9];
                rem_carry = state[at + 10];
                top = state[at + 11];
                if pair {
                    carry_lo_j = state[at + 12];
                    carry_hi_j = state[at + 13];
                    pending_j = state[at + 14];
                    rounding_j = state[at + 15];
                    sticky_j = state[at + 16];
                    below_j = state[at + 17];
                    rem_carry_j = state[at + 18];
                    top_j = state[at + 19];
                }
            }
        }
        for field in field_start..field_end {
            let mut count = 0u32;
            let mut width = 0u32;
            let mut zeroes = 0u32;
            // The place of the field in the plain walk: 0 and 1 before the digits, 2 for the first digit.
            let mut place = field;
            let mut discard = field == 0u32;
            // The field reads a limb of the remainder.
            let mut limb_below = false;
            if comptime!(carry) {
                discard = false;
                limb_below = field < lead;
                if limb_below {
                    width = a_base2k;
                    if field >= rem_stream {
                        width = rem_top_bits;
                    }
                    zeroes = min(rem_zeroes, width);
                    rem_zeroes -= zeroes;
                    count = width - zeroes;
                } else {
                    place = field - lead + 2u32;
                }
            }
            if !limb_below {
                if place == 0u32 {
                    if drop > 1u32 {
                        count = drop - 1u32;
                    }
                } else if place == 1u32 {
                    if drop > 0u32 {
                        count = 1u32;
                    }
                } else {
                    width = res_base2k;
                    if place == 2u32 && precision_padding != 0u32 {
                        width = res_base2k - precision_padding;
                    }
                    if padding != W::of(0u32) {
                        zeroes = width;
                        if W::high(padding) == 0u32 {
                            zeroes = min(W::low(padding), width);
                        }
                        padding -= W::of(zeroes);
                    }
                    count = width - zeroes;
                }
            }

            let mut result = W::of(0u32);
            let mut result_j = W::of(0u32);
            let mut written = 0u32;
            while count != 0u32 {
                if available == 0u32 {
                    // `carry >> a_base2k`, shared by both refills.
                    let shifted = shift_right::<W>(carry_lo, carry_hi, ab, ab_up);
                    let shifted_j = shift_right::<W>(carry_lo_j, carry_hi_j, ab, ab_up);
                    if left != stop {
                        left -= 1u32;
                        let mut x_lo = W::of(0u32);
                        let mut x_hi = W::of(0u32);
                        let mut y_lo = W::of(0u32);
                        let mut y_hi = W::of(0u32);
                        if comptime!(products > 0) {
                            #[unroll]
                            for term in 0..products {
                                let mut p_lo = W::of(0u32);
                                let mut p_hi = W::of(0u32);
                                if comptime!(term == 0) {
                                    let product = const_term::<W>(
                                        ta0,
                                        tb0,
                                        i,
                                        n,
                                        left + t0_offset,
                                        t0_a_base + col * a_step,
                                        t0_a_stride,
                                        t0_a_size,
                                        t0_b_base,
                                        t0_b_stride,
                                        t0_b_size,
                                        t0_rotation,
                                        b_n,
                                        rotated,
                                    );
                                    p_lo = product.0;
                                    p_hi = product.1;
                                } else if comptime!(term == 1) {
                                    let product = const_term::<W>(
                                        ta1,
                                        tb1,
                                        i,
                                        n,
                                        left + t1_offset,
                                        t1_a_base + col * a_step,
                                        t1_a_stride,
                                        t1_a_size,
                                        t1_b_base,
                                        t1_b_stride,
                                        t1_b_size,
                                        t1_rotation,
                                        b_n,
                                        rotated,
                                    );
                                    p_lo = product.0;
                                    p_hi = product.1;
                                } else if comptime!(term == 2) {
                                    let product = const_term::<W>(
                                        ta2,
                                        tb2,
                                        i,
                                        n,
                                        left + t2_offset,
                                        t2_a_base + col * a_step,
                                        t2_a_stride,
                                        t2_a_size,
                                        t2_b_base,
                                        t2_b_stride,
                                        t2_b_size,
                                        t2_rotation,
                                        b_n,
                                        rotated,
                                    );
                                    p_lo = product.0;
                                    p_hi = product.1;
                                } else {
                                    let product = const_term::<W>(
                                        ta3,
                                        tb3,
                                        i,
                                        n,
                                        left + t3_offset,
                                        t3_a_base + col * a_step,
                                        t3_a_stride,
                                        t3_a_size,
                                        t3_b_base,
                                        t3_b_stride,
                                        t3_b_size,
                                        t3_rotation,
                                        b_n,
                                        rotated,
                                    );
                                    p_lo = product.0;
                                    p_hi = product.1;
                                }
                                let sum = x_lo + p_lo;
                                x_hi += p_hi;
                                if sum < x_lo {
                                    x_hi += W::of(1u32);
                                }
                                x_lo = sum;
                            }
                        } else if residues {
                            let block = dft_base + left * dft_stride;
                            if pair {
                                let (value, value_j) = crt_pair_at::<W, D>(dft, basis, block, i, n, c);
                                x_lo = value.0;
                                x_hi = value.1;
                                y_lo = value_j.0;
                                y_hi = value_j.1;
                            } else {
                                let value = crt_at::<W, D>(dft, block, from, n, c);
                                x_lo = value.0;
                                x_hi = value.1;
                            }
                            if comptime!(mapped) {
                                if left < a_size && col < bodies {
                                    let sum = add_word::<W>(x_lo, x_hi, a[(a_base + left * a_stride + from) as usize]);
                                    x_lo = sum.0;
                                    x_hi = sum.1;
                                }
                                if opposite {
                                    x_hi = W::of(0u32) - x_hi;
                                    if x_lo != W::of(0u32) {
                                        x_hi -= W::of(1u32);
                                    }
                                    x_lo = W::of(0u32) - x_lo;
                                }
                            }
                            if left < a_size && a_col < a_cols {
                                let row = a_base + left * a_stride;
                                let sum = add_word::<W>(x_lo, x_hi, a[(row + i) as usize]);
                                x_lo = sum.0;
                                x_hi = sum.1;
                                if pair {
                                    let sum_j = add_word::<W>(y_lo, y_hi, a[(row + j) as usize]);
                                    y_lo = sum_j.0;
                                    y_hi = sum_j.1;
                                }
                            }
                            if comptime!(sum) {
                                // The limb of the sum, as the stream holds it.
                                let limb = q_base + left * q_stride;
                                quotient[(limb + 2u32 * i) as usize] = x_lo;
                                quotient[(limb + 2u32 * i + 1u32) as usize] = x_hi;
                                if pair {
                                    quotient[(limb + 2u32 * j) as usize] = y_lo;
                                    quotient[(limb + 2u32 * j + 1u32) as usize] = y_hi;
                                }
                            }
                        } else {
                            let index = a_base + left * a_stride + i * a_words;
                            x_lo = a[index as usize];
                            if a_words == 2u32 {
                                x_hi = a[(index + 1u32) as usize];
                            } else {
                                x_hi = W::of(0u32) - W::right(x_lo, 63u32);
                            }
                            if comptime!(sum) {
                                let limb = q_base + left * q_stride;
                                quotient[(limb + 2u32 * i) as usize] = x_lo;
                                quotient[(limb + 2u32 * i + 1u32) as usize] = x_hi;
                            }
                        }
                        let next = absorb::<W>(x_lo, x_hi, carry_lo, shifted.0, shifted.1, ab, ab_up, mask);
                        carry_lo = next.0;
                        carry_hi = next.1;
                        pending = next.2;
                        if pair {
                            let next_j = absorb::<W>(y_lo, y_hi, carry_lo_j, shifted_j.0, shifted_j.1, ab, ab_up, mask);
                            carry_lo_j = next_j.0;
                            carry_hi_j = next_j.1;
                            pending_j = next_j.2;
                        }
                        available = a_base2k;
                    } else {
                        let mut settled = discard && sign_only::<W>(carry_lo, carry_hi);
                        if pair {
                            settled = settled && sign_only::<W>(carry_lo_j, carry_hi_j);
                        }
                        if settled {
                            // Only the sign extension is left to discard: ones below a negative value.
                            if carry_lo == ones {
                                sticky = W::of(1u32);
                            }
                            if pair {
                                sticky_j = W::pick(carry_lo_j == ones, W::of(1u32), sticky_j);
                            }
                            count = 0u32;
                        } else {
                            pending = carry_lo & mask;
                            carry_lo = shifted.0;
                            carry_hi = shifted.1;
                            if pair {
                                pending_j = carry_lo_j & mask;
                                carry_lo_j = shifted_j.0;
                                carry_hi_j = shifted_j.1;
                            }
                            available = a_base2k;
                        }
                    }
                }
                if count != 0u32 {
                    let take = min(count, available);
                    let keep = W::left(W::of(1u32), take) - W::of(1u32);
                    if discard {
                        sticky |= pending & keep;
                        if pair {
                            sticky_j |= pending_j & keep;
                        }
                    } else {
                        result |= W::left(pending & keep, written);
                        if pair {
                            result_j |= W::left(pending_j & keep, written);
                        }
                        written += take;
                    }
                    pending = W::right(pending, take);
                    if pair {
                        pending_j = W::right(pending_j, take);
                    }
                    available -= take;
                    count -= take;
                }
            }

            if comptime!(carry) {
                if limb_below {
                    let raw = W::left(result, zeroes);
                    let raw_j = W::left(result_j, zeroes);
                    if field < rem_stream {
                        // A limb below the first: its bits and the carry into it, centered.
                        let limb = rem_stream - field;
                        sticky |= below;
                        below = raw;
                        let (digit, next) = center::<W>(raw + rem_carry, ab, half);
                        rem_carry = next;
                        if limb < r_size {
                            let row = r_base + limb * r_stride;
                            remainder[(row + i) as usize] = digit;
                        }
                        if pair {
                            sticky_j |= below_j;
                            below_j = raw_j;
                            let (digit_j, next_j) = center::<W>(raw_j + rem_carry_j, ab, half);
                            rem_carry_j = next_j;
                            if limb < r_size {
                                let row = r_base + limb * r_stride;
                                remainder[(row + j) as usize] = digit_j;
                            }
                        }
                    } else {
                        // The first limb: its top bit below the precision is the rounding bit, which is the
                        // top bit of the limb under it when it takes no bit. Its digit waits for the rounding.
                        let wt = rem_top_bits;
                        if rem_top_bits != 0u32 {
                            let low = W::right(W::left(W::of(1u32), wt), 1u32) - W::of(1u32);
                            rounding = W::right(W::left(raw, 1u32), wt);
                            sticky |= below | (raw & low);
                            if pair {
                                rounding_j = W::right(W::left(raw_j, 1u32), wt);
                                sticky_j |= below_j | (raw_j & low);
                            }
                        } else {
                            rounding = W::right(W::left(below, 1u32), ab);
                            sticky |= below & (half - W::of(1u32));
                            if pair {
                                rounding_j = W::right(W::left(below_j, 1u32), ab);
                                sticky_j |= below_j & (half - W::of(1u32));
                            }
                        }
                        top = raw + rem_carry;
                        if pair {
                            top_j = raw_j + rem_carry_j;
                        }
                    }
                } else {
                    if place == 2u32 && rem_top != 0u32 && r_size != 0u32 {
                        // The rounding is known: the first limb of the remainder is less it.
                        let wt = rem_top_bits;
                        let up = round_up::<W>(result, rounding, sticky, zeroes);
                        remainder[(r_base + i) as usize] = ((top - W::left(up, wt) + half) & mask) - half;
                        if pair {
                            let up_j = round_up::<W>(result_j, rounding_j, sticky_j, zeroes);
                            remainder[(r_base + j) as usize] = ((top_j - W::left(up_j, wt) + half) & mask) - half;
                        }
                    }
                    // The digits of the output, then those of the quotient above them.
                    let rank = place - 2u32;
                    let (digit, carry) = emit::<W>(result, rounding, sticky, place, width, zeroes, precision_padding);
                    rounding = carry;
                    let mut digit_j = W::of(0u32);
                    if pair {
                        let (emitted_j, carry_j) =
                            emit::<W>(result_j, rounding_j, sticky_j, place, width, zeroes, precision_padding);
                        digit_j = emitted_j;
                        rounding_j = carry_j;
                    }
                    if rank < active_size {
                        let row = res_base + (active_size - 1u32 - rank) * res_stride;
                        res[(row + i) as usize] = digit;
                        if pair {
                            res[(row + j) as usize] = digit_j;
                        }
                    } else {
                        let row = q_base + (q_size - 1u32 - (rank - active_size)) * q_stride;
                        quotient[(row + i) as usize] = digit;
                        if pair {
                            quotient[(row + j) as usize] = digit_j;
                        }
                    }
                }
            } else if field == 1u32 {
                rounding = result;
                if pair {
                    rounding_j = result_j;
                }
            } else if field >= 2u32 {
                let row = res_base + (active_size + 1u32 - field) * res_stride;
                let (digit, carry) = emit::<W>(result, rounding, sticky, field, width, zeroes, precision_padding);
                rounding = carry;
                let mut stored = digit;
                if comptime!(permuted) {
                    stored = W::pick(negate, W::of(0u32) - digit, digit);
                }
                if comptime!(store == Store::Add) {
                    stored += res[(row + to) as usize];
                }
                if comptime!(store == Store::Subtract) {
                    stored = res[(row + to) as usize] - stored;
                }
                res[(row + to) as usize] = stored;
                if pair {
                    let (digit_j, carry_j) = emit::<W>(result_j, rounding_j, sticky_j, field, width, zeroes, precision_padding);
                    rounding_j = carry_j;
                    res[(row + j) as usize] = digit_j;
                }
            }
        }
        if comptime!(sum) {
            // The limbs of the source the rounding did not read, those that weigh an integer: the sum has them.
            let stop = left - min(left, tail_size);
            while left != stop {
                left -= 1u32;
                let mut x_lo = W::of(0u32);
                let mut x_hi = W::of(0u32);
                let mut y_lo = W::of(0u32);
                let mut y_hi = W::of(0u32);
                if residues {
                    let block = dft_base + left * dft_stride;
                    if pair {
                        let (value, value_j) = crt_pair_at::<W, D>(dft, basis, block, i, n, c);
                        x_lo = value.0;
                        x_hi = value.1;
                        y_lo = value_j.0;
                        y_hi = value_j.1;
                    } else {
                        let value = crt_at::<W, D>(dft, block, i, n, c);
                        x_lo = value.0;
                        x_hi = value.1;
                    }
                    if left < a_size {
                        let row = a_base + left * a_stride;
                        let with = add_word::<W>(x_lo, x_hi, a[(row + i) as usize]);
                        x_lo = with.0;
                        x_hi = with.1;
                        if pair {
                            let with_j = add_word::<W>(y_lo, y_hi, a[(row + j) as usize]);
                            y_lo = with_j.0;
                            y_hi = with_j.1;
                        }
                    }
                } else {
                    let index = a_base + left * a_stride + i * a_words;
                    x_lo = a[index as usize];
                    x_hi = a[(index + 1u32) as usize];
                }
                let limb = q_base + left * q_stride;
                quotient[(limb + 2u32 * i) as usize] = x_lo;
                quotient[(limb + 2u32 * i + 1u32) as usize] = x_hi;
                if pair {
                    quotient[(limb + 2u32 * j) as usize] = y_lo;
                    quotient[(limb + 2u32 * j + 1u32) as usize] = y_hi;
                }
            }
            // A column of more limbs than the source is zero past them.
            if comptime!(!residues) {
                let first = a_size + tail_start;
                for limb in first..min(q_size, first + tail_size) {
                    let row = q_base + limb * q_stride;
                    quotient[(row + 2u32 * i) as usize] = W::of(0u32);
                    quotient[(row + 2u32 * i + 1u32) as usize] = W::of(0u32);
                }
            }
        }
        if comptime!(carry) {
            // A remainder of fewer limbs than its column leaves the rest zero.
            let first = rem_stream + rem_top + tail_start;
            for limb in first..min(r_size, first + tail_size) {
                let row = r_base + limb * r_stride;
                remainder[(row + i) as usize] = W::of(0u32);
                if pair {
                    remainder[(row + j) as usize] = W::of(0u32);
                }
            }
        }

        if comptime!(store == Store::Replace) {
            let first = active_size + tail_start;
            for limb in first..min(res_size, first + tail_size) {
                let row = res_base + limb * res_stride;
                res[(row + i) as usize] = W::of(0u32);
                if pair {
                    res[(row + j) as usize] = W::of(0u32);
                }
            }
        }
        if comptime!(split) {
            if pass + 1u32 == passes {
                // No scratch wipe by the caller reaches this temporary.
                for index in 0..STATE_WORDS {
                    state[at + index] = W::of(0u32);
                }
            } else {
                state[at] = W::of(left);
                state[at + 1] = W::of(available);
                state[at + 2] = padding;
                state[at + 3] = W::of(rem_zeroes);
                state[at + 4] = carry_lo;
                state[at + 5] = carry_hi;
                state[at + 6] = pending;
                state[at + 7] = rounding;
                state[at + 8] = sticky;
                state[at + 9] = below;
                state[at + 10] = rem_carry;
                state[at + 11] = top;
                if pair {
                    state[at + 12] = carry_lo_j;
                    state[at + 13] = carry_hi_j;
                    state[at + 14] = pending_j;
                    state[at + 15] = rounding_j;
                    state[at + 16] = sticky_j;
                    state[at + 17] = below_j;
                    state[at + 18] = rem_carry_j;
                    state[at + 19] = top_j;
                }
            }
        }
    }
}

/// What a normalization reads.
enum Source<'a, RT: GpuRuntime> {
    /// `i64` or `i128` limbs, which the first `cols` columns of a launch read, each its own. The others are zero.
    Limbs { a: &'a Column, cols: usize },
    /// The output of an inverse transform, plus the first limbs of an `i64` column, which the first `cols` columns
    /// of a launch add, each its own.
    Residues {
        dft: &'a DftColumn,
        addend: Option<&'a Column>,
        cols: usize,
        tables: RingTables<'a, RT>,
    },
    /// The sum of constant products over `size` limbs.
    Products { terms: &'a [ConstTerm], size: usize },
}

/// A product `X^rotation * a * b` of every column of `a` by the constant `b`: limb `j` is
/// `sum_{u + v = j + offset} a[u] * b[v]`, rotated over the standard ring, `rotation` below twice its degree.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) struct ConstTerm {
    pub(crate) a: Columns,
    pub(crate) b: Column,
    pub(crate) offset: usize,
    pub(crate) rotation: u32,
}

/// The columns one launch serves, and the words from each to the next in its destination and its source.
struct Batch {
    cols: usize,
    res_step: u32,
    a_step: u32,
    dft_step: u32,
    /// The columns the residues of a tensor product hold apart.
    cross: Option<Cross>,
    /// The destinations past a first run of them.
    grid: Option<Runs>,
    /// The automorphism of the standard ring the launch applies.
    automorphism: Option<Twist>,
    /// The first columns, whose addend a [`Twist::Source`] maps with the residues.
    bodies: usize,
    store: Store,
}

/// The columns of a tensor product past its diagonal ones, `step` words apart from word `base` of the same buffer.
#[derive(Clone, Copy)]
struct Cross {
    /// The diagonal columns, one bit each.
    diagonals: u32,
    base: u32,
    step: u32,
    stride: u32,
}

/// The destinations of a [`Grid`] past its first run.
#[derive(Clone, Copy)]
struct Runs {
    run: u32,
    rows: u32,
    row_step: u32,
    block_step: u32,
    dft_row_step: u32,
    /// The first column that reads the addend.
    a_from: u32,
}

/// The ring map a launch applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mapping {
    Identity,
    /// The output is written through an automorphism, over the standard ring.
    Output,
    /// The residues, with the addend of the first columns, are mapped before the addend joins, over the standard ring.
    Source,
}

/// Where a launch reads what it normalizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Origin {
    /// Limbs, or the products that make them.
    Limbs,
    /// The output of an inverse transform.
    Residues,
    /// That of the columns of a tensor product.
    Tensor,
}

/// What a normalization does with its digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) enum Store {
    Replace,
    /// Each limb gains its digit.
    Add,
    /// Each limb loses its digit.
    Subtract,
}

/// An automorphism of the standard ring by its power of `X`, below twice the degree.
#[derive(Clone, Copy)]
enum Twist {
    /// Applied to the output.
    Output(u32),
    /// Applied to the residues, with the addend in the first columns, before the addend joins them: the inverse power.
    Source(u32),
}

/// What [`normalize_residues_columns`] adds to the residues of its columns.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) enum Addend {
    /// A column, to the first one.
    First(Column),
    /// The column of its rank, to each.
    Every(Columns),
    /// `sigma_p(x_i + a_i) + a_i` for the first `bodies` columns, `sigma_p(x_i) + a_i` for the others, `p` odd, over the
    /// standard ring. Without `a`, `sigma_p(x_i)`.
    Mapped { a: Option<Columns>, bodies: usize, p: i64 },
}

impl Batch {
    const ONE: Self = Self {
        cols: 1,
        res_step: 0,
        a_step: 0,
        dft_step: 0,
        cross: None,
        grid: None,
        automorphism: None,
        bodies: 0,
        store: Store::Replace,
    };
}

/// The columns a normalization writes the carry of its rounding into, as `vec_znx_big_normalize` defines
/// it: the quotient on every limb of its column, the remainder on the limbs of its own.
#[derive(Clone, Copy)]
pub(crate) struct CarryColumns<'a> {
    pub(crate) quotient: &'a Column,
    pub(crate) remainder: Option<&'a Column>,
}

/// What a normalization hands over beside its output, in the same walk.
#[derive(Clone, Copy)]
pub(crate) struct Taken<'a> {
    /// What its first column hands over.
    pub(crate) first: First<'a>,
    /// The words from a column to the next of the sum, or of the quotient and of the remainder: read past one column.
    pub(crate) steps: [u32; 2],
}

/// What one column of a normalization hands over.
#[derive(Clone, Copy)]
pub(crate) enum First<'a> {
    /// The carry of its rounding.
    Carry(CarryColumns<'a>),
    /// The complete sum on wide words. A residue source requires exactly its limb count.
    /// A wide source allows a larger column and zeroes any extra limbs.
    Sum(&'a Column),
}

/// Checks the logical normalization request before an empty column can skip a launch.
pub(crate) fn check_normalize(
    res_n: usize,
    res_size: usize,
    res_base2k: usize,
    res_k: usize,
    a_n: usize,
    a_base2k: usize,
    wide: bool,
) {
    assert!(res_n == a_n, "normalization between different degrees");
    assert!(
        (1..=if wide { 64 } else { 62 }).contains(&res_base2k),
        "normalize: destination radix out of range"
    );
    assert!(
        (1..=if wide { 127 } else { 62 }).contains(&a_base2k),
        "normalize: source radix out of range"
    );
    assert!(
        res_k.div_ceil(res_base2k) <= res_size,
        "normalize: precision exceeds the destination"
    );
}

/// Normalizes every limb of `res` from `a`. `res` may be `a` itself when
/// both radices are equal and `offset` is below them: a limb is only written
/// once it has been read.
pub(crate) fn normalize<RT: GpuRuntime>(res: &Column, res_base2k: usize, res_k: usize, offset: i64, a: &Column, a_base2k: usize) {
    assert!(res.n == a.n, "normalization between different degrees");
    if a.words == 2 && (res_base2k > KERNEL_RADIX || a_base2k > KERNEL_RADIX) {
        return normalize_big_on_host::<RT>(res, res_base2k, res_k, offset, a, a_base2k, None);
    }
    launch::<RT>(
        res,
        res_base2k,
        res_k,
        offset,
        Source::Limbs { a, cols: 1 },
        a_base2k,
        None,
        Batch::ONE,
    );
}

/// [`normalize`] of every column of `a` into the same column of `res`, in one launch, at radices up to
/// [`KERNEL_RADIX`]. The columns of `res` past those of `a` are zero.
pub(crate) fn normalize_columns<RT: GpuRuntime>(
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: &Columns,
    a_base2k: usize,
) {
    normalize_columns_as::<RT>(res, res_base2k, res_k, offset, a, a_base2k, Store::Replace)
}

/// [`normalize_columns`] of `i128` sources, each column handing over what `taken` names, as [`normalize_taking`] does.
/// `res` has limbs.
pub(crate) fn normalize_columns_taking<RT: GpuRuntime>(
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    taken: Taken<'_>,
    a: &Columns,
    a_base2k: usize,
) {
    assert!(res.first.n == a.first.n, "normalization between different degrees");
    assert!(a.first.words == 2, "a witness is of the rounding of a sum on wide words");
    let batch = Batch {
        cols: res.count,
        res_step: res.step,
        a_step: a.step,
        ..Batch::ONE
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Limbs {
            a: &a.first,
            cols: a.count,
        },
        a_base2k,
        Some(taken),
        batch,
    );
}

/// [`normalize_columns`], the digits stored as `store` says. Unless they replace the limbs of `res`, `res` overlaps
/// no source, and keeps its limbs past the precision `res_k`.
pub(crate) fn normalize_columns_as<RT: GpuRuntime>(
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: &Columns,
    a_base2k: usize,
    store: Store,
) {
    assert!(res.first.n == a.first.n, "normalization between different degrees");
    let batch = Batch {
        cols: res.count,
        res_step: res.step,
        a_step: a.step,
        dft_step: 0,
        cross: None,
        grid: None,
        automorphism: None,
        bodies: 0,
        store,
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Limbs {
            a: &a.first,
            cols: a.count,
        },
        a_base2k,
        None,
        batch,
    );
}

/// [`normalize`] of an `i128` source, which also writes what `taken` names in the same walk: the carry of its
/// rounding into its columns, or the sum it rounds, the source, into its column, zero past the limbs of the
/// source. `res`, of no limb, is then a column of the degree of `a` bound to any storage. What is taken
/// overlaps no other operand.
pub(crate) fn normalize_taking<RT: GpuRuntime>(
    res: &Column,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    taken: Taken<'_>,
    a: &Column,
    a_base2k: usize,
) {
    assert!(res.n == a.n, "normalization between different degrees");
    assert!(a.words == 2, "a witness is of the rounding of a sum on wide words");
    if res_base2k > KERNEL_RADIX || a_base2k > KERNEL_RADIX {
        // The host stage, at radices no kernel serves: the carry from it, and the sum from a copy of the source.
        return match taken.first {
            First::Carry(carry) => normalize_big_on_host::<RT>(res, res_base2k, res_k, offset, a, a_base2k, Some(&carry)),
            First::Sum(sum) => {
                super::lincomb::<RT>(sum, sum.size, super::Term::plus(a), super::Term::zero(sum));
                normalize_big_on_host::<RT>(res, res_base2k, res_k, offset, a, a_base2k, None)
            }
        };
    }
    launch::<RT>(
        res,
        res_base2k,
        res_k,
        offset,
        Source::Limbs { a, cols: 1 },
        a_base2k,
        Some(taken),
        Batch::ONE,
    );
}

/// Widest radix the kernel handles: it keeps its bit stream and its digits
/// in 64-bit registers.
pub(crate) const KERNEL_RADIX: usize = 62;

/// [`normalize`] of an `i128` source at the radices the kernel does not
/// handle (a source radix up to 127, a destination radix up to 64), which
/// the HAL admits and no parameter set of this backend reaches: the limbs go
/// through the host and the portable routine, with the carry of the rounding
/// when the launch hands it over.
fn normalize_big_on_host<RT: GpuRuntime>(
    res: &Column,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: &Column,
    a_base2k: usize,
    carry: Option<&CarryColumns<'_>>,
) {
    use poulpy_cpu_portable::{
        NTT4x30Portable,
        kernels::vec_znx_big_normalize::{vec_znx_big_normalize_carry_portable, vec_znx_big_normalize_portable},
    };
    use poulpy_hal::{
        AlignedBuf,
        layouts::{DataViewMut, RoundingCarry, Standard, VecZnx, VecZnxBig, VecZnxBigToBackendRef, VecZnxToBackendMut},
    };
    assert!(res.words == 1, "normalization writes `i64` limbs");
    let n = res.n;
    if n == 0 || (res.size == 0 && carry.is_none()) {
        return;
    }
    // Every column as a dense host vector of one column.
    let limb = |column: &Column, limb: usize| (column.base as usize + limb * column.stride as usize) * 8;
    let host = |size: usize| VecZnx::<AlignedBuf, i64>::from_data(AlignedBuf::from(vec![0u8; n * size * 8]), n, 1, size);
    let upload = |column: &Column, vector: &VecZnx<AlignedBuf, i64>| {
        for j in 0..column.size {
            write_at::<RT>(&column.binding, limb(column, j), &vector.data()[j * n * 8..(j + 1) * n * 8]);
        }
    };
    let mut source = AlignedBuf::from(vec![0u8; n * a.size * 16]);
    for j in 0..a.size {
        read_at::<RT>(&a.binding, limb(a, j), &mut source[j * n * 16..(j + 1) * n * 16]);
    }
    let mut source = VecZnxBig::<AlignedBuf, i128, NTT4x30Portable>::from_data(source, n, 1, a.size);
    let mut target = host(res.size);
    match carry {
        None => vec_znx_big_normalize_portable::<NTT4x30Portable, Standard>(
            &mut VecZnxToBackendMut::<NTT4x30Portable>::to_backend_mut(&mut target),
            res_base2k,
            res_k,
            offset,
            0,
            &source.to_backend_ref(),
            a_base2k,
            0,
        ),
        Some(carry) => {
            let mut quotient = host(carry.quotient.size);
            let mut remainder = carry.remainder.map(|remainder| host(remainder.size));
            vec_znx_big_normalize_carry_portable::<NTT4x30Portable, Standard>(
                &mut VecZnxToBackendMut::<NTT4x30Portable>::to_backend_mut(&mut target),
                res_base2k,
                res_k,
                offset,
                0,
                RoundingCarry {
                    quotient: (VecZnxToBackendMut::<NTT4x30Portable>::to_backend_mut(&mut quotient), 0),
                    remainder: remainder
                        .as_mut()
                        .map(|remainder| (VecZnxToBackendMut::<NTT4x30Portable>::to_backend_mut(remainder), 0)),
                },
                &source.to_backend_ref(),
                a_base2k,
                0,
            );
            upload(carry.quotient, &quotient);
            wipe_bytes(quotient.data_mut());
            if let (Some(column), Some(mut remainder)) = (carry.remainder, remainder) {
                upload(column, &remainder);
                wipe_bytes(remainder.data_mut());
            }
        }
    }
    upload(res, &target);
    // A decryption reaches this stage with `c1 * s` in the source; the staging
    // copy CubeCL owns for each transfer is out of reach.
    wipe_bytes(source.data_mut());
    wipe_bytes(target.data_mut());
}

/// Normalizes every limb of every column of `res` from the sum of one to [`CONST_TERMS`](super::CONST_TERMS) `terms`,
/// over `size` limbs scaled by `2^offset`, in one launch, without storing it. `res` overlaps no operand.
///
/// The constants are all of degree 1, or all of degree 2: `b0 + b1 * X^(n/2)` over the standard ring, a product then
/// being `a_t[u] * b0_t[v] + X^(n/2) * a_t[u] * b1_t[v]`.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) fn normalize_products<RT: GpuRuntime>(
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    terms: &[ConstTerm],
    size: usize,
    a_base2k: usize,
) {
    assert!((1..=super::CONST_TERMS).contains(&terms.len()), "one to four products");
    let (n, b_n, a_step) = (res.first.n, terms[0].b.n, terms[0].a.step);
    assert!(
        b_n == 1 || (b_n == 2 && n >= 2),
        "constant products take constants of degree 1, or of degree 2 below the destination's"
    );
    for ConstTerm { a, b, rotation, .. } in terms {
        assert!(
            a.first.words == 1 && b.words == 1 && a.first.n == n && b.n == b_n,
            "constant products take one-word operands of the destination degree and constants of one degree"
        );
        assert!(
            a.count == res.count && a.step == a_step,
            "the products of one launch share their columns"
        );
        assert!((*rotation as usize) < 2 * n, "a rotation is taken modulo twice the degree");
    }
    let batch = Batch {
        cols: res.count,
        res_step: res.step,
        a_step,
        dft_step: 0,
        cross: None,
        grid: None,
        automorphism: None,
        bodies: 0,
        store: Store::Replace,
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Products { terms, size },
        a_base2k,
        None,
        batch,
    );
}

/// Normalizes every limb of `res` from `dft + addend`, `dft` holding the
/// output of the inverse transform and `addend` contributing its first
/// `dft.size` limbs. With `taken`, the same walk writes what it names: the
/// carry of the rounding into its columns, as [`normalize_taking`] does, or the
/// sum that is rounded into its column.
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_residues<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    res: &Column,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    dft: &DftColumn,
    addend: Option<&Column>,
    a_base2k: usize,
    taken: Option<Taken<'_>>,
) {
    assert!(res.n == dft.n, "normalization between different degrees");
    if let Some(addend) = addend {
        assert!(
            addend.n == res.n && addend.words == 1,
            "the addend is an `i64` column of the same degree"
        );
    }
    launch::<RT>(
        res,
        res_base2k,
        res_k,
        offset,
        Source::Residues {
            dft,
            addend,
            cols: 1,
            tables,
        },
        a_base2k,
        taken,
        Batch::ONE,
    );
}

/// [`normalize_residues`] of the columns `dft`, `dft_step` words apart, each into the column of `res` of its rank, in
/// one launch, with what `addend` joins to them over the limbs both have, and hands over what `taken` names. With `automorphism`, an odd power over the
/// standard ring, the columns written are the images of the normalized ones under `X -> X^automorphism`, and `res`
/// overlaps no source. Neither does it overlap an [`Addend::Mapped`], which is not permuted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_residues_columns<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    dft: &DftColumn,
    dft_step: u32,
    addend: Option<&Addend>,
    a_base2k: usize,
    automorphism: Option<i64>,
    taken: Option<Taken<'_>>,
) {
    assert!(res.first.n == dft.n, "normalization between different degrees");
    let power = |p: i64| {
        assert!(
            p & 1 == 1 && !tables.invariant(),
            "a mapped normalization takes an odd power over the standard ring"
        );
        p.rem_euclid(2 * dft.n as i64) as u32
    };
    let mut twist = automorphism.map(|p| Twist::Output(power(p)));
    let mut bodies = 0;
    let (first, cols, a_step) = match addend {
        None => (None, 0, 0),
        Some(Addend::First(column)) => (Some(column), 1, 0),
        Some(Addend::Every(columns)) => (Some(&columns.first), columns.count, columns.step),
        Some(Addend::Mapped {
            a: columns,
            bodies: count,
            p,
        }) => {
            assert!(twist.is_none(), "a normalization applies one automorphism");
            bodies = *count;
            twist = Some(Twist::Source(inverse_power(power(*p), 2 * dft.n as u32)));
            match columns {
                Some(columns) => (Some(&columns.first), columns.count, columns.step),
                None => (None, 0, 0),
            }
        }
    };
    if let Some(addend) = first {
        assert!(
            addend.n == dft.n && addend.words == 1,
            "the addend is an `i64` column of the same degree"
        );
        assert!(
            !matches!(twist, Some(Twist::Source(_))) || !addend.binding.overlaps(&res.first.binding),
            "a mapped source overlaps its destination"
        );
    }
    let batch = Batch {
        cols: res.count,
        res_step: res.step,
        a_step,
        dft_step,
        cross: None,
        grid: None,
        automorphism: twist,
        bodies,
        store: Store::Replace,
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Residues {
            dft,
            addend: first,
            cols,
            tables,
        },
        a_base2k,
        taken,
        batch,
    );
}

/// Columns in three nested steps: column `(i, j, l)`, the `i + counts[0] * (j + counts[1] * l)`-th, is `first` moved
/// `i * steps[0] + j * steps[1] + l * steps[2]` words.
#[cfg(feature = "enable-core")]
pub(crate) struct Grid {
    pub(crate) first: Column,
    pub(crate) counts: [usize; 3],
    pub(crate) steps: [u32; 3],
}

#[cfg(feature = "enable-core")]
impl Grid {
    /// The launch of every column, whose columns from `a_from` read an addend, and whose residues are `dft_steps[0]` words
    /// apart in a run and `dft_steps[1]` from a run to the next.
    fn batch(&self, a_from: usize, dft_steps: [u32; 2]) -> Batch {
        let [run, rows, blocks] = self.counts;
        Batch {
            cols: run * rows * blocks,
            res_step: self.steps[0],
            dft_step: dft_steps[0],
            grid: Some(Runs {
                run: run as u32,
                rows: rows as u32,
                row_step: self.steps[1],
                block_step: self.steps[2],
                dft_row_step: dft_steps[1],
                a_from: a_from as u32,
            }),
            ..Batch::ONE
        }
    }
}

/// [`normalize_columns`] into the columns of a grid, which has as many as `a`.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn normalize_grid<RT: GpuRuntime>(
    res: &Grid,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: &Columns,
    a_base2k: usize,
) {
    assert!(res.first.n == a.first.n, "normalization between different degrees");
    let batch = Batch {
        a_step: a.step,
        ..res.batch(0, [0, 0])
    };
    assert!(batch.cols == a.count, "a grid takes one column each");
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Limbs {
            a: &a.first,
            cols: a.count,
        },
        a_base2k,
        None,
        batch,
    );
}

/// [`normalize_residues_columns`] into the columns of a grid, from residues `dft_steps[0]` words apart in a run of them and
/// `dft_steps[1]` from a run to the next, the columns of `addend` joined to those from its first element on.
#[cfg(feature = "enable-core")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_residues_grid<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    res: &Grid,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    dft: &DftColumn,
    dft_steps: [u32; 2],
    addend: Option<(usize, &Columns)>,
    a_base2k: usize,
) {
    let (a_from, addend) = addend.map_or((0, None), |(first, columns)| (first, Some(columns)));
    assert!(
        res.first.n == dft.n && addend.is_none_or(|addend| addend.first.n == dft.n && addend.first.words == 1),
        "normalization between different degrees"
    );
    let batch = Batch {
        a_step: addend.map_or(0, |addend| addend.step),
        ..res.batch(a_from, dft_steps)
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Residues {
            dft,
            addend: addend.map(|addend| &addend.first),
            cols: addend.map_or(0, |addend| addend.count),
            tables,
        },
        a_base2k,
        None,
        batch,
    );
}

/// The most columns [`normalize_tensor`] takes.
pub(crate) const TENSOR_COLUMNS: usize = 32;

/// [`normalize_residues`] of the columns of a tensor product into those of `res`, in one launch: `diag` is the first of the
/// `a_i * b_i`, and `cross` of the others in row order, each `4 * n` words before the next one in one buffer. It hands over
/// what `taken` names.
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_tensor<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    res: &Columns,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    diag: &DftColumn,
    cross: &DftColumn,
    a_base2k: usize,
    taken: Option<Taken<'_>>,
) {
    assert!(
        res.first.n == diag.n && diag.n == cross.n && diag.size == cross.size && diag.binding.id == cross.binding.id,
        "the columns of a tensor product are of one shape and one buffer"
    );
    let cols = (1..)
        .find(|cols| cols * (cols + 1) / 2 >= res.count)
        .expect("an unbounded search");
    assert!(
        cols * (cols + 1) / 2 == res.count && res.count <= TENSOR_COLUMNS,
        "a tensor has one column per pair of columns"
    );
    let step = 4 * diag.n as u32;
    let batch = Batch {
        cols: res.count,
        res_step: res.step,
        dft_step: step,
        cross: Some(Cross {
            diagonals: (0..cols).map(|i| 1u32 << (i * cols + i - i * (i + 1) / 2)).sum(),
            base: cross.base,
            step,
            stride: cross.stride,
        }),
        ..Batch::ONE
    };
    launch::<RT>(
        &res.first,
        res_base2k,
        res_k,
        offset,
        Source::Residues {
            dft: diag,
            addend: None,
            cols: 0,
            tables,
        },
        a_base2k,
        taken,
        batch,
    );
}

/// The inverse of the odd `p` modulo `order`, a power of two: each step of Newton's iteration doubles the bits.
fn inverse_power(p: u32, order: u32) -> u32 {
    let mut inverse = p;
    for _ in 0..4 {
        inverse = inverse.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inverse)));
    }
    inverse & (order - 1)
}

#[allow(clippy::too_many_arguments)]
fn launch<RT: GpuRuntime>(
    res: &Column,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    source: Source<'_, RT>,
    a_base2k: usize,
    taken: Option<Taken<'_>>,
    batch: Batch,
) {
    assert!(
        batch.automorphism.is_none() || taken.is_none(),
        "a permuted normalization hands over nothing"
    );
    let accumulate = batch.store != Store::Replace;
    assert!(
        !accumulate || (taken.is_none() && matches!(source, Source::Limbs { .. })),
        "an accumulating normalization reads limbs and hands over nothing"
    );
    let (carry, sum) = match taken.map(|taken| taken.first) {
        Some(First::Carry(carry)) => (Some(carry), None),
        Some(First::Sum(sum)) => (None, Some(sum)),
        None => (None, None),
    };
    assert!(res.words == 1, "normalization writes `i64` limbs");
    assert!(
        (1..=KERNEL_RADIX).contains(&res_base2k) && (1..=KERNEL_RADIX).contains(&a_base2k),
        "radix widths must be in 1..={KERNEL_RADIX} (got {a_base2k} to {res_base2k})"
    );
    assert!(res_k <= res.size * res_base2k, "res_k exceeds the destination precision");
    if let Some(sum) = sum {
        assert!(
            sum.words == 2 && sum.n == res.n,
            "a sum is written on wide words, of the degree of the source"
        );
        match &source {
            Source::Residues { dft, .. } => assert!(sum.size == dft.size, "the sum of residues has their limbs"),
            Source::Limbs { a, .. } => {
                assert!(a.words == 2, "a sum is of a source on wide words");
                assert!(sum.size >= a.size, "the sum must hold every source limb");
            }
            Source::Products { .. } => panic!("a sum of constant products is handed over by no normalization"),
        }
    }
    if let Some(carry) = carry {
        let remainder = carry.remainder.unwrap_or(carry.quotient);
        assert!(
            carry.quotient.words == 1 && remainder.words == 1 && carry.quotient.n == res.n && remainder.n == res.n,
            "a carry is written on `i64` limbs of the degree of the destination"
        );
        assert!(carry.quotient.size >= 1, "the quotient has no limb");
    }
    let origin = match (&source, batch.cross) {
        (Source::Residues { .. }, Some(_)) => Origin::Tensor,
        (Source::Residues { .. }, None) => Origin::Residues,
        _ => Origin::Limbs,
    };
    let mapping = match batch.automorphism {
        None => Mapping::Identity,
        Some(Twist::Output(_)) => Mapping::Output,
        Some(Twist::Source(_)) => Mapping::Source,
    };
    // What a launch hands over is written whatever the limbs of the destination.
    if res.n == 0 || (res.size == 0 && taken.is_none()) {
        return;
    }
    let (active_size, precision_padding) = if res_k == res.size * res_base2k {
        (res.size, 0)
    } else {
        let active_size = res_k.div_ceil(res_base2k);
        (active_size, active_size * res_base2k - res_k)
    };
    // Operands a mode does not read are bound to a buffer of the launch.
    let terms = match source {
        Source::Products { terms, .. } => terms,
        _ => &[],
    };
    // `a_cols` counts the columns that read `a`.
    let (a, a_size, a_cols, dft, basis, invariant, source_size) = match source {
        Source::Limbs { a, cols } => (a, a.size, cols.min(batch.cols), None, a.binding.clone(), false, a.size),
        Source::Products { size, .. } => (res, size, batch.cols, None, res.binding.clone(), false, size),
        Source::Residues {
            dft,
            addend,
            cols,
            tables,
        } => (
            addend.unwrap_or(res),
            addend.map_or(0, |addend| addend.size.min(dft.size)),
            cols.min(batch.cols),
            Some(dft),
            // The kernel reads the basis change where it pairs each coefficient with its reflection alone.
            tables.basis_or(res.n, &dft.binding),
            tables.invariant(),
            dft.size,
        ),
    };
    // Products beyond the last repeat it: the kernel does not read them.
    let term = |index: usize| terms.get(index.min(terms.len().saturating_sub(1)));
    let b_n = terms.first().map_or(1, |term| term.b.n);
    let rotated = terms.iter().any(|term| term.rotation != 0);
    let scalars = |index: usize| match term(index) {
        Some(ConstTerm { a, b, offset, rotation }) => [
            a.first.base,
            a.first.stride,
            a.first.size as u32,
            b.base,
            b.stride,
            b.size as u32,
            (*offset).min(a.first.size + b.size) as u32,
            *rotation,
        ],
        None => [0; 8],
    };
    let label = match (dft.is_some(), a.words) {
        _ if !terms.is_empty() => Label::NormalizeProducts,
        (true, _) if carry.is_some() => Label::NormalizeResiduesCarry,
        (true, _) if sum.is_some() => Label::NormalizeResiduesSum,
        (true, _) => Label::NormalizeResidues,
        _ if carry.is_some() => Label::NormalizeBigCarry,
        _ if sum.is_some() => Label::NormalizeBigSum,
        (false, 2) => Label::NormalizeBig,
        _ if accumulate => Label::NormalizeLimbsAdd,
        _ => Label::NormalizeLimbs,
    };
    let (drop, insert) = shift_bits(source_size, a_base2k, res_k, offset);
    let source_bytes = match dft {
        _ if !terms.is_empty() => {
            let limbs = |term: &ConstTerm| term.a.first.size.min(a_size + term.b.size);
            terms.iter().map(|term| 8 * batch.cols * b_n * limbs(term)).sum()
        }
        Some(dft) => batch.cols * dft.size * 16 + a_cols * a_size * 8,
        None => a_cols * a_size * 8 * a.words as usize,
    };
    // `invariant` holds for residues only, where the kernel pairs each coefficient with its reflection.
    let units = if invariant { res.n / 2 + 1 } else { res.n };
    let threads = units * batch.cols;
    // What a carry adds to the launch: its columns, which a launch without one binds to the destination, the
    // first limb of the source that weighs less than one, and the limbs of the remainder.
    let quotient = carry.map_or(sum.unwrap_or(res), |carry| carry.quotient);
    let remainder = carry.map_or(quotient, |carry| carry.remainder.unwrap_or(quotient));
    let r_size = carry.and_then(|carry| carry.remainder).map_or(0, |remainder| remainder.size);
    let (a_first, limbs_below) = match carry {
        Some(_) => {
            let first = offset.div_euclid(a_base2k as i64).clamp(0, source_size as i64) as usize;
            (first, LimbsBelow::new(res_k, offset, source_size, first, a_base2k, r_size))
        }
        None => (0, LimbsBelow::default()),
    };
    let carry_bytes = carry.map_or(0, |carry| 8 * (carry.quotient.size + r_size)) + sum.map_or(0, |sum| 16 * sum.size);
    // A remainder held in the allocation of its quotient is bound with it: each buffer a launch binds costs.
    let carry_binding = if remainder.binding.id == quotient.binding.id {
        &quotient.binding
    } else {
        &remainder.binding
    };
    // Field zero alone may discard billions of bits. Run whole refills of it first, retaining
    // the carry and sticky bits. Leave its last piece and the rounding bit to the ordinary walk.
    // A carry reads the discarded bits as individual fields from the outset.
    let ab = a_base2k as u64;
    let discard_bits = LIMBS_PER_LAUNCH * ab;
    let prefix = if carry.is_none() {
        drop.saturating_sub(2) / discard_bits
    } else {
        0
    };
    let lead = limbs_below.stream + limbs_below.top as u64;
    let fields = active_size as u64 + carry.map_or(2, |carry| lead + carry.quotient.size as u64);
    // Output fields can take several refills when the radix grows.
    let step = discard_bits / ab.max(res_base2k as u64);
    let walk = prefix + fields.div_ceil(step);
    // Copy or clear the remaining limbs once the walk has read the source (possibly in place).
    let mut tail = (res.size - active_size) as u64;
    if let Some(sum) = sum {
        let read = (drop + res_k as u64).saturating_sub(insert).div_ceil(ab);
        tail = tail
            .max((source_size as u64).saturating_sub(read))
            .max(sum.size.saturating_sub(source_size) as u64);
    }
    tail = tail.max((r_size as u64).saturating_sub(lead));
    let passes = walk + tail.div_ceil(LIMBS_PER_LAUNCH).saturating_sub(1);
    let res_bytes = batch.cols * res.size * 8 * if accumulate { 2 } else { 1 };
    let bytes = res.n * (res_bytes + source_bytes + batch.cols * carry_bytes);
    // The kernel counts passes, fields and limbs in 32 bits.
    let word = |x: u64| u32::try_from(x).expect("normalization walk beyond the 32-bit range");
    let _ = word(passes.max(fields).max(active_size as u64 + tail) + 2 * LIMBS_PER_LAUNCH);
    let issue = |state: &Binding, pass: u64, start: u64, end: u64, drop: u64| {
        macro_rules! launch_reading {
            ($residue:ty) => { launch_words!(
            RT, W, label, if pass == 0 { bytes } else { 2 * threads * STATE_WORDS * size_of::<u64>() }, normalize_kernel::<W, $residue>, (threads, RT::GROUP, RT::GROUP);
            [
                res.binding => W,
                a.binding => W,
                *dft.map_or(&a.binding, |dft| &dft.binding) => $residue,
                basis => $residue,
                *term(0).map_or(&a.binding, |term| &term.a.first.binding) => W,
                *term(1).map_or(&a.binding, |term| &term.a.first.binding) => W,
                *term(2).map_or(&a.binding, |term| &term.a.first.binding) => W,
                *term(3).map_or(&a.binding, |term| &term.a.first.binding) => W,
                *term(0).map_or(&a.binding, |term| &term.b.binding) => W,
                *term(1).map_or(&a.binding, |term| &term.b.binding) => W,
                *term(2).map_or(&a.binding, |term| &term.b.binding) => W,
                *term(3).map_or(&a.binding, |term| &term.b.binding) => W,
                quotient.binding => W,
                *carry_binding => W,
                *state => W,
            ];
            [
                word(pass),
                word(passes),
                word(start),
                word(end),
                word((pass + 1).saturating_sub(walk) * LIMBS_PER_LAUNCH),
                if pass + 1 >= walk { LIMBS_PER_LAUNCH as u32 } else { 0u32 },
                res.n as u32,
                units as u32,
                batch.cols as u32,
                batch.res_step,
                batch.a_step,
                batch.dft_step,
                batch.cross.map_or(0, |cross| cross.diagonals),
                batch.cross.map_or(0, |cross| cross.base),
                batch.cross.map_or(0, |cross| cross.step),
                batch.cross.map_or(0, |cross| cross.stride),
                a_cols as u32,
                batch.grid.map_or(0, |grid| grid.a_from),
                batch.grid.map_or(1, |grid| grid.run),
                batch.grid.map_or(1, |grid| grid.rows),
                batch.grid.map_or(0, |grid| grid.row_step),
                batch.grid.map_or(0, |grid| grid.block_step),
                batch.grid.map_or(0, |grid| grid.dft_row_step),
                batch.bodies as u32,
                match batch.automorphism {
                    Some(Twist::Output(power) | Twist::Source(power)) => power,
                    None => 1,
                },
                res.base,
                res.stride,
                res.size as u32,
                a.base,
                a.stride,
                a_size as u32,
                a.words,
                a_base2k as u32,
                res_base2k as u32,
                active_size as u32,
                precision_padding as u32,
                // The fields of a carry hold every bit: it reads no `drop`.
                if carry.is_some() { 0 } else { word(drop) },
                insert as u32,
                (insert >> 32) as u32,
                dft.map_or(0, |dft| dft.base),
                dft.map_or(0, |dft| dft.stride),
                dft.map_or(0, |dft| dft.size as u32),
                scalars(0)[0],
                scalars(0)[1],
                scalars(0)[2],
                scalars(0)[3],
                scalars(0)[4],
                scalars(0)[5],
                scalars(0)[6],
                scalars(0)[7],
                scalars(1)[0],
                scalars(1)[1],
                scalars(1)[2],
                scalars(1)[3],
                scalars(1)[4],
                scalars(1)[5],
                scalars(1)[6],
                scalars(1)[7],
                scalars(2)[0],
                scalars(2)[1],
                scalars(2)[2],
                scalars(2)[3],
                scalars(2)[4],
                scalars(2)[5],
                scalars(2)[6],
                scalars(2)[7],
                scalars(3)[0],
                scalars(3)[1],
                scalars(3)[2],
                scalars(3)[3],
                scalars(3)[4],
                scalars(3)[5],
                scalars(3)[6],
                scalars(3)[7],
                a_first as u32,
                quotient.base,
                quotient.stride,
                carry.map_or(sum.map_or(0, |sum| sum.size as u32), |carry| carry.quotient.size as u32),
                taken.map_or(0, |taken| taken.steps[0]),
                remainder.base,
                remainder.stride,
                r_size as u32,
                taken.map_or(0, |taken| taken.steps[1]),
                word(limbs_below.stream),
                limbs_below.top,
                limbs_below.top_bits,
                limbs_below.pad,
            ];
            [Consts::get(), origin, invariant, terms.len() as u32, b_n as u32, rotated, mapping, batch.grid.is_some(), carry.is_some(), sum.is_some(), batch.store, passes > 1]
        ) };
        }
        // Without residues their arguments repeat `a`, as the words of `a`: one buffer. A device without 64-bit
        // integers reads the residues as words too: `res` may be of their allocation.
        if dft.is_some() && RT::native_words() {
            launch_reading!(u32)
        } else {
            launch_reading!(W)
        }
    };
    if passes == 1 {
        // The unsplit kernel never reads state, so this alias costs no binding.
        return issue(&res.binding, 0, 0, fields, drop);
    }
    let words = threads.checked_mul(STATE_WORDS).expect("normalization state size overflow");
    assert!(u32::try_from(words).is_ok(), "normalization state exceeds device word range");
    GpuHandle::<RT>::with_device_temp(words * size_of::<u64>(), |temp| {
        let state = temp.view().binding().expect("temporary holds storage");
        for pass in 0..prefix {
            issue(&state, pass, 0, 1, discard_bits + 1);
        }
        for pass in prefix..passes {
            let start = fields.min((pass - prefix) * step);
            issue(&state, pass, start, fields.min(start + step), drop - prefix * discard_bits);
        }
    });
}

/// The bits of a source of `source_size` limbs at `a_base2k` scaled by `2^offset` below the precision `res_k`, and
/// the zero bits to insert below it: one of the two is zero. Past these bounds every further bit dropped is sign
/// extension, and every further bit inserted lies below the last digit. Both stay wide: a column that fits the
/// device words can still hold more than `2^32` bits.
fn shift_bits(source_size: usize, a_base2k: usize, res_k: usize, offset: i64) -> (u64, u64) {
    let source_bits = source_size as i128 * a_base2k as i128;
    let drop = (source_bits - res_k as i128 - offset as i128).clamp(-(res_k as i128) - 64, source_bits + 192);
    let wide = |bits: i128| u64::try_from(bits.max(0)).expect("shift beyond 64 bits");
    (wide(drop), wide(-drop))
}

/// How the kernel reads the bits a rounding drops as the limbs of its remainder: on the grid of the radix of the
/// source from weight one, the last limb above `pad` zero bits, the first taking `top_bits` bits below the
/// precision.
#[derive(Default)]
struct LimbsBelow {
    /// The limbs below the first that the stream fills, from the least significant.
    stream: u64,
    /// 1 when the remainder has a limb: the rounding drops a bit.
    top: u32,
    top_bits: u32,
    pad: u32,
}

impl LimbsBelow {
    /// The limbs of the remainder of the rounding at `res_k` of `source_size` limbs at `a_base2k` scaled by
    /// `2^offset`, of which those from `first` on are read, into a column of `r_size` limbs.
    fn new(res_k: usize, offset: i64, source_size: usize, first: usize, a_base2k: usize, r_size: usize) -> Self {
        let limbs = rounding_remainder_size(res_k, offset, source_size, a_base2k);
        if limbs == 0 {
            return Self::default();
        }
        let pad = offset.rem_euclid(a_base2k as i64) as usize;
        // Past the bits of the source and the 128 of the carry between its limbs, a limb is sign extension
        // alone, and from the second such limb each is the one before it.
        let settled = (pad + (source_size - first) * a_base2k + 192).div_ceil(a_base2k) + 2;
        // Each stored sign digit can be emitted as an ordinary field. Beyond the column one
        // settled digit suffices for rounding even at an extreme negative offset.
        let stream = (limbs - 1).min(settled + r_size.max(1));
        Self {
            stream: stream as u64,
            top: 1,
            top_bits: (res_k.div_ceil(a_base2k) * a_base2k - res_k) as u32,
            pad: pad as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::shift_bits;

    #[cfg_attr(target_family = "wasm", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_family = "wasm"), test)]
    fn test_shift_bits_keep_counts_past_32_bits() {
        // A source of more than `2^32` bits, as a column of degree one can hold.
        let limbs = ((1u64 << 32) / 62 + 2) as usize;
        let source_bits = 62 * limbs as i64;
        for bits in [(1u64 << 32) - 1, 1 << 32, (1 << 32) + 1] {
            // Read at precision zero with weight one `source_bits - bits` up: its `bits` low bits are dropped.
            assert_eq!(shift_bits(limbs, 62, 0, source_bits - bits as i64), (bits, 0), "drop {bits}");
            // Keep the precision representable on 32-bit targets and supply the remaining bits via the offset.
            let k = u32::MAX as usize;
            assert_eq!(shift_bits(1, 62, k, 62 + bits as i64 - k as i64), (0, bits), "insert {bits}");
        }
    }
}
