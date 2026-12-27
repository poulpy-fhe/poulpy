//! `res = ±a ± b`, limb by limb, with zero extension past an operand's limbs,
//! ring embedding of an operand of another degree, and sign extension of an
//! `i64` operand into an `i128` destination.

use cubecl::prelude::*;
use poulpy_hal::layouts::check_embedded_degree;

use super::Column;
use crate::runtime::{GpuRuntime, Label, Word, launch_words};

/// How an operand enters the combination.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sign {
    Zero = 0,
    Plus = 1,
    Minus = 2,
}

/// One operand of [`lincomb`].
pub(crate) struct Term<'a> {
    pub(crate) column: &'a Column,
    pub(crate) sign: Sign,
}

impl<'a> Term<'a> {
    pub(crate) fn plus(column: &'a Column) -> Self {
        Self {
            column,
            sign: Sign::Plus,
        }
    }

    pub(crate) fn minus(column: &'a Column) -> Self {
        Self {
            column,
            sign: Sign::Minus,
        }
    }

    /// An operand that contributes nothing; `column` only fills the binding.
    pub(crate) fn zero(column: &'a Column) -> Self {
        Self {
            column,
            sign: Sign::Zero,
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lincomb_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    b: &[W],
    n: u32,
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    res_words: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    a_words: u32,
    // Coefficient k is at k * gap. A result window can give a non-power-of-two gap.
    a_gap: u32,
    // Log of the decimation of a larger operand: coefficient `i` is its `i << up`.
    a_up: u32,
    a_sign: u32,
    b_base: u32,
    b_stride: u32,
    b_size: u32,
    b_words: u32,
    b_gap: u32,
    b_up: u32,
    b_sign: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs {
        let limb = pos / n;
        let i = pos - limb * n;

        // Each operand as a 128-bit two's complement value.
        let mut x_lo = W::of(0u32);
        let mut x_hi = W::of(0u32);
        let mut a_index = i;
        if a_gap != 1u32 {
            a_index = i / a_gap;
        }
        if a_sign != 0u32 && limb < a_size && a_index * a_gap == i {
            let index = a_base + limb * a_stride + (a_index << a_up) * a_words;
            x_lo = a[index as usize];
            if a_words == 2u32 {
                x_hi = a[(index + 1u32) as usize];
            } else {
                x_hi = W::of(0u32) - W::right(x_lo, 63u32);
            }
            if a_sign == 2u32 {
                x_hi = W::of(0u32) - x_hi;
                if x_lo != W::of(0u32) {
                    x_hi -= W::of(1u32);
                }
                x_lo = W::of(0u32) - x_lo;
            }
        }
        let mut y_lo = W::of(0u32);
        let mut y_hi = W::of(0u32);
        let mut b_index = i;
        if b_gap != 1u32 {
            b_index = i / b_gap;
        }
        if b_sign != 0u32 && limb < b_size && b_index * b_gap == i {
            let index = b_base + limb * b_stride + (b_index << b_up) * b_words;
            y_lo = b[index as usize];
            if b_words == 2u32 {
                y_hi = b[(index + 1u32) as usize];
            } else {
                y_hi = W::of(0u32) - W::right(y_lo, 63u32);
            }
            if b_sign == 2u32 {
                y_hi = W::of(0u32) - y_hi;
                if y_lo != W::of(0u32) {
                    y_hi -= W::of(1u32);
                }
                y_lo = W::of(0u32) - y_lo;
            }
        }

        let lo = x_lo + y_lo;
        let mut hi = x_hi + y_hi;
        if lo < x_lo {
            hi += W::of(1u32);
        }
        let index = res_base + limb * res_stride + i * res_words;
        res[index as usize] = lo;
        if res_words == 2u32 {
            res[(index + 1u32) as usize] = hi;
        }
    }
}

/// Exact embedding gap and log of the decimation factor. Only ring switching
/// reads a larger operand, and its degrees are powers of two.
pub(crate) fn gaps(res_n: usize, n: usize, decimate: bool) -> (u32, u32) {
    if n == res_n {
        return (1, 0);
    }
    if n < res_n || !decimate {
        check_embedded_degree(res_n, n);
        // Defensive: a served degree is at most `MAX_RING_DEGREE`, so the gap fits.
        return (
            u32::try_from(res_n / n).expect("embedding gap exceeds the 32-bit index range"),
            0,
        );
    }
    assert!(
        n.is_multiple_of(res_n) && (n / res_n).is_power_of_two(),
        "operand degree does not embed into the result degree"
    );
    (1, (n / res_n).ilog2())
}

/// Writes limbs `0..limbs` of `res` with `±a ± b`. An operand may be `res`
/// itself, read at the same coefficient it is written.
pub(crate) fn lincomb<RT: GpuRuntime>(res: &Column, limbs: usize, a: Term<'_>, b: Term<'_>) {
    lincomb_with::<RT>(res, limbs, a, b, false)
}

/// [`lincomb`], reading an operand of larger degree at every `n / res.n`-th coefficient.
pub(crate) fn lincomb_decimating<RT: GpuRuntime>(res: &Column, limbs: usize, a: Term<'_>, b: Term<'_>) {
    lincomb_with::<RT>(res, limbs, a, b, true)
}

fn lincomb_with<RT: GpuRuntime>(res: &Column, limbs: usize, a: Term<'_>, b: Term<'_>, decimate: bool) {
    assert!(limbs <= res.size);
    if limbs == 0 || res.n == 0 {
        return;
    }
    let (a_gap, a_up) = gaps(res.n, a.column.n, decimate);
    let (b_gap, b_up) = gaps(res.n, b.column.n, decimate);
    let units = res.n * limbs;
    let label = match ((a.sign != Sign::Zero) as u32 + (b.sign != Sign::Zero) as u32, res.words) {
        (0, 1) => Label::ZnxZero,
        (0, _) => Label::BigZero,
        (1, 1) if a.sign != Sign::Minus && b.sign != Sign::Minus => Label::ZnxCopy,
        (1, 2) if a.sign != Sign::Minus && b.sign != Sign::Minus => Label::BigCopy,
        (_, 1) => Label::ZnxCombine,
        _ => Label::BigCombine,
    };
    let mut bytes = units * 8 * res.words as usize;
    for term in [&a, &b] {
        if term.sign != Sign::Zero {
            bytes += units * 8 * term.column.words as usize;
        }
    }
    launch_words!(
        RT, W, label, bytes, lincomb_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a.column.binding => W,
            b.column.binding => W,
        ];
        [
            res.n as u32,
            limbs as u32,
            res.base,
            res.stride,
            res.words,
            a.column.base,
            a.column.stride,
            a.column.size as u32,
            a.column.words,
            a_gap,
            a_up,
            a.sign as u32,
            b.column.base,
            b.column.stride,
            b.column.size as u32,
            b.column.words,
            b_gap,
            b_up,
            b.sign as u32,
        ];
        []
    );
}

#[cfg(test)]
mod tests {
    use super::gaps;

    #[test]
    fn test_embedding_gap_and_decimation() {
        assert_eq!(gaps(5, 5, false), (1, 0));
        assert_eq!(gaps(8, 4, false), (2, 0));
        assert_eq!(gaps(12, 4, false), (3, 0));
        assert_eq!(gaps(4, 16, true), (1, 2));
    }
}
