//! `res = ±a ± b`, limb by limb, with zero extension past an operand's limbs,
//! ring embedding of an operand of another degree, and sign extension of an
//! `i64` operand into an `i128` destination.

use cubecl::prelude::*;
use poulpy_hal::layouts::check_embedded_degree;

use super::{Column, Span};
use crate::runtime::{GpuRuntime, Label, Word, launch_words};

/// How an operand enters the combination.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sign {
    Zero = 0,
    Plus = 1,
    Minus = 2,
}

/// One operand of [`lincomb`]. It adds nothing to the columns and the limbs of the result past its own.
pub(crate) struct Term<'a> {
    columns: Span<'a>,
    sign: Sign,
}

impl<'a> Term<'a> {
    pub(crate) fn plus(columns: impl Into<Span<'a>>) -> Self {
        Self {
            columns: columns.into(),
            sign: Sign::Plus,
        }
    }

    pub(crate) fn minus(columns: impl Into<Span<'a>>) -> Self {
        Self {
            columns: columns.into(),
            sign: Sign::Minus,
        }
    }

    /// An operand that contributes nothing; `columns` only fills the binding.
    pub(crate) fn zero(columns: impl Into<Span<'a>>) -> Self {
        Self {
            columns: columns.into(),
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
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    res_words: u32,
    a_base: u32,
    a_cols: u32,
    a_step: u32,
    a_stride: u32,
    a_size: u32,
    a_words: u32,
    // Coefficient k is at k * gap. A result window can give a non-power-of-two gap.
    a_gap: u32,
    // Log of the decimation of a larger operand: coefficient `i` is its `i << up`.
    a_up: u32,
    a_sign: u32,
    b_base: u32,
    b_cols: u32,
    b_step: u32,
    b_stride: u32,
    b_size: u32,
    b_words: u32,
    b_gap: u32,
    b_up: u32,
    b_sign: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs * cols {
        // The columns of a limb follow each other.
        let block = pos / n;
        let i = pos - block * n;
        let mut limb = block;
        let mut col = 0u32;
        if cols != 1u32 {
            limb = block / cols;
            col = block - limb * cols;
        }

        // Each operand as a 128-bit two's complement value.
        let mut x_lo = W::of(0u32);
        let mut x_hi = W::of(0u32);
        let mut a_index = i;
        if a_gap != 1u32 {
            a_index = i / a_gap;
        }
        if a_sign != 0u32 && col < a_cols && limb < a_size && a_index * a_gap == i {
            let index = a_base + col * a_step + limb * a_stride + (a_index << a_up) * a_words;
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
        if b_sign != 0u32 && col < b_cols && limb < b_size && b_index * b_gap == i {
            let index = b_base + col * b_step + limb * b_stride + (b_index << b_up) * b_words;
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
        let index = res_base + col * res_step + limb * res_stride + i * res_words;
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

/// Writes limbs `0..limbs` of every column of `res` with `±a ± b`. An operand
/// may be `res` itself, read at the same coefficient it is written.
pub(crate) fn lincomb<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, limbs: usize, a: Term<'_>, b: Term<'_>) {
    lincomb_with::<RT>(res.into(), limbs, a, b, false)
}

/// [`lincomb`], reading an operand of larger degree at every `n / res.n`-th coefficient.
pub(crate) fn lincomb_decimating<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, limbs: usize, a: Term<'_>, b: Term<'_>) {
    lincomb_with::<RT>(res.into(), limbs, a, b, true)
}

fn lincomb_with<RT: GpuRuntime>(res: Span<'_>, limbs: usize, a: Term<'_>, b: Term<'_>, decimate: bool) {
    let Span {
        first: res,
        count: cols,
        step: res_step,
    } = res;
    assert!(limbs <= res.size);
    if limbs == 0 || cols == 0 || res.n == 0 {
        return;
    }
    let (a_column, b_column) = (a.columns.first, b.columns.first);
    let (a_gap, a_up) = gaps(res.n, a_column.n, decimate);
    let (b_gap, b_up) = gaps(res.n, b_column.n, decimate);
    let units = res.n * limbs * cols;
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
            bytes += units * 8 * term.columns.first.words as usize;
        }
    }
    launch_words!(
        RT, W, label, bytes, lincomb_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a_column.binding => W,
            b_column.binding => W,
        ];
        [
            res.n as u32,
            limbs as u32,
            cols as u32,
            res.base,
            res_step,
            res.stride,
            res.words,
            a_column.base,
            a.columns.count as u32,
            a.columns.step,
            a_column.stride,
            a_column.size as u32,
            a_column.words,
            a_gap,
            a_up,
            a.sign as u32,
            b_column.base,
            b.columns.count as u32,
            b.columns.step,
            b_column.stride,
            b_column.size as u32,
            b_column.words,
            b_gap,
            b_up,
            b.sign as u32,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sum_columns_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    n: u32,
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    a_cols: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs {
        let limb = pos / n;
        let i = pos - limb * n;
        let index = res_base + limb * res_stride + 2u32 * i;
        let mut lo = res[index as usize];
        let mut hi = res[(index + 1u32) as usize];
        for col in 0..a_cols {
            let from = a_base + col * a_step + limb * a_stride + 2u32 * i;
            let sum = lo + a[from as usize];
            hi += a[(from + 1u32) as usize];
            if sum < lo {
                hi += W::of(1u32);
            }
            lo = sum;
        }
        res[index as usize] = lo;
        res[(index + 1u32) as usize] = hi;
    }
}

/// Adds every column of `a` to the one column `res`, over the limbs both have, on wide words.
pub(crate) fn sum_columns<'a, RT: GpuRuntime>(res: &Column, a: impl Into<Span<'a>>) {
    let Span {
        first: a,
        count: cols,
        step,
    } = a.into();
    assert!(
        res.words == 2 && a.words == 2 && a.n == res.n,
        "a sum of wide columns of one degree"
    );
    let limbs = res.size.min(a.size);
    if limbs == 0 || cols == 0 || res.n == 0 {
        return;
    }
    let units = res.n * limbs;
    launch_words!(
        RT, W, Label::BigCombine, units * 16 * (2 + cols), sum_columns_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a.binding => W,
        ];
        [
            res.n as u32,
            limbs as u32,
            res.base,
            res.stride,
            a.base,
            step,
            a.stride,
            cols as u32,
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
