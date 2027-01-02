//! Coefficient-domain products and sums into big values: `i64 * i64 -> i128`.

use cubecl::prelude::*;

use super::{Column, Columns, Span};
use crate::runtime::{Binding, GpuRuntime, Label, Word, launch_words};

/// High 64 bits of the signed product `x * y`.
#[cube]
fn mul_hi_signed<W: Word>(x: W, y: W) -> W {
    let mut hi = W::times_high(x, y);
    // Signed correction of the unsigned product.
    if W::high(x) >> 31u32 != 0u32 {
        hi -= y;
    }
    if W::high(y) >> 31u32 != 0u32 {
        hi -= x;
    }
    hi
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scalar_product_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    b: &[W],
    n: u32,
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    b_base: u32,
    b_step: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs * cols {
        let block = pos / n;
        let i = pos - block * n;
        let col = block / limbs;
        let limb = block - col * limbs;
        let x = a[(a_base + col * a_step + limb * a_stride + i) as usize];
        let y = b[(b_base + col * b_step + i) as usize];
        let index = res_base + col * res_step + limb * res_stride + 2u32 * i;
        res[index as usize] = W::times(x, y);
        res[(index + 1u32) as usize] = mul_hi_signed::<W>(x, y);
    }
}

/// `res[j][i] = a[j][i] * b[i]` in every column, for the first `a.n` coefficients of every limb of `res`.
pub(crate) fn scalar_product<RT: GpuRuntime>(res: &Columns, a: &Columns, b: &Columns) {
    assert!(res.first.words == 2 && a.first.words == 1 && b.first.words == 1);
    let (n, limbs, cols) = (a.first.n, res.first.size, res.count);
    if limbs == 0 || n == 0 || cols == 0 {
        return;
    }
    let units = n * limbs * cols;
    launch_words!(
        RT, W, Label::BigScalarProduct, units * 32, scalar_product_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.first.binding => W,
            a.first.binding => W,
            b.first.binding => W,
        ];
        [
            n as u32,
            limbs as u32,
            cols as u32,
            res.first.base,
            res.step,
            res.first.stride,
            a.first.base,
            a.step,
            a.first.stride,
            b.first.base,
            b.step,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn col_weighted_sum_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    weights: &[W],
    res_n: u32,
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    // Column 0 of `a`; column `c` of limb `j` starts `c * a_col_stride` words later.
    a_base: u32,
    a_stride: u32,
    a_col_stride: u32,
    weights_base: u32,
    cols: u32,
    coeffs: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < res_n * limbs {
        let limb = pos / res_n;
        let i = pos - limb * res_n;
        let mut lo = W::of(0u32);
        let mut hi = W::of(0u32);
        if i < coeffs {
            for c in 0..cols {
                let x = a[(a_base + limb * a_stride + c * a_col_stride + i) as usize];
                let w = weights[(weights_base + c) as usize];
                let p_lo = W::times(x, w);
                let sum = lo + p_lo;
                hi += mul_hi_signed::<W>(x, w);
                if sum < lo {
                    hi += W::of(1u32);
                }
                lo = sum;
            }
        }
        let index = res_base + limb * res_stride + 2u32 * i;
        res[index as usize] = lo;
        res[(index + 1u32) as usize] = hi;
    }
}

/// `res[j][i] = sum_c a[c][j][i] * weights[c]` for `i < coeffs`, zero beyond.
#[allow(clippy::too_many_arguments)]
pub(crate) fn col_weighted_sum<RT: GpuRuntime>(
    res: &Column,
    a_col0: &Column,
    a_col_stride: u32,
    weights: &Binding,
    weights_base: u32,
    cols: usize,
    coeffs: usize,
) {
    assert!(res.words == 2 && a_col0.words == 1);
    if res.size == 0 || res.n == 0 {
        return;
    }
    let units = res.n * res.size;
    launch_words!(
        RT, W, Label::BigColWeightedSum, units * 16 + coeffs * res.size * cols * 8, col_weighted_sum_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a_col0.binding => W,
            weights => W,
        ];
        [
            res.n as u32,
            res.size as u32,
            res.base,
            res.stride,
            a_col0.base,
            a_col0.stride,
            a_col_stride,
            weights_base,
            cols as u32,
            coeffs as u32,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn inner_sum_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    res_coeff: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    a_n: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < limbs * cols {
        let col = pos / limbs;
        let limb = pos - col * limbs;
        let mut lo = W::of(0u32);
        let mut hi = W::of(0u32);
        let src = a_base + col * a_step + limb * a_stride;
        for i in 0..a_n {
            let x_lo = a[(src + 2u32 * i) as usize];
            let sum = lo + x_lo;
            hi += a[(src + 2u32 * i + 1u32) as usize];
            if sum < lo {
                hi += W::of(1u32);
            }
            lo = sum;
        }
        let index = res_base + col * res_step + limb * res_stride + 2u32 * res_coeff;
        res[index as usize] = lo;
        res[(index + 1u32) as usize] = hi;
    }
}

/// `res[j][res_coeff] = sum_i a[j][i]` in every column, for every limb of `res`.
pub(crate) fn inner_sum<RT: GpuRuntime>(res: &Columns, res_coeff: usize, a: &Columns) {
    assert!(res.first.words == 2 && a.first.words == 2);
    let (n, limbs, cols) = (a.first.n, res.first.size, res.count);
    if limbs == 0 || cols == 0 {
        return;
    }
    let units = limbs * cols;
    launch_words!(
        RT, W, Label::BigInnerSum, units * (n + 1) * 16, inner_sum_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.first.binding => W,
            a.first.binding => W,
        ];
        [
            limbs as u32,
            cols as u32,
            res.first.base,
            res.step,
            res.first.stride,
            res_coeff as u32,
            a.first.base,
            a.step,
            a.first.stride,
            n as u32,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn by_const_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    b: &[W],
    n: u32,
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    a_size: u32,
    // Limb 0 of the degree-1 `b`.
    b_base: u32,
    b_stride: u32,
    b_size: u32,
    offset: u32,
    #[comptime] accumulate: bool,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs * cols {
        let block = pos / n;
        let i = pos - block * n;
        // The columns of a limb follow each other.
        let mut limb = block;
        let mut col = 0u32;
        if cols != 1u32 {
            limb = block / cols;
            col = block - limb * cols;
        }
        let a_base = a_base + col * a_step;
        // Terms `a[top - v] * b[v]` for `v` in `first..end`.
        let top = limb + offset;
        let first = top + 1u32 - min(top + 1u32, a_size);
        let end = min(top + 1u32, b_size);
        let mut lo = W::of(0u32);
        let mut hi = W::of(0u32);
        for v in first..end {
            let x = a[(a_base + (top - v) * a_stride + i) as usize];
            let y = b[(b_base + v * b_stride) as usize];
            let sum = lo + W::times(x, y);
            hi += mul_hi_signed::<W>(x, y);
            if sum < lo {
                hi += W::of(1u32);
            }
            lo = sum;
        }
        let index = res_base + col * res_step + limb * res_stride + 2u32 * i;
        if accumulate {
            let sum = lo + res[index as usize];
            hi += res[(index + 1u32) as usize];
            if sum < lo {
                hi += W::of(1u32);
            }
            lo = sum;
        }
        res[index as usize] = lo;
        res[(index + 1u32) as usize] = hi;
    }
}

/// The 128-bit sum of the terms `a[top - v][i] * b[v]` of one result limb,
/// `top` being that limb plus the offset: one product of [`by_const_kernel`] and of the
/// sums [`normalize_products`](super::normalize_products) normalizes.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn const_product<W: Word>(
    a: &[W],
    b: &[W],
    i: u32,
    top: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    b_base: u32,
    b_stride: u32,
    b_size: u32,
) -> (W, W) {
    let first = top + 1u32 - min(top + 1u32, a_size);
    let end = min(top + 1u32, b_size);
    let mut lo = W::of(0u32);
    let mut hi = W::of(0u32);
    for v in first..end {
        let x = a[(a_base + (top - v) * a_stride + i) as usize];
        let y = b[(b_base + v * b_stride) as usize];
        let sum = lo + W::times(x, y);
        hi += mul_hi_signed::<W>(x, y);
        if sum < lo {
            hi += W::of(1u32);
        }
        lo = sum;
    }
    (lo, hi)
}

/// One term of the sums [`normalize_products`](super::normalize_products) normalizes: [`const_product`] by a constant
/// of degree `b_n`, 1 or 2, then, when `rotated`, by `X^rotation`, `rotation` below `2n`. A constant of degree 2 is
/// `b0 + b1 * X^(n/2)` over the standard ring, limb `v` holding its two coefficients side by side: `b1` multiplies `a`
/// rotated by half its degree, coefficient `i ^ (n / 2)`, negated where the rotation wraps.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn const_term<W: Word>(
    a: &[W],
    b: &[W],
    i: u32,
    n: u32,
    top: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    b_base: u32,
    b_stride: u32,
    b_size: u32,
    rotation: u32,
    #[comptime] b_n: u32,
    #[comptime] rotated: bool,
) -> (W, W) {
    // Coefficient `i` of `X^rotation * p` is that of `p` at `i - rotation` modulo `2n`, negated from `n` on.
    let mut at = i;
    let mut wrapped = 0u32;
    if comptime!(rotated) {
        let place = (i + 2u32 * n - rotation) & (2u32 * n - 1u32);
        wrapped = place & n;
        at = place & (n - 1u32);
    }
    let product = const_product::<W>(a, b, at, top, a_base, a_stride, a_size, b_base, b_stride, b_size);
    let mut lo = product.0;
    let mut hi = product.1;
    if comptime!(b_n == 2) {
        let half = n >> 1u32;
        let second = const_product::<W>(
            a,
            b,
            at ^ half,
            top,
            a_base,
            a_stride,
            a_size,
            b_base + 1u32,
            b_stride,
            b_size,
        );
        if at < half {
            let difference = lo - second.0;
            hi -= second.1;
            if lo < second.0 {
                hi -= W::of(1u32);
            }
            lo = difference;
        } else {
            let sum = lo + second.0;
            hi += second.1;
            if sum < lo {
                hi += W::of(1u32);
            }
            lo = sum;
        }
    }
    if comptime!(rotated) {
        if wrapped != 0u32 {
            hi = W::of(0u32) - hi;
            if lo != W::of(0u32) {
                hi -= W::of(1u32);
            }
            lo = W::of(0u32) - lo;
        }
    }
    (lo, hi)
}

/// Most terms [`normalize_products`](super::normalize_products) takes: the kernel binds four
/// pairs of operand buffers. A combination of more terms takes the reference.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) const CONST_TERMS: usize = 4;

/// `res[j][i] = sum_{u + v = j + offset} a[u][i] * b[v]` for every limb of
/// every column of `res`, `b` one column of degree 1, added to `res` when `accumulate`. Limbs without a
/// term are zero, or unchanged when accumulating.
pub(crate) fn convolution_by_const<'a, RT: GpuRuntime>(
    res: impl Into<Span<'a>>,
    a: impl Into<Span<'a>>,
    b: &Column,
    offset: usize,
    accumulate: bool,
) {
    let (res, a) = (res.into(), a.into());
    let (cols, res_step, a_step) = (res.count, res.step, a.step);
    assert!(a.count == cols, "constant products between different column counts");
    let (res, a) = (res.first, a.first);
    assert!(res.words == 2 && a.words == 1 && b.words == 1);
    if res.size == 0 || res.n == 0 || cols == 0 {
        return;
    }
    let units = res.n * res.size * cols;
    launch_words!(
        RT, W, if accumulate { Label::CnvByConstAdd } else { Label::CnvByConst }, units * (16 + 16 * a.size.min(b.size)), by_const_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a.binding => W,
            b.binding => W,
        ];
        [
            res.n as u32,
            res.size as u32,
            cols as u32,
            res.base,
            res_step,
            res.stride,
            a.base,
            a_step,
            a.stride,
            a.size as u32,
            b.base,
            b.stride,
            b.size as u32,
            offset.min(a.size + b.size) as u32,
        ];
        [accumulate]
    );
}
