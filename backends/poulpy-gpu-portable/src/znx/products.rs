//! Coefficient-domain products and sums into big values: `i64 * i64 -> i128`.

use cubecl::prelude::*;

use super::Column;
use crate::runtime::{Binding, GpuRuntime, Label, launch};

/// High 64 bits of the signed product `x * y`.
#[cube]
fn mul_hi_signed(x: u64, y: u64) -> u64 {
    let mask = 0xFFFF_FFFFu64;
    let x0 = x & mask;
    let x1 = x >> 32u64;
    let y0 = y & mask;
    let y1 = y >> 32u64;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let middle = (p00 >> 32u64) + (p01 & mask) + (p10 & mask);
    let mut hi = p11 + (p01 >> 32u64) + (p10 >> 32u64) + (middle >> 32u64);
    // Signed correction of the unsigned product.
    if (x >> 63u64) != 0u64 {
        hi -= y;
    }
    if (y >> 63u64) != 0u64 {
        hi -= x;
    }
    hi
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scalar_product_kernel(
    res: &mut [u64],
    a: &[u64],
    b: &[u64],
    n: u32,
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    a_base: u32,
    a_stride: u32,
    b_base: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs {
        let limb = pos / n;
        let i = pos - limb * n;
        let x = a[(a_base + limb * a_stride + i) as usize];
        let y = b[(b_base + i) as usize];
        let index = res_base + limb * res_stride + 2u32 * i;
        res[index as usize] = x * y;
        res[(index + 1u32) as usize] = mul_hi_signed(x, y);
    }
}

/// `res[j][i] = a[j][i] * b[i]` for the first `a.n` coefficients of every limb of `res`.
pub(crate) fn scalar_product<RT: GpuRuntime>(res: &Column, a: &Column, b: &Binding, b_base: u32) {
    assert!(res.words == 2 && a.words == 1);
    if res.size == 0 || a.n == 0 {
        return;
    }
    let units = a.n * res.size;
    launch!(
        RT, Label::BigScalarProduct, units * 32, scalar_product_kernel, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => u64,
            a.binding => u64,
            b => u64,
        ];
        [
            a.n as u32,
            res.size as u32,
            res.base,
            res.stride,
            a.base,
            a.stride,
            b_base,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn col_weighted_sum_kernel(
    res: &mut [u64],
    a: &[u64],
    weights: &[u64],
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
        let mut lo = 0u64;
        let mut hi = 0u64;
        if i < coeffs {
            for c in 0..cols {
                let x = a[(a_base + limb * a_stride + c * a_col_stride + i) as usize];
                let w = weights[(weights_base + c) as usize];
                let p_lo = x * w;
                let sum = lo + p_lo;
                hi += mul_hi_signed(x, w);
                if sum < lo {
                    hi += 1u64;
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
    launch!(
        RT, Label::BigColWeightedSum, units * 16 + coeffs * res.size * cols * 8, col_weighted_sum_kernel, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => u64,
            a_col0.binding => u64,
            weights => u64,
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
fn inner_sum_kernel(
    res: &mut [u64],
    a: &[u64],
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    res_coeff: u32,
    a_base: u32,
    a_stride: u32,
    a_n: u32,
) {
    let limb = ABSOLUTE_POS as u32;
    if limb < limbs {
        let mut lo = 0u64;
        let mut hi = 0u64;
        let src = a_base + limb * a_stride;
        for i in 0..a_n {
            let x_lo = a[(src + 2u32 * i) as usize];
            let sum = lo + x_lo;
            hi += a[(src + 2u32 * i + 1u32) as usize];
            if sum < lo {
                hi += 1u64;
            }
            lo = sum;
        }
        let index = res_base + limb * res_stride + 2u32 * res_coeff;
        res[index as usize] = lo;
        res[(index + 1u32) as usize] = hi;
    }
}

/// `res[j][res_coeff] = sum_i a[j][i]` for every limb of `res`.
pub(crate) fn inner_sum<RT: GpuRuntime>(res: &Column, res_coeff: usize, a: &Column) {
    assert!(res.words == 2 && a.words == 2);
    if res.size == 0 {
        return;
    }
    launch!(
        RT, Label::BigInnerSum, res.size * (a.n + 1) * 16, inner_sum_kernel, (res.size, RT::GROUP, RT::GROUP);
        [
            res.binding => u64,
            a.binding => u64,
        ];
        [
            res.size as u32,
            res.base,
            res.stride,
            res_coeff as u32,
            a.base,
            a.stride,
            a.n as u32,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn by_const_kernel(
    res: &mut [u64],
    a: &[u64],
    b: &[u64],
    n: u32,
    limbs: u32,
    res_base: u32,
    res_stride: u32,
    a_base: u32,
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
    if pos < n * limbs {
        let limb = pos / n;
        let i = pos - limb * n;
        // Terms `a[top - v] * b[v]` for `v` in `first..end`.
        let top = limb + offset;
        let first = top + 1u32 - min(top + 1u32, a_size);
        let end = min(top + 1u32, b_size);
        let mut lo = 0u64;
        let mut hi = 0u64;
        for v in first..end {
            let x = a[(a_base + (top - v) * a_stride + i) as usize];
            let y = b[(b_base + v * b_stride) as usize];
            let sum = lo + x * y;
            hi += mul_hi_signed(x, y);
            if sum < lo {
                hi += 1u64;
            }
            lo = sum;
        }
        let index = res_base + limb * res_stride + 2u32 * i;
        if accumulate {
            let sum = lo + res[index as usize];
            hi += res[(index + 1u32) as usize];
            if sum < lo {
                hi += 1u64;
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
pub(crate) fn const_product(
    a: &[u64],
    b: &[u64],
    i: u32,
    top: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    b_base: u32,
    b_stride: u32,
    b_size: u32,
) -> (u64, u64) {
    let first = top + 1u32 - min(top + 1u32, a_size);
    let end = min(top + 1u32, b_size);
    let mut lo = 0u64;
    let mut hi = 0u64;
    for v in first..end {
        let x = a[(a_base + (top - v) * a_stride + i) as usize];
        let y = b[(b_base + v * b_stride) as usize];
        let sum = lo + x * y;
        hi += mul_hi_signed(x, y);
        if sum < lo {
            hi += 1u64;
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
pub(crate) fn const_term(
    a: &[u64],
    b: &[u64],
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
) -> (u64, u64) {
    // Coefficient `i` of `X^rotation * p` is that of `p` at `i - rotation` modulo `2n`, negated from `n` on.
    let mut at = i;
    let mut wrapped = 0u32;
    if comptime!(rotated) {
        let place = (i + 2u32 * n - rotation) & (2u32 * n - 1u32);
        wrapped = place & n;
        at = place & (n - 1u32);
    }
    let product = const_product(a, b, at, top, a_base, a_stride, a_size, b_base, b_stride, b_size);
    let mut lo = product.0;
    let mut hi = product.1;
    if comptime!(b_n == 2) {
        let half = n >> 1u32;
        let second = const_product(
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
                hi -= 1u64;
            }
            lo = difference;
        } else {
            let sum = lo + second.0;
            hi += second.1;
            if sum < lo {
                hi += 1u64;
            }
            lo = sum;
        }
    }
    if comptime!(rotated) {
        if wrapped != 0u32 {
            hi = 0u64 - hi;
            if lo != 0u64 {
                hi -= 1u64;
            }
            lo = 0u64 - lo;
        }
    }
    (lo, hi)
}

/// Most terms [`normalize_products`](super::normalize_products) takes: the kernel binds four
/// pairs of operand buffers. A combination of more terms takes the reference.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) const CONST_TERMS: usize = 4;

/// `res[j][i] = sum_{u + v = j + offset} a[u][i] * b[v]` for every limb of
/// `res`, `b` of degree 1, added to `res` when `accumulate`. Limbs without a
/// term are zero, or unchanged when accumulating.
pub(crate) fn convolution_by_const<RT: GpuRuntime>(res: &Column, a: &Column, b: &Column, offset: usize, accumulate: bool) {
    assert!(res.words == 2 && a.words == 1 && b.words == 1);
    if res.size == 0 || res.n == 0 {
        return;
    }
    let units = res.n * res.size;
    launch!(
        RT, if accumulate { Label::CnvByConstAdd } else { Label::CnvByConst }, units * (16 + 16 * a.size.min(b.size)), by_const_kernel, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => u64,
            a.binding => u64,
            b.binding => u64,
        ];
        [
            res.n as u32,
            res.size as u32,
            res.base,
            res.stride,
            a.base,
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
