//! Signed permutations of the coefficients: automorphisms, rotations, and the
//! maps between the conjugate-invariant ring and the standard one.

use cubecl::prelude::*;

#[cfg(feature = "enable-core")]
use super::Columns;
use super::Span;
use crate::runtime::{Binding, GpuRuntime, Label, Word, launch_words};

/// A signed permutation, as the gather each output coefficient performs.
#[derive(Clone, Copy)]
pub(crate) enum Map {
    /// `X -> X^p` on `Z[X]/(X^n + 1)`.
    Automorphism { p: i64 },
    /// Multiplication by `X^p` on `Z[X]/(X^n + 1)`.
    Rotation { p: i64 },
    /// `X -> X^p` on the conjugate-invariant ring of degree `n`.
    AutomorphismCI { p: i64 },
}

/// Inverse of the odd `p` modulo the power of two `modulus`.
fn inverse_odd(p: i64, modulus: u64) -> u32 {
    let p = (p as u64) & (modulus - 1);
    // Newton iteration doubles the number of correct low bits each step.
    let mut inv = p;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    }
    (inv & (modulus - 1)) as u32
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn permute_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    n: u32,
    limbs: u32,
    cols: u32,
    words: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    a_base: u32,
    a_cols: u32,
    a_step: u32,
    a_stride: u32,
    a_size: u32,
    mul: u32,
    add: u32,
    invariant: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * limbs * cols {
        // The columns of a limb follow each other.
        let block = pos / n;
        let t = pos - block * n;
        let mut limb = block;
        let mut col = 0u32;
        if cols != 1u32 {
            limb = block / cols;
            col = block - limb * cols;
        }
        // `index` is the source coefficient, `negate` its sign, `zero` a hole.
        let mut index = 0u32;
        let mut negate = false;
        let mut zero = limb >= a_size || col >= a_cols;
        if invariant == 0u32 {
            // Output `t` reads input `s mod n`, negated when `s` wraps past `n`.
            let s = (t * mul + add) & (2u32 * n - 1u32);
            index = s & (n - 1u32);
            negate = s >= n;
        } else {
            // The same gather on the ambient vector
            // `[a_0, .., a_{n-1}, 0, -a_{n-1}, .., -a_1]` of degree `2n`.
            let s = (t * mul) & (4u32 * n - 1u32);
            let ambient = s & (2u32 * n - 1u32);
            negate = s >= 2u32 * n;
            if ambient < n {
                index = ambient;
            } else if ambient > n {
                index = 2u32 * n - ambient;
                negate = !negate;
            } else {
                zero = true;
            }
        }
        let mut lo = W::of(0u32);
        let mut hi = W::of(0u32);
        if !zero {
            let src = a_base + col * a_step + limb * a_stride + index * words;
            lo = a[src as usize];
            if words == 2u32 {
                hi = a[(src + 1u32) as usize];
            }
            if negate {
                hi = W::of(0u32) - hi;
                if lo != W::of(0u32) {
                    hi -= W::of(1u32);
                }
                lo = W::of(0u32) - lo;
            }
        }
        let dst = res_base + col * res_step + limb * res_stride + t * words;
        res[dst as usize] = lo;
        if words == 2u32 {
            res[(dst + 1u32) as usize] = hi;
        }
    }
}

/// Writes every limb of every column of `res` with the image of `a` under `map`;
/// limbs and columns past `a`'s are zero. `res` and `a` must not overlap.
pub(crate) fn permute<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, a: impl Into<Span<'a>>, map: Map) {
    let (res_columns, a_columns) = (res.into(), a.into());
    let (res, a, cols) = (res_columns.first, a_columns.first, res_columns.count);
    assert!(res.n == a.n, "permutation between different degrees");
    assert!(res.words == a.words, "permutation between different word widths");
    if res.size == 0 || res.n == 0 || cols == 0 {
        return;
    }
    let n = res.n as u64;
    let (mul, add, invariant) = match map {
        Map::Automorphism { p } => (inverse_odd(p, 2 * n), 0u32, 0u32),
        Map::Rotation { p } => (1u32, ((-(p as i128)).rem_euclid(2 * n as i128)) as u32, 0u32),
        Map::AutomorphismCI { p } => (inverse_odd(p, 4 * n), 0u32, 1u32),
    };
    let units = res.n * res.size * cols;
    launch_words!(
        RT, W, if res.words == 2 { Label::BigPermute } else { Label::ZnxPermute }, units * 16 * res.words as usize, permute_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a.binding => W,
        ];
        [
            res.n as u32,
            res.size as u32,
            cols as u32,
            res.words,
            res.base,
            res_columns.step,
            res.stride,
            a.base,
            a_columns.count as u32,
            a_columns.step,
            a.stride,
            a.size as u32,
            mul,
            add,
            invariant,
        ];
        []
    );
}

#[cfg(feature = "enable-core")]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn unroll_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    rows: u32,
    n: u32,
    cols: u32,
    limbs: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    a_size: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < rows * n * cols * limbs {
        let column = pos / rows;
        let row = pos - column * rows;
        let limb = column / (n * cols);
        let column = column - limb * n * cols;
        let source = column / n;
        // Coefficient `t` of `X^-row * a` reads `a` at `t + row`, negated past `n`.
        let index = column - source * n + row;
        let mut value = W::of(0u32);
        if limb < a_size {
            value = a[(a_base + source * a_step + limb * a_stride + (index & (n - 1u32))) as usize];
            if index >= n {
                value = W::of(0u32) - value;
            }
        }
        res[(res_base + column * res_step + limb * res_stride + row) as usize] = value;
    }
}

/// Coefficient `r` of column `c * n + t` of `res` = coefficient `t` of `X^-r * a[c]`, `n` the degree of `a`, zero past
/// its limbs. `res` has `n` columns per column of `a`, and at most `n` coefficients.
#[cfg(feature = "enable-core")]
pub(crate) fn unroll<RT: GpuRuntime>(res: &Columns, a: &Columns) {
    let (rows, n) = (res.first.n, a.first.n);
    assert!(res.first.words == 1 && a.first.words == 1, "an unrolling moves `i64` limbs");
    assert!(
        res.count == n * a.count && rows <= n,
        "an unrolling writes one column per coefficient"
    );
    let units = rows * res.count * res.first.size;
    if units == 0 {
        return;
    }
    launch_words!(
        RT, W, Label::ZnxPermute, units * 16, unroll_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.first.binding => W,
            a.first.binding => W,
        ];
        [
            rows as u32,
            n as u32,
            a.count as u32,
            res.first.size as u32,
            res.first.base,
            res.step,
            res.first.stride,
            a.first.base,
            a.step,
            a.first.stride,
            a.first.size as u32,
        ];
        []
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ci_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    res_n: u32,
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    a_size: u32,
    trace: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < res_n * limbs * cols {
        let block = pos / res_n;
        let t = pos - block * res_n;
        let mut limb = block;
        let mut col = 0u32;
        if cols != 1u32 {
            limb = block / cols;
            col = block - limb * cols;
        }
        let mut value = W::of(0u32);
        if limb < a_size {
            let src = a_base + col * a_step + limb * a_stride;
            if trace == 0u32 {
                // `res` has degree `2n`: `[a_0, .., a_{n-1}, 0, -a_{n-1}, .., -a_1]`.
                let n = res_n / 2u32;
                if t < n {
                    value = a[(src + t) as usize];
                } else if t > n {
                    value = W::of(0u32) - a[(src + res_n - t) as usize];
                }
            } else {
                // `a` has degree `2n`: `res_0 = 2 a_0`, `res_t = a_t - a_{2n-t}`.
                if t == 0u32 {
                    value = a[src as usize] + a[src as usize];
                } else {
                    value = a[(src + t) as usize] - a[(src + 2u32 * res_n - t) as usize];
                }
            }
        }
        res[(res_base + col * res_step + limb * res_stride + t) as usize] = value;
    }
}

fn ci_map<RT: GpuRuntime>(res_columns: Span<'_>, a_columns: Span<'_>, trace: u32) {
    let (res, a, cols) = (res_columns.first, a_columns.first, res_columns.count);
    assert!(res.words == 1 && a.words == 1, "the ring maps act on `i64` limbs");
    assert!(cols == a_columns.count, "ring map between different column counts");
    if res.size == 0 || res.n == 0 || cols == 0 {
        return;
    }
    let units = res.n * res.size * cols;
    launch_words!(
        RT, W, Label::ZnxRingMap, units * 16, ci_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            a.binding => W,
        ];
        [
            res.n as u32,
            res.size as u32,
            cols as u32,
            res.base,
            res_columns.step,
            res.stride,
            a.base,
            a_columns.step,
            a.stride,
            a.size as u32,
            trace,
        ];
        []
    );
}

/// Embeds every column of a conjugate-invariant `a` of degree `n` into the standard ring of degree `2n`.
pub(crate) fn ci_embed<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, a: impl Into<Span<'a>>) {
    ci_map::<RT>(res.into(), a.into(), 0);
}

/// Traces every column of a standard `a` of degree `2n` down to the conjugate-invariant ring of degree `n`.
pub(crate) fn ci_trace<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, a: impl Into<Span<'a>>) {
    ci_map::<RT>(res.into(), a.into(), 1);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn move_kernel<W: Word>(
    res: &mut [W],
    tmp: &mut [W],
    limb_words: u32,
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_step: u32,
    res_stride: u32,
    // The result loses what it held: `i64` limbs only.
    #[comptime] minus: bool,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < limb_words * limbs * cols {
        let block = pos / limb_words;
        let word = pos - block * limb_words;
        let mut limb = block;
        let mut col = 0u32;
        if cols != 1u32 {
            limb = block / cols;
            col = block - limb * cols;
        }
        let dst = (res_base + col * res_step + limb * res_stride + word) as usize;
        let mut value = tmp[pos as usize];
        if comptime!(minus) {
            value -= res[dst];
        }
        res[dst] = value;
        tmp[pos as usize] = W::of(0u32);
    }
}

/// `res = tmp`, or `res = tmp - res` with `minus`, `tmp` being a dense
/// temporary of `res`'s shape from word 0 of its storage, each of its words
/// zeroed once read.
pub(crate) fn move_from_temp<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, tmp: &Binding, minus: bool) {
    let Span {
        first: res,
        count: cols,
        step,
    } = res.into();
    assert!(!minus || res.words == 1, "a difference is taken on `i64` limbs");
    let limb_words = res.n * res.words as usize;
    if res.size == 0 || limb_words == 0 || cols == 0 {
        return;
    }
    let units = limb_words * res.size * cols;
    launch_words!(
        RT, W, Label::ZnxMove, units * 24, move_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            tmp => W,
        ];
        [
            limb_words as u32,
            res.size as u32,
            cols as u32,
            res.base,
            step,
            res.stride,
        ];
        [minus]
    );
}

/// The limbs of a column one thread moves per launch of [`lift_limbs`].
const LIMBS_PER_LIFT: usize = 1 << 17;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lift_kernel<W: Word>(
    res: &mut [W],
    n: u32,
    cols: u32,
    base: u32,
    step: u32,
    stride: u32,
    kept: u32,
    steps: u32,
    start: u32,
    end: u32,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < n * cols {
        let col = unit / n;
        let first = base + col * step + (unit - col * n);
        for limb in start..end {
            let mut value = W::of(0u32);
            if limb < kept {
                value = res[(first + (limb + steps) * stride) as usize];
            }
            res[(first + limb * stride) as usize] = value;
        }
    }
}

/// Moves every limb of every column of `res` `steps` places towards the first, in place, and zeroes those left behind.
pub(crate) fn lift_limbs<'a, RT: GpuRuntime>(res: impl Into<Span<'a>>, steps: usize) {
    let Span {
        first: res,
        count: cols,
        step,
    } = res.into();
    assert!(res.words == 1, "a lift moves `i64` limbs");
    if res.size == 0 || res.n == 0 || cols == 0 || steps == 0 {
        return;
    }
    let kept = res.size.saturating_sub(steps);
    let units = res.n * cols;
    // A limb is read before the launch, or the step of the loop, that overwrites it.
    for start in (0..res.size).step_by(LIMBS_PER_LIFT) {
        let end = res.size.min(start + LIMBS_PER_LIFT);
        launch_words!(
            RT, W, Label::ZnxLift, units * (end - start) * 16, lift_kernel::<W>, (units, RT::GROUP, RT::GROUP);
            [
                res.binding => W,
            ];
            [
                res.n as u32,
                cols as u32,
                res.base,
                step,
                res.stride,
                kept as u32,
                steps.min(res.size) as u32,
                start as u32,
                end as u32,
            ];
            []
        );
    }
}
