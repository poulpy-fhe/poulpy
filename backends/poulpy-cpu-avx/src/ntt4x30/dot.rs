//! The AVX2 kernels of the convolutions and their sums, which reduce each output once. All inputs are in the packed
//! layout.
use poulpy_cpu_portable::kernels::{
    SendPtr,
    ntt4x30::fused::{CENTERED_TERMS, LAZY, Term, check_dense, spans},
};
use poulpy_hal::execution::TaskExecutor;
use std::arch::x86_64::*;

use super::arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, canonical, cond_sub};
type V = __m256i;

#[inline(always)]
unsafe fn load(q: &[u64; 4]) -> V {
    unsafe { _mm256_loadu_si256(q.as_ptr().cast()) }
}
#[inline(always)]
unsafe fn pack(x: V, y: V) -> V {
    unsafe {
        let r = |z| canonical(z, load(&Q_VEC), load(&BARRETT_MU), load(&POW32));
        let v = _mm256_blend_epi32::<0xaa>(r(x), _mm256_slli_epi64::<32>(r(y)));
        _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))
    }
}
/// Limb `k` of `res[res_col]` gets `Σ_t a_t ⊛ b_t` at limb `k`, plus its old value with `ACC`, and 0 past
/// every term's product. With `PAIR` each operand is the sum of its two columns. Limbs, offsets and
/// zeroed limbs follow the reference convolution term by term.
///
/// # Safety
/// `res` holds `res_cols * res_size` limbs of `4 * n` words and no other thread writes them.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sum<E: TaskExecutor, const PAIR: bool, const ACC: bool>(
    n: usize,
    res: SendPtr<u32>,
    res_cols: usize,
    res_col: usize,
    res_size: usize,
    cnv_offset: usize,
    terms: &[Term],
) {
    spans::<E>(n / 8, |g| unsafe {
        let (q, mu, pow) = (load(&Q_VEC), load(&BARRETT_MU), load(&POW32));
        let read = |s: &[u32], i: usize| _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
        let operand = |s0: &[u32], s1: &[u32], i: usize| {
            if PAIR {
                cond_sub(_mm256_add_epi64(read(s0, i), read(s1, i)), q)
            } else {
                read(s0, i)
            }
        };
        for k in 0..res_size {
            let dst = res.get().add((k * res_cols + res_col) * 4 * n + 32 * g);
            let mut acc = [_mm256_setzero_si256(); 8];
            if ACC {
                for (c, z) in acc.iter_mut().enumerate() {
                    *z = _mm256_cvtepu32_epi64(_mm_loadu_si128(dst.add(4 * c).cast()));
                }
            }
            let mut lazy = 0;
            for t in terms {
                if t.a_size == 0 || t.b_size == 0 {
                    continue;
                }
                let bound = t.a_size + t.b_size - 1;
                let offset = cnv_offset.min(bound);
                if k >= res_size.min(bound - offset) {
                    continue;
                }
                let k_abs = k + offset;
                let j_min = k_abs.saturating_sub(t.a_size - 1);
                let j_max = (k_abs + 1).min(t.b_size);
                let (a_start, b_start) = (k_abs + 1 - j_max, t.b_size - j_max);
                let (src, key) = t.read.block::<8>(g);
                let slots: [usize; 8] = std::array::from_fn(|c| 32 * src * t.b_size + 4 * t.lanes[key][c] as usize);
                for row in 0..j_max - j_min {
                    let a_row = (g * t.a_size + a_start + row) * 32;
                    let b_row = (b_start + row) * 32;
                    for (c, z) in acc.iter_mut().enumerate() {
                        let x = operand(t.a0, t.a1, a_row + 4 * c);
                        let y = operand(t.b0, t.b1, slots[c] + b_row);
                        *z = _mm256_add_epi64(*z, _mm256_mul_epu32(x, y));
                    }
                    lazy += 1;
                    if lazy == LAZY {
                        for z in acc.iter_mut() {
                            *z = canonical(*z, q, mu, pow);
                        }
                        lazy = 0;
                    }
                }
            }
            for p in 0..4 {
                _mm256_storeu_si256(dst.add(8 * p).cast(), pack(acc[2 * p], acc[2 * p + 1]));
            }
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn diag<const T: usize>(
    n: usize,
    o: usize,
    cols: usize,
    col: usize,
    dst: *mut u32,
    g: usize,
    inputs: &[(&[u32], &[u32]); 4],
    at: &[[usize; 8]; 4],
) {
    unsafe {
        const { assert!(T <= LAZY) };
        // A group holds eight coefficients; `at` locates the right operand's.
        // Distinct output groups, sizes checked by the fused driver.
        let read = |s: &[u32], i| _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
        for k in 0..o {
            let z = dst.add(4 * n * (k * cols + col));
            for i in 0..4 {
                let mut a = _mm256_setzero_si256();
                let mut b = a;
                for t in 0..T {
                    let l = (g * o + k) * 32 + 8 * i;
                    let (x, y) = inputs[t];
                    a = _mm256_add_epi64(a, _mm256_mul_epu32(read(x, l), read(y, at[t][2 * i])));
                    b = _mm256_add_epi64(b, _mm256_mul_epu32(read(x, l + 4), read(y, at[t][2 * i + 1])));
                }
                _mm256_storeu_si256(z.add(8 * i).cast(), pack(a, b));
            }
        }
    }
}

/// Expand four coefficients per row. Pairwise sums are reduced before centering.
#[inline(always)]
unsafe fn fill<const PAIR: bool>(
    dst: &mut [[V; 4]; CENTERED_TERMS],
    x: &[u32],
    y: &[u32],
    count: usize,
    group: usize,
    off: usize,
) {
    unsafe {
        let q = _mm256_setr_epi32(
            Q_VEC[0] as i32,
            Q_VEC[1] as i32,
            Q_VEC[2] as i32,
            Q_VEC[3] as i32,
            Q_VEC[0] as i32,
            Q_VEC[1] as i32,
            Q_VEC[2] as i32,
            Q_VEC[3] as i32,
        );
        for (j, row) in dst.iter_mut().enumerate().take(count) {
            for p in 0..2 {
                let idx = (group * count + j) * 32 + off + 8 * p;
                let mut v = _mm256_loadu_si256(x.as_ptr().add(idx).cast());
                if PAIR {
                    v = _mm256_add_epi32(v, _mm256_loadu_si256(y.as_ptr().add(idx).cast()));
                    v = _mm256_min_epu32(v, _mm256_sub_epi32(v, q));
                }
                v = _mm256_sub_epi32(v, _mm256_and_si256(q, _mm256_cmpgt_epi32(v, _mm256_srli_epi32::<1>(q))));
                row[p * 2] = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
                row[p * 2 + 1] = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v));
            }
        }
    }
}
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv4<const PAIR: bool>(
    n: usize,
    rcols: usize,
    min_size: usize,
    offset: usize,
    group: usize,
    off: usize,
    a0: &[u32],
    a1: &[u32],
    al: usize,
    b0: &[u32],
    b1: &[u32],
    bl: usize,
    dst: *mut u32,
) {
    unsafe {
        let mut x = [[_mm256_setzero_si256(); 4]; CENTERED_TERMS];
        let mut y = x;
        fill::<PAIR>(&mut x, a0, a1, al, group, off);
        fill::<PAIR>(&mut y, b0, b1, bl, group, off);
        let bias = _mm256_slli_epi64::<33>(load(&Q_VEC));
        for k in 0..min_size {
            let end = (k + offset + 1).min(bl);
            let start = (k + offset + 1).saturating_sub(al);
            let l = k + offset + 1 - end;
            let r = bl - end;
            // At most CENTERED_TERMS centred products, so the biased sum stays within u64.
            let mut z = [bias; 4];
            for i in 0..end - start {
                for (h, zh) in z.iter_mut().enumerate() {
                    let a = x.get_unchecked(l + i)[h];
                    let b = y.get_unchecked(r + i)[h];
                    *zh = _mm256_add_epi64(*zh, _mm256_mul_epi32(a, b));
                }
            }
            let ptr = dst.add(k * rcols * 4 * n + group * 32 + off);
            _mm256_storeu_si256(ptr.cast(), pack(z[0], z[1]));
            _mm256_storeu_si256(ptr.add(8).cast(), pack(z[2], z[3]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dense<E: TaskExecutor, const PAIR: bool>(
    n: usize,
    rcols: usize,
    col: usize,
    min_size: usize,
    offset: usize,
    a0: &[u32],
    a1: &[u32],
    al: usize,
    b0: &[u32],
    b1: &[u32],
    bl: usize,
    out: &mut [u32],
) {
    check_dense(n, rcols, col, min_size, offset, a0, a1, al, b0, b1, bl, out);
    let dst = SendPtr::new(out.as_mut_ptr());
    // SAFETY: `check_dense` bounds the operands and the output, the groups are disjoint, and the right operand is
    // stored in reverse limb order.
    spans::<E>(n / 8, |g| unsafe {
        let ptr = dst.get().add(col * 4 * n);
        for off in [0, 16] {
            conv4::<PAIR>(n, rcols, min_size, offset, g, off, a0, a1, al, b0, b1, bl, ptr);
        }
    });
}

/// [`pack`] of residues already canonical.
#[inline(always)]
unsafe fn interleave(x: V, y: V) -> V {
    unsafe {
        let v = _mm256_blend_epi32::<0xaa>(x, _mm256_slli_epi64::<32>(y));
        _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))
    }
}

/// Limb `t` of the square of the centred rows `x` of `al` limbs, biased as in [`conv4`]: each pair of limbs `i < j`
/// of the limb once, doubled, and the middle limb once when `t` is even. That is the sum [`conv4`] takes over every
/// ordered pair, so the same integer.
///
/// # Safety
/// `t + 1 < 2 * al` and `al <= CENTERED_TERMS`.
#[inline(always)]
unsafe fn square_limb(x: &[[V; 4]; CENTERED_TERMS], al: usize, t: usize, bias: V) -> [V; 4] {
    unsafe {
        let mut z = [_mm256_setzero_si256(); 4];
        // i < t - i, both below `al`.
        for i in (t + 1).saturating_sub(al)..t.div_ceil(2) {
            let (u, v) = (x.get_unchecked(i), x.get_unchecked(t - i));
            for (h, zh) in z.iter_mut().enumerate() {
                *zh = _mm256_add_epi64(*zh, _mm256_mul_epi32(u[h], v[h]));
            }
        }
        for zh in z.iter_mut() {
            *zh = _mm256_add_epi64(_mm256_add_epi64(*zh, *zh), bias);
        }
        if t.is_multiple_of(2) {
            let m = x.get_unchecked(t / 2);
            for (h, zh) in z.iter_mut().enumerate() {
                *zh = _mm256_add_epi64(*zh, _mm256_mul_epi32(m[h], m[h]));
            }
        }
        z
    }
}

/// [`square`] on four coefficients of one group.
///
/// # Safety
/// The shapes [`square`] checks; no other thread writes these coefficients.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn square4(
    n: usize,
    o: usize,
    offset: usize,
    group: usize,
    off: usize,
    x0: &[u32],
    x1: &[u32],
    al: usize,
    diag: *mut u32,
    dcols: usize,
    cross: *mut u32,
    ccols: usize,
) {
    unsafe {
        let mut a = [[_mm256_setzero_si256(); 4]; CENTERED_TERMS];
        let mut b = a;
        let mut s = a;
        fill::<false>(&mut a, x0, x0, al, group, off);
        fill::<false>(&mut b, x1, x1, al, group, off);
        fill::<true>(&mut s, x0, x1, al, group, off);
        let (q, mu, pow) = (load(&Q_VEC), load(&BARRETT_MU), load(&POW32));
        let bias = _mm256_slli_epi64::<33>(q);
        let reduce = |z: [V; 4]| z.map(|z| canonical(z, q, mu, pow));
        let at = |base: *mut u32, cols: usize, col: usize, k: usize| base.add((k * cols + col) * 4 * n + group * 32 + off);
        let store = |p: *mut u32, c: [V; 4]| {
            _mm256_storeu_si256(p.cast(), interleave(c[0], c[1]));
            _mm256_storeu_si256(p.add(8).cast(), interleave(c[2], c[3]));
        };
        for k in 0..o {
            let t = k + offset;
            let zero = [_mm256_setzero_si256(); 4];
            // Limbs at and past `2 * al - 1` lie beyond the product: zero, as the reference writes them.
            let (d0, d2, ds) = if t + 1 < 2 * al {
                (
                    reduce(square_limb(&a, al, t, bias)),
                    reduce(square_limb(&b, al, t, bias)),
                    reduce(square_limb(&s, al, t, bias)),
                )
            } else {
                (zero, zero, zero)
            };
            // (s^2 - d0 - d2) mod q, the reference's two subtractions of canonical residues.
            let c: [V; 4] = std::array::from_fn(|h| {
                let x = cond_sub(_mm256_sub_epi64(_mm256_add_epi64(ds[h], q), d0[h]), q);
                cond_sub(_mm256_sub_epi64(_mm256_add_epi64(x, q), d2[h]), q)
            });
            store(at(diag, dcols, 0, k), d0);
            store(at(diag, dcols, 1, k), d2);
            store(at(cross, ccols, 0, k), c);
        }
    }
}

/// The columns of the square of the two-column operand whose left form holds `x0` and `x1`, `al` limbs each: `x0 ⊛ x0`
/// and `x1 ⊛ x1` into columns 0 and 1 of `diag`, and `(x0 + x1) ⊛ (x0 + x1)` less both into column 0 of `cross`, from
/// limb `offset` of the product over `o` limbs, zero past the product. Those are the reference's convolutions and
/// subtractions; each square takes each pair of limbs once, about half the products.
#[allow(clippy::too_many_arguments)]
pub(super) fn square<E: TaskExecutor>(
    n: usize,
    o: usize,
    offset: usize,
    x0: &[u32],
    x1: &[u32],
    al: usize,
    diag: &mut [u32],
    dcols: usize,
    cross: &mut [u32],
    ccols: usize,
) {
    let holds = |len: usize, words: usize| words.checked_mul(4 * n).is_some_and(|w| len >= w);
    assert!(
        n.is_multiple_of(8)
            && (1..=CENTERED_TERMS).contains(&al)
            && dcols >= 2
            && ccols >= 1
            && holds(x0.len(), al)
            && holds(x1.len(), al)
            && dcols.checked_mul(o).is_some_and(|w| holds(diag.len(), w))
            && ccols.checked_mul(o).is_some_and(|w| holds(cross.len(), w)),
        "square: the operands do not hold the kernel's shape"
    );
    let (d, c) = (SendPtr::new(diag.as_mut_ptr()), SendPtr::new(cross.as_mut_ptr()));
    // SAFETY: the assertion bounds the operands and outputs, and the groups are disjoint.
    spans::<E>(n / 8, |g| unsafe {
        for off in [0, 16] {
            square4(n, o, offset, g, off, x0, x1, al, d.get(), dcols, c.get(), ccols);
        }
    });
}
