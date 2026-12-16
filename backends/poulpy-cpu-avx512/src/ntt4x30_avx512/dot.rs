//! The AVX-512 kernels of the convolutions and their sums, which reduce each output once, two coefficients per
//! register. All inputs are in the packed layout.
use poulpy_cpu_portable::kernels::{
    SendPtr,
    ntt4x30::fused::{CENTERED_TERMS, LAZY, Term, spans},
};
use poulpy_hal::execution::TaskExecutor;
use std::arch::x86_64::*;

use super::arithmetic_avx512::{BARRETT_MU, POW32, Q_VEC, canonical, cond_sub_512};
type Z = __m512i;

/// The four lanes of `q` in both halves.
#[inline(always)]
unsafe fn quad(q: &[u64; 4]) -> Z {
    unsafe { _mm512_broadcast_i64x4(_mm256_loadu_si256(q.as_ptr().cast())) }
}
/// The canonical residues of `x` and `y`, two coefficients each, packed as four coefficients.
#[inline(always)]
unsafe fn pack(x: Z, y: Z) -> Z {
    unsafe {
        let r = |z| canonical(z, quad(&Q_VEC), quad(&BARRETT_MU), quad(&POW32));
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        _mm512_permutex2var_epi32(r(x), even, r(y))
    }
}
/// The two coefficients at `s[i..i + 8]`, widened.
#[inline(always)]
unsafe fn wide(s: &[u32], i: usize) -> Z {
    unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(s.as_ptr().add(i).cast())) }
}
/// The coefficients at `s[i..i + 4]` and `s[j..j + 4]`, widened.
#[inline(always)]
unsafe fn gather(s: &[u32], i: usize, j: usize) -> Z {
    unsafe {
        let p = s.as_ptr();
        _mm512_cvtepu32_epi64(_mm256_set_m128i(
            _mm_loadu_si128(p.add(j).cast()),
            _mm_loadu_si128(p.add(i).cast()),
        ))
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
        let (q, mu, pow) = (quad(&Q_VEC), quad(&BARRETT_MU), quad(&POW32));
        let pair = |s0: &[u32], s1: &[u32], i: usize, j: usize| {
            if PAIR {
                cond_sub_512(_mm512_add_epi64(gather(s0, i, j), gather(s1, i, j)), q)
            } else {
                gather(s0, i, j)
            }
        };
        for k in 0..res_size {
            let dst = res.get().add((k * res_cols + res_col) * 4 * n + 32 * g);
            let mut acc = [_mm512_setzero_si512(); 4];
            if ACC {
                for (c, z) in acc.iter_mut().enumerate() {
                    *z = _mm512_cvtepu32_epi64(_mm256_loadu_si256(dst.add(8 * c).cast()));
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
                        let x = pair(t.a0, t.a1, a_row + 8 * c, a_row + 8 * c + 4);
                        let y = pair(t.b0, t.b1, slots[2 * c] + b_row, slots[2 * c + 1] + b_row);
                        *z = _mm512_add_epi64(*z, _mm512_mul_epu32(x, y));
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
            for p in 0..2 {
                _mm512_storeu_si512(dst.add(16 * p).cast(), pack(acc[2 * p], acc[2 * p + 1]));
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
        for k in 0..o {
            let z = dst.add(4 * n * (k * cols + col));
            let l = (g * o + k) * 32;
            let mut acc = [_mm512_setzero_si512(); 4];
            for (t, &(x, y)) in inputs.iter().enumerate().take(T) {
                for (i, a) in acc.iter_mut().enumerate() {
                    let b = gather(y, at[t][2 * i], at[t][2 * i + 1]);
                    *a = _mm512_add_epi64(*a, _mm512_mul_epu32(wide(x, l + 8 * i), b));
                }
            }
            for p in 0..2 {
                _mm512_storeu_si512(z.add(16 * p).cast(), pack(acc[2 * p], acc[2 * p + 1]));
            }
        }
    }
}

/// Expand the eight coefficients of `group` per row, centred. Pairwise sums are reduced before centering.
#[inline(always)]
unsafe fn fill<const PAIR: bool>(dst: &mut [[Z; 4]; CENTERED_TERMS], x: &[u32], y: &[u32], count: usize, group: usize) {
    unsafe {
        let q = _mm512_broadcast_i32x4(_mm_setr_epi32(
            Q_VEC[0] as i32,
            Q_VEC[1] as i32,
            Q_VEC[2] as i32,
            Q_VEC[3] as i32,
        ));
        for (j, row) in dst.iter_mut().enumerate().take(count) {
            for p in 0..2 {
                let idx = (group * count + j) * 32 + 16 * p;
                let mut v = _mm512_loadu_si512(x.as_ptr().add(idx).cast());
                if PAIR {
                    v = _mm512_add_epi32(v, _mm512_loadu_si512(y.as_ptr().add(idx).cast()));
                    v = _mm512_min_epu32(v, _mm512_sub_epi32(v, q));
                }
                v = _mm512_mask_sub_epi32(v, _mm512_cmpgt_epu32_mask(v, _mm512_srli_epi32::<1>(q)), v, q);
                row[2 * p] = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v));
                row[2 * p + 1] = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(v));
            }
        }
    }
}
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv8<const PAIR: bool>(
    n: usize,
    rcols: usize,
    min_size: usize,
    offset: usize,
    group: usize,
    a0: &[u32],
    a1: &[u32],
    al: usize,
    b0: &[u32],
    b1: &[u32],
    bl: usize,
    dst: *mut u32,
) {
    unsafe {
        let mut x = [[_mm512_setzero_si512(); 4]; CENTERED_TERMS];
        let mut y = x;
        fill::<PAIR>(&mut x, a0, a1, al, group);
        fill::<PAIR>(&mut y, b0, b1, bl, group);
        let bias = _mm512_slli_epi64::<33>(quad(&Q_VEC));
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
                    *zh = _mm512_add_epi64(*zh, _mm512_mul_epi32(a, b));
                }
            }
            let ptr = dst.add(k * rcols * 4 * n + group * 32);
            _mm512_storeu_si512(ptr.cast(), pack(z[0], z[1]));
            _mm512_storeu_si512(ptr.add(16).cast(), pack(z[2], z[3]));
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
    assert!(
        n.is_multiple_of(8)
            && col < rcols
            && al <= CENTERED_TERMS
            && bl <= CENTERED_TERMS
            && min_size > 0
            && offset + min_size < al + bl
    );
    assert!(a0.len() >= 4 * n * al && a1.len() >= 4 * n * al && b0.len() >= 4 * n * bl && b1.len() >= 4 * n * bl);
    assert!(out.len() >= 4 * n * rcols * min_size);
    let dst = SendPtr::new(out.as_mut_ptr());
    // Output groups are disjoint. The checked slices hold 32*u32
    // per limb of each group. RHS limb order is already reversed.
    spans::<E>(n / 8, |g| unsafe {
        conv8::<PAIR>(
            n,
            rcols,
            min_size,
            offset,
            g,
            a0,
            a1,
            al,
            b0,
            b1,
            bl,
            dst.get().add(col * 4 * n),
        );
    });
}
