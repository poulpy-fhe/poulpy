//! The split transform kernels of the AVX2 backend, one coefficient per register, its four lanes holding the value
//! for each of the four primes. Each radix-four block reads three twiddles, the same for every coefficient of its
//! quarters. The tables and the magnitude bounds checked by the build are those of
//! [`fused`](poulpy_cpu_portable::kernels::ntt4x30::fused).
use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::ntt4x30::fused::{SplitPlan, lift};

use super::arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, QM_HI, QM_LO, QM_MID, canonical};
type V = __m256i;
type W = [u64; 4];

#[inline(always)]
unsafe fn load(x: *const W) -> V {
    unsafe { _mm256_loadu_si256(x.cast()) }
}
#[inline(always)]
unsafe fn add(x: V, y: V) -> V {
    unsafe { _mm256_add_epi64(x, y) }
}
#[inline(always)]
unsafe fn sub(x: V, y: V) -> V {
    unsafe { _mm256_sub_epi64(x, y) }
}
// x = hi * 2^32 + lo with lo its signed low word, so the result lo * w + hi * (w * 2^32 mod q) is
// x * w mod q, within `mul_bound(|x|)` when x + 2^31 fits a signed lane.
#[inline(always)]
pub(super) unsafe fn mul(x: V, w: V) -> V {
    unsafe {
        let hi = _mm256_srli_epi64::<32>(add(x, _mm256_set1_epi64x(1 << 31)));
        // LLVM sometimes expands the high-half product into a general
        // four-lane 64-bit multiplication. Pin this to one instruction.
        let z: V;
        core::arch::asm!("vpmuldq {z}, {a}, {b}",z=lateout(ymm_reg)z,
            a=in(ymm_reg)hi,b=in(ymm_reg)_mm256_srli_epi64::<32>(w),options(pure,nomem,nostack,preserves_flags));
        add(_mm256_mul_epi32(x, w), z)
    }
}
// Signed high word times 2^32 mod q plus the unsigned low word: x mod q within `FOLD`, for every i64.
#[inline(always)]
pub(super) unsafe fn fold(x: V) -> V {
    unsafe {
        let h = _mm256_mul_epi32(_mm256_srli_epi64::<32>(x), load(&POW32));
        add(h, _mm256_and_si256(x, _mm256_set1_epi64x(u32::MAX as i64)))
    }
}

#[inline(always)]
unsafe fn four<const INV: bool>(x: *mut V, s: usize, w: V, u: V, v: V) {
    unsafe {
        let a = _mm256_loadu_si256(x);
        let b = _mm256_loadu_si256(x.add(s));
        let c = _mm256_loadu_si256(x.add(2 * s));
        let d = _mm256_loadu_si256(x.add(3 * s));
        // Entries within `FORWARD` or `INVERSE` give outputs within them, as the build checks.
        let (p, q, r, t) = if INV {
            let e = add(a, b);
            let f = add(c, d);
            let g = mul(sub(a, b), u);
            let h = mul(sub(c, d), v);
            (fold(add(e, f)), fold(add(g, h)), mul(sub(e, f), w), mul(sub(g, h), w))
        } else {
            let a = fold(a);
            let c = mul(c, w);
            let d = mul(d, w);
            let e = add(a, c);
            let f = sub(a, c);
            let g = mul(add(b, d), u);
            let h = mul(sub(b, d), v);
            (add(e, g), sub(e, g), add(f, h), sub(f, h))
        };
        _mm256_storeu_si256(x, p);
        _mm256_storeu_si256(x.add(s), q);
        _mm256_storeu_si256(x.add(2 * s), r);
        _mm256_storeu_si256(x.add(3 * s), t);
    }
}
#[inline(always)]
unsafe fn level<const INV: bool>(x: *mut V, tw: *const W, m: usize, base: usize, len: usize, s: usize) {
    unsafe {
        for j in base..base + len {
            let w = load(tw.add(m + j));
            let u = load(tw.add(2 * (m + j)));
            let v = load(tw.add(2 * (m + j) + 1));
            let z = x.add(4 * j * s);
            if s == 1 {
                four::<INV>(z, 1, w, u, v);
            } else {
                for k in 0..s {
                    four::<INV>(z.add(k), s, w, u, v);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn half<const INV: bool>(x: *mut V, n: usize, w: V) {
    unsafe {
        for j in 0..n / 2 {
            let a = _mm256_loadu_si256(x.add(j));
            let b = _mm256_loadu_si256(x.add(n / 2 + j));
            let (l, r) = if INV {
                (add(a, b), mul(sub(a, b), w))
            } else {
                let z = mul(b, w);
                (add(a, z), sub(a, z))
            };
            _mm256_storeu_si256(x.add(j), l);
            _mm256_storeu_si256(x.add(n / 2 + j), r);
        }
    }
}

// One cache-local subtree at a time after the upper passes. n is first*4^L, with a
// radix-two pass first when log2(n) is odd; the subtrees take at most the 4^L part.
#[inline(never)]
unsafe fn run<const INV: bool>(x: *mut V, n: usize, tw: *const W, block: usize) {
    unsafe {
        let first = if n.trailing_zeros().is_multiple_of(2) { 1 } else { 2 };
        let block = block.min(n / first);
        if !INV {
            if first == 2 {
                half::<false>(x, n, load(tw.add(1)))
            }
            let mut m = first;
            while m < n / block {
                level::<false>(x, tw, m, 0, m, n / (4 * m));
                m *= 4;
            }
        }
        for b in 0..n / block {
            if INV {
                let mut s = 1;
                while s < block {
                    let len = block / (4 * s);
                    level::<true>(x, tw, n / (4 * s), b * len, len, s);
                    s *= 4;
                }
            } else {
                let mut s = block / 4;
                while s != 0 {
                    let len = block / (4 * s);
                    level::<false>(x, tw, n / (4 * s), b * len, len, s);
                    s /= 4;
                }
            }
        }
        if INV {
            let mut m = n / block;
            while m > first {
                m /= 4;
                level::<true>(x, tw, m, 0, m, n / (4 * m));
            }
            if first == 2 {
                half::<true>(x, n, load(tw.add(1)))
            }
        }
    }
}
/// The forward transform of `src` read at degree `n` under `X -> X^(n / src.len())`, in signed q120b: each
/// residue within `FORWARD` of zero, which [`pack`] and [`canonicalize`] reduce.
pub(super) fn forward<const CI: bool>(p: &SplitPlan<'_>, n: usize, src: &[i64], tmp: &mut [u64]) {
    p.check::<CI>(n);
    assert!(
        tmp.len() >= 4 * n && !src.is_empty() && n.is_multiple_of(src.len()),
        "split transform: the input degree must divide the transform's"
    );
    let gap = n / src.len();
    if gap == 1 {
        // SAFETY: `j < n`, the length of `src`.
        load_input::<CI>(p, n, |j| unsafe { *src.get_unchecked(j) }, tmp);
    } else {
        let (shift, mask) = (gap.trailing_zeros(), gap - 1);
        // SAFETY: `j < n`, so `j >> shift` is below `n / gap`, the length of `src`.
        load_input::<CI>(
            p,
            n,
            |j| {
                if j & mask == 0 {
                    unsafe { *src.get_unchecked(j >> shift) }
                } else {
                    0
                }
            },
            tmp,
        );
    }
    // SAFETY: `tmp` holds `n` vectors of four lanes.
    unsafe { run::<false>(tmp.as_mut_ptr().cast(), n, p.root.as_ptr(), BLOCK) };
}

/// Writes `value(j)` for every `j < n` into `tmp`, folded, through the conjugate-invariant twist with `CI`.
#[inline(always)]
fn load_input<const CI: bool>(p: &SplitPlan<'_>, n: usize, value: impl Fn(usize) -> i64, tmp: &mut [u64]) {
    // SAFETY: `tmp` holds `n` vectors of four lanes, checked by the caller, and the twists `n` vectors each.
    unsafe {
        let x = tmp.as_mut_ptr().cast::<V>();
        let read = |j| fold(_mm256_set1_epi64x(value(j)));
        if CI {
            let i = load(&p.i);
            _mm256_storeu_si256(x, read(0));
            for j in 1..=n / 2 {
                let a = read(j);
                let b = read(n - j);
                let l = mul(sub(a, mul(b, i)), load(p.basis.as_ptr().add(j)));
                let r = mul(sub(b, mul(a, i)), load(p.basis.as_ptr().add(n - j)));
                _mm256_storeu_si256(x.add(j), l);
                _mm256_storeu_si256(x.add(n - j), r);
            }
        } else {
            for j in 0..n {
                _mm256_storeu_si256(x.add(j), read(j));
            }
        }
    }
}

#[inline(always)]
unsafe fn packed(l: V, r: V) -> V {
    unsafe {
        let q = load(&Q_VEC);
        let bias = _mm256_slli_epi64::<33>(q);
        let canon = |v| canonical(add(v, bias), q, load(&BARRETT_MU), load(&POW32));
        let x = _mm256_blend_epi32::<0xaa>(canon(l), _mm256_slli_epi64::<32>(canon(r)));
        _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))
    }
}
/// Same grouping of eight coefficients as a CnvPVec. Use stride one for VecZnxDft.
pub(super) unsafe fn pack(dst: *mut u32, src: &[u64], n: usize, stride: usize) {
    unsafe {
        let input = src.as_ptr().cast::<V>();
        for j in 0..n / 8 {
            let z = dst.add(32 * j * stride).cast::<V>();
            for t in 0..4 {
                let w = input.add(8 * j + 2 * t);
                _mm256_storeu_si256(z.add(t), packed(_mm256_loadu_si256(w), _mm256_loadu_si256(w.add(1))));
            }
        }
    }
}
/// The inverse transform of a packed limb into `tmp`, scaled by `n^-1` and the CRT weights, each residue
/// biased into `[0, q * 2^33)` for [`reconstruct`].
pub(super) fn inverse<const CI: bool>(p: &SplitPlan<'_>, src: &[u32], tmp: &mut [u64]) {
    let n = src.len() / 4;
    p.check::<CI>(n);
    assert!(tmp.len() >= 4 * n, "split transform: scratch below 4 * n words");
    // SAFETY: `src` and `tmp` hold `4 * n` words, and the twists `n` vectors each.
    unsafe {
        super::vec_znx_dft::unpack_limb_q120(n, tmp, src);
        let x = tmp.as_mut_ptr().cast::<V>();
        run::<true>(x, n, p.inv.as_ptr(), BLOCK);
        let w = load(&p.scale);
        let bias = _mm256_slli_epi64::<32>(load(&Q_VEC));
        if CI {
            let i = load(&p.i);
            _mm256_storeu_si256(x, add(bias, mul(_mm256_loadu_si256(x), w)));
            for j in 1..=n / 2 {
                let a = mul(_mm256_loadu_si256(x.add(j)), load(p.undo.as_ptr().add(n - j)));
                let b = mul(_mm256_loadu_si256(x.add(n - j)), load(p.undo.as_ptr().add(j)));
                _mm256_storeu_si256(x.add(j), add(bias, sub(mul(a, i), b)));
                _mm256_storeu_si256(x.add(n - j), add(bias, sub(mul(b, i), a)));
            }
        } else {
            for j in 0..n {
                let a = _mm256_loadu_si256(x.add(j));
                _mm256_storeu_si256(x.add(j), add(bias, mul(a, w)));
            }
        }
    }
}

#[inline(always)]
unsafe fn weights(z: V) -> V {
    unsafe { canonical(z, load(&Q_VEC), load(&BARRETT_MU), load(&POW32)) }
}

pub(super) fn reconstruct(tmp: &[u64], dst: &mut [i128]) {
    assert!(dst.len().is_multiple_of(4) && tmp.len() >= dst.len() * 4);
    unsafe {
        let p = tmp.as_ptr().cast::<V>();
        for j in (0..dst.len()).step_by(4) {
            let a = weights(_mm256_loadu_si256(p.add(j)));
            let b = weights(_mm256_loadu_si256(p.add(j + 1)));
            let c = weights(_mm256_loadu_si256(p.add(j + 2)));
            let d = weights(_mm256_loadu_si256(p.add(j + 3)));
            let e = _mm256_unpacklo_epi64(a, b);
            let f = _mm256_unpackhi_epi64(a, b);
            let g = _mm256_unpacklo_epi64(c, d);
            let h = _mm256_unpackhi_epi64(c, d);
            let z0 = _mm256_permute2x128_si256::<0x20>(e, g);
            let z1 = _mm256_permute2x128_si256::<0x20>(f, h);
            let z2 = _mm256_permute2x128_si256::<0x31>(e, g);
            let z3 = _mm256_permute2x128_si256::<0x31>(f, h);
            let dot = |w: W| {
                let m = |x: V, i: usize| _mm256_mul_epu32(x, _mm256_set1_epi64x(w[i] as i64));
                add(add(m(z0, 0), m(z1, 1)), add(m(z2, 2), m(z3, 3)))
            };
            let lo = dot(QM_LO);
            let mid = add(dot(QM_MID), _mm256_srli_epi64::<32>(lo));
            let hi = add(dot(QM_HI), _mm256_srli_epi64::<32>(mid));
            let low: W = std::mem::transmute(_mm256_blend_epi32::<0xaa>(lo, _mm256_slli_epi64::<32>(mid)));
            let high: W = std::mem::transmute(hi);
            for k in 0..4 {
                *dst.get_unchecked_mut(j + k) = lift(low[k] as u128 | ((high[k] as u128) << 64));
            }
        }
    }
}

/// Coefficients per cache-local subtree, 32 bytes each: 1024 of them fill a 32 KiB L1 data cache. A power of four,
/// as [`run`] takes it.
const BLOCK: usize = 1024;
const _: () = assert!(BLOCK.is_power_of_two() && BLOCK.trailing_zeros().is_multiple_of(2));

/// Reduces the `n` forward outputs of `x`, each within the forward bound, to canonical residues in place.
pub(super) fn canonicalize(x: &mut [u64], n: usize) {
    assert!(n.checked_mul(4).is_some_and(|words| x.len() >= words));
    // SAFETY: `x` holds n vectors of four lanes.
    unsafe {
        let q = load(&Q_VEC);
        let bias = _mm256_slli_epi64::<33>(q);
        let x = x.as_mut_ptr().cast::<V>();
        for j in 0..n {
            let v = add(_mm256_loadu_si256(x.add(j)), bias);
            _mm256_storeu_si256(x.add(j), canonical(v, q, load(&BARRETT_MU), load(&POW32)));
        }
    }
}
