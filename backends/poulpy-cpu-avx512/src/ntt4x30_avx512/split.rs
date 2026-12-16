//! The NTT4x30 transforms of the AVX-512 backend: a radix-4 NTT on signed 32+32-bit lanes, two coefficients per
//! register, each holding its value for the four primes in four lanes. The negacyclic twist is folded into the
//! twiddles, and each radix-four block reads three of them, the same for every coefficient of its quarters. Its
//! residues and reconstructed coefficients are those of the portable `ntt_portable`, `intt_portable` and
//! `ntt_to_znx128` on each ring, which `split_parity` compares them with.
use std::any::TypeId;

use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::ntt4x30::{
    ntt::modq_pow_portable,
    primes::{PrimeSet, Primes30},
};
use poulpy_hal::layouts::{ConjugateInvariant, Ring};

use super::arithmetic_avx512::{BARRETT_MU, CRT_VEC, POW32, Q_VEC, canonical};
type Z = __m512i;
type W = [u64; 4];

/// Both words of a twiddle, `r` and `r * 2^32 mod q`, centred to within `(q - 1) / 2`.
pub(super) fn twiddle(r: u64, q: u64) -> u64 {
    let center = |v: u64| if v > q / 2 { v as i64 - q as i64 } else { v as i64 };
    center(r) as u32 as u64 | ((center((r << 32) % q) as u64) << 32)
}

/// The twiddles of the split transform for every degree a module serves, built with the module.
pub(crate) struct SplitTables {
    log_min_n: usize,
    /// Forward and inverse twiddles of the largest degree, bit-reversed: the first `n` are those of degree `n`.
    root: Vec<W>,
    inv: Vec<W>,
    /// A square root of -1, which the conjugate-invariant twist reads.
    i: W,
    /// Indexed by `log2(n) - log_min_n`.
    degrees: Vec<DegreeTables>,
}

/// The tables of one degree: the inverse scale, `n^-1` times the CRT weight, and the conjugate-invariant twist
/// `alpha^-j` and its inverse, which carries the scale.
struct DegreeTables {
    scale: W,
    basis: Vec<W>,
    undo: Vec<W>,
}

impl DegreeTables {
    fn new(n: usize) -> Self {
        let mut d = Self {
            scale: [0; 4],
            basis: vec![[0; 4]; n],
            undo: vec![[0; 4]; n],
        };
        for (l, &q) in Q_VEC.iter().enumerate() {
            let pow = |x: u32, k: i64| modq_pow_portable(x, k, q as u32) as u64;
            let alpha_inv = pow(Primes30::OMEGA[l], -((1i64 << Primes30::MAX_LOG_N) / 2 / n as i64));
            let ni = pow(n as u32, q as i64 - 2) * CRT_VEC[l] % q;
            let ni2 = ni * q.div_ceil(2) % q;
            d.scale[l] = twiddle(ni, q);
            let mut a = 1;
            for j in 0..n {
                d.basis[j][l] = twiddle(a, q);
                d.undo[j][l] = twiddle(a * ni2 % q, q);
                a = a * alpha_inv % q;
            }
        }
        d
    }
}

impl SplitTables {
    /// The tables of every power-of-two degree from `min_n` to `max_n`.
    pub(crate) fn new(min_n: usize, max_n: usize) -> Self {
        assert!(
            min_n.is_power_of_two()
                && max_n.is_power_of_two()
                && 8 <= min_n
                && min_n <= max_n
                && max_n < 1 << Primes30::MAX_LOG_N,
            "split transform: degrees from 8 to 2^17, the minimum at most the maximum"
        );
        let order = 1i64 << Primes30::MAX_LOG_N;
        let (mut root, mut inv, mut i) = (vec![[0; 4]; max_n], vec![[0; 4]; max_n], [0; 4]);
        for (l, &q) in Q_VEC.iter().enumerate() {
            let pow = |x: u32, k: i64| modq_pow_portable(x, k, q as u32) as u64;
            let omega = Primes30::OMEGA[l];
            let (w, wi) = (pow(omega, order / max_n as i64), pow(omega, -(order / max_n as i64)));
            i[l] = twiddle(pow(omega, order / 2), q);
            let (mut f, mut g) = (1, 1);
            for j in 0..max_n {
                let b = j.reverse_bits() >> (usize::BITS - max_n.trailing_zeros());
                root[b][l] = twiddle(f, q);
                inv[b][l] = twiddle(g, q);
                f = f * w % q;
                g = g * wi % q;
            }
        }
        let degrees = (min_n.trailing_zeros()..=max_n.trailing_zeros())
            .map(|log_n| DegreeTables::new(1 << log_n))
            .collect();
        Self {
            log_min_n: min_n.trailing_zeros() as usize,
            root,
            inv,
            i,
            degrees,
        }
    }

    /// The tables of degree `n`.
    fn plan(&self, n: usize) -> Plan<'_> {
        let k = (n.trailing_zeros() as usize).wrapping_sub(self.log_min_n);
        assert!(
            n.is_power_of_two() && k < self.degrees.len(),
            "split transform: no table of degree {n}"
        );
        let d = &self.degrees[k];
        Plan {
            root: &self.root[..n],
            inv: &self.inv[..n],
            i: self.i,
            scale: d.scale,
            basis: &d.basis,
            undo: &d.undo,
        }
    }
}

/// The tables a transform of one degree reads.
struct Plan<'a> {
    root: &'a [W],
    inv: &'a [W],
    i: W,
    scale: W,
    basis: &'a [W],
    undo: &'a [W],
}

/// The coefficients `x` and `x + 1`.
#[inline(always)]
unsafe fn load(x: *const W) -> Z {
    unsafe { _mm512_loadu_si512(x.cast()) }
}
#[inline(always)]
unsafe fn store(x: *mut W, v: Z) {
    unsafe { _mm512_storeu_si512(x.cast(), v) }
}
/// The four lanes at `x` in both halves.
#[inline(always)]
unsafe fn both(x: *const W) -> Z {
    unsafe { _mm512_broadcast_i64x4(_mm256_loadu_si256(x.cast())) }
}
/// The low halves of `x` and `y`, and their high halves.
#[inline(always)]
unsafe fn halves(x: Z, y: Z) -> (Z, Z) {
    unsafe { (_mm512_shuffle_i64x2::<0x44>(x, y), _mm512_shuffle_i64x2::<0xee>(x, y)) }
}
/// The halves of `x` swapped.
#[inline(always)]
unsafe fn swap(x: Z) -> Z {
    unsafe { _mm512_shuffle_i64x2::<0x4e>(x, x) }
}
#[inline(always)]
unsafe fn add(x: Z, y: Z) -> Z {
    unsafe { _mm512_add_epi64(x, y) }
}
#[inline(always)]
unsafe fn sub(x: Z, y: Z) -> Z {
    unsafe { _mm512_sub_epi64(x, y) }
}
// x = hi * 2^32 + lo with lo its signed low word, so the result lo * w + hi * (w * 2^32 mod q) is
// x * w mod q, within `mul_bound(|x|)` when x + 2^31 fits a signed lane.
#[inline(always)]
pub(super) unsafe fn mul(x: Z, w: Z) -> Z {
    unsafe {
        let hi = _mm512_srli_epi64::<32>(add(x, _mm512_set1_epi64(1 << 31)));
        // LLVM sometimes expands the high-half product into a general
        // 64-bit multiplication. Pin this to one instruction.
        let z: Z;
        core::arch::asm!("vpmuldq {z}, {a}, {b}",z=lateout(zmm_reg)z,
            a=in(zmm_reg)hi,b=in(zmm_reg)_mm512_srli_epi64::<32>(w),options(pure,nomem,nostack,preserves_flags));
        add(_mm512_mul_epi32(x, w), z)
    }
}
// Signed high word times 2^32 mod q plus the unsigned low word: x mod q within `FOLD`, for every i64.
#[inline(always)]
pub(super) unsafe fn fold(x: Z) -> Z {
    unsafe {
        let h = _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), both(&POW32));
        add(h, _mm512_and_si512(x, _mm512_set1_epi64(u32::MAX as i64)))
    }
}

/// The largest centred twiddle word, `(q - 1) / 2`, over the four primes.
const HALF_Q: u64 = (Q_VEC[0] - 1) / 2;
/// `|mul(x, w)|` for `|x| <= x`: the signed low word is within 2^31, the high word within `(x + 2^31) / 2^32`.
pub(super) const fn mul_bound(x: u64) -> u64 {
    assert!(x <= i64::MAX as u64 - (1 << 31));
    ((1 << 31) + ((x + (1 << 31)) >> 32)) * HALF_Q
}
/// `|fold(x)|` for every i64: the signed high word is within 2^31, 2^32 mod q below 2^27.
pub(super) const FOLD: u64 = (1 << 31) * (1 << 27) + (1 << 32);
/// Bounds on the entries of every forward and inverse pass.
const FORWARD: u64 = 1 << 62;
pub(super) const INVERSE: u64 = (1 << 61) - (1 << 30);
// The transform's magnitudes, checked by the build for each prime.
const _: () = {
    let mut p = 0;
    while p < 4 {
        assert!(Q_VEC[p] <= Q_VEC[0] && POW32[p] < 1 << 27);
        // Packing adds q * 2^33 to a forward output; the inverse adds q * 2^32 to its scaled output.
        assert!(FORWARD <= Q_VEC[p] << 33 && (Q_VEC[p] << 33) as u128 + FORWARD as u128 <= u64::MAX as u128);
        let last = if 2 * INVERSE > mul_bound(2 * INVERSE) {
            2 * INVERSE
        } else {
            mul_bound(2 * INVERSE)
        };
        let scaled = mul_bound(mul_bound(last)) + mul_bound(last);
        assert!(scaled <= Q_VEC[p] << 32 && (Q_VEC[p] << 32) + scaled <= i64::MAX as u64);
        p += 1;
    }
    // Forward: the folded input, its conjugate-invariant twist, then the radix-2 pass.
    let twisted = mul_bound(FOLD + mul_bound(FOLD));
    let entry = if twisted > FOLD { twisted } else { FOLD };
    assert!(entry + mul_bound(entry) <= FORWARD);
    // Forward radix-4: a is folded, c and d are multiplied, then b + d.
    assert!(FOLD + mul_bound(FORWARD) + mul_bound(FORWARD + mul_bound(FORWARD)) <= FORWARD);
    // Inverse radix-4 from canonical input: both sums are folded, then e - f and g - h are multiplied.
    assert!(Q_VEC[0] <= INVERSE && FOLD <= INVERSE);
    assert!(mul_bound(4 * INVERSE) <= INVERSE && mul_bound(2 * mul_bound(2 * INVERSE)) <= INVERSE);
};

/// One radix-four block on quarters `a`, `b`, `c` and `d`. Entries within FORWARD or INVERSE give outputs within
/// them, as checked above.
#[inline(always)]
unsafe fn butterfly<const INV: bool>(a: Z, b: Z, c: Z, d: Z, w: Z, u: Z, v: Z) -> [Z; 4] {
    unsafe {
        if INV {
            let e = add(a, b);
            let f = add(c, d);
            let g = mul(sub(a, b), u);
            let h = mul(sub(c, d), v);
            [fold(add(e, f)), fold(add(g, h)), mul(sub(e, f), w), mul(sub(g, h), w)]
        } else {
            let a = fold(a);
            let c = mul(c, w);
            let d = mul(d, w);
            let e = add(a, c);
            let f = sub(a, c);
            let g = mul(add(b, d), u);
            let h = mul(sub(b, d), v);
            [add(e, g), sub(e, g), add(f, h), sub(f, h)]
        }
    }
}

/// The radix-four blocks `base..base + len` of stride `s >= 4`, two coefficients of each quarter at a time.
#[inline(always)]
unsafe fn level<const INV: bool>(x: *mut W, tw: *const W, m: usize, base: usize, len: usize, s: usize) {
    unsafe {
        for j in base..base + len {
            let w = both(tw.add(m + j));
            let u = both(tw.add(2 * (m + j)));
            let v = both(tw.add(2 * (m + j) + 1));
            let z = x.add(4 * j * s);
            for k in (0..s).step_by(2) {
                let p = z.add(k);
                let y = butterfly::<INV>(load(p), load(p.add(s)), load(p.add(2 * s)), load(p.add(3 * s)), w, u, v);
                for (t, &yt) in y.iter().enumerate() {
                    store(p.add(t * s), yt);
                }
            }
        }
    }
}

/// The radix-four blocks `base..base + len` of stride one, `len` even: blocks `j` and `j + 1` are regrouped so that
/// each register holds one quarter of both.
#[inline(always)]
unsafe fn last<const INV: bool>(x: *mut W, tw: *const W, m: usize, base: usize, len: usize) {
    unsafe {
        for j in (base..base + len).step_by(2) {
            let z = x.add(4 * j);
            let w = load(tw.add(m + j));
            let (u, v) = halves(load(tw.add(2 * (m + j))), load(tw.add(2 * (m + j) + 2)));
            let (a, b) = halves(load(z), load(z.add(4)));
            let (c, d) = halves(load(z.add(2)), load(z.add(6)));
            let [p, q, r, t] = butterfly::<INV>(a, b, c, d, w, u, v);
            let (pq0, pq1) = halves(p, q);
            let (rt0, rt1) = halves(r, t);
            store(z, pq0);
            store(z.add(2), rt0);
            store(z.add(4), pq1);
            store(z.add(6), rt1);
        }
    }
}

#[inline(always)]
unsafe fn half<const INV: bool>(x: *mut W, n: usize, w: Z) {
    unsafe {
        for j in (0..n / 2).step_by(2) {
            let a = load(x.add(j));
            let b = load(x.add(n / 2 + j));
            let (l, r) = if INV {
                (add(a, b), mul(sub(a, b), w))
            } else {
                let z = mul(b, w);
                (add(a, z), sub(a, z))
            };
            store(x.add(j), l);
            store(x.add(n / 2 + j), r);
        }
    }
}

// One cache-local subtree at a time after the upper passes. n is first*4^L, with a
// radix-two pass first when log2(n) is odd; the subtrees take at most the 4^L part.
// The stride-one pass takes two blocks at a time: with subtrees of one block (n = 8), it
// runs once over the whole transform.
#[inline(never)]
unsafe fn run<const INV: bool>(x: *mut W, n: usize, tw: *const W, block: usize) {
    unsafe {
        let first = if n.trailing_zeros().is_multiple_of(2) { 1 } else { 2 };
        let block = block.min(n / first);
        let whole = block < 16;
        if !INV {
            if first == 2 {
                half::<false>(x, n, both(tw.add(1)))
            }
            let mut m = first;
            while m < n / block {
                level::<false>(x, tw, m, 0, m, n / (4 * m));
                m *= 4;
            }
        } else if whole {
            last::<true>(x, tw, n / 4, 0, n / 4);
        }
        for b in 0..n / block {
            let len = block / 4;
            if INV {
                if !whole {
                    last::<true>(x, tw, n / 4, b * len, len);
                }
                let mut s = 4;
                while s < block {
                    let len = block / (4 * s);
                    level::<true>(x, tw, n / (4 * s), b * len, len, s);
                    s *= 4;
                }
            } else {
                let mut s = block / 4;
                while s > 1 {
                    let len = block / (4 * s);
                    level::<false>(x, tw, n / (4 * s), b * len, len, s);
                    s /= 4;
                }
                if !whole {
                    last::<false>(x, tw, n / 4, b * len, len);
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
                half::<true>(x, n, both(tw.add(1)))
            }
        } else if whole {
            last::<false>(x, tw, n / 4, 0, n / 4);
        }
    }
}
/// The forward transform of `src` read at degree `n` under `X -> X^(n / src.len())`, in signed q120b: each
/// residue within [`FORWARD`] of zero, which [`pack`] and [`dft_limb_canonical`] reduce.
fn forward<const CI: bool>(p: &Plan<'_>, n: usize, src: &[i64], tmp: &mut [u64]) {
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
    // SAFETY: `tmp` holds `n` coefficients of four lanes.
    unsafe { run::<false>(tmp.as_mut_ptr().cast(), n, p.root.as_ptr(), BLOCK) };
}

/// Writes `value(j)` for every `j < n` into `tmp`, folded, through the conjugate-invariant twist with `CI`: the
/// coefficient `j` gets `basis[j] * (value(j) - i * value(n - j))`, `value(n)` read as 0 and `basis[0]` being 1.
#[inline(always)]
fn load_input<const CI: bool>(p: &Plan<'_>, n: usize, value: impl Fn(usize) -> i64, tmp: &mut [u64]) {
    // SAFETY: `tmp` holds `n` coefficients of four lanes, checked by the caller, and the twists `n` each.
    unsafe {
        let x = tmp.as_mut_ptr().cast::<W>();
        let pair = |a: i64, b: i64| fold(_mm512_mask_blend_epi64(0xf0, _mm512_set1_epi64(a), _mm512_set1_epi64(b)));
        if CI {
            let i = both(&p.i);
            for j in (0..n).step_by(2) {
                let a = pair(value(j), value(j + 1));
                let b = pair(if j == 0 { 0 } else { value(n - j) }, value(n - j - 1));
                store(x.add(j), mul(sub(a, mul(b, i)), load(p.basis.as_ptr().add(j))));
            }
        } else {
            for j in (0..n).step_by(2) {
                store(x.add(j), pair(value(j), value(j + 1)));
            }
        }
    }
}

/// The canonical residues of four forward outputs, two in `l` and two in `r`, packed as a `VecZnxDft` stores them.
#[inline(always)]
unsafe fn packed(l: Z, r: Z) -> Z {
    unsafe {
        let q = both(&Q_VEC);
        let bias = _mm512_slli_epi64::<33>(q);
        let canon = |v| canonical(add(v, bias), q, both(&BARRETT_MU), both(&POW32));
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        _mm512_permutex2var_epi32(canon(l), even, canon(r))
    }
}
/// Same grouping of eight coefficients as a CnvPVec. Use stride one for VecZnxDft.
pub(super) unsafe fn pack(dst: *mut u32, src: &[u64], n: usize, stride: usize) {
    unsafe {
        let input = src.as_ptr().cast::<W>();
        for j in 0..n / 8 {
            let z = dst.add(32 * j * stride).cast::<Z>();
            for t in 0..2 {
                let w = input.add(8 * j + 4 * t);
                _mm512_storeu_si512(z.add(t), packed(load(w), load(w.add(2))));
            }
        }
    }
}
/// The inverse transform of a packed limb into `tmp`, scaled by `n^-1` and the CRT weights, each residue
/// biased into `[0, q * 2^33)` for [`reconstruct`].
fn inverse<const CI: bool>(p: &Plan<'_>, src: &[u32], tmp: &mut [u64]) {
    let n = src.len() / 4;
    assert!(tmp.len() >= 4 * n, "split transform: scratch below 4 * n words");
    // SAFETY: `src` and `tmp` hold `4 * n` words, and the twists `n` coefficients each.
    unsafe {
        super::vec_znx_dft::unpack_limb_q120(n, tmp, src);
        let x = tmp.as_mut_ptr().cast::<W>();
        run::<true>(x, n, p.inv.as_ptr(), BLOCK);
        let w = both(&p.scale);
        let bias = _mm512_slli_epi64::<32>(both(&Q_VEC));
        if CI {
            // Coefficient `j > 0` gets `i * a(j) - a(n - j)` for `a(j) = x[j] * undo[n - j]`, and coefficient 0 the
            // scale alone. Coefficients `j` and `j + 1`, `j` odd, pair with `n - j - 1` and `n - j`, which come
            // swapped; at `j + 1 = n / 2` both write coefficient `n / 2`, with the same value.
            let i = both(&p.i);
            _mm512_mask_storeu_epi64(x.cast(), 0x0f, add(bias, mul(load(x), w)));
            for j in (1..n / 2).step_by(2) {
                let a = mul(load(x.add(j)), swap(load(p.undo.as_ptr().add(n - j - 1))));
                let b = mul(swap(load(x.add(n - j - 1))), load(p.undo.as_ptr().add(j)));
                store(x.add(j), add(bias, sub(mul(a, i), b)));
                store(x.add(n - j - 1), swap(add(bias, sub(mul(b, i), a))));
            }
        } else {
            for j in (0..n).step_by(2) {
                store(x.add(j), add(bias, mul(load(x.add(j)), w)));
            }
        }
    }
}

use super::arithmetic_avx512::{QM_HI, QM_LO, QM_MID, TOTAL_Q, TOTAL_Q_MULT};
#[inline(always)]
fn lift(z: u128) -> i128 {
    // z < 4Q. Subtract the high two bits times Q. The remainder
    // is in [0,4*2^120-3Q) which fits below 1.5Q since Q>8/9*2^120.
    // Thus one correction suffices to get the centered representative.
    let r = z - TOTAL_Q_MULT[(z >> 120) as usize];
    if r > TOTAL_Q / 2 {
        r as i128 - TOTAL_Q as i128
    } else {
        r as i128
    }
}
// Canonical residues keep the CRT partial sums and carries within u64 and their sum z below 4Q, which
// `lift` reduces with one correction.
const _: () = {
    let (mut lo, mut mid, mut hi) = (0u128, 0u128, 0u128);
    let mut k = 0;
    while k < 4 {
        let a = Q_VEC[k] as u128 - 1;
        assert!(QM_LO[k] < 1 << 32 && QM_MID[k] < 1 << 32 && QM_HI[k] < 1 << 32);
        (lo, mid, hi) = (
            lo + a * QM_LO[k] as u128,
            mid + a * QM_MID[k] as u128,
            hi + a * QM_HI[k] as u128,
        );
        k += 1;
    }
    let max = u64::MAX as u128;
    assert!(lo <= max && mid + (lo >> 32) <= max && hi + ((mid + (lo >> 32)) >> 32) <= max);
    assert!(TOTAL_Q < 1 << 120 && (4 << 120) - 3 * TOTAL_Q < TOTAL_Q + TOTAL_Q / 2);
};
#[inline(always)]
unsafe fn weights(z: Z) -> Z {
    unsafe { canonical(z, both(&Q_VEC), both(&BARRETT_MU), both(&POW32)) }
}

/// The coefficient of each lane after the transpose in [`reconstruct`].
const LANES: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

pub(super) fn reconstruct(tmp: &[u64], dst: &mut [i128]) {
    assert!(dst.len().is_multiple_of(8) && tmp.len() >= dst.len() * 4);
    unsafe {
        let p = tmp.as_ptr().cast::<W>();
        for j in (0..dst.len()).step_by(8) {
            let a = weights(load(p.add(j)));
            let b = weights(load(p.add(j + 2)));
            let c = weights(load(p.add(j + 4)));
            let d = weights(load(p.add(j + 6)));
            // Prime-major: lane l of z_k holds prime k of coefficient LANES[l].
            let (e, f) = (_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
            let (g, h) = (_mm512_unpacklo_epi64(c, d), _mm512_unpackhi_epi64(c, d));
            let z0 = _mm512_shuffle_i64x2::<0x88>(e, g);
            let z1 = _mm512_shuffle_i64x2::<0x88>(f, h);
            let z2 = _mm512_shuffle_i64x2::<0xdd>(e, g);
            let z3 = _mm512_shuffle_i64x2::<0xdd>(f, h);
            let dot = |w: W| {
                let m = |x: Z, i: usize| _mm512_mul_epu32(x, _mm512_set1_epi64(w[i] as i64));
                add(add(m(z0, 0), m(z1, 1)), add(m(z2, 2), m(z3, 3)))
            };
            let lo = dot(QM_LO);
            let mid = add(dot(QM_MID), _mm512_srli_epi64::<32>(lo));
            let hi = add(dot(QM_HI), _mm512_srli_epi64::<32>(mid));
            let low: [u64; 8] = std::mem::transmute(_mm512_mask_blend_epi32(0xaaaa, lo, _mm512_slli_epi64::<32>(mid)));
            let high: [u64; 8] = std::mem::transmute(hi);
            for (l, &c) in LANES.iter().enumerate() {
                *dst.get_unchecked_mut(j + c) = lift(low[l] as u128 | ((high[l] as u128) << 64));
            }
        }
    }
}

/// Coefficients per cache-local subtree, 32 bytes each: 1024 of them fill a 32 KiB L1 data cache. A power of four,
/// as [`run`] takes it.
const BLOCK: usize = 1024;
const _: () = assert!(BLOCK.is_power_of_two() && BLOCK.trailing_zeros().is_multiple_of(2));

fn is_conjugate_invariant<R: Ring>() -> bool {
    TypeId::of::<R>() == TypeId::of::<ConjugateInvariant>()
}

/// The forward transform on ring `R` of `src` read at degree `n` under `X -> X^(n / src.len())`, into `tmp`.
pub(super) fn forward_ring<R: Ring>(tables: &SplitTables, n: usize, src: &[i64], tmp: &mut [u64]) {
    let p = tables.plan(n);
    if is_conjugate_invariant::<R>() {
        forward::<true>(&p, n, src, tmp)
    } else {
        forward::<false>(&p, n, src, tmp)
    }
}

fn inverse_ring<R: Ring>(tables: &SplitTables, src: &[u32], tmp: &mut [u64]) {
    let p = tables.plan(src.len() / 4);
    if is_conjugate_invariant::<R>() {
        inverse::<true>(&p, src, tmp)
    } else {
        inverse::<false>(&p, src, tmp)
    }
}

/// The packed forward transform of a limb, as a `VecZnxDft` stores it. A smaller-degree `src` is read
/// at degree `n`.
pub(super) fn dft_limb<R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u32], src: &[i64]) {
    // The q120 form takes twice the destination limb, and `vec_znx_dft_apply` has no scratch.
    poulpy_cpu_portable::kernels::with_thread_buffer(4 * n, |tmp| dft_limb_with::<R>(tables, n, dst, src, tmp));
}

/// [`dft_limb`] through the caller's `tmp` of `4 * n` words.
pub(super) fn dft_limb_with<R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u32], src: &[i64], tmp: &mut [u64]) {
    assert!(dst.len() >= 4 * n);
    forward_ring::<R>(tables, n, src, tmp);
    // SAFETY: `dst` holds 4*n words, written at stride one.
    unsafe { pack(dst.as_mut_ptr(), tmp, n, 1) };
}

/// The forward transform of a limb as canonical residues, one `u64` each, coefficient-major with the four
/// primes adjacent. A smaller-degree `src` is read at degree `n`.
pub(super) fn dft_limb_canonical<R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u64], src: &[i64]) {
    assert!(dst.len() >= 4 * n);
    forward_ring::<R>(tables, n, src, dst);
    // SAFETY: `dst` holds n coefficients of four lanes, each within the forward bound.
    unsafe {
        let q = both(&Q_VEC);
        let bias = _mm512_slli_epi64::<33>(q);
        let x = dst.as_mut_ptr().cast::<W>();
        for j in (0..n).step_by(2) {
            let v = add(load(x.add(j)), bias);
            store(x.add(j), canonical(v, q, both(&BARRETT_MU), both(&POW32)));
        }
    }
}

/// The inverse transform of a packed limb into `n` coefficients.
pub(super) fn idft_limb<R: Ring>(tables: &SplitTables, n: usize, dst: &mut [i128], src: &[u32], tmp: &mut [u64]) {
    assert_eq!(src.len(), 4 * n);
    inverse_ring::<R>(tables, src, tmp);
    reconstruct(tmp, &mut dst[..n]);
}

/// [`idft_limb`] in place: the limb's storage receives its `n` coefficients as `i128`.
pub(super) fn idft_limb_compact<R: Ring>(tables: &SplitTables, n: usize, slot: &mut [u32], tmp: &mut [u64]) {
    assert_eq!(slot.len(), 4 * n);
    inverse_ring::<R>(tables, slot, tmp);
    reconstruct(tmp, bytemuck::cast_slice_mut(slot));
}
