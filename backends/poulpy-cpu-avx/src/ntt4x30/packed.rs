//! The packed transform of the AVX2 backend, beside [`split`](super::split), at every degree from [`MIN_DEGREE`] to
//! [`MAX_DEGREE`].
//!
//! A register holds two coefficients for each of the four primes, the pair in the two 32-bit halves of a 64-bit lane,
//! so each butterfly instruction serves twice the coefficients of the split transform. Montgomery products by twiddles
//! in Montgomery form keep every value below `4q`, which fits a 32-bit half. The forward transform reads a limb of the
//! full degree and its last stage writes the packed `VecZnxDft` limb, four canonical residues per coefficient; the
//! inverse reads that limb in its first stage, and [`reconstruct`] lifts each coefficient from the CRT of its residues.
//! On the conjugate-invariant ring the forward transform folds `a_j - i a_(n-j)` on the way in, `i` the square root of
//! -1 of each prime, and [`reconstruct`] undoes it. The outputs are those of the split transform. The twiddle of a
//! butterfly block does not depend on the degree, so one table per ring, of the module's degree, serves every smaller
//! one. The strided and canonical outputs of the prepares stay on the split transform.
use core::arch::x86_64::*;

use poulpy_cpu_portable::kernels::ntt4x30::{
    fused::TOTAL_Q,
    ntt::modq_pow_portable as pow,
    primes::{PrimeSet, PrimeSetCrt4, Primes30},
};

type V = __m256i;

const Q: [u32; 4] = Primes30::Q;
/// A root of unity of order `2^LOG_ROOT_ORDER` modulo each prime.
const ROOT: [u32; 4] = Primes30::OMEGA;
const LOG_ROOT_ORDER: u32 = 19;
const CRT: [u32; 4] = Primes30::CRT_CST;
const P: u128 = TOTAL_Q;

/// The smallest and largest degrees the packed transform takes: eight coefficients fill the four registers `finish`
/// reads at once, and the root has the order the conjugate-invariant ring needs up to the largest.
pub(super) const MIN_DEGREE: usize = 8;
pub(super) const MAX_DEGREE: usize = 1 << 17;

/// Coefficients per cache-local subtree, two per 32-byte register: 1024 registers fill a 32 KiB L1 data cache.
const BLOCK: usize = 2048;

// Every value lies below 4q, within a 32-bit half. q = 1 mod 2^19 holds the roots of the largest transform and makes
// (q - 1)^2 vanish mod 2^32, so q - 2 is -1/q mod 2^32, the Montgomery factor of the twiddle pairs. Below 2^30, each
// residue and each 30-bit chunk of P / q keep the four-term sums of `reconstruct4` below 2^62, and P > 0.92 * 2^120
// bounds its quotient estimate one below the true quotient at most.
const _: () = {
    let mut i = 0;
    while i < 4 {
        assert!(Q[i] < 1 << 30 && Q[i] as u64 % (1 << LOG_ROOT_ORDER) == 1);
        i += 1;
    }
    assert!(P < 1 << 120 && P > 23 * (1 << 120) / 25);
    assert!(4 * MAX_DEGREE <= 1 << LOG_ROOT_ORDER && BLOCK.is_power_of_two() && MIN_DEGREE.is_power_of_two());
};

/// A twiddle per prime: its Montgomery form `w = t * 2^32 mod q` in the low half of a lane and `w * (q - 2) mod 2^32`
/// in the high half.
#[repr(align(32))]
#[derive(Clone, Copy, Default)]
struct W([u64; 4]);

impl W {
    fn new(t: impl Fn(usize) -> u32) -> Self {
        Self(std::array::from_fn(|i| {
            let w = (((t(i) as u64) << 32) % Q[i] as u64) as u32;
            w as u64 | ((w.wrapping_mul(Q[i] - 2) as u64) << 32)
        }))
    }
}

/// The twiddles of one ring, for every degree up to the largest it was built for.
pub(crate) struct PackedTable {
    ci: bool,
    /// Entry `m + b`, for `m` a power of two below the largest degree, belongs to block `b` of the layer of `m` blocks,
    /// whatever the degree: the forward roots, and their inverses in `inv`. Degree `n` reads the first `n`.
    fwd: Vec<W>,
    inv: Vec<W>,
    /// The square root of -1.
    imag: W,
    /// By `log2(n)`: `n^-1` (`(2n)^-1` on the conjugate-invariant ring) times the CRT weight, and `n^-1` times it for
    /// the constant coefficient of the conjugate-invariant ring.
    scales: Vec<(W, W)>,
}

impl PackedTable {
    pub(crate) fn new(n: usize, ci: bool) -> Self {
        assert!(
            n.is_power_of_two() && (MIN_DEGREE..=MAX_DEGREE).contains(&n),
            "packed transform: degree outside the range it takes"
        );
        // Block b of the layer of m blocks reduces modulo X^(n/m) - z, z = s * s^(order * bitrev(b)) for s a root of
        // order 2 * order * m: the odd powers of a root of order 2n for the standard ring, of order 4n for the
        // conjugate-invariant one. Each layer runs through its blocks in bit-reversed order, one product per entry.
        let order = if ci { 4 } else { 2 };
        let root = |e: i64| -> [u64; 4] { std::array::from_fn(|i| pow(ROOT[i], e, Q[i]) as u64) };
        let product = |x: [u64; 4], y: [u64; 4]| -> [u64; 4] { std::array::from_fn(|i| x[i] * y[i] % Q[i] as u64) };
        let mut fwd = vec![W::default(); n];
        let mut inv = vec![W::default(); n];
        for log in 0..n.ilog2() {
            let m = 1usize << log;
            let e = ((1 << LOG_ROOT_ORDER) / (2 * order * m)) as i64;
            let (step, step_inv) = (root(order as i64 * e), root(-(order as i64) * e));
            let (mut z, mut z_inv) = (root(e), root(-e));
            for j in 0..m {
                let b = (j as u32).reverse_bits().checked_shr(32 - log).unwrap_or(0) as usize;
                fwd[m + b] = W::new(|i| z[i] as u32);
                inv[m + b] = W::new(|i| z_inv[i] as u32);
                z = product(z, step);
                z_inv = product(z_inv, step_inv);
            }
        }
        let scale = |den: usize| W::new(|i| ((pow(den as u32, -1, Q[i]) as u64 * CRT[i] as u64) % Q[i] as u64) as u32);
        let scales = (0..=n.ilog2())
            .map(|log| {
                let d = 1usize << log;
                (scale(if ci { 2 * d } else { d }), scale(d))
            })
            .collect();
        Self {
            ci,
            fwd,
            inv,
            imag: W::new(|i| pow(ROOT[i], 1 << (LOG_ROOT_ORDER - 2), Q[i])),
            scales,
        }
    }

    /// Panics unless the table serves degree `n`.
    fn check(&self, n: usize) {
        assert!(
            n.is_power_of_two() && MIN_DEGREE <= n && n <= self.fwd.len(),
            "packed transform: degree the table does not serve"
        );
    }
}

#[inline(always)]
unsafe fn prime() -> V {
    unsafe { _mm256_set_epi64x(Q[3] as i64, Q[2] as i64, Q[1] as i64, Q[0] as i64) }
}
/// The low half of each lane copied into its high half.
#[inline(always)]
unsafe fn dup(x: V) -> V {
    unsafe { _mm256_shuffle_epi32::<0xa0>(x) }
}
#[inline(always)]
unsafe fn hi(x: V) -> V {
    unsafe { _mm256_srli_epi64::<32>(x) }
}
/// Each 32-bit half below `2p` mapped below `p`.
#[inline(always)]
unsafe fn fold(x: V, p: V) -> V {
    unsafe { _mm256_min_epu32(x, _mm256_sub_epi32(x, p)) }
}
/// The high half of each lane of `x` beside the high half of each lane of `y`.
#[inline(always)]
unsafe fn merge(x: V, y: V) -> V {
    unsafe { _mm256_blend_epi32::<0xaa>(hi(x), y) }
}
#[inline(always)]
unsafe fn load(p: *const V) -> V {
    unsafe { _mm256_loadu_si256(p) }
}
#[inline(always)]
unsafe fn store(p: *mut V, x: V) {
    unsafe { _mm256_storeu_si256(p, x) }
}
#[inline(always)]
unsafe fn add(x: V, y: V) -> V {
    unsafe { _mm256_add_epi32(x, y) }
}
#[inline(always)]
unsafe fn sub(x: V, y: V) -> V {
    unsafe { _mm256_sub_epi32(x, y) }
}
#[inline(always)]
unsafe fn mul(x: V, y: V) -> V {
    unsafe { _mm256_mul_epu32(x, y) }
}
/// `x * w + ((x * nw) mod 2^32) * q` on the low halves, a multiple of `2^32` whose high half is `x * w / 2^32 mod q`,
/// below `2q` for `x < 4q`.
#[inline(always)]
unsafe fn mont(x: V, w: V, nw: V, q: V) -> V {
    unsafe { _mm256_add_epi64(mul(x, w), mul(mul(x, nw), q)) }
}
/// Both halves of `x` times the twiddle `w`, each below `2q` for halves below `4q`.
#[inline(always)]
unsafe fn times(x: V, w: V, q: V) -> V {
    unsafe {
        let nw = hi(w);
        merge(mont(x, w, nw, q), mont(hi(x), w, nw, q))
    }
}
/// `x mod q` for every i64, below `4q`: one Montgomery reduction of `lo * 2^32 + hi * 2^64`, `hi` signed, plus `q * 2^32`
/// to keep the sum positive.
#[inline(always)]
unsafe fn lift(x: i64) -> V {
    const fn r(q: u32) -> i64 {
        ((1u64 << 32) % q as u64) as i64
    }
    const fn r2(q: u32) -> i64 {
        ((1u128 << 64) % q as u128) as i64
    }
    unsafe {
        let q = prime();
        let r = _mm256_set_epi64x(r(Q[3]), r(Q[2]), r(Q[1]), r(Q[0]));
        let r2 = _mm256_set_epi64x(r2(Q[3]), r2(Q[2]), r2(Q[1]), r2(Q[0]));
        let xx = _mm256_set1_epi64x(x);
        let t = _mm256_add_epi64(mul(xx, r), _mm256_mul_epi32(hi(xx), r2));
        let m = mul(t, _mm256_sub_epi64(q, _mm256_set1_epi64x(2)));
        let v = _mm256_add_epi64(t, mul(m, q));
        _mm256_add_epi64(v, _mm256_slli_epi64::<32>(q))
    }
}

/// Reads the `n` coefficients of `src` into the `n / 2` registers of `dst`, through the conjugate-invariant fold with
/// `CI`.
///
/// # Safety
///
/// `src` holds `n` words and `dst` `n / 2` registers.
#[inline(always)]
unsafe fn first<const CI: bool>(dst: *mut V, src: *const i64, n: usize, imag: V) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for j in 0..n / 2 {
            let i = 2 * j;
            let x = merge(lift(*src.add(i)), lift(*src.add(i + 1)));
            let z = if CI {
                let y = merge(lift(if i == 0 { 0 } else { *src.add(n - i) }), lift(*src.add(n - i - 1)));
                sub(add(fold(x, p), p), times(y, imag, q))
            } else {
                x
            };
            store(dst.add(j), z);
        }
    }
}

/// One layer of `blocks` butterfly blocks of `2 * half` registers, block `b` on twiddle `m + b`: Cooley-Tukey outputs
/// below `4q`, Gentleman-Sande outputs below `2q` with `INV`.
///
/// # Safety
///
/// `data` holds `2 * blocks * half` registers and `tw` the entries up to `m + blocks`.
#[inline(always)]
unsafe fn layer<const INV: bool>(data: *mut V, tw: *const W, m: usize, blocks: usize, half: usize) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for block in 0..blocks {
            let a = data.add(block * 2 * half);
            let b = a.add(half);
            let w = load(tw.add(m + block).cast());
            for i in 0..half {
                let u = load(a.add(i));
                let v = load(b.add(i));
                if INV {
                    store(a.add(i), fold(add(u, v), p));
                    store(b.add(i), times(sub(add(u, p), v), w, q));
                } else {
                    let u = fold(u, p);
                    let t = times(v, w, q);
                    store(a.add(i), add(u, t));
                    store(b.add(i), sub(add(u, p), t));
                }
            }
        }
    }
}

/// Two layers in one pass over `m` blocks of four quarters of `quarter` registers, so the wide layers read and write
/// each register once per two layers.
///
/// # Safety
///
/// `data` holds `4 * m * quarter` registers and `tw` the entries up to `4 * m`.
#[inline(always)]
unsafe fn pair_layer<const INV: bool>(data: *mut V, tw: *const W, m: usize, quarter: usize) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for block in 0..m {
            let at = data.add(block * 4 * quarter);
            let u = load(tw.add(m + block).cast());
            let v = load(tw.add(2 * (m + block)).cast());
            let w = load(tw.add(2 * (m + block) + 1).cast());
            for i in 0..quarter {
                let x0 = at.add(i);
                let x1 = x0.add(quarter);
                let x2 = x1.add(quarter);
                let x3 = x2.add(quarter);
                let (a, b, c, d) = (load(x0), load(x1), load(x2), load(x3));
                if INV {
                    let s = fold(add(a, b), p);
                    let t = fold(add(c, d), p);
                    let f = times(sub(add(a, p), b), v, q);
                    let g = times(sub(add(c, p), d), w, q);
                    store(x0, fold(add(s, t), p));
                    store(x1, fold(add(f, g), p));
                    store(x2, times(sub(add(s, p), t), u, q));
                    store(x3, times(sub(add(f, p), g), u, q));
                } else {
                    let a = fold(a, p);
                    let c = times(c, u, q);
                    let b = fold(b, p);
                    let d = times(d, u, q);
                    let s = fold(add(a, c), p);
                    let t = fold(sub(add(a, p), c), p);
                    let f = times(add(b, d), v, q);
                    let g = times(sub(add(b, p), d), w, q);
                    store(x0, add(s, f));
                    store(x1, sub(add(s, p), f));
                    store(x2, add(t, g));
                    store(x3, sub(add(t, p), g));
                }
            }
        }
    }
}

/// The butterfly between the two coefficients of each register, against the packed layout of four primes per
/// coefficient: forward, the last layer, reduced to canonical residues and written in that layout; with `INV`, the
/// first inverse layer, read from it. Twiddle `i` serves register `i`.
///
/// # Safety
///
/// `src` and `dst` hold `len` registers and `tw` `len` entries; inverse inputs are canonical.
#[inline(always)]
unsafe fn edge<const INV: bool>(dst: *mut V, src: *const V, tw: *const W, len: usize) {
    unsafe {
        let q = prime();
        let p = add(q, q);
        for i in 0..len {
            let w = load(tw.add(i).cast());
            let mut x = load(src.add(i));
            if INV {
                x = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                let y = hi(x);
                let a = add(x, y);
                let b = mont(sub(add(x, p), y), w, hi(w), q);
                store(dst.add(i), _mm256_blend_epi32::<0xaa>(a, b));
            } else {
                let a = fold(x, p);
                let b = hi(mont(hi(x), w, hi(w), q));
                let u = fold(fold(add(a, b), p), q);
                let v = fold(fold(sub(add(a, p), b), p), q);
                let pair = _mm256_blend_epi32::<0xaa>(u, _mm256_slli_epi64::<32>(v));
                store(
                    dst.add(i),
                    _mm256_permutevar8x32_epi32(pair, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)),
                );
            }
        }
    }
}

/// The transform of the `n / 2` registers at `data`: forward in place, or inverse from the packed limb at `src`.
/// The wide layers run over all of `data`, the others subtree by subtree of [`BLOCK`] coefficients, or of `n` below.
///
/// # Safety
///
/// `data` and `src` hold `n / 2` registers and `tw` `n` entries, `n` a power of two from [`MIN_DEGREE`].
unsafe fn ntt<const INV: bool>(data: *mut V, src: *const V, n: usize, tw: *const W) {
    let block_n = BLOCK.min(n);
    let blocks = n / block_n;
    unsafe {
        if !INV {
            let mut m = 1;
            while 4 * m <= blocks {
                pair_layer::<false>(data, tw, m, n / (8 * m));
                m *= 4;
            }
            if m < blocks {
                layer::<false>(data, tw, m, m, n / (4 * m));
            }
        }
        for block in 0..blocks {
            let offset = block * block_n / 2;
            let at = data.add(offset);
            if INV {
                edge::<true>(at, src.add(offset), tw.add(n / 2 + offset), block_n / 2);
                let mut m = block_n / 4;
                while m > 0 {
                    layer::<true>(at, tw, (blocks + block) * m, m, block_n / (4 * m));
                    m /= 2;
                }
            } else {
                let mut m = 1;
                while m < block_n / 2 {
                    layer::<false>(at, tw, (blocks + block) * m, m, block_n / (4 * m));
                    m *= 2;
                }
                edge::<false>(at, at, tw.add(n / 2 + offset), block_n / 2);
            }
        }
        if INV {
            let mut m = blocks / 2;
            while m >= 2 {
                pair_layer::<true>(data, tw, m / 2, n / (4 * m));
                m /= 4;
            }
            if m == 1 {
                layer::<true>(data, tw, 1, 1, n / 4);
            }
        }
    }
}

/// The forward transform of the `n` coefficients of `src` into the packed limb `dst`, as the split transform writes it.
pub(super) fn forward(t: &PackedTable, n: usize, src: &[i64], dst: &mut [u32]) {
    t.check(n);
    assert!(
        src.len() == n && dst.len() >= 4 * n,
        "packed transform: a limb of the degree required"
    );
    let dst = dst.as_mut_ptr().cast();
    // SAFETY: `src` holds n words and `dst` 4n, the n / 2 registers of the transform; `t` has the n entries of degree n.
    unsafe {
        if t.ci {
            first::<true>(dst, src.as_ptr(), n, load(t.imag.0.as_ptr().cast()));
        } else {
            first::<false>(dst, src.as_ptr(), n, _mm256_setzero_si256());
        }
        ntt::<false>(dst, dst, n, t.fwd.as_ptr());
    }
}

/// The inverse transform of the packed limb `src` of canonical residues into the `2 * n` words of `tmp`, each residue
/// below `2q`, for [`reconstruct`].
pub(super) fn inverse(t: &PackedTable, n: usize, src: &[u32], tmp: &mut [u64]) {
    t.check(n);
    assert!(
        src.len() == 4 * n && tmp.len() >= 2 * n,
        "packed transform: a limb of the degree and 2n words required"
    );
    // SAFETY: `src` holds 4n words and `tmp` at least 2n, the n / 2 registers of the transform; `t` has n entries.
    unsafe { ntt::<true>(tmp.as_mut_ptr().cast(), src.as_ptr().cast(), n, t.inv.as_ptr()) }
}

#[inline(always)]
unsafe fn repeat(x: u128) -> V {
    unsafe { _mm256_set1_epi64x(x as i64) }
}
/// Arithmetic shift right by 60 of each lane.
#[inline(always)]
unsafe fn sar60(x: V) -> V {
    unsafe { _mm256_sub_epi64(_mm256_srli_epi64::<60>(_mm256_add_epi64(x, repeat(1 << 63))), repeat(8)) }
}
/// `x * p` for `x` below 2^32 and `p` below 2^64.
#[inline(always)]
unsafe fn small_multiple(x: V, p: u128) -> V {
    unsafe { _mm256_add_epi64(mul(x, repeat(p)), _mm256_slli_epi64::<32>(mul(x, repeat(p >> 32)))) }
}

/// The centred values of four coefficients from their CRT-weighted canonical residues, written as four i128 at `dst`.
/// Register `c` of `v` holds coefficient `c`, its residue modulo prime `i` in the low half of lane `i`. Each `P / q` splits into three 30-bit chunks; the weighted sum
/// `V = h * 2^60 + l`, below `4P` with `l` below `5 * 2^60`, gives the quotient estimate `(h + P / 2^61) >> 60`, at most
/// one low, which a signed carry of the remainder against `ceil(P / 2)` corrects.
///
/// # Safety
///
/// `dst` holds four i128.
#[inline(always)]
unsafe fn reconstruct4(dst: *mut i128, v: [V; 4]) {
    unsafe {
        let l01 = _mm256_unpacklo_epi64(v[0], v[1]);
        let h01 = _mm256_unpackhi_epi64(v[0], v[1]);
        let l23 = _mm256_unpacklo_epi64(v[2], v[3]);
        let h23 = _mm256_unpackhi_epi64(v[2], v[3]);
        let x = [
            _mm256_permute2x128_si256::<0x20>(l01, l23),
            _mm256_permute2x128_si256::<0x20>(h01, h23),
            _mm256_permute2x128_si256::<0x31>(l01, l23),
            _mm256_permute2x128_si256::<0x31>(h01, h23),
        ];
        const B: u128 = 1 << 30;
        const H: u128 = B * B;
        let mut acc = [_mm256_setzero_si256(); 3];
        for (i, &xi) in x.iter().enumerate() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_epi64(*a, mul(xi, repeat(((P / Q[i] as u128) >> (30 * j)) % B)));
            }
        }
        let l = _mm256_add_epi64(acc[0], _mm256_slli_epi64::<30>(_mm256_and_si256(acc[1], repeat(B - 1))));
        let h = _mm256_add_epi64(acc[2], _mm256_srli_epi64::<30>(acc[1]));
        let k = _mm256_srli_epi64::<60>(_mm256_add_epi64(h, repeat((P / 2) / H)));
        let l = _mm256_sub_epi64(l, small_multiple(k, P % H));
        let h = _mm256_sub_epi64(h, small_multiple(k, P / H));
        const C: u128 = P / 2 + 1;
        let carry = sar60(_mm256_sub_epi64(l, repeat(C % H)));
        let mask = _mm256_cmpgt_epi64(_mm256_add_epi64(h, carry), repeat(C / H - 1));
        let l = _mm256_sub_epi64(l, _mm256_and_si256(mask, repeat(P % H)));
        let h = _mm256_sub_epi64(h, _mm256_and_si256(mask, repeat(P / H)));
        let h = _mm256_add_epi64(h, sar60(l));
        let lo = _mm256_or_si256(_mm256_and_si256(l, repeat(H - 1)), _mm256_slli_epi64::<60>(h));
        let hi = _mm256_sub_epi64(_mm256_srli_epi64::<4>(_mm256_add_epi64(h, repeat(1 << 63))), repeat(1 << 59));
        let a = _mm256_unpacklo_epi64(lo, hi);
        let b = _mm256_unpackhi_epi64(lo, hi);
        store(dst.cast(), _mm256_permute2x128_si256::<0x20>(a, b));
        store(dst.add(2).cast(), _mm256_permute2x128_si256::<0x31>(a, b));
    }
}

/// Scales the `n / 2` registers of `src` by `n^-1` and the CRT weights, undoes the conjugate-invariant fold with `CI`,
/// and writes the `n` centred coefficients at `dst`.
///
/// # Safety
///
/// `src` holds `n / 2` registers of halves below `2q` and `dst` `n` i128, `n` a multiple of eight.
unsafe fn finish<const CI: bool>(dst: *mut i128, src: *const V, n: usize, t: &PackedTable) {
    unsafe {
        let q = prime();
        let (finish, constant) = &t.scales[n.ilog2() as usize];
        let w = load(finish.0.as_ptr().cast());
        let imag = load(t.imag.0.as_ptr().cast());
        let constant = load(constant.0.as_ptr().cast());
        for i in (0..n / 2).step_by(4) {
            let mut u = [_mm256_setzero_si256(); 4];
            for (j, uj) in u.iter_mut().enumerate() {
                let x = load(src.add(i + j));
                let r = if CI {
                    let a = load(src.add((n / 2 - i - j) & (n / 2 - 1)));
                    let b = load(src.add(n / 2 - i - j - 1));
                    let y = _mm256_blend_epi32::<0xaa>(a, b);
                    let z = add(x, times(y, imag, q));
                    if i + j == 0 {
                        merge(mont(x, constant, hi(constant), q), mont(hi(z), w, hi(w), q))
                    } else {
                        times(z, w, q)
                    }
                } else {
                    times(x, w, q)
                };
                *uj = fold(r, dup(q));
            }
            // Each register holds two coefficients per prime: the pairs of two registers make four coefficients.
            for j in 0..2 {
                let x = u[2 * j];
                let y = u[2 * j + 1];
                reconstruct4(dst.add(2 * i + 4 * j), [x, hi(x), y, hi(y)]);
            }
        }
    }
}

/// The `n` centred coefficients of the inverse output `tmp` of [`inverse`], into `dst`.
pub(super) fn reconstruct(t: &PackedTable, n: usize, tmp: &[u64], dst: &mut [i128]) {
    t.check(n);
    assert!(
        tmp.len() >= 2 * n && dst.len() >= n,
        "packed transform: 2n words and n coefficients required"
    );
    // SAFETY: `tmp` holds the n / 2 registers [`inverse`] wrote and `dst` n i128; n is a multiple of eight.
    unsafe {
        if t.ci {
            finish::<true>(dst.as_mut_ptr(), tmp.as_ptr().cast(), n, t)
        } else {
            finish::<false>(dst.as_mut_ptr(), tmp.as_ptr().cast(), n, t)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt4x30::{NTT4x30Avx, split_tables};
    use poulpy_cpu_portable::kernels::ntt4x30::fused::{self, lift as split_lift};
    use poulpy_hal::layouts::{ConjugateInvariant, Module, Ring, Standard};

    const EDGES: [i64; 8] = [0, 1, -1, i64::MIN, i64::MAX, 1 << 51, -(1 << 51), (1 << 32) - 1];

    fn parity<R: Ring>(module: &Module<NTT4x30Avx>, t: &PackedTable, n: usize, ci: bool) {
        let tables = split_tables(module);
        let mut rng = module.source([29; 32]);
        let mut a: Vec<i64> = (0..n).map(|_| rng.next_i64()).collect();
        for (k, &e) in EDGES.iter().enumerate().take(n / 2) {
            a[k] = e;
            a[n / 2 + k] = e;
            a[n - 1 - k] = e;
        }
        let (mut have, mut want) = (vec![0u32; 4 * n], vec![0u32; 4 * n]);
        let mut tmp = vec![0u64; 4 * n];
        forward(t, n, &a, &mut have);
        fused::dft_limb_with::<NTT4x30Avx, R>(tables, n, &mut want, &a, &mut tmp);
        assert!(have == want, "forward at n = {n}, ci = {ci}");

        let mut r: Vec<u32> = (0..4 * n).map(|i| (rng.next_i64() as u64 % Q[i % 4] as u64) as u32).collect();
        for k in 0..8.min(n) {
            r[4 * k..4 * k + 4].copy_from_slice(&if k % 2 == 0 { [0; 4] } else { Q.map(|q| q - 1) });
            r[4 * (n - 1 - k)..4 * (n - k)].copy_from_slice(&Q.map(|q| q - 1));
        }
        let (mut have, mut want) = (vec![0i128; n], vec![0i128; n]);
        inverse(t, n, &r, &mut tmp);
        reconstruct(t, n, &tmp, &mut have);
        fused::idft_limb::<NTT4x30Avx, R>(tables, n, &mut want, &r, &mut tmp);
        assert!(have == want, "inverse at n = {n}, ci = {ci}");
    }

    /// Forward and inverse against the split transform at every degree on both rings, from one table of the largest
    /// degree, on every i64 input and on canonical residues at both ends of their range.
    #[test]
    fn packed_parity_full_degree() {
        let module = Module::<NTT4x30Avx>::new(MAX_DEGREE as _);
        let (standard, invariant) = (PackedTable::new(MAX_DEGREE, false), PackedTable::new(MAX_DEGREE, true));
        for log_n in MIN_DEGREE.ilog2()..=MAX_DEGREE.ilog2() {
            parity::<Standard>(&module, &standard, 1 << log_n, false);
            parity::<ConjugateInvariant>(&module, &invariant, 1 << log_n, true);
        }
    }

    /// The CRT lift of `reconstruct4` against the split transform's around zero, `P / 2` and `P`.
    #[test]
    fn packed_reconstruct_boundaries() {
        for value in [0, 1, 2, P / 2 - 1, P / 2, P / 2 + 1, P / 2 + 2, P - 2, P - 1] {
            let residues: [u32; 4] = std::array::from_fn(|i| ((value % Q[i] as u128) * CRT[i] as u128 % Q[i] as u128) as u32);
            let mut out = [0i128; 4];
            // SAFETY: `out` holds four i128.
            unsafe {
                let x = _mm256_set_epi64x(residues[3] as i64, residues[2] as i64, residues[1] as i64, residues[0] as i64);
                reconstruct4(out.as_mut_ptr(), [x; 4]);
            }
            assert_eq!(out, [split_lift(value); 4], "value {value}");
        }
    }

    /// `ROOT` has order exactly `2^LOG_ROOT_ORDER` modulo each prime.
    #[test]
    fn packed_root_order() {
        for i in 0..4 {
            assert_eq!(pow(ROOT[i], 1 << LOG_ROOT_ORDER, Q[i]), 1);
            assert_eq!(pow(ROOT[i], 1 << (LOG_ROOT_ORDER - 1), Q[i]), Q[i] - 1);
        }
    }
}
