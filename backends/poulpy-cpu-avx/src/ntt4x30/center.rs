//! Joint reduction for rank-one, interleaved digit products.
//!
//! The key remains in the pin's two packed planes. For each digit we
//! precompute a multiple of each prime to add to every dot product. This
//! keeps an unmodified *unsigned* key and gives centered-product bounds.
use super::arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, cond_sub};
use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::SendPtr;
use poulpy_hal::execution::TaskExecutor;

type V = __m256i;
type Pair = [V; 2];

// q*2^33 + sum (x*y - floor(x/2)*q) fits in u64 for <=32 terms,
// abs(x)<=floor(q/2), 0<=y<q. Though partial sums can wrap, the
// complete sum differs from q*2^33 by <=8*q^2+16*q < q*2^33.
// (2^32 mod q) < 2^27, so folding the high word gives t < 2^59.
// floor((t>>28)*floor(2^61/q)/2^33) underestimates by <1 real unit:
// 2^28/q + t/2^61 < 1. One correction suffices.
#[inline(always)]
pub(super) unsafe fn canonical(v: V, q: V, mu: V, pow: V) -> V {
    unsafe {
        let t = _mm256_add_epi64(
            _mm256_and_si256(v, _mm256_set1_epi64x(u32::MAX as i64)),
            _mm256_mul_epu32(_mm256_srli_epi64::<32>(v), pow),
        );
        let quo = _mm256_srli_epi64::<33>(_mm256_mul_epu32(_mm256_srli_epi64::<28>(t), mu));
        cond_sub(_mm256_sub_epi64(t, _mm256_mul_epu32(quo, q)), q)
    }
}

#[inline(always)]
unsafe fn pack<const P: usize>(a: Pair) -> V {
    unsafe {
        let reduce = |v, p: usize| {
            canonical(
                v,
                _mm256_set1_epi64x(Q_VEC[p] as i64),
                _mm256_set1_epi64x(BARRETT_MU[p] as i64),
                _mm256_set1_epi64x(POW32[p] as i64),
            )
        };
        _mm256_or_si256(reduce(a[0], P), _mm256_slli_epi64::<32>(reduce(a[1], P + 1)))
    }
}

// One key vector serves all four coefficients, two primes at a time.
// The high dword of an x lane is ignored by vpmuldq.
#[inline(always)]
unsafe fn inputs(p: *const u32) -> [V; 4] {
    unsafe {
        let q = _mm_setr_epi32(Q_VEC[0] as i32, Q_VEC[1] as i32, Q_VEC[2] as i32, Q_VEC[3] as i32);
        let half = _mm_srli_epi32::<1>(q);
        let mut v = [_mm_setzero_si128(); 4];
        for (i, t) in v.iter_mut().enumerate() {
            let a = _mm_loadu_si128(p.add(4 * i).cast());
            *t = _mm_sub_epi32(a, _mm_and_si128(q, _mm_cmpgt_epi32(a, half)));
        }
        let a = _mm_unpacklo_epi32(v[0], v[1]);
        let b = _mm_unpacklo_epi32(v[2], v[3]);
        let c = _mm_unpackhi_epi32(v[0], v[1]);
        let d = _mm_unpackhi_epi32(v[2], v[3]);
        [
            _mm256_cvtepu32_epi64(_mm_unpacklo_epi64(a, b)),
            _mm256_cvtepu32_epi64(_mm_unpackhi_epi64(a, b)),
            _mm256_cvtepu32_epi64(_mm_unpacklo_epi64(c, d)),
            _mm256_cvtepu32_epi64(_mm_unpackhi_epi64(c, d)),
        ]
    }
}

#[inline(always)]
unsafe fn mac(acc: &mut Pair, x: Pair, y: V) {
    unsafe {
        acc[0] = _mm256_add_epi64(acc[0], _mm256_mul_epi32(x[0], y));
        acc[1] = _mm256_add_epi64(acc[1], _mm256_mul_epi32(x[1], _mm256_srli_epi64::<32>(y)));
    }
}

// Dense part of the output. Each row vector of x feeds T columns.
#[inline(always)]
unsafe fn tile<const R: usize, const A: usize, const P: usize, const T: usize>(
    x: *const Pair,
    y: *const V,
    digits: usize,
    bias: Pair,
    out: *mut V,
) {
    unsafe {
        let mut z = [bias; T];
        for i in 0..digits {
            for j in 0..A {
                let v = *x.add(i * A + j);
                for (l, zl) in z.iter_mut().enumerate() {
                    mac(zl, v, _mm256_loadu_si256(y.add((2 * i + l) * R + j)));
                }
            }
        }
        for (l, &zl) in z.iter().enumerate() {
            *out.add(l) = pack::<P>(zl);
        }
    }
}

#[inline(always)]
unsafe fn plane<const R: usize, const A: usize, const P: usize, const T: usize>(
    x: &[Pair; 32],
    y: *const V,
    d: usize,
    k: usize,
    o: usize,
    out: &mut [V; 66],
) {
    unsafe {
        let q = [_mm256_set1_epi64x(Q_VEC[P] as i64), _mm256_set1_epi64x(Q_VEC[P + 1] as i64)];
        let mut bias = [[_mm256_setzero_si256(); 2]; 17];
        for i in 0..2 {
            bias[0][i] = _mm256_slli_epi64::<33>(q[i]);
        }
        for di in 0..d {
            let mut z = bias[di];
            for v in &x[di * A..(di + 1) * A] {
                for j in 0..2 {
                    z[j] = _mm256_sub_epi64(z[j], _mm256_mul_epi32(_mm256_srai_epi32::<1>(v[j]), q[j]));
                }
            }
            bias[di + 1] = z;
        }
        let mut col = 0;
        while col + T <= 2 * o.min(k + 1 - d) {
            tile::<R, A, P, T>(x.as_ptr(), y.add(col * R), d, bias[d], out.as_mut_ptr().add(col));
            col += T;
        }
        while col < 2 * o {
            let live = d.min(k - col / 2);
            tile::<R, A, P, 2>(x.as_ptr(), y.add(col * R), live, bias[live], out.as_mut_ptr().add(col));
            col += 2;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn block<const R: usize, const A: usize, const T: usize>(
    n: usize,
    a: usize,
    d: usize,
    k: usize,
    o: usize,
    bp: usize,
    src: *const u32,
    key: *const V,
    out: *mut u32,
) {
    unsafe {
        let mut lo = [[_mm256_setzero_si256(); 2]; 32];
        let mut hi = lo;
        // Narrow inputs can reuse a wide key. Skip both absent
        // digits and absent rows, retaining the physical row stride.
        let skip = d.saturating_sub(a);
        let d = d - skip;
        let key = key.wrapping_add(2 * skip * R);
        for i in 0..a {
            let v = inputs(src.add(i * 4 * n + 16 * bp));
            let j = (d - 1 - i % d) * A + i / d;
            lo[j] = [v[0], v[1]];
            hi[j] = [v[2], v[3]];
        }
        let mut u = [_mm256_setzero_si256(); 66];
        let mut v = u;
        plane::<R, A, 0, T>(&lo, key.add(bp * 2 * k * R), d, k - skip, o, &mut u);
        plane::<R, A, 2, T>(&hi, key.add((bp + n / 4) * 2 * k * R), d, k - skip, o, &mut v);
        for col in 0..2 * o {
            let l = _mm256_unpacklo_epi64(u[col], v[col]);
            let h = _mm256_unpackhi_epi64(u[col], v[col]);
            let p = out.add(col * 4 * n + 16 * bp).cast::<V>();
            _mm256_storeu_si256(p, _mm256_permute2x128_si256::<0x20>(l, h));
            _mm256_storeu_si256(p.add(1), _mm256_permute2x128_si256::<0x31>(l, h));
        }
    }
}

/// Return false for unsupported shapes, to defer to the pin.
/// Requires canonical AVX NTT4x30 spectra including in the prepared key.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply<E: TaskExecutor, const T: usize>(
    n: usize,
    r: usize,
    d: usize,
    a: usize,
    k: usize,
    o: usize,
    spill: usize,
    src: &[u32],
    key: &[u32],
    out: &mut [u32],
) -> bool {
    if !matches!(r, 1 | 3 | 5 | 7)
        || !n.is_multiple_of(4)
        || n < 4
        || !(1..=16).contains(&d)
        || a == 0
        || k < d
        || k > 33
        || o > k - d.saturating_sub(spill)
        || o > k - d.saturating_sub(a)
        || d * r > 32
        || !matches!(T, 2 | 4 | 6)
    {
        return false;
    }
    assert!(src.len() >= 4 * n * a && key.len() >= 8 * n * k * r && out.len() >= 8 * n * o);
    let a = a.min(d * r); // The key restricts the digit count in the reference too.
    let dst = SendPtr::new(out.as_mut_ptr());
    // Each block writes 4 coefficients in each polynomial. All indices
    // are bounded by a, 2*k*r per key plane, and 2*o. Join before return.
    let mut workers = [0u8; 6];
    E::for_each_chunked(n / 4, &mut workers, 1, |_, bp| unsafe {
        macro_rules! run {
            ($rows:expr) => {
                if a <= d {
                    block::<$rows, 1, 2>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), dst.get())
                } else {
                    block::<$rows, $rows, T>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), dst.get())
                }
            };
        }
        match r {
            1 => run!(1),
            3 => run!(3),
            5 => run!(5),
            7 => run!(7),
            _ => unreachable!(),
        }
    });
    true
}

/// `gglwe_product_digits_strided` of a rank-one key (one input column, two output columns), through
/// [`apply`]. False on any other shape, which the caller computes.
pub(crate) fn try_gadget_product<E, Rg, BE>(
    res: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'_, BE, Rg>,
    a: &poulpy_hal::layouts::VecZnxDftBackendRef<'_, BE, Rg>,
    dsize: usize,
    product_limbs: usize,
    pmat: &poulpy_hal::layouts::VmpPMatBackendRef<'_, BE, Rg>,
) -> bool
where
    E: TaskExecutor,
    Rg: poulpy_hal::layouts::Ring,
    BE: poulpy_hal::layouts::Backend<
            DftWord = poulpy_hal::layouts::CrtWord<poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30, u32>,
            ZnxWord = i64,
        >,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
{
    use poulpy_hal::layouts::{ZnxView, ZnxViewMut};
    let n = res.n();
    if !(a.n() == n && pmat.n() == n && res.cols() == 2 && pmat.cols_out() == 2 && pmat.cols_in() == 1 && a.cols() == 1) {
        return false;
    }
    let (rows, a_size, k, o) = (pmat.rows(), a.size(), pmat.size(), res.size());
    let src: &[u32] = bytemuck::cast_slice(a.raw());
    let key: &[u32] = bytemuck::cast_slice(pmat.raw());
    let out: &mut [u32] = bytemuck::cast_slice_mut(res.raw_mut());
    match rows {
        7 => apply::<E, 6>(n, rows, dsize, a_size, k, o, product_limbs, src, key, out),
        5 => apply::<E, 4>(n, rows, dsize, a_size, k, o, product_limbs, src, key, out),
        _ => apply::<E, 2>(n, rows, dsize, a_size, k, o, product_limbs, src, key, out),
    }
}
