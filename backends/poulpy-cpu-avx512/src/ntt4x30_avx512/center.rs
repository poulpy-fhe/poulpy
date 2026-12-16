//! The gadget product `gglwe_product_digits_strided` on packed operands, on 512-bit registers: [`apply`] for the
//! rank-one keys of a few rows, [`general`] for every other shape. Both give the outputs of the gadget product of
//! `NTT4x30Portable`, which `portable_parity` compares them with.
//!
//! A register holds four coefficients of primes 0 and 2 in its two halves, or of primes 1 and 3, and one key register
//! the key's two packed planes for the same four coefficients. [`apply`] centres its inputs and reads the prepared key
//! unchanged, unsigned: a multiple of each prime, precomputed per digit and added to every dot product, keeps the
//! centred sums non-negative.
use std::mem::size_of;

use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::{SendPtr, ntt4x30::primes::Primes30};
use poulpy_hal::{
    execution::TaskExecutor,
    layouts::{
        Backend, CrtWord, HostDataMut, HostDataRef, Ring, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef, ZnxView,
        ZnxViewMut,
    },
};

use super::arithmetic_avx512::{BARRETT_MU, POW32, Q_VEC, canonical};

type Z = __m512i;
/// Accumulators or inputs of primes (0, 2) and (1, 3).
type Pair = [Z; 2];

/// Products a centred sum takes before its one reduction, in [`apply`] and the dense convolution.
pub(super) const CENTERED_TERMS: usize = 32;
/// Products of canonical residues a sum takes between two reductions.
pub(super) const LAZY: usize = 15;
/// Accumulator columns per pass of [`apply`]: sixteen of the thirty-two zmm registers, which leaves the inputs and
/// key loads of seven rows in registers.
const TILE: usize = 8;

// The bounds the sums rest on, checked by the build for each prime. Inputs are canonical.
const _: () = {
    let max = u64::MAX as u128;
    let mut p = 0;
    while p < 4 {
        let q = Q_VEC[p] as u128;
        // Centred sums: each x * y - floor(x / 2) * q, |x| <= (q - 1) / 2 and y < q (or |y| <= (q - 1) / 2,
        // without the q term), is within q^2 / 4 + q / 4, so the total stays within u64 about q * 2^33.
        let span = CENTERED_TERMS as u128 * (q * q / 4 + q);
        assert!(span <= q << 33 && (q << 33) + span <= max);
        // Lazy sums: a canonical value and LAZY products of canonical residues.
        assert!((q - 1) + LAZY as u128 * (q - 1) * (q - 1) <= max);
        p += 1;
    }
};

/// Per-lane constants of primes (0, 2) and (1, 3).
struct Primes {
    q: Pair,
    mu: Pair,
    pow: Pair,
}

impl Primes {
    #[inline(always)]
    unsafe fn new() -> Self {
        unsafe {
            let split = |c: &[u64; 4], p: usize| {
                _mm512_inserti64x4::<1>(_mm512_set1_epi64(c[p] as i64), _mm256_set1_epi64x(c[p + 2] as i64))
            };
            Self {
                q: [split(&Q_VEC, 0), split(&Q_VEC, 1)],
                mu: [split(&BARRETT_MU, 0), split(&BARRETT_MU, 1)],
                pow: [split(&POW32, 0), split(&POW32, 1)],
            }
        }
    }

    #[inline(always)]
    unsafe fn reduce(&self, z: &mut Pair) {
        unsafe {
            for (i, zi) in z.iter_mut().enumerate() {
                *zi = canonical(*zi, self.q[i], self.mu[i], self.pow[i]);
            }
        }
    }

    /// Stores the canonical residues of `z` as four packed coefficients at `dst`.
    #[inline(always)]
    unsafe fn store(&self, dst: *mut u32, mut z: Pair) {
        unsafe {
            self.reduce(&mut z);
            // Lane c holds primes 0 and 1 of coefficient c, lane 4 + c primes 2 and 3.
            let u = _mm512_or_si512(z[0], _mm512_slli_epi64::<32>(z[1]));
            _mm512_storeu_si512(
                dst.cast(),
                _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), u),
            );
        }
    }
}

/// The four packed coefficients at `p` as (primes 0 and 2, primes 1 and 3), one coefficient per lane of each half.
/// The products read the low dword of a lane only. `CENTER` maps the residues to [-q/2, q/2].
#[inline(always)]
unsafe fn inputs<const CENTER: bool>(p: *const u32) -> Pair {
    unsafe {
        let mut v = _mm512_loadu_si512(p.cast());
        if CENTER {
            let q = _mm512_broadcast_i32x4(_mm_setr_epi32(
                Q_VEC[0] as i32,
                Q_VEC[1] as i32,
                Q_VEC[2] as i32,
                Q_VEC[3] as i32,
            ));
            v = _mm512_mask_sub_epi32(v, _mm512_cmpgt_epu32_mask(v, _mm512_srli_epi32::<1>(q)), v, q);
        }
        // Lane c holds primes 0 and 1 of coefficient c, lane 4 + c primes 2 and 3.
        let v = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), v);
        [v, _mm512_srli_epi64::<32>(v)]
    }
}

/// The key vectors of planes 0 and 1 at `p` and `p + plane`, in the low and high halves.
#[inline(always)]
unsafe fn planes(p: *const __m256i, plane: usize) -> Z {
    unsafe {
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(p)),
            _mm256_loadu_si256(p.add(plane)),
        )
    }
}

#[inline(always)]
unsafe fn mac(acc: &mut Pair, x: Pair, y: Z) {
    unsafe {
        acc[0] = _mm512_add_epi64(acc[0], _mm512_mul_epi32(x[0], y));
        acc[1] = _mm512_add_epi64(acc[1], _mm512_mul_epi32(x[1], _mm512_srli_epi64::<32>(y)));
    }
}

// Dense part of the output. Each row vector of x feeds T columns. Key column c, row j is at
// y + c * 2R + j, its second plane R further.
#[inline(always)]
unsafe fn tile<const R: usize, const A: usize, const T: usize>(
    x: *const Pair,
    y: *const __m256i,
    digits: usize,
    bias: Pair,
    primes: &Primes,
    dst: *mut u32,
    stride: usize,
) {
    unsafe {
        let mut z = [bias; T];
        for i in 0..digits {
            for j in 0..A {
                let v = *x.add(i * A + j);
                for (l, zl) in z.iter_mut().enumerate() {
                    mac(zl, v, planes(y.add((2 * i + l) * 2 * R + j), R));
                }
            }
        }
        for (l, &zl) in z.iter().enumerate() {
            primes.store(dst.add(l * stride), zl);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn columns<const R: usize, const A: usize, const T: usize>(
    x: &[Pair; CENTERED_TERMS],
    y: *const __m256i,
    d: usize,
    k: usize,
    o: usize,
    primes: &Primes,
    dst: *mut u32,
    stride: usize,
) {
    unsafe {
        let mut bias = [[_mm512_setzero_si512(); 2]; 17];
        bias[0] = primes.q.map(|q| _mm512_slli_epi64::<33>(q));
        for di in 0..d {
            let mut z = bias[di];
            for v in &x[di * A..(di + 1) * A] {
                for j in 0..2 {
                    z[j] = _mm512_sub_epi64(z[j], _mm512_mul_epi32(_mm512_srai_epi32::<1>(v[j]), primes.q[j]));
                }
            }
            bias[di + 1] = z;
        }
        let mut col = 0;
        while col + T <= 2 * o.min(k + 1 - d) {
            tile::<R, A, T>(
                x.as_ptr(),
                y.add(col * 2 * R),
                d,
                bias[d],
                primes,
                dst.add(col * stride),
                stride,
            );
            col += T;
        }
        while col < 2 * o {
            let live = d.min(k - col / 2);
            tile::<R, A, 2>(
                x.as_ptr(),
                y.add(col * 2 * R),
                live,
                bias[live],
                primes,
                dst.add(col * stride),
                stride,
            );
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
    key: *const __m256i,
    out: *mut u32,
) {
    unsafe {
        let primes = Primes::new();
        let mut x = [[_mm512_setzero_si512(); 2]; CENTERED_TERMS];
        // Narrow inputs can reuse a wide key. Skip both absent
        // digits and absent rows, retaining the physical row stride.
        let skip = d.saturating_sub(a);
        let d = d - skip;
        // Block pair bp holds 2k columns of 2R key vectors.
        let key = key.wrapping_add(bp * 4 * k * R + 2 * skip * 2 * R);
        for i in 0..a {
            x[(d - 1 - i % d) * A + i / d] = inputs::<true>(src.add(i * 4 * n + 16 * bp));
        }
        columns::<R, A, T>(&x, key, d, k - skip, o, &primes, out.add(16 * bp), 4 * n);
    }
}

/// The key shapes [`apply`] takes. [`general`] is faster on keys of several rows below four limbs per digit.
pub(crate) fn fast_shape(rows: usize, dsize: usize) -> bool {
    (1..=7).contains(&rows) && (1..=16).contains(&dsize) && rows * dsize <= CENTERED_TERMS && (rows == 1 || dsize >= 4)
}

/// False for the shapes it does not take, which [`general`] computes. Operands, the prepared key included, hold
/// canonical residues.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply<E: TaskExecutor>(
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
    if !fast_shape(r, d)
        || !n.is_multiple_of(4)
        || n < 4
        || a == 0
        || k < d
        || k > 33
        || o > k - d.saturating_sub(spill)
        || o > k - d.saturating_sub(a)
    {
        return false;
    }
    assert!(src.len() >= 4 * n * a && key.len() >= 8 * n * k * r && out.len() >= 8 * n * o);
    let a = a.min(d * r); // The key restricts the digit count in the reference too.
    let dst = SendPtr::new(out.as_mut_ptr());
    // Each block writes 4 coefficients in each polynomial. All indices
    // are bounded by a, 4*k*r key vectors per block pair, and 2*o. Join before return.
    super::dot::spans::<E>(n / 4, |bp| unsafe {
        macro_rules! run {
            ($rows:expr) => {
                if a <= d {
                    block::<$rows, 1, 2>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), dst.get())
                } else {
                    block::<$rows, $rows, TILE>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), dst.get())
                }
            };
        }
        match r {
            1 => run!(1),
            2 => run!(2),
            3 => run!(3),
            4 => run!(4),
            5 => run!(5),
            6 => run!(6),
            7 => run!(7),
            _ => unreachable!(),
        }
    });
    true
}

/// Words one worker of [`general`] holds: the four-lane inputs of a block of four coefficients, one per input limb.
fn general_worker_words(a_cols: usize, a_size: usize) -> usize {
    a_cols
        .checked_mul(a_size)
        .and_then(|limbs| limbs.checked_mul(16))
        .expect("gadget product: scratch size overflows usize")
        .max(16)
}

/// Scratch bytes of [`gadget_product`] on `workers` workers: two bounds per digit, then each worker's inputs.
pub(crate) fn gadget_product_tmp_bytes(a_cols: usize, a_size: usize, dsize: usize, workers: usize) -> usize {
    workers
        .checked_mul(general_worker_words(a_cols, a_size))
        .and_then(|words| words.checked_add(dsize.checked_mul(2)?))
        .and_then(|words| words.checked_mul(size_of::<u64>()))
        .expect("gadget product: scratch size overflows usize")
}

/// `gglwe_product_digits_strided` for any shape, as the reference product computes it: digit `di` reads
/// input limb `dsize - 1 - di + (r / a_cols) * dsize`, column `r % a_cols`, against key row `r`, and its
/// output column `f` reads key column `f + di * cols_out`, over the digit's active output size.
/// Canonical operands: the sums reduce every [`LAZY`] products. `tmp` holds two words per digit, then the
/// [`general_worker_words`] of each worker.
#[allow(clippy::too_many_arguments)]
fn general<E: TaskExecutor>(
    n: usize,
    out: &mut [u32],
    res_cols: usize,
    res_size: usize,
    src: &[u32],
    a_cols: usize,
    a_size: usize,
    dsize: usize,
    product_limbs: usize,
    key: &[u64],
    rows: usize,
    cols_in: usize,
    cols_out: usize,
    k: usize,
    tmp: &mut [u64],
) {
    assert!(dsize > 0 && n.is_multiple_of(4));
    let (nrows, ncols, res_flat) = (cols_in * rows, cols_out * k, res_cols * res_size);
    // In u64: block pair, then column, then plane, then row of four coefficients.
    let (col_stride, bp_stride) = (nrows * 8, ncols * nrows * 8);
    assert!(src.len() >= 4 * n * a_size * a_cols && key.len() >= n / 4 * bp_stride && out.len() >= 4 * n * res_flat);
    assert!(tmp.len() >= 2 * dsize, "gadget product: scratch below its query");
    let (digits, workers) = tmp.split_at_mut(2 * dsize);
    // Per digit: the output columns it reaches and the rows it reads.
    for (di, digit) in digits.chunks_exact_mut(2).enumerate() {
        let digit_limbs = ((a_size + di) / dsize).min(rows);
        let active = poulpy_core::oep::gglwe_product_digit_output_size(res_size, k, dsize, di, product_limbs);
        digit[0] = ncols.saturating_sub(di * cols_out).min(res_cols * active) as u64;
        digit[1] = (a_cols * digit_limbs).min(nrows) as u64;
    }
    let digits = &*digits;
    let dst = SendPtr::new(out.as_mut_ptr());
    // Each task writes the four coefficients of its block in every output column.
    E::for_each_chunked(n / 4, workers, general_worker_words(a_cols, a_size), |x, bp| unsafe {
        let primes = Primes::new();
        // Each input takes 16 words, two registers.
        let x = x.as_mut_ptr().cast::<Z>();
        for flat in 0..a_size * a_cols {
            let v = inputs::<false>(src.as_ptr().add(flat * 4 * n + 16 * bp));
            _mm512_storeu_si512(x.add(2 * flat).cast(), v[0]);
            _mm512_storeu_si512(x.add(2 * flat + 1).cast(), v[1]);
        }
        for f in 0..res_flat {
            let mut z = [_mm512_setzero_si512(); 2];
            let mut lazy = 0;
            for (di, digit) in digits.chunks_exact(2).enumerate() {
                let (reach, row_end) = (digit[0] as usize, digit[1] as usize);
                if f >= reach {
                    continue;
                }
                let base = key.as_ptr().add(bp * bp_stride + (f + di * cols_out) * col_stride);
                for r in 0..row_end {
                    let xv = x.add(2 * ((dsize - 1 - di + (r / a_cols) * dsize) * a_cols + r % a_cols));
                    let y = planes(base.add(4 * r).cast(), nrows);
                    z[0] = _mm512_add_epi64(z[0], _mm512_mul_epu32(_mm512_loadu_si512(xv.cast()), y));
                    z[1] = _mm512_add_epi64(
                        z[1],
                        _mm512_mul_epu32(_mm512_loadu_si512(xv.add(1).cast()), _mm512_srli_epi64::<32>(y)),
                    );
                    lazy += 1;
                    if lazy == LAZY {
                        primes.reduce(&mut z);
                        lazy = 0;
                    }
                }
            }
            primes.store(dst.get().add(f * 4 * n + 16 * bp), z);
        }
    });
}

/// `gglwe_product_digits_strided` through [`apply`] for the rank-one shapes it takes, else through
/// [`general`] on `tmp`, of [`gadget_product_tmp_bytes`]. `dsize == 0` leaves `res` unchanged.
pub(crate) fn gadget_product<E, Rg, BE>(
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    dsize: usize,
    product_limbs: usize,
    pmat: &VmpPMatBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
) where
    E: TaskExecutor,
    Rg: Ring,
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let n = res.n();
    assert!(
        a.n() == n && pmat.n() == n,
        "gadget product: a.n() {} and pmat.n() {} must equal res.n() {n}",
        a.n(),
        pmat.n()
    );
    if dsize == 0 {
        return;
    }
    let (rows, a_size, k, o) = (pmat.rows(), a.size(), pmat.size(), res.size());
    let (res_cols, a_cols) = (res.cols(), a.cols());
    let (cols_in, cols_out) = (pmat.cols_in(), pmat.cols_out());
    let src: &[u32] = bytemuck::cast_slice(a.raw());
    let key: &[u32] = bytemuck::cast_slice(pmat.raw());
    let out: &mut [u32] = bytemuck::cast_slice_mut(res.raw_mut());
    if res_cols == 2
        && cols_out == 2
        && cols_in == 1
        && a_cols == 1
        && apply::<E>(n, rows, dsize, a_size, k, o, product_limbs, src, key, out)
    {
        return;
    }
    general::<E>(
        n,
        out,
        res_cols,
        o,
        src,
        a_cols,
        a_size,
        dsize,
        product_limbs,
        bytemuck::cast_slice(key),
        rows,
        cols_in,
        cols_out,
        k,
        tmp,
    );
}
