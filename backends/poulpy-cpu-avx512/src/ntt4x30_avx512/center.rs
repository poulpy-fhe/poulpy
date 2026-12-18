//! The AVX-512 kernels of the gadget product `gglwe_product_digits_strided` on packed operands: [`apply`] for the
//! rank-one keys of a few rows, [`general`] for every other shape.
//!
//! A register holds four coefficients of primes 0 and 2 in its two halves, or of primes 1 and 3, and one key register
//! the key's two packed planes for the same four coefficients. [`apply`] centres its inputs and reads the prepared key
//! unchanged, unsigned: a multiple of each prime, precomputed per digit and added to every dot product, keeps the
//! centred sums non-negative.
use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::{
    SendPtr,
    ntt4x30::fused::{CENTERED_TERMS, Fold, GadgetTerm, LAZY, check_gadget_general, check_rank_one, general_worker_words, spans},
};
use poulpy_hal::execution::TaskExecutor;

use super::arithmetic_avx512::{BARRETT_MU, POW32, Q_VEC, canonical};

type Z = __m512i;
/// Accumulators or inputs of primes (0, 2) and (1, 3).
type Pair = [Z; 2];

/// Accumulator columns per pass of [`apply`]: sixteen of the thirty-two zmm registers, which leaves the inputs and
/// key loads of seven rows in registers.
const TILE: usize = 8;

/// Key rows [`apply`] takes: one kernel is built per row count.
const MAX_ROWS: usize = 7;
/// Digits [`apply`] takes: the length of its table of per-digit biases, less one.
const MAX_DIGITS: usize = 16;
/// Digits below which [`general`] is faster than [`apply`] on keys of several rows.
const MIN_DIGITS: usize = 4;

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

    /// The canonical residues of `z` as four packed coefficients.
    #[inline(always)]
    unsafe fn pack(&self, mut z: Pair) -> Z {
        unsafe {
            self.reduce(&mut z);
            // Lane c holds primes 0 and 1 of coefficient c, lane 4 + c primes 2 and 3.
            let u = _mm512_or_si512(z[0], _mm512_slli_epi64::<32>(z[1]));
            _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), u)
        }
    }
}

/// Where a task stores its outputs: block pair `bp` of the `res_cols` columns at `out`, with what `fold` adds.
struct Sink<'a> {
    out: *mut u32,
    n: usize,
    res_cols: usize,
    bp: usize,
    fold: &'a Fold<'a>,
}

impl Sink<'_> {
    /// Stores the packed residues `v` of the four coefficients of output `f`, plus what the fold adds to them.
    #[inline(always)]
    unsafe fn store(&self, f: usize, mut v: Z) {
        unsafe {
            let dst = self.out.add(f * 4 * self.n + 16 * self.bp);
            let q = _mm512_broadcast_i32x4(_mm_setr_epi32(
                Q_VEC[0] as i32,
                Q_VEC[1] as i32,
                Q_VEC[2] as i32,
                Q_VEC[3] as i32,
            ));
            // Canonical sums stay below 2q < 2^31: the wrapped difference is the larger when no subtraction is due.
            let add = |v: Z, p: *const u32| {
                let s = _mm512_add_epi32(v, _mm512_loadu_si512(p.cast()));
                _mm512_min_epu32(s, _mm512_sub_epi32(s, q))
            };
            if self.fold.accumulate {
                v = add(v, dst);
            }
            if let Some(limb) = self.fold.addend(self.n, self.res_cols, f) {
                v = add(v, limb.as_ptr().add(16 * self.bp));
            }
            _mm512_storeu_si512(dst.cast(), v);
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
    sink: &Sink<'_>,
    f: usize,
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
            sink.store(f + l, primes.pack(zl));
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
    sink: &Sink<'_>,
) {
    unsafe {
        let mut bias = [[_mm512_setzero_si512(); 2]; MAX_DIGITS + 1];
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
            tile::<R, A, T>(x.as_ptr(), y.add(col * 2 * R), d, bias[d], primes, sink, col);
            col += T;
        }
        while col < 2 * o {
            let live = d.min(k - col / 2);
            tile::<R, A, 2>(x.as_ptr(), y.add(col * 2 * R), live, bias[live], primes, sink, col);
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
    sink: &Sink<'_>,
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
        columns::<R, A, T>(&x, key, d, k - skip, o, &primes, sink);
    }
}

/// The key shapes [`apply`] takes. [`general`] is faster on keys of several rows below [`MIN_DIGITS`] limbs per digit.
fn fast_shape(rows: usize, dsize: usize) -> bool {
    (1..=MAX_ROWS).contains(&rows)
        && (1..=MAX_DIGITS).contains(&dsize)
        && rows * dsize <= CENTERED_TERMS
        && (rows == 1 || dsize >= MIN_DIGITS)
}

/// The rank-one gadget product of [`FusedKernels::gadget_rank_one`](poulpy_cpu_portable::kernels::ntt4x30::fused::FusedKernels::gadget_rank_one),
/// on canonical operands, the prepared key included; false for the shapes it does not take, which [`general`]
/// computes.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply<E: TaskExecutor>(
    n: usize,
    r: usize,
    d: usize,
    a: usize,
    k: usize,
    o: usize,
    src: &[u32],
    key: &[u32],
    out: &mut [u32],
    fold: &Fold<'_>,
) -> bool {
    if !fast_shape(r, d) {
        return false;
    }
    check_rank_one(n, r, d, a, k, o, src, key, out, fold);
    let a = a.min(d * r); // The key restricts the digit count in the reference too.
    let dst = SendPtr::new(out.as_mut_ptr());
    // SAFETY: `check_rank_one` bounds the input limbs, the key limbs every output reads, the outputs and the addends,
    // and each block reads and writes its four coefficients of every output column; `spans` joins before returning.
    spans::<E>(n / 4, |bp| unsafe {
        let sink = Sink {
            out: dst.get(),
            n,
            res_cols: 2,
            bp,
            fold,
        };
        macro_rules! run {
            ($rows:expr) => {
                if a <= d {
                    block::<$rows, 1, 2>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), &sink)
                } else {
                    block::<$rows, $rows, TILE>(n, a, d, k, o, bp, src.as_ptr(), key.as_ptr().cast(), &sink)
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

/// The sum of gadget products of any shape of [`FusedKernels::gadget_general`](poulpy_cpu_portable::kernels::ntt4x30::fused::FusedKernels::gadget_general),
/// on canonical operands: each output sums every term before it is stored, reducing every [`LAZY`] products.
pub(super) fn general<E: TaskExecutor>(
    n: usize,
    out: &mut [u32],
    res_cols: usize,
    res_size: usize,
    terms: &[GadgetTerm<'_>],
    workers: &mut [u64],
    fold: &Fold<'_>,
) {
    check_gadget_general(n, out, res_cols, res_size, terms, fold);
    if terms.len() > 1 {
        return sum::<E>(n, out, res_cols, res_size, terms, workers, fold);
    }
    let res_flat = res_cols * res_size;
    let input_limbs: usize = terms.iter().map(GadgetTerm::input_limbs).sum();
    let dst = SendPtr::new(out.as_mut_ptr());
    // SAFETY: `check_gadget_general` bounds every term's key columns, key rows and input limbs for each digit, the
    // outputs and the addends; each task reads and writes the four coefficients of its block in every output column.
    E::for_each_chunked(n / 4, workers, general_worker_words(input_limbs), |x, bp| unsafe {
        let primes = Primes::new();
        let sink = Sink {
            out: dst.get(),
            n,
            res_cols,
            bp,
            fold,
        };
        // Each input takes 16 words, two registers: the inputs of every term, one after another.
        let x = x.as_mut_ptr().cast::<Z>();
        let mut at = 0;
        for term in terms {
            for flat in 0..term.input_limbs() {
                let v = inputs::<false>(term.src.as_ptr().add(flat * 4 * n + 16 * bp));
                _mm512_storeu_si512(x.add(2 * (at + flat)).cast(), v[0]);
                _mm512_storeu_si512(x.add(2 * (at + flat) + 1).cast(), v[1]);
            }
            at += term.input_limbs();
        }
        for f in 0..res_flat {
            let mut z = [_mm512_setzero_si512(); 2];
            let mut lazy = 0;
            let mut at = 0;
            for term in terms {
                let (a_cols, dsize, cols_out) = (term.a_cols, term.dsize, term.cols_out);
                let (nrows, ncols) = (term.cols_in * term.rows, cols_out * term.key_size);
                // In u64: block pair, then column, then plane, then row of four coefficients.
                let (col_stride, bp_stride) = (nrows * 8, ncols * nrows * 8);
                let x = x.add(2 * at);
                at += term.input_limbs();
                for (di, digit) in term.digits.chunks_exact(2).enumerate() {
                    let (reach, row_end) = (digit[0] as usize, digit[1] as usize);
                    if f >= reach {
                        continue;
                    }
                    let base = term.key.as_ptr().add(bp * bp_stride + (f + di * cols_out) * col_stride);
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
            }
            sink.store(f, primes.pack(z));
        }
    });
}

/// Blocks of four coefficients one task of [`sum`] takes: its keys are read in one stretch per term.
const SUM_BLOCKS: usize = 2;
/// Outputs [`sum`] keeps per block between terms, on the stack.
const SUM_OUTPUTS: usize = 64;

/// [`general`] of several terms, checked by the caller: each task holds the sums of [`SUM_BLOCKS`] blocks and up to
/// [`SUM_OUTPUTS`] outputs while it reads one term's key after the other, reducing them before they could exceed
/// [`LAZY`] products.
fn sum<E: TaskExecutor>(
    n: usize,
    out: &mut [u32],
    res_cols: usize,
    res_size: usize,
    terms: &[GadgetTerm<'_>],
    workers: &mut [u64],
    fold: &Fold<'_>,
) {
    let res_flat = res_cols * res_size;
    let input_limbs: usize = terms.iter().map(GadgetTerm::input_limbs).sum();
    let blocks = n / 4;
    let dst = SendPtr::new(out.as_mut_ptr());
    // SAFETY: the caller checked every term's key columns, key rows and input limbs for each digit, the outputs and the
    // addends with `check_gadget_general`; each task reads and writes the four coefficients of its blocks in every
    // output column.
    E::for_each_chunked(
        blocks.div_ceil(SUM_BLOCKS),
        workers,
        general_worker_words(input_limbs),
        |x, task| unsafe {
            let primes = Primes::new();
            // Each input takes 16 words, two registers.
            let x = x.as_mut_ptr().cast::<Z>();
            let first = task * SUM_BLOCKS;
            let tile = SUM_BLOCKS.min(blocks - first);
            let mut f0 = 0;
            while f0 < res_flat {
                let width = SUM_OUTPUTS.min(res_flat - f0);
                let mut z = [[_mm512_setzero_si512(); 2]; SUM_BLOCKS * SUM_OUTPUTS];
                // Products added to any sum since its last reduction.
                let mut pending = 0;
                for term in terms {
                    let (a_cols, dsize, cols_out) = (term.a_cols, term.dsize, term.cols_out);
                    let (nrows, ncols) = (term.cols_in * term.rows, cols_out * term.key_size);
                    // In u64: block pair, then column, then plane, then row of four coefficients.
                    let (col_stride, bp_stride) = (nrows * 8, ncols * nrows * 8);
                    let products: usize = term.digits.chunks_exact(2).map(|digit| digit[1] as usize).sum();
                    if pending > 0 && pending + products > LAZY {
                        z.iter_mut().for_each(|zf| primes.reduce(zf));
                        pending = 0;
                    }
                    // A term of more than `LAZY` products per output reduces as it goes.
                    let inner = products > LAZY;
                    for b in 0..tile {
                        let bp = first + b;
                        for flat in 0..term.input_limbs() {
                            let v = inputs::<false>(term.src.as_ptr().add(flat * 4 * n + 16 * bp));
                            _mm512_storeu_si512(x.add(2 * flat).cast(), v[0]);
                            _mm512_storeu_si512(x.add(2 * flat + 1).cast(), v[1]);
                        }
                        for f in f0..f0 + width {
                            let zf = &mut z[b * SUM_OUTPUTS + f - f0];
                            let mut lazy = 0;
                            for (di, digit) in term.digits.chunks_exact(2).enumerate() {
                                let (reach, row_end) = (digit[0] as usize, digit[1] as usize);
                                if f >= reach {
                                    continue;
                                }
                                let base = term.key.as_ptr().add(bp * bp_stride + (f + di * cols_out) * col_stride);
                                for r in 0..row_end {
                                    let xv = x.add(2 * ((dsize - 1 - di + (r / a_cols) * dsize) * a_cols + r % a_cols));
                                    let y = planes(base.add(4 * r).cast(), nrows);
                                    zf[0] = _mm512_add_epi64(zf[0], _mm512_mul_epu32(_mm512_loadu_si512(xv.cast()), y));
                                    zf[1] = _mm512_add_epi64(
                                        zf[1],
                                        _mm512_mul_epu32(_mm512_loadu_si512(xv.add(1).cast()), _mm512_srli_epi64::<32>(y)),
                                    );
                                    if inner {
                                        lazy += 1;
                                        if lazy == LAZY {
                                            primes.reduce(zf);
                                            lazy = 0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pending = if inner { LAZY - 1 } else { pending + products };
                }
                for b in 0..tile {
                    let sink = Sink {
                        out: dst.get(),
                        n,
                        res_cols,
                        bp: first + b,
                        fold,
                    };
                    for f in f0..f0 + width {
                        sink.store(f, primes.pack(z[b * SUM_OUTPUTS + f - f0]));
                    }
                }
                f0 += width;
            }
        },
    );
}
