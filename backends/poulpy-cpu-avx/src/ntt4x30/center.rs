//! The AVX2 kernels of the gadget product `gglwe_product_digits_strided` on packed operands: [`apply`] for the
//! rank-one keys of a few rows, [`general`] for every other shape.
//!
//! [`apply`] centres its inputs and reads the prepared key unchanged, unsigned in its two packed planes: a multiple of
//! each prime, precomputed per digit and added to every dot product, keeps the centred sums non-negative.
use core::arch::x86_64::*;
use poulpy_cpu_portable::kernels::{
    SendPtr,
    ntt4x30::fused::{CENTERED_TERMS, Fold, GadgetTerm, LAZY, check_gadget_general, check_rank_one, general_worker_words, spans},
};
use poulpy_hal::execution::TaskExecutor;

use super::arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, canonical};

type V = __m256i;
type Pair = [V; 2];

/// Accumulator columns per pass of [`apply`]: twelve of the sixteen ymm registers, the widest tile that leaves
/// room for the input and key loads.
const TILE: usize = 6;

/// Key rows [`apply`] takes: one kernel is built per row count.
const MAX_ROWS: usize = 7;
/// Digits [`apply`] takes: the length of its table of per-digit biases, less one.
const MAX_DIGITS: usize = 16;
/// Digits below which [`general`] is faster than [`apply`].
const MIN_DIGITS: usize = 4;
/// Output limbs [`apply`] takes: its two planes of output columns live on the stack.
const MAX_OUTPUT_LIMBS: usize = 33;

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
    unsafe fn store(&self, f: usize, mut v: [V; 2]) {
        unsafe {
            let dst = self.out.add(f * 4 * self.n + 16 * self.bp);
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
            // Canonical sums stay below 2q < 2^31: the wrapped difference is the larger when no subtraction is due.
            let add = |v: &mut [V; 2], p: *const u32| {
                for (i, vi) in v.iter_mut().enumerate() {
                    let s = _mm256_add_epi32(*vi, _mm256_loadu_si256(p.add(8 * i).cast()));
                    *vi = _mm256_min_epu32(s, _mm256_sub_epi32(s, q));
                }
            };
            if self.fold.accumulate {
                add(&mut v, dst);
            }
            if let Some(limb) = self.fold.addend(self.n, self.res_cols, f) {
                add(&mut v, limb.as_ptr().add(16 * self.bp));
            }
            _mm256_storeu_si256(dst.cast(), v[0]);
            _mm256_storeu_si256(dst.add(8).cast(), v[1]);
        }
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
// The high dword of an x lane is ignored by vpmuldq. `CENTER` maps the residues to [-q/2, q/2].
#[inline(always)]
unsafe fn inputs<const CENTER: bool>(p: *const u32) -> [V; 4] {
    unsafe {
        let q = _mm_setr_epi32(Q_VEC[0] as i32, Q_VEC[1] as i32, Q_VEC[2] as i32, Q_VEC[3] as i32);
        let half = _mm_srli_epi32::<1>(q);
        let mut v = [_mm_setzero_si128(); 4];
        for (i, t) in v.iter_mut().enumerate() {
            let a = _mm_loadu_si128(p.add(4 * i).cast());
            *t = if CENTER {
                _mm_sub_epi32(a, _mm_and_si128(q, _mm_cmpgt_epi32(a, half)))
            } else {
                a
            };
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
    x: &[Pair; CENTERED_TERMS],
    y: *const V,
    d: usize,
    k: usize,
    o: usize,
    out: &mut [V; 2 * MAX_OUTPUT_LIMBS],
) {
    unsafe {
        let q = [_mm256_set1_epi64x(Q_VEC[P] as i64), _mm256_set1_epi64x(Q_VEC[P + 1] as i64)];
        let mut bias = [[_mm256_setzero_si256(); 2]; MAX_DIGITS + 1];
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
    sink: &Sink<'_>,
) {
    unsafe {
        let mut lo = [[_mm256_setzero_si256(); 2]; CENTERED_TERMS];
        let mut hi = lo;
        // Narrow inputs can reuse a wide key. Skip both absent
        // digits and absent rows, retaining the physical row stride.
        let skip = d.saturating_sub(a);
        let d = d - skip;
        let key = key.wrapping_add(2 * skip * R);
        for i in 0..a {
            let v = inputs::<true>(src.add(i * 4 * n + 16 * bp));
            let j = (d - 1 - i % d) * A + i / d;
            lo[j] = [v[0], v[1]];
            hi[j] = [v[2], v[3]];
        }
        let mut u = [_mm256_setzero_si256(); 2 * MAX_OUTPUT_LIMBS];
        let mut v = u;
        plane::<R, A, 0, T>(&lo, key.add(bp * 2 * k * R), d, k - skip, o, &mut u);
        plane::<R, A, 2, T>(&hi, key.add((bp + n / 4) * 2 * k * R), d, k - skip, o, &mut v);
        for col in 0..2 * o {
            let l = _mm256_unpacklo_epi64(u[col], v[col]);
            let h = _mm256_unpackhi_epi64(u[col], v[col]);
            sink.store(
                col,
                [
                    _mm256_permute2x128_si256::<0x20>(l, h),
                    _mm256_permute2x128_si256::<0x31>(l, h),
                ],
            );
        }
    }
}

/// The key shapes [`apply`] takes. [`general`] is faster below [`MIN_DIGITS`] limbs per digit, and below [`LAZY`]
/// products per sum, where it too reduces each output once.
fn fast_shape(rows: usize, dsize: usize) -> bool {
    (1..=MAX_ROWS).contains(&rows)
        && (MIN_DIGITS..=MAX_DIGITS).contains(&dsize)
        && (LAZY..=CENTERED_TERMS).contains(&(rows * dsize))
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
    if !fast_shape(r, d) || o > MAX_OUTPUT_LIMBS {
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

/// The canonical residues `c[p]` of prime `p` for four coefficients, one per lane, as four packed coefficients.
#[inline(always)]
unsafe fn pack_four(c: [V; 4]) -> [V; 2] {
    unsafe {
        let u = _mm256_or_si256(c[0], _mm256_slli_epi64::<32>(c[1]));
        let v = _mm256_or_si256(c[2], _mm256_slli_epi64::<32>(c[3]));
        let l = _mm256_unpacklo_epi64(u, v);
        let h = _mm256_unpackhi_epi64(u, v);
        [
            _mm256_permute2x128_si256::<0x20>(l, h),
            _mm256_permute2x128_si256::<0x31>(l, h),
        ]
    }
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
        let sink = Sink {
            out: dst.get(),
            n,
            res_cols,
            bp,
            fold,
        };
        let prime = |p: usize| {
            (
                _mm256_set1_epi64x(Q_VEC[p] as i64),
                _mm256_set1_epi64x(BARRETT_MU[p] as i64),
                _mm256_set1_epi64x(POW32[p] as i64),
            )
        };
        let primes = [prime(0), prime(1), prime(2), prime(3)];
        let reduce = |z: &mut [V; 4]| {
            for (zp, &(q, mu, pow)) in z.iter_mut().zip(&primes) {
                *zp = canonical(*zp, q, mu, pow);
            }
        };
        // The inputs of every term, one after another.
        let mut at = 0;
        for term in terms {
            for flat in 0..term.input_limbs() {
                let xv = inputs::<false>(term.src.as_ptr().add(flat * 4 * n + 16 * bp));
                for (t, &v) in xv.iter().enumerate() {
                    _mm256_storeu_si256(x.as_mut_ptr().add(16 * (at + flat) + 4 * t).cast(), v);
                }
            }
            at += term.input_limbs();
        }
        for f in 0..res_flat {
            let mut z = [_mm256_setzero_si256(); 4];
            let mut lazy = 0;
            let mut at = 0;
            for term in terms {
                let (a_cols, dsize, cols_out, key) = (term.a_cols, term.dsize, term.cols_out, term.key);
                let (nrows, ncols) = (term.cols_in * term.rows, cols_out * term.key_size);
                let (col_stride, bp_stride) = (nrows * 4, ncols * nrows * 4);
                let pair_stride = n / 4 * bp_stride;
                let x = x.as_ptr().add(16 * at);
                at += term.input_limbs();
                for (di, digit) in term.digits.chunks_exact(2).enumerate() {
                    let (reach, row_end) = (digit[0] as usize, digit[1] as usize);
                    if f >= reach {
                        continue;
                    }
                    let base = bp * bp_stride + (f + di * cols_out) * col_stride;
                    for r in 0..row_end {
                        let xv = x.add(16 * ((dsize - 1 - di + (r / a_cols) * dsize) * a_cols + r % a_cols));
                        let y0 = _mm256_loadu_si256(key.as_ptr().add(base + 4 * r).cast());
                        let y1 = _mm256_loadu_si256(key.as_ptr().add(pair_stride + base + 4 * r).cast());
                        let xs = |t: usize| _mm256_loadu_si256(xv.add(4 * t).cast());
                        z[0] = _mm256_add_epi64(z[0], _mm256_mul_epu32(xs(0), y0));
                        z[1] = _mm256_add_epi64(z[1], _mm256_mul_epu32(xs(1), _mm256_srli_epi64::<32>(y0)));
                        z[2] = _mm256_add_epi64(z[2], _mm256_mul_epu32(xs(2), y1));
                        z[3] = _mm256_add_epi64(z[3], _mm256_mul_epu32(xs(3), _mm256_srli_epi64::<32>(y1)));
                        lazy += 1;
                        if lazy == LAZY {
                            reduce(&mut z);
                            lazy = 0;
                        }
                    }
                }
            }
            reduce(&mut z);
            sink.store(f, pack_four(z));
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
            let prime = |p: usize| {
                (
                    _mm256_set1_epi64x(Q_VEC[p] as i64),
                    _mm256_set1_epi64x(BARRETT_MU[p] as i64),
                    _mm256_set1_epi64x(POW32[p] as i64),
                )
            };
            let primes = [prime(0), prime(1), prime(2), prime(3)];
            let reduce = |z: &mut [V; 4]| {
                for (zp, &(q, mu, pow)) in z.iter_mut().zip(&primes) {
                    *zp = canonical(*zp, q, mu, pow);
                }
            };
            let first = task * SUM_BLOCKS;
            let tile = SUM_BLOCKS.min(blocks - first);
            let mut f0 = 0;
            while f0 < res_flat {
                let width = SUM_OUTPUTS.min(res_flat - f0);
                let mut z = [[_mm256_setzero_si256(); 4]; SUM_BLOCKS * SUM_OUTPUTS];
                // Products added to any sum since its last reduction.
                let mut pending = 0;
                for term in terms {
                    let (a_cols, dsize, cols_out, key) = (term.a_cols, term.dsize, term.cols_out, term.key);
                    let (nrows, ncols) = (term.cols_in * term.rows, cols_out * term.key_size);
                    let (col_stride, bp_stride) = (nrows * 4, ncols * nrows * 4);
                    let pair_stride = n / 4 * bp_stride;
                    let products: usize = term.digits.chunks_exact(2).map(|digit| digit[1] as usize).sum();
                    if pending > 0 && pending + products > LAZY {
                        z.iter_mut().for_each(&reduce);
                        pending = 0;
                    }
                    // A term of more than `LAZY` products per output reduces as it goes.
                    let inner = products > LAZY;
                    for b in 0..tile {
                        let bp = first + b;
                        for flat in 0..term.input_limbs() {
                            let xv = inputs::<false>(term.src.as_ptr().add(flat * 4 * n + 16 * bp));
                            for (t, &v) in xv.iter().enumerate() {
                                _mm256_storeu_si256(x.as_mut_ptr().add(16 * flat + 4 * t).cast(), v);
                            }
                        }
                        for f in f0..f0 + width {
                            let zf = &mut z[b * SUM_OUTPUTS + f - f0];
                            let mut lazy = 0;
                            for (di, digit) in term.digits.chunks_exact(2).enumerate() {
                                let (reach, row_end) = (digit[0] as usize, digit[1] as usize);
                                if f >= reach {
                                    continue;
                                }
                                let base = bp * bp_stride + (f + di * cols_out) * col_stride;
                                for r in 0..row_end {
                                    let xv = x
                                        .as_ptr()
                                        .add(16 * ((dsize - 1 - di + (r / a_cols) * dsize) * a_cols + r % a_cols));
                                    let y0 = _mm256_loadu_si256(key.as_ptr().add(base + 4 * r).cast());
                                    let y1 = _mm256_loadu_si256(key.as_ptr().add(pair_stride + base + 4 * r).cast());
                                    let xs = |t: usize| _mm256_loadu_si256(xv.add(4 * t).cast());
                                    zf[0] = _mm256_add_epi64(zf[0], _mm256_mul_epu32(xs(0), y0));
                                    zf[1] = _mm256_add_epi64(zf[1], _mm256_mul_epu32(xs(1), _mm256_srli_epi64::<32>(y0)));
                                    zf[2] = _mm256_add_epi64(zf[2], _mm256_mul_epu32(xs(2), y1));
                                    zf[3] = _mm256_add_epi64(zf[3], _mm256_mul_epu32(xs(3), _mm256_srli_epi64::<32>(y1)));
                                    if inner {
                                        lazy += 1;
                                        if lazy == LAZY {
                                            reduce(zf);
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
                        let mut zf = z[b * SUM_OUTPUTS + f - f0];
                        reduce(&mut zf);
                        sink.store(f, pack_four(zf));
                    }
                }
                f0 += width;
            }
        },
    );
}
