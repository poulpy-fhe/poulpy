//! The parts the fused NTT4x30 kernels of the SIMD backends share: the tables and magnitude bounds of the split
//! transform, the operand checks, drivers and scratch sizes of the gadget product and of the convolutions. A backend
//! supplies its instruction-set kernels through [`FusedKernels`](crate::kernels::ntt4x30::fused::FusedKernels).
//!
//! The split transform is a radix-4 NTT on signed 32+32-bit lanes, the four lanes of a coefficient holding its value
//! for each of the four primes, with the negacyclic twist folded into the twiddles. Every kernel that writes a
//! transform-domain residue leaves it canonical, below its prime, and the bounds of the kernels that read them rest on
//! it.
use std::{any::TypeId, mem::size_of};

use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::{
    layouts::{GGLWEInfos, assert_gglwe_product_fused, assert_gglwe_products_sum, prepared::GGLWEPreparedBackendRef},
    oep::{
        GGLWEProductDigitsStridedImpl, MAX_KEYSWITCH_BATCH, gglwe_product_digit_output_size, gglwe_products_sum_derived,
        gglwe_products_sum_tmp_bytes_derived,
    },
    reference::keyswitching::{GGLWEProductDigitsStridedReference, glwe::gglwe_product_limbs},
};
use poulpy_hal::{
    api::{HostBufMut, VecZnxDftAutomorphismPlan},
    execution::{TaskExecutor, scratch_workers_within, worker_count},
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLBackendRef, CnvPVecRBackendRef, ConjugateInvariant, CrtWord, HostDataMut, HostDataRef,
        Module, Ring, ScratchArena, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef, ZnxView, ZnxViewMut,
        check_cnv_dft_term, check_cnv_dft_terms, check_degree,
    },
};

use super::{
    ntt::modq_pow_portable,
    primes::{PrimeSet, PrimeSetCrt4, Primes30},
};
use crate::{
    hal_defaults::take_host_typed,
    kernels::{RightRead, SendPtr, right_read_ntt, with_thread_buffer},
};

/// The four primes, one per lane.
pub const Q_VEC: [u64; 4] = [
    Primes30::Q[0] as u64,
    Primes30::Q[1] as u64,
    Primes30::Q[2] as u64,
    Primes30::Q[3] as u64,
];

/// `2^32 mod q`, one per prime.
pub const POW32: [u64; 4] = {
    let mut p = [0u64; 4];
    let mut k = 0;
    while k < 4 {
        p[k] = ((1u128 << 32) % Q_VEC[k] as u128) as u64;
        k += 1;
    }
    p
};

/// The CRT weights `CRT_CST`, one per prime.
pub const CRT_VEC: [u64; 4] = [
    Primes30::CRT_CST[0] as u64,
    Primes30::CRT_CST[1] as u64,
    Primes30::CRT_CST[2] as u64,
    Primes30::CRT_CST[3] as u64,
];

/// `Q / q`, the product of the three other primes.
const QM: [u128; 4] = {
    let q = [Q_VEC[0] as u128, Q_VEC[1] as u128, Q_VEC[2] as u128, Q_VEC[3] as u128];
    [q[1] * q[2] * q[3], q[0] * q[2] * q[3], q[0] * q[1] * q[3], q[0] * q[1] * q[2]]
};

/// Bits 64 and above of `Q / q`.
pub const QM_HI: [u64; 4] = [
    (QM[0] >> 64) as u64,
    (QM[1] >> 64) as u64,
    (QM[2] >> 64) as u64,
    (QM[3] >> 64) as u64,
];

/// Bits 32 to 63 of `Q / q`.
pub const QM_MID: [u64; 4] = [
    ((QM[0] >> 32) & 0xFFFF_FFFF) as u64,
    ((QM[1] >> 32) & 0xFFFF_FFFF) as u64,
    ((QM[2] >> 32) & 0xFFFF_FFFF) as u64,
    ((QM[3] >> 32) & 0xFFFF_FFFF) as u64,
];

/// Bits 0 to 31 of `Q / q`.
pub const QM_LO: [u64; 4] = [
    (QM[0] & 0xFFFF_FFFF) as u64,
    (QM[1] & 0xFFFF_FFFF) as u64,
    (QM[2] & 0xFFFF_FFFF) as u64,
    (QM[3] & 0xFFFF_FFFF) as u64,
];

/// `Q`, the product of the four primes.
pub const TOTAL_Q: u128 = QM[0] * Q_VEC[0] as u128;

/// The multiples of `Q` a CRT sum below `4 Q` subtracts, by its bits 120 and 121.
pub const TOTAL_Q_MULT: [u128; 4] = [0, TOTAL_Q, TOTAL_Q * 2, TOTAL_Q * 3];

/// Both words of a twiddle, `r` and `r * 2^32 mod q`, centred to within `(q - 1) / 2`.
pub fn twiddle(r: u64, q: u64) -> u64 {
    let center = |v: u64| if v > q / 2 { v as i64 - q as i64 } else { v as i64 };
    center(r) as u32 as u64 | ((center((r << 32) % q) as u64) << 32)
}

/// The twiddles of the split transform for every degree a module serves, built with the module.
pub struct SplitTables {
    log_min_n: usize,
    /// Forward and inverse twiddles of the largest degree, bit-reversed: the first `n` are those of degree `n`.
    root: Vec<[u64; 4]>,
    inv: Vec<[u64; 4]>,
    /// A square root of -1.
    i: [u64; 4],
    /// Indexed by `log2(n) - log_min_n`.
    degrees: Vec<DegreeTables>,
}

/// The tables of one degree.
struct DegreeTables {
    scale: [u64; 4],
    basis: Vec<[u64; 4]>,
    undo: Vec<[u64; 4]>,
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
    pub fn new(min_n: usize, max_n: usize) -> Self {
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
    pub fn plan(&self, n: usize) -> SplitPlan<'_> {
        let k = (n.trailing_zeros() as usize).wrapping_sub(self.log_min_n);
        assert!(
            n.is_power_of_two() && k < self.degrees.len(),
            "split transform: no table of degree {n}"
        );
        let d = &self.degrees[k];
        SplitPlan {
            root: &self.root[..n],
            inv: &self.inv[..n],
            i: self.i,
            scale: d.scale,
            basis: &d.basis,
            undo: &d.undo,
        }
    }
}

/// The tables a transform of one degree reads, as [`twiddle`] words.
pub struct SplitPlan<'a> {
    /// Forward twiddles, bit-reversed.
    pub root: &'a [[u64; 4]],
    /// Inverse twiddles, bit-reversed.
    pub inv: &'a [[u64; 4]],
    /// A square root of -1, which the conjugate-invariant twist reads.
    pub i: [u64; 4],
    /// The inverse scale, `n^-1` times the CRT weight.
    pub scale: [u64; 4],
    /// The conjugate-invariant twist `alpha^-j`.
    pub basis: &'a [[u64; 4]],
    /// The inverse of the twist, which carries the scale.
    pub undo: &'a [[u64; 4]],
}

impl SplitPlan<'_> {
    /// Asserts that the plan holds the tables of degree `n`, a power of two from 8, the conjugate-invariant twists
    /// included with `CI`, as [`SplitTables::plan`] builds them.
    pub fn check<const CI: bool>(&self, n: usize) {
        assert!(
            n.is_power_of_two()
                && n >= 8
                && self.root.len() >= n
                && self.inv.len() >= n
                && (!CI || (self.basis.len() >= n && self.undo.len() >= n)),
            "split transform: the plan holds no tables of this degree"
        );
    }
}

/// The product of `factors`, or `None` past `usize`.
fn words(factors: &[usize]) -> Option<usize> {
    factors.iter().try_fold(1usize, |product, &f| product.checked_mul(f))
}

/// Whether a slice of `len` words holds the product of `factors`.
fn holds(len: usize, factors: &[usize]) -> bool {
    words(factors).is_some_and(|w| len >= w)
}

/// The largest centred twiddle word, `(q - 1) / 2`, over the four primes.
const HALF_Q: u64 = (Q_VEC[0] - 1) / 2;

/// `|mul(x, w)|` for `|x| <= x`, where `mul` takes `x = hi * 2^32 + lo`, `lo` its signed low word, to
/// `lo * r + hi * (r * 2^32 mod q)`, `w` the [`twiddle`] of `r`: `lo` is within 2^31 and `hi` within
/// `(x + 2^31) / 2^32`.
pub const fn mul_bound(x: u64) -> u64 {
    assert!(x <= i64::MAX as u64 - (1 << 31));
    ((1 << 31) + ((x + (1 << 31)) >> 32)) * HALF_Q
}

/// `|fold(x)|` for every i64, where `fold` adds the unsigned low word of `x` to its signed high word times
/// `2^32 mod q`: the high word is within 2^31, `2^32 mod q` below 2^27.
pub const FOLD: u64 = (1 << 31) * (1 << 27) + (1 << 32);

/// Bound on the entries of every forward pass.
pub const FORWARD: u64 = 1 << 62;

/// Bound on the entries of every inverse pass.
pub const INVERSE: u64 = (1 << 61) - (1 << 30);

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

/// The centred representative of a CRT sum `z < 4 Q`.
#[inline(always)]
pub fn lift(z: u128) -> i128 {
    // Subtracting the multiple of Q of the two high bits leaves less than 4 * 2^120 - 3Q, below 1.5Q since
    // Q > 8/9 * 2^120: one correction gives the centred representative.
    let r = z - TOTAL_Q_MULT[(z >> 120) as usize];
    if r > TOTAL_Q / 2 {
        r as i128 - TOTAL_Q as i128
    } else {
        r as i128
    }
}

// Canonical residues keep the CRT partial sums and carries within u64, in limbs of QM_LO, QM_MID and QM_HI, and their
// sum below 4Q, which `lift` reduces with one correction.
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

/// Products a centred sum takes before its one reduction, in the rank-one gadget kernel and the dense convolution.
pub const CENTERED_TERMS: usize = 32;

/// Products of canonical residues a sum takes between two reductions.
pub const LAZY: usize = 15;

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

/// The instruction-set kernels of a fused NTT4x30 backend, which the drivers of this module dispatch to.
///
/// # Safety
///
/// Each safe kernel asserts at its entry every bound it reads and writes within, through the check its doc names or a
/// length check of its own, so that no argument makes it access memory outside its slices. Each unsafe kernel accesses
/// only the memory its `# Safety` section states. Every kernel returns the values its doc defines.
pub unsafe trait FusedKernels {
    /// The forward transform of `src` read at degree `n` under `X -> X^(n / src.len())`, into the `4 * n` words of
    /// `tmp`, each residue within [`FORWARD`] of zero; with `CI`, through the conjugate-invariant twist of `plan`.
    /// Checks `plan` with [`SplitPlan::check`].
    fn forward<const CI: bool>(plan: &SplitPlan<'_>, n: usize, src: &[i64], tmp: &mut [u64]);

    /// The inverse transform of a packed limb of `src.len() / 4` coefficients into `tmp`, scaled by `n^-1` and the CRT
    /// weights, each residue biased into `[0, q * 2^33)`; with `CI`, through the conjugate-invariant twist of `plan`.
    /// Checks `plan` with [`SplitPlan::check`].
    fn inverse<const CI: bool>(plan: &SplitPlan<'_>, src: &[u32], tmp: &mut [u64]);

    /// Reduces the `n` forward outputs of `src` and packs them at `dst` by groups of eight coefficients, `stride` limbs
    /// apart: stride one for a `VecZnxDft` limb, the limb count for a `CnvPVec` column.
    ///
    /// # Safety
    ///
    /// `src` holds `4 * n` words and `dst` the `32 * stride * (n / 8 - 1) + 32` words written.
    unsafe fn pack(dst: *mut u32, src: &[u64], n: usize, stride: usize);

    /// Reduces the `n` forward outputs of `x` to canonical residues in place.
    fn canonicalize(x: &mut [u64], n: usize);

    /// The centred coefficients of the inverse output `tmp`, into `dst`.
    fn reconstruct(tmp: &[u64], dst: &mut [i128]);

    /// The rank-one gadget product of a single-column input against a key of `rows` rows and two output columns, on a
    /// shape [`rank_one_fits`] accepts, each output stored with what `fold` adds to it; false, before any write, for
    /// the key shapes it does not take. Checks the shapes it takes with [`check_rank_one`].
    #[allow(clippy::too_many_arguments)]
    fn gadget_rank_one<E: TaskExecutor>(
        n: usize,
        rows: usize,
        dsize: usize,
        a_size: usize,
        key_size: usize,
        res_size: usize,
        src: &[u32],
        key: &[u32],
        out: &mut [u32],
        fold: &Fold<'_>,
    ) -> bool;

    /// The sum of the gadget products of `terms`, of any shape, on canonical operands: output `f` sums, for each term
    /// and each of its digits `di` with `f` below `digits[2 * di]`, the digit's first `digits[2 * di + 1]` rows, row
    /// `r` reading input limb `dsize - 1 - di + (r / a_cols) * dsize` of column `r % a_cols` against key column
    /// `f + di * cols_out`, and is stored once, with what `fold` adds to it. `workers` holds
    /// [`general_worker_words`] of the widest term's input limbs per worker. Checks its arguments with
    /// [`check_gadget_general`].
    fn gadget_general<E: TaskExecutor>(
        n: usize,
        out: &mut [u32],
        res_cols: usize,
        res_size: usize,
        terms: &[GadgetTerm<'_>],
        workers: &mut [u64],
        fold: &Fold<'_>,
    );

    /// Limb `k` of `res[res_col]` gets `sum_t a_t (x) b_t` at limb `k`, plus its old value with `ACC`, and 0 past every
    /// term's product. With `PAIR` each operand is the sum of its two columns.
    ///
    /// # Safety
    ///
    /// `res` holds `res_cols * res_size` limbs of `4 * n` words and no other thread writes them. Each term's `a0` and
    /// `a1` hold `a_size` limbs of degree `n` and its `b0` and `b1` `b_size` limbs of the right operand's degree, `read`
    /// is the read of that degree into `n` that [`right_read_ntt`] builds and `lanes` its lane table, as
    /// [`cnv_apply_dft_sum`] and [`convolve`] build the terms.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sum<E: TaskExecutor, const PAIR: bool, const ACC: bool>(
        n: usize,
        res: SendPtr<u32>,
        res_cols: usize,
        res_col: usize,
        res_size: usize,
        cnv_offset: usize,
        terms: &[Term<'_>],
    );

    /// Group `g` of every limb `k < o` of column `col` gets `sum_t a_t[k] (x) b_t[0]` over the first `T` terms, `a_t`
    /// of `o` limbs in `inputs[t].0`, the right coefficient of each of its eight slots at offset `at[t]` of
    /// `inputs[t].1`.
    ///
    /// # Safety
    ///
    /// `dst` is group `g` of limb 0 of a column of `cols * o` limbs of `4 * n` words, and no other thread writes group
    /// `g`. `g` is below `n / 8`, each of the first `T` `inputs[t].0` holds `o` limbs of degree `n`, and four words from
    /// each offset of `at[t]` lie within `inputs[t].1`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn diag<const T: usize>(
        n: usize,
        o: usize,
        cols: usize,
        col: usize,
        dst: *mut u32,
        g: usize,
        inputs: &[(&[u32], &[u32]); 4],
        at: &[[usize; 8]; 4],
    );

    /// The first `min_size` limbs of column `col` of `out` get `a (x) b` from limb `offset`, `a` of `al` limbs and `b`
    /// of `bl` limbs in reverse order, each at most [`CENTERED_TERMS`]; with `PAIR`, `a0 + a1` against `b0 + b1`.
    /// Checks its arguments with [`check_dense`].
    #[allow(clippy::too_many_arguments)]
    fn dense<E: TaskExecutor, const PAIR: bool>(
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
    );
}

fn is_conjugate_invariant<R: Ring>() -> bool {
    TypeId::of::<R>() == TypeId::of::<ConjugateInvariant>()
}

/// The forward transform on ring `R` of `src` read at degree `n` under `X -> X^(n / src.len())`, into `tmp`.
pub fn forward_ring<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, src: &[i64], tmp: &mut [u64]) {
    let p = tables.plan(n);
    if is_conjugate_invariant::<R>() {
        K::forward::<true>(&p, n, src, tmp)
    } else {
        K::forward::<false>(&p, n, src, tmp)
    }
}

fn inverse_ring<K: FusedKernels, R: Ring>(tables: &SplitTables, src: &[u32], tmp: &mut [u64]) {
    let p = tables.plan(src.len() / 4);
    if is_conjugate_invariant::<R>() {
        K::inverse::<true>(&p, src, tmp)
    } else {
        K::inverse::<false>(&p, src, tmp)
    }
}

/// The packed forward transform of a limb, as a `VecZnxDft` stores it. A smaller-degree `src` is read at degree `n`.
pub fn dft_limb<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u32], src: &[i64]) {
    // The q120 form takes twice the destination limb, and `vec_znx_dft_apply` has no scratch.
    with_thread_buffer(4 * n, |tmp| dft_limb_with::<K, R>(tables, n, dst, src, tmp));
}

/// [`dft_limb`] through the caller's `tmp` of `4 * n` words.
pub fn dft_limb_with<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u32], src: &[i64], tmp: &mut [u64]) {
    assert!(dst.len() >= 4 * n);
    forward_ring::<K, R>(tables, n, src, tmp);
    // SAFETY: `dst` holds 4 * n words, written at stride one, and `tmp` the 4 * n words of the transform.
    unsafe { K::pack(dst.as_mut_ptr(), tmp, n, 1) };
}

/// The forward transform of a limb as canonical residues, one `u64` each, coefficient-major with the four primes
/// adjacent. A smaller-degree `src` is read at degree `n`.
pub fn dft_limb_canonical<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, dst: &mut [u64], src: &[i64]) {
    assert!(dst.len() >= 4 * n);
    forward_ring::<K, R>(tables, n, src, dst);
    K::canonicalize(dst, n);
}

/// The inverse transform of a packed limb into `n` coefficients.
pub fn idft_limb<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, dst: &mut [i128], src: &[u32], tmp: &mut [u64]) {
    assert_eq!(src.len(), 4 * n);
    inverse_ring::<K, R>(tables, src, tmp);
    K::reconstruct(tmp, &mut dst[..n]);
}

/// [`idft_limb`] in place: the limb's storage receives its `n` coefficients as `i128`.
pub fn idft_limb_compact<K: FusedKernels, R: Ring>(tables: &SplitTables, n: usize, slot: &mut [u32], tmp: &mut [u64]) {
    assert_eq!(slot.len(), 4 * n);
    inverse_ring::<K, R>(tables, slot, tmp);
    K::reconstruct(tmp, cast_slice_mut(slot));
}

/// Runs `task` on every index below `count`, one contiguous span of indices per worker of the executor, so that tasks
/// of equal cost keep a pool of any width busy, which halving splits do not on a pool of six.
pub fn spans<E: TaskExecutor>(count: usize, task: impl Fn(usize) + Send + Sync) {
    if count == 0 {
        return;
    }
    let workers = worker_count::<E>(count, count);
    let span = count.div_ceil(workers);
    E::for_each(workers, |worker| {
        for index in worker * span..((worker + 1) * span).min(count) {
            task(index);
        }
    });
}

/// One gadget product of [`FusedKernels::gadget_general`]: `src`, `a_cols` columns of `a_size` packed limbs, against
/// `key`, a prepared matrix of `rows` rows of `cols_in` columns, `cols_out` output columns and `key_size` limbs, read
/// as digits of `dsize` limbs. Each pair in `digits` gives the digit's output reach and row count.
#[derive(Clone, Copy, Default)]
pub struct GadgetTerm<'a> {
    pub src: &'a [u32],
    pub a_cols: usize,
    pub a_size: usize,
    pub dsize: usize,
    pub digits: &'a [u64],
    pub key: &'a [u64],
    pub rows: usize,
    pub cols_in: usize,
    pub cols_out: usize,
    pub key_size: usize,
}

impl GadgetTerm<'_> {
    /// The input limbs of the term, every column counted.
    pub fn input_limbs(&self) -> usize {
        self.a_cols * self.a_size
    }
}

/// Two four-coefficient blocks cover eight consecutive coefficients per task,
/// keeping adjacent blocks on the same worker while it streams a key.
pub const SUM_BLOCKS: usize = 2;
/// Both SIMD widths use 128 bytes per output per block. A 64-output tile covers
/// two columns of 31 limbs and keeps the sums in half of a 32 KiB L1 data cache.
pub const SUM_OUTPUTS: usize = 64;

/// Two full producer batches fit in one pass. On 64-bit CPUs 32 descriptors take
/// 3328 bytes, keeping the table below one 4 KiB stack page.
pub(crate) const MAX_GADGET_TERMS: usize = 32;

/// Four column descriptors fit in two 64-byte cache lines on 64-bit CPUs.
const FOLD_ADDENDS: usize = 4;

/// The selected column starts at `data[0]`. Its limbs are `stride` packed words apart.
#[derive(Clone, Copy)]
struct Addend<'a> {
    data: &'a [u32],
    stride: usize,
    size: usize,
}

/// What the gadget kernels add to each output as they store it, as `gglwe_product_fused` composes its product.
/// All residues are canonical, so one conditional subtraction per addition gives the same sum in either order.
#[derive(Clone, Copy, Default)]
pub struct Fold<'a> {
    /// Include the old value of every output.
    pub accumulate: bool,
    limb_words: usize,
    addends: &'a [Option<Addend<'a>>],
}

impl Fold<'_> {
    /// Nothing added to the products.
    pub const NONE: Fold<'static> = Fold {
        accumulate: false,
        limb_words: 0,
        addends: &[],
    };

    fn fits(&self, n: usize, res_cols: usize) -> bool {
        self.addends.is_empty() || (self.addends.len() <= res_cols && n.checked_mul(4) == Some(self.limb_words))
    }

    /// The preselected column's packed limb for output `f`, if present.
    #[inline(always)]
    pub fn addend(&self, res_cols: usize, f: usize) -> Option<&[u32]> {
        if self.addends.is_empty() {
            return None;
        }
        let (limb, col) = (f / res_cols, f % res_cols);
        match self.addends.get(col) {
            Some(Some(x)) if limb < x.size => {
                let start = limb * x.stride;
                // SAFETY: the only constructor selects a checked column of a dense vector with
                // `x.size` limbs. The last limb ends within the validated element view.
                Some(unsafe { x.data.get_unchecked(start..start + self.limb_words) })
            }
            _ => None,
        }
    }
}

/// Asserts that `a` and `res` have the degree of `pmat`, and its input and output columns.
pub fn check_gadget_product<BE: Backend, Rg: Ring>(
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    pmat: &VmpPMatBackendRef<'_, BE, Rg>,
) {
    assert!(
        a.n() == pmat.n() && res.n() == pmat.n() && a.cols() == pmat.cols_in() && res.cols() == pmat.cols_out(),
        "gadget product: a and res must have the degree of pmat, and its input and output columns"
    );
}

/// Asserts that [`FusedKernels::gadget_rank_one`] reads and writes within its operands on a shape it takes: a key of
/// at least `dsize` limbs that covers the outputs past the digits an input of `a_size` limbs leaves absent, as
/// [`rank_one_fits`] requires, an input of `a_size` limbs, a key of `rows` rows and two output columns, two output
/// columns of `res_size` limbs and matching addend columns.
#[allow(clippy::too_many_arguments)]
pub fn check_rank_one(
    n: usize,
    rows: usize,
    dsize: usize,
    a_size: usize,
    key_size: usize,
    res_size: usize,
    src: &[u32],
    key: &[u32],
    out: &[u32],
    fold: &Fold<'_>,
) {
    assert!(
        dsize <= key_size
            && res_size <= key_size - dsize.saturating_sub(a_size)
            && holds(src.len(), &[4, n, a_size])
            && holds(key.len(), &[8, n, key_size, rows])
            && holds(out.len(), &[8, n, res_size])
            && fold.fits(n, 2),
        "gadget product: the operands do not hold the rank-one kernel's shape"
    );
}

/// Asserts that [`FusedKernels::gadget_general`] reads and writes within its operands: outputs of the shape its
/// arguments state, matching addend columns, and for each term slices of the shapes it states and, for each
/// digit, outputs within the key's columns and rows within both the key and input.
pub fn check_gadget_general(n: usize, out: &[u32], res_cols: usize, res_size: usize, terms: &[GadgetTerm<'_>], fold: &Fold<'_>) {
    let res_flat = words(&[res_cols, res_size]);
    let term_fits = |t: &GadgetTerm<'_>| {
        let (nrows, ncols) = (words(&[t.cols_in, t.rows]), words(&[t.cols_out, t.key_size]));
        let digit_fits = |di: usize, digit: &[u64]| {
            let (reach, row_end) = ((digit[0] as usize).min(res_flat.unwrap_or(0)), digit[1] as usize);
            let rows_read = words(&[t.a_cols, t.a_size.saturating_add(di) / t.dsize]);
            let room = words(&[di, t.cols_out]).and_then(|first| ncols?.checked_sub(first));
            (reach == 0 || room.is_some_and(|room| reach <= room))
                && nrows.is_some_and(|nrows| row_end <= nrows)
                && rows_read.is_some_and(|rows_read| row_end <= rows_read)
        };
        t.dsize > 0
            && t.dsize.checked_mul(2) == Some(t.digits.len())
            && holds(t.src.len(), &[4, n, t.a_size, t.a_cols])
            && ncols
                .zip(nrows)
                .is_some_and(|(ncols, nrows)| holds(t.key.len(), &[8, n / 4, ncols, nrows]))
            && t.digits.chunks_exact(2).enumerate().all(|(di, digit)| digit_fits(di, digit))
    };
    assert!(
        n.is_multiple_of(4)
            && res_flat.is_some_and(|res_flat| holds(out.len(), &[4, n, res_flat]))
            && fold.fits(n, res_cols)
            && terms.iter().all(term_fits),
        "gadget product: the operands do not hold the general kernel's shape"
    );
}

/// Asserts that [`FusedKernels::dense`] reads and writes within its operands: degree a multiple of 8, `col` below
/// `rcols`, at most [`CENTERED_TERMS`] limbs on each side, a result of `min_size > 0` limbs within the product from
/// `offset`, operands of `al` and `bl` limbs and an output of `rcols * min_size` limbs.
#[allow(clippy::too_many_arguments)]
pub fn check_dense(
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
    out: &[u32],
) {
    assert!(
        n.is_multiple_of(8)
            && col < rcols
            && al <= CENTERED_TERMS
            && bl <= CENTERED_TERMS
            && min_size > 0
            && offset.checked_add(min_size).is_some_and(|end| end < al + bl)
            && [a0, a1].iter().all(|a| holds(a.len(), &[4, n, al]))
            && [b0, b1].iter().all(|b| holds(b.len(), &[4, n, bl]))
            && holds(out.len(), &[4, n, rcols, min_size]),
        "convolution: the operands do not hold the dense kernel's shape"
    );
}

/// Words one worker of [`FusedKernels::gadget_general`] holds: the four-lane inputs of a block of four coefficients,
/// one per input limb of the widest term. Terms reuse the same storage.
pub fn general_worker_words(input_limbs: usize) -> usize {
    input_limbs
        .checked_mul(16)
        .expect("gadget product: scratch size overflows usize")
        .max(16)
}

/// Scratch bytes of [`gadget_products`] on `workers` workers. `input_limbs` counts the widest input, all columns
/// included. `digits` is the largest sum of digit counts in any pass of up to [`MAX_GADGET_TERMS`] terms.
pub(crate) fn gadget_products_tmp_bytes(input_limbs: usize, digits: usize, workers: usize) -> usize {
    workers
        .checked_mul(general_worker_words(input_limbs))
        .and_then(|words| words.checked_add(digits.checked_mul(2)?))
        .and_then(|words| words.checked_mul(size_of::<u64>()))
        .expect("gadget product: scratch size overflows usize")
}

/// Scratch bytes of [`gadget_product`] on `workers` workers.
pub fn gadget_product_tmp_bytes(a_cols: usize, a_size: usize, dsize: usize, workers: usize) -> usize {
    let input_limbs = a_cols
        .checked_mul(a_size)
        .expect("gadget product: scratch size overflows usize");
    gadget_products_tmp_bytes(input_limbs, dsize, workers)
}

/// Whether the rank-one kernel reproduces the reference on this shape: every digit present in an input of `a_size`
/// limbs reaches the outputs below `key_size - di`, so the window of
/// [`gglwe_product_digit_output_size`] must cover them, and the key holds the digits of every output.
pub fn rank_one_fits(n: usize, dsize: usize, a_size: usize, key_size: usize, res_size: usize, product_limbs: usize) -> bool {
    if !n.is_multiple_of(4) || n < 4 || a_size == 0 || key_size < dsize {
        return false;
    }
    // Digits below `absent` read no input limb.
    let absent = dsize.saturating_sub(a_size);
    res_size <= key_size - absent
        && (absent.max(1)..dsize).all(|di| {
            res_size.min(key_size - di) <= gglwe_product_digit_output_size(res_size, key_size, dsize, di, product_limbs)
        })
}

/// `gglwe_product_digits_strided` over the first `product_size` limbs of `res`, each output stored with what `fold`
/// adds to it, and the limbs past them zeroed, or kept with `fold.accumulate`.
#[allow(clippy::too_many_arguments)]
pub fn gadget_product<K, E, Rg, BE>(
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    dsize: usize,
    product_limbs: usize,
    pmat: &VmpPMatBackendRef<'_, BE, Rg>,
    fold: &Fold<'_>,
    tmp: &mut [u64],
) where
    K: FusedKernels,
    E: TaskExecutor,
    Rg: Ring,
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    gadget_products::<K, E, Rg, BE>(res, product_size, 1, |_| (a, dsize, product_limbs, pmat), fold, tmp)
}

// Read the single product or the two lists of the sum directly, without collecting descriptors.
type GadgetInput<'r, 'a, 'k, BE, Rg> = (
    &'r VecZnxDftBackendRef<'a, BE, Rg>,
    usize,
    usize,
    &'r VmpPMatBackendRef<'k, BE, Rg>,
);

/// Sum `count` products in passes, applying the fold only once. Before any store,
/// check the operand shapes and the widest input and digit table over all passes.
pub(crate) fn gadget_products<'r, 'a: 'r, 'k: 'r, K, E, Rg, BE>(
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    count: usize,
    input: impl Fn(usize) -> GadgetInput<'r, 'a, 'k, BE, Rg>,
    fold: &Fold<'_>,
    tmp: &mut [u64],
) where
    K: FusedKernels,
    E: TaskExecutor,
    Rg: Ring,
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64> + 'a + 'k,
    for<'a0> BE::BufRef<'a0>: HostDataRef,
    for<'a0> BE::BufMut<'a0>: HostDataMut,
{
    assert!(count > 0, "gadget product: no inputs");
    let (mut widest, mut digits, mut pass_digits) = (0, 0, 0usize);
    for i in 0..count {
        let (a, dsize, _, pmat) = input(i);
        assert_ne!(dsize, 0);
        check_gadget_product(res, a, pmat);
        // The first pass opens every one of its views before storing. Check the later passes' views now too.
        if i >= MAX_GADGET_TERMS {
            let _ = a.raw();
            let _: &[u64] = cast_slice(pmat.raw());
        }
        if i.is_multiple_of(MAX_GADGET_TERMS) {
            pass_digits = 0;
        }
        pass_digits = pass_digits
            .checked_add(dsize)
            .expect("gadget product: scratch size overflows usize");
        digits = digits.max(pass_digits);
        widest = widest.max(
            a.cols()
                .checked_mul(a.size())
                .expect("gadget product: scratch size overflows usize"),
        );
    }
    assert!(product_size <= res.size(), "gadget product: a product past res");
    let (n, res_cols, res_size) = (res.n(), res.cols(), product_size);
    let out_words = words(&[4, n, res_cols, product_size]).expect("gadget product: output size overflows usize");
    let (out, rest) = cast_slice_mut::<_, u32>(res.raw_mut()).split_at_mut(out_words);
    let rank_one = count == 1 && {
        let (a, dsize, product_limbs, pmat) = input(0);
        pmat.cols_out() == 2
            && pmat.cols_in() == 1
            && rank_one_fits(n, dsize, a.size(), pmat.size(), res_size, product_limbs)
            && K::gadget_rank_one::<E>(
                n,
                pmat.rows(),
                dsize,
                a.size(),
                pmat.size(),
                res_size,
                cast_slice(a.raw()),
                cast_slice(pmat.raw()),
                out,
                fold,
            )
    };
    if !rank_one {
        // A later pass may need a wider worker than the first. Check all passes before the first store.
        let needed = gadget_products_tmp_bytes(widest, digits, 1) / size_of::<u64>();
        assert!(tmp.len() >= needed, "gadget product: scratch below its query");
        let (tables, workers) = tmp.split_at_mut(2 * digits);
        for start in (0..count).step_by(MAX_GADGET_TERMS) {
            let mut digits = &mut *tables;
            let mut terms = [GadgetTerm::default(); MAX_GADGET_TERMS];
            let terms = &mut terms[..(count - start).min(MAX_GADGET_TERMS)];
            for (i, term) in terms.iter_mut().enumerate() {
                let (a, dsize, product_limbs, pmat) = input(start + i);
                let (rows, a_size, key_size) = (pmat.rows(), a.size(), pmat.size());
                let (cols_in, cols_out) = (pmat.cols_in(), pmat.cols_out());
                let (nrows, ncols) = (cols_in * rows, cols_out * key_size);
                let (table, others) = core::mem::take(&mut digits).split_at_mut(2 * dsize);
                digits = others;
                // Per digit: the output columns it reaches and the rows it reads.
                for (di, digit) in table.chunks_exact_mut(2).enumerate() {
                    let digit_limbs = ((a_size + di) / dsize).min(rows);
                    let active = gglwe_product_digit_output_size(res_size, key_size, dsize, di, product_limbs);
                    digit[0] = ncols.saturating_sub(di * cols_out).min(res_cols * active) as u64;
                    digit[1] = (a.cols() * digit_limbs).min(nrows) as u64;
                }
                *term = GadgetTerm {
                    src: cast_slice(a.raw()),
                    a_cols: a.cols(),
                    a_size,
                    dsize,
                    digits: table,
                    key: cast_slice(pmat.raw()),
                    rows,
                    cols_in,
                    cols_out,
                    key_size,
                };
            }
            // A later pass adds to the outputs of the first, which took the fold.
            let later = Fold {
                accumulate: true,
                ..Fold::NONE
            };
            let fold = if start == 0 { fold } else { &later };
            K::gadget_general::<E>(n, out, res_cols, res_size, terms, workers, fold);
        }
    }
    if !fold.accumulate {
        rest.fill(0);
    }
}

/// Scratch for one product or one pass, sized for as many workers as fit up to `cap`.
/// The caller checks the full operation's budget before taking this region.
pub fn gadget_workspace<'a, BE, E>(
    a_cols: usize,
    a_size: usize,
    digits: usize,
    cap: usize,
    scratch: ScratchArena<'a, BE>,
) -> &'a mut [u64]
where
    BE: Backend<ZnxWord = i64> + 'a,
    BE::BufMut<'a>: HostBufMut<'a>,
    E: TaskExecutor,
{
    let base = gadget_product_tmp_bytes(a_cols, a_size, digits, 0);
    let per_worker = gadget_product_tmp_bytes(a_cols, a_size, digits, 1) - base;
    let workers = scratch_workers_within::<E>(cap, per_worker, scratch.available().saturating_sub(base));
    let words = gadget_product_tmp_bytes(a_cols, a_size, digits, workers) / size_of::<u64>();
    take_host_typed::<BE, u64>(scratch, words).0
}

/// Reproduces [`GGLWEProductDigitsStridedReference::gglwe_product_fused_reference`] within its
/// scratch budget. On stride-one keys with several limbs per digit, [`gadget_product`] folds the
/// previous output and addends into each store using up to `cap` workers. Calls with an automorphism,
/// other key layouts or more than four addends use the reference implementation.
///
/// # Panics
///
/// Refuses the same operands and short scratch as [`assert_gglwe_product_fused`] before writing `res`.
#[allow(clippy::too_many_arguments)]
pub fn gglwe_product_fused<K, E, Rg, BE>(
    module: &Module<BE>,
    cap: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    term_count: usize,
    addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
    automorphism: Option<&<Module<BE> as VecZnxDftAutomorphismPlan<BE, Rg>>::Plan>,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    K: FusedKernels,
    E: TaskExecutor,
    Rg: Ring,
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    Module<BE>: GGLWEProductDigitsStridedReference<BE, Rg> + VecZnxDftAutomorphismPlan<BE, Rg>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    if automorphism.is_some() || !joint_key(key) || addends.len() > FOLD_ADDENDS {
        return module.gglwe_product_fused_reference(
            res,
            product_size,
            a,
            key,
            term_count,
            addends,
            automorphism,
            accumulate,
            scratch,
        );
    }
    assert_gglwe_product_fused(res, product_size, a, key, addends, scratch, || {
        module.gglwe_product_fused_tmp_bytes_reference(res.size(), product_size, a.size(), key)
    });
    let limb_words = res.n().checked_mul(4).expect("gadget product: limb size overflows usize");
    let mut slots = [None; FOLD_ADDENDS];
    for (slot, addend) in slots.iter_mut().zip(addends) {
        if let Some((x, col)) = *addend
            && x.size() != 0
        {
            // The shape check guarantees col < x.cols(). A dense raw view covers
            // every column of every limb, so it bounds the column offset and stride.
            let data: &[u32] = cast_slice(x.raw());
            *slot = Some(Addend {
                data: &data[col * limb_words..],
                stride: x.cols() * limb_words,
                size: x.size(),
            });
        }
    }
    let fold = Fold {
        accumulate,
        limb_words,
        addends: &slots[..addends.len()],
    };
    let dsize = key.dsize().as_usize();
    let tmp = gadget_workspace::<BE, E>(a.cols(), a.size(), dsize, cap, scratch.borrow());
    let product_limbs = gglwe_product_limbs(key, term_count);
    gadget_product::<K, E, Rg, BE>(res, product_size, a, dsize, product_limbs, key.data(), &fold, tmp);
}

fn joint_key(key: &impl GGLWEInfos) -> bool {
    key.stride() == 1 && key.dsize().as_usize() >= 2
}

/// Number of operands the key-switch reference stages together. Keys sent to the default loop need only one.
pub fn gglwe_products_batch_size(key: &impl GGLWEInfos) -> usize {
    if joint_key(key) { MAX_KEYSWITCH_BATCH } else { 1 }
}

fn pass_digits(dsize: usize, count: usize) -> usize {
    dsize
        .checked_mul(count.min(MAX_GADGET_TERMS))
        .expect("gadget product: scratch size overflows usize")
}

/// Scratch bytes of [`gglwe_products_sum`]. The default composition needs one fused product. On a key the joint
/// kernel takes, also cover the largest pass's digit tables and one worker's widest input.
pub fn gglwe_products_sum_tmp_bytes<Rg, BE, K>(
    module: &Module<BE>,
    res_size: usize,
    product_size: usize,
    a_size: usize,
    key_infos: &K,
) -> usize
where
    Rg: Ring,
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    K: GGLWEInfos,
{
    let fallback = gglwe_products_sum_tmp_bytes_derived::<BE, _, Rg>(module, res_size, product_size, a_size, key_infos);
    if !joint_key(key_infos) {
        return fallback;
    }
    let digits = pass_digits(key_infos.dsize().as_usize(), MAX_GADGET_TERMS);
    fallback.max(gadget_product_tmp_bytes(key_infos.rank_in().as_usize(), a_size, digits, 1))
}

/// `gglwe_products_sum` of a fused NTT4x30 backend, reproducing [`gglwe_products_sum_derived`] within
/// [`gglwe_products_sum_tmp_bytes`]. Stride-one keys of several limbs per digit use bounded
/// passes over the inputs, on the scratch of up to `cap` workers.
///
/// # Panics
///
/// Refuses the same operands and short scratch as [`assert_gglwe_products_sum`] before writing `res`.
#[allow(clippy::too_many_arguments)]
pub fn gglwe_products_sum<K, E, Rg, BE>(
    module: &Module<BE>,
    cap: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &[&VecZnxDftBackendRef<'_, BE, Rg>],
    keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
    term_count: usize,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    K: FusedKernels,
    E: TaskExecutor,
    Rg: Ring,
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64> + GGLWEProductDigitsStridedImpl<Rg>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    assert_gglwe_products_sum(module, res, product_size, a, keys, scratch, BE::gglwe_products_sum_tmp_bytes);
    if !joint_key(keys[0]) {
        return gglwe_products_sum_derived(module, res, product_size, a, keys, term_count, accumulate, scratch);
    }
    let dsize = keys[0].dsize().as_usize();
    let digits = pass_digits(dsize, a.len());
    let tmp = gadget_workspace::<BE, E>(a[0].cols(), a[0].size(), digits, cap, scratch.borrow());
    let product_limbs = gglwe_product_limbs(keys[0], term_count);
    let fold = Fold {
        accumulate,
        ..Fold::NONE
    };
    gadget_products::<K, E, Rg, BE>(
        res,
        product_size,
        a.len(),
        |i| (a[i], dsize, product_limbs, keys[i].data()),
        &fold,
        tmp,
    );
}

/// Bind the interleaved-digit and fused gadget products of a packed NTT4x30 backend.
/// Serial and parallel backends share the kernel type and differ only in executor and worker cap.
/// Invoke inside the backend's `GGLWEProductDigitsStridedImpl` block for one ring.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_ntt4x30_gadget_product {
    ($ring:ty, $kernels:ty, $executor:ty, $cap:expr) => {
        fn gglwe_product_digits_strided_tmp_bytes(
            _module: &::poulpy_hal::layouts::Module<Self>,
            _res_size: usize,
            a_cols: usize,
            a_size: usize,
            dsize: usize,
            _pmat_rows: usize,
            _pmat_cols_in: usize,
            _pmat_cols_out: usize,
            _pmat_size: usize,
        ) -> usize {
            $crate::kernels::ntt4x30::fused::gadget_product_tmp_bytes(
                a_cols,
                a_size,
                dsize,
                ::poulpy_hal::execution::scratch_workers::<$executor>($cap),
            )
        }

        fn gglwe_product_digits_strided(
            _module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            a: &::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>,
            dsize: usize,
            product_limbs: usize,
            pmat: &::poulpy_hal::layouts::VmpPMatBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let tmp = $crate::kernels::ntt4x30::fused::gadget_workspace::<Self, $executor>(
                a.cols(),
                a.size(),
                dsize,
                $cap,
                scratch.borrow(),
            );
            let size = res.size();
            $crate::kernels::ntt4x30::fused::gadget_product::<$kernels, $executor, $ring, Self>(
                res,
                size,
                a,
                dsize,
                product_limbs,
                pmat,
                &$crate::kernels::ntt4x30::fused::Fold::NONE,
                tmp,
            );
        }

        fn gglwe_product_fused_tmp_bytes<K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            product_size: usize,
            a_size: usize,
            key_infos: &K,
        ) -> usize
        where
            K: ::poulpy_core::layouts::GGLWEInfos,
        {
            <::poulpy_hal::layouts::Module<Self> as ::poulpy_core::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_product_fused_tmp_bytes_reference(module, res_size, product_size, a_size, key_infos)
        }

        fn gglwe_product_fused(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            product_size: usize,
            a: &::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>,
            key: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            term_count: usize,
            addends: &[Option<(&::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>, usize)>],
            automorphism: Option<&<Self as ::poulpy_hal::oep::HalVecZnxDftImpl<$ring>>::AutomorphismPlan>,
            accumulate: bool,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            $crate::kernels::ntt4x30::fused::gglwe_product_fused::<$kernels, $executor, $ring, Self>(
                module,
                $cap,
                res,
                product_size,
                a,
                key,
                term_count,
                addends,
                automorphism,
                accumulate,
                scratch,
            );
        }

        fn gglwe_products_batch_size<K: ::poulpy_core::layouts::GGLWEInfos>(key_infos: &K) -> usize {
            $crate::kernels::ntt4x30::fused::gglwe_products_batch_size(key_infos)
        }

        fn gglwe_products_sum_tmp_bytes<K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            product_size: usize,
            a_size: usize,
            key_infos: &K,
        ) -> usize
        where
            K: ::poulpy_core::layouts::GGLWEInfos,
        {
            $crate::kernels::ntt4x30::fused::gglwe_products_sum_tmp_bytes::<$ring, Self, K>(
                module,
                res_size,
                product_size,
                a_size,
                key_infos,
            )
        }

        fn gglwe_products_sum(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            product_size: usize,
            a: &[&::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>],
            keys: &[&::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>],
            term_count: usize,
            accumulate: bool,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            $crate::kernels::ntt4x30::fused::gglwe_products_sum::<$kernels, $executor, $ring, Self>(
                module,
                $cap,
                res,
                product_size,
                a,
                keys,
                term_count,
                accumulate,
                scratch,
            );
        }

        ::poulpy_core::impl_gglwe_product_digits_strided_reference!($ring, without_fused);
    };
}

/// Terms of a sum gathered on the stack for one pass of [`FusedKernels::sum`] over the result, about 3 KiB: each
/// further batch costs one more read and write of the result column.
const TERMS_PER_PASS: usize = 16;

/// One term of a sum of convolutions: `a0 (+ a1)` against `b0 (+ b1)`, columns of packed operands, `b` read through
/// `read`, whose [`RightRead::lane_table`] is `lanes`.
#[derive(Clone, Copy)]
pub struct Term<'a> {
    pub a0: &'a [u32],
    pub a1: &'a [u32],
    pub a_size: usize,
    pub b0: &'a [u32],
    pub b1: &'a [u32],
    pub b_size: usize,
    pub read: RightRead,
    pub lanes: [[u8; 8]; 8],
}

impl<'a> Term<'a> {
    /// The term `t` of a sum, `b` read through `read`.
    fn of<BE, Rg: Ring>(n: usize, t: &'a CnvDftAccTerm<'_, BE, Rg>, read: RightRead) -> Self
    where
        BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
        for<'b> BE::BufRef<'b>: HostDataRef,
    {
        Self::new(
            n,
            t.a.raw(),
            t.a.size(),
            t.a_col,
            t.a_col,
            t.b.raw(),
            t.b.n(),
            t.b.size(),
            t.b_col,
            t.b_col,
            read,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new<W: bytemuck::Pod>(
        n: usize,
        a: &'a [W],
        a_size: usize,
        a0: usize,
        a1: usize,
        b: &'a [W],
        b_n: usize,
        b_size: usize,
        b0: usize,
        b1: usize,
        read: RightRead,
    ) -> Self {
        let (a, b) = (cast_slice::<_, u32>(a), cast_slice::<_, u32>(b));
        let (sa, sb) = (4 * n * a_size, 4 * b_n * b_size);
        Self {
            a0: &a[a0 * sa..(a0 + 1) * sa],
            a1: &a[a1 * sa..(a1 + 1) * sa],
            a_size,
            b0: &b[b0 * sb..(b0 + 1) * sb],
            b1: &b[b1 * sb..(b1 + 1) * sb],
            b_size,
            read,
            lanes: read.lane_table::<8>(),
        }
    }
}

/// `cnv_apply_dft_sum`: one-limb diagonals of the result's width at offset 0, four at most, take
/// [`FusedKernels::diag`]; every other sum takes [`FusedKernels::sum`], `TERMS_PER_PASS` terms at a time. Each right
/// operand is read through [`right_read_ntt`], as a convolution reads it.
pub fn cnv_apply_dft_sum<K: FusedKernels, Rg: Ring, BE, E: TaskExecutor>(
    m: &Module<BE>,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    terms: &[CnvDftAccTerm<'_, BE, Rg>],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, o, cols) = (res.n(), res.size(), res.cols());
    check_degree::<BE>(m.n(), n);
    check_cnv_dft_terms::<BE, Rg>(n, terms);
    assert!(col < cols, "convolution: result column out of range");
    let read = |t: &CnvDftAccTerm<'_, BE, Rg>| right_read_ntt::<Rg>(n, t.b.n(), t.b_galois, BE::MIN_DEGREE);
    let fast = offset == 0 && (1..=4).contains(&terms.len()) && terms.iter().all(|t| t.a.size() == o && t.b.size() == 1);
    if !fast {
        let term = |t| Term::of(n, t, read(t));
        let buf = cast_slice_mut::<_, u32>(res.raw_mut());
        assert!(buf.len() >= 4 * n * cols * o);
        let dst = SendPtr::new(buf.as_mut_ptr());
        if terms.is_empty() {
            // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
            unsafe { K::sum::<E, false, false>(n, dst, cols, col, o, offset, &[]) };
        }
        for (pass, batch) in terms.chunks(TERMS_PER_PASS).enumerate() {
            let mut parts = [term(&batch[0]); TERMS_PER_PASS];
            for (part, t) in parts.iter_mut().zip(batch) {
                *part = term(t);
            }
            let parts = &parts[..batch.len()];
            // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
            unsafe {
                if pass == 0 {
                    K::sum::<E, false, false>(n, dst, cols, col, o, offset, parts)
                } else {
                    K::sum::<E, false, true>(n, dst, cols, col, o, offset, parts)
                }
            };
        }
        return;
    }
    let mut reads = [RightRead::IDENTITY; 4];
    let mut inputs = [(&[][..], &[][..]); 4];
    let mut lanes = [[[0u8; 8]; 8]; 4];
    for (i, t) in terms.iter().enumerate() {
        reads[i] = read(t);
        let x = cast_slice::<_, u32>(t.a.raw());
        let y = cast_slice::<_, u32>(t.b.raw());
        let b_n = t.b.n();
        let (p, q) = (t.a_col * 4 * n * o, t.b_col * 4 * b_n);
        inputs[i] = (&x[p..p + 4 * n * o], &y[q..q + 4 * b_n]);
        lanes[i] = reads[i].lane_table::<8>();
    }
    let buf = cast_slice_mut::<_, u32>(res.raw_mut());
    assert!(buf.len() >= 4 * n * cols * o);
    let dst = SendPtr::new(buf.as_mut_ptr());
    // SAFETY: each task writes group `g` of the column, inside the buffer checked above.
    spans::<E>(n / 8, |g| unsafe {
        let ptr = dst.get().add(32 * g);
        // The offset of the stored coefficient each coefficient of group g reads, per term.
        let mut at = [[0usize; 8]; 4];
        for t in 0..terms.len() {
            let (src, key) = reads[t].block::<8>(g);
            at[t] = std::array::from_fn(|l| 32 * src + 4 * lanes[t][key][l] as usize);
        }
        match terms.len() {
            4 => K::diag::<4>(n, o, cols, col, ptr, g, &inputs, &at),
            3 => K::diag::<3>(n, o, cols, col, ptr, g, &inputs, &at),
            2 => K::diag::<2>(n, o, cols, col, ptr, g, &inputs, &at),
            _ => K::diag::<1>(n, o, cols, col, ptr, g, &inputs, &at),
        }
    });
}

/// The checks of [`convolve`], on the same arguments; a single product repeats its columns, `j = i` and `v = u`.
#[allow(clippy::too_many_arguments)]
pub fn check_convolve<Rg: Ring, BE: Backend>(
    m: &Module<BE>,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    i: usize,
    j: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    u: usize,
    v: usize,
    b_galois: i64,
) {
    let n = res.n();
    check_degree::<BE>(m.n(), n);
    check_cnv_dft_term::<BE, Rg>(n, a, i, b, u, b_galois);
    check_cnv_dft_term::<BE, Rg>(n, a, j, b, v, b_galois);
    assert!(col < res.cols(), "convolution: result column out of range");
}

/// `cnv_apply_dft` (`a[i]` against `b[u]`), `cnv_apply_dft_add` with `ACC`, and with `PAIR` `cnv_pairwise_apply_dft`
/// (`a[i] + a[j]` against `b[u] + b[v]`). A full-degree right operand without a Galois element, of at most
/// [`CENTERED_TERMS`] limbs on each side and a result within the product, takes [`FusedKernels::dense`]; every other
/// shape takes [`FusedKernels::sum`].
#[allow(clippy::too_many_arguments)]
pub fn convolve<K: FusedKernels, Rg: Ring, BE, E: TaskExecutor, const PAIR: bool, const ACC: bool>(
    m: &Module<BE>,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    i: usize,
    j: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    u: usize,
    v: usize,
    b_galois: i64,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    check_convolve(m, res, col, a, i, j, b, u, v, b_galois);
    let (n, o, cols, al, bl) = (res.n(), res.size(), res.cols(), a.size(), b.size());
    let read = right_read_ntt::<Rg>(n, b.n(), b_galois, BE::MIN_DEGREE);
    let dense_shape = read.is_direct()
        && (1..=CENTERED_TERMS).contains(&al)
        && (2..=CENTERED_TERMS).contains(&bl)
        && o > 0
        && offset + o < al + bl;
    if !ACC && dense_shape {
        let xs = cast_slice::<_, u32>(a.raw());
        let ys = cast_slice::<_, u32>(b.raw());
        let x = |t: usize| &xs[4 * n * al * t..4 * n * al * (t + 1)];
        let y = |t: usize| &ys[4 * n * bl * t..4 * n * bl * (t + 1)];
        K::dense::<E, PAIR>(
            n,
            cols,
            col,
            o,
            offset,
            x(i),
            x(j),
            al,
            y(u),
            y(v),
            bl,
            cast_slice_mut(res.raw_mut()),
        );
        return;
    }
    let term = Term::new(n, a.raw(), al, i, j, b.raw(), b.n(), bl, u, v, read);
    let buf = cast_slice_mut::<_, u32>(res.raw_mut());
    assert!(buf.len() >= 4 * n * cols * o);
    // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
    unsafe {
        K::sum::<E, PAIR, ACC>(
            n,
            SendPtr::new(buf.as_mut_ptr()),
            cols,
            col,
            o,
            offset,
            std::slice::from_ref(&term),
        )
    };
}
