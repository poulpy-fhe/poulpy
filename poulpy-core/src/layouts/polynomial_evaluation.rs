//! Scheme-agnostic Baby-Step / Giant-Step (BSGS) polynomial-evaluation schedule
//! and host-side polynomial representation.
//!
//! Holds the integer BSGS planning (split-strategy selection, coefficient
//! decomposition into baby steps) and the cleartext [`Polynomial<F>`] /
//! decomposed [`BSGSPolynomial<C>`] types. Per-baby-step coefficient encoding is
//! supplied by the scheme layer through the closure passed to
//! [`Polynomial::decompose_bsgs_with`], or to [`BSGSPolynomial::decompose_with`] for the coefficients of any
//! [`ScalarRing`], residues of `Z/q` included.

mod factored;
pub use factored::{BSGSProgram, EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial};

use std::collections::HashMap;
use std::fmt::Debug;

use anyhow::{Result, anyhow, ensure};
use poulpy_hal::layouts::{Backend, Ring, Standard};

use crate::layouts::IntPolyInfos;
use rand_distr::num_traits::{Float, FloatConst, FromPrimitive};

use crate::layouts::{GLWEInfos, GLWEToBackendRef, PlainRing, ScalarRing};

// ── Basis / Parity ───────────────────────────────────────────────────────────

/// Polynomial evaluation basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Standard monomial basis: {1, X, X², …}
    Monomial,
    /// Chebyshev first-kind basis: {T₀(X), T₁(X), T₂(X), …}
    Chebyshev,
}

/// Symmetry class of a polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// No symmetry: all powers may be non-zero.
    Full,
    /// Even polynomial: only even-degree coefficients are non-zero.
    Even,
    /// Odd polynomial: only odd-degree coefficients are non-zero.
    Odd,
}

impl Parity {
    pub(crate) fn baby_powers(self, degree: usize) -> impl Iterator<Item = usize> {
        let (first, stride) = match self {
            Self::Full => (1, 1),
            Self::Even => (2, 2),
            Self::Odd => (1, 2),
        };
        (first..=degree).step_by(stride)
    }
}

/// Input rewrite attached to a decomposed polynomial.
///
/// Polynomials with a known parity can be folded through `x²` (monomial basis)
/// or `T₂(x) = 2x² - 1` (Chebyshev basis), halving the encoded degree. Odd
/// polynomials additionally factor out one copy of the original input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PolynomialInputTransform {
    /// Evaluate the encoded polynomial directly on the input.
    #[default]
    Identity,
    /// Evaluate the encoded polynomial on `x²`.
    Square,
    /// Evaluate the encoded polynomial on `x²`, then multiply by `x`.
    SquareTimesInput,
    /// Evaluate the encoded polynomial on `T₂(x)`.
    ChebyshevT2,
    /// Evaluate the encoded polynomial on `T₂(x)`, then multiply by `x`.
    ChebyshevT2TimesInput,
}

impl PolynomialInputTransform {
    fn extra_depth(self) -> usize {
        match self {
            Self::Identity => 0,
            Self::Square | Self::ChebyshevT2 => 1,
            Self::SquareTimesInput | Self::ChebyshevT2TimesInput => 2,
        }
    }

    /// Bits the transform consumes, its square `input_log_delta` and its `T₂` `power_log_delta`, the weight of a
    /// Chebyshev power step, then its product by the input `input_log_delta`.
    fn consumed_bits(self, power_log_delta: usize, input_log_delta: usize) -> usize {
        match self {
            Self::Identity => 0,
            Self::Square => input_log_delta,
            Self::SquareTimesInput => 2 * input_log_delta,
            Self::ChebyshevT2 => power_log_delta,
            Self::ChebyshevT2TimesInput => power_log_delta + input_log_delta,
        }
    }
}

// ── BSGS split-strategy planning ─────────────────────────────────────────────

/// Chooses how [`Polynomial::decompose_bsgs_with`] picks `log_split`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitStrategy {
    /// Closed-form choice minimising multiplicative depth.
    MinDepth,
    /// Sweep `log_split` to minimise `(CT-CT, PT-CT)` lexicographically.
    MinMult,
}

impl SplitStrategy {
    /// The `log_split`, at least 1, this strategy picks for a polynomial of `degree`: the one
    /// [`Polynomial::decompose_bsgs_with`] decomposes with.
    ///
    /// # Panics
    ///
    /// When `degree` is zero.
    pub fn log_split(self, degree: usize, parity: Parity, basis: Basis) -> usize {
        assert!(degree >= 1, "log_split: the degree must be at least 1");
        split_for_strategy(self, degree, parity, basis)
    }
}

/// Default planner picked by [`Polynomial::decompose_bsgs_with`].
pub const DEFAULT_SPLIT_STRATEGY: SplitStrategy = SplitStrategy::MinDepth;

/// Returns the BSGS log-split that minimises multiplication depth for a
/// polynomial of log-degree `log_degree`.
pub(crate) fn min_depth_split(log_degree: usize) -> usize {
    debug_assert!(log_degree >= 1, "min_depth_split requires log_degree ≥ 1");
    let s = log_degree >> 1;
    let a = (1 << s) + (1 << (log_degree - s)) + log_degree - s - 3;
    let b = (1 << (s + 1)) + (1 << (log_degree - s - 1)) + log_degree - s - 4;
    if a > b { s + 1 } else { s }
}

/// Returns the BSGS log-split that minimises total multiplication count
/// `(CT-CT, PT-CT)` lexicographically, sweeping `log_split ∈ [1, log_degree]`.
pub(crate) fn min_mult_split(degree: usize, parity: Parity, basis: Basis) -> usize {
    let log_degree = bit_len(degree);
    if log_degree <= 1 {
        return 1;
    }
    let mut best_log_split = 1usize;
    let mut best_score = (usize::MAX, usize::MAX);
    for log_split in 1..=log_degree {
        let score = estimate_op_counts(degree, log_split, parity, basis);
        if score < best_score {
            best_score = score;
            best_log_split = log_split;
        }
    }
    best_log_split
}

pub(crate) fn split_for_strategy(strategy: SplitStrategy, degree: usize, parity: Parity, basis: Basis) -> usize {
    match strategy {
        SplitStrategy::MinDepth => min_depth_split(bit_len(degree)),
        SplitStrategy::MinMult => min_mult_split(degree, parity, basis),
    }
}

/// `(ct_ct, pt_ct)` mul count for the given plan.
fn estimate_op_counts(degree: usize, log_split: usize, parity: Parity, basis: Basis) -> (usize, usize) {
    let mut baby_degrees: Vec<usize> = Vec::new();
    simulate_baby_step_decomposition(degree, log_split, &mut baby_degrees);
    if baby_degrees.is_empty() {
        return (usize::MAX, usize::MAX);
    }
    let pt_ct: usize = baby_degrees.iter().map(|&d| pt_ct_muls_for_baby_step(d, parity)).sum();
    let giant_steps = baby_degrees.len().saturating_sub(1);
    let power_basis = estimate_power_basis_muls(degree, log_split, parity, basis);
    let mut cc = giant_steps + power_basis;
    let mut pc = pt_ct;
    let trailing_const = baby_degrees.len() >= 2 && *baby_degrees.last().unwrap() == 0;
    if trailing_const && degree.is_power_of_two() && cc > 0 {
        cc -= 1;
        pc += 1;
    }
    (cc, pc)
}

/// Replays `decompose_bsgs_coeffs` structurally to collect baby-step degrees.
fn simulate_baby_step_decomposition(degree: usize, log_split: usize, out: &mut Vec<usize>) {
    let base = 1usize << log_split;
    if degree < base {
        out.push(degree);
        return;
    }
    let mut next_power = base;
    while next_power < (degree >> 1) + 1 {
        next_power <<= 1;
    }
    simulate_baby_step_decomposition(next_power - 1, log_split, out);
    simulate_baby_step_decomposition(degree - next_power, log_split, out);
}

fn pt_ct_muls_for_baby_step(degree: usize, parity: Parity) -> usize {
    let (first, step) = match parity {
        Parity::Even => (2usize, 2usize),
        Parity::Odd => (1, 2),
        Parity::Full => (1, 1),
    };
    if degree < first { 0 } else { (degree - first) / step + 1 }
}

fn estimate_power_basis_muls(degree: usize, log_split: usize, parity: Parity, basis: Basis) -> usize {
    bsgs_power_count(degree, log_split, parity, split_degree, basis)
}

/// Splits `coeffs` into its baby steps in evaluation order: a monomial series is sliced, a Chebyshev one divided by
/// `T_n` with the arithmetic of `ring`.
#[allow(clippy::too_many_arguments)]
fn decompose_bsgs_coeffs<T: Clone, R: ScalarRing<T>>(
    basis: Basis,
    coeffs: &[T],
    ring: &R,
    log_split: usize,
    max_degree: usize,
    lead: bool,
    split_leading: bool,
    visit: &mut impl FnMut(&[T]) -> Result<()>,
) -> Result<()> {
    let degree = coeffs.len().saturating_sub(1);
    let base = 1usize << log_split;
    if degree < base {
        if split_leading && should_split_leading_baby_step(degree, log_split, max_degree, lead) {
            let log_degree = bit_len(degree);
            let smaller = min_depth_split(log_degree);
            if smaller < log_split {
                return decompose_bsgs_coeffs(basis, coeffs, ring, smaller, max_degree, lead, split_leading, visit);
            }
        }
        return visit(coeffs);
    }

    let mut next_power = base;
    while next_power < (degree >> 1) + 1 {
        next_power <<= 1;
    }

    match basis {
        Basis::Monomial => {
            decompose_bsgs_coeffs(
                basis,
                &coeffs[..next_power],
                ring,
                log_split,
                max_degree,
                false,
                split_leading,
                visit,
            )?;
            decompose_bsgs_coeffs(
                basis,
                &coeffs[next_power..],
                ring,
                log_split,
                max_degree,
                lead,
                split_leading,
                visit,
            )
        }
        Basis::Chebyshev => {
            let (q, r) = factorize_coeffs_chebyshev(coeffs, next_power, ring);
            decompose_bsgs_coeffs(basis, &r, ring, log_split, max_degree, false, split_leading, visit)?;
            decompose_bsgs_coeffs(basis, &q, ring, log_split, max_degree, lead, split_leading, visit)
        }
    }
}

/// The [`BSGSPolynomial`] of the coefficients `coeffs` in `basis`, of `parity`, over the interval `[a, b]`: their baby
/// steps under `split_strategy` with the arithmetic of `ring`, each coefficient slice encoded by `encode`.
fn decompose_bsgs<T: Clone, R: ScalarRing<T>, C>(
    basis: Basis,
    coeffs: &[T],
    parity: Parity,
    split_strategy: SplitStrategy,
    ring: &R,
    mut encode: impl FnMut(&[T]) -> Result<Vec<C>>,
    (a, b): (f64, f64),
) -> Result<BSGSPolynomial<C>> {
    let degree = coeffs.len().saturating_sub(1);
    ensure!(degree >= 1, "polynomial must have degree ≥ 1");
    let log_split = split_for_strategy(split_strategy, degree, parity, basis);
    let split_leading = matches!(split_strategy, SplitStrategy::MinDepth);
    let mut baby_steps = Vec::new();
    decompose_bsgs_coeffs(
        basis,
        coeffs,
        ring,
        log_split,
        degree,
        true,
        split_leading,
        &mut |baby_coeffs| {
            let encoded = encode(baby_coeffs)?;
            ensure!(
                encoded.len() == baby_coeffs.len(),
                "the encoder returned another count than its baby step's coefficients"
            );
            baby_steps.push(encoded);
            Ok(())
        },
    )?;
    let sizes: Vec<usize> = baby_steps.iter().map(Vec::len).collect();
    let programs = BSGSPrograms {
        unfolded: FactoredPolynomial::bsgs(degree, parity, &sizes, false)?,
        folded: if sizes.len() >= 2 && sizes.last() == Some(&1) {
            Some(FactoredPolynomial::bsgs(degree, parity, &sizes, true)?)
        } else {
            None
        },
    };
    Ok(BSGSPolynomial {
        basis,
        degree,
        base: 1usize << log_split,
        baby_steps,
        programs,
        parity,
        split_strategy,
        input_transform: PolynomialInputTransform::Identity,
        a,
        b,
    })
}

fn should_split_leading_baby_step(degree: usize, log_split: usize, max_degree: usize, lead: bool) -> bool {
    if !lead || degree == 0 || log_split <= 1 {
        return false;
    }
    let next_strict_power_of_two = 1usize << bit_len(max_degree);
    let close_to_next_power = next_strict_power_of_two - (1usize << (log_split - 1));
    max_degree > close_to_next_power
}

fn bit_len(n: usize) -> usize {
    usize::BITS as usize - n.leading_zeros() as usize
}

/// The quotient and remainder of the Chebyshev series `coeffs` divided by `T_n`, by `T_(n+j) = 2 T_n T_j - T_(n-j)`,
/// with the arithmetic of `ring`.
fn factorize_coeffs_chebyshev<T: Clone, R: ScalarRing<T>>(coeffs: &[T], n: usize, ring: &R) -> (Vec<T>, Vec<T>) {
    let mut r = coeffs[..n].to_vec();
    let mut q = Vec::with_capacity(coeffs.len() - n);
    q.push(coeffs[n].clone());
    for (i, j) in (n + 1..coeffs.len()).zip(1..) {
        let mut doubled = coeffs[i].clone();
        ring.add_assign(&mut doubled, &coeffs[i]);
        q.push(doubled);
        ring.sub_assign(&mut r[n - j], &coeffs[i]);
    }
    (q, r)
}

/// Splits `n` into `(a, b)` with `n = a + b` and `|a – b|` minimised.
///
/// When `n` is a power of two `a = b = n/2`; otherwise uses the
/// Lee et al. (2020) strategy that maximises the number of odd-degree
/// Chebyshev terms.
pub fn split_degree(n: usize) -> (usize, usize) {
    assert!(n > 1);
    if n.is_power_of_two() {
        (n / 2, n / 2)
    } else {
        let k = (usize::BITS - (n - 1).leading_zeros()) as usize - 1;
        let a = (1usize << k) - 1;
        let b = n + 1 - (1usize << k);
        (a, b)
    }
}

/// Multiplicative depth (CT-CT multiplication levels) consumed by a BSGS
/// evaluation of a degree-`degree` polynomial under `strategy`.
///
/// The depth-optimal [`SplitStrategy::MinDepth`] split reaches `bit_len(degree)`
/// (`= ceil(log2(degree + 1))`). [`SplitStrategy::MinMult`] minimises the
/// multiplication count instead, which for the upper part of each
/// `[2^(b-1), 2^b)` band costs one extra level. The threshold within a band of
/// `b = bit_len(degree)` bits is `2^b − 2^((b-1)/2) + 1` (matching the giant-step
/// structure of `eval_giant_steps`).
/// `log_budget` bits a BSGS evaluation of a degree-`degree` polynomial consumes:
/// the multiplicative depth of the heaviest chain through its data-dependency
/// graph. Each `ct×ct` (power-basis build step and giant-step multiply) weighs
/// `input_log_delta`; the single baby-step `ct×pt` inner product weighs
/// `coeff_log_delta`.
///
/// Closed form. Any single path contains at most one `ct×pt` (build powers → one
/// baby-step inner product → giant `ct×ct`s), so the heaviest path is the larger
/// of the longest **pure** `ct×ct` chain and the longest chain ending in a
/// `ct×pt`:
///
/// ```text
/// consumed = max( P·Δ_in , R·Δ_in + Δ_coeff )
/// ```
///
/// `P`, the longest pure `ct×ct` chain, is `bit_len(degree)`, minus one when
/// `degree` is a power of two: then its leading term is a lone constant reached
/// only through a `ct×pt` (a `MinDepth` fold, or the deepest `MinMult` baby step),
/// so no pure chain reaches the top. For `MinMult` with `degree ≥ threshold`,
/// where [`bsgs_eval_depth`] already adds the extra level, `P = bit_len =
/// eval_depth − 1` drops out automatically, so this one expression covers both
/// strategies.
///
/// `R`, the `ct×ct` count of the longest `ct×pt`-terminated chain, is
/// `eval_depth − 1` (the highest term realises a `ct×pt` chain of the full
/// critical-path length [`bsgs_eval_depth`]) for every degree, with one
/// exception: `MinMult` degree 5, whose `[1,1,1]` baby-step layout strands the
/// third step as an additive carry, capping `R` at 1 (verified the sole exception
/// for all degrees up to 8191).
///
/// Parity- and basis-independent: those affect op *counts*, not critical-path
/// depth. Validated exhaustively against a faithful replay of the evaluator for
/// every degree `2..=511`, both strategies and bases (see the `consumed_bits_*`
/// tests).
pub fn bsgs_consumed_bits(
    degree: usize,
    strategy: SplitStrategy,
    _parity: Parity,
    _basis: Basis,
    input_log_delta: usize,
    coeff_log_delta: usize,
) -> usize {
    if degree == 0 {
        return 0;
    }
    let eval_depth = bsgs_eval_depth(degree, strategy);
    let pure_depth = bit_len(degree) - degree.is_power_of_two() as usize;
    let ctpt_depth = if matches!(strategy, SplitStrategy::MinMult) && degree == 5 {
        1
    } else {
        eval_depth - 1
    };
    (pure_depth * input_log_delta).max(ctpt_depth * input_log_delta + coeff_log_delta)
}

/// [`bsgs_consumed_bits`] when each power-basis build step consumes `power_log_delta` bits and each giant-step `ct×ct`
/// `input_log_delta`: a Chebyshev basis that counts the doubling of `2·T_a·T_b − T_c` in its rescale builds each power
/// one bit cheaper. Equal weights take the closed form, others the schedule replay.
pub fn bsgs_consumed_bits_with_power_steps(
    degree: usize,
    strategy: SplitStrategy,
    parity: Parity,
    basis: Basis,
    power_log_delta: usize,
    input_log_delta: usize,
    coeff_log_delta: usize,
) -> usize {
    if power_log_delta == input_log_delta {
        return bsgs_consumed_bits(degree, strategy, parity, basis, input_log_delta, coeff_log_delta);
    }
    bsgs_consumed_bits_replay(
        degree,
        strategy,
        parity,
        basis,
        power_log_delta,
        input_log_delta,
        coeff_log_delta,
    )
}

/// Faithful replay of the homomorphic BSGS schedule: flat baby-step list,
/// iterative giant-step pairing (`b = b·Xᵍˢᵖ + a`), trailing-constant fold, each power-basis build step weighing
/// `power_log_delta` and each giant-step `ct×ct` `input_log_delta`.
/// With equal weights it computes the same heaviest-chain weight as [`bsgs_consumed_bits`], which is tested against it.
fn bsgs_consumed_bits_replay(
    degree: usize,
    strategy: SplitStrategy,
    parity: Parity,
    basis: Basis,
    power_log_delta: usize,
    input_log_delta: usize,
    coeff_log_delta: usize,
) -> usize {
    if degree == 0 {
        return 0;
    }
    let log_split = split_for_strategy(strategy, degree, parity, basis);
    // Accurate flat baby-step degree list, mirroring `decompose_bsgs_coeffs`
    // (including the `MinDepth` leading-split recursion).
    let split_leading = matches!(strategy, SplitStrategy::MinDepth);
    let mut baby_degrees: Vec<usize> = Vec::new();
    collect_baby_step_degrees(degree, log_split, degree, true, split_leading, &mut baby_degrees);

    // A trailing lone constant is folded into the top power as a `ct×pt` (see the
    // ckks evaluator); its fold power `degree` is a built giant power iff `degree`
    // is a power of two.
    let n_baby = baby_degrees.len();
    let trailing_const = n_baby >= 2 && baby_degrees[n_baby - 1] == 0;
    let can_fold = trailing_const && degree.is_power_of_two();
    let n_to_process = if can_fold { n_baby - 1 } else { n_baby };

    // Weight of one evaluated baby step: the build depth of its deepest used power
    // (`ct×ct`s) plus the single `ct×pt` inner product. A lone constant is free
    // (it is just an encoded plaintext at full budget).
    let baby_weight = |d: usize| -> usize {
        let highest = match parity {
            Parity::Full => d,
            Parity::Odd => d - (d + 1) % 2,
            Parity::Even => d - d % 2,
        };
        if highest == 0 {
            0
        } else {
            power_basis_depth(highest) * power_log_delta + coeff_log_delta
        }
    };

    let mut active: Vec<(usize, usize)> = baby_degrees[..n_to_process].iter().map(|&d| (d, baby_weight(d))).collect();

    // Replay the giant-step pairing of `eval_giant_steps`: adjacent equal-degree
    // steps combine as `b = b·Xᵍˢᵖ + a` (one `ct×ct`); the odd one out carries.
    while active.len() > 1 {
        let mut next: Vec<(usize, usize)> = Vec::with_capacity(active.len().div_ceil(2));
        let mut i = 0;
        while i < active.len() {
            let is_last = i + 1 == active.len();
            if !is_last && active[i].0 == active[i + 1].0 {
                let gsp = (active[i].0 + 1).next_power_of_two();
                let x_pow = power_basis_depth(gsp) * power_log_delta;
                // b = b·Xᵍˢᵖ (ct×ct) then + a.
                let combined = (x_pow.max(active[i + 1].1) + input_log_delta).max(active[i].1);
                next.push((2 * gsp - 1, combined));
                i += 2;
            } else if is_last && i > 0 {
                let degree_carry = next.last().map_or(active[i].0, |&(d, _)| d);
                next.push((degree_carry, active[i].1));
                i += 1;
            } else {
                next.push(active[i]);
                i += 1;
            }
        }
        active = next;
    }

    let mut consumed = active[0].1;
    if can_fold {
        // res += X^degree · last_const (build `ct×ct`s + one `ct×pt`).
        consumed = consumed.max(power_basis_depth(degree) * power_log_delta + coeff_log_delta);
    }
    consumed
}

/// Degree-only replay of [`decompose_bsgs_coeffs`] collecting the flat baby-step
/// degree list (basis-independent: both monomial and Chebyshev factorizations
/// split at the same `next_power`). Honors the `MinDepth` leading-split recursion.
fn collect_baby_step_degrees(
    degree: usize,
    log_split: usize,
    max_degree: usize,
    lead: bool,
    split_leading: bool,
    out: &mut Vec<usize>,
) {
    let base = 1usize << log_split;
    if degree < base {
        if split_leading && should_split_leading_baby_step(degree, log_split, max_degree, lead) {
            let smaller = min_depth_split(bit_len(degree));
            if smaller < log_split {
                collect_baby_step_degrees(degree, smaller, max_degree, lead, split_leading, out);
                return;
            }
        }
        out.push(degree);
        return;
    }
    let mut next_power = base;
    while next_power < (degree >> 1) + 1 {
        next_power <<= 1;
    }
    collect_baby_step_degrees(next_power - 1, log_split, max_degree, false, split_leading, out);
    collect_baby_step_degrees(degree - next_power, log_split, max_degree, lead, split_leading, out);
}

/// Multiplicative depth (chained `ct×ct`) to build the power-basis element of
/// index `i`, via the same balanced [`split_degree`] recursion the evaluator
/// uses. `X¹` (the input) has depth 0.
fn power_basis_depth(i: usize) -> usize {
    if i <= 1 {
        0
    } else {
        let (a, b) = split_degree(i);
        power_basis_depth(a).max(power_basis_depth(b)) + 1
    }
}

/// `(ct×ct, ct×pt)` multiplication counts for a BSGS evaluation.
pub fn bsgs_op_counts(degree: usize, strategy: SplitStrategy, parity: Parity, basis: Basis) -> (usize, usize) {
    if degree == 0 {
        return (0, 0);
    }
    estimate_op_counts(degree, split_for_strategy(strategy, degree, parity, basis), parity, basis)
}

pub fn bsgs_eval_depth(degree: usize, strategy: SplitStrategy) -> usize {
    if degree == 0 {
        return 0;
    }
    let b = bit_len(degree);
    match strategy {
        SplitStrategy::MinDepth => b,
        SplitStrategy::MinMult => {
            let threshold = (1usize << b) - (1usize << ((b - 1) / 2)) + 1;
            if degree >= threshold { b + 1 } else { b }
        }
    }
}

// ── Polynomial ───────────────────────────────────────────────────────────────

/// Affine change of basis `(u, w)` such that `y = u·x + w` maps an evaluation
/// point `x` in the approximation interval `[a, b]` to the variable the
/// coefficients of `basis` are expressed in.
///
/// - [`Basis::Monomial`]: identity: `(1, 0)` (coefficients are in `x` directly).
/// - [`Basis::Chebyshev`]: normalization of `[a, b]` onto the canonical `[-1, 1]`:
///   `u = 2/(b−a)`, `w = −(a+b)/(b−a)`, i.e. `y = (2x − a − b)/(b − a)`.
///
/// The pair lets a caller apply the remap to a ciphertext (`ct ← u·ct + w`)
/// before a homomorphic evaluation that assumes coefficients in the normalized
/// variable. See [`Polynomial::change_of_basis`].
pub fn change_of_basis<F: Float>(basis: Basis, a: F, b: F) -> (F, F) {
    match basis {
        Basis::Monomial => (F::one(), F::zero()),
        Basis::Chebyshev => {
            let two = F::one() + F::one();
            let span = b - a;
            (two / span, -(a + b) / span)
        }
    }
}

/// A plaintext polynomial with real coefficients.
///
/// `coeffs[i]` is the coefficient of the degree-`i` term (monomial basis) or
/// of `Tᵢ(x)` (Chebyshev basis).
pub struct Polynomial<F> {
    pub basis: Basis,
    pub coeffs: Vec<F>,
    pub parity: Parity,
    /// Lower bound of the interval `[a, b]` the approximation is valid over.
    pub a: F,
    /// Upper bound of the interval `[a, b]` the approximation is valid over.
    ///
    /// The coefficients are expressed in the variable `y = u·x + w` of
    /// [`change_of_basis`](Self::change_of_basis): for `Chebyshev` this maps
    /// `[a, b]` onto `[-1, 1]`, for `Monomial` it is the identity (so `[a, b]` is
    /// pure metadata). Defaults to `[-1, 1]`; set via
    /// [`with_interval`](Self::with_interval) or
    /// [`chebyshev_interpolate`](Self::chebyshev_interpolate).
    pub b: F,
}

impl<F> Polynomial<F>
where
    F: Float + FloatConst + FromPrimitive + Debug,
{
    /// Constructs a polynomial and auto-detects even/odd symmetry.
    pub fn new(basis: Basis, coeffs: Vec<F>) -> Self {
        let parity = if coeffs.iter().enumerate().all(|(i, &c)| i.is_multiple_of(2) || c == F::zero()) {
            Parity::Even
        } else if coeffs
            .iter()
            .enumerate()
            .all(|(i, &c)| !i.is_multiple_of(2) || c == F::zero())
        {
            Parity::Odd
        } else {
            Parity::Full
        };
        Self::new_with_parity(basis, coeffs, parity)
    }

    pub fn new_with_parity(basis: Basis, coeffs: Vec<F>, parity: Parity) -> Self {
        let one = F::one();
        Self {
            basis,
            coeffs,
            parity,
            a: -one,
            b: one,
        }
    }

    /// Sets the approximation interval `[a, b]` (see the [`a`](Self::a)/[`b`](Self::b)
    /// fields). For `Chebyshev` this is the domain remapped onto `[-1, 1]`; for
    /// `Monomial` it is metadata only.
    pub fn with_interval(mut self, a: F, b: F) -> Self {
        self.a = a;
        self.b = b;
        self
    }

    /// The approximation interval `[a, b]`.
    pub fn interval(&self) -> (F, F) {
        (self.a, self.b)
    }

    /// Affine change of basis `(u, w)` mapping `x ∈ [a, b]` to the variable the
    /// coefficients are expressed in (`y = u·x + w`). See the free function
    /// [`change_of_basis`].
    pub fn change_of_basis(&self) -> (F, F) {
        change_of_basis(self.basis, self.a, self.b)
    }

    pub fn chebyshev_interpolate<Fun>(degree: usize, a: F, b: F, f: Fun) -> Result<Self>
    where
        Fun: Fn(F) -> F,
    {
        chebyshev_interpolate(degree, a, b, f, F::cos)
    }

    /// Interpolates with the given cosine for the Chebyshev nodes, so callers
    /// can pin the node values independently of the platform libm.
    pub fn chebyshev_interpolate_with_cos<Fun, Cos>(degree: usize, a: F, b: F, f: Fun, cos: Cos) -> Result<Self>
    where
        Fun: Fn(F) -> F,
        Cos: Fn(F) -> F,
    {
        chebyshev_interpolate(degree, a, b, f, cos)
    }

    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    /// Evaluates the polynomial at `x`.
    ///
    /// Uses Horner's method (monomial) or Clenshaw's algorithm (Chebyshev).
    /// For Chebyshev, `x` should lie in `[−1, 1]`.
    pub fn evaluate(&self, x: F) -> F {
        evaluate_coeffs(self.basis, &self.coeffs, x)
    }

    /// Evaluates this polynomial at `x` in its original interval `[a, b]`,
    /// applying [`change_of_basis`](Self::change_of_basis) first: identity for
    /// `Monomial`, the `[a,b]→[-1,1]` remap for `Chebyshev`.
    pub fn evaluate_on_interval(&self, x: F) -> F {
        let (u, w) = self.change_of_basis();
        self.evaluate(u * x + w)
    }

    /// Folds an even or odd polynomial through a quadratic input transform.
    ///
    /// Monomial polynomials use `u = x²`; Chebyshev polynomials use
    /// `u = T₂(x)`. For even `P`, the result satisfies `P(x) = Q(u)`. For odd
    /// `P`, it satisfies `P(x) = x·Q(u)`. The accompanying transform records how
    /// to recover the source polynomial.
    pub fn fold_parity(&self) -> Result<(Self, PolynomialInputTransform)> {
        let (start, transform) = match (self.basis, self.parity) {
            (Basis::Monomial, Parity::Even) => (0, PolynomialInputTransform::Square),
            (Basis::Monomial, Parity::Odd) => (1, PolynomialInputTransform::SquareTimesInput),
            (Basis::Chebyshev, Parity::Even) => (0, PolynomialInputTransform::ChebyshevT2),
            (Basis::Chebyshev, Parity::Odd) => (1, PolynomialInputTransform::ChebyshevT2TimesInput),
            (_, Parity::Full) => return Err(anyhow!("parity folding requires even or odd parity")),
        };
        let minimum_degree = if self.parity == Parity::Even { 2 } else { 3 };
        ensure!(
            self.degree() >= minimum_degree,
            "parity folding a {:?} polynomial requires degree ≥ {minimum_degree}",
            self.parity
        );
        ensure!(
            self.coeffs
                .iter()
                .enumerate()
                .all(|(i, &coefficient)| { i.is_multiple_of(2) == (self.parity == Parity::Even) || coefficient == F::zero() }),
            "parity folding requires coefficients consistent with {:?} parity",
            self.parity
        );

        if self.basis == Basis::Monomial || self.parity == Parity::Even {
            let coeffs = self.coeffs.iter().skip(start).step_by(2).copied().collect();
            return Ok((Self::new_with_parity(self.basis, coeffs, Parity::Full), transform));
        }

        match self.parity {
            Parity::Odd => {
                // Rₖ(u) = T₂ₖ₊₁(x) / x in the Chebyshev basis of
                // u = T₂(x). Build Rₖ with the recurrence
                // R₀ = 1, R₁ = 2T₁ - T₀,
                // Rₖ₊₁ = 2T₁ Rₖ - Rₖ₋₁.
                let odd_coeffs: Vec<F> = self.coeffs.iter().skip(1).step_by(2).copied().collect();
                let mut q = vec![F::zero(); odd_coeffs.len()];
                let mut r_prev = Vec::new();
                let mut r = vec![F::one()];
                let two = F::one() + F::one();

                for (k, &coefficient) in odd_coeffs.iter().enumerate() {
                    for (i, &value) in r.iter().enumerate() {
                        q[i] = q[i] + coefficient * value;
                    }
                    if k + 1 == odd_coeffs.len() {
                        break;
                    }

                    let mut next = if k == 0 {
                        vec![-F::one(), two]
                    } else {
                        let mut next = vec![F::zero(); r.len() + 1];
                        for (i, &value) in r.iter().enumerate() {
                            if i == 0 {
                                next[1] = next[1] + two * value;
                            } else {
                                next[i - 1] = next[i - 1] + value;
                                next[i + 1] = next[i + 1] + value;
                            }
                        }
                        for (i, &value) in r_prev.iter().enumerate() {
                            next[i] = next[i] - value;
                        }
                        next
                    };
                    std::mem::swap(&mut r_prev, &mut r);
                    std::mem::swap(&mut r, &mut next);
                }

                Ok((Self::new_with_parity(Basis::Chebyshev, q, Parity::Full), transform))
            }
            _ => unreachable!("monomial and even folds return above"),
        }
    }

    /// Decomposes this polynomial into a [`BSGSPolynomial`], encoding each baby-step coefficient slice with the
    /// scheme-supplied `encode` closure into one value per coefficient.
    ///
    /// # Errors
    ///
    /// For a polynomial of degree 0, the errors of `encode`, and when `encode` returns another count than the
    /// coefficients of its slice.
    pub fn decompose_bsgs_with<C>(
        &self,
        split_strategy: SplitStrategy,
        encode: impl FnMut(&[F]) -> Result<Vec<C>>,
    ) -> Result<BSGSPolynomial<C>> {
        decompose_bsgs(
            self.basis,
            &self.coeffs,
            self.parity,
            split_strategy,
            &PlainRing,
            encode,
            (
                self.a.to_f64().expect("interval lower bound must convert to f64"),
                self.b.to_f64().expect("interval upper bound must convert to f64"),
            ),
        )
    }

    /// Folds this even/odd polynomial through `x²` (monomial) or `T₂`
    /// (Chebyshev), then decomposes and encodes the lower-degree polynomial.
    ///
    /// This is explicit because the odd transform costs a final ciphertext
    /// multiplication and can increase depth for some degrees. The returned
    /// decomposition carries the transform and includes its cost in
    /// [`BSGSPolynomial::eval_depth`] and [`BSGSPolynomial::consumed_bits`].
    pub fn decompose_bsgs_folded_with<C>(
        &self,
        split_strategy: SplitStrategy,
        encode: impl FnMut(&[F]) -> Result<Vec<C>>,
    ) -> Result<BSGSPolynomial<C>> {
        let (folded, input_transform) = self.fold_parity()?;
        let mut bsgs = folded.decompose_bsgs_with(split_strategy, encode)?;
        bsgs.input_transform = input_transform;
        // The public interval still describes the source input. Evaluation first
        // applies its change of basis, then the attached quadratic transform.
        bsgs.a = self.a.to_f64().expect("interval lower bound must convert to f64");
        bsgs.b = self.b.to_f64().expect("interval upper bound must convert to f64");
        Ok(bsgs)
    }
}

/// Evaluates the polynomial with coefficients `coeffs` (in `basis`) at `x`.
///
/// Horner's method (monomial) or Clenshaw's algorithm (Chebyshev); for
/// Chebyshev, `x` should lie in `[−1, 1]`. Operates on a borrowed slice so
/// callers (e.g. complex polynomials) can evaluate their components without
/// allocating intermediate [`Polynomial`]s.
pub fn evaluate_coeffs<F>(basis: Basis, coeffs: &[F], x: F) -> F
where
    F: Float,
{
    match basis {
        Basis::Monomial => {
            let mut y = F::zero();
            for &c in coeffs.iter().rev() {
                y = y * x + c;
            }
            y
        }
        Basis::Chebyshev => {
            let n = coeffs.len();
            if n == 0 {
                return F::zero();
            }
            if n == 1 {
                return coeffs[0];
            }
            let two = F::one() + F::one();
            let mut b2 = F::zero();
            let mut b1 = F::zero();
            for i in (1..n).rev() {
                let tmp = two * x * b1 - b2 + coeffs[i];
                b2 = b1;
                b1 = tmp;
            }
            coeffs[0] + x * b1 - b2
        }
    }
}

/// Returns the Chebyshev interpolation polynomial of degree `degree` for `f`
/// on `[a, b]`.
///
/// The coefficients are expressed in the normalized Chebyshev variable
/// `u = (2x-a-b)/(b-a)`. Use [`Polynomial::evaluate_on_interval`] for host
/// evaluation on the original interval, or evaluate homomorphically on an
/// input ciphertext that has already been mapped to `u`.
fn chebyshev_interpolate<F, Fun, Cos>(degree: usize, a: F, b: F, f: Fun, cos: Cos) -> Result<Polynomial<F>>
where
    F: Float + FloatConst + FromPrimitive + Debug,
    Fun: Fn(F) -> F,
    Cos: Fn(F) -> F,
{
    ensure!(a < b, "chebyshev_interpolate: expected a < b");

    let n = degree + 1;
    let two = F::one() + F::one();
    let half = F::from_f64(0.5).expect("0.5 must be representable");
    let center = (a + b) * half;
    let radius = (b - a) * half;
    let pi_over_n = F::PI() / F::from_usize(n).expect("n must fit in scalar");

    let mut coeffs = vec![F::zero(); n];
    for k in (1..=n).rev() {
        let theta = (F::from_usize(k).expect("k must fit in scalar") - half) * pi_over_n;
        let u = cos(theta);
        let val = f(center + radius * u);
        let mut t_prev = F::one();
        let mut t = u;
        for coeff in coeffs.iter_mut() {
            *coeff = *coeff + val * t_prev;
            let t_next = two * u * t - t_prev;
            t_prev = t;
            t = t_next;
        }
    }

    let inv_n = F::one() / F::from_usize(n).expect("n must fit in scalar");
    coeffs[0] = coeffs[0] * inv_n;
    let two_over_n = two * inv_n;
    for coeff in coeffs.iter_mut().skip(1) {
        *coeff = *coeff * two_over_n;
    }

    Ok(Polynomial::new(Basis::Chebyshev, coeffs).with_interval(a, b))
}

// ── BSGSPolynomial ────────────────────────────────────────────────────────────

/// The factored programs compiled once at decomposition.
#[derive(Clone)]
struct BSGSPrograms {
    unfolded: BSGSProgram,
    /// Present only when the last baby step is a lone constant and there are at least two baby steps.
    folded: Option<BSGSProgram>,
}

/// A polynomial decomposed for Baby-Step-Giant-Step (BSGS) evaluation.
///
/// Each baby step holds one encoded value per coefficient, in degree order: `baby_steps[0]` is the lowest-degree baby
/// polynomial containing the constant and low-degree terms; `baby_steps[n−1]` is the highest-degree baby polynomial.
///
/// Construct via [`Polynomial::decompose_bsgs_with`].
pub struct BSGSPolynomial<C> {
    basis: Basis,
    degree: usize,
    base: usize,
    baby_steps: Vec<Vec<C>>,
    programs: BSGSPrograms,
    parity: Parity,
    split_strategy: SplitStrategy,
    input_transform: PolynomialInputTransform,
    /// Approximation interval `[a, b]`, carried from the source [`Polynomial`]
    /// (stored as `f64`, decoupled from the erased coefficient type `C`). See
    /// [`change_of_basis`](Self::change_of_basis).
    a: f64,
    b: f64,
}

impl<BE: Backend, C, Rg: Ring> BSGSPolynomialInfos<BE, Rg> for BSGSPolynomial<C>
where
    C: GLWEInfos + BSGSMeta + IntPolyInfos,
{
    type Coeffs = C;

    fn degree(&self) -> usize {
        BSGSPolynomial::degree(self)
    }

    fn baby_steps(&self) -> usize {
        BSGSPolynomial::baby_steps(self).len()
    }

    fn baby_step(&self, i: usize) -> &[Self::Coeffs] {
        BSGSPolynomial::baby_step(self, i)
    }

    fn basis(&self) -> Basis {
        BSGSPolynomial::basis(self)
    }

    fn parity(&self) -> Parity {
        BSGSPolynomial::parity(self)
    }

    fn log_split(&self) -> usize {
        BSGSPolynomial::log_split(self)
    }

    fn split_strategy(&self) -> SplitStrategy {
        self.split_strategy
    }

    fn input_transform(&self) -> PolynomialInputTransform {
        self.input_transform
    }

    fn program(&self, folded: bool) -> Option<&BSGSProgram> {
        BSGSPolynomial::program(self, folded)
    }
}

impl<C> BSGSPolynomial<C> {
    /// Decomposes the polynomial of coefficients `coeffs` in `basis`, of `parity`, whose arithmetic `ring` does, as
    /// [`Polynomial::decompose_bsgs_with`] decomposes a real one: a Chebyshev series is divided by `T_n` in `ring`, a
    /// monomial one only sliced. The interval is `[-1, 1]`.
    ///
    /// # Errors
    ///
    /// For a polynomial of degree 0, the errors of `encode`, and when `encode` returns another count than the
    /// coefficients of its slice.
    pub fn decompose_with<T: Clone, R: ScalarRing<T>>(
        basis: Basis,
        coeffs: &[T],
        parity: Parity,
        split_strategy: SplitStrategy,
        ring: &R,
        encode: impl FnMut(&[T]) -> Result<Vec<C>>,
    ) -> Result<Self> {
        decompose_bsgs(basis, coeffs, parity, split_strategy, ring, encode, (-1.0, 1.0))
    }

    /// Returns the polynomial basis used by this decomposition.
    pub fn basis(&self) -> Basis {
        self.basis
    }

    /// Returns the degree encoded by this BSGS decomposition.
    ///
    /// This is half the source degree when [`Self::input_transform`] is a
    /// quadratic parity fold.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Returns the baby-step base used by this decomposition.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Returns the baby-step split as `log2(base)`.
    pub fn log_split(&self) -> usize {
        self.base.trailing_zeros() as usize
    }

    /// Number consecutives multiplications needed to evaluate this polynomial.
    pub fn eval_depth(&self) -> usize {
        bsgs_eval_depth(self.degree(), self.split_strategy) + self.input_transform.extra_depth()
    }

    /// `log_budget` bits consumed evaluating this polynomial on a ciphertext, as
    /// the longest (heaviest) chain through the BSGS data-dependency graph.
    ///
    /// `input_log_delta` is the scale of the input ciphertext / its powers
    /// (consumed by every `ct×ct` along the chain: power basis and giant steps);
    /// `coeff_log_delta` is the scale of the encoded polynomial coefficients
    /// (consumed by the single `ct×pt` baby-step inner product on the chain).
    ///
    /// The chain has `eval_depth` multiplications; `eval_depth - 1` of them are
    /// `ct×ct` (weight `input_log_delta`). The weight of the deepest level
    /// depends on whether a full-depth all-`ct×ct` chain exists:
    ///
    /// - **`MinDepth`, non-degenerate**: the recursion keeps the baby-step
    ///   `ct×pt` shallow, so the deepest chain is all `ct×ct` (a giant squaring);
    ///   the top weight is `max(input, coeff)` (the `coeff` only wins if it
    ///   exceeds `input`).
    /// - **`MinMult`, or the degenerate `MinDepth` case** where the leading chunk
    ///   is a bare constant (a power-of-two degree with a trailing-constant
    ///   split): the deepest chain includes the baby-step `ct×pt`, so the top
    ///   weight is `coeff`.
    pub fn consumed_bits(&self, input_log_delta: usize, coeff_log_delta: usize) -> usize {
        self.consumed_bits_with_power_steps(input_log_delta, input_log_delta, coeff_log_delta)
    }

    /// [`Self::consumed_bits`] with each Chebyshev power step, the input transform's `T₂` included, consuming
    /// `power_log_delta` bits ([`bsgs_consumed_bits_with_power_steps`]).
    pub fn consumed_bits_with_power_steps(
        &self,
        power_log_delta: usize,
        input_log_delta: usize,
        coeff_log_delta: usize,
    ) -> usize {
        bsgs_consumed_bits_with_power_steps(
            self.degree,
            self.split_strategy,
            self.parity,
            self.basis,
            power_log_delta,
            input_log_delta,
            coeff_log_delta,
        ) + self.input_transform.consumed_bits(power_log_delta, input_log_delta)
    }

    /// Returns the encoded coefficients of every baby step.
    pub fn baby_steps(&self) -> &[Vec<C>] {
        &self.baby_steps
    }

    /// Returns the encoded coefficients of one baby step.
    ///
    /// # Panics
    ///
    /// If `i >= self.baby_steps().len()`.
    pub fn baby_step(&self, i: usize) -> &[C] {
        &self.baby_steps[i]
    }

    /// Returns the polynomial parity carried by this decomposition.
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// Returns the input rewrite required by this decomposition.
    pub fn input_transform(&self) -> PolynomialInputTransform {
        self.input_transform
    }

    /// The approximation interval `[a, b]` carried from the source polynomial.
    pub fn interval(&self) -> (f64, f64) {
        (self.a, self.b)
    }

    /// Affine change of basis `(u, w)` mapping `x ∈ [a, b]` to the coefficient
    /// variable (`y = u·x + w`). See the free function [`change_of_basis`].
    pub fn change_of_basis(&self) -> (f64, f64) {
        change_of_basis(self.basis, self.a, self.b)
    }

    /// The factored program of this decomposition, `None` for `folded` without a trailing lone constant.
    pub fn program(&self, folded: bool) -> Option<&BSGSProgram> {
        if folded {
            self.programs.folded.as_ref()
        } else {
            Some(&self.programs.unfolded)
        }
    }

    /// Rebuilds this BSGS polynomial by mapping every borrowed baby-step coefficient.
    pub fn map_baby_steps_ref<D>(&self, mut f: impl FnMut(&C) -> D) -> BSGSPolynomial<D> {
        BSGSPolynomial {
            basis: self.basis,
            degree: self.degree,
            base: self.base,
            baby_steps: self.baby_steps.iter().map(|step| step.iter().map(&mut f).collect()).collect(),
            programs: self.programs.clone(),
            parity: self.parity,
            split_strategy: self.split_strategy,
            input_transform: self.input_transform,
            a: self.a,
            b: self.b,
        }
    }
}

// ── BSGS evaluation data traits ───────────────────────────────────────────────

/// Per-operation semantic precision carried by a value during BSGS evaluation.
///
/// `log_budget` is the remaining homomorphic headroom and `log_delta` the
/// encoded scaling precision; `k = log_budget + log_delta`.
pub trait BSGSMeta {
    fn bsgs_log_budget(&self) -> usize;
    fn bsgs_log_delta(&self) -> usize;
}

/// Mutable semantic precision access.
pub trait SetBSGSMeta: BSGSMeta {
    fn set_bsgs_log_budget(&mut self, log_budget: usize);
    fn set_bsgs_log_delta(&mut self, log_delta: usize);
}

/// Read access to a decomposed BSGS polynomial during evaluation.
pub trait BSGSPolynomialInfos<BE: Backend, Rg: Ring = Standard> {
    type Coeffs: IntPolyInfos + GLWEInfos + BSGSMeta;
    fn degree(&self) -> usize;
    fn baby_steps(&self) -> usize;
    fn baby_step(&self, i: usize) -> &[Self::Coeffs];
    fn basis(&self) -> Basis;
    fn parity(&self) -> Parity;
    fn log_split(&self) -> usize;
    fn split_strategy(&self) -> SplitStrategy;
    fn input_transform(&self) -> PolynomialInputTransform {
        PolynomialInputTransform::Identity
    }
    /// The factored program of the decomposition, `None` for `folded` without a trailing lone constant.
    fn program(&self, folded: bool) -> Option<&BSGSProgram>;
}

// ── PowerBasis ────────────────────────────────────────────────────────────────

/// Read access to the pre-computed powers feeding a BSGS evaluation.
pub trait PowerBasisHelper<BE: Backend, A, Rg: Ring = Standard> {
    fn basis(&self) -> Basis;
    fn has_power(&self, power: usize) -> bool;
    fn get(&self, power: usize) -> Result<&A>;
}

/// Stores pre-computed powers of a ciphertext for BSGS polynomial evaluation.
///
/// `values[n]` = X^n (monomial basis) or Tₙ(X) (Chebyshev basis).
/// `values[1]` must be provided at construction time.
pub struct PowerBasis<A> {
    pub(crate) basis: Basis,
    pub(crate) values: HashMap<usize, A>,
}

impl<A> PowerBasis<A> {
    /// Creates a power basis with `x` treated as X (or T₁(X) for Chebyshev).
    pub fn new(basis: Basis, x: A) -> Self {
        let mut values = HashMap::new();
        values.insert(1, x);
        Self { basis, values }
    }

    /// Returns the polynomial basis represented by the stored powers.
    pub fn basis(&self) -> Basis {
        self.basis
    }

    /// Returns a reference to the stored power at degree `n`, if computed.
    pub fn get_stored(&self, n: usize) -> Option<&A> {
        self.values.get(&n)
    }

    /// Returns whether the power at degree `n` is stored.
    pub fn contains_power(&self, n: usize) -> bool {
        self.values.contains_key(&n)
    }

    /// Stores `value` as the power at degree `n`, replacing any existing entry.
    pub fn set_power(&mut self, n: usize, value: A) {
        self.values.insert(n, value);
    }

    /// Removes and returns a stored power.
    pub fn take_power(&mut self, n: usize) -> Option<A> {
        self.values.remove(&n)
    }
}

/// The scheme products a [`PowerBasis`] is generated with.
///
/// [`Self::gen_power`] owns the schedule: an entry is made of the two entries [`Self::split`]
/// names, and, on the Chebyshev basis, of the entry at their difference. The scheme supplies
/// the product, with its precision bookkeeping and the storage of the result. `S` is the state
/// the products thread, the scratch arena an entry may be carved from.
pub trait PowerBasisProducts<A, S> {
    /// The two entries the entry `n >= 2` is made of: `n = a + b` with `a, b >= 1`.
    fn split(&self, n: usize) -> (usize, usize);

    /// Computes the entry `a + b` of `basis` from its entries `a` and `b` and, on the Chebyshev
    /// basis when `a != b`, `|a - b|`, all stored: `X^a X^b`, or `2 T_a T_b - T_|a - b|`.
    /// Returns it with what is left of `scratch`.
    fn product(&self, basis: &PowerBasis<A>, a: usize, b: usize, scratch: S) -> Result<(A, S)>;

    /// Stores the entry `n` in `basis`, with the entries it is made of, each computed once, in
    /// the order `a`, `b`, then `|a - b|`. Returns what is left of `scratch`.
    fn gen_power(&self, basis: &mut PowerBasis<A>, n: usize, scratch: S) -> Result<S> {
        if basis.contains_power(n) {
            return Ok(scratch);
        }
        ensure!(n >= 2, "PowerBasis: the entry {n} must be provided at construction");
        let (a, b) = self.split(n);
        let scratch = self.gen_power(basis, a, scratch)?;
        let scratch = self.gen_power(basis, b, scratch)?;
        let scratch = if basis.basis == Basis::Chebyshev && a != b {
            self.gen_power(basis, a.abs_diff(b), scratch)?
        } else {
            scratch
        };
        let (value, scratch) = self.product(basis, a, b, scratch)?;
        basis.set_power(n, value);
        Ok(scratch)
    }
}

/// The powers of `x` a basis is generated for ahead of the BSGS evaluation of a polynomial of `degree`, split into baby
/// steps of `2^log_split` powers of `parity`, under a split halving powers of two: the largest power of two at most
/// `degree`, whose halvings give every giant power and `x^2`, and the baby-step powers of `parity` below the base
/// past `x^2`.
pub fn bsgs_power_targets(degree: usize, log_split: usize, parity: Parity) -> impl Iterator<Item = usize> {
    let largest_pow2 = if degree == 0 { 0 } else { 1usize << (bit_len(degree) - 1) };
    let baby_limit = (1usize << log_split).min(degree + 1);
    let (first, step) = match parity {
        Parity::Even => (4, 2),
        Parity::Odd => (3, 2),
        Parity::Full => (3, 1),
    };
    (largest_pow2 >= 2)
        .then_some(largest_pow2)
        .into_iter()
        .chain((first..baby_limit).step_by(step))
}

/// The entries [`PowerBasisProducts::gen_power`] adds to a basis holding only `x` when asked for each of
/// [`bsgs_power_targets`] under `split`, from [`power_basis_gen_count`], or, past the entries it tracks, a bound: every
/// power below the base and every power of two.
pub fn bsgs_power_count(
    degree: usize,
    log_split: usize,
    parity: Parity,
    split: impl Fn(usize) -> (usize, usize),
    basis: Basis,
) -> usize {
    power_basis_gen_count(bsgs_power_targets(degree, log_split, parity), split, basis)
        .unwrap_or((1usize << log_split).min(degree + 1) + usize::BITS as usize)
}

/// Largest entry, powers of two aside, [`power_basis_gen_count`] tracks.
pub const POWER_BASIS_TRACKED_ENTRIES: usize = 1 << 12;

/// The number of entries [`PowerBasisProducts::gen_power`] adds to a basis holding only its
/// entry 1 when asked for each of `targets` under `split`, replayed on the stack, so that a
/// scratch query can read it. `None` when an entry that is not a power of two reaches
/// [`POWER_BASIS_TRACKED_ENTRIES`].
pub fn power_basis_gen_count(
    targets: impl IntoIterator<Item = usize>,
    split: impl Fn(usize) -> (usize, usize),
    basis: Basis,
) -> Option<usize> {
    struct Seen {
        pow2: u64,
        rest: [u64; POWER_BASIS_TRACKED_ENTRIES / 64],
    }
    fn add(seen: &mut Seen, n: usize, split: &impl Fn(usize) -> (usize, usize), basis: Basis) -> Option<usize> {
        if n < 2 {
            return Some(0);
        }
        let (word, bit) = if n.is_power_of_two() {
            (&mut seen.pow2, n.trailing_zeros())
        } else {
            (seen.rest.get_mut(n / 64)?, (n % 64) as u32)
        };
        if *word >> bit & 1 == 1 {
            return Some(0);
        }
        *word |= 1 << bit;
        let (a, b) = split(n);
        let c = if basis == Basis::Chebyshev { a.abs_diff(b) } else { 0 };
        Some(1 + add(seen, a, split, basis)? + add(seen, b, split, basis)? + add(seen, c, split, basis)?)
    }
    let mut seen = Seen {
        pow2: 0,
        rest: [0; POWER_BASIS_TRACKED_ENTRIES / 64],
    };
    targets
        .into_iter()
        .try_fold(0usize, |count, n| Some(count + add(&mut seen, n, &split, basis)?))
}

impl<BE: Backend, A, Rg: Ring> PowerBasisHelper<BE, A, Rg> for PowerBasis<A>
where
    A: GLWEToBackendRef<BE, Rg>,
{
    fn basis(&self) -> Basis {
        self.basis
    }

    fn has_power(&self, power: usize) -> bool {
        self.values.contains_key(&power)
    }

    fn get(&self, power: usize) -> Result<&A> {
        self.values
            .get(&power)
            .ok_or_else(|| anyhow!("PowerBasis: X^{power} not computed; call gen_power or populate first"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layouts::{ZqRing, scalar_ring::tests::SmallModulus};

    #[test]
    fn decomposition_compiles_the_folded_variant_only_for_a_trailing_constant() -> anyhow::Result<()> {
        let mut seen = [false; 2];
        for degree in 1..=40usize {
            for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
                let p = Polynomial::new(Basis::Chebyshev, vec![1.0f64; degree + 1])
                    .decompose_bsgs_with(strategy, |c| Ok(c.to_vec()))?;
                let trailing = p.baby_steps().len() >= 2 && p.baby_steps().last().map(Vec::len) == Some(1);
                assert_eq!(p.program(true).is_some(), trailing, "degree {degree}");
                assert!(p.program(false).is_some());
                seen[usize::from(trailing)] = true;
            }
        }
        assert_eq!(seen, [true, true]);
        Ok(())
    }

    /// Residue coefficients decompose as the same integers of a float polynomial do, reduced, on both bases.
    #[test]
    fn residue_polynomials_decompose_as_float_ones() {
        let q: u64 = (1 << 31) - 1;
        let ring = ZqRing(SmallModulus(q));
        let residue = |x: i64| x.rem_euclid(q as i64) as u64;
        for basis in [Basis::Monomial, Basis::Chebyshev] {
            for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
                for parity in [Parity::Even, Parity::Odd, Parity::Full] {
                    for degree in 1..80i64 {
                        let residues: Vec<u64> = (0..=degree).map(|i| residue(3 * i - 7)).collect();
                        let floats: Vec<f64> = (0..=degree).map(|i| (3 * i - 7) as f64).collect();
                        let have = BSGSPolynomial::decompose_with(basis, &residues, parity, strategy, &ring, |s| Ok(s.to_vec()))
                            .unwrap();
                        let want = Polynomial::new_with_parity(basis, floats, parity)
                            .decompose_bsgs_with(strategy, |s| Ok(s.iter().map(|&x| residue(x as i64)).collect()))
                            .unwrap();
                        assert_eq!((have.degree(), have.base()), (want.degree(), want.base()));
                        assert_eq!(have.interval(), want.interval());
                        assert_eq!(
                            have.baby_steps(),
                            want.baby_steps(),
                            "degree={degree} {basis:?} {parity:?} {strategy:?}"
                        );
                    }
                }
            }
        }
        let constant = [1u64];
        assert!(
            BSGSPolynomial::decompose_with(
                Basis::Monomial,
                &constant,
                Parity::Full,
                SplitStrategy::MinDepth,
                &ring,
                |s| { Ok(s.to_vec()) }
            )
            .is_err()
        );
    }

    /// The entries generated for the BSGS targets under `split_degree` are those a replay of the splits reaches.
    #[test]
    fn bsgs_power_count_counts_the_replayed_schedule() {
        fn add(powers: &mut std::collections::BTreeSet<usize>, n: usize, basis: Basis) {
            if n < 2 || !powers.insert(n) {
                return;
            }
            let (a, b) = split_degree(n);
            add(powers, a, basis);
            add(powers, b, basis);
            if basis == Basis::Chebyshev {
                add(powers, a.abs_diff(b), basis);
            }
        }
        for degree in 1..2048 {
            for log_split in 1..9 {
                for parity in [Parity::Even, Parity::Odd, Parity::Full] {
                    for basis in [Basis::Monomial, Basis::Chebyshev] {
                        let mut powers = std::collections::BTreeSet::new();
                        for n in bsgs_power_targets(degree, log_split, parity) {
                            add(&mut powers, n, basis);
                        }
                        assert_eq!(
                            bsgs_power_count(degree, log_split, parity, split_degree, basis),
                            powers.len(),
                            "degree {degree}, log_split {log_split}, {parity:?}, {basis:?}"
                        );
                    }
                }
            }
        }
    }

    /// Integer powers: the entry `n` of the monomial basis is `x^n`, of the Chebyshev basis
    /// `T_n(x)`, and each product is counted.
    struct IntegerPowers;

    impl PowerBasisProducts<i128, usize> for IntegerPowers {
        fn split(&self, n: usize) -> (usize, usize) {
            split_degree(n)
        }

        fn product(&self, basis: &PowerBasis<i128>, a: usize, b: usize, products: usize) -> Result<(i128, usize)> {
            let (x, y) = (*basis.get_stored(a).unwrap(), *basis.get_stored(b).unwrap());
            let value = match basis.basis() {
                Basis::Monomial => x * y,
                Basis::Chebyshev if a == b => 2 * x * y - 1,
                Basis::Chebyshev => 2 * x * y - *basis.get_stored(a.abs_diff(b)).unwrap(),
            };
            Ok((value, products + 1))
        }
    }

    fn chebyshev(n: usize, x: i128) -> i128 {
        let (mut prev, mut cur) = (1i128, x);
        for _ in 1..n {
            (prev, cur) = (cur, 2 * x * cur - prev);
        }
        if n == 0 { 1 } else { cur }
    }

    /// The generator stores each entry once, with the value its basis defines, and
    /// [`power_basis_gen_count`] replays the number of products it takes.
    #[test]
    fn gen_power_stores_each_entry_once() {
        let x: i128 = 3;
        for basis in [Basis::Monomial, Basis::Chebyshev] {
            for n in 2..40usize {
                let mut powers = PowerBasis::new(basis, x);
                let products = IntegerPowers.gen_power(&mut powers, n, 0).unwrap();
                let expected = match basis {
                    Basis::Monomial => x.pow(n as u32),
                    Basis::Chebyshev => chebyshev(n, x),
                };
                assert_eq!(*powers.get_stored(n).unwrap(), expected, "{basis:?}, entry {n}");
                assert_eq!(products, powers.values.len() - 1, "{basis:?}, entry {n}");
                assert_eq!(
                    power_basis_gen_count([n], split_degree, basis),
                    Some(products),
                    "{basis:?}, entry {n}"
                );
                // A second request computes nothing.
                assert_eq!(IntegerPowers.gen_power(&mut powers, n, products).unwrap(), products);
            }
        }
        // An entry below 2 that is not stored is refused.
        let mut powers = PowerBasis::new(Basis::Monomial, x);
        powers.take_power(1);
        assert!(IntegerPowers.gen_power(&mut powers, 2, 0).is_err());
        // An entry past the tracked range is not counted.
        let big = POWER_BASIS_TRACKED_ENTRIES + 1;
        assert_eq!(power_basis_gen_count([big], split_degree, Basis::Monomial), None);
    }

    fn collect_baby_step_degrees(basis: Basis, degree: usize, log_split: usize, split_leading: bool) -> Vec<usize> {
        let coeffs = vec![0.0f64; degree + 1];
        let mut degrees = Vec::new();
        decompose_bsgs_coeffs(basis, &coeffs, &PlainRing, log_split, degree, true, split_leading, &mut |s| {
            degrees.push(s.len() - 1);
            Ok(())
        })
        .unwrap();
        degrees
    }

    /// The closed-form [`bsgs_consumed_bits`] must equal the structure-exact
    /// schedule replay [`bsgs_consumed_bits_replay`] for every degree, both
    /// strategies, both bases, and a spread of `(Δ_in, Δ_coeff)` orderings
    /// (including `Δ_in < Δ_coeff`, equal, and zeros).
    #[test]
    fn consumed_bits_closed_form_matches_reference_full_parity() {
        let deltas = [(6, 3), (3, 6), (1, 1), (10, 1), (1, 10), (5, 5), (7, 2), (0, 5), (5, 0)];
        for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
            for basis in [Basis::Monomial, Basis::Chebyshev] {
                for degree in 2..=511usize {
                    for &(din, dco) in &deltas {
                        let got = bsgs_consumed_bits(degree, strategy, Parity::Full, basis, din, dco);
                        let want = bsgs_consumed_bits_replay(degree, strategy, Parity::Full, basis, din, din, dco);
                        assert_eq!(got, want, "degree {degree} {strategy:?} {basis:?} din={din} dco={dco}");
                    }
                }
            }
        }
    }

    /// Same, restricted to odd-degree odd-parity polynomials (the eval_mod
    /// sine/arcsine families) to confirm the closed form is parity-independent.
    #[test]
    fn consumed_bits_closed_form_matches_reference_odd_parity() {
        let deltas = [(6, 3), (3, 6), (1, 1), (10, 1), (1, 10)];
        for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
            for basis in [Basis::Monomial, Basis::Chebyshev] {
                for degree in (3..=511usize).step_by(2) {
                    for &(din, dco) in &deltas {
                        let got = bsgs_consumed_bits(degree, strategy, Parity::Odd, basis, din, dco);
                        let want = bsgs_consumed_bits_replay(degree, strategy, Parity::Odd, basis, din, din, dco);
                        assert_eq!(got, want, "degree {degree} {strategy:?} {basis:?} din={din} dco={dco}");
                    }
                }
            }
        }
    }

    /// With power-basis build steps one bit cheaper than the giant-step products, the replay of a degree-15 Chebyshev
    /// polynomial at `(Δ_power, Δ_in, Δ_coeff) = (27, 28, 26)` keeps one bit on its heaviest chain, 111 bits against 112,
    /// and 136 against 138 under `MinMult`: the base of the replicated presets' EvalMod at `2^28`.
    #[test]
    fn consumed_bits_with_cheaper_power_steps() {
        let bits =
            |strategy, power| bsgs_consumed_bits_with_power_steps(15, strategy, Parity::Full, Basis::Chebyshev, power, 28, 26);
        assert_eq!(
            (bits(SplitStrategy::MinDepth, 28), bits(SplitStrategy::MinDepth, 27)),
            (112, 111)
        );
        assert_eq!(
            (bits(SplitStrategy::MinMult, 28), bits(SplitStrategy::MinMult, 27)),
            (138, 136)
        );
    }

    #[test]
    fn change_of_basis_maps_interval_endpoints() {
        // Monomial: identity regardless of interval.
        assert_eq!(change_of_basis(Basis::Monomial, -3.0_f64, 7.0), (1.0, 0.0));

        // Chebyshev: y = u·x + w must send a → −1 and b → +1.
        for &(a, b) in &[(-1.0_f64, 1.0), (0.0, 2.0), (-8.0, 8.0), (3.0, 11.0)] {
            let (u, w) = change_of_basis(Basis::Chebyshev, a, b);
            assert!((u * a + w + 1.0).abs() < 1e-12, "a→-1 failed for [{a},{b}]");
            assert!((u * b + w - 1.0).abs() < 1e-12, "b→+1 failed for [{a},{b}]");
        }

        // Canonical Chebyshev domain is the identity.
        assert_eq!(change_of_basis(Basis::Chebyshev, -1.0_f64, 1.0), (1.0, 0.0));

        // The interval propagates Polynomial → BSGSPolynomial, and both expose the
        // same change of basis.
        let poly = Polynomial::chebyshev_interpolate(8, 0.0_f64, 4.0, |x| x).unwrap();
        assert_eq!(poly.interval(), (0.0, 4.0));
        let (u, w) = poly.change_of_basis();
        assert_eq!((u, w), change_of_basis(Basis::Chebyshev, 0.0, 4.0));
        let bsgs = poly
            .decompose_bsgs_with(SplitStrategy::MinDepth, |c| Ok::<_, anyhow::Error>(c.to_vec()))
            .unwrap();
        assert_eq!(bsgs.interval(), (0.0, 4.0));
        assert_eq!(bsgs.change_of_basis(), (u, w));
    }

    #[test]
    fn decompose_refuses_an_encoder_of_another_count() {
        let poly = Polynomial::new(Basis::Monomial, vec![1.0_f64, 0.5, 0.25, 0.125]);
        for (label, drop) in [("one fewer", 1usize), ("none", usize::MAX)] {
            let Err(err) = poly.decompose_bsgs_with(SplitStrategy::MinDepth, |c| {
                Ok::<_, anyhow::Error>(c[..c.len().saturating_sub(drop)].to_vec())
            }) else {
                panic!("{label}: an encoder of another count was accepted");
            };
            assert_eq!(
                err.to_string(),
                "the encoder returned another count than its baby step's coefficients",
                "{label}"
            );
        }
    }

    #[test]
    fn even_chebyshev_t2_fold_matches_source() {
        let poly = Polynomial::new_with_parity(
            Basis::Chebyshev,
            vec![1.0_f64, 0.0, -0.5, 0.0, 0.25, 0.0, 0.125],
            Parity::Even,
        );
        let (folded, transform) = poly.fold_parity().unwrap();

        assert_eq!(transform, PolynomialInputTransform::ChebyshevT2);
        assert_eq!(folded.coeffs, vec![1.0, -0.5, 0.25, 0.125]);
        for i in 0..=64 {
            let x = -1.0 + 2.0 * i as f64 / 64.0;
            assert!((poly.evaluate(x) - folded.evaluate(2.0 * x * x - 1.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn odd_chebyshev_t2_fold_matches_source() {
        let poly = Polynomial::new_with_parity(
            Basis::Chebyshev,
            vec![0.0_f64, 1.0, 0.0, -0.5, 0.0, 0.25, 0.0, -0.125],
            Parity::Odd,
        );
        let (folded, transform) = poly.fold_parity().unwrap();

        assert_eq!(transform, PolynomialInputTransform::ChebyshevT2TimesInput);
        for i in 0..=64 {
            let x = -1.0 + 2.0 * i as f64 / 64.0;
            assert!((poly.evaluate(x) - x * folded.evaluate(2.0 * x * x - 1.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn parity_fold_bsgs_preserves_source_interval_and_accounts_for_transform() {
        let even = Polynomial::new_with_parity(Basis::Chebyshev, vec![1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0], Parity::Even)
            .with_interval(-3.0, 5.0);
        let even_bsgs = even
            .decompose_bsgs_folded_with(SplitStrategy::MinDepth, |c| Ok::<_, anyhow::Error>(c.to_vec()))
            .unwrap();
        assert_eq!(even_bsgs.input_transform(), PolynomialInputTransform::ChebyshevT2);
        assert_eq!(even_bsgs.degree(), 3);
        assert_eq!(even_bsgs.parity(), Parity::Full);
        assert_eq!(even_bsgs.interval(), (-3.0, 5.0));
        assert_eq!(even_bsgs.eval_depth(), bsgs_eval_depth(3, SplitStrategy::MinDepth) + 1);

        let odd = Polynomial::new_with_parity(
            Basis::Chebyshev,
            vec![0.0_f64, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0],
            Parity::Odd,
        );
        let odd_bsgs = odd
            .decompose_bsgs_folded_with(SplitStrategy::MinDepth, |c| Ok::<_, anyhow::Error>(c.to_vec()))
            .unwrap();
        assert_eq!(odd_bsgs.input_transform(), PolynomialInputTransform::ChebyshevT2TimesInput);
        assert_eq!(odd_bsgs.degree(), 3);
        assert_eq!(odd_bsgs.eval_depth(), bsgs_eval_depth(3, SplitStrategy::MinDepth) + 2);
        assert_eq!(
            odd_bsgs.consumed_bits(5, 3),
            bsgs_consumed_bits(3, SplitStrategy::MinDepth, Parity::Full, Basis::Chebyshev, 5, 3) + 10
        );
    }

    #[test]
    fn monomial_parity_folds_match_source() {
        let even = Polynomial::new_with_parity(Basis::Monomial, vec![1.0_f64, 0.0, -0.5, 0.0, 0.25, 0.0, 0.125], Parity::Even);
        let odd = Polynomial::new_with_parity(
            Basis::Monomial,
            vec![0.0_f64, 1.0, 0.0, -0.5, 0.0, 0.25, 0.0, -0.125],
            Parity::Odd,
        );
        let (even_folded, even_transform) = even.fold_parity().unwrap();
        let (odd_folded, odd_transform) = odd.fold_parity().unwrap();

        assert_eq!(even_transform, PolynomialInputTransform::Square);
        assert_eq!(odd_transform, PolynomialInputTransform::SquareTimesInput);
        for i in 0..=64 {
            let x = -1.0 + 2.0 * i as f64 / 64.0;
            assert!((even.evaluate(x) - even_folded.evaluate(x * x)).abs() < 1e-12);
            assert!((odd.evaluate(x) - x * odd_folded.evaluate(x * x)).abs() < 1e-12);
        }
    }

    #[test]
    fn power_basis_can_transfer_ownership_of_a_power() {
        let mut powers = PowerBasis::new(Basis::Monomial, 1_u32);
        powers.set_power(2, 4);
        assert_eq!(powers.take_power(2), Some(4));
        assert!(!powers.contains_power(2));
    }

    #[test]
    fn min_mult_chebyshev_degree31_uniform_baby_steps() {
        let log_split = min_mult_split(31, Parity::Full, Basis::Chebyshev);
        assert_eq!(log_split, 3);
        assert_eq!(
            collect_baby_step_degrees(Basis::Chebyshev, 31, log_split, false),
            vec![7, 7, 7, 7]
        );
    }

    #[test]
    fn min_depth_chebyshev_degree31_splits_leading_baby_step() {
        let log_split = min_depth_split(bit_len(31));
        assert_eq!(log_split, 3);
        assert_eq!(
            collect_baby_step_degrees(Basis::Chebyshev, 31, log_split, true),
            vec![7, 7, 7, 3, 1, 1]
        );
    }

    #[test]
    fn bsgs_eval_depth_matches_closed_form() {
        assert_eq!(bsgs_eval_depth(0, SplitStrategy::MinDepth), 0);
        assert_eq!(bsgs_eval_depth(0, SplitStrategy::MinMult), 0);
        // MinDepth reaches `k = bit_len(d) = ceil(log2(d + 1))`. MinMult costs one
        // extra level on the upper part of each `[2^(k-1), 2^k)` band, where
        // `2^k - d <= 2^((k-1)/2) - 1`.
        for d in 1..1024 {
            let k = bit_len(d);
            let min_mult = if (1usize << k) - d < (1usize << ((k - 1) / 2)) {
                k + 1
            } else {
                k
            };
            assert_eq!(bsgs_eval_depth(d, SplitStrategy::MinDepth), k, "MinDepth degree {d}");
            assert_eq!(bsgs_eval_depth(d, SplitStrategy::MinMult), min_mult, "MinMult degree {d}");
        }
    }

    #[test]
    fn power_basis_estimate_caps_baby_steps_at_degree() {
        assert_eq!(estimate_power_basis_muls(5, 3, Parity::Full, Basis::Monomial), 4);
        assert_eq!(estimate_power_basis_muls(5, 3, Parity::Even, Basis::Monomial), 2);
    }
}
