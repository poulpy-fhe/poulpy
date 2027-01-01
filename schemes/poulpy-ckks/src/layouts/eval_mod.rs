//! EvalMod parameterization: the periodic-function approximation of the CKKS
//! bootstrapping `x mod 1` step, and its backend-native encoding.
//!
//! Bootstrapping's modulus-raising (ModUp) step leaves a ciphertext holding
//! `I(X)·q + Δ·m`, where `m ∈ [-1, 1]` is the payload at encoding scale `Δ`, `q`
//! (a power of two) is the raised-from modulus, and `I` is the unwanted integer
//! multiple of `q` that ModUp introduces; their separation is the *message ratio*
//! `q/Δ = 2^log_message_ratio`.
//! In CKKS-meta terms `Δ = 2^log_delta` and `q = 2^(log_delta + log_budget)`, so
//! the ratio is `2^log_budget`. Normalized by `q` the value is `I + m·Δ/q`, so
//! removing `I` is exactly `x mod 1`. No low-degree polynomial computes `mod`, so
//! the circuit approximates it with a **periodic function** `f` whose period
//! matches `q`: periodicity collapses every `I·q`, so `f(I·q + Δ·m)` depends on
//! `m` alone. Since `f` is only locally linear in `m`, it is optionally
//! post-composed with its **inverse** `f⁻¹` to recover a value linear in `m`
//! across the whole interval — e.g. for the trigonometric family
//! `f⁻¹(f(x)) = (1/2π)·arcsin(sin(2π·x))`. The implemented `f` are trigonometric
//! (`sin`, `cos`, or the complex exponential `exp(2πi·)`, each scaled by `1/(2π)`
//! times the optional `scaling`), with `f⁻¹` the arcsine; other periodic families
//! or direct approximations may be added at a later time.
//!
//! The pipeline has up to three stages, all described by [`EvalMod`]:
//!
//! 1. **Base polynomial.** A polynomial approximation of `f` over the *reduced*
//!    range `[-K/2^r, K/2^r]`, evaluated homomorphically by baby-step/giant-step, or by a fixed program of products
//!    for [`EvalModType::CompactCos`] ([`EvalMod::f_mod_base`]). `K = f_mod_interval`,
//!    `r = f_mod_log_interval_reduction`.
//! 2. **Range extension.** `r` applications of a doubling identity specific to `f`
//!    (for the trigonometric families `cos 2θ = 2cos²θ − 1` and `exp 2θ = (exp θ)²`)
//!    extend the reduced range back to the full `[-K, K]`. This trades
//!    multiplicative depth for a lower-degree — hence cheaper — base polynomial.
//! 3. **Inverse.** An optional post-composition with `f⁻¹`
//!    ([`EvalMod::f_mod_inv_poly`]; the arcsine for the trigonometric
//!    families) that recovers a value linear in `m` rather than only near the
//!    origin.
//!
//! [`EvalModPlan`] is the user-facing recipe; [`EvalMod`]
//! is its compiled, plaintext-encoded form built by
//! [`ckks_eval_mod_compile`]. Polynomial coefficients are generated as scalar
//! slices, then encoded directly by the destination module into its own
//! plaintext storage. The result is evaluated through the
//! [`CKKSEvalModOps`](crate::api::CKKSEvalModOps) trait (see
//! [`crate::reference::eval_mod`] for the evaluation itself).

use crate::{compact_cosine, numerics::CKKSFloat, shaping::conjugate_invariant};
use anyhow::{Context, Result, anyhow, ensure};
use num_traits::FloatConst;
use poulpy_core::layouts::{
    Base2K, FactoredPolynomial, GLWELayout, Rank, bsgs_consumed_bits, bsgs_consumed_bits_with_power_steps, bsgs_eval_depth,
    bsgs_op_counts,
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSError, CKKSModuleInfos, CKKSResult, CoeffsMeta, GLWEPlaintextMeta, Scale,
    SetCKKSInfos, SlotLayout,
    api::{Basis, CKKSEncodingOps, CKKSEncodingScalar, Parity},
    ckks_log_delta, cosine,
    polynomial::{BSGSPolynomial, ComplexPolynomial, Polynomial, SplitStrategy},
};

use super::{
    CKKSPlaintextAlloc, CKKSPlaintextOwned, CKKSScalar, EncodedLut, EvalModCIPrepared,
    masked::{encode_masked_complex_constants, encode_masked_constants, encode_masked_constants_phased},
};

// Fallible scalar conversions: building the host-side polynomials goes through
// the generic float `F`, and a conversion that is not exactly representable in
// the target scalar is reported as an error (with the offending value's role in
// `name`) rather than silently truncated.

fn scalar_from_f64<F: CKKSScalar>(name: &'static str, v: f64) -> Result<F> {
    F::from_f64(v).ok_or_else(|| anyhow!("{name}: value {v} not representable in target scalar"))
}

/// The constants of the compact cosine in `F`.
fn compact_table<F: CKKSScalar>() -> Result<Vec<F>> {
    compact_cosine::constants()
        .into_iter()
        .map(|c| scalar_from_f64("compact cosine constant", c))
        .collect()
}

fn scalar_from_u64<F: CKKSScalar>(name: &'static str, v: u64) -> Result<F> {
    F::from_u64(v).ok_or_else(|| anyhow!("{name}: value {v} not representable in target scalar"))
}

fn scalar_from_usize<F: CKKSScalar>(name: &'static str, v: usize) -> Result<F> {
    F::from_usize(v).ok_or_else(|| anyhow!("{name}: value {v} not representable in target scalar"))
}

fn scalar_from_i64<F: CKKSScalar>(name: &'static str, v: i64) -> Result<F> {
    F::from_i64(v).ok_or_else(|| anyhow!("{name}: value {v} not representable in target scalar"))
}

/// Which periodic-function approximation of `x mod 1` the circuit evaluates, and
/// in what form the result is produced.
///
/// The variants below are the trigonometric families; each realizes its function
/// scaled by `1/(2π)` (times the optional `scaling`), with that factor folded into
/// the polynomial coefficients and the range-extension constants rather than applied
/// separately, so the recovered value sits at amplitude `scaling/(2π)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalModType {
    /// Discrete cosine approximation following Han & Ki method (*Better Bootstrapping
    /// for Approximate Homomorphic Encryption*). Targets `1/(2π)·cos(2π·(x − 1/4)/2^r)`
    /// but fits the polynomial only at the finitely many points `x` can actually
    /// take (it is `≈ I(X)·q + Δ·m(X)`, near multiples of `q`) instead of
    /// over the whole continuous interval. This is more efficient than
    /// [`CosCheby`](Self::CosCheby) for **small `K`**; the continuous fit overtakes
    /// it as `K` grows due to the requirement `f_mod_degree ≥ 2·(K − 1)`.
    /// Can be paired with `f_mod_log_interval_reduction`.
    CosHK,
    /// [`CosHK`](Self::CosHK) fitted in the centred variable
    /// `(x - 1/4)/K`, making the base polynomial even and foldable through `T₂`.
    CosHKEven,
    /// A fixed even base of degree 32 for `K = 16`, three range-extension steps and a 13-bit message ratio, evaluated
    /// with six ciphertext products rather than a baby-step giant-step schedule. The transform feeding EvalMod scales
    /// by a gain of about `0.94` on top of `1/K`, which makes the base monic. It takes the full layout, coefficients at
    /// scale `2^44` with 8 bits of budget, and no inverse, scaling or packing. That gain excludes EvalRound+ and LUTs,
    /// which read the input at `1/K`.
    CompactCos,
    /// Continuous Chebyshev approximation of `1/(2π)·sin(2π·x)` over `[−K, K]`.
    /// Implemented as the equivalent shifted cosine
    /// `cos(2π·(x − 1/4))`, which keeps the same target while using the full
    /// Chebyshev path.
    /// Cannot be paired with `f_mod_log_interval_reduction` (must be set to 0).
    SinCheby,
    /// Direct Chebyshev approximation of `1/(2π)·cos(2π·x)` over the reduced range
    /// — the same target as [`CosHK`](Self::CosHK), but fit continuously rather
    /// than at discrete points, which is more efficient for **large `K`**. `cos` is
    /// even, so a `−1/4`-period phase shift is baked into the interpolated function
    /// to make it odd around the message (this makes the polynomial non-even, hence
    /// `Parity::Full`). Can be paired with `f_mod_log_interval_reduction`.
    CosCheby,
    /// Complex exponential `1/(2π)·exp(2πi·x) = 1/(2π)·(cos(2π·x) + i·sin(2π·x))`,
    /// a variant built as a genuine complex polynomial. Produces both real
    /// and imaginary slot components.
    ///
    /// Unlike the real variants it is generated directly — no parity forcing, phase
    /// offset, or per-step constants, since complex squaring is self-contained:
    ///
    /// 1. **Per-step scaling** `s = (scaling/(2π))^(1/2^r)` (`r = f_mod_log_interval_reduction`):
    ///    the `2^r`-th root of the target amplitude, so the `r` squarings compound
    ///    it back to exactly `scaling/(2π)` (`s^(2^r) = scaling/(2π)`).
    /// 2. **Reduced half-range** `k_eff = K/2^r` (`K = f_mod_interval`).
    /// 3. Two real degree-`f_mod_degree` **Chebyshev interpolants** over
    ///    `[−k_eff, k_eff]`: `re(x) ≈ s·cos(2π·x)` and `im(x) ≈ s·sin(2π·x)` — the
    ///    real and imaginary parts of `s·exp(2πi·x)`.
    /// 4. Packed into a [`ComplexPolynomial`] (Chebyshev basis) and BSGS-encoded, each coefficient `re + i·im` on
    ///    one constant plaintext.
    ///
    /// At evaluation the base polynomial yields `s·exp(2πi·t)` for `|t| ≤ k_eff`,
    /// and the `r` complex squarings (`exp(iθ)² = exp(2iθ)`) extend it to the
    /// full-range `(scaling/(2π))·exp(2πi·x)`.
    ExpCmplx,
}

/// User-facing recipe for an `x mod 1` evaluation. Compiled into the encoded
/// [`EvalMod`] by [`ckks_eval_mod_compile`].
///
/// # Evaluation
///
/// The parameters act in this order, with `K = f_mod_interval` and `r = f_mod_log_interval_reduction`:
///
/// 1. **Input.** The transform feeding EvalMod carries [`Self::input_scaling`], `1/K` times the gain of
///    [`EvalModType::CompactCos`] for that type. The input is relabelled at `f_mod_log_delta`, keeping its budget, and
///    every product runs at that scale.
/// 2. **Base polynomial.** `eval_mod_type` picks `f` and how it is fitted over `[-K/2^r, K/2^r]`, at degree
///    `f_mod_degree` with coefficients at `coeffs_meta`, and `split_strategy` trades depth against rotations.
/// 3. **Range extension.** `r` squarings, each consuming `f_mod_log_delta` bits, extend the range back to `[-K, K]`: a
///    larger `r` allows a lower `f_mod_degree` for more depth. On a replicated layout, every type but
///    [`EvalModType::ExpCmplx`] counts the doubling of each double angle and Chebyshev product in its rescale, which
///    then consumes one bit less.
/// 4. **Inverse.** `f_mod_inv_degree` composes `f⁻¹`, which makes the result linear in `m` across the interval.
/// 5. **Output.** `scaling` sets the amplitude, `scaling/(2π)`, and the result is relabelled at the input's scale,
///    which keeps its budget and lowers `k` by the difference.
///
/// [`Self::consumed_bits`] sums those stages. `log_msg_ratio` places `Δ·m` under `I(X)·q`, so on a C2S-first raise
/// `f_mod_log_delta` is at least the lifted input's scale plus `log_msg_ratio`.
///
/// The choice of `eval_mod_type` restricts the rest: the discrete fits take `f_mod_degree >= 2·(K - 1)`,
/// [`EvalModType::SinCheby`] takes no range extension, [`EvalModType::ExpCmplx`] no inverse, and
/// [`EvalModType::CompactCos`] fixes all but `f_mod_log_delta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalModPlan {
    /// Which periodic-function approximation and output form to use.
    pub eval_mod_type: EvalModType,
    /// `log2` of the *message ratio* `q/Δ`: the cleartext is `I(X)·q + Δ·m` with
    /// `m ∈ [-1, 1]`. In CKKS-meta terms the encoding scale is `Δ = 2^log_delta` and
    /// the integer part wraps at the plaintext modulus `q = 2^k =
    /// 2^(log_delta + log_budget)`, so the ratio is `q/Δ = 2^log_budget` — i.e.
    /// `log_message_ratio` is the `log_budget` of the value being reduced, the bit
    /// gap between the payload and the integer part. Ignored by
    /// [`EvalModType::ExpCmplx`].
    pub log_msg_ratio: usize,
    /// Degree of the base polynomial approximation.
    pub f_mod_degree: usize,
    /// `K`, the number of message intervals the reduction spans: the approximation
    /// must remain valid for integer parts `|I| ≲ K`.
    pub f_mod_interval: usize,
    /// `r`, the number of range-extension steps. The base polynomial is built on
    /// the `2^r`-times-smaller range `[-K/2^r, K/2^r]`, and `r` range-extension
    /// steps extend it back to `[-K, K]`.
    pub f_mod_log_interval_reduction: usize,
    /// Degree of the optional inverse `f⁻¹` post-composition (the arcsine for the
    /// trigonometric families; `None` disables it). Must be odd. The base `f` is
    /// only linear in `m` near the origin; composing with `f⁻¹` recovers a value
    /// linear in `m` across the whole interval.
    pub f_mod_inv_degree: Option<usize>,
    /// Optional output amplitude scaling: the recovered value is scaled by
    /// `scaling / (2π)`. `None` uses the default `1.0`.
    pub scaling: Option<f64>,
    /// Baby-step/giant-step split strategy used to encode the polynomials (depth
    /// vs. number-of-rotations trade-off).
    pub split_strategy: SplitStrategy,
    /// CKKS metadata of the coefficients. Its slot layout is the one of the ciphertexts EvalMod runs on, the layout of
    /// the plaintext `c·π_S` of each constant.
    pub coeffs_meta: CoeffsMeta,
    /// Logscale used during EvalMod
    pub f_mod_log_delta: usize,
    /// Evaluates two batches of a replicated layout at once, the halves of its values: the second carries the phase
    /// `φ = e^(iπ/2^(r+1))` on the polynomial's constants and `φ^(2^(i+1))` on the constant of range-extension step `i`,
    /// so that it comes out times `φ^(2^r) = i`, and the input offset carries none. It takes a cosine EvalMod without
    /// inverse on a replicated layout of at least two values, on the standard ring.
    pub packed: bool,
}

impl EvalModPlan {
    /// Builds the unit-circle exponential used by functional bootstrapping.
    pub fn complex_exponential(
        f_mod_degree: usize,
        f_mod_interval: usize,
        f_mod_log_interval_reduction: usize,
        split_strategy: SplitStrategy,
        coeffs_meta: CoeffsMeta,
        f_mod_log_delta: usize,
    ) -> Self {
        Self {
            eval_mod_type: EvalModType::ExpCmplx,
            log_msg_ratio: 0,
            f_mod_degree,
            f_mod_interval,
            f_mod_log_interval_reduction,
            f_mod_inv_degree: None,
            scaling: Some(std::f64::consts::TAU),
            split_strategy,
            coeffs_meta,
            f_mod_log_delta,
            packed: false,
        }
    }

    /// This plan on ciphertexts of `slot_layout`, set on [`Self::coeffs_meta`].
    pub fn with_slot_layout(mut self, slot_layout: SlotLayout) -> Self {
        self.coeffs_meta.meta.slot_layout = slot_layout;
        self
    }

    /// This plan with [`Self::packed`] set to `packed`.
    pub fn with_packed(mut self, packed: bool) -> Self {
        self.packed = packed;
        self
    }

    /// The slot layout of the ciphertexts EvalMod runs on.
    pub(crate) fn slot_layout(&self) -> SlotLayout {
        self.coeffs_meta.meta.slot_layout
    }

    /// Whether the range extension squares, `res ← res²`, as the complex exponential does, rather than doubling the
    /// angle of a cosine with one constant per step, `res ← 2·res² − c`.
    pub(crate) fn squares_to_extend(&self) -> bool {
        self.eval_mod_type == EvalModType::ExpCmplx
    }

    /// The rotation that brings the second batch of a packed EvalMod onto the first, `None` unpacked.
    pub(crate) fn batch_rotation(&self) -> Option<i64> {
        match self.slot_layout() {
            SlotLayout::Replicated(layout) if self.packed => Some(1 << (layout.log_k() + layout.log_r() - 1)),
            _ => None,
        }
    }

    /// Bits `Δ·m` must be lifted by, at the input modulus `2^k`, for a ciphertext of scale `log_delta` to carry exactly
    /// this plan's message ratio. `InvalidOperand` for `op` when the input cannot reach that ratio.
    pub(crate) fn input_scale_up(&self, op: &'static str, k: usize, log_delta: usize) -> CKKSResult<usize> {
        k.checked_sub(log_delta)
            .and_then(|bits| bits.checked_sub(self.log_msg_ratio))
            .ok_or_else(|| {
                CKKSCompositionError::InvalidOperand {
                    op,
                    reason: "the input holds fewer bits than its scale plus the plan's message ratio".into(),
                }
                .into()
            })
    }

    /// Bits the raised ciphertext must be lifted by, on top of a ModUp from a modulus of scale `log_delta`, to reach
    /// this plan's own scale. `InvalidOperand` for `op` when the plan's scale sits below the modulus it would have to
    /// lift from.
    pub(crate) fn raised_scale_up(&self, op: &'static str, log_delta: usize) -> CKKSResult<usize> {
        self.f_mod_log_delta
            .checked_sub(log_delta)
            .and_then(|bits| bits.checked_sub(self.log_msg_ratio))
            .ok_or_else(|| {
                CKKSCompositionError::InvalidOperand {
                    op,
                    reason: "the plan's EvalMod scale is below the input scale plus the plan's message ratio".into(),
                }
                .into()
            })
    }

    /// Multiplicative levels the eval_mod pipeline consumes: BSGS depth of the
    /// base `f` polynomial + `f_mod_log_interval_reduction` range-extension steps
    /// + BSGS depth of the optional inverse `f⁻¹` post-composition.
    ///
    /// Computed analytically from the plan via
    /// [`poulpy_core::layouts::bsgs_eval_depth`] (which accounts
    /// for the [`SplitStrategy`], so this is exact for `MinMult` as well as
    /// `MinDepth`); it matches the depth of the compiled [`EvalMod::eval_depth`].
    pub fn eval_depth(&self) -> usize {
        if let Some((_, depth)) = self.compact_cost() {
            return depth + self.f_mod_log_interval_reduction;
        }
        let (degree, fold) = self.encoded_base_degree();
        let base = usize::from(fold) + bsgs_eval_depth(degree, self.split_strategy);
        let inv = self.f_mod_inv_degree.map_or(0, |d| bsgs_eval_depth(d, self.split_strategy));
        base + self.f_mod_log_interval_reduction + inv
    }

    /// Scaling of the transform feeding this EvalMod plan.
    pub fn input_scaling(&self) -> Result<f64> {
        ensure!(self.f_mod_interval > 0, "EvalModPlan: f_mod_interval must be > 0");
        let gain = if self.eval_mod_type == EvalModType::CompactCos {
            compact_cosine::GAIN
        } else {
            1.0
        };
        let scaling = gain / self.f_mod_interval as f64;
        ensure!(
            scaling.is_finite() && scaling > 0.0,
            "EvalModPlan: input scaling must be finite and > 0"
        );
        Ok(scaling)
    }

    /// Why a LUT cannot take its input from the transform feeding this EvalMod, `None` when it can: a LUT reads it at
    /// `1/K`, without the gain of [`EvalModType::CompactCos`].
    pub(crate) fn lut_refusal(&self) -> Option<&'static str> {
        (self.eval_mod_type == EvalModType::CompactCos)
            .then_some("a LUT reads its input scaled by 1/K, and a CompactCos EvalMod scales it by another factor")
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.coeffs_meta.ensure_width("ckks_eval_mod_compile")?;
        ensure!(self.f_mod_degree > 0, "f_mod_degree must be > 0");
        ensure!(self.f_mod_interval > 0, "f_mod_interval must be > 0");
        ensure!(self.log_msg_ratio < 64, "log_msg_ratio must be < 64");
        ensure!(
            self.f_mod_log_interval_reduction < 31,
            "f_mod_log_interval_reduction must be < 31"
        );
        if let Some(scaling) = self.scaling {
            ensure!(scaling.is_finite(), "scaling must be finite");
        }
        if let Some(degree) = self.f_mod_inv_degree {
            ensure!(!degree.is_multiple_of(2), "f_mod_inv_degree must be odd");
        }
        match self.eval_mod_type {
            EvalModType::CosHK | EvalModType::CosHKEven => {
                let minimum_degree = self
                    .f_mod_interval
                    .saturating_sub(1)
                    .checked_mul(2)
                    .ok_or_else(|| anyhow!("CosHK minimum degree overflow"))?;
                ensure!(self.f_mod_degree >= minimum_degree, "CosHK requires f_mod_degree >= 2*(K-1)");
            }
            EvalModType::SinCheby => ensure!(
                self.f_mod_log_interval_reduction == 0,
                "SinCheby requires f_mod_log_interval_reduction = 0"
            ),
            EvalModType::ExpCmplx => ensure!(self.f_mod_inv_degree.is_none(), "ExpCmplx does not compose an inverse"),
            EvalModType::CosCheby => {}
            EvalModType::CompactCos => ensure!(
                self.f_mod_interval == 16
                    && self.f_mod_degree == 32
                    && self.f_mod_log_interval_reduction == 3
                    && self.log_msg_ratio == 13
                    && self.f_mod_inv_degree.is_none()
                    && self.scaling.is_none()
                    && self.coeffs_meta.log_delta() == compact_cosine::COEFF_LOG_DELTA
                    && self.coeffs_meta.log_budget() == compact_cosine::COEFF_LOG_BUDGET
                    && self.slot_layout() == SlotLayout::Full,
                "CompactCos takes K = 16, degree 32, three range-extension steps, a 13-bit message ratio, coefficients \
                 at scale 2^44 with 8 bits of budget and the full layout, without inverse or scaling"
            ),
        }
        ensure!(
            self.eval_mod_type != EvalModType::CosHKEven || self.even_base_fits_plan(),
            "CosHKEven cannot beat CosHK's BSGS cost at this plan: adjust f_mod_degree, or use CosHK"
        );
        if !self.packed {
            return Ok(());
        }
        let cosine = self.f_mod_inv_degree.is_none() && matches!(self.eval_mod_type, EvalModType::CosHK | EvalModType::CosHKEven);
        let reason = match self.slot_layout() {
            SlotLayout::Full => "a packed EvalMod takes a replicated layout",
            SlotLayout::Replicated(layout) if layout.log_k() == 0 => "a packed EvalMod needs two batches",
            _ if !cosine => "a packed EvalMod needs a cosine EvalMod without inverse",
            _ => return Ok(()),
        };
        Err(CKKSCompositionError::InvalidPlan {
            plan: "EvalModPlan",
            reason: reason.into(),
        }
        .into())
    }

    /// Layout and label EvalMod works at on an input like `ct`: its budget, at the plan's scale.
    pub(crate) fn work_layout<C: CKKSCtBounds>(&self, ct: &C) -> (GLWELayout, GLWEPlaintextMeta) {
        let layout = GLWELayout {
            n: ct.n(),
            base2k: ct.base2k(),
            k: (ct.log_budget() + self.f_mod_log_delta).into(),
            rank: Rank(1),
        };
        let meta = GLWEPlaintextMeta {
            scale: Scale::Log(self.f_mod_log_delta),
            slots: ct.slots(),
            log_sparsity: ct.log_sparsity(),
            slot_layout: ct.slot_layout(),
        };
        (layout, meta)
    }

    /// Layout of a carved input holding `ct` and the width EvalMod works at, so that EvalMod copies nothing.
    pub(crate) fn input_layout<C: CKKSCtBounds>(&self, ct: &C) -> GLWELayout {
        let (work, _) = self.work_layout(ct);
        GLWELayout {
            k: work.k.max(ct.k()),
            ..work
        }
    }

    /// Widest ciphertext this EvalMod relinearizes, in bits, on an input of `log_budget` bits of budget: it relabels
    /// its input at its own scale and keeps that budget.
    pub(crate) fn relinearization_k(&self, log_budget: usize) -> usize {
        log_budget + self.f_mod_log_delta
    }

    /// Whether the Chebyshev products and the double angles count their doubling in their rescale: on a replicated
    /// layout, for every type but [`EvalModType::ExpCmplx`], whose squarings double nothing. Each such product doubles
    /// before its one shaped rounding, which keeps one bit of budget.
    pub(crate) fn counts_doubling(&self) -> bool {
        matches!(self.slot_layout(), SlotLayout::Replicated(_)) && self.eval_mod_type != EvalModType::ExpCmplx
    }

    /// Bits a Chebyshev product or a double angle consumes: `f_mod_log_delta`, one less when it counts its doubling.
    pub(crate) fn power_step_log_delta(&self) -> usize {
        self.f_mod_log_delta - usize::from(self.counts_doubling())
    }

    /// Width at which EvalMod's widest product, the first one on its input, looks its tensor key up, on an input of
    /// `log_budget` bits of budget: the input's width, or the result's kept its shaping depth under its scale where
    /// wider. A product that counts its doubling lands one bit coarser, with one more bit of budget.
    pub(crate) fn product_key_k(&self, log_budget: usize) -> usize {
        let power = self.power_step_log_delta();
        let lambda = crate::shaping::product_depth(self.slot_layout(), power).unwrap_or(0);
        self.relinearization_k(log_budget)
            .max(log_budget + usize::from(self.counts_doubling()) + lambda)
    }

    /// Widths of the ciphertexts the conversions of the conjugate-invariant ring switch around
    /// this EvalMod, from the `traced` bits of its input: to that ring, and back at what it leaves.
    pub(crate) fn conversion_widths(&self, traced: usize) -> (usize, usize) {
        (traced, traced.saturating_sub(self.consumed_bits()))
    }

    /// `log_budget` bits the eval_mod pipeline consumes on an input ciphertext of
    /// scale `input_log_delta`: the base polynomial evaluation
    /// ([`poulpy_core::layouts::bsgs_consumed_bits`] with the
    /// coefficient scale [`Self::coeffs_meta`]`.meta.log_delta`), plus
    /// `f_mod_log_interval_reduction` range-extension squarings (each a `ct×ct`
    /// consuming `input_log_delta`), plus the optional arcsine inverse. A plan that
    /// counts its doubling, on a replicated layout, builds each Chebyshev power,
    /// its `T₂` fold included, and each double angle one bit cheaper. Computed
    /// analytically; matches the compiled [`EvalMod::consumed_bits`].
    pub fn consumed_bits(&self) -> usize {
        let power = self.power_step_log_delta();
        if let Some((spent, _)) = self.compact_cost() {
            return spent + self.f_mod_log_interval_reduction * power;
        }
        let coeff = ckks_log_delta(&self.coeffs_meta.meta);
        let input_log_delta = self.f_mod_log_delta;
        // The parity of the compiled base polynomial, which a `MinMult` split reads: an unfolded `CosHKEven` keeps
        // its even coefficients only, a folded one and every other family keep all of them.
        let (degree, fold) = self.encoded_base_degree();
        let parity = if self.eval_mod_type == EvalModType::CosHKEven && !fold {
            Parity::Even
        } else {
            Parity::Full
        };
        let base = usize::from(fold) * power
            + bsgs_consumed_bits_with_power_steps(
                degree,
                self.split_strategy,
                parity,
                Basis::Chebyshev,
                power,
                input_log_delta,
                coeff,
            );
        let range_ext = self.f_mod_log_interval_reduction * power;
        let inv = self.f_mod_inv_degree.map_or(0, |d| {
            bsgs_consumed_bits(d, self.split_strategy, Parity::Odd, Basis::Monomial, input_log_delta, coeff)
        });
        base + range_ext + inv
    }

    /// Degree of the base `f` polynomial actually encoded, so its BSGS depth can
    /// be derived without building it. The Han–Ki variants derive it from their
    /// fitted node sets; the others use `f_mod_degree`.
    fn base_degree(&self) -> usize {
        match self.eval_mod_type {
            EvalModType::CosHK | EvalModType::CosHKEven => {
                // Clear preconditions instead of a usize underflow inside the
                // Han–Ki degree table / a shift overflow on the message ratio;
                // `ckks_eval_mod_compile` enforces the same bounds with typed errors.
                assert!(self.f_mod_interval > 0, "EvalModPlan: f_mod_interval must be > 0");
                assert!(self.log_msg_ratio < 64, "EvalModPlan: log_msg_ratio must be < 64");
                let dev = (1u64 << self.log_msg_ratio) as f64;
                let len = if self.eval_mod_type == EvalModType::CosHKEven {
                    cosine::approximate_cos_centered_len(self.f_mod_interval, self.f_mod_degree, dev, self.mirrored_clusters())
                } else {
                    cosine::approximate_cos_len(self.f_mod_interval, self.f_mod_degree, dev)
                };
                len.saturating_sub(1)
            }
            _ => self.f_mod_degree,
        }
    }

    /// Number of outer Han–Ki clusters mirrored by the centred fit.
    pub fn mirrored_clusters(&self) -> usize {
        let dev = (1u64 << self.log_msg_ratio) as f64;
        let full = cosine::approximate_cos_len(self.f_mod_interval, self.f_mod_degree, dev).saturating_sub(1);
        (0..=cosine::MAX_MIRRORED_CLUSTERS)
            .rev()
            .find(|&mirrors| {
                let degree =
                    cosine::approximate_cos_centered_len(self.f_mod_interval, self.f_mod_degree, dev, mirrors).saturating_sub(1);
                self.even_base_fits(degree, full)
            })
            .unwrap_or(0)
    }

    fn even_base_fits(&self, degree: usize, full: usize) -> bool {
        let folded = degree / 2;
        if folded < 2 {
            return false;
        }
        let strategy = self.split_strategy;
        let input = self.f_mod_log_delta;
        let coeff = ckks_log_delta(&self.coeffs_meta.meta);
        bsgs_eval_depth(folded, strategy) < bsgs_eval_depth(full, strategy)
            && bsgs_consumed_bits(folded, strategy, Parity::Full, Basis::Chebyshev, input, coeff) + input
                <= bsgs_consumed_bits(full, strategy, Parity::Full, Basis::Chebyshev, input, coeff)
            && bsgs_op_counts(folded, strategy, Parity::Full, Basis::Chebyshev).0 + 1
                < bsgs_op_counts(full, strategy, Parity::Full, Basis::Chebyshev).0
    }

    /// Whether the centred even base is encoded after an exact `T₂` fold.
    pub fn folds_even_base(&self) -> bool {
        self.eval_mod_type == EvalModType::CosHKEven && self.base_degree() / 2 >= 2
    }

    /// Upper bound on the ciphertext products EvalMod takes: baby-step giant-step
    /// evaluation of a polynomial of degree `d` takes `g - 1` baby powers, at most
    /// `log2(d)` giant powers and at most `d / g` products to combine them, fewer
    /// than `2d` together; the fold of an even base, each range-extension step and
    /// each part of a complex polynomial add theirs.
    pub fn max_ciphertext_products(&self) -> usize {
        if self.eval_mod_type == EvalModType::CompactCos {
            return compact_cosine::PRODUCTS + self.f_mod_log_interval_reduction;
        }
        let (degree, fold) = self.encoded_base_degree();
        let parts = if self.eval_mod_type == EvalModType::ExpCmplx { 2 } else { 1 };
        parts * 2 * degree + usize::from(fold) + self.f_mod_log_interval_reduction + 2 * self.f_mod_inv_degree.unwrap_or(0)
    }

    pub(crate) fn encoded_base_degree(&self) -> (usize, bool) {
        if self.folds_even_base() {
            (self.base_degree() / 2, true)
        } else {
            (self.base_degree(), false)
        }
    }

    fn even_base_fits_plan(&self) -> bool {
        let dev = (1u64 << self.log_msg_ratio) as f64;
        let full = cosine::approximate_cos_len(self.f_mod_interval, self.f_mod_degree, dev).saturating_sub(1);
        self.even_base_fits(self.base_degree(), full)
    }

    /// Bits the base of a [`EvalModType::CompactCos`] plan spends and its depth, `None` for another type.
    fn compact_cost(&self) -> Option<(usize, usize)> {
        (self.eval_mod_type == EvalModType::CompactCos)
            .then(|| compact_cosine::program_cost(self.f_mod_log_delta, self.coeffs_meta.log_delta()))
    }

    /// Constant added before evaluating the centred base polynomial.
    pub fn input_offset<F: CKKSScalar>(&self) -> Option<F> {
        match self.eval_mod_type {
            EvalModType::CompactCos => {
                let four_k = self.f_mod_interval.checked_mul(4).and_then(F::from_usize)?;
                Some(-(F::from_f64(compact_cosine::GAIN)? / four_k))
            }
            EvalModType::CosHKEven => {
                let four_k = self.f_mod_interval.checked_mul(4).and_then(F::from_usize)?;
                Some(-(F::one() / four_k))
            }
            _ => None,
        }
    }
}

/// Host-side polynomials retained alongside their BSGS-encoded counterparts in
/// [`EvalMod`]. These are the exact functions the circuit evaluates,
/// usable for reference evaluation via [`Polynomial::evaluate`].
pub enum EvalModPoly<F> {
    /// Real-valued `f` (e.g. the `sin`/`cos` families).
    Real(Polynomial<F>),
    /// Complex-valued `f` (e.g. [`EvalModType::ExpCmplx`]).
    Complex(ComplexPolynomial<F>),
}

/// How EvalMod evaluates its base polynomial.
#[cfg_attr(
    target_pointer_width = "64",
    expect(clippy::large_enum_variant, reason = "one per compiled EvalMod, never stored in bulk")
)]
pub enum EvalModBase<P> {
    /// Baby-step giant-step, complex for [`EvalModType::ExpCmplx`].
    Bsgs(BSGSPolynomial<P>),
    /// A program of one input, `x` plus the input offset, reading `constants` as its one table
    /// ([`EvalModType::CompactCos`]).
    Factored {
        /// The program.
        program: FactoredPolynomial,
        /// Its constants.
        constants: Vec<P>,
    },
}

impl<P> EvalModBase<P> {
    /// Its constants: those of each baby step, or the one table.
    fn constants(&self) -> impl Iterator<Item = &[P]> {
        let (bsgs, table) = match self {
            Self::Bsgs(bsgs) => (Some(bsgs), None),
            Self::Factored { constants, .. } => (None, Some(constants.as_slice())),
        };
        bsgs.into_iter()
            .flat_map(|bsgs| bsgs.baby_steps())
            .map(Vec::as_slice)
            .chain(table)
    }

    fn map_plaintexts<Q>(&self, mut f: impl FnMut(&P) -> Q) -> EvalModBase<Q> {
        match self {
            Self::Bsgs(bsgs) => EvalModBase::Bsgs(bsgs.map_baby_steps_ref(f)),
            Self::Factored { program, constants } => EvalModBase::Factored {
                program: program.clone(),
                constants: constants.iter().map(&mut f).collect(),
            },
        }
    }
}

/// Compiled `x mod 1` parameters: the periodic-function approximation polynomials
/// of an [`EvalModPlan`], encoded into plaintexts `P` ready for
/// homomorphic evaluation, plus the host-side polynomials kept for reference.
///
/// `F` is the host floating-point scalar the polynomials were built in; `P` is
/// the plaintext storage type — a host [`CKKSPlaintext`](crate::layouts::CKKSPlaintext) right after
/// [`ckks_eval_mod_compile`], one per constant. Evaluate it with
/// [`CKKSEvalModOps::ckks_eval_mod`](crate::api::CKKSEvalModOps::ckks_eval_mod).
pub struct EvalMod<F, P> {
    /// Copy of [`EvalModPlan`].
    pub plan: EvalModPlan,
    /// Encoded constants subtracted at each cosine range-extension step: constant `i`
    /// is the step-`i` constant `s^(2^(i+1))` (see [`Self::range_extension_scale`]),
    /// for the trigonometric families the `cos 2θ = 2cos²θ − dac` identity, with the
    /// baked-in scaling. `None` when no per-step constant is needed (no range extension, or an
    /// [`EvalModType::ExpCmplx`] plan, whose squaring is exact).
    pub range_extension_consts: Option<Vec<P>>,
    /// Encoded offset added before evaluating the centred base polynomial.
    pub f_mod_input_offset: Option<P>,
    /// Base polynomial actually evaluated on the ciphertext, each constant one plaintext `P`.
    pub f_mod_base: EvalModBase<P>,
    /// BSGS-encoded inverse `f⁻¹` post-composition (the arcsine for the
    /// trigonometric families), present when `f_mod_inv_degree` is `Some`.
    pub f_mod_inv_bsgs: Option<BSGSPolynomial<P>>,
    /// Host-side base polynomial that `f_mod_base` evaluates.
    pub f_mod_poly: EvalModPoly<F>,
    /// Host-side inverse `f⁻¹` post-composition polynomial that `f_mod_inv_bsgs`
    /// encodes, when present.
    pub f_mod_inv_poly: Option<Polynomial<F>>,
}

/// What the EvalMod step of a bootstrap reads of a compiled plan, on either ring.
pub trait CKKSEvalModInfos<BE: Backend, F> {
    /// The EvalMod recipe, on either ring.
    fn eval_mod_plan(&self) -> &EvalModPlan;

    /// EvalMod on the standard ring, when it runs there.
    fn eval_mod_standard(&self) -> Option<&EvalMod<F, CKKSPlaintextOwned<BE>>>;

    /// EvalMod on the conjugate-invariant ring and its conversions, when it runs there.
    fn eval_mod_ci(&self) -> Option<&EvalModCIPrepared<BE, F>>;

    /// Guard bits the input of the step carries above its message: 0 on a plain [`EvalMod`].
    fn c2s_guard_bits(&self) -> usize;

    /// Guard bits SlotsToCoeffs added under those of the raise, on a replicated layout
    /// ([`BootstrappingPlan::with_s2c_guard_bits`](crate::layouts::BootstrappingPlan::with_s2c_guard_bits)).
    fn s2c_guard_bits(&self) -> usize {
        0
    }

    /// Bits under its scale each part of the input is rounded to before EvalMod, on a replicated layout
    /// ([`BootstrappingPlan::with_working_bits`](crate::layouts::BootstrappingPlan::with_working_bits)).
    fn working_bits(&self) -> usize {
        0
    }

    /// Whether real slots read the real part of the input alone: an S2C-first pipeline, whose raise leaves only integer
    /// multiples of the modulus in the imaginary part. A plain [`EvalMod`] has no pipeline and trusts the label of its
    /// input. The LUT step reads this: it refuses a plan with a bypass.
    fn real_part_on_real_slots(&self) -> bool;

    /// Whether real slots take one EvalMod: [`Self::real_part_on_real_slots`] without a bypass, which needs both halves.
    fn one_eval_mod_on_real_slots(&self) -> bool {
        self.real_part_on_real_slots() && !self.eval_round_plus()
    }

    /// Whether the plan runs EvalRound+: the step leaves `EvalMod(x) - K·x` and the guard bits to the bypass.
    fn eval_round_plus(&self) -> bool;

    /// The labels of the message, whose slots pick the route and whose replicated layout the output takes, rounded with
    /// shaping to its scale. `None`: the step reads the label of its input.
    fn message(&self) -> Option<GLWEPlaintextMeta>;

    /// Removes the guard bits and labels an EvalMod output as the message. It runs once: in
    /// [`ckks_bootstrap_eval_mod`](crate::api::CKKSBootstrappingOps::ckks_bootstrap_eval_mod), and by the composer only
    /// under a bypass, as the last step after adding it back. `InvalidOperand` for `op`, with `res` unchanged, when `res`
    /// holds fewer scale bits than the guard bits.
    fn stamp_eval_mod_output<C: SetCKKSInfos>(&self, op: &'static str, res: &mut C) -> CKKSResult<()>;

    /// The metadata and the width of the output of `lut` from an input of `a_k` bits, past CoeffsToSlots, or a typed
    /// refusal of `op` when the plan or that input cannot give them. `None`: the output keeps what the evaluation leaves
    /// it.
    fn eval_lut_output(
        &self,
        op: &'static str,
        lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
        a_k: usize,
    ) -> CKKSResult<Option<(GLWEPlaintextMeta, usize)>>;
}

impl<BE: Backend, F> CKKSEvalModInfos<BE, F> for EvalMod<F, CKKSPlaintextOwned<BE>> {
    fn eval_mod_plan(&self) -> &EvalModPlan {
        &self.plan
    }

    fn eval_mod_standard(&self) -> Option<&EvalMod<F, CKKSPlaintextOwned<BE>>> {
        Some(self)
    }

    fn eval_mod_ci(&self) -> Option<&EvalModCIPrepared<BE, F>> {
        None
    }

    fn c2s_guard_bits(&self) -> usize {
        0
    }

    fn real_part_on_real_slots(&self) -> bool {
        true
    }

    fn eval_round_plus(&self) -> bool {
        false
    }

    fn message(&self) -> Option<GLWEPlaintextMeta> {
        None
    }

    fn stamp_eval_mod_output<C: SetCKKSInfos>(&self, _op: &'static str, _res: &mut C) -> CKKSResult<()> {
        Ok(())
    }

    fn eval_lut_output(
        &self,
        _op: &'static str,
        _lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
        _a_k: usize,
    ) -> CKKSResult<Option<(GLWEPlaintextMeta, usize)>> {
        Ok(None)
    }
}

/// Decomposes `polynomial` for BSGS, through the parity fold when `folded`,
/// encoding each baby step's coefficients with `encode`.
pub(crate) fn encode_bsgs_with<F, C>(
    polynomial: &Polynomial<F>,
    strategy: SplitStrategy,
    folded: bool,
    encode: &mut impl FnMut(&[F]) -> Result<Vec<C>>,
) -> Result<BSGSPolynomial<C>>
where
    F: CKKSScalar + FloatConst,
{
    let mut step_idx = 0usize;
    let block = |coeffs: &[F]| {
        let encoded = encode(coeffs).with_context(|| format!("encode_bsgs: step {step_idx}"));
        step_idx += 1;
        encoded
    };
    if folded {
        polynomial.decompose_bsgs_folded_with(strategy, block)
    } else {
        polynomial.decompose_bsgs_with(strategy, block)
    }
}

/// [`encode_bsgs_with`] of a complex polynomial: both parts decomposed with their shared parity on one schedule, the
/// real and imaginary coefficients of each baby step encoded together by `encode`.
pub(crate) fn encode_complex_bsgs_with<F, C>(
    polynomial: &ComplexPolynomial<F>,
    strategy: SplitStrategy,
    folded: bool,
    encode: &mut impl FnMut(&[F], &[F]) -> Result<Vec<C>>,
) -> Result<BSGSPolynomial<C>>
where
    F: CKKSScalar + FloatConst,
{
    let (re, im) = polynomial.split_with_shared_parity();
    let im = encode_bsgs_with(&im, strategy, folded, &mut |values: &[F]| Ok(values.to_vec()))?;
    let mut im_steps = im.baby_steps().iter();
    let bsgs = encode_bsgs_with(&re, strategy, folded, &mut |values: &[F]| {
        let im = im_steps
            .next()
            .filter(|im| im.len() == values.len())
            .ok_or_else(|| anyhow!("the real and imaginary parts decompose on different schedules"))?;
        encode(values, im)
    })?;
    ensure!(
        im_steps.next().is_none(),
        "the real and imaginary parts decompose on different schedules"
    );
    Ok(bsgs)
}

/// Compiles an [`EvalModPlan`] directly into destination-backend plaintexts.
///
/// Polynomial construction remains ordinary scalar setup work. Each constant `c`
/// of a BSGS baby polynomial, the range extension or the input offset is staged
/// through `scratch` and quantized by `module`'s backend-specific CKKS coefficient
/// codec into its own plaintext `c·π_S` of the plan's slot layout, with shaped
/// rounding at the coefficient scale on a replicated layout, where a
/// [packed](EvalModPlan::packed) plan takes its phased form `(c, c·φ)` on the
/// two batches when its phase is not one.
///
/// # Errors
///
/// Returns an error if the plan is inconsistent, a generated coefficient is
/// not representable, or `scratch` is too small for the largest coefficient
/// block: among them [`InvalidPlan`](crate::CKKSCompositionError::InvalidPlan) for a packed plan off a replicated
/// layout of at least two values or other than a cosine EvalMod without inverse, and
/// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a packed plan on the conjugate-invariant ring,
/// which has no imaginary parts for the second batch, or whose `2^log_k·R` slots exceed the module's, before any
/// encoding, and for an [`EvalModType::ExpCmplx`] plan on that ring, whose constants have imaginary parts.
pub fn ckks_eval_mod_compile<BE, F, Rg: Ring>(
    base2k: Base2K,
    lit: EvalModPlan,
    module: &Module<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<EvalMod<F, CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    lit.validate()?;
    if lit.packed && conjugate_invariant::<Rg>() {
        return Err(CKKSError::from(CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_mod_compile",
            reason: "a packed EvalMod needs the complex slots of the standard ring".into(),
        })
        .into());
    }
    if let (true, SlotLayout::Replicated(layout)) = (lit.packed, lit.slot_layout()) {
        let (log_slots, max_slots) = (layout.log_k() + layout.log_r(), module.ckks_max_slots::<Rg>());
        if 1usize << log_slots > max_slots {
            return Err(CKKSError::from(CKKSCompositionError::InvalidOperand {
                op: "ckks_eval_mod_compile",
                reason: format!("a packed EvalMod of 2^{log_slots} slots exceeds the module's {max_slots} slots"),
            })
            .into());
        }
    }
    let r = lit.f_mod_log_interval_reduction;
    let pi = F::PI();
    let phase = |m: u64| -> Result<(F, F)> {
        let angle = pi * scalar_from_u64::<F>("phase", m)? / scalar_from_u64::<F>("2^(r+1)", 2u64 << r)?;
        Ok((angle.ckks_cos(), angle.ckks_sin()))
    };
    if lit.eval_mod_type == EvalModType::ExpCmplx {
        return compile_eval_mod_exp(lit, &mut |re: &[F], im: &[F]| {
            encode_masked_complex_constants("ckks_eval_mod_compile", module, base2k, lit.coeffs_meta, re, im, scratch)
        });
    }
    compile_eval_mod_with(lit, &mut |values: &[F], role| match lit.slot_layout() {
        SlotLayout::Replicated(layout) if lit.packed => {
            let phases = (0..values.len())
                .map(|i| match role {
                    EvalModConstant::Polynomial => phase(1),
                    EvalModConstant::InputOffset => Ok((F::one(), F::zero())),
                    EvalModConstant::RangeExtension => phase(2 << i),
                })
                .collect::<Result<Vec<_>>>()?;
            encode_masked_constants_phased(module, base2k, lit.coeffs_meta, layout, values, &phases, scratch)
        }
        _ => encode_masked_constants(module, base2k, lit.coeffs_meta, values, scratch),
    })
}

/// The constants [`compile_eval_mod_with`] encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalModConstant {
    Polynomial,
    InputOffset,
    /// One value per range-extension step.
    RangeExtension,
}

fn compile_eval_mod_with<F, C>(
    lit: EvalModPlan,
    encode: &mut impl FnMut(&[F], EvalModConstant) -> Result<Vec<C>>,
) -> Result<EvalMod<F, C>>
where
    F: CKKSEncodingScalar,
{
    ensure!(
        lit.eval_mod_type != EvalModType::ExpCmplx,
        "the complex exponential compiles through its complex encoder"
    );

    let f_mod_log_interval_reduction = match lit.eval_mod_type {
        EvalModType::SinCheby => 0,
        _ => lit.f_mod_log_interval_reduction,
    };

    let scaling_f64 = lit.scaling.unwrap_or(1.0);
    let scaling: F = scalar_from_f64("scaling", scaling_f64)?;
    let sc_fac: F = scalar_from_u64("2^f_mod_log_interval_reduction", 1u64 << f_mod_log_interval_reduction)?;
    let k_eff = scalar_from_usize::<F>("f_mod_interval", lit.f_mod_interval)? / sc_fac;

    let two = F::one() + F::one();
    let two_pi = two * F::PI();
    let inv_two_pi = F::one() / two_pi;

    let mut f_mod_inv_poly_opt: Option<Polynomial<F>> = None;
    let s: F = if let Some(n) = lit.f_mod_inv_degree {
        let mut coeffs = vec![F::zero(); n + 1];
        coeffs[1] = inv_two_pi * scaling;
        let mut i = 1usize;
        while i + 2 <= n {
            let next = i + 2;
            let num: F = scalar_from_i64("arcsine num", (next as i64 - 2) * (next as i64 - 2))?;
            let den: F = scalar_from_i64("arcsine den", next as i64 * (next as i64 - 1))?;
            coeffs[next] = coeffs[i] * num / den;
            i = next;
        }
        f_mod_inv_poly_opt = Some(Polynomial::new_with_parity(Basis::Monomial, coeffs, Parity::Odd));
        F::one()
    } else {
        (inv_two_pi * scaling).ckks_powf(F::one() / sc_fac)
    };

    let mut compact = None;
    let mut f_mod_poly: Polynomial<F> = match lit.eval_mod_type {
        EvalModType::SinCheby => {
            // Use the equivalent shifted cosine rather than an odd-only sine
            // polynomial: it evaluates the same periodic target and exercises
            // the full Chebyshev BSGS path used by the other real variants.
            let off = scalar_from_f64::<F>("-0.25", -0.25)?;
            Polynomial::chebyshev_interpolate_with_cos(
                lit.f_mod_degree,
                -k_eff,
                k_eff,
                |x| (two_pi * (x + off)).ckks_cos(),
                F::ckks_cos,
            )?
        }
        EvalModType::CosCheby => {
            // Bake the −1/4-period phase shift into the interpolated function so
            // no separate offset is added at evaluation time. The polynomial is
            // applied to the reduced argument and the `2^r` range-extension
            // squarings then scale the argument by `2^r`, so the baked shift is
            // `−1/4 / 2^r` (it reaches the full `−1/4` after the squarings). The
            // shifted cosine is no longer even in `x`, hence `Parity::Full` below.
            let off = scalar_from_f64::<F>("-0.25", -0.25)? / scalar_from_u64::<F>("2^r", 1u64 << f_mod_log_interval_reduction)?;
            Polynomial::chebyshev_interpolate_with_cos(
                lit.f_mod_degree,
                -k_eff,
                k_eff,
                |x| (two_pi * (x + off)).ckks_cos(),
                F::ckks_cos,
            )?
        }
        EvalModType::CosHK => {
            let coeffs = cosine::approximate_cos::<F>(
                lit.f_mod_interval,
                lit.f_mod_degree,
                (1u64 << lit.log_msg_ratio) as f64,
                f_mod_log_interval_reduction,
            );
            // cos(2π·(x-1/4)/2^r) is not even in x; Parity::Full preserves
            // the odd-degree Chebyshev coefficients in BSGS evaluation.
            Polynomial::new_with_parity(Basis::Chebyshev, coeffs, Parity::Full)
        }
        EvalModType::CosHKEven => {
            let coeffs = cosine::approximate_cos_centered::<F>(
                lit.f_mod_interval,
                lit.f_mod_degree,
                (1u64 << lit.log_msg_ratio) as f64,
                f_mod_log_interval_reduction,
                lit.mirrored_clusters(),
            );
            Polynomial::new_with_parity(Basis::Chebyshev, coeffs, Parity::Even)
        }
        // The program is an even polynomial of degree 32 in `x`, which its interpolation at that degree recovers.
        EvalModType::CompactCos => {
            let (program, table) = compact.insert((compact_cosine::program()?, compact_table::<F>()?));
            let base = Polynomial::chebyshev_interpolate_with_cos(
                lit.f_mod_degree,
                -F::one(),
                F::one(),
                |x| compact_cosine::evaluate(program, table, x),
                F::ckks_cos,
            )?;
            Polynomial::new_with_parity(Basis::Chebyshev, base.coeffs, Parity::Even)
        }
        EvalModType::ExpCmplx => unreachable!(),
    };
    match lit.eval_mod_type {
        EvalModType::SinCheby => f_mod_poly.parity = Parity::Full,
        // The phase-shifted cosine is not even, so keep all coefficients.
        EvalModType::CosCheby => f_mod_poly.parity = Parity::Full,
        EvalModType::CosHK => {}
        EvalModType::CosHKEven | EvalModType::CompactCos => {
            for coeff in f_mod_poly.coeffs.iter_mut().skip(1).step_by(2) {
                *coeff = F::zero();
            }
        }
        EvalModType::ExpCmplx => unreachable!(),
    }

    let polynomial = &mut |values: &[F]| encode(values, EvalModConstant::Polynomial);
    // The compact fit carries the scaling of the range extension.
    let f_mod_base = if let Some((program, table)) = compact {
        EvalModBase::Factored {
            program,
            constants: polynomial(&table)?,
        }
    } else {
        for c in f_mod_poly.coeffs.iter_mut() {
            *c = *c * s;
        }
        EvalModBase::Bsgs(encode_bsgs_with(
            &f_mod_poly,
            lit.split_strategy,
            lit.folds_even_base(),
            polynomial,
        )?)
    };
    let f_mod_inv_bsgs = f_mod_inv_poly_opt
        .as_ref()
        .map(|p| encode_bsgs_with(p, lit.split_strategy, false, polynomial))
        .transpose()?;
    let f_mod_input_offset = lit
        .input_offset::<F>()
        .map(|offset| encode(&[offset], EvalModConstant::InputOffset).map_err(|e| anyhow!("f_mod_input_offset: {e}")))
        .transpose()?
        .and_then(|mut offset| offset.pop());

    let range_extension_consts = if f_mod_log_interval_reduction > 0 {
        let vals: Vec<F> = (0..f_mod_log_interval_reduction)
            .map(|i| s.ckks_powi(1i32 << (i + 1)))
            .collect();
        Some(encode(&vals, EvalModConstant::RangeExtension).map_err(|e| anyhow!("range_extension_consts: {e}"))?)
    } else {
        None
    };

    Ok(EvalMod {
        plan: lit,
        range_extension_consts,
        f_mod_input_offset,
        f_mod_base,
        f_mod_inv_bsgs,
        f_mod_poly: EvalModPoly::Real(f_mod_poly),
        f_mod_inv_poly: f_mod_inv_poly_opt,
    })
}

/// [`EvalModType::ExpCmplx`] specialization of [`ckks_eval_mod_compile`]: interpolates
/// the real and imaginary parts of `s·exp(2πi·x)` on the reduced range as a
/// single [`ComplexPolynomial`] and BSGS-encodes it. The `r` range-extension
/// steps are plain complex squarings (`exp 2θ = (exp θ)²`), so no offset or
/// per-step constant is needed.
fn compile_eval_mod_exp<F, C>(lit: EvalModPlan, encode: &mut impl FnMut(&[F], &[F]) -> Result<Vec<C>>) -> Result<EvalMod<F, C>>
where
    F: CKKSEncodingScalar,
{
    let scaling_f64 = lit.scaling.unwrap_or(1.0);
    let scaling: F = scalar_from_f64("scaling", scaling_f64)?;
    let sc_fac: F = scalar_from_u64("2^f_mod_log_interval_reduction", 1u64 << lit.f_mod_log_interval_reduction)?;
    let k_eff = scalar_from_usize::<F>("f_mod_interval", lit.f_mod_interval)? / sc_fac;

    let two = F::one() + F::one();
    let two_pi = two * F::PI();
    let s: F = (F::one() / two_pi * scaling).ckks_powf(F::one() / sc_fac);

    let re = Polynomial::chebyshev_interpolate_with_cos(
        lit.f_mod_degree,
        -k_eff,
        k_eff,
        |x| s * (two_pi * x).ckks_cos(),
        F::ckks_cos,
    )?;
    let im = Polynomial::chebyshev_interpolate_with_cos(
        lit.f_mod_degree,
        -k_eff,
        k_eff,
        |x| s * (two_pi * x).ckks_sin(),
        F::ckks_cos,
    )?;
    let exp_poly = ComplexPolynomial::new(Basis::Chebyshev, re.coeffs, im.coeffs);
    let exp_bsgs = encode_complex_bsgs_with(&exp_poly, lit.split_strategy, false, encode)?;

    Ok(EvalMod {
        plan: lit,
        range_extension_consts: None,
        f_mod_input_offset: None,
        f_mod_base: EvalModBase::Bsgs(exp_bsgs),
        f_mod_inv_bsgs: None,
        f_mod_poly: EvalModPoly::Complex(exp_poly),
        f_mod_inv_poly: None,
    })
}

impl<F, P> EvalMod<F, P> {
    /// Number of CKKS multiplicative levels the eval_mod pipeline will consume:
    /// BSGS eval depth of the base `f` polynomial + `f_mod_log_interval_reduction`
    /// range-extension steps + BSGS eval depth of the optional inverse `f⁻¹`
    /// post-composition.
    ///
    /// The BSGS depths come from [`BSGSPolynomial::eval_depth`], which accounts for
    /// the chosen [`SplitStrategy`] — so this is exact for `MinMult` as well as
    /// `MinDepth` (a `MinMult` split can cost one extra level).
    pub fn eval_depth(&self) -> usize {
        let base = match &self.f_mod_base {
            EvalModBase::Bsgs(bsgs) => bsgs.eval_depth(),
            EvalModBase::Factored { program, .. } => {
                compact_cosine::cost(program, self.plan.f_mod_log_delta, self.plan.coeffs_meta.log_delta()).1
            }
        };
        let inv = self.f_mod_inv_bsgs.as_ref().map_or(0, |p| p.eval_depth());
        base + self.plan.f_mod_log_interval_reduction + inv
    }

    /// `log_budget` bits consumed evaluating the pipeline on an input ciphertext
    /// of scale `input_log_delta`: base polynomial (heaviest BSGS chain) + the
    /// `f_mod_log_interval_reduction` range-extension squarings (`ct×ct`,
    /// `input_log_delta` each) + the optional arcsine inverse. A plan that counts
    /// its doubling, on a replicated layout, builds each Chebyshev power, its `T₂`
    /// fold included, and each range-extension squaring one bit cheaper, from the
    /// weighted replay of its base. Matches the actual runtime consumption and
    /// [`EvalModPlan::consumed_bits`].
    pub fn consumed_bits(&self) -> usize {
        let coeff = ckks_log_delta(&self.plan.coeffs_meta.meta);
        let log_delta = self.plan.f_mod_log_delta;
        let power = self.plan.power_step_log_delta();
        let base = match &self.f_mod_base {
            EvalModBase::Bsgs(bsgs) => bsgs.consumed_bits_with_power_steps(power, log_delta, coeff),
            EvalModBase::Factored { program, .. } => compact_cosine::cost(program, log_delta, coeff).0,
        };
        let range_ext = self.plan.f_mod_log_interval_reduction * power;
        let inv = self.f_mod_inv_bsgs.as_ref().map_or(0, |p| p.consumed_bits(log_delta, coeff));
        base + range_ext + inv
    }

    /// Per-step range-extension scaling `s`: the base polynomial bakes `s` into its
    /// coefficients, and each range-extension step folds in `s^(2^(i+1))`. When an
    /// inverse `f⁻¹` post-composition is used the base is unscaled (`s = 1`).
    pub fn range_extension_scale(&self) -> f64 {
        if self.f_mod_inv_poly.is_some() {
            return 1.0;
        }
        (std::f64::consts::TAU.recip() * self.plan.scaling.unwrap_or(1.0))
            .ckks_powf(1.0 / (1u64 << self.plan.f_mod_log_interval_reduction) as f64)
    }

    /// The constants of every group, in the order of [`Self::map_plaintexts`]: the range extension, the input offset,
    /// those of the base polynomial, then each baby step of the inverse.
    pub(crate) fn constants(&self) -> impl Iterator<Item = &[P]> {
        self.range_extension_consts
            .as_deref()
            .into_iter()
            .chain(self.f_mod_input_offset.as_ref().map(std::slice::from_ref))
            .chain(self.f_mod_base.constants())
            .chain(self.f_mod_inv_bsgs.iter().flat_map(|p| p.baby_steps()).map(Vec::as_slice))
    }

    /// Maps every encoded plaintext field from storage `P` to storage `Q`,
    /// leaving the scalar polynomial descriptions untouched.
    ///
    /// Normal setup should use [`ckks_eval_mod_compile`], which already encodes on
    /// the destination backend. This utility remains useful for explicit
    /// storage conversions and serialization adapters.
    pub fn map_plaintexts<Q>(self, mut f: impl FnMut(&P) -> Q) -> EvalMod<F, Q> {
        let Self {
            plan,
            range_extension_consts,
            f_mod_input_offset,
            f_mod_base,
            f_mod_inv_bsgs,
            f_mod_poly,
            f_mod_inv_poly,
        } = self;
        EvalMod {
            plan,
            range_extension_consts: range_extension_consts.map(|consts| consts.iter().map(&mut f).collect()),
            f_mod_input_offset: f_mod_input_offset.as_ref().map(&mut f),
            f_mod_base: f_mod_base.map_plaintexts(&mut f),
            f_mod_inv_bsgs: f_mod_inv_bsgs.as_ref().map(|p| p.map_baby_steps_ref(&mut f)),
            f_mod_poly,
            f_mod_inv_poly,
        }
    }
}

#[test]
fn replicated_guard_envelope_covers_the_compiled_program() {
    use crate::{presets::bootstrapping::n14_d20_k109_p22_s2c, shaping::ShapingUnit};
    use poulpy_core::layouts::{Factor, FactorUpdate, split_degree};

    let preset = n14_d20_k109_p22_s2c(ShapingUnit::U32_45.layout(6).unwrap()).unwrap();
    let plan = *preset.plan().eval_mod();
    let eval = compile_eval_mod_with(plan, &mut |values: &[f64], _| Ok(values.to_vec())).unwrap();
    let EvalModBase::Bsgs(base) = eval.f_mod_base else {
        panic!("expected a folded cosine")
    };
    let program = base.program(false).unwrap();
    assert_eq!(program.powers(), [1, 2, 3, 4, 8]);
    assert_eq!(split_degree(3), (1, 2));

    let error = 1.0 / 16.0;
    let square = |x: f64| 2.0 * x * x + error;
    let u = square(1.0 / 16.0 + error);
    let v = square(u);
    // T3 subtracts T1, whose magnitude must be added to the envelope.
    let mut bounds = vec![u, v, 2.0 * u * v + u + error, square(v), square(square(v))];
    for step in program.program().steps() {
        let mut bound = match &step.factor {
            Factor::WeightedSum { values, .. } => error + (1.0 + values.iter().map(|&i| bounds[i]).sum::<f64>()) / 1024.0,
            Factor::PrepareRight(i) | Factor::Value(i) => bounds[*i],
            Factor::PreparedProduct(i, j) => bounds[*i] * bounds[*j] + error,
            other => panic!("unmodeled factor {other:?}"),
        };
        for update in &step.updates {
            let FactorUpdate::Add(i) = update else {
                panic!("unmodeled update {update:?}")
            };
            bound += bounds[*i];
        }
        bounds.push(bound);
    }
    for _ in 0..plan.f_mod_log_interval_reduction {
        bounds.push(square(*bounds.last().unwrap()));
    }
    assert!(bounds.iter().all(|&x| x <= 0.25));
}
