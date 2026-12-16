//! Homomorphic DFT parameters (CoeffsToSlots / SlotsToCoeffs).
//!
//! Scheme-level description of a factorized homomorphic (I)DFT. The factor
//! matrices themselves are generated from this literal by the `dft_matrices`
//! module; this file holds the (backend-free) parameter struct, its enums, and
//! the prepared [`DFTMatrix`] that carries the encoded/prepared factor operands.
//! The homomorphic DFT is documented as a stage of the bootstrapping pipeline in
//! [`docs/guides/bootstrapping.md`](https://github.com/poulpy-fhe/poulpy/blob/main/docs/guides/bootstrapping.md).

use core::marker::PhantomData;
use poulpy_core::layouts::Base2K;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use poulpy_core::{
    GLWEDiagonalProd, LinearTransformationPrepared,
    layouts::{
        GLWEInfos, IntPolyInfos, LinearTransformation, LinearTransformationLayout, LinearTransformationPlan,
        LinearTransformationStrategy, galois_of_rotation, galois_rotation, optimal_bsgs_giant_step,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena, galois_element};

use crate::layouts::replicated::{factor_schedule, gather_offsets, placement_indexes};
use crate::{
    CKKSCompositionError, CoeffsMeta, GLWEPlaintextMeta, ReplicatedLayout, SetCKKSInfos, SlotLayout, api::LtDiagonalMeta,
    layouts::CKKSPlaintextOwned, numerics::CKKSFloat,
};
use num_traits::FloatConst;

/// Real scalar used for plaintext DFT-matrix generation, with platform-independent
/// setup math and correctly rounded roots of unity.
pub trait DftScalar: CKKSFloat + FloatConst {}
impl<F: CKKSFloat + FloatConst> DftScalar for F {}

/// Distinguishes the two homomorphic transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFTType {
    /// Homomorphic encoding (IDFT), a.k.a. `CoeffsToSlots`.
    Encode,
    /// Homomorphic decoding (DFT), a.k.a. `SlotsToCoeffs`.
    Decode,
}

/// Input/output format of the homomorphic DFT.
///
/// `Standard` is the regular complex transform; the other two split the real and
/// imaginary parts (needed for bootstrapping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFTOutputFormat {
    /// Regular DFT: `[a+bi, c+di] -> DFT([a+bi, c+di])`.
    Standard,
    /// `Encode` returns the real and imaginary parts as two separate real
    /// vectors: `[a+bi, c+di] -> DFT([a, c]) and DFT([b, d])`.
    SplitRealAndImag,
    /// Like [`Self::SplitRealAndImag`] but, when sparsely packed (≤ N/4 slots),
    /// repacks the real part into the left N/2 real slots and the imaginary part into
    /// the right N/2 real slots. `Encode` and `Decode` must agree on this format:
    /// `[a+bi, c+di, a+bi, c+di] -> DFT([a, c, b, d])`.
    RepackImagAsReal,
}

/// Parameters describing a factorized homomorphic (I)DFT.
///
/// Built with [`Self::new`], which validates the shape invariants once — a
/// `DFTPlan` that exists is always shape-valid, so the derived-index APIs
/// ([`Self::diagonal_galois`], [`Self::galois_elements`]) are infallible.
///
/// The [`FactorSchedule`] gives one [`FactorStep`] per factor matrix: how many
/// radix-2 FFT layers that matrix merges (`depth`) and its BSGS giant-step
/// width. The total number of layers — and hence `log_slots` — is the **sum of
/// depths**, and the number of factor matrices is the schedule **length**. The
/// schedule is free: pick the granularity you want (`vec![(1, g); log_slots]` =
/// one layer per matrix, no merging; `vec![(log_slots, g)]` = a single
/// fully-merged matrix; anything in between). A single uniform per-factor scale
/// is used (see the homomorphic-DFT scale accounting in
/// [`docs/guides/bootstrapping.md`](https://github.com/poulpy-fhe/poulpy/blob/main/docs/guides/bootstrapping.md)).
///
/// **Convention: the schedule is in evaluation order** — the factor matrices are
/// applied to the ciphertext left-to-right, so the first step is the
/// first matrix evaluated and the last step the last. This holds
/// for both `Encode` and `Decode`; the generator does **no** implicit reordering
/// by `kind`. Because `Decode` is the inverse of `Encode`, a `Decode` plan that
/// undoes an `Encode` plan with schedule `s` uses the **reversed** schedule
/// (`s` read right-to-left) — that reversal is the caller's, not the library's.
/// (Symmetric schedules such as `vec![(1, g); log_slots]` are their own reverse,
/// so the same schedule round-trips.)
///
/// The transform runs on the full layout, or on a replicated one ([`Self::with_slot_layout`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DFTPlan {
    /// Encode (IDFT) or Decode (DFT).
    pub(crate) kind: DFTType,
    /// Factorization schedule in **evaluation order** (see the struct docs).
    pub(crate) schedule: FactorSchedule,
    /// Post-processing format.
    ///
    /// On a *resolved* plan (one stored inside a [`DFTMatrix`]) this is
    /// canonical: a dense (non-sparse) `RepackImagAsReal` request is normalized
    /// to [`DFTOutputFormat::SplitRealAndImag`], so `RepackImagAsReal` there
    /// always means the sparse repack (see [`DFTMatrix::is_sparse`]).
    pub(crate) format: DFTOutputFormat,
    /// Constant the matrix is multiplied by; `None` = `1.0`. Set via
    /// [`Self::with_scaling`], which validates it.
    pub(crate) scaling: Option<f64>,
    /// If true, applies the transform bit-reversed (and expects bit-reversed
    /// inputs).
    pub(crate) bit_reversed: bool,
    /// Per-factor coefficient metadata: the torus width the factor plaintexts
    /// are allocated with, and the scale (`log_delta` — the `log_budget` bits
    /// each factor consumes) they are encoded at. Its slot layout is the one
    /// the transform runs on ([`Self::with_slot_layout`]).
    pub(crate) coeffs_meta: CoeffsMeta,
    /// Factors of the placement of a replicated layout, `0` to merge it into the one factor of the transform. Set via
    /// [`Self::with_placement_factors`].
    pub(crate) placement_factors: usize,
    /// Scale of the last evaluated factor, the others' when `None`. Set via [`Self::with_last_factor_log_delta`].
    pub(crate) last_factor_log_delta: Option<usize>,
    /// The first factor is applied by the modulus raise, on the raised
    /// ciphertext while it is still small. Set via
    /// [`Self::with_first_factor_on_raise`].
    pub(crate) first_factor_on_raise: bool,
    /// Compilation only. The first two matrices share the logical first factor's normalization.
    pub(crate) split_raise: bool,
    /// Highest normalized trace levels already projected by a replicated CoeffsToSlots raise.
    pub(crate) projected_trace_levels: usize,
    /// The factors switch with the keys of power-of-two rotations only. Set via
    /// [`Self::with_power_of_two_keys`].
    pub(crate) power_of_two_keys: bool,
    /// The factors of a replicated layout fit their giant steps to their diagonals. Set via [`Self::with_optimal_bsgs`].
    pub(crate) fitted_giant_steps: bool,
}

/// Single source of truth for the radix-2 merge geometry, shared by the factor
/// generator (`crate::layouts::dft_matrices::merge_next_layer`) and the
/// value-free index replay ([`DFTPlan::diagonal_galois`]): the rotation a
/// merged FFT layer applies. `level` counts down from `log_slots` (the layer
/// being merged into the factor); `mask` is the factor's slot-count mask
/// (`2·slots − 1` on the sparse-repack first `Decode` factor, else `slots − 1`).
///
/// Keeping this in one place is what guarantees key provisioning
/// ([`DFTPlan::galois_elements`]) covers exactly the diagonals the generator
/// produces — a drift between the two would silently under-provision keys.
pub(crate) fn dft_layer_rotation(kind: DFTType, bit_reversed: bool, level: usize, log_slots: usize, mask: i64) -> i64 {
    // Encode-forward and Decode-bit-reversed share the absolute-level branch.
    let uses_level = (kind == DFTType::Encode && !bit_reversed) || (kind == DFTType::Decode && bit_reversed);
    if uses_level {
        (1i64 << (level - 1)) & mask
    } else {
        (1i64 << (log_slots - level)) & mask
    }
}

/// The `{d, d+rot, d−rot}` (mod `mask + 1`) diagonal spread of one merged
/// butterfly layer — the index arithmetic paired with [`dft_layer_rotation`].
pub(crate) fn dft_layer_spread(d: i64, rot: i64, mask: i64) -> [i64; 3] {
    [d, (d + rot) & mask, (d - rot) & mask]
}

/// The slot count the three diagonals of a merged layer repeat over: in the
/// natural order the layer's butterfly width `2·rot`, the block-diagonal
/// replication of one butterfly; under bit reversal the periodicity turns
/// into a block structure the polynomial does not see, so the layer counts
/// as repeating over its full width `slots`. The generator stores its layer
/// vectors at this width, so the value-free replay
/// ([`DFTPlan::diagonal_log_sparsity`]) mirrors the lengths the generated
/// diagonals come out at.
pub(crate) fn dft_layer_period(bit_reversed: bool, rot: i64, slots: usize) -> usize {
    if bit_reversed { slots } else { 2 * rot as usize }
}

/// One factor of a factorization schedule: how many radix-2 layers the
/// factor matrix merges, and the BSGS giant-step width it is evaluated with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactorStep {
    /// Radix-2 layers merged into this factor; must be ≥ 1.
    pub depth: usize,
    /// BSGS giant-step width; `1` is the direct schedule. Must be ≥ 1.
    pub giant_step: usize,
}

/// The factorization schedule shared by every factorized homomorphic
/// transform plan ([`DFTPlan`] and the PaCo factor chains): one
/// [`FactorStep`] per factor matrix, in evaluation order.
///
/// Storing per-factor pairs (rather than two parallel vectors) makes the
/// "same length" invariant unrepresentable; the remaining shape invariants
/// are owned by [`Self::check`], through which both plan hierarchies
/// validate, so the clauses cannot drift the way two hand-copied validators
/// can.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactorSchedule {
    /// The per-factor steps, in evaluation order. Must be non-empty
    /// (checked).
    pub steps: Vec<FactorStep>,
}

impl FactorSchedule {
    /// Builds a schedule from parallel depth/giant-step lists, erroring (as
    /// `plan`) if their lengths differ. Shape invariants beyond the pairing
    /// are still checked separately via [`Self::check`].
    pub fn from_parts(factorization_depth: &[usize], giant_steps: &[usize], plan: &'static str) -> anyhow::Result<Self> {
        if giant_steps.len() != factorization_depth.len() {
            return Err(crate::CKKSCompositionError::InvalidPlan {
                plan,
                reason: format!(
                    "giant_steps (len {}) must match factorization_depth (len {})",
                    giant_steps.len(),
                    factorization_depth.len()
                ),
            }
            .into());
        }
        Ok(Self {
            steps: factorization_depth
                .iter()
                .zip(giant_steps)
                .map(|(&depth, &giant_step)| FactorStep { depth, giant_step })
                .collect(),
        })
    }

    /// Number of factor matrices (the schedule length).
    pub fn num_factors(&self) -> usize {
        self.steps.len()
    }

    /// Total merged layers: `log_slots` for a full DFT, the chain's unit
    /// count for the PaCo chains. Unchecked sum; use [`Self::check`] first
    /// when the schedule is caller-supplied.
    pub fn log_slots(&self) -> usize {
        self.steps.iter().map(|s| s.depth).sum()
    }

    /// The per-factor merged-layer counts, in evaluation order (collected;
    /// schedules are consulted on setup paths only).
    pub fn depths(&self) -> Vec<usize> {
        self.steps.iter().map(|s| s.depth).collect()
    }

    /// The per-factor BSGS giant-step widths, in evaluation order (collected;
    /// schedules are consulted on setup paths only).
    pub fn giant_steps(&self) -> Vec<usize> {
        self.steps.iter().map(|s| s.giant_step).collect()
    }

    /// Validates the shape invariants and returns the checked layer sum:
    /// at least one factor, no zero-layer factor, no zero giant step, and a
    /// non-overflowing sum.
    pub fn check(&self, plan: &'static str) -> anyhow::Result<usize> {
        let invalid = |reason: String| -> anyhow::Error { crate::CKKSCompositionError::InvalidPlan { plan, reason }.into() };
        if self.steps.is_empty() {
            return Err(invalid("empty factorization schedule (no factor matrices)".to_string()));
        }
        if self.steps.iter().any(|s| s.depth == 0) {
            return Err(invalid(format!(
                "factorization schedule has a zero-layer factor: {:?}",
                self.depths()
            )));
        }
        if self.steps.iter().any(|s| s.giant_step == 0) {
            return Err(invalid(format!(
                "schedule has a zero-width giant step (use 1 for the direct schedule): {:?}",
                self.giant_steps()
            )));
        }
        self.steps
            .iter()
            .try_fold(0usize, |sum, s| sum.checked_add(s.depth))
            .ok_or_else(|| invalid(format!("factorization schedule sum overflows usize: {:?}", self.depths())))
    }
}

/// `(depth, giant_step)` pairs, in evaluation order — the ergonomic literal
/// form: `vec![(2, 4), (2, 4), (3, 4)].into()`.
impl From<Vec<(usize, usize)>> for FactorSchedule {
    fn from(pairs: Vec<(usize, usize)>) -> Self {
        Self {
            steps: pairs
                .into_iter()
                .map(|(depth, giant_step)| FactorStep { depth, giant_step })
                .collect(),
        }
    }
}

impl From<Vec<FactorStep>> for FactorSchedule {
    fn from(steps: Vec<FactorStep>) -> Self {
        Self { steps }
    }
}

impl DFTPlan {
    /// Validated constructor: the only way to obtain a `DFTPlan` outside the
    /// crate, so every plan in circulation is shape-valid (the derived-index
    /// APIs are therefore infallible).
    ///
    /// `schedule` accepts a [`FactorSchedule`] or `(depth, giant_step)` pairs in
    /// evaluation order (`vec![(2, 4), (3, 4)].into()` — see the struct docs for
    /// the ordering convention). `coeffs_meta` carries the per-factor
    /// coefficient metadata (its `log_delta` is the per-factor scale). `scaling`
    /// defaults to `1.0` and `bit_reversed` to `false`; adjust with
    /// [`Self::with_scaling`] / [`Self::with_bit_reversed`].
    ///
    /// Errors ([`InvalidPlan`](crate::CKKSCompositionError::InvalidPlan)) if the
    /// schedule fails [`FactorSchedule::check`] or the consumed-bit count
    /// overflows.
    pub fn new(
        kind: DFTType,
        schedule: impl Into<FactorSchedule>,
        format: DFTOutputFormat,
        coeffs_meta: CoeffsMeta,
    ) -> anyhow::Result<Self> {
        let plan = Self {
            kind,
            schedule: schedule.into(),
            format,
            scaling: None,
            bit_reversed: false,
            coeffs_meta,
            placement_factors: 0,
            last_factor_log_delta: None,
            first_factor_on_raise: false,
            split_raise: false,
            projected_trace_levels: 0,
            power_of_two_keys: false,
            fitted_giant_steps: false,
        };
        plan.schedule.check("DFTPlan")?;
        if plan.num_factors().checked_mul(plan.coeffs_meta.log_delta()).is_none() {
            return Err(crate::CKKSCompositionError::InvalidPlan {
                plan: "DFTPlan",
                reason: format!(
                    "{} factors at log_delta {} overflow the consumed-bit count",
                    plan.num_factors(),
                    plan.coeffs_meta.log_delta(),
                ),
            }
            .into());
        }
        Ok(plan)
    }

    /// Sets the constant the matrix is multiplied by (default `1.0`).
    ///
    /// Errors if `scaling` is non-finite or `<= 0` — such a value would
    /// silently NaN-poison every generated diagonal via the per-factor
    /// `scaling^(1/depth)` spread.
    pub fn with_scaling(mut self, scaling: f64) -> anyhow::Result<Self> {
        if !scaling.is_finite() || scaling <= 0.0 {
            return Err(crate::CKKSCompositionError::InvalidPlan {
                plan: "DFTPlan",
                reason: format!("scaling must be finite and > 0, got {scaling}"),
            }
            .into());
        }
        self.scaling = Some(scaling);
        Ok(self)
    }

    /// Leaves the first factor to the modulus raise of a bootstrap.
    ///
    /// A raised ciphertext is small until its first key switch: a plaintext
    /// product followed by a division then keeps it at the same precision, so
    /// the first factor consumes no modulus. Its diagonals are applied one by
    /// one before their rotation (giant step 1, no baby step), and each
    /// rotation is the first key switch of its term, by a switching key with a
    /// row offset ([`crate::reference::first_factor`]).
    ///
    /// The compiled matrix then holds the remaining factors only:
    /// [`Self::consumed_bits`] and [`Self::galois_elements`] leave the first
    /// one out.
    pub fn with_first_factor_on_raise(mut self) -> Self {
        self.first_factor_on_raise = true;
        self.schedule.steps[0].giant_step = 1;
        self
    }

    /// Evaluates every factor with a giant step with the keys of the power-of-two
    /// multiples of its baby and giant steps
    /// ([`BsgsRotations::PowersOfTwo`](poulpy_core::layouts::BsgsRotations::PowersOfTwo)):
    /// the key switches of a key per rotation, up to one more per level of the
    /// giant-step tree, half as many keys for a factor of four baby and eight
    /// giant steps, each switching several ciphertexts at once.
    pub fn with_power_of_two_keys(mut self, power_of_two_keys: bool) -> Self {
        self.power_of_two_keys = power_of_two_keys;
        self
    }

    /// Whether the factors switch with the keys of power-of-two rotations only
    /// ([`Self::with_power_of_two_keys`]).
    pub fn power_of_two_keys(&self) -> bool {
        self.power_of_two_keys
    }

    /// Runs the transform on `slot_layout`, the slot layout of [`Self::coeffs_meta`], [`SlotLayout::Full`] by default.
    /// On a [replicated layout](SlotLayout::Replicated) of `k` values of period `R`, the transform acts on the `k` points
    /// of the subring of degree `2k` (`k/2` for an `Encode` writing two batches, the second times `-i`), and its
    /// evaluation starts with the normalized trace, at the ciphertext's degree, onto the period its first factor reads:
    /// `kR` for `Decode`, the points for `Encode`. `Decode` moves the data slots onto the points, weighted `R` for the
    /// trace onto the points that completes the map after the raise, then applies the blockwise DFT of the schedule;
    /// `Encode` applies that DFT, then moves the points onto the data slots. The move takes
    /// [`Self::with_placement_factors`] factors or merges into the one factor of the transform. The DFT factors take the
    /// giant steps of the schedule and the others a square-root one, unless [`Self::with_optimal_bsgs`] fits every
    /// factor's to its diagonals. The last `Encode` factor is quantized with the layout's shaping.
    ///
    /// The compilation refuses with `InvalidPlan` a replicated plan on another number of points, with the sparse
    /// repack, a first factor on the raise off a factored `Encode`, a bit reversal or the keys of power-of-two rotations,
    /// and the placement and last-factor settings on the full layout. The first factor of a factored `Encode` is the DFT
    /// on period `k`, whose diagonals commute with the trace onto that period, so the raise applies it before the trace
    /// ([`Self::with_first_factor_on_raise`]).
    pub fn with_slot_layout(mut self, slot_layout: SlotLayout) -> Self {
        if slot_layout == SlotLayout::Full {
            self.projected_trace_levels = 0;
        }
        self.coeffs_meta.meta.slot_layout = slot_layout;
        self
    }

    /// Moves the values of a replicated layout between its data slots and the points of the transform in
    /// `placement_factors` factors of about `k^(1/placement_factors)` 0/1 mask diagonals, at most `log2(k)`. `0`, the
    /// default, merges the move into the transform's one factor, which reads only the data slots: `R <= k` on
    /// `Decode`.
    pub fn with_placement_factors(mut self, placement_factors: usize) -> Self {
        self.placement_factors = placement_factors;
        self
    }

    /// Encodes the last evaluated factor of a replicated plan at scale `2^log_delta`, the others at the plan's.
    pub fn with_last_factor_log_delta(mut self, log_delta: usize) -> Self {
        self.last_factor_log_delta = Some(log_delta);
        self
    }

    /// The slot layout the transform runs on ([`Self::with_slot_layout`]).
    pub(crate) fn slot_layout(&self) -> SlotLayout {
        self.coeffs_meta.meta.slot_layout
    }

    /// `InvalidPlan` for the settings [`Self::with_slot_layout`] refuses.
    pub(crate) fn check_slot_layout(&self) -> crate::CKKSResult<()> {
        let invalid = |reason: String| -> crate::CKKSResult<()> {
            Err(CKKSCompositionError::InvalidPlan { plan: "DFTPlan", reason }.into())
        };
        let SlotLayout::Replicated(layout) = self.slot_layout() else {
            if self.placement_factors > 0 || self.last_factor_log_delta.is_some() {
                return invalid("placement factors and a last-factor scale take a replicated layout".into());
            }
            return Ok(());
        };
        let (log_slots, log_k) = (self.log_slots(), layout.log_k());
        if log_slots != log_k && !(self.kind == DFTType::Encode && log_slots + 1 == log_k) {
            return invalid(format!(
                "a transform on 2^{log_slots} points takes a replicated layout of as many values, or Encode of twice as many, got 2^{log_k}"
            ));
        }
        if self.format == DFTOutputFormat::RepackImagAsReal || self.bit_reversed || self.power_of_two_keys {
            return invalid("a replicated layout takes no repack, no bit reversal and a key per rotation".into());
        }
        // The first factor of a factored Encode is the DFT on period `k`, which commutes with the trace onto it.
        if self.first_factor_on_raise && (self.kind != DFTType::Encode || self.placement_factors == 0) {
            return invalid("a replicated layout takes a first factor on the raise in a factored Encode only".into());
        }
        if self.placement_factors > log_slots {
            return invalid(format!("the placement takes at most log2(k) = {log_slots} factors"));
        }
        if self.placement_factors == 0 && self.num_factors() > 1 {
            return invalid("a placement merged into the transform takes a schedule of one factor".into());
        }
        if self.placement_factors == 0 && self.kind == DFTType::Decode && layout.log_r() > log_slots {
            return invalid(format!(
                "a merged placement reads a period of at most the 2^{log_slots} points"
            ));
        }
        let scale = self.coeffs_meta.log_delta();
        let head = (self.num_evaluated_factors() - 1).checked_mul(scale);
        if head
            .and_then(|head| head.checked_add(self.last_factor_log_delta.unwrap_or(scale)))
            .is_none()
        {
            return invalid("the scales of the factors overflow the consumed-bit count".into());
        }
        let widest = scale.max(self.last_factor_log_delta.unwrap_or(scale));
        match widest
            .checked_add(super::replicated::MAX_DIAGONAL_HEADROOM)
            .and_then(|k| u32::try_from(k).ok())
        {
            Some(_) => Ok(()),
            None => invalid(format!(
                "a factor scale of 2^{widest} with its headroom does not fit a torus width"
            )),
        }
    }

    /// The levels of the normalized trace that starts the transform at degree `2^log_n`, onto the period its first
    /// factor reads, `None` on the full layout.
    pub(crate) fn trace_levels(&self, log_n: usize) -> Option<Range<usize>> {
        let SlotLayout::Replicated(layout) = self.slot_layout() else {
            return None;
        };
        let period = self.log_slots() + if self.kind == DFTType::Decode { layout.log_r() } else { 0 };
        // The raise has already averaged the highest levels by coefficient selection.
        // Keep the original start even for an empty trace, as it sets the output sparsity.
        Some(period + 1..log_n.saturating_sub(self.projected_trace_levels).max(period + 1))
    }

    /// The chain the compiled matrix evaluates at degree `2^log_n`, replayed without generating any diagonal: the
    /// factors of the schedule, on a replicated layout after the trace and in the order [`Self::with_slot_layout`]
    /// gives, on either layout without the first when it runs on the raise. Each factor consumes the plan's scale, the last
    /// [`Self::with_last_factor_log_delta`]'s.
    fn steps(&self, log_n: usize) -> Vec<DFTStep> {
        let factors: Vec<LinearTransformationLayout> = match self.slot_layout() {
            SlotLayout::Full => {
                let slots = self.factor_slots(log_n);
                let rotations = self.full_rotations(log_n).into_iter().zip(&self.schedule.steps);
                rotations
                    .skip(usize::from(self.first_factor_on_raise))
                    .map(|(rotations, step)| LinearTransformationLayout {
                        galois: rotations.into_iter().map(galois_of_rotation).collect(),
                        slots,
                        strategy: self.factor_strategy(step.giant_step),
                    })
                    .collect()
            }
            SlotLayout::Replicated(layout) => self
                .replicated_factors(layout)
                .into_iter()
                .skip(usize::from(self.first_factor_on_raise))
                .collect(),
        };
        let (scale, last) = (self.coeffs_meta.log_delta(), factors.len().saturating_sub(1));
        let factors = factors.into_iter().enumerate().map(|(i, layout)| DFTStep::Factor {
            layout,
            log_delta: self.last_factor_log_delta.filter(|_| i == last).unwrap_or(scale),
        });
        let trace = self.trace_levels(log_n).map(|levels| DFTStep::Trace { levels });
        trace.into_iter().chain(factors).collect()
    }

    /// The schedule strategy and scale of each factor the generator gives, in evaluation order, the one left to the
    /// raise included: every factor of the schedule on the full layout, and on a replicated layout those
    /// [`Self::with_slot_layout`] orders, the last at [`Self::with_last_factor_log_delta`]'s scale.
    pub(crate) fn factor_encodings(&self) -> Vec<(LinearTransformationStrategy, usize)> {
        let scale = self.coeffs_meta.log_delta();
        let SlotLayout::Replicated(layout) = self.slot_layout() else {
            let steps = self.schedule.steps.iter();
            return steps.map(|step| (self.factor_strategy(step.giant_step), scale)).collect();
        };
        let factors = self.replicated_factors(layout);
        let last = factors.len().saturating_sub(1);
        let log_delta = |i| self.last_factor_log_delta.filter(|_| i == last).unwrap_or(scale);
        factors
            .into_iter()
            .enumerate()
            .map(|(i, f)| (f.strategy, log_delta(i)))
            .collect()
    }

    /// The schedule of each factor of the plan on `layout`, in evaluation order.
    fn replicated_factors(&self, layout: ReplicatedLayout) -> Vec<LinearTransformationLayout> {
        let (k, m, r) = (1usize << self.log_slots(), 1usize << layout.log_k(), 1usize << layout.log_r());
        let fitted = self.fitted_giant_steps;
        let replay = |tile: usize| {
            let maps = self
                .replay_diagonals(0, Some(tile as i64))
                .into_iter()
                .zip(&self.schedule.steps);
            // A first factor on the raise keeps one diagonal per giant step.
            let raised = self.first_factor_on_raise;
            maps.enumerate().map(move |(i, (map, step))| {
                let fitted = fitted && !(raised && i == 0);
                factor_schedule(map.into_keys().map(galois_of_rotation), tile, fitted, Some(step.giant_step))
            })
        };
        let placement = |values: usize, compress| {
            let moves = placement_indexes(values, r, self.placement_factors, compress).into_iter();
            moves.map(move |rotations| factor_schedule(rotations.into_iter().map(galois_of_rotation), values * r, fitted, None))
        };
        match (self.kind, self.placement_factors) {
            (DFTType::Decode, 0) => {
                let offsets = (0..k)
                    .flat_map(|c| gather_offsets(k, r, c))
                    .map(|(_, o)| galois_of_rotation(o as i64));
                vec![factor_schedule(offsets, k * r, fitted, None)]
            }
            // The map from the points reads their first `k` offsets.
            (DFTType::Encode, 0) => vec![factor_schedule((0..k as i64).map(galois_of_rotation), m * r, fitted, None)],
            (DFTType::Decode, _) => placement(k, true).chain(replay(k * r)).collect(),
            (DFTType::Encode, _) => replay(k).chain(placement(m, false)).collect(),
        }
    }

    /// The schedule strategy of a factor with giant step `giant_step`: a direct
    /// factor reads one key per diagonal either way.
    pub(crate) fn factor_strategy(&self, giant_step: usize) -> LinearTransformationStrategy {
        if self.power_of_two_keys && giant_step > 1 {
            LinearTransformationStrategy::BsgsPowersOfTwo { giant_step }
        } else {
            LinearTransformationStrategy::Bsgs { giant_step }
        }
    }

    /// Whether the first factor is left to the modulus raise
    /// ([`Self::with_first_factor_on_raise`]).
    pub fn first_factor_on_raise(&self) -> bool {
        self.first_factor_on_raise
    }

    /// Factors the compiled matrix evaluates: all of them, or all but the
    /// first when it is left to the modulus raise, and the placement factors
    /// of a replicated layout ([`Self::with_placement_factors`]).
    ///
    /// # Panics
    ///
    /// For a count of placement factors that overflows `usize`.
    pub fn num_evaluated_factors(&self) -> usize {
        (self.num_factors() - usize::from(self.first_factor_on_raise))
            .checked_add(self.placement_factors)
            .expect("DFTPlan::num_evaluated_factors: the placement factors overflow the factor count")
    }

    /// Galois elements of the first factor's diagonals, by increasing rotation, on a
    /// ring of degree `2^log_n`: one giant step each when the factor is left to
    /// the modulus raise ([`Self::with_first_factor_on_raise`]).
    pub fn first_factor_galois(&self, log_n: usize) -> Vec<i64> {
        let slots = 1i64 << (self.log_slots() + usize::from(self.is_sparse_repack(log_n)));
        let rotations: BTreeSet<i64> = self.diagonal_rotations(log_n)[0]
            .iter()
            .map(|index| index.rem_euclid(slots))
            .collect();
        rotations.into_iter().map(galois_of_rotation).collect()
    }

    /// The metadata the first factor's diagonals are encoded at, whose width sizes a raise that applies it
    /// ([`Self::with_first_factor_on_raise`]): the plan's on the full layout, and on a replicated layout that of its
    /// generated diagonals, whose budget holds their largest weight, as the compilation encodes them.
    pub(crate) fn first_factor_coeffs_meta(&self) -> CoeffsMeta {
        if self.slot_layout() == SlotLayout::Full {
            return self.coeffs_meta;
        }
        let diagonals = crate::layouts::dft_matrices::ckks_dft_matrices_gen::<f64>(self, 0);
        let (_, log_delta) = self.factor_encodings()[0];
        crate::layouts::replicated::factor_coeffs_meta(&diagonals[0], log_delta, None)
    }

    /// Applies the transform bit-reversed (and expects bit-reversed inputs).
    /// Default `false`.
    pub fn with_bit_reversed(mut self, bit_reversed: bool) -> Self {
        self.bit_reversed = bit_reversed;
        self
    }

    /// Replaces each factor's BSGS width with the structure-aware optimum for
    /// its non-zero diagonals on a degree-`2^log_n` ring.
    ///
    /// This minimizes and balances the backend-independent baby/giant rotation
    /// counts. A backend-specific optimum may differ, so the tuning is explicit
    /// rather than part of [`Self::new`]. Call this after
    /// [`Self::with_bit_reversed`], since bit reversal changes the diagonal
    /// geometry. Sparse repack doubles only the boundary factor (last `Encode`,
    /// first `Decode`). Depths, scale, and budget consumption are unchanged. On a
    /// replicated layout, set before or after [`Self::with_slot_layout`], every
    /// factor fits its giant step to its diagonals when the plan is compiled.
    pub fn with_optimal_bsgs(mut self, log_n: usize) -> Self {
        self.fitted_giant_steps = true;
        if self.slot_layout() != SlotLayout::Full {
            return self;
        }
        let sparse = self.is_sparse_repack(log_n);
        let slots = 1usize << self.log_slots();
        let last_factor = self.num_factors() - 1;
        let giant_steps: Vec<_> = self
            .diagonal_galois(log_n)
            .into_iter()
            .enumerate()
            .map(|(i, galois)| {
                let repack_boundary = match self.kind {
                    DFTType::Encode => i == last_factor,
                    DFTType::Decode => i == 0,
                };
                let factor_slots = if sparse && repack_boundary { slots << 1 } else { slots };
                optimal_bsgs_giant_step(galois, factor_slots)
            })
            .collect();
        for (step, giant_step) in self.schedule.steps.iter_mut().zip(giant_steps) {
            step.giant_step = giant_step;
        }
        // A first factor left to the raise keeps one diagonal per giant step.
        if self.first_factor_on_raise {
            self.schedule.steps[0].giant_step = 1;
        }
        self
    }

    /// Encode (IDFT) or Decode (DFT).
    pub fn kind(&self) -> DFTType {
        self.kind
    }

    /// The factorization schedule, in evaluation order.
    pub fn schedule(&self) -> &FactorSchedule {
        &self.schedule
    }

    /// Post-processing format (canonical on a resolved plan — see the field
    /// docs on the struct).
    pub fn format(&self) -> DFTOutputFormat {
        self.format
    }

    /// Constant the matrix is multiplied by; `None` = `1.0`.
    pub fn scaling(&self) -> Option<f64> {
        self.scaling
    }

    /// Whether the transform is applied bit-reversed.
    pub fn bit_reversed(&self) -> bool {
        self.bit_reversed
    }

    /// Per-factor coefficient metadata (its `log_delta` is the per-factor
    /// scale).
    pub fn coeffs_meta(&self) -> CoeffsMeta {
        self.coeffs_meta
    }

    /// `log2` of the number of complex slots the transform acts on: the sum of
    /// the factorization schedule (total FFT layers).
    pub fn log_slots(&self) -> usize {
        self.schedule.log_slots()
    }

    /// The plan as a ring of degree `2^log_n` resolves it: a `RepackImagAsReal`
    /// plan over every slot is canonicalized to `SplitRealAndImag`, the two
    /// coinciding, so `RepackImagAsReal` is left only to sparse plans.
    pub(crate) fn resolved_at(&self, log_n: usize) -> Self {
        let mut plan = self.clone();
        if plan.format == DFTOutputFormat::RepackImagAsReal && plan.log_slots() >= log_n.saturating_sub(1) {
            plan.format = DFTOutputFormat::SplitRealAndImag;
        }
        plan
    }

    /// Number of factor matrices (the schedule length).
    pub fn num_factors(&self) -> usize {
        self.schedule.num_factors()
    }

    /// `log_budget` bits the transform consumes: one factor scale per
    /// evaluated factor ([`Self::num_evaluated_factors`]), the last at
    /// [`Self::with_last_factor_log_delta`].
    ///
    /// # Panics
    ///
    /// As [`Self::num_evaluated_factors`], for a count of placement factors that overflows `usize`.
    pub fn consumed_bits(&self) -> usize {
        let scale = self.coeffs_meta.log_delta();
        let last = self.last_factor_log_delta.unwrap_or(scale);
        let head = self.num_evaluated_factors().checked_sub(1);
        head.map_or(0, |head| head.saturating_mul(scale).saturating_add(last))
    }

    /// Whether this plan resolves to the sparse `RepackImagAsReal` path on a ring
    /// of degree `2^log_n` (a repack format with `log_slots < log_n − 1`). A dense
    /// `RepackImagAsReal` collapses to `SplitRealAndImag`, so it is **not** sparse.
    /// Matches [`DFTMatrix::is_sparse`] on the compiled matrix.
    pub fn is_sparse_repack(&self, log_n: usize) -> bool {
        self.format == DFTOutputFormat::RepackImagAsReal && self.log_slots() < log_n.saturating_sub(1)
    }

    /// Replays the radix-2 merges of every factor without generating any
    /// diagonal value: per factor, the map from a non-zero diagonal index to
    /// the slot count that diagonal repeats over (its period). With a `tile`, the
    /// merges of `ckks_dft_matrices_gen_blockwise` on tiles of that many slots.
    pub(crate) fn replay_diagonals(&self, log_n: usize, tile: Option<i64>) -> Vec<BTreeMap<i64, usize>> {
        let log_slots = self.log_slots();
        let slots = 1i64 << log_slots;
        let sparse = self.is_sparse_repack(log_n);
        // The factor diagonals live in the `2·slots` working vector on the
        // sparse-repack path, else in `slots`.
        let dslots = if sparse { (slots << 1) as usize } else { slots as usize };

        let mut out = Vec::with_capacity(self.num_factors());
        let mut fft_level = log_slots;
        for (i, m) in self.schedule.steps.iter().map(|s| s.depth).enumerate() {
            // Only the sparse-repack first Decode factor starts from the repack
            // matrix ({0, slots}) and wraps its rotations modulo 2·slots.
            let repack_first = sparse && self.kind == DFTType::Decode && i == 0;
            let merge_n = tile.unwrap_or(if repack_first { slots << 1 } else { slots });
            let mask = merge_n - 1;

            // The identity seed is constant (period 1); the repack seed `(1 | i)`
            // spans the whole doubled working vector.
            let mut map: BTreeMap<i64, usize> = if repack_first {
                BTreeMap::from([(0, dslots), (slots, dslots)])
            } else {
                BTreeMap::from([(0, 1)])
            };
            let mut level = fft_level;
            for _ in 0..m {
                let rot = dft_layer_rotation(self.kind, self.bit_reversed, level, log_slots, mask);
                let layer_period = dft_layer_period(self.bit_reversed, rot, slots as usize);
                let mut next: BTreeMap<i64, usize> = BTreeMap::new();
                for (&d, &period) in &map {
                    let period = period.max(layer_period);
                    for index in dft_layer_spread(d, rot, mask) {
                        let entry = next.entry(index).or_insert(1);
                        *entry = (*entry).max(period);
                    }
                }
                map = next;
                level -= 1;
            }
            // Sparse-repack Encode zeroes the right half of the last factor's
            // diagonals, which breaks any period below the doubled vector.
            if sparse && self.kind == DFTType::Encode && i + 1 == self.num_factors() {
                for period in map.values_mut() {
                    *period = dslots;
                }
            }
            out.push(map);
            fft_level -= m;
        }
        out
    }

    /// Galois elements of the non-zero diagonals of each factor matrix, in evaluation order
    /// (by increasing rotation), **derived without generating
    /// any diagonal value**.
    ///
    /// The radix-2 butterfly merge spreads every diagonal `d` of a factor to
    /// `{d, (d+rot), (d−rot)}` (modulo the factor's slot count) for each merged
    /// FFT layer, where `rot` depends only on the layer level, `kind` and
    /// `bit_reversed` — never on the twiddle values. This replays exactly that
    /// index arithmetic, so it mirrors the diagonals the `layouts::dft_matrices` generator
    /// produces. `log_n` (ring degree exponent) is needed only to decide the
    /// sparse-repack path (which prepends the `{0, slots}` repack diagonals and
    /// widens the first `Decode` factor to `2·slots`).
    ///
    /// Infallible: the full layout's shape is valid by construction ([`Self::new`]). On a replicated layout, the
    /// factors [`Self::with_slot_layout`] orders, whose settings the plan's compilation checks, not this query.
    pub fn diagonal_galois(&self, log_n: usize) -> Vec<Vec<i64>> {
        match self.slot_layout() {
            SlotLayout::Full => self
                .full_rotations(log_n)
                .into_iter()
                .map(|rotations| rotations.into_iter().map(galois_of_rotation).collect())
                .collect(),
            SlotLayout::Replicated(layout) => self.replicated_factors(layout).into_iter().map(|f| f.galois).collect(),
        }
    }

    /// The rotations of [`Self::diagonal_galois`], by increasing value on the full layout, each in its factor's slots
    /// on a replicated layout.
    fn diagonal_rotations(&self, log_n: usize) -> Vec<Vec<i64>> {
        match self.slot_layout() {
            SlotLayout::Full => self.full_rotations(log_n),
            SlotLayout::Replicated(layout) => self
                .replicated_factors(layout)
                .into_iter()
                .map(|f| f.galois.iter().map(|&p| galois_rotation(p, f.slots)).collect())
                .collect(),
        }
    }

    /// [`Self::diagonal_rotations`] of the radix-2 merges of the full layout.
    fn full_rotations(&self, log_n: usize) -> Vec<Vec<i64>> {
        self.replay_diagonals(log_n, None)
            .iter()
            .map(|map| map.keys().copied().collect())
            .collect()
    }

    /// Sparsity of every non-zero diagonal of each factor matrix, in evaluation
    /// order and sorted by rotation like [`Self::diagonal_galois`], **derived
    /// without generating any diagonal value**.
    ///
    /// The value `s` paired with a diagonal means that, encoded on a ring of
    /// degree `2^log_n`, the diagonal's plaintext polynomial is `M(X^(2^s))`
    /// (the [`GLWEPlaintextInfos::log_sparsity`](poulpy_core::layouts::GLWEPlaintextInfos::log_sparsity) convention): the diagonal repeats every
    /// `2^(log_n - 1 - s)` slots and is stored at degree `2^(log_n - s)`;
    /// `0` is a dense diagonal at full packing.
    ///
    /// Derivation. In the natural slot order a radix-2 layer of butterfly width
    /// `m` is the block-diagonal replication of one `m × m` butterfly, so each
    /// of its diagonals (`0`, `+m/2` and `-m/2`, the last two coinciding when
    /// `m` is the slot count) repeats every `m` slots, and the layers of a transform walk
    /// `m = 2, 4, .., slots`. Merging a layer into a factor rotates every
    /// accumulated diagonal by `±m/2`, which keeps its period, multiplies it
    /// slot-wise by a layer diagonal, which yields the larger of the two
    /// periods, and adds the terms landing on one index, which keeps it too.
    /// Every diagonal of a merged factor therefore repeats over the widest
    /// butterfly the factor merges, whichever path built it, so the value is
    /// uniform within a factor; the replay tracks it per index all the same.
    /// The sparse-repack seed `(1 | i)` spans the doubled working vector and
    /// the right-half zeroing of the last `Encode` factor breaks any shorter
    /// period, so those two factors keep only the packing sparsity. A
    /// bit-reversed plan turns the periodicity into a block structure the
    /// polynomial does not see, so each of its layers counts at its full
    /// width: the value is exact on the natural order and a safe lower bound
    /// on the reversed one. The generator stores one period of each diagonal,
    /// so the generated diagonals' lengths
    /// ([`ComplexDiagonals::diagonal_period`](crate::layouts::ComplexDiagonals::diagonal_period))
    /// carry the same value, which is what the encoder stores them at; the
    /// generator's tests pin the replay, the stored lengths and the values
    /// against each other. The
    /// BSGS pre-rotation of a diagonal keeps its period, so the value holds
    /// for the encoded transformation under any strategy.
    ///
    /// # Panics
    ///
    /// On a replicated plan, whose compiled factors (placement, tiles and fitted points) are not the schedule's merges.
    pub fn diagonal_log_sparsity(&self, log_n: usize) -> Vec<Vec<(i64, usize)>> {
        assert!(
            self.slot_layout() == SlotLayout::Full,
            "DFTPlan::diagonal_log_sparsity: a replicated plan's factors are not the schedule's merges"
        );
        self.replay_diagonals(log_n, None)
            .iter()
            .map(|map| {
                map.iter()
                    .map(|(&index, &period)| (galois_of_rotation(index), log_n.saturating_sub(1 + period.ilog2() as usize)))
                    .collect()
            })
            .collect()
    }

    /// The sparsity every diagonal of each factor matrix has, in evaluation
    /// order: the minimum of [`Self::diagonal_log_sparsity`] over the factor,
    /// which is the value to store and prepare the factor's diagonals at.
    ///
    /// # Panics
    ///
    /// On a replicated plan, as [`Self::diagonal_log_sparsity`].
    pub fn factor_log_sparsity(&self, log_n: usize) -> Vec<usize> {
        self.diagonal_log_sparsity(log_n)
            .iter()
            .map(|factor| factor.iter().map(|&(_, s)| s).min().unwrap_or(0))
            .collect()
    }

    /// Number of non-zero diagonals of each factor matrix, in evaluation order
    /// (the per-factor lengths of [`diagonal_galois`](Self::diagonal_galois)).
    pub fn num_diagonals(&self, log_n: usize) -> Vec<usize> {
        self.diagonal_rotations(log_n).iter().map(Vec::len).collect()
    }

    /// Distinct Galois elements whose automorphism keys evaluating this transform
    /// requires, on a ring of degree `2^log_n` with the given `cyclotomic_order`.
    ///
    /// Derived from the per-factor [`diagonal_galois`](Self::diagonal_galois) and
    /// per-factor BSGS `giant_steps` (plus the `slots` repack rotation on the
    /// sparse path, and the trace of a replicated layout), without generating any
    /// diagonal. Equals [`DFTMatrix::galois_elements`] on the compiled matrix, but
    /// for the trace. The conjugation key used by the split forward transform is
    /// separate and not included here.
    ///
    /// Infallible: the full layout's shape is valid by construction ([`Self::new`]); the replicated settings are
    /// checked when the plan is compiled, not by this query.
    pub fn galois_elements(&self, log_n: usize, cyclotomic_order: i64) -> Vec<i64> {
        let mut set: BTreeSet<i64> = self
            .galois_elements_per_factor(log_n, cyclotomic_order)
            .into_iter()
            .flatten()
            .collect();
        let trace = self.trace_levels(log_n).into_iter().flatten();
        set.extend(trace.map(|level| trace_galois_element(level, cyclotomic_order)));
        if self.is_sparse_repack(log_n) {
            set.insert(galois_element(1i64 << self.log_slots(), cyclotomic_order));
        }
        // Defensive: the identity automorphism is never key-switched.
        set.remove(&galois_element(0, cyclotomic_order));
        set.into_iter().collect()
    }

    /// The Galois elements of each factor, in evaluation order, none for a first factor left to the
    /// modulus raise, which rotates with keys of its own.
    ///
    /// Their union is [`Self::galois_elements`] less the repack rotation of the
    /// sparse path and the trace of a replicated layout, which belong to no factor.
    /// An element can serve several factors.
    pub fn galois_elements_per_factor(&self, log_n: usize, cyclotomic_order: i64) -> Vec<Vec<i64>> {
        let identity = galois_element(0, cyclotomic_order);
        let raised = (0..usize::from(self.first_factor_on_raise)).map(|_| Vec::new());
        let factors = self.steps(log_n).into_iter().filter_map(|step| match step {
            DFTStep::Factor { layout, .. } => {
                let mut set: BTreeSet<i64> = layout.index().galois_elements(cyclotomic_order).into_iter().collect();
                set.remove(&identity);
                Some(set.into_iter().collect())
            }
            DFTStep::Trace { .. } => None,
        });
        raised.chain(factors).collect()
    }

    /// Every rotation key of this transform, by Galois element, with the bits between the
    /// transform's input and the widest ciphertext the key switches: the trace of a replicated
    /// layout switches the input, each factor starts the scales of those before it down, its
    /// baby rotations switch there, and its giant rotations switch the product, one factor scale
    /// lower. The repack rotation of the sparse path switches what the factors leave.
    pub(crate) fn key_offsets(&self, log_n: usize, cyclotomic_order: i64) -> BTreeMap<i64, usize> {
        let (mut offsets, mut below) = (BTreeMap::new(), 0);
        for step in self.steps(log_n) {
            match step {
                DFTStep::Trace { levels } => {
                    for level in levels {
                        charge_key(&mut offsets, trace_galois_element(level, cyclotomic_order), below);
                    }
                }
                DFTStep::Factor { layout, log_delta } => {
                    charge_factor_keys(&mut offsets, &layout.index(), below, log_delta, cyclotomic_order);
                    below += log_delta;
                }
            }
        }
        if self.is_sparse_repack(log_n) {
            charge_key(
                &mut offsets,
                galois_element(1i64 << self.log_slots(), cyclotomic_order),
                below,
            );
        }
        offsets.remove(&galois_element(0, cyclotomic_order));
        offsets
    }

    /// The slots the factor diagonals, hence the BSGS schedules, live in: the `2·slots` working
    /// ring on the sparse path, else `slots`.
    fn factor_slots(&self, log_n: usize) -> usize {
        let slots = 1usize << self.log_slots();
        if self.is_sparse_repack(log_n) { slots << 1 } else { slots }
    }

    /// The Galois elements of the last factor composed with a map of `slots` slots, which
    /// [`ComplexDiagonals::compose`](crate::layouts::ComplexDiagonals::compose) retiles at the
    /// wider of the two tiles, its diagonal indexes kept: the keys of the folded factors of
    /// [`CIConversion::Folded`](crate::layouts::CIConversion::Folded), whose maps are the last
    /// factor times diagonals of `slots` slots, none of them zero.
    pub(crate) fn last_factor_galois_elements_at(&self, log_n: usize, slots: usize, cyclotomic_order: i64) -> Vec<i64> {
        let mut set: BTreeSet<i64> = self
            .last_factor_schedule_at(log_n, slots)
            .galois_elements(cyclotomic_order)
            .into_iter()
            .collect();
        set.remove(&galois_element(0, cyclotomic_order));
        set.into_iter().collect()
    }

    /// [`Self::key_offsets`] of the folded factors of
    /// [`Self::last_factor_galois_elements_at`], which run where the last factor would.
    pub(crate) fn last_factor_key_offsets_at(&self, log_n: usize, slots: usize, cyclotomic_order: i64) -> BTreeMap<i64, usize> {
        let scale = self.coeffs_meta.log_delta();
        let below = (self.num_evaluated_factors() - 1) * scale;
        let mut offsets = BTreeMap::new();
        let schedule = self.last_factor_schedule_at(log_n, slots);
        charge_factor_keys(&mut offsets, &schedule, below, scale, cyclotomic_order);
        offsets.remove(&galois_element(0, cyclotomic_order));
        offsets
    }

    fn last_factor_schedule_at(&self, log_n: usize, slots: usize) -> LinearTransformationPlan {
        let tile = self.factor_slots(log_n).max(slots);
        let last = self
            .diagonal_rotations(log_n)
            .pop()
            .expect("a DFT plan has at least one factor");
        let step = self.schedule.steps.last().expect("a DFT plan has at least one factor");
        LinearTransformationLayout {
            galois: last
                .into_iter()
                .map(|index| index.rem_euclid(tile as i64))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(galois_of_rotation)
                .collect(),
            slots: tile,
            strategy: self.factor_strategy(step.giant_step),
        }
        .index()
    }
}

/// A step of the chain a [`DFTPlan`] evaluates ([`DFTPlan::steps`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum DFTStep {
    /// The normalized trace over `levels`.
    Trace { levels: Range<usize> },
    /// A factor of the schedule `layout`, which consumes `log_delta` bits.
    Factor {
        layout: LinearTransformationLayout,
        log_delta: usize,
    },
}

/// The Galois element of the level `level` of a normalized trace.
pub(crate) fn trace_galois_element(level: usize, cyclotomic_order: i64) -> i64 {
    galois_element(1 << (level - 1), cyclotomic_order)
}

/// `below` bits for the key `p`, unless a wider use already took less.
pub(crate) fn charge_key(offsets: &mut BTreeMap<i64, usize>, p: i64, below: usize) {
    offsets.entry(p).and_modify(|seen| *seen = below.min(*seen)).or_insert(below);
}

/// The keys of a factor starting `below` bits down, with a product of `scale` bits between its
/// baby and its giant rotations.
pub(crate) fn charge_factor_keys(
    offsets: &mut BTreeMap<i64, usize>,
    schedule: &LinearTransformationPlan,
    below: usize,
    scale: usize,
    cyclotomic_order: i64,
) {
    let babies = schedule.baby_galois.iter().copied();
    for p in schedule.rotations.galois_elements(babies, [], cyclotomic_order) {
        charge_key(offsets, p, below);
    }
    let giants = schedule.giant_galois.iter().copied();
    for p in schedule.rotations.galois_elements([], giants, cyclotomic_order) {
        charge_key(offsets, p, below + scale);
    }
}

/// The factor operands shared by every [`DFTMatrix`] variant: the per-factor
/// right operands (one [`DFTPlan`] factor each), in evaluation order, plus the
/// resolved plan they were generated from.
///
/// Generic over the factor representation `R`: an unprepared
/// [`LinearTransformation`] whose plaintext diagonals are materialized on the fly
/// at eval time (the default — host-resident, streamed) or a prepared
/// [`LinearTransformationPrepared`] keeping the convolution-domain diagonals
/// resident ([`DFTMatrixPrepared`]). See [`DFTMatrix`].
pub struct DFTMatrixFactors<BE: Backend, R = LinearTransformation<CKKSPlaintextOwned<BE>>> {
    /// The resolved parameters this matrix was generated from (canonical
    /// `format`, populated `factor_log_delta`).
    pub plan: DFTPlan,
    /// Per-factor right operands, one per factor matrix, in evaluation order.
    pub(crate) factors: Vec<R>,
    /// The schedule of each factor, read from `factors` once they are final, for every later evaluation and query.
    plans: Vec<LinearTransformationPlan>,
    _backend: core::marker::PhantomData<BE>,
}

impl<BE: Backend, P> DFTMatrixFactors<BE, LinearTransformation<P>> {
    pub(crate) fn new(plan: DFTPlan, factors: Vec<LinearTransformation<P>>) -> Self {
        Self {
            plan,
            plans: factors.iter().map(LinearTransformation::index).collect(),
            factors,
            _backend: core::marker::PhantomData,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Transform-direction marker: homomorphic encoding (`CoeffsToSlots`, the IDFT).
pub struct Encode;
/// Transform-direction marker: homomorphic decoding (`SlotsToCoeffs`, the DFT).
pub struct Decode;
impl sealed::Sealed for Encode {}
impl sealed::Sealed for Decode {}

/// Compile-time transform direction carried in a [`DFTMatrix`] type parameter.
/// Implemented by [`Encode`] / [`Decode`]; sealed.
pub trait DftDirection: sealed::Sealed {
    /// The runtime [`DFTType`] this marker stands for.
    const KIND: DFTType;
}
impl DftDirection for Encode {
    const KIND: DFTType = DFTType::Encode;
}
impl DftDirection for Decode {
    const KIND: DFTType = DFTType::Decode;
}

/// Output-format marker: regular complex transform ([`DFTOutputFormat::Standard`]).
pub struct Standard;
/// Output-format marker: real/imag split ([`DFTOutputFormat::SplitRealAndImag`]).
pub struct Split;
/// Output-format marker: sparse `RepackImagAsReal` (imag repacked into the right
/// half).
pub struct Repack;
impl sealed::Sealed for Standard {}
impl sealed::Sealed for Split {}
impl sealed::Sealed for Repack {}

/// Compile-time output format carried in a [`DFTMatrix`] type parameter.
/// Implemented by [`Standard`] / [`Split`] / [`Repack`]; sealed.
pub trait DftFormat: sealed::Sealed {
    /// The runtime [`DFTOutputFormat`] this marker stands for.
    const FORMAT: DFTOutputFormat;
}
impl DftFormat for Standard {
    const FORMAT: DFTOutputFormat = DFTOutputFormat::Standard;
}
impl DftFormat for Split {
    const FORMAT: DFTOutputFormat = DFTOutputFormat::SplitRealAndImag;
}
impl DftFormat for Repack {
    const FORMAT: DFTOutputFormat = DFTOutputFormat::RepackImagAsReal;
}

/// A generated, ready-to-evaluate homomorphic (I)DFT, carrying its transform
/// **direction** `Dir` ([`Encode`]/[`Decode`]) and output **format** `Fmt`
/// ([`Standard`]/[`Split`]/[`Repack`]) as compile-time type-state, and generic
/// over the factor representation `R`.
///
/// Because direction and format live in the type, the evaluation entry points
/// require the exact matrix — e.g. [`ckks_coeffs_to_slots_repack`] only accepts a
/// `DFTMatrix<BE, Encode, Repack, R>` — so a direction/format mismatch is a
/// **compile error** rather than a runtime check. The single runtime resolution
/// (the dense-`RepackImagAsReal`≡`Split` rule, which depends on `log_slots` vs
/// `log_n`) happens once, when [`ckks_dft_matrix_new`] establishes the markers
/// (it errors if `Repack` is requested for dense parameters).
///
/// `R` selects how each factor's RHS is stored, trading memory for compute: the
/// default keeps unprepared plaintext diagonals ([`LinearTransformation`]) and
/// materializes them per factor at eval time (minimal resident memory); the
/// prepared alias [`DFTMatrixPrepared`] keeps the convolution-domain diagonals
/// resident. Build via [`ckks_dft_matrix_new`], then optionally prepare into a
/// [`DFTMatrixPrepared`] with [`ckks_dft_matrix_prepare`]. The required Galois keys are reported by
/// `galois_elements`.
///
/// [`ckks_dft_matrix_new`]: crate::reference::dft::ckks_dft_matrix_new_reference
/// [`ckks_dft_matrix_prepare`]: crate::api::CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepare
/// [`ckks_coeffs_to_slots_repack`]: crate::api::CKKSDFTOps::ckks_coeffs_to_slots_repack
pub struct DFTMatrix<BE: Backend, Dir, Fmt, R = LinearTransformation<CKKSPlaintextOwned<BE>>> {
    pub(crate) inner: DFTMatrixFactors<BE, R>,
    _marker: PhantomData<(Dir, Fmt)>,
}

/// The factors a homomorphic DFT evaluates, from a compiled matrix or a view of one.
pub trait CKKSDFTFactors<BE: Backend, Dir, Fmt> {
    /// The operand each factor multiplies by. The DFT evaluation takes no tensor key, so a factor of ciphertext diagonals
    /// refuses with `MissingRelinearizationKey`.
    type Diagonal: GLWEDiagonalProd<BE> + LtDiagonalMeta + GLWEInfos;

    /// The resolved plan the factors were generated from.
    fn dft_plan(&self) -> &DFTPlan;

    /// The factors, in evaluation order.
    fn factors<'a>(&'a self) -> impl Iterator<Item = &'a LinearTransformation<Self::Diagonal>>
    where
        BE: 'a,
        Dir: 'a,
        Fmt: 'a;

    /// The BSGS schedule of each of [`Self::factors`], its [`index`](LinearTransformation::index), in the same order,
    /// kept so that a query or a key check builds none. The evaluation refuses with `InvalidOperand` on another number
    /// of schedules than of factors or another schedule than a factor's index, and its query panics on another number.
    fn factor_plans(&self) -> &[LinearTransformationPlan];

    /// Scale bits the chain lifts its input by, after its checks: the S2C guard and working bits of a bootstrap run on a
    /// replicated layout, which the input's allocation holds.
    fn input_lift(&self) -> usize {
        0
    }

    /// Labels the output of the transform a bootstrap step ran.
    fn stamp_transform_output<C: SetCKKSInfos>(&self, _ct: &mut C) {}
}

impl<BE: Backend, Dir, Fmt, P> CKKSDFTFactors<BE, Dir, Fmt> for DFTMatrix<BE, Dir, Fmt, LinearTransformation<P>>
where
    P: GLWEDiagonalProd<BE> + LtDiagonalMeta + GLWEInfos,
{
    type Diagonal = P;

    fn dft_plan(&self) -> &DFTPlan {
        self.plan()
    }

    fn factors<'a>(&'a self) -> impl Iterator<Item = &'a LinearTransformation<P>>
    where
        BE: 'a,
        Dir: 'a,
        Fmt: 'a,
    {
        self.factor_operands().iter()
    }

    fn factor_plans(&self) -> &[LinearTransformationPlan] {
        &self.inner.plans
    }
}

/// The factors of a matrix short of the last one, from [`DFTMatrix::head`].
pub struct HeadFactors<'a, D> {
    dft: &'a D,
}

// The format of a matrix reads on its output, and a head stops short of it: an unsplit chain, which reads as `Standard`.
impl<BE: Backend, Dir, Fmt, P> CKKSDFTFactors<BE, Dir, Standard>
    for HeadFactors<'_, DFTMatrix<BE, Dir, Fmt, LinearTransformation<P>>>
where
    P: GLWEDiagonalProd<BE> + LtDiagonalMeta + GLWEInfos,
{
    type Diagonal = P;

    fn dft_plan(&self) -> &DFTPlan {
        self.dft.plan()
    }

    fn factors<'a>(&'a self) -> impl Iterator<Item = &'a LinearTransformation<P>>
    where
        BE: 'a,
        Dir: 'a,
        Standard: 'a,
    {
        self.dft
            .factor_operands()
            .split_last()
            .map_or(&[][..], |(_, head)| head)
            .iter()
    }

    fn factor_plans(&self) -> &[LinearTransformationPlan] {
        self.dft.factor_plans().split_last().map_or(&[][..], |(_, head)| head)
    }
}

/// Prepared (resident-RHS) [`DFTMatrix`]: each factor's diagonals are kept in the
/// convolution domain ([`LinearTransformationPrepared`]) rather than materialized
/// per factor, trading resident memory for faster repeated evaluation. Preserves
/// the `Dir`/`Fmt` type-state of the matrix it was prepared from. Allocated by
/// [`CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepared_alloc_from_infos`](crate::api::CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepared_alloc_from_infos)
/// and filled from a [`DFTMatrix`] by
/// [`CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepare`](crate::api::CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepare).
pub type DFTMatrixPrepared<BE, Dir, Fmt> = DFTMatrix<BE, Dir, Fmt, LinearTransformationPrepared<BE>>;

// On the reference, not the matrix: a matrix keeps one format, so the free `Fmt` of `ckks_dft_matrix_eval_assign` infers.
impl<BE: Backend> CKKSDFTFactors<BE, Encode, Standard> for &DFTMatrixPrepared<BE, Encode, Split> {
    type Diagonal = <DFTMatrixPrepared<BE, Encode, Split> as CKKSDFTFactors<BE, Encode, Split>>::Diagonal;

    fn dft_plan(&self) -> &DFTPlan {
        (**self).dft_plan()
    }

    fn factors<'a>(&'a self) -> impl Iterator<Item = &'a LinearTransformation<Self::Diagonal>>
    where
        BE: 'a,
        Encode: 'a,
        Standard: 'a,
    {
        (**self).factors()
    }

    fn factor_plans(&self) -> &[LinearTransformationPlan] {
        (**self).factor_plans()
    }
}

impl<BE: Backend, Dir, Fmt, R> DFTMatrix<BE, Dir, Fmt, R> {
    /// Wraps factor operands into the typed matrix. Internal: the caller asserts
    /// the `Dir`/`Fmt` markers describe the resolved plan (see
    /// `ckks_dft_matrix_new`, which validates this at construction).
    pub(crate) fn from_factors(inner: DFTMatrixFactors<BE, R>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    /// The resolved plan (canonical `format`, populated `factor_log_delta`).
    pub fn plan(&self) -> &DFTPlan {
        &self.inner.plan
    }

    /// The per-factor right operands, in evaluation order.
    pub fn factor_operands(&self) -> &[R] {
        &self.inner.factors
    }

    /// The factors of this matrix short of the last one, for a caller that runs that factor in another form, such as a
    /// [`MergedS2CFactorPrepared`](crate::layouts::MergedS2CFactorPrepared).
    pub fn head(&self) -> HeadFactors<'_, Self> {
        HeadFactors { dft: self }
    }

    /// Replaces the factor representation, preserving the resolved plan and markers.
    /// Checks factor count, diagonal layouts, encoded widths, slot kinds and that no
    /// diagonal is repeated. Callers must preserve the diagonal values.
    pub fn try_with_factor_operands<P>(
        &self,
        module: &Module<BE>,
        factors: Vec<LinearTransformation<P>>,
    ) -> crate::CKKSResult<DFTMatrix<BE, Dir, Fmt, LinearTransformation<P>>>
    where
        P: GLWEInfos + IntPolyInfos + crate::api::LtDiagonalMeta,
    {
        check_factor_operands("try_with_factor_operands", module, self.plan(), &factors)?;
        Ok(DFTMatrix::from_factors(DFTMatrixFactors::new(self.plan().clone(), factors)))
    }

    /// Number of factor matrices (one linear transformation each).
    pub fn num_factors(&self) -> usize {
        self.inner.factors.len()
    }

    /// `log_budget` bits consumed per factor (the per-factor plaintext `log_delta`).
    pub fn meta(&self) -> GLWEPlaintextMeta {
        self.inner.plan.coeffs_meta.meta
    }

    /// Total `log_budget` bits the whole transform consumes ([`DFTPlan::consumed_bits`]). The input ciphertext must
    /// have at least this much.
    pub fn consumed_bits(&self) -> usize {
        self.plan().consumed_bits()
    }
}

impl<BE: Backend, Dir, Fmt, P> DFTMatrix<BE, Dir, Fmt, LinearTransformation<P>> {
    /// The first factor when `first` asks for it, and the matrix of the factors left once it and, when `last` asks for
    /// it, the last one are taken out: the factors a bootstrap evaluates outside the matrix.
    /// Both passes of a split raise count as one logical factor.
    pub(crate) fn split_off(
        self,
        logical: &DFTPlan,
        last: bool,
        log_group_size: usize,
    ) -> (Option<super::ModRaiseFirstFactor<P>>, Self) {
        let DFTMatrixFactors {
            mut plan, mut factors, ..
        } = self.inner;
        if last {
            factors.pop();
        }
        let head = logical.first_factor_on_raise().then(|| {
            let prefix = plan.split_raise.then(|| factors.remove(0));
            if plan.split_raise {
                plan.schedule.clone_from(&logical.schedule);
                plan.split_raise = false;
            }
            super::ModRaiseFirstFactor {
                prefix,
                switching: factors.remove(0),
                log_group_size,
            }
        });
        (head, Self::from_factors(DFTMatrixFactors::new(plan, factors)))
    }
}

impl<BE: Backend, Dir: DftDirection, Fmt: DftFormat, P> DFTMatrix<BE, Dir, Fmt, LinearTransformation<P>>
where
    P: GLWEInfos + IntPolyInfos + crate::api::LtDiagonalMeta,
{
    /// Builds a typed matrix from a resolved plan and its factors in evaluation order.
    /// Checks direction, format, ring capacity, factor count, diagonal layouts,
    /// encoded widths, slot kinds and that no diagonal is repeated.
    /// The caller must supply the diagonal values described by the plan.
    pub fn try_from_factor_operands(
        module: &Module<BE>,
        plan: DFTPlan,
        factors: Vec<LinearTransformation<P>>,
    ) -> crate::CKKSResult<Self> {
        const OP: &str = "try_from_factor_operands";
        crate::ckks_ensure_operand!(OP, plan.kind() == Dir::KIND, "DFT direction does not match its marker");
        crate::ckks_ensure_operand!(OP, plan.format() == Fmt::FORMAT, "DFT format does not match its marker");
        check_factor_operands(OP, module, &plan, &factors)?;
        Ok(Self::from_factors(DFTMatrixFactors::new(plan, factors)))
    }
}

/// `InvalidPlan` for a transform whose slots, with their period on a replicated layout, a ring of degree `2^log_n` does
/// not hold, and for a dense `RepackImagAsReal` plan.
pub(crate) fn check_dft_fits(plan: &DFTPlan, log_n: usize) -> crate::CKKSResult<()> {
    let invalid = |reason: String| -> crate::CKKSResult<()> {
        Err(crate::CKKSCompositionError::InvalidPlan { plan: "DFTPlan", reason }.into())
    };
    let log_slots = match plan.slot_layout() {
        SlotLayout::Full => plan.log_slots(),
        SlotLayout::Replicated(layout) => layout.log_k() + layout.log_r(),
    };
    if log_slots >= log_n {
        return invalid(format!(
            "DFT has 2^{log_slots} slots, but a degree-2^{log_n} CKKS ring supports at most 2^{} slots",
            log_n.saturating_sub(1)
        ));
    }
    if plan.format() == DFTOutputFormat::RepackImagAsReal && plan.log_slots() + 1 >= log_n {
        return invalid("dense DFT requires Split instead of Repack".into());
    }
    Ok(())
}

/// `InvalidOperand` for `op` unless `factors` are the evaluated factors of `plan` on `module`, after `plan`'s own
/// checks and fit: each diagonal at the plan's width and scale on the full layout, and on a replicated layout at the
/// scale of its factor, the factor's diagonals sharing one width within the headroom a factor encoding takes.
fn check_factor_operands<BE: Backend, P: GLWEInfos + IntPolyInfos + crate::api::LtDiagonalMeta>(
    op: &'static str,
    module: &Module<BE>,
    plan: &DFTPlan,
    factors: &[LinearTransformation<P>],
) -> crate::CKKSResult<()> {
    plan.check_slot_layout()?;
    check_dft_fits(plan, module.log_n())?;
    crate::ckks_ensure_operand!(
        op,
        factors.len() == plan.num_evaluated_factors(),
        "DFT factor count does not match its plan"
    );
    // The factors a matrix holds, the one left to the raise apart.
    let scales: Vec<usize> = plan
        .factor_encodings()
        .into_iter()
        .skip(usize::from(plan.first_factor_on_raise()))
        .map(|(_, log_delta)| log_delta)
        .collect();
    let mut base2k = None;
    for (index, factor) in factors.iter().enumerate() {
        let first = factor.first_diagonal_plaintext();
        crate::ckks_ensure_operand!(op, first.is_some(), "DFT factor has no diagonals");
        let first = first.unwrap();
        let n = first.n().as_usize();
        crate::ckks_ensure_operand!(
            op,
            n.is_power_of_two() && n <= module.n(),
            "DFT diagonal degree does not embed in the module"
        );
        let expected_base2k = *base2k.get_or_insert(first.base2k());
        // Preparation allocates one slot per (giant, baby) pair, so a repeated
        // pair would overwrite the diagonal prepared before it.
        let mut entries = BTreeSet::new();
        for giant in &factor.giant_steps {
            for diagonal in &giant.diagonals {
                let pt = &diagonal.plaintext;
                crate::ckks_ensure_operand!(
                    op,
                    factor.baby_galois.contains(&diagonal.baby_galois),
                    "DFT diagonal has no baby step"
                );
                crate::ckks_ensure_operand!(
                    op,
                    entries.insert((giant.galois, diagonal.baby_galois)),
                    "DFT factor repeats the diagonal (giant Galois element {}, baby {})",
                    giant.galois,
                    diagonal.baby_galois
                );
                let encoding = match plan.slot_layout() {
                    SlotLayout::Full => pt.k() <= plan.coeffs_meta().k && pt.lt_log_scale() == plan.coeffs_meta().log_delta(),
                    SlotLayout::Replicated(_) => scales.get(index).is_some_and(|&log_delta| {
                        pt.k() == first.k()
                            && pt.lt_log_scale() == log_delta
                            && pt.k().as_usize() <= log_delta + super::replicated::MAX_DIAGONAL_HEADROOM
                    }),
                };
                crate::ckks_ensure_operand!(
                    op,
                    pt.n() == first.n() && pt.rank().as_usize() == 0 && pt.base2k() == expected_base2k && encoding,
                    "DFT diagonal layout does not match its plan"
                );
                // Preparation stores `size()` whole limbs and reports their full bit width.
                // Preserve the exact encoded width so convolution offsets cannot change.
                crate::ckks_ensure_operand!(
                    op,
                    pt.encoded_k().as_usize() == pt.size() * expected_base2k.as_usize(),
                    "DFT diagonal is encoded across {} bits but its precision {} selects {} limbs",
                    pt.encoded_k().as_usize(),
                    pt.k().as_usize(),
                    pt.size()
                );
                crate::ckks_ensure_operand!(
                    op,
                    pt.encoded_k() == first.encoded_k() && pt.lt_slots() == first.lt_slots(),
                    "DFT factor diagonals do not share one encoded width and slot kind"
                );
            }
        }
    }
    Ok(())
}

impl<BE: Backend, Dir, Fmt: DftFormat, R> DFTMatrix<BE, Dir, Fmt, R> {
    /// Whether this is the sparse `RepackImagAsReal` path (needs the `slots`
    /// repack rotation and updates `log_sparsity`). A compile-time property of the
    /// `Fmt` type-state.
    pub fn is_sparse(&self) -> bool {
        Fmt::FORMAT == DFTOutputFormat::RepackImagAsReal
    }
}

/// The last factor `M` of the transform `plan` describes at degree `2^log_n`,
/// left-multiplied by each map of `scales` and encoded as that factor is: the
/// factors `scale·M`, for a slot-wise product folded into it, in a matrix of
/// `plan` to prepare as the others. `plan` is a resolved plan, such as the one a
/// [`DFTMatrix`] stores.
pub(crate) fn ckks_scaled_last_factors<BE, F>(
    module: &Module<BE>,
    base2k: Base2K,
    plan: &DFTPlan,
    log_n: usize,
    scales: &[crate::layouts::ComplexDiagonals<F>],
    scratch: &mut ScratchArena<'_, BE>,
) -> crate::CKKSResult<DFTMatrix<BE, crate::layouts::Encode, crate::layouts::Split>>
where
    BE: Backend,
    Module<BE>: crate::api::CKKSEncodingOps<BE, F>,
    F: crate::layouts::DftScalar + crate::api::CKKSEncodingScalar,
{
    let last = crate::layouts::dft_matrices::ckks_dft_matrices_gen::<F>(plan, log_n)
        .pop()
        .expect("a DFT plan has at least one factor");
    let strategy = plan.factor_strategy(
        plan.schedule
            .steps
            .last()
            .expect("a DFT plan has at least one factor")
            .giant_step,
    );
    let factors = scales
        .iter()
        .map(|scale| {
            crate::encoding::ckks_linear_transformation_encode_from_diagonals::<BE, F, poulpy_hal::layouts::Standard>(
                module,
                base2k,
                plan.coeffs_meta,
                &scale.compose(&last),
                strategy,
                false,
                scratch,
            )
        })
        .collect::<core::result::Result<Vec<_>, ::anyhow::Error>>()
        .map_err(crate::CKKSError::from)?;
    Ok(DFTMatrix::from_factors(DFTMatrixFactors::new(plan.clone(), factors)))
}

/// The bits above the binary point of a modulus at most `max`: `ceil(log2(max))`, read from the exponent and the
/// mantissa so that no logarithm rounds and no cast overflows.
pub(crate) fn integer_bits<F: DftScalar>(max: F) -> usize {
    max.to_f64().filter(|&max| max > 1.0).map_or(0, |max| {
        let bits = max.to_bits();
        let floor = ((bits >> 52) & 0x7ff) as usize - 1023;
        floor + usize::from(bits & ((1 << 52) - 1) != 0)
    })
}

/// The integer bits of the largest entry [`ckks_block_scaled_last_factor`] encodes, and so the widest factor its
/// scratch query covers.
pub(crate) const BLOCK_SCALED_INTEGER_BITS: usize = 63;

/// The budget of a factor of entries of at most [`BLOCK_SCALED_INTEGER_BITS`] integer bits: a sign bit, those bits,
/// and one bit for what the rounding of the largest entry carries.
pub(crate) const BLOCK_SCALED_MAX_BUDGET: usize = 2 + BLOCK_SCALED_INTEGER_BITS;

/// The last factor of the transform `plan` describes at degree `2^log_n`, with the columns of block `B` scaled on the
/// left by the slots `values[B]` as [`block_scaled`] does, encoded at scale `2^log_delta`, in a matrix of `plan` to
/// prepare as the others. The factor keeps the rotations of the plan. `plan` is a resolved plan, such as the one a
/// [`DFTMatrix`] stores. `InvalidOperand` for `op` when an entry has more than [`BLOCK_SCALED_INTEGER_BITS`] integer
/// bits, before the encoding.
#[expect(
    clippy::too_many_arguments,
    reason = "the factor takes its op, its plan, its degree, its values and its scale beside the module and the arena"
)]
pub(crate) fn ckks_block_scaled_last_factor<BE, F>(
    op: &'static str,
    module: &Module<BE>,
    base2k: poulpy_core::layouts::Base2K,
    plan: &DFTPlan,
    log_n: usize,
    values: &[(Vec<F>, Vec<F>)],
    log_delta: usize,
    scratch: &mut poulpy_hal::layouts::ScratchArena<'_, BE>,
) -> crate::CKKSResult<DFTMatrix<BE, crate::layouts::Decode, crate::layouts::Split>>
where
    BE: Backend,
    Module<BE>: crate::api::CKKSEncodingOps<BE, F>,
    F: crate::layouts::DftScalar + crate::api::CKKSEncodingScalar,
{
    let last = crate::layouts::dft_matrices::ckks_dft_matrices_gen::<F>(plan, log_n)
        .pop()
        .expect("a DFT plan has at least one factor");
    let merged = block_scaled(&last, values);
    let step = plan.schedule.steps.last().expect("a DFT plan has at least one factor");
    let max = merged
        .galois()
        .iter()
        .flat_map(|&d| [merged.re.get(d), merged.im.get(d)])
        .flatten()
        .flatten()
        .fold(F::one(), |m, v| m.max(v.abs()));
    let integer = integer_bits(max);
    crate::ckks_ensure_operand!(
        op,
        integer <= BLOCK_SCALED_INTEGER_BITS,
        "an entry of the factor exceeds 2^63"
    );
    // A sign bit, the integer bits of the largest entry, and one bit for what its rounding carries.
    let budget = 2 + integer;
    let coeffs_meta = CoeffsMeta {
        fewest_limbs: plan.coeffs_meta.fewest_limbs,
        ..CoeffsMeta::from_delta_budget(log_delta, budget)
    };
    let factor = crate::encoding::ckks_linear_transformation_encode_from_diagonals::<BE, F, poulpy_hal::layouts::Standard>(
        module,
        base2k,
        coeffs_meta,
        &merged,
        plan.factor_strategy(step.giant_step),
        false,
        scratch,
    )
    .map_err(crate::CKKSError::from)?;
    let mut plan = plan.clone();
    plan.coeffs_meta = coeffs_meta;
    Ok(DFTMatrix::from_factors(DFTMatrixFactors::new(plan, vec![factor])))
}

/// The diagonals of `last`, a factor of `slots` slots, with the columns of block `B` scaled on the left by the slots
/// `values[B]`: `M[j][c]` becomes `values[c / m][j]·M[j][c]` for blocks of `m` columns. The diagonals keep their
/// Galois elements, so the factor keeps its keys.
fn block_scaled<F: DftScalar>(
    last: &crate::layouts::ComplexDiagonals<F>,
    values: &[(Vec<F>, Vec<F>)],
) -> crate::layouts::ComplexDiagonals<F> {
    use poulpy_core::layouts::Diagonals;

    let slots = last.slots();
    let m = slots / values.len();
    let mut scaled = crate::layouts::ComplexDiagonals::new(Diagonals::new(slots), Diagonals::new(slots));
    for d in last.galois() {
        let shift = galois_rotation(d, slots) as usize;
        let (last_re, last_im) = (last.re.get(d), last.im.get(d));
        let at = |part: Option<&Vec<F>>, j: usize| part.map_or(F::zero(), |v| v[j % v.len()]);
        let (mut re, mut im) = (Vec::with_capacity(slots), Vec::with_capacity(slots));
        for j in 0..slots {
            let (scale_re, scale_im) = &values[(j + shift) % slots / m];
            let (a, b, c, e) = (at(last_re, j), at(last_im, j), scale_re[j], scale_im[j]);
            re.push(a * c - b * e);
            im.push(a * e + b * c);
        }
        scaled.re.set(d, re);
        scaled.im.set(d, im);
    }
    scaled
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_core::layouts::PlainRing;
    use poulpy_core::layouts::galois_is_identity;

    fn plan(kind: DFTType, depths: &[usize], format: DFTOutputFormat) -> DFTPlan {
        DFTPlan::new(
            kind,
            depths.iter().map(|&depth| (depth, 1)).collect::<Vec<_>>(),
            format,
            CoeffsMeta::from_delta_budget(30, 2),
        )
        .unwrap()
    }

    /// The keys of the last factor composed with a map of the full slots, as the folded factors
    /// of [`CIConversion::Folded`](crate::layouts::CIConversion::Folded) are compiled, on a sparse
    /// plan, whose factors live in fewer slots, with a key per rotation and with the keys of
    /// power-of-two rotations, whose giant digits read the slot count.
    #[test]
    fn last_factor_keys_follow_the_composed_tile() {
        let log_n = 12;
        let half = 1usize << (log_n - 1);
        let order = 2 * (1i64 << log_n);
        for power_of_two_keys in [false, true] {
            let plan = plan(DFTType::Encode, &[2, 3], DFTOutputFormat::SplitRealAndImag)
                .with_optimal_bsgs(log_n)
                .with_power_of_two_keys(power_of_two_keys)
                .resolved_at(log_n);
            assert!(plan.factor_slots(log_n) < half, "a sparse plan");
            let last = crate::reference::dft::ckks_dft_matrices_gen::<f64>(&plan, log_n)
                .pop()
                .unwrap();
            let mut scale = crate::layouts::ComplexDiagonals::new(
                poulpy_core::layouts::Diagonals::new(half),
                poulpy_core::layouts::Diagonals::new(half),
            );
            scale.re.set(galois_of_rotation(0), vec![0.5]);
            scale.im.set(galois_of_rotation(0), vec![-0.5]);
            let folded = scale.compose(&last);
            let layout = LinearTransformationLayout {
                galois: folded.galois(),
                slots: folded.slots(),
                strategy: plan.factor_strategy(plan.schedule.steps.last().unwrap().giant_step),
            };
            let mut want: BTreeSet<i64> = layout.galois_elements(order).into_iter().collect();
            want.remove(&galois_element(0, order));
            let want: Vec<i64> = want.into_iter().collect();
            assert_eq!(
                plan.last_factor_galois_elements_at(log_n, half, order),
                want,
                "power_of_two_keys={power_of_two_keys}"
            );
            // The power-of-two keys of the factor's own tile are not those of the composed one.
            let own_tile = plan.galois_elements_per_factor(log_n, order).pop().unwrap();
            assert_eq!(own_tile == want, !power_of_two_keys, "power_of_two_keys={power_of_two_keys}");
        }
    }

    /// A transform with its last factor scaled per block matches the split-and-multiply convolution: each coset of
    /// the coefficients times its own polynomial. Before the last factor, block `B` holds the coset `bitrev(B)`.
    #[test]
    fn block_scaled_last_factor_is_the_convolution() {
        use poulpy_core::layouts::Evaluate;
        use poulpy_hal::source::Source;

        let (log_n, cosets) = (10usize, 8usize);
        let (n, half) = (1usize << log_n, 1usize << (log_n - 1));
        let plan = plan(DFTType::Decode, &[3, 3, 3], DFTOutputFormat::SplitRealAndImag)
            .with_optimal_bsgs(log_n)
            .resolved_at(log_n);
        let factors = crate::reference::dft::ckks_dft_matrices_gen::<f64>(&plan, log_n);
        let strategies: Vec<_> = plan
            .schedule
            .steps
            .iter()
            .map(|s| plan.factor_strategy(s.giant_step))
            .collect();
        let bitrev = |k: usize, bits: u32| k.reverse_bits() >> (usize::BITS - bits);
        let order = 2 * n as u64;
        let mut roots = Vec::with_capacity(half);
        let mut pow5 = 1u64;
        for _ in 0..half {
            roots.push(pow5);
            pow5 = pow5 * 5 % order;
        }
        let eval = |poly: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let (mut re, mut im) = (vec![0.0; half], vec![0.0; half]);
            for (j, &root) in roots.iter().enumerate() {
                for (e, &c) in poly.iter().enumerate().filter(|&(_, &c)| c != 0.0) {
                    let angle = std::f64::consts::PI * ((root * e as u64 % order) as f64) / n as f64;
                    re[j] += c * angle.cos();
                    im[j] += c * angle.sin();
                }
            }
            (re, im)
        };

        // A complex input: coefficient `bitrev(k)` holds its real part, `N/2 + bitrev(k)` its imaginary part.
        let mut source = Source::new([5; 32]);
        let z_re: Vec<f64> = (0..half).map(|_| source.next_f64(-1.0, 1.0)).collect();
        let z_im: Vec<f64> = (0..half).map(|_| source.next_f64(-1.0, 1.0)).collect();
        let mut coeffs = vec![0.0; n];
        for k in 0..half {
            coeffs[bitrev(k, half.trailing_zeros())] = z_re[k];
            coeffs[half + bitrev(k, half.trailing_zeros())] = z_im[k];
        }
        let head = factors[..2]
            .iter()
            .zip(&strategies)
            .fold((z_re, z_im), |(re, im), (factor, &strategy)| {
                factor.evaluate((&re, &im), strategy, &PlainRing)
            });

        // Each coset times its own polynomial, the slow way.
        let kernels: Vec<Vec<f64>> = (0..cosets)
            .map(|_| {
                let mut poly = vec![0.0; n];
                for _ in 0..5 {
                    poly[source.next_u64n(n as u64, n as u64 - 1) as usize] = source.next_f64(-2.0, 2.0);
                }
                poly
            })
            .collect();
        let mut product = vec![0.0; n];
        for (idx, &c) in coeffs.iter().enumerate() {
            for (e, &w) in kernels[idx % cosets].iter().enumerate().filter(|&(_, &w)| w != 0.0) {
                let (d, sign) = if idx + e < n { (idx + e, 1.0) } else { (idx + e - n, -1.0) };
                product[d] += sign * w * c;
            }
        }
        let (want_re, want_im) = eval(&product);

        let values: Vec<(Vec<f64>, Vec<f64>)> = (0..cosets).map(|b| eval(&kernels[bitrev(b, 3)])).collect();
        let (got_re, got_im) = block_scaled(&factors[2], &values).evaluate((&head.0, &head.1), strategies[2], &PlainRing);
        let err = got_re
            .iter()
            .zip(&want_re)
            .chain(got_im.iter().zip(&want_im))
            .fold(0.0f64, |e, (g, w)| e.max((g - w).abs()));
        assert!(err < 1e-9, "merged against split-and-multiply: {err:e}");
    }

    #[test]
    fn optimal_bsgs_matches_dense_dft_geometry() {
        let encode = plan(DFTType::Encode, &[2, 3, 3, 3], DFTOutputFormat::SplitRealAndImag);
        let encode_galois = encode.diagonal_galois(12);
        let encode = encode.with_optimal_bsgs(12);
        assert_eq!(encode.schedule().giant_steps(), vec![1024, 256, 32, 4]);
        assert_eq!(encode.diagonal_galois(12), encode_galois);

        let decode = plan(DFTType::Decode, &[3, 3, 3, 2], DFTOutputFormat::SplitRealAndImag).with_optimal_bsgs(12);
        assert_eq!(decode.schedule().giant_steps(), vec![4, 32, 256, 1024]);
    }

    #[test]
    fn optimal_bsgs_doubles_only_the_sparse_repack_boundary() {
        let encode = plan(DFTType::Encode, &[1, 1], DFTOutputFormat::RepackImagAsReal).with_optimal_bsgs(4);
        assert_eq!(encode.schedule().giant_steps(), vec![2, 3]);

        let decode = plan(DFTType::Decode, &[1, 1], DFTOutputFormat::RepackImagAsReal);
        let consumed_bits = decode.consumed_bits();
        let decode = decode.with_optimal_bsgs(4);
        assert_eq!(decode.schedule().giant_steps(), vec![4, 2]);
        assert_eq!(decode.consumed_bits(), consumed_bits);
    }

    /// Every diagonal of a factor repeats over the widest butterfly the factor
    /// merges: the full-packing presets on a degree-2^16 ring, a sparse
    /// transform (its packing gap adds up), the two sparse-repack factors that
    /// keep only the packing sparsity, and the dense report on a bit-reversed
    /// plan.
    #[test]
    fn diagonal_log_sparsity_follows_the_widest_merged_butterfly() {
        let decode = plan(DFTType::Decode, &[3, 4, 4, 4], DFTOutputFormat::SplitRealAndImag);
        assert_eq!(decode.factor_log_sparsity(16), vec![12, 8, 4, 0]);
        for (factor, s) in decode.diagonal_log_sparsity(16).iter().zip([12, 8, 4, 0]) {
            assert!(factor.iter().all(|&(_, v)| v == s), "sparsity is not uniform over the factor");
        }
        let encode = plan(DFTType::Encode, &[4, 4, 4, 3], DFTOutputFormat::SplitRealAndImag);
        assert_eq!(encode.factor_log_sparsity(16), vec![0, 4, 8, 12]);

        let sparse = plan(DFTType::Decode, &[2, 2], DFTOutputFormat::SplitRealAndImag);
        assert_eq!(sparse.factor_log_sparsity(7), vec![4, 2]);

        let repack = plan(DFTType::Decode, &[2, 2], DFTOutputFormat::RepackImagAsReal);
        assert_eq!(repack.factor_log_sparsity(7), vec![1, 2]);
        let repack = plan(DFTType::Encode, &[2, 2], DFTOutputFormat::RepackImagAsReal);
        assert_eq!(repack.factor_log_sparsity(7), vec![2, 1]);

        let reversed = plan(DFTType::Decode, &[3, 4, 4, 4], DFTOutputFormat::SplitRealAndImag).with_bit_reversed(true);
        assert_eq!(reversed.factor_log_sparsity(16), vec![0; 4]);
    }

    fn bsgs_cost(galois: &[i64], slots: usize, giant_step: usize) -> (usize, [usize; 2], BTreeSet<i64>) {
        let index = LinearTransformationLayout {
            galois: galois.to_vec(),
            slots,
            strategy: LinearTransformationStrategy::Bsgs { giant_step },
        }
        .index();
        let products = index.index.iter().map(Vec::len).sum();
        let rotations: BTreeSet<_> = index
            .baby_galois
            .iter()
            .chain(&index.giant_galois)
            .copied()
            .filter(|&galois| !galois_is_identity(galois))
            .collect();
        let mut rotations_by_side = [
            index
                .baby_galois
                .iter()
                .filter(|&&galois| !galois_is_identity(galois))
                .count(),
            index
                .giant_galois
                .iter()
                .filter(|&&galois| !galois_is_identity(galois))
                .count(),
        ];
        rotations_by_side.sort_unstable();
        (products, rotations_by_side, rotations)
    }

    #[test]
    fn sparse_bsgs_boundary_tuning_preserves_evaluation_cost() {
        for log_slots in 2..=10 {
            for factor_width in 1..=4 {
                let mut depths = vec![factor_width; log_slots / factor_width];
                if log_slots % factor_width != 0 {
                    depths.push(log_slots % factor_width);
                }
                for kind in [DFTType::Encode, DFTType::Decode] {
                    for bit_reversed in [false, true] {
                        let plan = plan(kind, &depths, DFTOutputFormat::RepackImagAsReal).with_bit_reversed(bit_reversed);
                        let log_n = log_slots + 2;
                        let indexes = plan.diagonal_galois(log_n);
                        let doubled_slots = 1 << (log_slots + 1);
                        let old_giant_steps: Vec<_> = indexes
                            .iter()
                            .map(|factor| optimal_bsgs_giant_step(factor.iter().copied(), doubled_slots))
                            .collect();
                        let tuned = plan.with_optimal_bsgs(log_n);

                        for ((factor, old_giant_step), new_giant_step) in
                            indexes.iter().zip(old_giant_steps).zip(tuned.schedule().giant_steps())
                        {
                            assert_eq!(
                                bsgs_cost(factor, doubled_slots, old_giant_step),
                                bsgs_cost(factor, doubled_slots, new_giant_step),
                                "log_slots={log_slots}, depths={depths:?}, kind={kind:?}, bit_reversed={bit_reversed}"
                            );
                        }
                    }
                }
            }
        }
    }
}
