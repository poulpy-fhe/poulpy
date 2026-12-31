//! The context of GBFV bootstrapping: everything a compiled plan runs on, without the keys.

use std::{collections::BTreeSet, fmt, sync::Arc};

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{Degree, GLWEInfos, GLWELayout, GLWEPlaintextLayout, GLWEToBackendMut, Parity, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{
        GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVLinearTransformationPreparedFactory, GBFVMulOps,
        GBFVPlaintextModulusPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
        GBFVRightOperandPreparedFactory, GBFVScaledTraceOps,
    },
    bootstrapping::{
        constants::{
            beta, beta_square, field_lut_scale_lifted, field_multiplier, field_multiplier_lifted, field_scale,
            ring_post_multiplier,
        },
        eval_map::{GBFVEvalMapRoots, defining_moduli, group_factors, precompute_stages},
        polynomial::{LutScale, LutSymmetry, lowest_digit_removal_polynomial, lut_polynomial},
    },
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBootstrappingLevels, GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVBootstrappingPlan,
        GBFVBootstrappingStageModuli, GBFVBootstrappingVariant, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
        GBFVModRaisePrepared, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned, GBFVPolynomialPrepared, GBFVRightOperandPrepared,
        ScratchArenaTakeGBFVPlaintext, coeffs::upload_coeffs_host, layout_at, validation::check_scratch,
    },
    numerics::poly_centered,
    oep::GBFVEncodingImpl,
};

/// The polynomial of the digit extraction, on the host: `el f(x)`, `f` of integer coefficients,
/// evaluated under one of the bootstrapping moduli.
pub(crate) struct GBFVBootstrappingPolynomial {
    /// The coefficients of `f`, lowest degree first, centered modulo the characteristic of the
    /// modulus: they stand for the same plaintexts under it.
    pub(crate) coeffs: Vec<IBig>,
    /// The ring element `el` multiplying `f`, in the subring of `t`, or `None` for `1`.
    pub(crate) el: Option<Vec<IBig>>,
    /// The parity of `f`, which the evaluation follows, computing only the powers of a baby step
    /// of that parity: odd for ring bootstrapping, whose digit removal polynomial is odd, and that
    /// of the table's `LutSymmetry` for field bootstrapping (full without one).
    pub(crate) parity: Parity,
    /// The modulus `f` is evaluated under: `t_sq` for ring bootstrapping, `t` for field
    /// bootstrapping.
    pub(crate) modulus: GBFVBootstrappingModulus,
}

impl GBFVBootstrappingPolynomial {
    /// The width of the plaintexts the preparation takes: the coefficients of `f` and of `el`
    /// fit in `pt_k - 2` bits.
    fn pt_k(&self) -> TorusPrecision {
        let bits: usize = self
            .coeffs
            .iter()
            .chain(self.el.iter().flatten())
            .map(|c| c.unsigned_abs().bit_len())
            .max()
            .unwrap_or(0);
        TorusPrecision((bits + 2) as u32)
    }
}

/// A compiled [`GBFVBootstrappingPlan`], on the host: everything the bootstrapping runs on but its
/// keys, before its preparation for the ciphertexts of one layout.
///
/// With `t` of degree `n_t`, the generator `t_sq` of `(t^2)` of the plan and the
/// `nb_slots = dim / n_t` slots of the subring of degree `dim`, it holds:
/// - the plan and the plaintext moduli it switches between, with their batch encoder;
/// - the SlotToCoeff and CoeffToSlot stages, in evaluation order: the factors of
///   `GBFVEvalMapRoots::gbfv_factors` grouped by the decompositions, each precomputed by
///   [`gbfv_linear_transformation_encode_host`](crate::api::GBFVLinearTransformationHostOps::gbfv_linear_transformation_encode_host)
///   at degree `dim` and flattened modulo its defining modulus (`defining_moduli`):
///   from `t` and `p`, and for the stages that run under `p^2`, the CoeffToSlot stages of ring
///   bootstrapping and the SlotToCoeff stages of lifted field bootstrapping, from `t_sq` and
///   `p^2`;
/// - the constants of `bootstrapping::constants` folded into
///   the stages: field bootstrapping folds `field_multiplier` (`field_multiplier_lifted` when
///   lifted) into the first SlotToCoeff stage
///   and `beta` into the last CoeffToSlot stage, ring bootstrapping `beta_sq = p^2 / t_sq`
///   (`beta_square`) into the
///   last CoeffToSlot stage. Without a stage to fold into (one slot, no factors), a constant is
///   left to the bootstrapping, as the multiplier of the output of SlotToCoeff or CoeffToSlot;
/// - the polynomial of the digit extraction: for ring bootstrapping the lowest digit removal
///   polynomial of `lowest_digit_removal_polynomial` times `ring_post_multiplier`, evaluated
///   under `t_sq`; for field bootstrapping the lookup table polynomial of `lut_polynomial` at
///   the scale `field_scale` (`field_lut_scale_lifted` when lifted), evaluated under `t`.
///
/// [`Self::generate_keys`] generates its keys, one automorphism key per element of
/// [`Self::galois_elements`], and [`Self::prepare`] uploads it for the ciphertexts of one layout
/// into the [`GBFVBootstrappingContextPrepared`] the bootstrapping takes.
pub struct GBFVBootstrappingContext<BE: GBFVEncodingImpl> {
    plan: GBFVBootstrappingPlan,
    moduli: Arc<GBFVBootstrappingModuli<BE>>,
    /// The SlotToCoeff stages, in evaluation order.
    pub(crate) stc_maps: Vec<GBFVLinearTransformation>,
    /// The CoeffToSlot stages, in evaluation order.
    pub(crate) cts_maps: Vec<GBFVLinearTransformation>,
    /// The constant multiplying the output of SlotToCoeff, when there is no stage to fold it
    /// into: the `field_multiplier` of field bootstrapping with one slot.
    pub(crate) stc_multiplier: Option<Vec<IBig>>,
    /// The constant multiplying the output of CoeffToSlot, when there is no stage to fold it
    /// into: `beta` or `beta_square` with one slot.
    pub(crate) cts_multiplier: Option<Vec<IBig>>,
    /// The polynomial of the digit extraction.
    pub(crate) polynomial: GBFVBootstrappingPolynomial,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBootstrappingContext<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingContext")
            .field("plan", &self.plan)
            .field("moduli", &self.moduli)
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVBootstrappingContext<BE> {
    /// Standard-arena bytes of [`Self::compile`]: the precomputation of a stage at degree
    /// `plan.dim`.
    ///
    /// # Errors
    ///
    /// When `plan` has a `dim`, `t` or `t_square` [`Self::compile`] refuses.
    pub fn compile_tmp_bytes(module: &Module<BE>, plan: &GBFVBootstrappingPlan) -> Result<usize>
    where
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        let moduli: GBFVBootstrappingModuli<BE> =
            GBFVBootstrappingModuli::new(module, &plan.t, plan.t_square.as_ref(), plan.dim)?;
        Ok(module.gbfv_linear_transformation_encode_host_tmp_bytes(plan.dim, moduli.encoder()))
    }

    /// Compiles `plan`: precomputes the material of its bootstrapping (see the type). The
    /// precision schedule is only read by [`Self::prepare`].
    ///
    /// # Errors
    ///
    /// When `plan.dim` is not a power of two between the degree of `t` and the module degree; when
    /// `t` is not a prime of degree one whose characteristic is `1` modulo `2 dim`; when
    /// `plan.t_square` does not generate `(t^2)` or lives in a ring of degree above `dim`; when a
    /// decomposition has a zero size or sizes that do not add up to the number of factors,
    /// `log2(nb_slots) + log2(min(nb_slots, dim / nb_slots))` for `nb_slots >= 2` and none for one
    /// slot; when the noise intervals overlap, `2B + 1 > p` for ring bootstrapping or
    /// `2B + 1 > floor(p / lut.len())` for field bootstrapping or
    /// `2B >= round(p^2 / lut.len()) / p` when lifted, refused before any computation; when the lookup table has fewer than two or more
    /// than `p` entries, or, under a symmetry, its interpolation points conflict; and when
    /// `scratch` is below [`Self::compile_tmp_bytes`].
    pub fn compile(module: &Module<BE>, plan: &GBFVBootstrappingPlan, scratch: &mut ScratchArena<'_, BE>) -> Result<Self>
    where
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        const OP: &str = "gbfv bootstrapping context";
        let dim: usize = plan.dim;
        let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &plan.t, plan.t_square.as_ref(), dim)?;
        let encoder = moduli.encoder();
        let (t, t_square): (&GBFVPlaintextModulus, &GBFVPlaintextModulus) = (moduli.t(), moduli.t_square());
        let stages: GBFVBootstrappingStageModuli = plan.stage_moduli();
        let nb_slots: usize = plan.nb_slots();
        let p: &UBig = encoder.characteristic();

        // The constants folded into the stages, first SlotToCoeff and last CoeffToSlot, and the
        // polynomial of the digit extraction.
        let (stc_folding, cts_folding, polynomial) = match &plan.variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                let p_square: UBig = p * p;
                let f: Vec<UBig> = lowest_digit_removal_polynomial(p, plan.noise_bound)?;
                let coeffs: Vec<IBig> = poly_centered(&f, &p_square);
                // The digit removal polynomial is odd, so the evaluation computes only the odd
                // powers of a baby step and the factors they are made of.
                ensure!(
                    coeffs.iter().step_by(2).all(|c| *c == IBig::ZERO),
                    "{OP}: the digit removal polynomial is not odd"
                );
                let polynomial = GBFVBootstrappingPolynomial {
                    coeffs,
                    el: Some(ring_post_multiplier(t, t_square, dim, nb_slots)?),
                    parity: Parity::Odd,
                    modulus: stages.polynomial,
                };
                (None, Some(beta_square(t, t_square)?), polynomial)
            }
            GBFVBootstrappingVariant::Field { lut, symmetry, lifting } => {
                let auxiliary_modulus: UBig = UBig::from(lut.len());
                let scale: LutScale = if *lifting {
                    field_lut_scale_lifted(t, &auxiliary_modulus)?
                } else {
                    LutScale::integer(field_scale(t, &auxiliary_modulus)?)
                };
                let f: Vec<UBig> = lut_polynomial(p, plan.noise_bound, &scale, lut, *symmetry)?;
                // The table's symmetry, which the interpolation imposes, is the polynomial's
                // parity: the evaluation computes only the powers of that parity.
                let polynomial = GBFVBootstrappingPolynomial {
                    coeffs: poly_centered(&f, p),
                    el: None,
                    parity: match symmetry {
                        LutSymmetry::None => Parity::Full,
                        LutSymmetry::Odd => Parity::Odd,
                        LutSymmetry::Even => Parity::Even,
                    },
                    modulus: stages.polynomial,
                };
                let multiplier: Vec<IBig> = if *lifting {
                    field_multiplier_lifted(t, t_square, dim, nb_slots, &auxiliary_modulus)?
                } else {
                    field_multiplier(t, dim, nb_slots, &auxiliary_modulus)?
                };
                (Some(multiplier), Some(beta(t)?), polynomial)
            }
        };

        // The stages and their defining moduli, from the GBFV modulus on their side of the slots to
        // the BFV modulus they run under.
        let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(encoder);
        let stc_groups: Vec<GBFVSparseMatrix> =
            group_factors(&roots.gbfv_factors(dim, nb_slots, true)?, &plan.stc_decomposition)?;
        let cts_groups: Vec<GBFVSparseMatrix> =
            group_factors(&roots.gbfv_factors(dim, nb_slots, false)?, &plan.cts_decomposition)?;
        let stc_moduli = defining_moduli(
            moduli.get(stages.input),
            moduli.get(stages.slot_to_coeff),
            dim,
            nb_slots,
            &plan.stc_decomposition,
            true,
        )?;
        let cts_moduli = defining_moduli(
            moduli.get(stages.polynomial),
            moduli.get(stages.raised),
            dim,
            nb_slots,
            &plan.cts_decomposition,
            false,
        )?;
        check_scratch(
            OP,
            module.gbfv_linear_transformation_encode_host_tmp_bytes(dim, encoder),
            scratch.available(),
        )?;

        let stc_maps: Vec<GBFVLinearTransformation> = precompute_stages(
            module,
            &moduli,
            &stc_groups,
            &stc_moduli,
            dim,
            stc_folding.as_deref(),
            None,
            scratch,
        )?;
        let cts_maps: Vec<GBFVLinearTransformation> = precompute_stages(
            module,
            &moduli,
            &cts_groups,
            &cts_moduli,
            dim,
            None,
            cts_folding.as_deref(),
            scratch,
        )?;

        Ok(Self {
            stc_multiplier: stc_folding.filter(|_| stc_maps.is_empty()),
            cts_multiplier: cts_folding.filter(|_| cts_maps.is_empty()),
            plan: plan.clone(),
            moduli: Arc::new(moduli),
            stc_maps,
            cts_maps,
            polynomial,
        })
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingContext<BE> {
    /// The plan the context was compiled from.
    pub fn plan(&self) -> &GBFVBootstrappingPlan {
        &self.plan
    }

    /// Sets the precision schedule of the plan, such as the one [`Self::calibrate_levels`] measures,
    /// for the next [`Self::prepare`]: the compiled material does not depend on it.
    pub fn set_levels(&mut self, levels: Option<GBFVBootstrappingLevels>) {
        self.plan.levels = levels;
    }

    /// The plaintext moduli and their batch encoder.
    pub fn moduli(&self) -> &GBFVBootstrappingModuli<BE> {
        &self.moduli
    }

    /// The plaintext modulus of the ciphertexts the bootstrapping takes: `t`, or the generator
    /// `t_sq` of `(t^2)` for lifted field bootstrapping.
    pub fn input_ptxt_mod(&self) -> &GBFVPlaintextModulus {
        self.moduli.get(self.plan.stage_moduli().input)
    }

    /// The Galois elements of the automorphism keys the bootstrapping of a degree-`n` ciphertext
    /// needs, increasing and without the identity: those of every stage and those of the scaled
    /// trace onto the subring of degree `nb_slots`.
    ///
    /// # Panics
    ///
    /// When `n` is not a power of two between `dim` and the module degree.
    pub fn galois_elements(&self, module: &Module<BE>, n: Degree) -> Vec<i64>
    where
        Module<BE>: GBFVScaledTraceOps<BE>,
    {
        let mut elements: BTreeSet<i64> = self
            .stc_maps
            .iter()
            .chain(&self.cts_maps)
            .flat_map(|map| map.galois_elements(n))
            .collect();
        elements.extend(module.gbfv_scaled_trace_galois_elements(n, Degree(self.plan.nb_slots() as u32)));
        elements.into_iter().collect()
    }

    /// The layout the plaintext modulus of the polynomial is prepared at for the ciphertexts of the
    /// layout of `ct_infos`: for the plaintexts of `pt_k` bits in whole digits of `base2k`, the width
    /// `el` is encoded at.
    fn polynomial_ptxt_mod_layout<A: GLWEInfos>(&self, ct_infos: &A) -> GBFVPlaintextModulusPreparedLayout {
        let base2k: usize = ct_infos.base2k().as_usize().max(1);
        let pt_k: TorusPrecision = TorusPrecision(self.polynomial.pt_k().as_usize().next_multiple_of(base2k) as u32);
        self.moduli.get(self.polynomial.modulus).prepared_layout(ct_infos, pt_k)
    }

    /// The constants left unfolded, each with the modulus of the stages it stands for, that of the
    /// ciphertexts it multiplies.
    fn unfolded(&self) -> [(Option<&[IBig]>, GBFVBootstrappingModulus); 2] {
        let stages: GBFVBootstrappingStageModuli = self.plan.stage_moduli();
        [
            (self.stc_multiplier.as_deref(), stages.slot_to_coeff),
            (self.cts_multiplier.as_deref(), stages.raised),
        ]
    }

    /// The layouts a constant is prepared at as a multiplier of the ciphertexts of the layout of
    /// `ct_infos` under `which`: the plaintext modulus, prepared for plaintexts of the width of
    /// the constant in whole digits, and the plaintext holding the constant, at its degree.
    fn multiplier_layouts<A: GLWEInfos>(
        &self,
        which: GBFVBootstrappingModulus,
        constant: &[IBig],
        ct_infos: &A,
    ) -> (GBFVPlaintextModulusPreparedLayout, GLWEPlaintextLayout) {
        let base2k: usize = ct_infos.base2k().as_usize().max(1);
        let bits: usize = constant.iter().map(|c| c.unsigned_abs().bit_len()).max().unwrap_or(0) + 2;
        let pt_k: TorusPrecision = TorusPrecision(bits.next_multiple_of(base2k) as u32);
        (
            self.moduli.get(which).prepared_layout(ct_infos, pt_k),
            GLWEPlaintextLayout {
                n: Degree(constant.len() as u32),
                base2k: ct_infos.base2k(),
                k: TorusPrecision(bits as u32),
            },
        )
    }
}

impl<BE> GBFVBootstrappingContext<BE>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVScaledTraceOps<BE>
        + ModuleN,
{
    /// Scratch of [`Self::prepare`] for the ciphertexts of the layout of `ct_infos`: the largest of
    /// the preparations of the stages, of the plaintext modulus of the polynomial at its precision
    /// of the schedule, of the polynomial, and of the plaintext modulus and the multiplier of each
    /// unfolded constant, each sized from the layouts they are prepared at, the plaintext of `el`
    /// or of a constant carved beside the preparation reading it.
    pub fn prepare_tmp_bytes<A: GLWEInfos>(&self, module: &Module<BE>, ct_infos: &A) -> usize {
        let poly_k: TorusPrecision = self.plan.levels_at(ct_infos.k()).poly_k;
        let layout: GBFVPlaintextModulusPreparedLayout = self.polynomial_ptxt_mod_layout(&layout_at(ct_infos, poly_k));
        self.prepare_query(module, ct_infos, &layout)
            .max(self.multipliers_query(module, ct_infos))
    }

    /// The layout of the plaintext holding `el`, at its degree, carved beside the preparation of
    /// the polynomial.
    fn el_layout<A: GLWEInfos>(&self, ct_infos: &A) -> Option<GLWEPlaintextLayout> {
        self.polynomial.el.as_ref().map(|el| GLWEPlaintextLayout {
            n: Degree(el.len() as u32),
            base2k: ct_infos.base2k(),
            k: self.polynomial.pt_k(),
        })
    }

    /// The largest preparation of an unfolded constant: its plaintext modulus, then the
    /// constant as a multiplier through it, beside the plaintext holding the constant.
    fn multipliers_query<A: GLWEInfos>(&self, module: &Module<BE>, ct_infos: &A) -> usize {
        self.unfolded()
            .into_iter()
            .filter_map(|(constant, which)| constant.map(|c| (c, which)))
            .map(|(constant, which)| {
                let (ptxt_mod_layout, pt_layout) = self.multiplier_layouts(which, constant, ct_infos);
                let pt: usize = BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&pt_layout));
                module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&ptxt_mod_layout).max(
                    module
                        .gbfv_right_operand_prepare_tmp_bytes(&pt_layout, &ptxt_mod_layout)
                        .checked_add(pt)
                        .expect("gbfv bootstrapping context preparation: scratch size overflows usize"),
                )
            })
            .max()
            .unwrap_or(0)
    }

    fn prepare_query<A: GLWEInfos>(
        &self,
        module: &Module<BE>,
        ct_infos: &A,
        layout: &GBFVPlaintextModulusPreparedLayout,
    ) -> usize {
        let el: usize = self
            .el_layout(ct_infos)
            .map_or(0, |el| BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&el)));
        self.stc_maps
            .iter()
            .chain(&self.cts_maps)
            .map(|map| module.gbfv_linear_transformation_prepare_host_tmp_bytes(map, ct_infos.base2k()))
            .fold(module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(layout), usize::max)
            .max(
                module
                    .gbfv_polynomial_prepare_host_tmp_bytes(&self.polynomial.coeffs, layout)
                    .checked_add(el)
                    .expect("gbfv bootstrapping context preparation: scratch size overflows usize"),
            )
    }

    /// Prepares the context for the ciphertexts of the layout of `ct_infos`, at its degree `N` and
    /// `base2k`, on the precision schedule of the plan ([`GBFVBootstrappingPlan::levels`]): the
    /// stages with
    /// [`gbfv_linear_transformation_prepare_host`](crate::api::GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepare_host),
    /// the modulus of the polynomial (`t_sq` or `t`) for that layout at the precision `poly_k` of
    /// the schedule and plaintexts of the width of the coefficients rounded up to whole digits, the
    /// polynomial with
    /// [`gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host)
    /// and the drop `poly_level_drop` of the schedule, `el` at its degree, each unfolded constant
    /// as the multiplier of the ciphertexts under its modulus (see
    /// [`GBFVBootstrappingContextPrepared::cts_multiplier`]), the mod raise
    /// (to `p^2` for ring bootstrapping, `p` for field bootstrapping) and the Galois elements of
    /// [`Self::galois_elements`].
    ///
    /// # Errors
    ///
    /// When the schedule has another number of CoeffToSlot or deferred SlotToCoeff stages than the
    /// plan, it or `sparse_k` a precision of zero or above the precision `k` of `ct_infos`, `N` is
    /// not a power of two between `dim` and the module degree, `base2k` is zero, or `scratch` is
    /// below [`Self::prepare_tmp_bytes`].
    pub fn prepare<A: GLWEInfos>(
        &self,
        module: &Module<BE>,
        ct_infos: &A,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVBootstrappingContextPrepared<BE>> {
        const OP: &str = "gbfv bootstrapping context preparation";
        let k: TorusPrecision = ct_infos.k();
        let levels: GBFVBootstrappingLevels = self.plan.levels_at(k);
        ensure!(
            levels.cts_k.len() == self.cts_maps.len() && levels.deferred_k.len() == self.plan.stc_deferred(),
            "{OP}: the schedule has another number of stages than the plan"
        );
        ensure!(
            [self.plan.sparse_k, levels.leading_k, levels.poly_k]
                .iter()
                .chain(&levels.cts_k)
                .chain(&levels.deferred_k)
                .all(|&level| level.as_u32() > 0 && level <= k),
            "{OP}: every precision of the plan must be positive and at most the ciphertexts'"
        );
        let (n, dim): (usize, usize) = (ct_infos.n().as_usize(), self.plan.dim);
        ensure!(
            n.is_power_of_two() && dim <= n && n <= module.n(),
            "{OP}: the ciphertext degree must be a power of two between the dimension and the module degree"
        );
        ensure!(ct_infos.base2k().as_usize() > 0, "{OP}: the base2k must be positive");
        let layout: GBFVPlaintextModulusPreparedLayout = self.polynomial_ptxt_mod_layout(&layout_at(ct_infos, levels.poly_k));
        let mut ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&layout);
        check_scratch(
            OP,
            self.prepare_query(module, ct_infos, &layout)
                .max(self.multipliers_query(module, ct_infos)),
            scratch.available(),
        )?;

        module.gbfv_plaintext_modulus_prepare_host(&mut ptxt_mod, self.moduli.get(self.polynomial.modulus), scratch)?;
        let mut polynomial: GBFVPolynomialPrepared<BE> =
            module.gbfv_polynomial_prepared_alloc_from_infos(&self.polynomial.coeffs, self.polynomial.parity, &ptxt_mod);
        match (self.polynomial.el.as_deref(), self.el_layout(ct_infos)) {
            (Some(el), Some(layout)) => {
                let (mut pt, mut rest) = scratch
                    .borrow()
                    .take_gbfv_plaintext_scratch(layout.n, layout.base2k, layout.k);
                upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), el);
                module.gbfv_polynomial_prepare_host(&mut polynomial, &self.polynomial.coeffs, Some(&pt), &ptxt_mod, &mut rest)?;
            }
            _ => module.gbfv_polynomial_prepare_host(
                &mut polynomial,
                &self.polynomial.coeffs,
                None::<&GBFVPlaintextOwned<BE>>,
                &ptxt_mod,
                scratch,
            )?,
        }
        polynomial.set_level_drop(levels.poly_level_drop);
        let mut prepare_stages = |maps: &[GBFVLinearTransformation]| -> Result<Vec<GBFVLinearTransformationPrepared<BE>>> {
            maps.iter()
                .map(|map| {
                    let mut prepared: GBFVLinearTransformationPrepared<BE> =
                        module.gbfv_linear_transformation_prepared_alloc_from_infos(map, ct_infos.base2k());
                    module.gbfv_linear_transformation_prepare_host(&mut prepared, map, scratch)?;
                    Ok(prepared)
                })
                .collect()
        };
        let stc_maps: Vec<GBFVLinearTransformationPrepared<BE>> = prepare_stages(&self.stc_maps)?;
        let cts_maps: Vec<GBFVLinearTransformationPrepared<BE>> = prepare_stages(&self.cts_maps)?;
        let [stc_multiplier, cts_multiplier]: [Result<Option<GBFVRightOperandPrepared<BE>>>; 2] =
            self.unfolded().map(|(constant, which)| {
                constant
                    .map(|constant| {
                        let (ptxt_mod_layout, pt_layout) = self.multiplier_layouts(which, constant, ct_infos);
                        let mut ptxt_mod: GBFVPlaintextModulusPrepared<BE> =
                            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod_layout);
                        module.gbfv_plaintext_modulus_prepare_host(&mut ptxt_mod, self.moduli.get(which), scratch)?;
                        let mut prepared: GBFVRightOperandPrepared<BE> =
                            module.gbfv_right_operand_prepared_alloc_from_infos(&ptxt_mod_layout);
                        let (mut pt, mut rest) =
                            scratch
                                .borrow()
                                .take_gbfv_plaintext_scratch(pt_layout.n, pt_layout.base2k, pt_layout.k);
                        upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), constant);
                        module.gbfv_right_operand_prepare(&mut prepared, &pt, &ptxt_mod, &mut rest)?;
                        Ok(prepared)
                    })
                    .transpose()
            });
        let (stc_multiplier, cts_multiplier) = (stc_multiplier?, cts_multiplier?);
        let mod_raise_modulus: &GBFVPlaintextModulus = self.moduli.get(self.plan.stage_moduli().raised);

        Ok(GBFVBootstrappingContextPrepared {
            plan: self.plan.clone(),
            moduli: self.moduli.clone(),
            mod_raise: GBFVModRaisePrepared::new_host(module, mod_raise_modulus, ct_infos.base2k(), ct_infos.k())?,
            stc_maps,
            cts_maps,
            stc_multiplier,
            cts_multiplier,
            polynomial,
            polynomial_ptxt_mod: ptxt_mod,
            galois_elements: self.galois_elements(module, ct_infos.n()),
            layout: ct_infos.glwe_layout(),
            levels,
        })
    }
}

/// A [`GBFVBootstrappingContext`] prepared for the ciphertexts of one layout, which
/// [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps) takes: the plan and its moduli, the
/// stages, the polynomial and its plaintext modulus and the mod raise on the backend, and the Galois
/// elements of the automorphism keys the bootstrapping needs at that degree.
pub struct GBFVBootstrappingContextPrepared<BE: GBFVEncodingImpl> {
    plan: GBFVBootstrappingPlan,
    moduli: Arc<GBFVBootstrappingModuli<BE>>,
    mod_raise: GBFVModRaisePrepared<BE>,
    stc_maps: Vec<GBFVLinearTransformationPrepared<BE>>,
    cts_maps: Vec<GBFVLinearTransformationPrepared<BE>>,
    stc_multiplier: Option<GBFVRightOperandPrepared<BE>>,
    cts_multiplier: Option<GBFVRightOperandPrepared<BE>>,
    polynomial: GBFVPolynomialPrepared<BE>,
    polynomial_ptxt_mod: GBFVPlaintextModulusPrepared<BE>,
    galois_elements: Vec<i64>,
    layout: GLWELayout,
    levels: GBFVBootstrappingLevels,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBootstrappingContextPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingContextPrepared")
            .field("plan", &self.plan)
            .field("moduli", &self.moduli)
            .field("mod_raise", &self.mod_raise)
            .field("galois_elements", &self.galois_elements)
            .field("layout", &self.layout)
            .field("levels", &self.levels)
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingContextPrepared<BE> {
    /// The plan the context was compiled from.
    pub fn plan(&self) -> &GBFVBootstrappingPlan {
        &self.plan
    }

    /// The plaintext moduli and their batch encoder.
    pub fn moduli(&self) -> &GBFVBootstrappingModuli<BE> {
        &self.moduli
    }

    /// The layout of the ciphertexts the context is prepared for, at whose precision the mod
    /// raise and the scaled trace run.
    pub fn layout(&self) -> &GLWELayout {
        &self.layout
    }

    /// The precision schedule of the bootstrapping: the plan's, or every step at the precision of
    /// [`Self::layout`] without one.
    pub fn levels(&self) -> &GBFVBootstrappingLevels {
        &self.levels
    }

    /// The plaintext modulus of the ciphertexts the bootstrapping takes: `t`, or the generator
    /// `t_sq` of `(t^2)` for lifted field bootstrapping.
    pub fn input_ptxt_mod(&self) -> &GBFVPlaintextModulus {
        self.moduli.get(self.plan.stage_moduli().input)
    }

    /// The plaintext modulus of the ciphertexts the mod raise takes: `p`, or `p^2` for lifted field
    /// bootstrapping.
    pub(crate) fn mod_raise_source(&self) -> &GBFVPlaintextModulus {
        self.moduli.get(self.plan.stage_moduli().slot_to_coeff)
    }

    /// The mod raise, to `p^2` for ring bootstrapping, `p` for field
    /// bootstrapping.
    pub fn mod_raise(&self) -> &GBFVModRaisePrepared<BE> {
        &self.mod_raise
    }

    /// The prepared SlotToCoeff stages, in evaluation order.
    pub fn stc_maps(&self) -> &[GBFVLinearTransformationPrepared<BE>] {
        &self.stc_maps
    }

    /// The prepared CoeffToSlot stages, in evaluation order.
    pub fn cts_maps(&self) -> &[GBFVLinearTransformationPrepared<BE>] {
        &self.cts_maps
    }

    /// The constant multiplying the output of SlotToCoeff when there is no stage to fold it into,
    /// prepared as the multiplier of the ciphertexts under `p` (`p^2` for lifted field
    /// bootstrapping).
    pub fn stc_multiplier(&self) -> Option<&GBFVRightOperandPrepared<BE>> {
        self.stc_multiplier.as_ref()
    }

    /// The constant multiplying the output of CoeffToSlot when there is no stage to fold it into,
    /// prepared as the multiplier of the ciphertexts under `p^2` (ring bootstrapping) or `p` (field
    /// bootstrapping).
    pub fn cts_multiplier(&self) -> Option<&GBFVRightOperandPrepared<BE>> {
        self.cts_multiplier.as_ref()
    }

    /// The prepared polynomial of the digit extraction.
    pub fn polynomial(&self) -> &GBFVPolynomialPrepared<BE> {
        &self.polynomial
    }

    /// The plaintext modulus the polynomial is evaluated under, `t_sq` or `t`, prepared for the
    /// layout of the context, at the polynomial's precision of its schedule.
    pub fn polynomial_ptxt_mod(&self) -> &GBFVPlaintextModulusPrepared<BE> {
        &self.polynomial_ptxt_mod
    }

    /// The Galois elements of the automorphism keys the bootstrapping needs, increasing and
    /// without the identity (see [`GBFVBootstrappingContext::galois_elements`]).
    pub fn galois_elements(&self) -> &[i64] {
        &self.galois_elements
    }
}
