//! Reference GBFV polynomial evaluation: GBFV operations, through the selected backend, driving
//! the core BSGS engine.
//!
//! The core engine owns the schedule: the baby steps over the stored powers, and the giant
//! steps as a binary tree that prepares each giant power once per level. Every operation
//! is a GBFV one: a coefficient multiplies a ciphertext as its flattened representative,
//! prepared beforehand ([`GBFVRightOperandPrepared`](crate::layouts::GBFVRightOperandPrepared));
//! a constant term is added as its scaled message ([`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled)); a giant power is
//! prepared with `t` in it ([`GBFVLeftOperandPrepared`](crate::layouts::GBFVLeftOperandPrepared)).

use std::cell::{Cell, RefCell};

use anyhow::{Result, bail, ensure};
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWEZero,
    api::{GLWEBSGSOps, GLWEBytesOf, GLWEPlaintextBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        BabyStep, Basis, Degree, GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintextLayout, GLWEToBackendMut, GetTensorKey,
        LWEInfos, Parity, PowerBasis, PowerBasisProducts, SetK, TorusPrecision, power_basis_gen_count,
    },
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    api::{GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVCiphertextViewMut, GBFVInfos, GBFVLeftOperandPreparedViewMut,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextToBackendRef, GBFVPlaintextViewMut,
        GBFVPolynomialCoefficient, GBFVPolynomialPrepared, ScratchArenaTakeGBFVCiphertext,
        ScratchArenaTakeGBFVLeftOperandPrepared, ScratchArenaTakeGBFVPlaintext, ScratchArenaTakeGBFVPlaintextScaled,
        SetGBFVInfos,
        coeffs::upload_coeffs,
        layout_at,
        sealed::RecordPtxtMod,
        validation::{
            check_mul_pt_operands, check_plaintext_operand, check_polynomial_coefficients, check_polynomial_evaluation_operands,
            check_polynomial_prepare_operands, check_scratch,
        },
    },
    reference::mul::{mul_integer, mul_integer_tmp_bytes},
};

/// Reference bodies of [`GBFVPolynomialEvaluationImpl`](crate::oep::GBFVPolynomialEvaluationImpl), which
/// [`impl_gbfv_polynomial_evaluation_reference_full!`](crate::impl_gbfv_polynomial_evaluation_reference_full)
/// forwards to; an override reproduces them bit for bit. They reach every GBFV operation they
/// compose through the public API of the module, so through the selected backend.
pub trait GBFVPolynomialEvaluationReference<BE: Backend<ZnxWord = i64>>: ModuleN + Sized {
    /// Scratch of [`Self::gbfv_polynomial_prepare_host_reference`] through a plaintext modulus
    /// prepared at the layout of `ptxt_mod_infos`: the scaled message of `el`, carved through
    /// the preparation, beside the larger of its scaling, sized at the ciphertext degree, which
    /// covers an `el` of any degree dividing it, and, with a staged coefficient and the scaled
    /// message of their product, the larger of that product and the preparation of a multiplier
    /// from it.
    fn gbfv_polynomial_prepare_host_tmp_bytes_reference<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GBFVAddOps<BE> + GBFVRightOperandPreparedFactory<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>;

    /// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` into `res`, allocated for `coeffs`, for its
    /// evaluation under the plaintext modulus of `ptxt_mod`, `el = 1` when absent, on the backend.
    /// Its coefficients are split into baby steps of `2^log_split` powers. `el` is scaled once onto
    /// the torus with `gbfv_plaintext_scale`, `y_el = round_k(el tau)`, the message `el / t` as
    /// encryption scales it. For each non-zero coefficient `c`, its message `y_c = c y_el`,
    /// `c el / t` on the torus, is the core `glwe_mul_plain` of `y_el` by `c`, staged as a constant
    /// plaintext, at the offset of its width, exact; the constant term of a block keeps `y_c` as
    /// its scaled addend, and any other coefficient takes `round(t y_c)`, the flattened
    /// representative of `c el` modulo `t`, prepared as a multiplier with
    /// `gbfv_right_operand_prepare_scaled`. `c` and `el` lie within the plaintext width
    /// `ptxt_mod` serves, so the rounding of `y_el`, at most `2^-(k + 1) + 2^-(k + 10)`, times `c`
    /// and `|t|_1`, stays far below `1 / 2`. Refuses, before writing, the operands
    /// [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host)
    /// documents.
    fn gbfv_polynomial_prepare_host_reference<P>(
        &self,
        res: &mut GBFVPolynomialPrepared<BE>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GBFVRightOperandPreparedFactory<BE> + GBFVAddOps<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>;

    /// Scratch of [`Self::gbfv_polynomial_eval_reference`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `x_infos`, the polynomial `poly`, a plaintext
    /// modulus prepared at the layout of `ptxt_mod_infos` and the tensor key of `tsk`: the copy of
    /// `x` and every power the evaluation of `poly` stores, each carved at the layout of `x`,
    /// beside the larger of the products making them and, with a prepared giant power per level
    /// of the giant-step tree and a ciphertext per baby step at that layout, the largest query
    /// of the operations of the baby and giant steps at that layout, the copy into the
    /// destination aside, a baby-step term added into its baby step, a giant-step product
    /// together with its temporary at that layout, and the switches a drop runs at each precision below that of
    /// `x`: a giant-step product into its factor, a baby step in place.
    fn gbfv_polynomial_eval_tmp_bytes_reference<R, A, M, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
        Self: GBFVMulOps<BE>
            + GBFVLeftOperandPreparedFactory<BE>
            + GBFVAddOps<BE>
            + GBFVModSwitchOps<BE>
            + GLWEShift<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>;

    /// Writes `f(x)` into `res`, `f` precomputed by [`Self::gbfv_polynomial_prepare_host_reference`]:
    /// the powers of `x` the evaluation reads, each of depth `ceil(log2(power))`, by `gbfv_square`
    /// for a power of two and `gbfv_mul` of its top power of two by the rest otherwise, scheduled
    /// by core's power-basis generator; each baby step by the core `glwe_eval_baby_step`, with the
    /// precomputed coefficients: its constant term by `gbfv_add_pt_assign`, then each other term
    /// added to it before the one normalization of the core `glwe_mul_prepared_plain_sum_add`;
    /// and the giant steps by
    /// the core `glwe_eval_giant_steps`, which prepares each giant power once per level with
    /// `gbfv_left_operand_prepare` and multiplies by it with `gbfv_mul_prepared_assign`. With a
    /// precision drop ([`GBFVPolynomialPrepared::level_drop`]), the giant-step products are
    /// `gbfv_mul_prepared` into a temporary at the lower precision of their factors less the drop
    /// and `gbfv_mod_switch`, and each baby step is narrowed by `gbfv_mod_switch_assign`. The copy
    /// of `x`, its powers, the prepared giant powers and the baby steps live through this one
    /// evaluation: they are carved from the arena. `res` records `t` and no noise estimate. Refuses, before writing, the operands
    /// [`GBFVPolynomialEvaluationOps::gbfv_polynomial_eval`](crate::api::GBFVPolynomialEvaluationOps::gbfv_polynomial_eval)
    /// documents.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_polynomial_eval_reference<D, A, H>(
        &self,
        res: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE> + GGLWEInfos,
        Self: GBFVMulOps<BE>
            + GBFVLeftOperandPreparedFactory<BE>
            + GBFVAddOps<BE>
            + GBFVModSwitchOps<BE>
            + GLWEZero<BE>
            + GLWEShift<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEPolynomialEvaluation<BE>;
}

impl<BE: Backend<ZnxWord = i64>> GBFVPolynomialEvaluationReference<BE> for Module<BE> {
    fn gbfv_polynomial_prepare_host_tmp_bytes_reference<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GBFVAddOps<BE> + GBFVRightOperandPreparedFactory<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let (scaled, element, constant): (GLWEPlaintextLayout, GLWEPlaintextLayout, GLWEPlaintextLayout) = (
            ptxt_mod_infos.scaled_layout(),
            element_layout(ptxt_mod_infos),
            constant_layout(ptxt_mod_infos),
        );
        let message: usize = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&scaled));
        let scale: Option<usize> = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&element))
            .checked_add(self.gbfv_plaintext_scale_tmp_bytes(&element, ptxt_mod_infos));
        let coefficients: Option<usize> = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&constant))
            .checked_add(message)
            .and_then(|staged| {
                staged.checked_add(
                    self.glwe_mul_plain_tmp_bytes(&scaled, &scaled, &constant)
                        .max(self.gbfv_right_operand_prepare_scaled_tmp_bytes(ptxt_mod_infos)),
                )
            });
        scale
            .zip(coefficients)
            .and_then(|(scale, coefficients)| message.checked_add(scale.max(coefficients)))
            .expect("gbfv polynomial preparation: scratch size overflows usize")
    }

    fn gbfv_polynomial_prepare_host_reference<P>(
        &self,
        res: &mut GBFVPolynomialPrepared<BE>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GBFVRightOperandPreparedFactory<BE> + GBFVAddOps<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        const OP: &str = "gbfv_polynomial_prepare_host";
        let (recorded, degree) = check_polynomial_coefficients(OP, coeffs, res.parity(), ptxt_mod)?;
        let recorded = recorded.clone();
        check_polynomial_prepare_operands(OP, &*res, coeffs, degree, ptxt_mod)?;
        if let Some(el) = el {
            check_plaintext_operand(OP, &ptxt_mod.scaled_layout(), el, ptxt_mod)?;
        }
        check_scratch(
            OP,
            self.gbfv_polynomial_prepare_host_tmp_bytes_reference(ptxt_mod),
            scratch.available(),
        )?;

        // `y_el = round_k(el tau)`, `el = 1` when absent, staged in the arena.
        let (mut y_el, mut scratch) = scratch.borrow().take_gbfv_plaintext_scaled_scratch(ptxt_mod);
        match el {
            Some(el) => self.gbfv_plaintext_scale(&mut y_el, el, ptxt_mod, &mut scratch)?,
            None => {
                let layout: GLWEPlaintextLayout = element_layout(ptxt_mod);
                let (mut one, mut rest) = scratch
                    .borrow()
                    .take_gbfv_plaintext_scratch(layout.n, layout.base2k, layout.k);
                let mut values: Vec<IBig> = vec![IBig::ZERO; layout.n.as_usize()];
                values[0] = IBig::ONE;
                upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut one), &values);
                self.gbfv_plaintext_scale(&mut y_el, &one, ptxt_mod, &mut rest)?;
            }
        }

        let constant: GLWEPlaintextLayout = constant_layout(ptxt_mod);
        let offset: usize = constant.k.as_usize();
        let (mut staged, scratch) = scratch.take_gbfv_plaintext_scratch(constant.n, constant.base2k, constant.k);
        let (mut y_c, mut scratch) = scratch.take_gbfv_plaintext_scaled_scratch(ptxt_mod);
        let mut values: Vec<IBig> = vec![IBig::ZERO; constant.n.as_usize()];
        let mut stage = |staged: &mut GBFVPlaintextViewMut<'_, BE>, c: &IBig| {
            values[0] = c.clone();
            upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(staged), &values);
        };

        let base: usize = res.base();
        for (block, start) in res.baby_steps.iter_mut().zip((0..=degree).step_by(base)) {
            for (coeff, c) in block.coeffs.iter_mut().zip(&coeffs[start..]) {
                match coeff {
                    GBFVPolynomialCoefficient::Zero => {}
                    GBFVPolynomialCoefficient::Constant(scaled) => {
                        stage(&mut staged, c);
                        self.glwe_mul_plain(offset, scaled, &y_el, &staged, &mut scratch);
                        scaled.record_ptxt_mod(recorded.clone());
                    }
                    GBFVPolynomialCoefficient::Term(prepared) => {
                        stage(&mut staged, c);
                        self.glwe_mul_plain(offset, &mut y_c, &y_el, &staged, &mut scratch);
                        y_c.record_ptxt_mod(recorded.clone());
                        self.gbfv_right_operand_prepare_scaled(prepared, &y_c, ptxt_mod, &mut scratch)?;
                    }
                }
            }
        }
        res.ptxt_mod = Some(recorded);
        Ok(())
    }

    fn gbfv_polynomial_eval_tmp_bytes_reference<R, A, M, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
        Self: GBFVMulOps<BE>
            + GBFVLeftOperandPreparedFactory<BE>
            + GBFVAddOps<BE>
            + GBFVModSwitchOps<BE>
            + GLWEShift<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>,
    {
        let product: usize = BE::scratch_aligned(self.glwe_bytes_of_from_infos(x_infos));
        let giant: usize = BE::scratch_aligned(self.gbfv_left_operand_prepared_bytes_of_from_infos(x_infos, ptxt_mod_infos));
        // The switches run at the precisions a drop leaves, any below that of `x`, whatever drop the
        // polynomial is set to after the query: a giant-step product into its narrowed factor, and a
        // baby step narrowed in place from the layout of `x` to that of its deepest power.
        let mod_switch: usize = (1..=x_infos.k().as_u32())
            .map(|k| {
                let narrowed: GLWELayout = layout_at(x_infos, TorusPrecision(k));
                self.gbfv_mod_switch_tmp_bytes(&narrowed, &narrowed)
                    .max(self.gbfv_mod_switch_tmp_bytes(&narrowed, x_infos))
            })
            .max()
            .unwrap_or(0);
        let mul_prepared: usize = self.gbfv_mul_prepared_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod_infos, tsk);
        let products: usize = self
            .gbfv_mul_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod_infos, tsk)
            .max(self.gbfv_square_tmp_bytes(x_infos, x_infos, ptxt_mod_infos, tsk));
        let steps: usize = [
            Some(
                self.gbfv_mul_pt_tmp_bytes(x_infos, x_infos, &ptxt_mod_infos.t_layout())
                    .max(mul_integer_tmp_bytes(
                        self,
                        x_infos,
                        x_infos,
                        ptxt_mod_infos.t_layout().size(),
                        true,
                    ))
                    .max(self.gbfv_add_tmp_bytes(x_infos)),
            ),
            Some(self.gbfv_left_operand_prepare_tmp_bytes(x_infos, ptxt_mod_infos)),
            Some(mul_prepared),
            product.checked_add(mul_prepared.max(mod_switch)),
            Some(mod_switch),
            Some(self.glwe_shift_tmp_bytes(res_infos.max_size().max(x_infos.max_size()))),
        ]
        .into_iter()
        .try_fold(0usize, |max, step| step.map(|step| max.max(step)))
        .expect("gbfv polynomial evaluation: scratch size overflows usize");
        // The giant powers and the baby steps live beside the powers through the steps: a prepared
        // giant power per level, the most the evaluation carves, so the query holds whatever drop
        // the polynomial is set to after it.
        let evaluation: Option<usize> = giant_levels(poly)
            .checked_mul(giant)
            .zip(poly.baby_steps().len().checked_mul(product))
            .and_then(|(giants, babies)| giants.checked_add(babies))
            .and_then(|live| live.checked_add(steps));
        stored_powers(poly)
            .checked_mul(product)
            .zip(evaluation)
            .and_then(|(powers, evaluation)| powers.checked_add(evaluation.max(products)))
            .expect("gbfv polynomial evaluation: scratch size overflows usize")
    }

    fn gbfv_polynomial_eval_reference<D, A, H>(
        &self,
        res: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE> + GGLWEInfos,
        Self: GBFVMulOps<BE>
            + GBFVLeftOperandPreparedFactory<BE>
            + GBFVAddOps<BE>
            + GBFVModSwitchOps<BE>
            + GLWEZero<BE>
            + GLWEShift<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEPolynomialEvaluation<BE>,
    {
        const OP: &str = "gbfv_polynomial_eval";
        let recorded = check_polynomial_evaluation_operands(OP, self.n(), &*res, x, poly, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_polynomial_eval_tmp_bytes_reference(&*res, x, poly, ptxt_mod, tsk),
            scratch.available(),
        )?;
        // The powers of `x`, at its layout.
        let (mut x_copy, mut scratch) = scratch.borrow().take_gbfv_ciphertext_scratch(&x.glwe_layout());
        self.glwe_lsh(&mut x_copy, x, 0, &mut scratch);
        x_copy.set_ptxt_mod(recorded);
        let mut basis: PowerBasis<GBFVCiphertextViewMut<'_, BE>> = PowerBasis::new(Basis::Monomial, x_copy);
        let level_drop: TorusPrecision = poly.level_drop();
        let powers: Vec<usize> = required_powers(poly);
        let products: GBFVPowerProducts<'_, BE, H> = GBFVPowerProducts {
            module: self,
            ptxt_mod,
            tsk,
            level_drop,
        };
        for &power in &powers {
            scratch = products.gen_power(&mut basis, power, scratch)?;
        }
        // With a drop, a baby step is switched down to its deepest power, the lowest precision of
        // the powers below the base, once its terms and constant are summed.
        let baby_k: TorusPrecision = powers
            .iter()
            .filter(|&&power| power < poly.base())
            .filter_map(|&power| basis.get_stored(power).map(|p| p.k()))
            .min()
            .unwrap_or(x.k());

        // One prepared giant power per layout of the giant powers `base 2^l`.
        let mut giants: Vec<(GBFVLeftOperandPreparedViewMut<'_, BE>, usize)> = Vec::with_capacity(giant_levels(poly));
        for level in 0..giant_levels(poly) {
            let power: &GBFVCiphertextViewMut<'_, BE> = basis
                .get_stored(poly.base() << level)
                .expect("the power basis holds the giant powers");
            if giants.iter().all(|(giant, _)| giant.glwe_layout() != power.glwe_layout()) {
                let (giant, rest) = scratch.take_gbfv_left_operand_prepared_scratch(power, ptxt_mod);
                giants.push((giant, 0));
                scratch = rest;
            }
        }
        let ops: GBFVBSGSOps<'_, '_, BE> = GBFVBSGSOps {
            ptxt_mod,
            level_drop,
            giants: RefCell::new(giants),
            preparations: Cell::new(0),
        };
        let x_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds x").glwe_layout();
        let mut baby_steps: Vec<GBFVEvaluatedBabyStep<'_, BE>> = Vec::with_capacity(poly.baby_steps().len());
        for coeffs in poly.baby_steps() {
            let (mut value, rest) = scratch.take_gbfv_ciphertext_scratch(&x_layout);
            scratch = rest;
            self.glwe_eval_baby_step::<_, _, _, GBFVCiphertextViewMut<'_, BE>, _>(
                &ops,
                &mut value,
                poly.parity(),
                coeffs.coefficients(),
                &basis,
                &mut scratch,
            )?;
            if level_drop.as_u32() > 0 && baby_k < value.k() {
                self.gbfv_mod_switch_assign(&mut value, baby_k, &mut scratch)?;
            }
            baby_steps.push(GBFVEvaluatedBabyStep {
                degree: coeffs.len() - 1,
                value,
            });
        }
        self.glwe_eval_giant_steps::<
            _,
            D,
            _,
            GBFVCiphertextViewMut<'_, BE>,
            GBFVPolynomialCoefficient<BE>,
            GBFVCiphertextViewMut<'_, BE>,
            _,
            H,
        >(&ops, res, &mut baby_steps, &basis, tsk, &mut scratch)?;
        res.set_noise(None);
        Ok(())
    }
}

/// The GBFV operations of the BSGS evaluation, with the plaintext modulus the giant powers
/// are prepared with, the precision dropped per product
/// ([`GBFVPolynomialPrepared::level_drop`]) and the prepared giant powers carved from the arena,
/// one per layout of the giant powers, each with the preparation that last filled it: core uses a
/// prepared giant power before it prepares the next, so one carve serves every power of its
/// layout, and the products check that no later preparation overwrote theirs.
struct GBFVBSGSOps<'a, 's, BE: Backend> {
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
    level_drop: TorusPrecision,
    giants: RefCell<Vec<(GBFVLeftOperandPreparedViewMut<'s, BE>, usize)>>,
    preparations: Cell<usize>,
}

/// The precision of a product of factors of the precisions `a` and `b` with the drop `drop`:
/// the lower of the two less `drop`, at least one bit.
fn product_k(a: TorusPrecision, b: TorusPrecision, drop: TorusPrecision) -> TorusPrecision {
    TorusPrecision(a.min(b).as_u32().saturating_sub(drop.as_u32()).max(1))
}

/// An evaluated baby step: the block's value, carved from the arena, and the degree the giant
/// steps pair it by.
struct GBFVEvaluatedBabyStep<'s, BE: Backend> {
    degree: usize,
    value: GBFVCiphertextViewMut<'s, BE>,
}

impl<'s, BE: Backend> BabyStep<BE> for GBFVEvaluatedBabyStep<'s, BE> {
    type Value = GBFVCiphertextViewMut<'s, BE>;

    fn degree(&self) -> usize {
        self.degree
    }

    fn get(&self) -> &Self::Value {
        &self.value
    }

    fn get_mut(&mut self) -> &mut Self::Value {
        &mut self.value
    }
}

impl<'s, BE, A, R> GLWEBSGSOps<BE, GBFVCiphertextViewMut<'s, BE>, GBFVPolynomialCoefficient<BE>, A, R> for GBFVBSGSOps<'_, 's, BE>
where
    A: GBFVCiphertextToBackendRef<BE>,
    BE: Backend<ZnxWord = i64> + 's,
    Module<BE>: GBFVMulOps<BE>
        + GBFVAddOps<BE>
        + GBFVModSwitchOps<BE>
        + GBFVLeftOperandPreparedFactory<BE>
        + GLWEZero<BE>
        + GLWEShift<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWENormalize<BE>,
    R: GBFVCiphertextToBackendMut<BE>,
{
    /// The carve holding the prepared giant power and the preparation that filled it.
    type Prepared = (usize, usize);

    /// Zeroes `res`, which records the plaintext modulus of `seed`.
    fn init_accumulator(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        seed: &A,
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.glwe_zero(res);
        res.set_noise(None);
        if let Some(t) = seed.ptxt_mod() {
            res.set_ptxt_mod(t.clone());
        }
        Ok(())
    }

    /// Adds the scaled constant term `pt` to `res`, if non-zero.
    fn add_pt_assign(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        match pt {
            GBFVPolynomialCoefficient::Constant(constant) => module.gbfv_add_pt_assign(res, constant, scratch),
            GBFVPolynomialCoefficient::Zero => Ok(()),
            GBFVPolynomialCoefficient::Term(_) => bail!("gbfv polynomial evaluation: only the constant term is added"),
        }
    }

    /// `res = a c`, `c` the prepared coefficient `pt`: zero for a zero coefficient.
    fn mul_pt(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        a: &A,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        match pt {
            GBFVPolynomialCoefficient::Term(c) => module.gbfv_mul_pt(res, a, c, scratch),
            GBFVPolynomialCoefficient::Zero => {
                module.glwe_zero(res);
                res.set_noise(None);
                if let Some(t) = a.ptxt_mod() {
                    res.set_ptxt_mod(t.clone());
                }
                Ok(())
            }
            GBFVPolynomialCoefficient::Constant(_) => bail!("gbfv polynomial evaluation: the constant term is not multiplied"),
        }
    }

    /// `res += a c`, `c` the prepared coefficient `pt`, added to `res` before the one
    /// normalization of the core `glwe_mul_prepared_plain_sum_add`: nothing for a zero coefficient.
    fn mul_add_pt(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        a: &A,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let c = match pt {
            GBFVPolynomialCoefficient::Term(c) => c,
            GBFVPolynomialCoefficient::Zero => return Ok(()),
            GBFVPolynomialCoefficient::Constant(_) => bail!("gbfv polynomial evaluation: the constant term is not multiplied"),
        };
        const OP: &str = "gbfv polynomial evaluation";
        let recorded = check_mul_pt_operands(OP, module.n(), &*res, a, c)?;
        ensure!(
            res.ptxt_mod() == Some(recorded),
            "{OP}: a baby step and its term record different plaintext moduli"
        );
        check_scratch(
            OP,
            mul_integer_tmp_bytes(module, &*res, a, c.size(), true),
            scratch.available(),
        )?;
        mul_integer(module, c.k().as_usize(), res, a, c, c.size(), c.base2k(), true, scratch);
        res.set_noise(None);
        Ok(())
    }

    /// The giant power `a` prepared with `t` in it, into the carve of its layout.
    fn prepare_right(&self, module: &Module<BE>, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<Self::Prepared> {
        let preparation: usize = self.preparations.get() + 1;
        self.preparations.set(preparation);
        let mut giants = self.giants.borrow_mut();
        let Some(index) = giants.iter().position(|(giant, _)| giant.glwe_layout() == a.glwe_layout()) else {
            bail!("gbfv polynomial evaluation: a giant power of another layout than the powers of the polynomial");
        };
        let (giant, filled) = &mut giants[index];
        module.gbfv_left_operand_prepare(giant, a, self.ptxt_mod, scratch)?;
        *filled = preparation;
        Ok((index, preparation))
    }

    fn mul_prepared_assign<H>(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        prepared: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetTensorKey<BE>,
    {
        let giants = self.giants.borrow();
        let (index, preparation): (usize, usize) = *prepared;
        let (prepared, filled): &(GBFVLeftOperandPreparedViewMut<'s, BE>, usize) = &giants[index];
        ensure!(
            *filled == preparation,
            "gbfv polynomial evaluation: a prepared giant power was overwritten before its products"
        );
        if self.level_drop.as_u32() == 0 {
            return module.gbfv_mul_prepared_assign(res, prepared, tsk, scratch);
        }
        // The product at the lower precision of its factors less the drop, into a temporary,
        // then copied exactly into `res` narrowed to it.
        let k: TorusPrecision = product_k(res.k(), prepared.k(), self.level_drop);
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout_at(&*res, k));
        module.gbfv_mul_prepared(&mut product, &*res, prepared, tsk, &mut rest)?;
        res.set_k(k);
        module.gbfv_mod_switch(res, &product, &mut rest)
    }

    fn add_assign(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextViewMut<'s, BE>,
        a: &GBFVCiphertextViewMut<'s, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_add_assign(res, a, scratch)
    }

    /// `src` normalized into `res`, which records its plaintext modulus and no noise estimate.
    fn copy(
        &self,
        module: &Module<BE>,
        res: &mut R,
        src: &GBFVCiphertextViewMut<'s, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.glwe_lsh(res, src, 0, scratch);
        res.set_noise(None);
        if let Some(t) = src.ptxt_mod() {
            res.set_ptxt_mod(t.clone());
        }
        Ok(())
    }
}

/// The powers of `x` a BSGS evaluation of `poly` reads: those of a baby step of its parity
/// below its base, and the giant powers `base 2^l` of the levels of the giant-step tree.
fn required_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> Vec<usize> {
    let base: usize = poly.base();
    let top: usize = (base - 1).min(poly.degree());
    let (first, step) = match poly.parity() {
        Parity::Even => (2, 2),
        Parity::Odd => (1, 2),
        Parity::Full => (1, 1),
    };
    let mut powers: Vec<usize> = (first..=top).step_by(step).collect();
    if powers.is_empty() {
        powers.push(1);
    }
    powers.extend((0..giant_levels(poly)).map(|l| base << l));
    powers
}

/// The levels of the giant-step tree of the evaluation of `poly`: `ceil(log2(baby steps))`.
fn giant_levels<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> usize {
    poly.baby_steps().len().next_power_of_two().trailing_zeros() as usize
}

/// The widest ring element `el` the precomputation takes: a plaintext at the ciphertext degree
/// on the plaintext width of `ptxt_mod_infos`.
fn element_layout<M: GBFVPlaintextModulusPreparedInfos>(ptxt_mod_infos: &M) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: ptxt_mod_infos.n(),
        base2k: ptxt_mod_infos.base2k(),
        k: ptxt_mod_infos.pt_k(),
    }
}

/// The plaintext a coefficient is staged in for its product with a message: a constant, of
/// degree 1, on the plaintext width of `ptxt_mod_infos`, rounded up to whole digits.
fn constant_layout<M: GBFVPlaintextModulusPreparedInfos>(ptxt_mod_infos: &M) -> GLWEPlaintextLayout {
    let base2k: u32 = ptxt_mod_infos.base2k().as_u32();
    GLWEPlaintextLayout {
        n: Degree(1),
        base2k: ptxt_mod_infos.base2k(),
        k: TorusPrecision(ptxt_mod_infos.pt_k().as_u32().next_multiple_of(base2k)),
    }
}

/// The number of powers of `x` the evaluation of `poly` stores, `x` included: the powers it
/// reads and those they are made of ([`power_factors`]), replayed by core's
/// `power_basis_gen_count`. Past the entries it tracks, every power below the base and the
/// giant powers bound the count.
fn stored_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> usize {
    1 + power_basis_gen_count(required_powers(poly), power_factors, Basis::Monomial).unwrap_or(poly.base() + usize::BITS as usize)
}

/// The two powers `x^power` is the product of: `power / 2` twice for a power of two, else
/// `2^b` and `power - 2^b`, `2^b` the top power of two below `power`, so `x^power` has depth
/// `ceil(log2(power))`.
fn power_factors(power: usize) -> (usize, usize) {
    if power.is_power_of_two() {
        (power / 2, power / 2)
    } else {
        let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
        (top, power - top)
    }
}

/// The GBFV products of the powers of `x`, for core's generator: `x^power` is the square of its
/// factor for a power of two and the product of its factors otherwise ([`power_factors`]),
/// carved from the arena at the layout of `x`, or, with a precision drop, at the lower of the
/// precisions of its factors less the drop.
struct GBFVPowerProducts<'m, BE: Backend, H> {
    module: &'m Module<BE>,
    ptxt_mod: &'m GBFVPlaintextModulusPrepared<BE>,
    tsk: &'m H,
    level_drop: TorusPrecision,
}

impl<'a, BE, H> PowerBasisProducts<GBFVCiphertextViewMut<'a, BE>, ScratchArena<'a, BE>> for GBFVPowerProducts<'_, BE, H>
where
    BE: Backend + 'a,
    Module<BE>: GBFVMulOps<BE>,
    H: GetTensorKey<BE>,
{
    fn split(&self, power: usize) -> (usize, usize) {
        power_factors(power)
    }

    fn product(
        &self,
        basis: &PowerBasis<GBFVCiphertextViewMut<'a, BE>>,
        top: usize,
        rest: usize,
        scratch: ScratchArena<'a, BE>,
    ) -> Result<(GBFVCiphertextViewMut<'a, BE>, ScratchArena<'a, BE>)> {
        let x_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds x").glwe_layout();
        let (a, b) = (
            basis.get_stored(top).expect("the generator stores the top factor first"),
            basis.get_stored(rest).expect("the generator stores the other factor first"),
        );
        let k: TorusPrecision = if self.level_drop.as_u32() == 0 {
            x_layout.k
        } else {
            product_k(a.k(), b.k(), self.level_drop)
        };
        let (mut value, mut scratch) = scratch.take_gbfv_ciphertext_scratch(&layout_at(&x_layout, k));
        if top == rest {
            self.module
                .gbfv_square(&mut value, a, self.ptxt_mod, self.tsk, &mut scratch)?;
        } else {
            self.module
                .gbfv_mul(&mut value, a, b, self.ptxt_mod, self.tsk, &mut scratch)?;
        }
        Ok((value, scratch))
    }
}
