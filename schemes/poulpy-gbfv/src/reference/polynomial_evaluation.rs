//! Reference GBFV polynomial evaluation: GBFV operations, through the selected backend, driving
//! core's factored evaluation of the BSGS program of the polynomial.
//!
//! Core owns the schedule: the baby steps as weighted sums of the stored powers, and the giant
//! steps as a binary tree that prepares each giant power once for the products reading it. Every
//! operation is a GBFV one: a coefficient multiplies a ciphertext as its flattened representative,
//! prepared beforehand ([`GBFVRightOperandPrepared`](crate::layouts::GBFVRightOperandPrepared));
//! a constant term is added as its scaled message ([`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled)); a giant power is
//! prepared with `t` in it ([`GBFVLeftOperandPrepared`](crate::layouts::GBFVLeftOperandPrepared)).

use std::{marker::PhantomData, sync::Arc};

use anyhow::{Result, bail, ensure};
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare, GLWEPlaintextBytesOf},
    layouts::{
        BSGSProgram, Basis, Degree, FactoredPolynomial, GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEPlaintextLayout,
        GLWEToBackendMut, GetTensorKey, LWEInfos, PowerBasis, PowerBasisProducts, TorusPrecision, power_basis_gen_count,
    },
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    api::{GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVCiphertextViewMut, GBFVCiphertextViewRef,
        GBFVLeftOperandPreparedViewMut, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextToBackendRef, GBFVPlaintextViewMut, GBFVPolynomialCoefficient, GBFVPolynomialPrepared,
        ScratchArenaTakeGBFVCiphertext, ScratchArenaTakeGBFVLeftOperandPrepared, ScratchArenaTakeGBFVPlaintext,
        ScratchArenaTakeGBFVPlaintextScaled, SetGBFVInfos,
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
    /// beside the larger of the products making them and, with the temporaries and the prepared
    /// giant powers of the program of `poly` at that layout, the largest query of the operations
    /// of the baby and giant steps at that layout, the copy into the destination aside, a
    /// baby-step term added into its baby step, a giant-step product together with its temporary
    /// at that layout, and the switches a drop runs at each precision below that of `x`: a
    /// giant-step product into its factor, a baby step in place.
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
    /// the powers of `x` its BSGS program reads, each of depth `ceil(log2(power))`, by
    /// `gbfv_square` for a power of two and `gbfv_mul` of its top power of two by the rest
    /// otherwise, scheduled by core's power-basis generator; then the program by core's
    /// `glwe_eval_factored`: each baby step from zero, its constant term by `gbfv_add_pt_assign`,
    /// then each other term added to it before the one normalization of the core
    /// `glwe_mul_prepared_plain_sum_add`; each giant power prepared once with
    /// `gbfv_left_operand_prepare` and multiplied by with `gbfv_mul_prepared_assign`, then the
    /// other baby step of the pair added with `gbfv_add_assign`. With a precision drop
    /// ([`GBFVPolynomialPrepared::level_drop`]), a baby step is first narrowed to its deepest
    /// power by `gbfv_mod_switch_assign`, and a giant-step product is `gbfv_mul_prepared` into a
    /// temporary at the lower precision of its factors less the drop and `gbfv_mod_switch`. The
    /// copy of `x`, its powers, the temporaries and the prepared giant powers live through this
    /// one evaluation: they are carved from the arena, a prepared giant power at the layout of `x`
    /// and narrowed to the power it holds. `res` records `t` and no noise estimate. Refuses, before writing, the operands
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
            + GLWEFactoredEvaluation<BE>;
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

        let starts: Vec<usize> = res.block_starts().collect();
        for (block, start) in res.baby_steps.iter_mut().zip(starts) {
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
        // The temporaries and the prepared giant powers of the program live beside the powers
        // through the steps, each carved at the layout of `x`, so the query holds whatever drop
        // the polynomial is set to after it.
        let (temporaries, prepared): (usize, usize) = poly.program().map_or((0, 0), |bsgs| {
            (bsgs.program().temporaries(), bsgs.program().prepared_operands())
        });
        let evaluation: Option<usize> = prepared
            .checked_mul(giant)
            .zip(temporaries.checked_mul(product))
            .and_then(|(giants, values)| giants.checked_add(values))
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
            + GLWEFactoredEvaluation<BE>,
    {
        const OP: &str = "gbfv_polynomial_eval";
        let recorded = check_polynomial_evaluation_operands(OP, self.n(), &*res, x, poly, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_polynomial_eval_tmp_bytes_reference(&*res, x, poly, ptxt_mod, tsk),
            scratch.available(),
        )?;
        // A prepared polynomial has degree at least 1, so a program.
        let bsgs: &BSGSProgram = poly
            .program()
            .ok_or_else(|| anyhow::anyhow!("{OP}: a constant polynomial has no evaluation"))?;
        // The powers of `x` the program reads, at its layout.
        let (mut x_copy, mut scratch) = scratch.borrow().take_gbfv_ciphertext_scratch(&x.glwe_layout());
        self.glwe_lsh(&mut x_copy, x, 0, &mut scratch);
        x_copy.set_ptxt_mod(recorded.clone());
        let mut basis: PowerBasis<GBFVCiphertextViewMut<'_, BE>> = PowerBasis::new(Basis::Monomial, x_copy);
        let level_drop: TorusPrecision = poly.level_drop();
        let products: GBFVPowerProducts<'_, BE, H> = GBFVPowerProducts {
            module: self,
            ptxt_mod,
            tsk,
            level_drop,
        };
        for &power in bsgs.powers() {
            scratch = products.gen_power(&mut basis, power, scratch)?;
        }
        // With a drop, a baby step is switched down to its deepest power, the lowest precision of
        // the powers below the base, before its giant-step product.
        let baby_k: TorusPrecision = bsgs
            .powers()
            .iter()
            .filter(|&&power| power < poly.base())
            .filter_map(|&power| basis.get_stored(power).map(|p| p.k()))
            .min()
            .unwrap_or(x.k());

        // The temporaries and the prepared giant powers of the program, at the layout of `x`.
        let x_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds x").glwe_layout();
        let program: &FactoredPolynomial = bsgs.program();
        let mut temporaries: Vec<GBFVCiphertextViewMut<'_, BE>> = Vec::with_capacity(program.temporaries());
        for _ in 0..program.temporaries() {
            let (temporary, rest) = scratch.take_gbfv_ciphertext_scratch(&x_layout);
            temporaries.push(temporary);
            scratch = rest;
        }
        let mut prepared: Vec<GBFVLeftOperandPreparedViewMut<'_, BE>> = Vec::with_capacity(program.prepared_operands());
        for _ in 0..program.prepared_operands() {
            let (giant, rest) = scratch.take_gbfv_left_operand_prepared_scratch(&x_layout, ptxt_mod);
            prepared.push(giant);
            scratch = rest;
        }
        let inputs: Vec<&GBFVCiphertextViewMut<'_, BE>> = bsgs
            .powers()
            .iter()
            .map(|&power| {
                basis
                    .get_stored(power)
                    .expect("the power basis holds the powers of the program")
            })
            .collect();
        let encoded = program.bind(poly.baby_steps().iter().map(|block| block.coefficients()).collect())?;
        let ops: GBFVFactoredOps<'_, '_, BE> = GBFVFactoredOps {
            ptxt_mod,
            t: recorded,
            level_drop,
            baby_k,
            carves: PhantomData,
        };
        self.glwe_eval_factored(
            res,
            &inputs,
            &mut temporaries,
            &mut prepared,
            &encoded,
            &ops,
            tsk,
            &mut scratch,
        )?;
        res.set_noise(None);
        Ok(())
    }
}

/// The GBFV operations of a factored evaluation: the plaintext modulus `ptxt_mod` the giant powers
/// are prepared with, the plaintext modulus `t` of `x`, which every operand core hands over as a
/// GLWE view is read under, the precision dropped per product
/// ([`GBFVPolynomialPrepared::level_drop`]) and the precision of the deepest baby-step power, to
/// which a baby step is switched down before its giant-step product. The prepared giant powers
/// are carves of the layout of `x`, each narrowed to the power it holds.
struct GBFVFactoredOps<'a, 's, BE: Backend> {
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
    t: Arc<GBFVPlaintextModulus>,
    level_drop: TorusPrecision,
    baby_k: TorusPrecision,
    carves: PhantomData<GBFVLeftOperandPreparedViewMut<'s, BE>>,
}

impl<BE: Backend> GBFVFactoredOps<'_, '_, BE> {
    /// The operand `a` core hands over, read as a GBFV ciphertext of `t`.
    fn operand<'b>(&self, a: &'b GLWEBackendRef<'_, BE>) -> GBFVCiphertextViewRef<'b, BE> {
        GBFVCiphertextViewRef::of(a, self.t.clone())
    }
}

/// The precision of a product of factors of the precisions `a` and `b` with the drop `drop`:
/// the lower of the two less `drop`, at least one bit.
fn product_k(a: TorusPrecision, b: TorusPrecision, drop: TorusPrecision) -> TorusPrecision {
    TorusPrecision(a.min(b).as_u32().saturating_sub(drop.as_u32()).max(1))
}

impl<'s, BE> GLWEFactoredPrepare<BE> for GBFVFactoredOps<'_, 's, BE>
where
    BE: Backend<ZnxWord = i64> + 's,
    Module<BE>: GBFVLeftOperandPreparedFactory<BE>,
{
    type Prepared = GBFVLeftOperandPreparedViewMut<'s, BE>;

    /// The giant power `a` prepared with `t` in it, into the carve `dst` narrowed to its layout.
    fn prepare_right(
        &self,
        module: &Module<BE>,
        dst: &mut Self::Prepared,
        a: &GLWEBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        dst.reshape(a);
        module.gbfv_left_operand_prepare(dst, &self.operand(a), self.ptxt_mod, scratch)
    }

    /// No value holds anything beside its temporary.
    fn release(&self, _value: usize) {}
}

impl<'s, BE, D> GLWEFactoredOps<BE, D, GBFVPolynomialCoefficient<BE>> for GBFVFactoredOps<'_, 's, BE>
where
    BE: Backend<ZnxWord = i64> + 's,
    D: GBFVCiphertextToBackendMut<BE>,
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
{
    /// `dst` at the precision of `like`, recording `t`.
    fn reset(&self, dst: &mut D, like: &GLWEBackendRef<'_, BE>) {
        dst.set_k(like.k());
        dst.set_ptxt_mod(self.t.clone());
    }

    /// `a` normalized into `dst`, which records `t` and no noise estimate.
    fn copy(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.glwe_lsh(dst, &a, 0, scratch);
        dst.set_noise(None);
        dst.set_ptxt_mod(self.t.clone());
        Ok(())
    }

    /// Zeroes `dst`, which records `t`.
    fn zero_like(&self, module: &Module<BE>, dst: &mut D, _seed: &GLWEBackendRef<'_, BE>) -> Result<()> {
        module.glwe_zero(dst);
        dst.set_noise(None);
        dst.set_ptxt_mod(self.t.clone());
        Ok(())
    }

    fn square_into<H: GetTensorKey<BE>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_square(dst, &self.operand(a), self.ptxt_mod, tsk, scratch)
    }

    fn square_assign<H: GetTensorKey<BE>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_square_assign(dst, self.ptxt_mod, tsk, scratch)
    }

    fn mul_into<H: GetTensorKey<BE>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE>,
        b: &GLWEBackendRef<'_, BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_mul(dst, &self.operand(a), &self.operand(b), self.ptxt_mod, tsk, scratch)
    }

    fn mul_assign<H: GetTensorKey<BE>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &GLWEBackendRef<'_, BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_mul_assign(dst, &self.operand(b), self.ptxt_mod, tsk, scratch)
    }

    /// `dst` times the prepared giant power `b`. With a drop, a baby step is first switched down
    /// to the deepest baby-step power, and the product is written at the lower precision of its
    /// factors less the drop, into a temporary, then copied exactly into `dst` narrowed to it.
    fn mul_prepared_assign<H: GetTensorKey<BE>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        if self.level_drop.as_u32() == 0 {
            return module.gbfv_mul_prepared_assign(dst, b, tsk, scratch);
        }
        if self.baby_k < dst.k() {
            module.gbfv_mod_switch_assign(dst, self.baby_k, scratch)?;
        }
        let k: TorusPrecision = product_k(dst.k(), b.k(), self.level_drop);
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout_at(&*dst, k));
        module.gbfv_mul_prepared(&mut product, &*dst, b, tsk, &mut rest)?;
        dst.set_k(k);
        module.gbfv_mod_switch(dst, &product, &mut rest)
    }

    /// Declined: the composed sequence adds the constant term, then each other term before the
    /// one normalization of its product ([`Self::mul_add_plaintext`]).
    fn try_weighted_sum(
        &self,
        _module: &Module<BE>,
        _dst: &mut D,
        _operands: &[GLWEBackendRef<'_, BE>],
        _values: &[usize],
        _coefficients: &[usize],
        _table: &[GBFVPolynomialCoefficient<BE>],
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn add_assign(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_add_assign(dst, &self.operand(a), scratch)
    }

    /// Refused: a BSGS program subtracts no value.
    fn sub_assign(
        &self,
        _module: &Module<BE>,
        _dst: &mut D,
        _a: &GLWEBackendRef<'_, BE>,
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        bail!("gbfv polynomial evaluation: a BSGS program subtracts no value")
    }

    /// Adds the scaled constant term `pt` to `dst`, if non-zero.
    fn add_plaintext(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        match pt {
            GBFVPolynomialCoefficient::Constant(constant) => module.gbfv_add_pt_assign(dst, constant, scratch),
            GBFVPolynomialCoefficient::Zero => Ok(()),
            GBFVPolynomialCoefficient::Term(_) => bail!("gbfv polynomial evaluation: only the constant term is added"),
        }
    }

    /// `dst += a c`, `c` the prepared coefficient `pt`, added to `dst` before the one
    /// normalization of the core `glwe_mul_prepared_plain_sum_add`: nothing for a zero coefficient.
    fn mul_add_plaintext(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE>,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let c = match pt {
            GBFVPolynomialCoefficient::Term(c) => c,
            GBFVPolynomialCoefficient::Zero => return Ok(()),
            GBFVPolynomialCoefficient::Constant(_) => bail!("gbfv polynomial evaluation: the constant term is not multiplied"),
        };
        const OP: &str = "gbfv polynomial evaluation";
        let a = self.operand(a);
        let recorded = check_mul_pt_operands(OP, module.n(), &*dst, &a, c)?;
        ensure!(
            dst.ptxt_mod() == Some(recorded),
            "{OP}: a baby step and its term record different plaintext moduli"
        );
        check_scratch(
            OP,
            mul_integer_tmp_bytes(module, &*dst, &a, c.size(), true),
            scratch.available(),
        )?;
        mul_integer(module, c.k().as_usize(), dst, &a, c, c.size(), c.base2k(), true, scratch);
        dst.set_noise(None);
        Ok(())
    }

    /// Refused: a monomial BSGS program scales no value by a power of two.
    fn mul_pow2(&self, _module: &Module<BE>, _dst: &mut D, _bits: u32, _scratch: &mut ScratchArena<'_, BE>) -> Result<()> {
        bail!("gbfv polynomial evaluation: a monomial BSGS program scales no value by a power of two")
    }

    /// The value carries no noise estimate.
    fn finish(&self, dst: &mut D) {
        dst.set_noise(None);
    }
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

/// The number of powers of `x` the evaluation of `poly` stores, `x` included: the powers its
/// program reads and those they are made of ([`power_factors`]), replayed by core's
/// `power_basis_gen_count`. Past the entries it tracks, every power below the base and the
/// giant powers bound the count.
fn stored_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> usize {
    let powers: &[usize] = poly.program().map_or(&[], |bsgs| bsgs.powers());
    1 + power_basis_gen_count(powers.iter().copied(), power_factors, Basis::Monomial)
        .unwrap_or(poly.base() + usize::BITS as usize)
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
