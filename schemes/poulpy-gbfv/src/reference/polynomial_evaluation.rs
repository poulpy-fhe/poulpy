//! Reference GBFV polynomial evaluation: GBFV operations, through the selected backend, driving
//! core's factored evaluation of the BSGS program of the polynomial.
//!
//! Core owns the schedule: the baby steps as weighted sums of the stored powers, and the giant
//! steps as a binary tree that prepares each giant power once for the products reading it. A baby
//! step is a sum of products by integers, in one pass of core's prepared plain sum over the baby
//! powers, prepared once as left operands, and the coefficients, each the flattened representative
//! of its message, prepared beforehand
//! ([`GBFVRightOperandPrepared`]). Every other
//! operation is a GBFV one: a constant term is added as its scaled message
//! ([`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled)); a giant power is prepared with
//! `t` in it ([`GBFVLeftOperandPrepared`](crate::layouts::GBFVLeftOperandPrepared)).

use std::{cell::RefCell, marker::PhantomData, sync::Arc};

use anyhow::{Result, bail};
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare, GLWEPlaintextBytesOf},
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes,
    layouts::{
        BSGSProgram, Base2K, Basis, Degree, Factor, FactoredPolynomial, GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout,
        GLWEPlaintextLayout, GetTensorKey, LWEInfos, PowerBasis, PowerBasisProducts, TorusPrecision, power_basis_gen_count,
    },
    recycled,
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN, ScratchArenaTakeCnvPVecL},
    layouts::{Backend, CnvPVecLViewMut, Module, PrepareHint, ScratchArena},
};

use crate::{
    api::{GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVCiphertextViewMut, GBFVCiphertextViewRef,
        GBFVLeftOperandPreparedViewMut, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextToBackendRef, GBFVPolynomialCoefficient, GBFVPolynomialPrepared, GBFVRightOperandPrepared,
        ScratchArenaTakeGBFVCiphertext, ScratchArenaTakeGBFVLeftOperandPrepared, ScratchArenaTakeGBFVPlaintext,
        ScratchArenaTakeGBFVPlaintextScaled, SetGBFVInfos, layout_at,
        sealed::RecordPtxtMod,
        validation::{
            check_plaintext_operand, check_polynomial_coefficients, check_polynomial_evaluation_operands,
            check_polynomial_prepare_operands, check_scratch, check_tensor_key,
        },
    },
    reference::host::{HostPlaintexts, staged_bytes},
};

/// Reference bodies of [`GBFVPolynomialEvaluationImpl`](crate::oep::GBFVPolynomialEvaluationImpl), which
/// [`impl_gbfv_polynomial_evaluation_reference_full!`](crate::impl_gbfv_polynomial_evaluation_reference_full)
/// forwards to; an override reproduces them bit for bit. They reach every GBFV operation they
/// compose through the public API of the module, so through the selected backend.
pub trait GBFVPolynomialEvaluationReference<BE: Backend<ZnxWord = i64>>: ModuleN + Sized {
    /// Scratch of [`Self::gbfv_polynomial_prepare_host_reference`] of the coefficients `coeffs`
    /// through a plaintext modulus prepared at the layout of `ptxt_mod_infos`: the staged
    /// plaintexts, `1` at the ciphertext degree and each non-zero coefficient as a constant, and
    /// the scaled message of `el`, carved through the preparation, beside the larger of its
    /// scaling, sized at the ciphertext degree, which covers an `el` of any degree dividing it,
    /// and, with the scaled message of the product of a coefficient by it, the larger of that
    /// product and the preparation of a multiplier from it.
    fn gbfv_polynomial_prepare_host_tmp_bytes_reference<M>(&self, coeffs: &[IBig], ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GBFVAddOps<BE> + GBFVRightOperandPreparedFactory<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>;

    /// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` into `res`, allocated for `coeffs`, for its
    /// evaluation under the plaintext modulus of `ptxt_mod`, `el = 1` when absent, on the backend.
    /// Its coefficients are split into baby steps of `2^log_split` powers. `el` is scaled once onto
    /// the torus with `gbfv_scale_pt`, `y_el = round_k(el tau)`, the message `el / t` as
    /// encryption scales it, `1` and every non-zero coefficient uploaded into the arena in one
    /// transfer beforehand. For each non-zero coefficient `c`, its message `y_c = c y_el`,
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

    /// Scratch of [`Self::gbfv_eval_poly_reference`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos`, the polynomial `poly`, a plaintext
    /// modulus prepared at the layout of `ptxt_mod_infos` and the tensor key of `tsk`: the copy of
    /// `a` and every power the evaluation of `poly` stores, each carved at the layout of `a`,
    /// beside the larger of the products making them and, with the baby powers the program of
    /// `poly` sums prepared as left operands on the limbs of `a`, the larger of their preparation
    /// and, with the temporaries and the prepared giant powers of that program at the layout of
    /// `a`, the largest query of the operations of the baby and giant steps at that layout, the
    /// copy into the destination aside: a one-pass sum of baby-step terms into a temporary or the
    /// destination, a giant-step product together with its temporary, and the switches a drop runs
    /// below the precision of `a` or the destination, each read at that layout, as a query grows
    /// with the layouts it reads: a copy at one precision, a giant-step product into its factor,
    /// and a narrowing, a baby step in place. The query does not depend on the drop.
    fn gbfv_eval_poly_tmp_bytes_reference<R, A, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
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

    /// Writes `f(a)` into `res`, `f` precomputed by [`Self::gbfv_polynomial_prepare_host_reference`]:
    /// the powers of `a` its BSGS program reads, each of depth `ceil(log2(power))`, by
    /// `gbfv_square` for a power of two and `gbfv_mul` of its top power of two by the rest
    /// otherwise, scheduled by core's power-basis generator; the baby powers its weighted sums
    /// read, each prepared once as a left operand on its own limbs by the core
    /// `glwe_left_operand_prepare`; then the program by core's `glwe_eval_factored`: each baby
    /// step as the sum of its terms, the terms whose power has one limb count summed in one pass
    /// of the core `glwe_mul_prepared_plain_sum`, the first count into the baby step and the others
    /// by `glwe_mul_prepared_plain_sum_add`, each normalized once, so one normalization without a
    /// drop, then its constant term added by `gbfv_add_pt_assign`; each giant power prepared once
    /// with `gbfv_left_operand_prepare` and multiplied by with `gbfv_mul_prepared_assign`, then the
    /// other baby step of the pair added with `gbfv_add_assign`. With a precision drop
    /// ([`GBFVPolynomialPrepared::level_drop`]), a baby step is first narrowed to its deepest
    /// power by `gbfv_mod_switch_assign`, and a giant-step product is `gbfv_mul_prepared` into a
    /// temporary at the lower precision of its factors less the drop and `gbfv_mod_switch`. The
    /// copy of `a`, its powers, their left operands, the temporaries and the prepared giant powers
    /// live through this one evaluation: they are carved from the arena, a prepared giant power at
    /// the layout of `a` and narrowed to the power it holds. `res` records `t` and no noise
    /// estimate. The last step of the program copies its result into `res`, which no other step
    /// writes, so an operation refusing leaves `res` untouched. Refuses, before writing, the operands
    /// [`GBFVPolynomialEvaluationOps::gbfv_eval_poly`](crate::api::GBFVPolynomialEvaluationOps::gbfv_eval_poly)
    /// documents.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_eval_poly_reference<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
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
    fn gbfv_polynomial_prepare_host_tmp_bytes_reference<M>(&self, coeffs: &[IBig], ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GBFVAddOps<BE> + GBFVRightOperandPreparedFactory<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let (scaled, element, constant): (GLWEPlaintextLayout, GLWEPlaintextLayout, GLWEPlaintextLayout) = (
            ptxt_mod_infos.scaled_layout(),
            element_layout(ptxt_mod_infos),
            constant_layout(ptxt_mod_infos),
        );
        let staged: Option<usize> = staged_bytes::<BE>(staged_layouts(true, coeffs, ptxt_mod_infos));
        let message: usize = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&scaled));
        let coefficients: Option<usize> = message.checked_add(
            self.glwe_mul_plain_tmp_bytes(&scaled, &scaled, &constant)
                .max(self.gbfv_right_operand_prepare_scaled_tmp_bytes(ptxt_mod_infos)),
        );
        staged
            .zip(coefficients)
            .and_then(|(staged, coefficients)| {
                staged
                    .checked_add(message)?
                    .checked_add(self.gbfv_scale_pt_tmp_bytes(&element, ptxt_mod_infos).max(coefficients))
            })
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
            self.gbfv_polynomial_prepare_host_tmp_bytes_reference(coeffs, ptxt_mod),
            scratch.available(),
        )?;

        // `1` when `el` is absent and each non-zero coefficient, in the order of the blocks,
        // staged in one transfer at the front of the arena and carved from there in that order.
        let (element, constant): (GLWEPlaintextLayout, GLWEPlaintextLayout) =
            (element_layout(ptxt_mod), constant_layout(ptxt_mod));
        let staged_len: usize = staged_bytes::<BE>(staged_layouts(el.is_none(), coeffs, ptxt_mod))
            .expect("gbfv polynomial preparation: scratch size overflows usize");
        let mut host: HostPlaintexts = HostPlaintexts::new(staged_len);
        if el.is_none() {
            host.push::<BE>(&element, &[IBig::ONE]);
        }
        for c in coeffs.iter().filter(|c| **c != IBig::ZERO) {
            host.push::<BE>(&constant, std::slice::from_ref(c));
        }
        host.upload(scratch);
        let (mut staged, scratch) = scratch.borrow().split_at(staged_len);

        // `y_el = round_k(el tau)`, `el = 1` when absent, staged in the arena.
        let (mut y_el, mut scratch) = scratch.take_gbfv_plaintext_scaled_scratch(ptxt_mod);
        match el {
            Some(el) => self.gbfv_scale_pt(&mut y_el, el, ptxt_mod, &mut scratch)?,
            None => {
                let (one, rest) = staged.take_gbfv_plaintext_scratch(element.n, element.base2k, element.k);
                staged = rest;
                self.gbfv_scale_pt(&mut y_el, &one, ptxt_mod, &mut scratch)?;
            }
        }

        let offset: usize = constant.k.as_usize();
        let (mut y_c, mut scratch) = scratch.take_gbfv_plaintext_scaled_scratch(ptxt_mod);
        for block in res.baby_steps.iter_mut() {
            for coeff in block.coeffs.iter_mut() {
                if matches!(coeff, GBFVPolynomialCoefficient::Zero) {
                    continue;
                }
                let (c, rest) = staged.take_gbfv_plaintext_scratch(constant.n, constant.base2k, constant.k);
                staged = rest;
                match coeff {
                    GBFVPolynomialCoefficient::Zero => {}
                    GBFVPolynomialCoefficient::Constant(scaled) => {
                        self.glwe_mul_plain(offset, scaled, &y_el, &c, &mut scratch);
                        scaled.record_ptxt_mod(recorded.clone());
                    }
                    GBFVPolynomialCoefficient::Term(prepared) => {
                        self.glwe_mul_plain(offset, &mut y_c, &y_el, &c, &mut scratch);
                        y_c.record_ptxt_mod(recorded.clone());
                        self.gbfv_right_operand_prepare_scaled(prepared, &y_c, ptxt_mod, &mut scratch)?;
                    }
                }
            }
        }
        res.ptxt_mod = Some(recorded);
        Ok(())
    }

    fn gbfv_eval_poly_tmp_bytes_reference<R, A, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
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
        let product: usize = BE::scratch_aligned(self.glwe_bytes_of_from_infos(a_infos));
        let giant: usize = BE::scratch_aligned(self.gbfv_left_operand_prepared_bytes_of_from_infos(a_infos, ptxt_mod_infos));
        // A baby power prepared as a left operand on its own limbs, at most those of `a`.
        let a_size: usize = a_infos.k().as_usize().div_ceil(a_infos.base2k().as_usize());
        let left: usize = BE::scratch_aligned(self.cnv_pvec_left_bytes_of(
            a_infos.n().as_usize(),
            a_infos.rank().as_usize() + 1,
            a_size,
            PrepareHint::Reuse,
        ));
        // The switches a drop runs narrow a value below the precision of the layout it starts
        // from, `a` or the destination, whatever drop the polynomial is set to after the query:
        // a giant-step product copied into its factor narrowed to it, a baby step narrowed in
        // place to its deepest power. A query grows with the layouts it reads, so the two branches
        // of a switch are bounded at that layout: a copy at one precision and a narrowing.
        let mod_switch: usize = [layout_at(res_infos, res_infos.k()), layout_at(a_infos, a_infos.k())]
            .iter()
            .map(|from| {
                let narrowed: GLWELayout = layout_at(from, TorusPrecision(from.k.as_u32().saturating_sub(1).max(1)));
                self.gbfv_mod_switch_tmp_bytes(from, from)
                    .max(self.gbfv_mod_switch_tmp_bytes(&narrowed, from))
            })
            .max()
            .unwrap_or(0);
        let mul_prepared: usize = self.gbfv_mul_prepared_tmp_bytes(a_infos, a_infos, a_infos, ptxt_mod_infos, tsk);
        let products: usize = self
            .gbfv_mul_tmp_bytes(a_infos, a_infos, a_infos, ptxt_mod_infos, tsk)
            .max(self.gbfv_square_tmp_bytes(a_infos, a_infos, ptxt_mod_infos, tsk));
        // A baby step, into a temporary or the destination, sums the terms of each limb count in
        // one pass, the first count into it and the others added to it.
        let b_size: usize = ptxt_mod_infos.t_layout().size();
        let sum: usize = self
            .glwe_mul_prepared_plain_sum_tmp_bytes(res_infos, a_size, b_size)
            .max(self.glwe_mul_prepared_plain_sum_add_tmp_bytes(res_infos, a_size, b_size))
            .max(self.glwe_mul_prepared_plain_sum_tmp_bytes(a_infos, a_size, b_size))
            .max(self.glwe_mul_prepared_plain_sum_add_tmp_bytes(a_infos, a_size, b_size));
        let steps: usize = [
            Some(sum.max(self.gbfv_add_tmp_bytes(a_infos))),
            Some(self.gbfv_left_operand_prepare_tmp_bytes(a_infos, ptxt_mod_infos)),
            Some(mul_prepared),
            product.checked_add(mul_prepared.max(mod_switch)),
            Some(mod_switch),
            Some(self.glwe_shift_tmp_bytes(res_infos.max_size().max(a_infos.max_size()))),
        ]
        .into_iter()
        .try_fold(0usize, |max, step| step.map(|step| max.max(step)))
        .expect("gbfv polynomial evaluation: scratch size overflows usize");
        // The baby powers the weighted sums read, prepared once beside the powers, then the
        // temporaries and the prepared giant powers of the program, each carved at the layout of
        // `a`, so the query holds whatever drop the polynomial is set to after it.
        let (temporaries, prepared, summed): (usize, usize, usize) = poly.program().map_or((0, 0, 0), |bsgs| {
            let program: &FactoredPolynomial = bsgs.program();
            (program.temporaries(), program.prepared_operands(), weighted_sums(program).0)
        });
        let steps: Option<usize> = prepared
            .checked_mul(giant)
            .zip(temporaries.checked_mul(product))
            .and_then(|(giants, values)| giants.checked_add(values))
            .and_then(|live| live.checked_add(steps));
        let evaluation: Option<usize> = summed
            .checked_mul(left)
            .zip(steps)
            .and_then(|(lefts, steps)| lefts.checked_add(steps.max(glwe_left_operand_prepare_tmp_bytes(self, a_size, a_infos))));
        stored_powers(poly)
            .checked_mul(product)
            .zip(evaluation)
            .and_then(|(powers, evaluation)| powers.checked_add(evaluation.max(products)))
            .expect("gbfv polynomial evaluation: scratch size overflows usize")
    }

    fn gbfv_eval_poly_reference<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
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
        const OP: &str = "gbfv_eval_poly";
        let recorded = check_polynomial_evaluation_operands(OP, self.n(), &*res, a, poly, ptxt_mod)?.clone();
        // The widest product is the first square of `a`, the others run at its precision or below.
        let key = check_tensor_key(OP, &*res, tsk, ptxt_mod.scaled_by_t_layout(a).k().max(a.k()))?;
        check_scratch(
            OP,
            self.gbfv_eval_poly_tmp_bytes_reference(&*res, a, poly, ptxt_mod, &key),
            scratch.available(),
        )?;
        // A prepared polynomial has degree at least 1, so a program.
        let bsgs: &BSGSProgram = poly
            .program()
            .ok_or_else(|| anyhow::anyhow!("{OP}: a constant polynomial has no evaluation"))?;
        // The powers of `a` the program reads, at its layout.
        let (mut a_copy, mut scratch) = scratch.borrow().take_gbfv_ciphertext_scratch(&a.glwe_layout());
        self.glwe_lsh(&mut a_copy, a, 0, &mut scratch);
        a_copy.set_ptxt_mod(recorded.clone());
        let mut basis: PowerBasis<GBFVCiphertextViewMut<'_, BE>> = PowerBasis::new(Basis::Monomial, a_copy);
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
            .unwrap_or(a.k());

        // The baby powers the weighted sums read, each prepared once as a left operand on its own
        // limbs, for every baby step.
        let program: &FactoredPolynomial = bsgs.program();
        let (summed, most_terms): (usize, usize) = weighted_sums(program);
        let mut left: Vec<CnvPVecLViewMut<'_, BE>> = Vec::with_capacity(summed);
        for &power in &bsgs.powers()[..summed] {
            let power: &GBFVCiphertextViewMut<'_, BE> = basis
                .get_stored(power)
                .expect("the power basis holds the powers of the program");
            let (mut operand, rest) = scratch.take_cnv_pvec_left_scratch(
                power.n().as_usize(),
                power.rank().as_usize() + 1,
                power.k().as_usize().div_ceil(power.base2k().as_usize()),
                PrepareHint::Reuse,
            );
            scratch = rest;
            glwe_left_operand_prepare(self, &mut operand, power, power.k().as_usize(), &mut scratch.borrow());
            left.push(operand);
        }

        // The temporaries and the prepared giant powers of the program, at the layout of `a`.
        let a_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds a").glwe_layout();
        let mut temporaries: Vec<GBFVCiphertextViewMut<'_, BE>> = Vec::with_capacity(program.temporaries());
        for _ in 0..program.temporaries() {
            let (temporary, rest) = scratch.take_gbfv_ciphertext_scratch(&a_layout);
            temporaries.push(temporary);
            scratch = rest;
        }
        let mut prepared: Vec<GBFVLeftOperandPreparedViewMut<'_, BE>> = Vec::with_capacity(program.prepared_operands());
        for _ in 0..program.prepared_operands() {
            let (giant, rest) = scratch.take_gbfv_left_operand_prepared_scratch(&a_layout, ptxt_mod);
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
            left,
            ones: vec![1; most_terms],
            left_refs: RefCell::new(Vec::new()),
            right_refs: RefCell::new(Vec::new()),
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
/// are prepared with, the plaintext modulus `t` of `a`, which every operand core hands over as a
/// GLWE view is read under, the precision dropped per product
/// ([`GBFVPolynomialPrepared::level_drop`]) and the precision of the deepest baby-step power, to
/// which a baby step is switched down before its giant-step product. The prepared giant powers
/// are carves of the layout of `a`, each narrowed to the power it holds.
struct GBFVFactoredOps<'a, 's, BE: Backend> {
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
    t: Arc<GBFVPlaintextModulus>,
    level_drop: TorusPrecision,
    baby_k: TorusPrecision,
    /// The baby powers the weighted sums read, by value number, prepared once as left operands.
    left: Vec<CnvPVecLViewMut<'s, BE>>,
    /// The Galois element `1` of every term of the largest weighted sum.
    ones: Vec<i64>,
    /// The left operands and the coefficients of one pass of a weighted sum, allocated once for
    /// the evaluation and refilled, each list of borrows kept at another element type between
    /// fills.
    left_refs: RefCell<Vec<&'s ()>>,
    right_refs: RefCell<Vec<&'s ()>>,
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

    /// `dst = sum_t operands[t] c_t`, `c_t` the prepared coefficient `table[coefficients[t]]`,
    /// through the baby powers prepared once for the evaluation: the terms whose power has one
    /// limb count summed by one core `glwe_mul_prepared_plain_sum`, at decreasing limb counts,
    /// the first count written into `dst` and each other one added to it by
    /// `glwe_mul_prepared_plain_sum_add`, each normalized once; a zero coefficient adds nothing,
    /// and `dst` is zeroed when every coefficient is zero. Without a drop every power has the
    /// limb count of `a`, so a baby step is one pass. A product of a power by an integer is exact
    /// at the precision of the power, so a temporary, at that of `a`, holds the sum exactly. `dst`
    /// records `t` and no noise estimate. The evaluation checks every coefficient against the
    /// layout of the plaintext modulus and the arena against its query before it starts, and its
    /// program sums baby powers only and multiplies no constant term, so these hold here and are
    /// asserted in debug builds only.
    fn try_weighted_sum(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        operands: &[GLWEBackendRef<'_, BE>],
        values: &[usize],
        coefficients: &[usize],
        table: &[GBFVPolynomialCoefficient<BE>],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<bool> {
        let base2k: Base2K = dst.base2k();
        // The limbs of the power of each non-zero term, its value and its coefficient.
        let terms = || {
            operands
                .iter()
                .zip(values)
                .zip(coefficients)
                .filter_map(|((operand, &value), &c)| match &table[c] {
                    GBFVPolynomialCoefficient::Term(c) => Some((operand.k().as_usize().div_ceil(base2k.as_usize()), value, c)),
                    _ => None,
                })
        };
        debug_assert!(
            coefficients
                .iter()
                .all(|&c| !matches!(table[c], GBFVPolynomialCoefficient::Constant(_))),
            "a weighted sum multiplies the constant term"
        );
        let (offset, b_size): (usize, usize) = terms().next().map_or((0, 0), |(_, _, c)| (c.k().as_usize(), c.size()));
        debug_assert!(
            terms().all(|(size, value, c)| {
                value < self.left.len()
                    && c.n() == dst.n()
                    && c.base2k() == base2k
                    && (c.k().as_usize(), c.size()) == (offset, b_size)
                    && module
                        .glwe_mul_prepared_plain_sum_tmp_bytes(&*dst, size, b_size)
                        .max(module.glwe_mul_prepared_plain_sum_add_tmp_bytes(&*dst, size, b_size))
                        <= scratch.available()
            }),
            "a weighted sum reads a value that is no prepared baby power, a coefficient of another layout, or an arena \
             below its query"
        );

        let mut first: bool = true;
        let mut above: usize = usize::MAX;
        while let Some(size) = terms().map(|(size, ..)| size).filter(|&size| size < above).max() {
            let mut left: Vec<&CnvPVecLViewMut<'s, BE>> = recycled(self.left_refs.take());
            let mut right: Vec<&GBFVRightOperandPrepared<BE>> = recycled(self.right_refs.take());
            for (_, value, c) in terms().filter(|&(at, ..)| at == size) {
                left.push(&self.left[value]);
                right.push(c);
            }
            let galois: &[i64] = &self.ones[..left.len()];
            if first {
                module.glwe_mul_prepared_plain_sum(offset, dst, &left, size, &right, b_size, galois, base2k, scratch);
            } else {
                module.glwe_mul_prepared_plain_sum_add(offset, dst, &left, size, &right, b_size, galois, base2k, scratch);
            }
            self.left_refs.replace(recycled(left));
            self.right_refs.replace(recycled(right));
            (first, above) = (false, size);
        }
        if first {
            module.glwe_zero(dst);
        }
        dst.set_noise(None);
        dst.set_ptxt_mod(self.t.clone());
        Ok(true)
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

    /// Refused: every weighted sum is summed in one pass ([`Self::try_weighted_sum`]), and a BSGS
    /// program without a folded block multiplies no other value by a plaintext.
    fn mul_add_plaintext(
        &self,
        _module: &Module<BE>,
        _dst: &mut D,
        _a: &GLWEBackendRef<'_, BE>,
        _pt: &GBFVPolynomialCoefficient<BE>,
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        bail!("gbfv polynomial evaluation: a BSGS program without a folded block multiplies no value by a plaintext")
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

/// The plaintexts the preparation of the coefficients `coeffs` through a plaintext modulus
/// prepared at the layout of `ptxt_mod_infos` stages, in their carving order: `1` at the
/// ciphertext degree when `one`, then each non-zero coefficient as a constant.
fn staged_layouts<M: GBFVPlaintextModulusPreparedInfos>(
    one: bool,
    coeffs: &[IBig],
    ptxt_mod_infos: &M,
) -> impl Iterator<Item = GLWEPlaintextLayout> {
    let count: usize = coeffs.iter().filter(|c| **c != IBig::ZERO).count();
    one.then(|| element_layout(ptxt_mod_infos))
        .into_iter()
        .chain(std::iter::repeat_n(constant_layout(ptxt_mod_infos), count))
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

/// The baby powers the weighted sums of `program` read, every input value up to the last one a
/// sum reads, each prepared once as a left operand for the evaluation, and the most terms one sum
/// holds.
fn weighted_sums(program: &FactoredPolynomial) -> (usize, usize) {
    program
        .steps()
        .iter()
        .fold((0, 0), |(powers, terms), step| match &step.factor {
            Factor::WeightedSum { values, .. } => (
                values
                    .iter()
                    .filter(|&&value| value < program.input_count())
                    .map(|&value| value + 1)
                    .fold(powers, usize::max),
                terms.max(values.len()),
            ),
            _ => (powers, terms),
        })
}

/// The number of powers of `a` the evaluation of `poly` stores, `a` included: the powers its
/// program reads and those they are made of ([`power_factors`]), replayed by core's
/// `power_basis_gen_count`. Past the entries it tracks, every power below the base and the
/// giant powers bound the count.
fn stored_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> usize {
    let powers: &[usize] = poly.program().map_or(&[], |bsgs| bsgs.powers());
    1 + power_basis_gen_count(powers.iter().copied(), power_factors, Basis::Monomial)
        .unwrap_or(poly.base() + usize::BITS as usize)
}

/// The two powers `a^power` is the product of: `power / 2` twice for a power of two, else
/// `2^b` and `power - 2^b`, `2^b` the top power of two below `power`, so `a^power` has depth
/// `ceil(log2(power))`.
fn power_factors(power: usize) -> (usize, usize) {
    if power.is_power_of_two() {
        (power / 2, power / 2)
    } else {
        let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
        (top, power - top)
    }
}

/// The GBFV products of the powers of `a`, for core's generator: `a^power` is the square of its
/// factor for a power of two and the product of its factors otherwise ([`power_factors`]),
/// carved from the arena at the layout of `a`, or, with a precision drop, at the lower of the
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
        let a_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds a").glwe_layout();
        let (a, b) = (
            basis.get_stored(top).expect("the generator stores the top factor first"),
            basis.get_stored(rest).expect("the generator stores the other factor first"),
        );
        let k: TorusPrecision = if self.level_drop.as_u32() == 0 {
            a_layout.k
        } else {
            product_k(a.k(), b.k(), self.level_drop)
        };
        let (mut value, mut scratch) = scratch.take_gbfv_ciphertext_scratch(&layout_at(&a_layout, k));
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
