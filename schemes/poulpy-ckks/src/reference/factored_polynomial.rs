use std::cell::RefCell;

use crate::{
    CKKSCtBounds, CKKSError, CKKSInfos, CKKSLayout, CKKSResult, GLWEPlaintextInfos, Scale, SetCKKSInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSMulAddOps, CKKSMulOps, CKKSPow2Ops, CKKSRightOperandPreparedFactory, CKKSRoundOps,
        CKKSSubOps,
    },
    ckks_bail, ckks_ensure_operand, ensure_plaintext_degree_embeds,
    error::{checked_log_budget_sub, checked_mul_ct_log_budget, checked_mul_pt_log_budget, ensure_base2k_match},
    layouts::{
        CKKSCiphertextViewRef, ScratchArenaTakeCKKSCiphertext,
        mul::{CKKSRightOperandPreparedSlot, ScratchArenaTakeCKKSRightOperandPrepared},
        validation::{ensure_masked_constants, ensure_scratch, unkeyed_layout, widest_product_key_k},
    },
    mul_ct_log_delta, mul_pt_log_delta,
    oep::derived::polynomial_evaluation::{
        eval_baby_linear_combination_tmp_bytes, eval_shaped_baby_linear_combination_tmp_bytes,
    },
    polynomial::{EncodedFactoredPolynomial, Factor, FactorUpdate, FactoredPolynomial, program_has_products},
};
use poulpy_core::{
    GLWEBytesOf, GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare, GLWELeftOperandRef, GLWEMulPlain, GLWENormalize,
    GLWEZero, glwe_left_operand_prepare,
    layouts::{
        GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEPlaintextLayout, GLWEPlaintextMeta, GLWEToBackendMut,
        GLWEToBackendRef, GetTensorKey, IntPolyInfos, LWEInfos, Rank,
    },
    oep::GLWEMulPlainImpl,
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, ModuleN},
    layouts::{Backend, CnvPVecLOwned, Module, PrepareHint, Ring, ScratchArena, Standard},
};

const OP: &str = "ckks_eval_poly_factored";

/// Reference for [`CKKSFactoredPolynomialEvaluationOps`](crate::api::CKKSFactoredPolynomialEvaluationOps), which
/// [`impl_ckks_factored_polynomial_evaluation_reference_full!`](crate::impl_ckks_factored_polynomial_evaluation_reference_full)
/// forwards to.
pub trait CKKSFactoredPolynomialEvaluationReference<BE: Backend, Rg: Ring = Standard>: ModuleN {
    fn ckks_eval_poly_factored_tmp_bytes_reference<R, A, P, T>(
        &self,
        res: &R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &T,
    ) -> usize
    where
        BE: GLWEMulPlainImpl<Rg>,
        Self: CKKSAddOps<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSRightOperandPreparedFactory<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEMulPlain<BE, Rg>
            + GLWENormalize<BE, Rg>
            + GLWEBytesOf<BE>
            + CnvOps<BE, Rg>
            + Sized,
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSCtBounds + IntPolyInfos,
        T: GGLWEInfos,
    {
        let Some(&widest) = a.iter().max_by_key(|v| v.k()) else {
            return 0;
        };
        let mut bound = CKKSLayout {
            glwe_layout: widest.glwe_layout(),
            meta: widest.meta(),
        };
        if let Some(max) = a.iter().map(|v| v.max_k()).max() {
            bound.glwe_layout.k = max;
        }
        // The last step writes the result, at the width its allocation holds.
        let out = CKKSLayout {
            glwe_layout: GLWELayout {
                k: res.max_k(),
                ..res.glwe_layout()
            },
            meta: res.meta(),
        };
        let width = bound.max_size().max(out.max_size());
        let program = poly.program();
        let mut nested = self
            .ckks_add_tmp_bytes(width)
            .max(self.ckks_sub_tmp_bytes(width))
            .max(self.ckks_mul_pow2_tmp_bytes(width));
        // Only products read the key, so a program without one is sized whatever key layout it is given.
        let products = program_has_products(program);
        if products {
            nested = nested.max(self.ckks_right_operand_prepare_tmp_bytes(&bound));
        }
        for dst in [&bound, &out] {
            nested = nested.max(self.ckks_copy_tmp_bytes(dst, &bound));
            if products {
                // A product into a destination wider than its operands reserves another route, so narrower powers are
                // sized too, one bit under `dst`.
                let narrow = CKKSLayout {
                    glwe_layout: GLWELayout {
                        k: bound.k().min(dst.k().as_usize().saturating_sub(1).into()),
                        ..bound.glwe_layout
                    },
                    meta: bound.meta,
                };
                for x in [&bound, &narrow] {
                    nested = nested
                        .max(self.ckks_mul_tmp_bytes(dst, x, x, tsk))
                        .max(self.ckks_square_tmp_bytes(dst, x, tsk));
                }
            }
        }
        for t in 0..program.table_sizes().len() {
            let table = poly.table(t);
            let pt_n = table.iter().map(|c| c.n().as_usize()).max().unwrap_or(1);
            let pt_size = table.iter().map(|c| c.max_size()).max().unwrap_or(1);
            for dst in [&bound, &out] {
                nested = nested.max(eval_baby_linear_combination_tmp_bytes::<BE, _, _, _, Rg>(
                    self, dst, &bound, pt_n, pt_size,
                ));
            }
            if matches!(widest.slot_layout(), SlotLayout::Replicated(_)) {
                nested = nested.max(eval_shaped_baby_linear_combination_tmp_bytes::<BE, _, _, Rg>(
                    self, &bound, pt_size,
                ));
            }
            for &j in program.coefficients_read(t) {
                let c = &table[j];
                for dst in [&bound, &out] {
                    nested = nested
                        .max(self.ckks_mul_pt_tmp_bytes(dst, &bound, c))
                        .max(self.ckks_mul_add_pt_tmp_bytes(dst, &bound, c));
                }
            }
        }
        carved_bytes::<BE, _, _, Rg>(self, program, a)
            .and_then(|carved| carved.checked_add(nested))
            .expect("ckks_eval_poly_factored_tmp_bytes: the scratch size overflows usize")
    }

    fn ckks_eval_poly_factored_reference<R, A, P, H>(
        &self,
        res: &mut R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> CKKSResult<()>
    where
        BE: GLWEMulPlainImpl<Rg>,
        Self: CKKSAddOps<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSRightOperandPreparedFactory<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEMulPlain<BE, Rg>
            + GLWENormalize<BE, Rg>
            + GLWEBytesOf<BE>
            + CnvOps<BE, Rg>
            + GLWEFactoredEvaluation<BE, Rg>
            + Sized,
        Module<BE>: CKKSAddOps<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSRightOperandPreparedFactory<BE, Rg>
            + GLWEZero<BE, Rg>
            + GLWENormalize<BE, Rg>
            + CnvOps<BE, Rg>
            + CKKSRoundOps<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<BE, Rg>,
    {
        validate_operands(self, res, a, poly)?;
        ensure_budget(a, poly)?;
        let first = a[0];
        let program = poly.program();
        let Some(carved) = carved_bytes::<BE, _, _, Rg>(self, program, a) else {
            ckks_bail!("{OP}: the temporaries and prepared operands overflow usize");
        };
        // The whole query, its key looked up unchecked: each product keeps its own coverage refusal, and an unanswered
        // lookup leaves the arena past the temporaries and prepared operands to them.
        let bytes = if program_has_products(program) {
            tsk.lookup_tensor_key(widest_product_key_k(a))
                .ok()
                .map(|key| self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &key))
        } else {
            Some(self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &unkeyed_layout(first)))
        };
        ensure_scratch(OP, scratch, bytes.unwrap_or(carved))?;
        let (mut temporaries, arena) = scratch.borrow().take_ckks_ciphertext_slice_scratch::<_, Rg>(
            program.temporaries(),
            &first.glwe_layout(),
            first.meta(),
        );
        let (mut prepared, mut arena) =
            arena.take_ckks_right_operand_prepared_slice_scratch::<_, Rg>(program.prepared_operands(), &prepared_layout(a));
        let ops = CKKSFactoredOps::new(OP);
        self.glwe_eval_factored(res, a, &mut temporaries, &mut prepared, poly, &ops, tsk, &mut arena)?;
        Ok(())
    }
}

impl<BE: Backend, Rg: Ring> CKKSFactoredPolynomialEvaluationReference<BE, Rg> for Module<BE> {}

/// The layout every prepared right operand is carved at: the inputs', at the widest allocation among them, which holds
/// every input and temporary a preparation reads.
fn prepared_layout<A: CKKSCtBounds>(a: &[&A]) -> GLWELayout {
    let first = a[0];
    GLWELayout {
        k: a.iter().map(|v| v.max_k()).max().unwrap_or(first.max_k()),
        ..first.glwe_layout()
    }
}

/// The temporaries and prepared right operands `program` carves at the layouts of `a`.
fn carved_bytes<BE, M, A, Rg: Ring>(module: &M, program: &FactoredPolynomial, a: &[&A]) -> Option<usize>
where
    BE: Backend,
    M: GLWEBytesOf<BE> + CKKSRightOperandPreparedFactory<BE, Rg>,
    A: CKKSCtBounds,
{
    let temporaries = program
        .temporaries()
        .checked_mul(BE::scratch_aligned(module.glwe_bytes_of_from_infos(&a[0].glwe_layout())))?;
    let prepared = program.prepared_operands().checked_mul(BE::scratch_aligned(
        module.ckks_right_operand_prepared_bytes_of_from_infos(&prepared_layout(a), PrepareHint::Reuse),
    ))?;
    temporaries.checked_add(prepared)
}

/// The CKKS arithmetic of a factored evaluation, with the prepared powers and the term lists its fused baby-step
/// combinations keep for the whole evaluation.
pub(crate) struct CKKSFactoredOps<'a, BE: Backend + 'a, Rg: Ring> {
    /// The public method the evaluation serves, which its refusals carry.
    op: &'static str,
    /// The left operand of each power the shaped baby-step combinations take, by value number, prepared at its first
    /// use and reused for the whole evaluation, a step value until its release.
    powers: RefCell<Vec<Option<CnvPVecLOwned<BE, Rg>>>>,
    /// The views and weighted terms of the weighted sums, and the left operands, plaintexts and offsets of their dot
    /// products, allocated once for the evaluation and refilled, each list of borrows kept at another lifetime or
    /// element type between fills.
    views: RefCell<Vec<CKKSCiphertextViewRef<'a, BE, Rg>>>,
    weighted: RefCell<Vec<(&'a (), usize)>>,
    left: RefCell<Vec<&'a ()>>,
    plain: RefCell<Vec<&'a ()>>,
    offsets: RefCell<Vec<usize>>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> CKKSFactoredOps<'a, BE, Rg> {
    pub(crate) fn new(op: &'static str) -> Self {
        Self {
            op,
            powers: RefCell::new(Vec::new()),
            views: RefCell::new(Vec::new()),
            weighted: RefCell::new(Vec::new()),
            left: RefCell::new(Vec::new()),
            plain: RefCell::new(Vec::new()),
            offsets: RefCell::new(Vec::new()),
        }
    }

    /// `res = Σ_t l_t · c_t` over the `(l_t, c_t, offset_t)` of `terms`, through the lists kept for the evaluation.
    fn dot_product<'t, R, L, P>(
        &self,
        module: &Module<BE>,
        res: &mut R,
        terms: impl Iterator<Item = (&'t L, &'t P, usize)>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: GLWEMulPlainImpl<Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        L: GLWELeftOperandRef<BE, Rg> + 't,
        P: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos + 't,
    {
        let (mut left, mut plain): (Vec<&L>, Vec<&P>) = (recycled(self.left.take()), recycled(self.plain.take()));
        let mut offsets = self.offsets.take();
        offsets.clear();
        for (l, p, offset) in terms {
            left.push(l);
            plain.push(p);
            offsets.push(offset);
        }
        module.glwe_mul_plain_sum(res, &left, &plain, &offsets, scratch);
        self.left.replace(recycled(left));
        self.plain.replace(recycled(plain));
        self.offsets.replace(offsets);
    }
}

impl<'a, BE, Rg> GLWEFactoredPrepare<BE, Rg> for CKKSFactoredOps<'a, BE, Rg>
where
    BE: Backend + 'a,
    Rg: Ring,
    Module<BE>: CKKSRightOperandPreparedFactory<BE, Rg>,
{
    type Prepared = CKKSRightOperandPreparedSlot<'a, BE, Rg>;

    fn prepare_right(
        &self,
        module: &Module<BE>,
        dst: &mut Self::Prepared,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        let a = CKKSCiphertextViewRef::of(a);
        dst.reshape(&a);
        module.ckks_right_operand_prepare(dst, &a, scratch).map_err(lift)
    }

    fn release(&self, value: usize) {
        if let Some(power) = self.powers.borrow_mut().get_mut(value) {
            *power = None;
        }
    }
}

impl<'a, BE, Rg, D, P> GLWEFactoredOps<BE, D, P, Rg> for CKKSFactoredOps<'a, BE, Rg>
where
    BE: Backend + GLWEMulPlainImpl<Rg> + 'a,
    Rg: Ring,
    Module<BE>: CKKSAddOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSMulAddOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSRightOperandPreparedFactory<BE, Rg>
        + GLWEZero<BE, Rg>
        + GLWENormalize<BE, Rg>
        + CnvOps<BE, Rg>
        + CKKSRoundOps<BE, Rg>,
    D: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
{
    fn reset(&self, dst: &mut D, like: &GLWEBackendRef<'_, BE, Rg>) {
        let like = CKKSCiphertextViewRef::<BE, Rg>::of(like);
        dst.set_k(like.k());
        dst.set_meta(like.meta());
    }

    fn copy(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module.ckks_copy(dst, &CKKSCiphertextViewRef::of(a), scratch).map_err(lift)
    }

    fn zero_like(&self, module: &Module<BE>, dst: &mut D, seed: &GLWEBackendRef<'_, BE, Rg>) -> anyhow::Result<()> {
        let seed = CKKSCiphertextViewRef::<BE, Rg>::of(seed);
        // A narrower destination drops budget, as every write into it does.
        let offset = seed.k().as_usize().saturating_sub(dst.max_k().as_usize());
        let log_budget = checked_log_budget_sub(self.op, seed.log_budget(), offset).map_err(lift)?;
        dst.set_log_delta(seed.log_delta());
        dst.set_log_budget(log_budget);
        dst.set_slots(seed.slots());
        dst.set_slot_layout(seed.slot_layout());
        module.glwe_zero(dst);
        Ok(())
    }

    fn square_into<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_square_into(dst, &CKKSCiphertextViewRef::of(a), tsk, scratch)
            .map_err(lift)
    }

    fn square_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module.ckks_square_assign(dst, tsk, scratch).map_err(lift)
    }

    fn mul_into<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        b: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_mul_into(
                dst,
                &CKKSCiphertextViewRef::of(a),
                &CKKSCiphertextViewRef::of(b),
                tsk,
                scratch,
            )
            .map_err(lift)
    }

    fn mul_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_mul_assign(dst, &CKKSCiphertextViewRef::of(b), tsk, scratch)
            .map_err(lift)
    }

    fn mul_prepared_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module.ckks_mul_prepared_assign(dst, b, tsk, scratch).map_err(lift)
    }

    fn try_weighted_sum(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        terms: &[(GLWEBackendRef<'_, BE, Rg>, usize, usize)],
        table: &[P],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<bool> {
        let mut views: Vec<CKKSCiphertextViewRef<'_, BE, Rg>> = recycled(self.views.take());
        views.extend(terms.iter().map(|(a, ..)| CKKSCiphertextViewRef::of(a)));
        let mut weighted: Vec<(&CKKSCiphertextViewRef<'_, BE, Rg>, usize)> = recycled(self.weighted.take());
        weighted.extend(views.iter().zip(terms).map(|(a, &(_, _, c))| (a, c)));
        let fused = baby_linear_combination(self, module, dst, &weighted, table, |j| terms[j].1, scratch);
        self.weighted.replace(recycled(weighted));
        self.views.replace(recycled(views));
        fused
    }

    fn add_assign(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_add_assign(dst, &CKKSCiphertextViewRef::of(a), scratch)
            .map_err(lift)
    }

    fn sub_assign(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_sub_assign(dst, &CKKSCiphertextViewRef::of(a), scratch)
            .map_err(lift)
    }

    fn add_plaintext(&self, module: &Module<BE>, dst: &mut D, pt: &P, scratch: &mut ScratchArena<'_, BE>) -> anyhow::Result<()> {
        module.ckks_add_assign(dst, pt, scratch).map_err(lift)
    }

    fn mul_add_plaintext(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        pt: &P,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        module
            .ckks_mul_add_pt_into(dst, &CKKSCiphertextViewRef::of(a), pt, scratch)
            .map_err(lift)
    }

    fn mul_pow2(&self, module: &Module<BE>, dst: &mut D, bits: u32, scratch: &mut ScratchArena<'_, BE>) -> anyhow::Result<()> {
        module.ckks_mul_pow2_assign(bits as usize, dst, scratch).map_err(lift)
    }

    fn finish(&self, dst: &mut D) {
        dst.set_noise(None);
    }
}

/// Inputs of one degree, rank, radix and slot layout, a result of their degree and rank the module serves, and
/// constants of their slot layout and radix embedding into their degree, before any write.
fn validate_operands<M: ModuleN, R, A, P>(
    module: &M,
    res: &R,
    inputs: &[&A],
    poly: &EncodedFactoredPolynomial<'_, P>,
) -> CKKSResult<()>
where
    R: CKKSCtBounds,
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let program = poly.program();
    ckks_ensure_operand!(OP, inputs.len() == program.input_count(), "wrong number of program inputs");
    let first = inputs[0];
    crate::ensure_operand_degrees(OP, module, [first.n(), res.n()])?;
    ckks_ensure_operand!(
        OP,
        res.n() == first.n() && res.rank() == first.rank(),
        "the result differs from the inputs in degree or rank"
    );
    for &a in inputs {
        ckks_ensure_operand!(
            OP,
            a.n() == first.n()
                && a.rank() == first.rank()
                && a.base2k() == first.base2k()
                && a.slot_layout() == first.slot_layout(),
            "input degree, rank, radix or slot layout differs"
        );
    }
    let tables = || (0..program.table_sizes().len()).map(|t| poly.table(t));
    ensure_masked_constants(OP, first.slot_layout(), first.n().as_usize(), tables())?;
    for c in tables().flatten() {
        ensure_base2k_match(OP, first.base2k().as_usize(), c.base2k().as_usize())?;
    }
    Ok(())
}

/// Runs the scale and budget of every value through the rules of its step's operations, before any write:
/// `MultiplicationPrecisionUnderflow` for a product its operands cannot pay. A sum keeps the smaller scale and budget
/// of its terms, a weighted sum starting from its last term as its composed sequence does, and the truncation into a
/// narrower destination, which only lowers budgets, is left to the step.
fn ensure_budget<A, P>(inputs: &[&A], poly: &EncodedFactoredPolynomial<'_, P>) -> CKKSResult<()>
where
    A: CKKSCtBounds,
    P: CKKSCtBounds,
{
    let program = poly.program();
    let mut values: Vec<(usize, usize)> = Vec::with_capacity(inputs.len() + program.steps().len());
    values.extend(inputs.iter().map(|a| (a.log_delta(), a.log_budget())));
    let sum =
        |(a_delta, a_budget): (usize, usize), (b_delta, b_budget): (usize, usize)| (a_delta.min(b_delta), a_budget.min(b_budget));
    let product = |(a_delta, a_budget): (usize, usize), (b_delta, b_budget): (usize, usize)| -> CKKSResult<(usize, usize)> {
        let budget = checked_mul_ct_log_budget(OP, a_budget, b_budget, a_delta, b_delta)?;
        Ok((mul_ct_log_delta(a_delta, b_delta), budget))
    };
    let pt_product = |(a_delta, a_budget): (usize, usize), pt: &P| -> CKKSResult<(usize, usize)> {
        let budget = checked_mul_pt_log_budget(OP, a_budget, pt.log_budget(), a_delta, pt.log_delta())?;
        Ok((mul_pt_log_delta(a_delta), budget))
    };
    for step in program.steps() {
        let mut value = match &step.factor {
            Factor::Value(v) | Factor::Zero(v) | Factor::PrepareRight(v) => values[*v],
            Factor::Square(v) => product(values[*v], values[*v])?,
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => product(values[*a], values[*b])?,
            Factor::WeightedSum { table, terms, .. } => {
                let mut value = values[terms[terms.len() - 1].0];
                for &(v, c) in terms {
                    value = sum(value, pt_product(values[v], poly.plaintext((*table, c)))?);
                }
                value
            }
        };
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) | FactorUpdate::Sub(v) => value = sum(value, values[v]),
                FactorUpdate::MulAddPlaintext(v, pt) => value = sum(value, pt_product(values[v], poly.plaintext(pt))?),
                FactorUpdate::AddPlaintext(_) | FactorUpdate::MulPow2(_) => {}
            }
        }
        values.push(value);
    }
    Ok(())
}

/// A CKKS error in an `anyhow` chain, an internal one by its own context so that it reads the same once recovered.
fn lift(e: CKKSError) -> anyhow::Error {
    match e {
        CKKSError::Internal(e) => e,
        e => e.into(),
    }
}

/// `list` emptied, with its allocation, as a list of another element type: the term lists of a baby step borrow its
/// operands, and keep one allocation across baby steps.
fn recycled<T, U>(mut list: Vec<T>) -> Vec<U> {
    list.clear();
    list.into_iter().map(|_| unreachable!("the list is empty")).collect()
}

/// The terms of a baby step at the rule of their products by their constants, against the running smallest budget
/// from that of the last term: `(term, index, budget, scale, offset)`, ending at a product the rule refuses.
fn baby_terms<'t, A, P>(
    op: &'static str,
    terms: &'t [(&'t A, usize)],
    coeffs: &'t [P],
    delta: usize,
) -> impl Iterator<Item = (&'t A, usize, usize, usize, usize)> + 't
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let budget = terms.last().map_or(0, |(t, _)| t.log_budget());
    terms.iter().scan(budget, move |budget, &(t, i)| {
        let pt = &coeffs[i];
        let (b, d, off) = crate::mul_pt_params_raw(
            op,
            *budget + delta,
            t.log_delta(),
            t.log_budget(),
            pt.log_delta(),
            pt.log_budget(),
            pt.encoded_k().as_usize(),
        )
        .ok()?;
        *budget = (*budget).min(b);
        Some((t, i, b, d, off))
    })
}

/// The budget a combination of `terms` lands at, the smallest of their products', or `None` when a product is
/// refused, lands at another scale than `delta`, or at an offset below a limb of `2^kb`.
fn baby_budget<A, P>(op: &'static str, terms: &[(&A, usize)], coeffs: &[P], delta: usize, kb: usize) -> Option<usize>
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let mut budget = terms.last()?.0.log_budget();
    let mut count = 0;
    for (_, _, b, d, off) in baby_terms(op, terms, coeffs, delta) {
        if d != delta || off < kb {
            return None;
        }
        budget = budget.min(b);
        count += 1;
    }
    (count == terms.len()).then_some(budget)
}

/// `res = Σ_t x_t·c_t` in one pass, the shaped combination on a replicated layout. `power_index` numbers the power of
/// each term for its prepared left operand. Returning `false` leaves `res` untouched and selects the seeded sequence,
/// also when `res` cannot hold the combination's width.
fn baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[(&A, usize)],
    coeffs: &[P],
    power_index: impl Fn(usize) -> usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
{
    let Some(&(seed, _)) = terms.last() else {
        return Ok(false);
    };
    // `π_S = 1` on the full layout, which the label proves: the constants multiply as integers.
    if let SlotLayout::Replicated(_) = coeffs[terms[0].1].slot_layout() {
        return shaped_baby_linear_combination(ops, module, res, terms, coeffs, power_index, scratch);
    }
    let kb: usize = res.base2k().into();
    let delta = seed.log_delta();
    // One dot product takes coefficients of the terms' radix and of any degree dividing theirs, constants and
    // polynomials mixed; any other step takes the composed path, which refuses with a typed error.
    let fits = |t: &A, c: &P| {
        let (t_n, c_n) = (t.n().as_usize(), c.n().as_usize());
        usize::from(t.base2k()) == kb
            && t.log_delta() == delta
            && usize::from(c.base2k()) == kb
            && c_n.is_power_of_two()
            && t_n.is_multiple_of(c_n)
    };
    if kb == 0 || terms.iter().any(|&(t, i)| !fits(t, &coeffs[i])) {
        return Ok(false);
    }
    let Some(budget) = baby_budget(ops.op, terms, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.max_k().as_usize() {
        return Ok(false);
    }
    let running = || baby_terms(ops.op, terms, coeffs, delta);
    // The sum's query at the term of largest `k` and the coefficients' largest degree and limbs.
    let widest = terms.iter().map(|&(t, _)| t).max_by_key(|t| t.k()).expect("checked above");
    let pt_n = terms
        .iter()
        .map(|&(_, i)| coeffs[i].n().as_usize())
        .max()
        .expect("checked above");
    let pt_size = terms
        .iter()
        .map(|&(_, i)| coeffs[i].encoded_k().as_usize().div_ceil(kb))
        .max()
        .expect("checked above");
    let pt = GLWEPlaintextLayout {
        n: pt_n.into(),
        base2k: res.base2k(),
        k: (pt_size * kb).into(),
    };
    crate::layouts::validation::ensure_scratch(ops.op, scratch, module.glwe_mul_plain_sum_tmp_bytes(res, widest, &pt))
        .map_err(lift)?;

    let mut sparsity = res.log_sparsity();
    let mut slots = seed.slots();
    for &(t, i) in terms {
        sparsity = sparsity.min(t.log_sparsity()).min(t.log_n() - coeffs[i].log_n());
        slots = slots.join(t.slots()).join(coeffs[i].slots());
    }
    res.set_log_delta(delta);
    res.set_log_budget(budget);
    res.set_log_sparsity(sparsity);
    res.set_slots(slots);
    res.set_slot_layout(crate::SlotLayout::Full);
    let terms = running().map(|(t, i, b, _, off)| (t, &coeffs[i], off + b - budget));
    ops.dot_product(module, res, terms, scratch);
    Ok(true)
}

/// `res = Σ_t x_t·c_t·π_S` on a replicated layout: each product with its
/// masked constant, at the offset of the scalar combination, is added in the
/// transform domain at the shaping depth of a product under the common scale
/// ([`GLWEMulPlain::glwe_mul_plain_sum`]), and the sum is rounded once
/// with shaping. Each power is prepared as a left operand once for the
/// polynomial, in `ops`. Returns `false` without writing `res` when a term does
/// not share the radix and scales of the others.
fn shaped_baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[(&A, usize)],
    coeffs: &[P],
    power_index: impl Fn(usize) -> usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
{
    use crate::{layouts::validation::product_layout, shaping::product_depth};

    let op = ops.op;
    let Some(&(seed, _)) = terms.last() else {
        return Ok(false);
    };
    let kb = res.base2k().as_usize();
    let delta = seed.log_delta();
    let operand = |i: usize| &coeffs[i];
    let pt_log_delta = operand(terms[0].1).log_delta();
    for &(t, i) in terms {
        let pt = operand(i);
        product_layout(op, &[seed.slot_layout(), t.slot_layout(), pt.slot_layout()]).map_err(lift)?;
        ensure_plaintext_degree_embeds(op, t.n().as_usize(), pt.n().as_usize()).map_err(lift)?;
        if t.base2k().as_usize() != kb || t.log_delta() != delta || pt.base2k().as_usize() != kb || pt.log_delta() != pt_log_delta
        {
            return Ok(false);
        }
    }
    let Some(lambda) = product_depth(seed.slot_layout(), pt_log_delta) else {
        return Ok(false);
    };

    let Some(budget) = baby_budget(op, terms, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.max_k().as_usize() {
        return Ok(false);
    }
    let running = || baby_terms(op, terms, coeffs, delta);

    let wide_k = budget + delta + lambda;
    let mut slots = seed.slots();
    let mut log_sparsity = res.log_sparsity();
    let (mut widest, mut pt_size) = (seed, 0);
    for (t, i, ..) in running() {
        let pt = operand(i);
        log_sparsity = log_sparsity.min(t.log_sparsity()).min(t.log_n() - pt.log_n());
        slots = slots.join(t.slots()).join(pt.slots());
        pt_size = pt_size.max(pt.to_backend_ref().data().size());
        if t.k() > widest.k() {
            widest = t;
        }
    }
    let bytes = crate::oep::derived::polynomial_evaluation::eval_shaped_baby_linear_combination_tmp_bytes::<BE, _, _, Rg>(
        module, widest, pt_size,
    );
    crate::layouts::validation::ensure_scratch(op, scratch, bytes).map_err(lift)?;

    let mut powers = ops.powers.borrow_mut();
    for (j, &(t, _)) in terms.iter().enumerate() {
        let v = power_index(j);
        if powers.len() <= v {
            powers.resize_with(v + 1, || None);
        }
        if powers[v].is_none() {
            let mut prep =
                module.cnv_pvec_left_alloc(res.n().as_usize(), res.rank().as_usize() + 1, t.size(), PrepareHint::Reuse);
            glwe_left_operand_prepare(module, &mut prep, t, t.k().as_usize(), scratch);
            powers[v] = Some(prep);
        }
    }

    let layout = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: wide_k.into(),
        rank: Rank(res.rank().as_u32()),
    };
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(delta + lambda),
        slots,
        log_sparsity,
        slot_layout: seed.slot_layout(),
    };
    let (mut wide, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, meta);
    wide.set_log_budget(budget);
    let prepared = |j: usize| powers[power_index(j)].as_ref().expect("prepared above");
    let terms = running()
        .enumerate()
        .map(|(j, (_, i, b, _, off))| (prepared(j), operand(i), off + b - budget));
    ops.dot_product(module, &mut wide, terms, &mut scratch);
    res.set_k((budget + delta).into());
    module.ckks_round(res, &wide, &mut scratch).map_err(lift)?;
    Ok(true)
}
