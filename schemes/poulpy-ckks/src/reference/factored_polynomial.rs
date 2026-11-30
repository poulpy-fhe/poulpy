use std::cell::RefCell;

use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout, CKKSResult, GLWEPlaintextInfos, SetCKKSInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSMulAddOps, CKKSMulOps, CKKSPow2Ops, CKKSRightOperandPreparedFactory, CKKSRoundOps,
        CKKSSubOps,
    },
    ckks_bail, ckks_ensure_operand,
    error::{checked_mul_ct_log_budget, checked_mul_pt_log_budget, ensure_base2k_match},
    layouts::{
        CKKSCiphertextViewRef, CKKSRightOperandPrepared, ScratchArenaTakeCKKSCiphertext,
        validation::{ensure_masked_constants, ensure_scratch, unkeyed_layout, widest_product_key_k},
    },
    mul_ct_log_delta,
    oep::derived::polynomial_evaluation::{
        eval_baby_linear_combination_tmp_bytes, eval_shaped_baby_linear_combination_tmp_bytes,
    },
    polynomial::{EncodedFactoredPolynomial, Factor, FactorUpdate, program_has_products},
    reference::polynomial_evaluation::{baby_linear_combination, lift, recycled},
};
use poulpy_core::{
    GLWEBytesOf, GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare, GLWELeftOperandRef, GLWEMulPlain, GLWENormalize,
    GLWEZero,
    layouts::{
        GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos,
        LWEInfos,
    },
    oep::GLWEMulPlainImpl,
};
use poulpy_hal::{
    api::{CnvOps, ModuleN},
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
        let (Some(&first), Some(&widest)) = (a.first(), a.iter().max_by_key(|v| v.k())) else {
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
        program
            .temporaries()
            .checked_mul(BE::scratch_aligned(self.glwe_bytes_of_from_infos(&first.glwe_layout())))
            .and_then(|temporaries| temporaries.checked_add(nested))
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
        let Some(temporary_bytes) = program
            .temporaries()
            .checked_mul(BE::scratch_aligned(self.glwe_bytes_of_from_infos(&first.glwe_layout())))
        else {
            ckks_bail!("{OP}: the temporaries overflow usize");
        };
        // The whole query, its key looked up unchecked: each product keeps its own coverage refusal, and an unanswered
        // lookup leaves the arena past the temporaries to them.
        let bytes = if program_has_products(program) {
            tsk.lookup_tensor_key(widest_product_key_k(a))
                .ok()
                .map(|key| self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &key))
        } else {
            Some(self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &unkeyed_layout(first)))
        };
        ensure_scratch(OP, scratch, bytes.unwrap_or(temporary_bytes))?;
        let (mut temporaries, mut arena) = scratch.borrow().take_ckks_ciphertext_slice_scratch::<_, Rg>(
            program.temporaries(),
            &first.glwe_layout(),
            first.meta(),
        );
        let mut prepared: Vec<Option<CKKSRightOperandPrepared<BE, Rg>>> =
            (0..program.prepared_operands()).map(|_| None).collect();
        let ops = CKKSFactoredOps::new(OP);
        self.glwe_eval_factored(res, a, &mut temporaries, &mut prepared, poly, &ops, tsk, &mut arena)?;
        Ok(())
    }
}

impl<BE: Backend, Rg: Ring> CKKSFactoredPolynomialEvaluationReference<BE, Rg> for Module<BE> {}

/// The CKKS arithmetic of a factored evaluation, with the prepared powers and the term lists its fused baby-step
/// combinations keep for the whole evaluation.
pub(crate) struct CKKSFactoredOps<'a, BE: Backend + 'a, Rg: Ring> {
    /// The public method the evaluation serves, which its refusals carry.
    pub(super) op: &'static str,
    /// The left operand of each power the shaped baby-step combinations take, by value number, prepared at its first
    /// use and reused for the whole evaluation, a step value until its release.
    pub(super) powers: RefCell<Vec<Option<CnvPVecLOwned<BE, Rg>>>>,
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
    pub(super) fn dot_product<'t, R, L, P>(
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
    type Prepared = Option<CKKSRightOperandPrepared<BE, Rg>>;

    fn prepare_right(
        &self,
        module: &Module<BE>,
        dst: &mut Self::Prepared,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<()> {
        let a = CKKSCiphertextViewRef::of(a);
        match dst {
            Some(slot) if slot.glwe_layout() == a.glwe_layout() => module.ckks_right_operand_prepare(slot, &a, scratch),
            _ => module
                .ckks_right_operand_prepare_alloc(&a, PrepareHint::Reuse, scratch)
                .map(|prepared| *dst = Some(prepared)),
        }
        .map_err(lift)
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
        dst.set_log_delta(seed.log_delta());
        // A narrower destination drops budget, as every write into it does.
        dst.set_log_budget(seed.log_budget().min(dst.max_k().as_usize().saturating_sub(seed.log_delta())));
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
        let Some(b) = b else {
            anyhow::bail!("{}: a prepared product reads an empty slot", self.op);
        };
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

/// Runs the scale and budget of every value through the product rules of its step's operations, before any write:
/// `MultiplicationPrecisionUnderflow` for a product its operands cannot pay. An addition keeps the smaller budget, and
/// the truncation into a narrower destination, which only lowers budgets, is left to the step.
fn ensure_budget<A, P>(inputs: &[&A], poly: &EncodedFactoredPolynomial<'_, P>) -> CKKSResult<()>
where
    A: CKKSCtBounds,
    P: CKKSCtBounds,
{
    let program = poly.program();
    let mut values: Vec<(usize, usize)> = Vec::with_capacity(inputs.len() + program.steps().len());
    values.extend(inputs.iter().map(|a| (a.log_delta(), a.log_budget())));
    let product = |(a_delta, a_budget): (usize, usize), (b_delta, b_budget): (usize, usize)| -> CKKSResult<(usize, usize)> {
        let budget = checked_mul_ct_log_budget(OP, a_budget, b_budget, a_delta, b_delta)?;
        Ok((mul_ct_log_delta(a_delta, b_delta), budget))
    };
    let pt_product = |(a_delta, a_budget): (usize, usize), pt: &P| -> CKKSResult<usize> {
        checked_mul_pt_log_budget(OP, a_budget, pt.log_budget(), a_delta, pt.log_delta())
    };
    for step in program.steps() {
        let mut value = match &step.factor {
            Factor::Value(v) | Factor::Zero(v) | Factor::PrepareRight(v) => values[*v],
            Factor::Square(v) => product(values[*v], values[*v])?,
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => product(values[*a], values[*b])?,
            Factor::WeightedSum { table, terms, .. } => {
                let mut value = (values[terms[terms.len() - 1].0].0, usize::MAX);
                for &(v, c) in terms {
                    value.1 = value.1.min(pt_product(values[v], poly.plaintext((*table, c)))?);
                }
                value
            }
        };
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) | FactorUpdate::Sub(v) => value.1 = value.1.min(values[v].1),
                FactorUpdate::MulAddPlaintext(v, pt) => value.1 = value.1.min(pt_product(values[v], poly.plaintext(pt))?),
                FactorUpdate::AddPlaintext(_) | FactorUpdate::MulPow2(_) => {}
            }
        }
        values.push(value);
    }
    Ok(())
}
