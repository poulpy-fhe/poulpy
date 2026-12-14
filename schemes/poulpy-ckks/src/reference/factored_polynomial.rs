use std::cell::RefCell;

use crate::{
    CKKSCtBounds, CKKSError, CKKSInfos, CKKSLayout, CKKSResult, GLWEPlaintextInfos, Scale, SetCKKSInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSDotProductOps, CKKSMulAddOps, CKKSMulOps, CKKSPow2Ops, CKKSRightOperandPreparedFactory,
        CKKSRoundOps, CKKSSubOps,
    },
    ckks_bail, ckks_ensure_operand, ckks_offset_unary, ensure_plaintext_degree_embeds,
    error::{checked_log_budget_sub, checked_mul_ct_log_budget, checked_mul_pt_log_budget, ensure_base2k_match},
    layouts::{
        CKKSCiphertextViewRef, ScratchArenaTakeCKKSCiphertext,
        mul::{
            CKKSRightOperandPreparedSlot, CnvPVecLSlot, CnvSide, Left, take_ckks_right_operand_prepared_slots,
            take_cnv_pvec_slots,
        },
        validation::{ensure_masked_constants, ensure_scratch, product_key_k, unkeyed_layout},
    },
    mul_ct_log_delta, mul_pt_log_delta,
    oep::derived::polynomial_evaluation::eval_shaped_baby_linear_combination_tmp_bytes,
    polynomial::{EncodedFactoredPolynomial, Factor, FactorUpdate, FactoredPolynomial, program_has_products},
    reference::mul::tensor_key_at,
    shaping::product_depth,
};
use poulpy_core::{
    GLWEBytesOf, GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare, GLWELeftOperandRef, GLWEMulPlain, GLWENormalize,
    GLWEZero, glwe_left_operand_prepare,
    layouts::{
        GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEPlaintextMeta, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey,
        IntPolyInfos, LWEInfos, Rank, TorusPrecision,
    },
    oep::GLWEMulPlainImpl,
    recycled,
};
use poulpy_hal::{
    api::{CnvOps, ModuleN},
    layouts::{Backend, Module, PrepareHint, Ring, ScratchArena, Standard},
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
            + CKKSDotProductOps<BE, Rg>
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
        // A selected operation's query need not cover a narrower width from a wider one, so each is also asked at the
        // widths the evaluation writes: the result's, each input's, and the first input's, which the temporaries take.
        let at = |ct: &dyn CKKSCtBounds| CKKSLayout {
            glwe_layout: ct.glwe_layout(),
            meta: ct.meta(),
        };
        let dsts: Vec<CKKSLayout> = vec![bound, out, at(res), at(a[0])];
        let srcs: Vec<CKKSLayout> = std::iter::once(bound).chain(a.iter().map(|v| at(*v))).collect();
        let program = poly.program();
        let mut nested = self
            .ckks_add_tmp_bytes(width)
            .max(self.ckks_sub_tmp_bytes(width))
            .max(self.ckks_mul_pow2_tmp_bytes(width));
        // Only products read the key, so a program without one is sized whatever key layout it is given.
        let products = program_has_products(program);
        for src in &srcs {
            if products {
                nested = nested.max(self.ckks_right_operand_prepare_tmp_bytes(src));
            }
            for dst in &dsts {
                nested = nested.max(self.ckks_copy_tmp_bytes(dst, src));
                if products {
                    nested = nested.max(self.ckks_square_tmp_bytes(dst, src, tsk));
                    for other in &srcs {
                        nested = nested.max(self.ckks_mul_tmp_bytes(dst, src, other, tsk));
                    }
                }
            }
        }
        for t in 0..program.table_sizes().len() {
            let table = poly.table(t);
            let pt_n = table.iter().map(|c| c.n().as_usize()).max().unwrap_or(1);
            let pt_size = table.iter().map(|c| c.max_size()).max().unwrap_or(1);
            // The full-layout weighted sum is the selected dot product, at the table's largest degree and width.
            let pt = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: pt_n.into(),
                    base2k: bound.base2k(),
                    k: (pt_size * bound.base2k().as_usize()).into(),
                    rank: Rank(0),
                },
                meta: GLWEPlaintextMeta::default(),
            };
            for (dst, src) in dsts.iter().flat_map(|dst| srcs.iter().map(move |src| (dst, src))) {
                nested = nested.max(self.ckks_dot_product_pt_tmp_bytes(dst, src, &pt));
            }
            if matches!(widest.slot_layout(), SlotLayout::Replicated(_)) {
                nested = nested.max(eval_shaped_baby_linear_combination_tmp_bytes::<BE, _, _, Rg>(
                    self, &bound, pt_size,
                ));
            }
            for &j in program.coefficients_read(t) {
                let c = &table[j];
                for (dst, src) in dsts.iter().flat_map(|dst| srcs.iter().map(move |src| (dst, src))) {
                    nested = nested
                        .max(self.ckks_mul_pt_tmp_bytes(dst, src, c))
                        .max(self.ckks_mul_add_pt_tmp_bytes(dst, src, c));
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
            + CKKSDotProductOps<BE, Rg>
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
            + CKKSRoundOps<BE, Rg>
            + CKKSDotProductOps<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<BE, Rg>,
    {
        validate_operands(self, res, a, poly)?;
        let key_k = ensure_budget(OP, res, a, poly)?;
        let first = a[0];
        if carved_bytes::<BE, _, _, Rg>(self, poly.program(), a).is_none() {
            ckks_bail!("{OP}: the temporaries and prepared operands overflow usize");
        }
        let bytes = match key_k {
            Some(k) => self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &tensor_key_at(OP, tsk, k)?),
            None => self.ckks_eval_poly_factored_tmp_bytes_reference(res, a, poly, &unkeyed_layout(first)),
        };
        ensure_scratch(OP, scratch, bytes)?;
        let program = poly.program();
        let (mut temporaries, arena) = scratch.borrow().take_ckks_ciphertext_slice_scratch::<_, Rg>(
            program.temporaries(),
            &first.glwe_layout(),
            first.meta(),
        );
        let (mut prepared, arena) =
            take_ckks_right_operand_prepared_slots::<_, Rg, _>(arena, program.prepared_operands(), &prepared_layout(a));
        let (left, mut arena) = take_cnv_pvec_slots(arena, left_slots(program, a), left_shape(a), |slot| slot);
        let ops = CKKSFactoredOps::new(OP, left, program.input_count() + program.steps().len());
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

/// The degree, columns and limbs of every left operand slot: the inputs', at the widest allocation among them.
fn left_shape<A: CKKSCtBounds>(a: &[&A]) -> (usize, usize, usize) {
    let first = a[0];
    (first.n().as_usize(), first.rank().as_usize() + 1, prepared_layout(a).size())
}

/// The left operand slots of the shaped weighted sums of `program` on `a`, none on the full layout: the most values
/// read by a weighted sum and not yet released at once.
fn left_slots<A: CKKSCtBounds>(program: &FactoredPolynomial, a: &[&A]) -> usize {
    if a[0].slot_layout() == SlotLayout::Full {
        return 0;
    }
    let mut held = vec![false; program.input_count() + program.steps().len()];
    let (mut live, mut peak) = (0, 0);
    for (i, step) in program.steps().iter().enumerate() {
        if let Factor::WeightedSum { values, .. } = &step.factor {
            for &v in values {
                live += usize::from(!std::mem::replace(&mut held[v], true));
            }
            peak = peak.max(live);
        }
        for &v in program.release_after(i) {
            live -= usize::from(std::mem::take(&mut held[v]));
        }
    }
    peak
}

/// The temporaries, prepared right operands and left operand slots `program` carves at the layouts of `a`.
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
    let (n, cols, size) = left_shape(a);
    let left = left_slots(program, a).checked_mul(BE::scratch_aligned(Left::bytes_of::<BE>(n, cols, size)))?;
    temporaries.checked_add(prepared)?.checked_add(left)
}

/// The left operands of the values the shaped weighted sums read, a slot per value live at once, each prepared at the
/// first weighted sum reading its value and freed at the value's release.
struct LeftOperands<'a, BE: Backend + 'a, Rg: Ring> {
    slots: Vec<CnvPVecLSlot<'a, BE, Rg>>,
    /// The slot holding the left operand of each value, by value number.
    held: Vec<Option<usize>>,
    /// The slots no value holds.
    free: Vec<usize>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> LeftOperands<'a, BE, Rg> {
    /// Prepares `t`, the value `v`, as a left operand of degree `n` and `cols` columns, unless a slot holds it.
    fn prepare<A>(&mut self, module: &Module<BE>, v: usize, t: &A, (n, cols): (usize, usize), scratch: &mut ScratchArena<'_, BE>)
    where
        Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        if self.held[v].is_some() {
            return;
        }
        let s = self
            .free
            .pop()
            .expect("a slot per value read by a weighted sum and live at once");
        self.slots[s].reshape(n, cols, t.size());
        glwe_left_operand_prepare(module, &mut self.slots[s], t, t.k().as_usize(), scratch);
        self.held[v] = Some(s);
    }

    /// The left operand of the value `v`.
    fn get(&self, v: usize) -> &CnvPVecLSlot<'a, BE, Rg> {
        &self.slots[self.held[v].expect("prepared above")]
    }

    fn release(&mut self, v: usize) {
        if let Some(s) = self.held[v].take() {
            self.free.push(s);
        }
    }
}

/// The CKKS arithmetic of a factored evaluation, with the left operands and the term lists its fused weighted sums
/// keep for the whole evaluation.
pub(crate) struct CKKSFactoredOps<'a, BE: Backend + 'a, Rg: Ring> {
    /// The public method the evaluation serves, which its refusals carry.
    op: &'static str,
    /// The left operands the shaped weighted sums take.
    operands: RefCell<LeftOperands<'a, BE, Rg>>,
    /// The views of the weighted sums, and the left operands, plaintexts and offsets of their dot products, allocated
    /// once for the evaluation and refilled, each list of borrows kept at another lifetime or element type between
    /// fills.
    views: RefCell<Vec<CKKSCiphertextViewRef<'a, BE, Rg>>>,
    left: RefCell<Vec<&'a ()>>,
    plain: RefCell<Vec<&'a ()>>,
    offsets: RefCell<Vec<usize>>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> CKKSFactoredOps<'a, BE, Rg> {
    /// The policy of an evaluation of `values` values, its shaped weighted sums preparing into `slots`.
    pub(crate) fn new(op: &'static str, slots: Vec<CnvPVecLSlot<'a, BE, Rg>>, values: usize) -> Self {
        let free = (0..slots.len()).rev().collect();
        Self {
            op,
            operands: RefCell::new(LeftOperands {
                slots,
                held: vec![None; values],
                free,
            }),
            views: RefCell::new(Vec::new()),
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
        self.operands.borrow_mut().release(value);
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
        + CKKSRoundOps<BE, Rg>
        + CKKSDotProductOps<BE, Rg>,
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
        let log_budget = checked_log_budget_sub(self.op, seed.log_budget(), ckks_offset_unary(&*dst, &seed)).map_err(lift)?;
        dst.set_log_delta(seed.log_delta());
        dst.set_log_budget(log_budget);
        dst.set_slots(seed.slots());
        dst.set_log_sparsity(seed.log_sparsity());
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
        operands: &[GLWEBackendRef<'_, BE, Rg>],
        values: &[usize],
        coefficients: &[usize],
        table: &[P],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> anyhow::Result<bool> {
        let mut views: Vec<CKKSCiphertextViewRef<'_, BE, Rg>> = recycled(self.views.take());
        views.extend(operands.iter().map(|a| CKKSCiphertextViewRef::of(a)));
        let fused = baby_linear_combination(self, module, dst, &views, values, coefficients, table, scratch);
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
/// `MultiplicationPrecisionUnderflow` under `op` for a product its operands cannot pay. A sum keeps the smaller scale
/// and budget of its terms, a weighted sum starting from its last term as its composed sequence does, and a step lands
/// at most at the `k` its destination holds: the first input's in a temporary it resets, the taken-over value's in
/// place, `res.k()` for the last step. Returns the widest width a product's relinearization decomposes, at which
/// [`tensor_key_at`] looks its key up, `None` for a program without a product.
pub(crate) fn ensure_budget<R, A, P>(
    op: &'static str,
    res: &R,
    inputs: &[&A],
    poly: &EncodedFactoredPolynomial<'_, P>,
) -> CKKSResult<Option<TorusPrecision>>
where
    R: CKKSCtBounds,
    A: CKKSCtBounds,
    P: CKKSCtBounds,
{
    let program = poly.program();
    let slot_layout = inputs[0].slot_layout();
    // Each value as its `(log_delta, log_budget)`.
    let mut values: Vec<(usize, usize)> = Vec::with_capacity(inputs.len() + program.steps().len());
    values.extend(inputs.iter().map(|a| (a.log_delta(), a.log_budget())));
    let k = |(delta, budget): (usize, usize)| delta + budget;
    let land = |(delta, budget): (usize, usize), held: usize| (delta, budget.min(held.saturating_sub(delta)));
    let sum =
        |(a_delta, a_budget): (usize, usize), (b_delta, b_budget): (usize, usize)| (a_delta.min(b_delta), a_budget.min(b_budget));
    let mut key_k: Option<TorusPrecision> = None;
    let mut product = |a: (usize, usize), b: (usize, usize), held: usize| -> CKKSResult<(usize, usize)> {
        let budget = checked_mul_ct_log_budget(op, a.1, b.1, a.0, b.0)?;
        let value = land((mul_ct_log_delta(a.0, b.0), budget), held);
        let width = product_key_k(k(a).max(k(b)).into(), k(value), product_depth(slot_layout, value.0));
        key_k = key_k.max(Some(width));
        Ok(value)
    };
    let pt_product = |(a_delta, a_budget): (usize, usize), pt: &P| -> CKKSResult<(usize, usize)> {
        let budget = checked_mul_pt_log_budget(op, a_budget, pt.log_budget(), a_delta, pt.log_delta())?;
        Ok((mul_pt_log_delta(a_delta), budget))
    };
    for (i, step) in program.steps().iter().enumerate() {
        let held = match (program.temporary(i), program.reuse(i)) {
            (Some(_), Some(v)) => k(values[v]),
            (Some(_), None) => inputs[0].k().as_usize(),
            (None, _) => res.k().as_usize(),
        };
        let mut value = match &step.factor {
            Factor::PrepareRight(v) => values[*v],
            Factor::Value(v) | Factor::Zero(v) => land(values[*v], held),
            Factor::Square(v) => product(values[*v], values[*v], held)?,
            Factor::Product(a, b) => product(values[*a], values[*b], held)?,
            Factor::PreparedProduct(a, b) => {
                let a = land(values[*a], held);
                product(a, values[*b], k(a))?
            }
            Factor::WeightedSum {
                table,
                values: terms,
                coefficients,
                ..
            } => {
                let mut value = values[terms[terms.len() - 1]];
                for (&v, &c) in terms.iter().zip(coefficients) {
                    value = sum(value, pt_product(values[v], poly.plaintext((*table, c)))?);
                }
                land(value, held)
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
    Ok(key_k)
}

/// A CKKS error in an `anyhow` chain, an internal one by its own context so that it reads the same once recovered.
fn lift(e: CKKSError) -> anyhow::Error {
    match e {
        CKKSError::Internal(e) => e,
        e => e.into(),
    }
}

/// The terms of a baby step at the rule of their products by their constants, against the running smallest budget
/// from that of the last term: `(term, constant index, budget, scale, offset)`, ending at a product the rule refuses.
fn baby_terms<'t, A, P>(
    op: &'static str,
    terms: &'t [A],
    indices: &'t [usize],
    coeffs: &'t [P],
    delta: usize,
) -> impl Iterator<Item = (&'t A, usize, usize, usize, usize)> + 't
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let budget = terms.last().map_or(0, |t| t.log_budget());
    terms.iter().zip(indices).scan(budget, move |budget, (t, &i)| {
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

/// The budget a combination of `terms` by the constants `indices` names lands at, the smallest of their products', or
/// `None` when a product is refused, lands at another scale than `delta`, or at an offset below a limb of `2^kb`.
fn baby_budget<A, P>(op: &'static str, terms: &[A], indices: &[usize], coeffs: &[P], delta: usize, kb: usize) -> Option<usize>
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let mut budget = terms.last()?.log_budget();
    let mut count = 0;
    for (_, _, b, d, off) in baby_terms(op, terms, indices, coeffs, delta) {
        if d != delta || off < kb {
            return None;
        }
        budget = budget.min(b);
        count += 1;
    }
    (count == terms.len()).then_some(budget)
}

/// `res = Σ_t terms[t]·coeffs[indices[t]]` in one pass, the shaped combination on a replicated layout, `values[t]` the
/// value number of `terms[t]` for its prepared left operand. Returning `false` leaves `res` untouched and selects the
/// seeded sequence, also when `res` cannot hold the combination's width.
#[allow(clippy::too_many_arguments)]
fn baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[A],
    values: &[usize],
    indices: &[usize],
    coeffs: &[P],
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg> + CKKSDotProductOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
{
    let Some(seed) = terms.last() else {
        return Ok(false);
    };
    // `π_S = 1` on the full layout, which the label proves: the constants multiply as integers.
    if let SlotLayout::Replicated(_) = coeffs[indices[0]].slot_layout() {
        return shaped_baby_linear_combination(ops, module, res, terms, values, indices, coeffs, scratch);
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
    if kb == 0 || terms.iter().zip(indices).any(|(t, &i)| !fits(t, &coeffs[i])) {
        return Ok(false);
    }
    let Some(budget) = baby_budget(ops.op, terms, indices, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.k().as_usize() {
        return Ok(false);
    }
    let (mut a, mut b): (Vec<&A>, Vec<&P>) = (recycled(ops.left.take()), recycled(ops.plain.take()));
    a.extend(terms);
    b.extend(indices.iter().map(|&i| &coeffs[i]));
    let summed = module.ckks_dot_product_pt(res, &a, &b, scratch);
    ops.left.replace(recycled(a));
    ops.plain.replace(recycled(b));
    summed.map_err(lift)?;
    Ok(true)
}

/// `res = Σ_t terms[t]·coeffs[indices[t]]·π_S` on a replicated layout: each product with its masked constant, at the
/// offset of the scalar combination, is added in the transform domain at the shaping depth of a product under the
/// common scale ([`GLWEMulPlain::glwe_mul_plain_sum`]), and the sum is rounded once with shaping. The value
/// `values[t]` is prepared as a left operand once for the evaluation, in `ops`. Returns `false` without writing `res`
/// when a term does not share the radix and scales of the others.
#[allow(clippy::too_many_arguments)]
fn shaped_baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[A],
    values: &[usize],
    indices: &[usize],
    coeffs: &[P],
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
{
    use crate::layouts::validation::product_layout;

    let op = ops.op;
    let Some(seed) = terms.last() else {
        return Ok(false);
    };
    let kb = res.base2k().as_usize();
    let delta = seed.log_delta();
    let operand = |i: usize| &coeffs[i];
    let pt_log_delta = operand(indices[0]).log_delta();
    for (t, &i) in terms.iter().zip(indices) {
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

    let Some(budget) = baby_budget(op, terms, indices, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.k().as_usize() {
        return Ok(false);
    }
    let running = || baby_terms(op, terms, indices, coeffs, delta);

    let wide_k = budget + delta + lambda;
    let mut slots = seed.slots();
    let mut log_sparsity = seed.log_sparsity();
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

    let mut operands = ops.operands.borrow_mut();
    let shape = (res.n().as_usize(), res.rank().as_usize() + 1);
    for (t, &v) in terms.iter().zip(values) {
        operands.prepare(module, v, t, shape, scratch);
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
    let terms = running()
        .zip(values)
        .map(|((_, i, b, _, off), &v)| (operands.get(v), operand(i), off + b - budget));
    ops.dot_product(module, &mut wide, terms, &mut scratch);
    res.set_k((budget + delta).into());
    module.ckks_round(res, &wide, &mut scratch).map_err(lift)?;
    Ok(true)
}
