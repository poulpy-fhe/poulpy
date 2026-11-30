//! The derived GBFV polynomial evaluation, composed of GBFV operations driving the core BSGS
//! engine.
//!
//! The core engine owns the schedule: the baby steps over the stored powers, and the giant
//! steps as a binary tree that prepares each giant power once per level. Every operation
//! is a GBFV one: a coefficient multiplies a ciphertext as its flattened representative,
//! prepared beforehand ([`GBFVRightOperandPrepared`]); a constant term is added as its scaled
//! message ([`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled)); a giant power is
//! prepared with `t` in it ([`GBFVLeftOperandPrepared`]).

use anyhow::{Result, bail};
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEShift, GLWEZero,
    api::{GLWEBSGSOps, GLWEBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        BabyStep, Basis, Degree, GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout,
        GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos, ModuleCoreAlloc, Parity, PowerBasis, PowerBasisProducts,
        SetK, TorusPrecision, power_basis_gen_count,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    api::{GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVCiphertextViewMut,
        GBFVInfos, GBFVLeftOperandPrepared, GBFVPlaintextAlloc, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextOwned, GBFVPlaintextScaled, GBFVPlaintextScaledAlloc, GBFVPlaintextToBackendRef, GBFVPolynomialCoefficient,
        GBFVPolynomialPrepared, ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        coeffs::upload_coeffs,
        layout_at,
        validation::{
            check_plaintext_operand, check_polynomial_coefficients, check_polynomial_evaluation_operands,
            check_polynomial_prepare_operands, check_scratch,
        },
    },
    oep::{GBFVAddImpl, GBFVModSwitchImpl, GBFVMulImpl},
};

/// The GBFV operations of the BSGS evaluation, with the plaintext modulus the giant powers
/// are prepared with and the precision dropped per product
/// ([`GBFVPolynomialPrepared::level_drop`]).
pub(crate) struct GBFVBSGSOps<'a, BE: Backend> {
    pub(crate) ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
    pub(crate) level_drop: TorusPrecision,
}

/// The precision of a product of factors of the precisions `a` and `b` with the drop `drop`:
/// the lower of the two less `drop`, at least one bit.
fn product_k(a: TorusPrecision, b: TorusPrecision, drop: TorusPrecision) -> TorusPrecision {
    TorusPrecision(a.min(b).as_u32().saturating_sub(drop.as_u32()).max(1))
}

/// An evaluated baby step: the block's value and the degree the giant steps pair it by.
pub(crate) struct GBFVEvaluatedBabyStep<BE: Backend> {
    pub(crate) degree: usize,
    pub(crate) value: GBFVCiphertextOwned<BE>,
}

impl<BE: Backend> BabyStep<BE> for GBFVEvaluatedBabyStep<BE> {
    type Value = GBFVCiphertextOwned<BE>;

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

impl<BE, A, R> GLWEBSGSOps<BE, GBFVCiphertextOwned<BE>, GBFVPolynomialCoefficient<BE>, A, R> for GBFVBSGSOps<'_, BE>
where
    A: GBFVCiphertextToBackendRef<BE>,
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>: GBFVCiphertextAlloc<BE> + GBFVLeftOperandPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    R: GBFVCiphertextToBackendMut<BE>,
{
    type Prepared = GBFVLeftOperandPrepared<BE>;

    /// Zeroes `res`, which records the plaintext modulus of `seed`.
    fn init_accumulator(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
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
        res: &mut GBFVCiphertextOwned<BE>,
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
        res: &mut GBFVCiphertextOwned<BE>,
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

    /// `res += a c`, `c` the prepared coefficient `pt`: nothing for a zero coefficient.
    fn mul_add_pt(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        a: &A,
        pt: &GBFVPolynomialCoefficient<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let c = match pt {
            GBFVPolynomialCoefficient::Term(c) => c,
            GBFVPolynomialCoefficient::Zero => return Ok(()),
            GBFVPolynomialCoefficient::Constant(_) => bail!("gbfv polynomial evaluation: the constant term is not multiplied"),
        };
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&res.glwe_layout());
        module.gbfv_mul_pt(&mut product, a, c, &mut rest)?;
        module.gbfv_add_assign(res, &product, &mut rest)
    }

    /// `a` prepared with `t` in it, once per giant-step level.
    fn prepare_right(&self, module: &Module<BE>, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<Self::Prepared> {
        let mut prepared: GBFVLeftOperandPrepared<BE> = module.gbfv_left_operand_prepared_alloc_from_infos(a, self.ptxt_mod);
        module.gbfv_left_operand_prepare(&mut prepared, a, self.ptxt_mod, scratch)?;
        Ok(prepared)
    }

    fn mul_prepared_assign<H>(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        prepared: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetTensorKey<BE>,
    {
        if self.level_drop.as_u32() == 0 {
            return module.gbfv_mul_prepared_assign(res, prepared, tsk, scratch);
        }
        // The product at the lower precision of its factors less the drop, into a temporary,
        // then copied exactly into `res` narrowed to it.
        let giant_k: TorusPrecision = TorusPrecision(prepared.scaled_k().as_u32() - prepared.t_k().as_u32());
        let k: TorusPrecision = product_k(res.k(), giant_k, self.level_drop);
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout_at(&*res, k));
        module.gbfv_mul_prepared(&mut product, &*res, prepared, tsk, &mut rest)?;
        res.set_k(k);
        module.gbfv_mod_switch(res, &product, &mut rest)
    }

    fn add_assign(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_add_assign(res, a, scratch)
    }

    /// `src` normalized into `res`, which records its plaintext modulus and no noise estimate.
    fn copy(
        &self,
        module: &Module<BE>,
        res: &mut R,
        src: &GBFVCiphertextOwned<BE>,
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
pub(crate) fn required_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> Vec<usize> {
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
    let levels: usize = poly.baby_steps().len().next_power_of_two().trailing_zeros() as usize;
    powers.extend((0..levels).map(|l| base << l));
    powers
}

/// Scratch of [`gbfv_polynomial_prepare_host_derived`] through a plaintext modulus prepared at
/// the layout of `ptxt_mod_infos`: the largest of the scaling of `el`, sized at the ciphertext
/// degree, which covers an `el` of any degree dividing it, the product of its message by a
/// coefficient and the preparation of a multiplier from it.
pub(crate) fn gbfv_polynomial_prepare_host_tmp_bytes_derived<BE, M>(module: &Module<BE>, ptxt_mod_infos: &M) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GLWEMulPlain<BE>,
    M: GBFVPlaintextModulusPreparedInfos,
{
    let scaled: GLWEPlaintextLayout = ptxt_mod_infos.scaled_layout();
    module
        .gbfv_plaintext_scale_tmp_bytes(&element_layout(ptxt_mod_infos), ptxt_mod_infos)
        .max(module.glwe_mul_plain_tmp_bytes(&scaled, &scaled, &constant_layout(ptxt_mod_infos)))
        .max(module.gbfv_right_operand_prepare_scaled_tmp_bytes(ptxt_mod_infos))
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

/// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` into `res`, allocated for `coeffs`, for its
/// evaluation under the plaintext modulus of `ptxt_mod`, `el = 1` when absent, on the backend.
/// Its coefficients are split into baby steps of `2^log_split` powers. `el` is scaled once onto
/// the torus, `y_el = round_k(el tau)`, the message `el / t` as encryption scales it. For each
/// non-zero coefficient `c`, its message `y_c = c y_el`, `c el / t` on the torus, is the core
/// `glwe_mul_plain` of `y_el` by `c`, staged as a constant plaintext, at the offset of its
/// width, exact; the constant term of a block keeps `y_c` as its scaled addend, and any other
/// coefficient takes `round(t y_c)`, the flattened representative of `c el` modulo `t`,
/// prepared as a multiplier. `c` and `el` lie within the plaintext width `ptxt_mod` serves, so
/// the rounding of `y_el`, at most `2^-(k + 1) + 2^-(k + 10)`, times `c` and `|t|_1`, stays far
/// below `1 / 2`. Refuses, before writing, a `res` allocated for other coefficients or another
/// plaintext modulus layout.
pub(crate) fn gbfv_polynomial_prepare_host_derived<BE, P>(
    module: &Module<BE>,
    res: &mut GBFVPolynomialPrepared<BE>,
    coeffs: &[IBig],
    el: Option<&P>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    P: GBFVPlaintextToBackendRef<BE>,
    Module<BE>: GBFVPlaintextAlloc<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextScaledAlloc<BE>
        + GBFVAddOps<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEMulPlain<BE>,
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
        gbfv_polynomial_prepare_host_tmp_bytes_derived(module, ptxt_mod),
        scratch.available(),
    )?;

    // `y_el = round_k(el tau)`, `el = 1` when absent.
    let mut y_el: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
    match el {
        Some(el) => module.gbfv_plaintext_scale(&mut y_el, el, ptxt_mod, scratch)?,
        None => {
            let layout: GLWEPlaintextLayout = element_layout(ptxt_mod);
            let mut one: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(layout.n, layout.base2k, layout.k);
            let mut values: Vec<IBig> = vec![IBig::ZERO; layout.n.as_usize()];
            values[0] = IBig::ONE;
            upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut one), &values);
            module.gbfv_plaintext_scale(&mut y_el, &one, ptxt_mod, scratch)?;
        }
    }

    let constant: GLWEPlaintextLayout = constant_layout(ptxt_mod);
    let offset: usize = constant.k.as_usize();
    let mut staged: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&constant);
    let mut values: Vec<IBig> = vec![IBig::ZERO; constant.n.as_usize()];
    let mut stage = |staged: &mut GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>, c: &IBig| {
        values[0] = c.clone();
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(staged), &values);
    };

    let mut y_c: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
    let base: usize = res.base();
    for (block, start) in res.baby_steps.iter_mut().zip((0..=degree).step_by(base)) {
        for (coeff, c) in block.coeffs.iter_mut().zip(&coeffs[start..]) {
            match coeff {
                GBFVPolynomialCoefficient::Zero => {}
                GBFVPolynomialCoefficient::Constant(scaled) => {
                    stage(&mut staged, c);
                    module.glwe_mul_plain(offset, scaled.inner_mut(), &y_el, &staged, scratch);
                    scaled.set_ptxt_mod(recorded.clone());
                }
                GBFVPolynomialCoefficient::Term(prepared) => {
                    stage(&mut staged, c);
                    module.glwe_mul_plain(offset, y_c.inner_mut(), &y_el, &staged, scratch);
                    y_c.set_ptxt_mod(recorded.clone());
                    module.gbfv_right_operand_prepare_scaled(prepared, &y_c, ptxt_mod, scratch)?;
                }
            }
        }
    }
    res.ptxt_mod = Some(recorded);
    Ok(())
}

/// Scratch of [`gbfv_polynomial_eval_derived`] for a destination of the layout of
/// `res_infos`, a ciphertext of the layout of `x_infos`, the polynomial `poly`, a plaintext
/// modulus prepared at the layout of `ptxt_mod_infos` and the tensor key of `tsk`: the copy of
/// `x` and every power the evaluation of `poly` stores ([`stored_powers`]), each carved at the
/// layout of `x`, beside the largest query of the operations it runs at that layout, the copy
/// into the destination aside, a product of a baby-step term or of a giant step together with
/// its temporary at that layout.
pub(crate) fn gbfv_polynomial_eval_tmp_bytes_derived<BE, R, A, M, T>(
    module: &Module<BE>,
    res_infos: &R,
    x_infos: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod_infos: &M,
    tsk: &T,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>: GBFVLeftOperandPreparedFactory<BE> + GLWEShift<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    M: GBFVPlaintextModulusPreparedInfos,
    T: GGLWEInfos,
{
    let product: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(x_infos));
    let mod_switch: usize = module.gbfv_mod_switch_tmp_bytes(x_infos, x_infos);
    let mul_prepared: usize = module.gbfv_mul_prepared_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod_infos, tsk);
    let steps: usize = [
        module.gbfv_mul_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod_infos, tsk),
        module.gbfv_square_tmp_bytes(x_infos, x_infos, ptxt_mod_infos, tsk),
        mul_prepared,
        product
            + module
                .gbfv_mul_pt_tmp_bytes(x_infos, x_infos, &ptxt_mod_infos.t_layout())
                .max(module.gbfv_add_tmp_bytes(x_infos.size())),
        module.gbfv_left_operand_prepare_tmp_bytes(x_infos, ptxt_mod_infos),
        product + mul_prepared.max(mod_switch),
        mod_switch,
        module.glwe_shift_tmp_bytes(res_infos.max_size().max(x_infos.max_size())),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    stored_powers(poly) * product + steps
}

/// Writes `f(x)` into `res`, `f` precomputed by [`gbfv_polynomial_prepare_host_derived`]:
/// the powers of `x` the evaluation reads, each of depth `ceil(log2(power))`, by
/// `gbfv_square` for a power of two and `gbfv_mul` of its top power of two by the
/// rest otherwise, scheduled by core's power-basis generator; each baby step by the core
/// `glwe_eval_baby_step`, with the precomputed
/// coefficients; and the giant steps by the core `glwe_eval_giant_steps`, which prepares each
/// giant power once per level with `t` in it. Every operation is a GBFV one through
/// [`GBFVBSGSOps`]. The copy of `x` and its powers live through this one evaluation, so they
/// are carved from the arena; the baby steps and the prepared giant powers stay on the heap,
/// as in the CKKS evaluation. `res` records `t` and no noise estimate.
pub(crate) fn gbfv_polynomial_eval_derived<BE, D, A, H>(
    module: &Module<BE>,
    res: &mut D,
    x: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>: GBFVCiphertextAlloc<BE>
        + GBFVLeftOperandPreparedFactory<BE>
        + GLWEZero<BE>
        + GLWEShift<BE>
        + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GBFVCiphertextToBackendMut<BE>,
    A: GBFVCiphertextToBackendRef<BE>,
    H: GetTensorKey<BE> + GGLWEInfos,
{
    const OP: &str = "gbfv_polynomial_eval";
    let recorded = check_polynomial_evaluation_operands(OP, module.n(), &*res, x, poly, ptxt_mod)?.clone();
    check_scratch(
        OP,
        gbfv_polynomial_eval_tmp_bytes_derived(module, &*res, x, poly, ptxt_mod, tsk),
        scratch.available(),
    )?;
    // The powers of `x`, at its layout.
    let (mut x_copy, mut scratch) = scratch.borrow().take_gbfv_ciphertext_scratch(&x.glwe_layout());
    module.glwe_lsh(&mut x_copy, x, 0, &mut scratch);
    x_copy.set_ptxt_mod(recorded);
    let mut basis: PowerBasis<GBFVCiphertextViewMut<'_, BE>> = PowerBasis::new(Basis::Monomial, x_copy);
    let level_drop: TorusPrecision = poly.level_drop();
    let powers: Vec<usize> = required_powers(poly);
    let products: GBFVPowerProducts<'_, BE, H> = GBFVPowerProducts {
        module,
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

    let ops: GBFVBSGSOps<'_, BE> = GBFVBSGSOps { ptxt_mod, level_drop };
    let x_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds x").glwe_layout();
    let mut baby_steps: Vec<GBFVEvaluatedBabyStep<BE>> = Vec::with_capacity(poly.baby_steps().len());
    for coeffs in poly.baby_steps() {
        let mut value: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&x_layout);
        module.glwe_eval_baby_step::<_, _, _, GBFVCiphertextViewMut<'_, BE>, _>(
            &ops,
            &mut value,
            poly.parity(),
            coeffs.coefficients(),
            &basis,
            &mut scratch,
        )?;
        if level_drop.as_u32() > 0 && baby_k < value.k() {
            module.gbfv_mod_switch_assign(&mut value, baby_k, &mut scratch)?;
        }
        baby_steps.push(GBFVEvaluatedBabyStep {
            degree: coeffs.len() - 1,
            value,
        });
    }
    module.glwe_eval_giant_steps::<_, D, _, GBFVCiphertextOwned<BE>, GBFVPolynomialCoefficient<BE>, GBFVCiphertextViewMut<'_, BE>, _, H>(
        &ops,
        res,
        &mut baby_steps,
        &basis,
        tsk,
        &mut scratch,
    )?;
    res.set_noise(None);
    Ok(())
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
    BE: GBFVMulImpl + 'a,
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
