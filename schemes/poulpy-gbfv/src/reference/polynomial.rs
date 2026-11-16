//! The GBFV arithmetic of the core BSGS polynomial evaluation.
//!
//! The core engine owns the schedule: the baby steps over the stored powers, and the giant
//! steps as a binary tree that prepares each giant power once per level. Every operation
//! is a GBFV one: a coefficient multiplies a ciphertext as its flattened representative,
//! prepared beforehand ([`GBFVPlaintextPrepared`]); a constant term is added as its scaled
//! message ([`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled)); a giant power is
//! prepared with `t` in it ([`GBFVCiphertextPrepared`]).

use anyhow::{Result, bail};
use dashu_int::IBig;
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::{GLWEBSGSOps, GLWEPolynomialEvaluation},
    layouts::{
        BabyStep, Basis, Degree, GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut,
        GLWEToBackendRef, GetTensorKey, ModuleCoreAlloc, Parity, PowerBasis, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    api::{GBFVAddOps, GBFVCiphertextPreparedFactory, GBFVMulOps, GBFVPlaintextPreparedFactory, GBFVPlaintextScaledFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVCiphertextPrepared, GBFVInfos, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVPlaintextPrepared,
        GBFVPlaintextScaled, GBFVPolynomialBabyStep, GBFVPolynomialPrepared, SetGBFVInfos,
        coeffs::upload_coeffs,
        validation::{check_polynomial_coefficients, check_polynomial_evaluation_operands, check_scratch},
    },
    oep::{GBFVAddImpl, GBFVMulImpl},
};

/// The GBFV operations of the BSGS evaluation, with the plaintext modulus the giant powers
/// are prepared with.
pub(crate) struct GBFVBSGSOps<'a, BE: Backend> {
    pub(crate) ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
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

/// The prepared coefficient of `x^idx` of `coeffs`, refusing the constant term, which is added
/// rather than multiplied.
fn term<BE: Backend>(coeffs: &GBFVPolynomialBabyStep<BE>, idx: usize) -> Result<Option<&GBFVPlaintextPrepared<BE>>> {
    if idx == 0 || idx >= coeffs.len() {
        bail!("gbfv polynomial evaluation: no multiplied coefficient of x^{idx} in the baby step");
    }
    Ok(coeffs.term(idx))
}

impl<BE, R> GLWEBSGSOps<BE, GBFVCiphertextOwned<BE>, GBFVPolynomialBabyStep<BE>, GBFVCiphertextOwned<BE>, R>
    for GBFVBSGSOps<'_, BE>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
{
    type Prepared = GBFVCiphertextPrepared<BE>;

    /// Zeroes `res`, which records the plaintext modulus of `seed`.
    fn init_accumulator(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        seed: &GBFVCiphertextOwned<BE>,
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.glwe_zero(res);
        res.set_noise(None);
        if let Some(t) = seed.ptxt_mod() {
            res.set_ptxt_mod(t.clone());
        }
        Ok(())
    }

    /// Adds the scaled constant term of `coeffs` to `res`, if non-zero.
    fn add_pt_const_assign(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        res_coeff: usize,
        coeffs: &GBFVPolynomialBabyStep<BE>,
        idx: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        if res_coeff != 0 || idx != 0 {
            bail!("gbfv polynomial evaluation: only the constant term is added");
        }
        match coeffs.constant() {
            Some(constant) => module.gbfv_add_pt_assign(res, constant, scratch),
            None => Ok(()),
        }
    }

    /// `res = a c`, `c` the prepared coefficient of `x^idx`: zero for a zero coefficient.
    fn mul_pt_const(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        coeffs: &GBFVPolynomialBabyStep<BE>,
        idx: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        match term(coeffs, idx)? {
            Some(c) => module.gbfv_mul_pt_into(res, a, c, scratch),
            None => {
                module.glwe_zero(res);
                res.set_noise(None);
                if let Some(t) = a.ptxt_mod() {
                    res.set_ptxt_mod(t.clone());
                }
                Ok(())
            }
        }
    }

    /// `res += a c`, `c` the prepared coefficient of `x^idx`: nothing for a zero coefficient.
    fn mul_add_pt_const(
        &self,
        module: &Module<BE>,
        res: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        coeffs: &GBFVPolynomialBabyStep<BE>,
        idx: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let Some(c) = term(coeffs, idx)? else {
            return Ok(());
        };
        let mut product: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&*res);
        module.gbfv_mul_pt_into(&mut product, a, c, scratch)?;
        module.gbfv_add_assign(res, &product, scratch)
    }

    /// `a` prepared with `t` in it, once per giant-step level.
    fn prepare_right(
        &self,
        module: &Module<BE>,
        a: &GBFVCiphertextOwned<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self::Prepared> {
        let mut prepared: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(a, self.ptxt_mod);
        module.gbfv_ciphertext_prepare(&mut prepared, a, self.ptxt_mod, scratch)?;
        Ok(prepared)
    }

    fn mul_prepared_assign<H>(
        &self,
        module: &Module<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        prepared: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetTensorKey<BE>,
    {
        module.gbfv_mul_prepared_assign(dst, prepared, tsk, scratch)
    }

    fn add_assign(
        &self,
        module: &Module<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        module.gbfv_add_assign(dst, a, scratch)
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

/// The number of powers per baby step of a polynomial of `degree`: `2^ceil(bit_len(degree) /
/// 2)`, at least 2, so a block starts at an even power and keeps the polynomial's parity.
pub(crate) fn log_split(degree: usize) -> usize {
    let bits: usize = (usize::BITS - degree.leading_zeros()) as usize;
    bits.div_ceil(2).max(1)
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

/// Scratch of [`gbfv_polynomial_prepare_host_reference`]: the larger of the preparation of a
/// multiplier and the scaling of a constant term, for a constant plaintext at the ciphertext
/// degree on the plaintext width `ptxt_mod` serves.
pub(crate) fn gbfv_polynomial_prepare_host_tmp_bytes_reference<BE>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl,
{
    let stage: GLWEPlaintextLayout = coefficient_layout(ptxt_mod);
    module
        .gbfv_plaintext_prepare_tmp_bytes(&stage, ptxt_mod)
        .max(module.gbfv_plaintext_scale_tmp_bytes(&stage, ptxt_mod))
}

/// The plaintext a coefficient is staged in: the constant polynomial at the ciphertext degree,
/// on the widest plaintext `ptxt_mod` serves.
fn coefficient_layout<BE: Backend>(ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: ptxt_mod.n(),
        base2k: ptxt_mod.base2k(),
        k: ptxt_mod.pt_k(),
    }
}

/// Precomputes `f(x) = sum_i coeffs[i] x^i` for its evaluation under the plaintext modulus of
/// `ptxt_mod`: its coefficients split into baby steps of `2^log_split` powers, and each
/// non-zero coefficient staged as a constant plaintext, uploaded once, then reduced modulo `t`
/// and prepared as a multiplier on the backend by `gbfv_plaintext_prepare`, or, for the
/// constant term of a block, scaled onto the torus by `gbfv_plaintext_scale`.
pub(crate) fn gbfv_polynomial_prepare_host_reference<BE>(
    module: &Module<BE>,
    coeffs: &[IBig],
    parity: Parity,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<GBFVPolynomialPrepared<BE>>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GBFVPlaintextAlloc<BE>
        + GBFVPlaintextPreparedFactory<BE>
        + GBFVPlaintextScaledFactory<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
{
    const OP: &str = "gbfv_polynomial_prepare_host";
    let (recorded, degree) = check_polynomial_coefficients(OP, coeffs, parity, ptxt_mod)?;
    let recorded = recorded.clone();
    check_scratch(
        OP,
        gbfv_polynomial_prepare_host_tmp_bytes_reference(module, ptxt_mod),
        scratch.available(),
    )?;
    let log_split: usize = log_split(degree);
    let base: usize = 1 << log_split;
    let stage_layout: GLWEPlaintextLayout = coefficient_layout(ptxt_mod);
    let mut stage: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(stage_layout.n, stage_layout.base2k, stage_layout.k);
    let mut constant_values: Vec<IBig> = vec![IBig::ZERO; stage_layout.n.as_usize()];
    let mut upload = |stage: &mut GBFVPlaintextOwned<BE>, c: &IBig| {
        constant_values[0] = c.clone();
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(stage), &constant_values);
    };
    let mut baby_steps: Vec<GBFVPolynomialBabyStep<BE>> = Vec::with_capacity((degree + 1).div_ceil(base));
    for start in (0..=degree).step_by(base) {
        let len: usize = base.min(degree + 1 - start);
        let constant: Option<GBFVPlaintextScaled<BE>> = if coeffs[start] == IBig::ZERO {
            None
        } else {
            upload(&mut stage, &coeffs[start]);
            let mut scaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
            module.gbfv_plaintext_scale(&mut scaled, &stage, ptxt_mod, scratch)?;
            Some(scaled)
        };
        let mut terms: Vec<Option<GBFVPlaintextPrepared<BE>>> = Vec::with_capacity(len);
        terms.push(None);
        for c in &coeffs[start + 1..start + len] {
            terms.push(if *c == IBig::ZERO {
                None
            } else {
                upload(&mut stage, c);
                let mut prepared: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(ptxt_mod);
                module.gbfv_plaintext_prepare(&mut prepared, &stage, ptxt_mod, scratch)?;
                Some(prepared)
            });
        }
        let view = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: Degree(1),
            base2k: stage_layout.base2k,
            k: TorusPrecision(stage_layout.base2k.as_u32()),
        });
        baby_steps.push(GBFVPolynomialBabyStep { constant, terms, view });
    }
    Ok(GBFVPolynomialPrepared {
        ptxt_mod: recorded,
        degree,
        log_split,
        parity,
        baby_steps,
    })
}

/// Scratch of [`gbfv_polynomial_evaluate_reference`] for a destination of the layout of
/// `res_infos`, a ciphertext of the layout of `x_infos` and the tensor key of `tsk`: the largest
/// query of the operations it runs at the layout of `x`, the copy into the destination aside.
pub(crate) fn gbfv_polynomial_evaluate_tmp_bytes_reference<BE, R, A, T>(
    module: &Module<BE>,
    res_infos: &R,
    x_infos: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &T,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE> + GLWEShift<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    T: GGLWEInfos,
{
    let prepared: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(x_infos, ptxt_mod);
    [
        module.gbfv_mul_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod, tsk),
        module.gbfv_square_tmp_bytes(x_infos, x_infos, ptxt_mod, tsk),
        module.gbfv_mul_pt_tmp_bytes(x_infos, x_infos, &ptxt_mod.t_layout()),
        module.gbfv_add_tmp_bytes(x_infos.size()),
        module.gbfv_ciphertext_prepare_tmp_bytes(x_infos, ptxt_mod),
        module.gbfv_mul_prepared_tmp_bytes(x_infos, x_infos, &prepared, tsk),
        module.glwe_shift_tmp_bytes(res_infos.max_size().max(x_infos.max_size())),
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// Writes `f(x)` into `dst`, `f` precomputed by [`gbfv_polynomial_prepare_host_reference`]:
/// the powers of `x` the evaluation reads, each of depth `ceil(log2(power))`, by
/// `gbfv_square_into` for a power of two and `gbfv_mul_into` of its top power of two by the
/// rest otherwise; each baby step by the core `glwe_eval_baby_step`, with the precomputed
/// coefficients; and the giant steps by the core `glwe_eval_giant_steps`, which prepares each
/// giant power once per level with `t` in it. Every operation is a GBFV one through
/// [`GBFVBSGSOps`]. `dst` records `t` and no noise estimate.
pub(crate) fn gbfv_polynomial_evaluate_reference<BE, D, A, H>(
    module: &Module<BE>,
    dst: &mut D,
    x: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    H: GetTensorKey<BE> + GGLWEInfos,
{
    const OP: &str = "gbfv_polynomial_evaluate";
    let recorded = check_polynomial_evaluation_operands(OP, module.n(), &*dst, x, poly, ptxt_mod)?.clone();
    check_scratch(
        OP,
        gbfv_polynomial_evaluate_tmp_bytes_reference(module, &*dst, x, ptxt_mod, tsk),
        scratch.available(),
    )?;

    // The powers of `x`, at its layout.
    let mut x_copy: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(x);
    module.glwe_lsh(&mut x_copy, x, 0, scratch);
    x_copy.set_ptxt_mod(recorded);
    let mut basis: PowerBasis<GBFVCiphertextOwned<BE>> = PowerBasis::new(Basis::Monomial, x_copy);
    for power in required_powers(poly) {
        insert_power(module, &mut basis, power, ptxt_mod, tsk, scratch)?;
    }

    let ops: GBFVBSGSOps<'_, BE> = GBFVBSGSOps { ptxt_mod };
    let x_power: &GBFVCiphertextOwned<BE> = basis.get_stored(1).expect("the power basis holds x");
    let mut baby_steps: Vec<GBFVEvaluatedBabyStep<BE>> = Vec::with_capacity(poly.baby_steps().len());
    for coeffs in poly.baby_steps() {
        let mut value: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(x_power);
        module.glwe_eval_baby_step::<_, _, _, GBFVCiphertextOwned<BE>, _>(
            &ops,
            &mut value,
            poly.parity(),
            coeffs,
            &basis,
            scratch,
        )?;
        baby_steps.push(GBFVEvaluatedBabyStep {
            degree: coeffs.len() - 1,
            value,
        });
    }
    module.glwe_eval_giant_steps::<_, D, _, GBFVCiphertextOwned<BE>, GBFVPolynomialBabyStep<BE>, GBFVCiphertextOwned<BE>, _, H>(
        &ops,
        dst,
        &mut baby_steps,
        &basis,
        tsk,
        scratch,
    )?;
    dst.set_noise(None);
    Ok(())
}

/// Stores `x^power` in `basis`, with the powers it is made of: the square of `x^(power / 2)`
/// for a power of two, the product of `x^(2^b)` by `x^(power - 2^b)` otherwise, `2^b` the top
/// power of two below `power`, so `x^power` has depth `ceil(log2(power))`.
fn insert_power<BE, H>(
    module: &Module<BE>,
    basis: &mut PowerBasis<GBFVCiphertextOwned<BE>>,
    power: usize,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GBFVCiphertextAlloc<BE>,
    H: GetTensorKey<BE>,
{
    if basis.contains_power(power) {
        return Ok(());
    }
    let x: &GBFVCiphertextOwned<BE> = basis.get_stored(1).expect("the power basis holds x");
    let mut value: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(x);
    if power.is_power_of_two() {
        insert_power(module, basis, power / 2, ptxt_mod, tsk, scratch)?;
        let half: &GBFVCiphertextOwned<BE> = basis.get_stored(power / 2).expect("inserted above");
        module.gbfv_square_into(&mut value, half, ptxt_mod, tsk, scratch)?;
    } else {
        let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
        insert_power(module, basis, top, ptxt_mod, tsk, scratch)?;
        insert_power(module, basis, power - top, ptxt_mod, tsk, scratch)?;
        let (a, b) = (
            basis.get_stored(top).expect("inserted above"),
            basis.get_stored(power - top).expect("inserted above"),
        );
        module.gbfv_mul_into(&mut value, a, b, ptxt_mod, tsk, scratch)?;
    }
    basis.set_power(power, value);
    Ok(())
}
