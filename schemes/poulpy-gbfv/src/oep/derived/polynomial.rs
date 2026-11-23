//! The derived GBFV polynomial evaluation, composed of GBFV operations driving the core BSGS
//! engine.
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
    GLWEMulConst, GLWEShift, GLWEZero,
    api::{GLWEBSGSOps, GLWEBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        BabyStep, Basis, Degree, GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout,
        GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos, ModuleCoreAlloc, Parity, PowerBasis, SetK, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    api::{
        GBFVAddOps, GBFVCiphertextPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVPlaintextPreparedFactory,
        GBFVPlaintextScaledFactory,
    },
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVCiphertextPrepared, GBFVCiphertextViewMut, GBFVInfos, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVPlaintextPrepared,
        GBFVPlaintextScaled, GBFVPlaintextToBackendRef, GBFVPolynomialBabyStep, GBFVPolynomialPrepared,
        ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        coeffs::upload_coeffs,
        validation::{
            check_plaintext_operand, check_polynomial_coefficients, check_polynomial_evaluation_operands, check_scratch,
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

/// The layout of `infos` at the precision `k`.
fn layout_at<A: GLWEInfos>(infos: &A, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        k,
        ..infos.glwe_layout()
    }
}

/// Where an evaluation keeps the powers of `x` it computes, as the CKKS power basis does: the
/// heap for the public evaluation, the arena for one inside bootstrapping, whose powers live
/// through that single evaluation.
pub(crate) trait GBFVPowerStorage<'a, BE: Backend>:
    GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos + Sized
{
    /// A ciphertext of `layout`, and what is left of `scratch`.
    fn carve(module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>);
}

impl<'a, BE: Backend> GBFVPowerStorage<'a, BE> for GBFVCiphertextOwned<BE>
where
    Module<BE>: GBFVCiphertextAlloc<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn carve(module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>) {
        (module.gbfv_ciphertext_alloc_from_infos(layout), scratch)
    }
}

impl<'a, BE: Backend + 'a> GBFVPowerStorage<'a, BE> for GBFVCiphertextViewMut<'a, BE> {
    fn carve(_module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>) {
        scratch.take_gbfv_ciphertext_scratch(layout)
    }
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

impl<BE, A, R> GLWEBSGSOps<BE, GBFVCiphertextOwned<BE>, GBFVPolynomialBabyStep<BE>, A, R> for GBFVBSGSOps<'_, BE>
where
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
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
        a: &A,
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
        a: &A,
        coeffs: &GBFVPolynomialBabyStep<BE>,
        idx: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let Some(c) = term(coeffs, idx)? else {
            return Ok(());
        };
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&res.glwe_layout());
        module.gbfv_mul_pt_into(&mut product, a, c, &mut rest)?;
        module.gbfv_add_assign(res, &product, &mut rest)
    }

    /// `a` prepared with `t` in it, once per giant-step level.
    fn prepare_right(&self, module: &Module<BE>, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<Self::Prepared> {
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
        if self.level_drop.as_u32() == 0 {
            return module.gbfv_mul_prepared_assign(dst, prepared, tsk, scratch);
        }
        // The product at the lower precision of its factors less the drop, into a temporary,
        // then copied exactly into `dst` narrowed to it.
        let giant_k: TorusPrecision = TorusPrecision(prepared.scaled_k().as_u32() - prepared.t_k().as_u32());
        let k: TorusPrecision = product_k(dst.k(), giant_k, self.level_drop);
        let (mut product, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout_at(&*dst, k));
        module.gbfv_mul_prepared_into(&mut product, &*dst, prepared, tsk, &mut rest)?;
        dst.set_k(k);
        module.gbfv_mod_switch_into(dst, &product, &mut rest)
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

/// The `log2` of the number of powers per baby step of a polynomial of `degree`: the
/// depth-optimal split of the CKKS evaluation (`SplitStrategy::MinDepth`, core's
/// `min_depth_split`), copied as core keeps it private. With `L = bit_len(degree)` and
/// `s = floor(L / 2)`, it compares the multiplication counts of the splits `s` and `s + 1`,
/// `2^s + 2^(L - s) + L - s - 3` and `2^(s + 1) + 2^(L - s - 1) + L - s - 4`, and takes `s + 1`
/// when the first is larger. It is at least 1, so a block starts at an even power and keeps the
/// polynomial's parity.
pub(crate) fn log_split(degree: usize) -> usize {
    let log_degree: i64 = (usize::BITS - degree.leading_zeros()) as i64;
    let s: i64 = log_degree >> 1;
    let a: i64 = (1 << s) + (1 << (log_degree - s)) + log_degree - s - 3;
    let b: i64 = (1 << (s + 1)) + (1 << (log_degree - s - 1)) + log_degree - s - 4;
    (if a > b { s + 1 } else { s }).max(1) as usize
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

/// Scratch of [`gbfv_polynomial_prepare_host_derived`]: the largest of the scaling of `el`, the
/// product of its message by a coefficient and the preparation of a multiplier from it.
pub(crate) fn gbfv_polynomial_prepare_host_tmp_bytes_derived<BE>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl,
    Module<BE>: GLWEMulConst<BE>,
{
    let scaled: GLWEPlaintextLayout = ptxt_mod.scaled_layout();
    module
        .gbfv_plaintext_scale_tmp_bytes(&element_layout(ptxt_mod), ptxt_mod)
        .max(module.glwe_mul_const_tmp_bytes(&scaled, &scaled, &constant_layout(ptxt_mod)))
        .max(module.gbfv_plaintext_scaled_prepare_tmp_bytes(ptxt_mod))
}

/// The widest ring element `el` the precomputation takes: a plaintext at the ciphertext degree
/// on the plaintext width `ptxt_mod` serves.
fn element_layout<BE: Backend>(ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: ptxt_mod.n(),
        base2k: ptxt_mod.base2k(),
        k: ptxt_mod.pt_k(),
    }
}

/// The plaintext a coefficient is staged in for its product with a message: the constant
/// polynomial on the plaintext width `ptxt_mod` serves, rounded up to whole digits.
fn constant_layout<BE: Backend>(ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> GLWEPlaintextLayout {
    let base2k: u32 = ptxt_mod.base2k().as_u32();
    GLWEPlaintextLayout {
        n: ptxt_mod.n(),
        base2k: ptxt_mod.base2k(),
        k: TorusPrecision(ptxt_mod.pt_k().as_u32().next_multiple_of(base2k)),
    }
}

/// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` for its evaluation under the plaintext
/// modulus of `ptxt_mod`, `el = 1` when absent, on the backend. Its coefficients are split into
/// baby steps of `2^log_split` powers. `el` is scaled once onto the torus, `y_el = round_k(el
/// tau)`, the message `el / t` as encryption scales it. For each non-zero coefficient `c`, its
/// message `y_c = c y_el`, `c el / t` on the torus, is the core `glwe_mul_const` of `y_el` by
/// `c`, staged as a constant plaintext, at the offset of its width, exact; the constant term of
/// a block keeps `y_c` as its scaled addend, and any other coefficient takes `round(t y_c)`,
/// the flattened representative of `c el` modulo `t`, prepared as a multiplier. `c` and `el`
/// lie within the plaintext width `ptxt_mod` serves, so the rounding of `y_el`, at most
/// `2^-(k + 1) + 2^-(k + 10)`, times `c` and `|t|_1`, stays far below `1 / 2`.
pub(crate) fn gbfv_polynomial_prepare_host_derived<BE, P>(
    module: &Module<BE>,
    coeffs: &[IBig],
    el: Option<&P>,
    parity: Parity,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<GBFVPolynomialPrepared<BE>>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    P: GBFVPlaintextToBackendRef<BE>,
    Module<BE>: GBFVPlaintextAlloc<BE>
        + GBFVPlaintextPreparedFactory<BE>
        + GBFVPlaintextScaledFactory<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEMulConst<BE>,
{
    const OP: &str = "gbfv_polynomial_prepare_host";
    let (recorded, degree) = check_polynomial_coefficients(OP, coeffs, parity, ptxt_mod)?;
    let recorded = recorded.clone();
    if let Some(el) = el {
        check_plaintext_operand(OP, &ptxt_mod.scaled_layout(), el, ptxt_mod, BE::MIN_DEGREE)?;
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
    let log_split: usize = log_split(degree);
    let base: usize = 1 << log_split;
    let mut baby_steps: Vec<GBFVPolynomialBabyStep<BE>> = Vec::with_capacity((degree + 1).div_ceil(base));
    for start in (0..=degree).step_by(base) {
        let len: usize = base.min(degree + 1 - start);
        let constant_term: Option<GBFVPlaintextScaled<BE>> = if coeffs[start] == IBig::ZERO {
            None
        } else {
            stage(&mut staged, &coeffs[start]);
            let mut scaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
            module.glwe_mul_const(offset, scaled.inner_mut(), &y_el, &staged, 0, scratch);
            scaled.set_ptxt_mod(recorded.clone());
            Some(scaled)
        };
        let mut terms: Vec<Option<GBFVPlaintextPrepared<BE>>> = Vec::with_capacity(len);
        terms.push(None);
        for c in &coeffs[start + 1..start + len] {
            terms.push(if *c == IBig::ZERO {
                None
            } else {
                stage(&mut staged, c);
                let mut prepared: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(ptxt_mod);
                module.glwe_mul_const(offset, y_c.inner_mut(), &y_el, &staged, 0, scratch);
                y_c.set_ptxt_mod(recorded.clone());
                module.gbfv_plaintext_scaled_prepare(&mut prepared, &y_c, ptxt_mod, scratch)?;
                Some(prepared)
            });
        }
        let view = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: Degree(1),
            base2k: constant.base2k,
            k: TorusPrecision(constant.base2k.as_u32()),
        });
        baby_steps.push(GBFVPolynomialBabyStep {
            constant: constant_term,
            terms,
            view,
        });
    }
    Ok(GBFVPolynomialPrepared {
        ptxt_mod: recorded,
        degree,
        log_split,
        parity,
        baby_steps,
        level_drop: TorusPrecision(0),
    })
}

/// Scratch of [`gbfv_polynomial_evaluate_derived`] for a destination of the layout of
/// `res_infos`, a ciphertext of the layout of `x_infos` and the tensor key of `tsk`: the largest
/// query of the operations it runs at the layout of `x`, the copy into the destination aside,
/// a product of a baby-step term or of a giant step together with its temporary at that
/// layout.
pub(crate) fn gbfv_polynomial_evaluate_tmp_bytes_derived<BE, R, A, T>(
    module: &Module<BE>,
    res_infos: &R,
    x_infos: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &T,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE> + GLWEShift<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    T: GGLWEInfos,
{
    let prepared: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(x_infos, ptxt_mod);
    let product: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(x_infos));
    let mod_switch: usize = module.gbfv_mod_switch_tmp_bytes(x_infos, x_infos);
    [
        module.gbfv_mul_tmp_bytes(x_infos, x_infos, x_infos, ptxt_mod, tsk),
        module.gbfv_square_tmp_bytes(x_infos, x_infos, ptxt_mod, tsk),
        module.gbfv_mul_prepared_tmp_bytes(x_infos, x_infos, &prepared, tsk),
        product
            + module
                .gbfv_mul_pt_tmp_bytes(x_infos, x_infos, &ptxt_mod.t_layout())
                .max(module.gbfv_add_tmp_bytes(x_infos.size())),
        module.gbfv_ciphertext_prepare_tmp_bytes(x_infos, ptxt_mod),
        product
            + module
                .gbfv_mul_prepared_tmp_bytes(x_infos, x_infos, &prepared, tsk)
                .max(mod_switch),
        mod_switch,
        module.glwe_shift_tmp_bytes(res_infos.max_size().max(x_infos.max_size())),
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// Writes `f(x)` into `dst`, `f` precomputed by [`gbfv_polynomial_prepare_host_derived`]:
/// the powers of `x` the evaluation reads, each of depth `ceil(log2(power))`, by
/// `gbfv_square_into` for a power of two and `gbfv_mul_into` of its top power of two by the
/// rest otherwise; each baby step by the core `glwe_eval_baby_step`, with the precomputed
/// coefficients; and the giant steps by the core `glwe_eval_giant_steps`, which prepares each
/// giant power once per level with `t` in it. Every operation is a GBFV one through
/// [`GBFVBSGSOps`]. `dst` records `t` and no noise estimate.
pub(crate) fn gbfv_polynomial_evaluate_derived<BE, D, A, H>(
    module: &Module<BE>,
    dst: &mut D,
    x: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    H: GetTensorKey<BE> + GGLWEInfos,
{
    const OP: &str = "gbfv_polynomial_evaluate";
    check_polynomial_evaluation_operands(OP, module.n(), &*dst, x, poly, ptxt_mod)?;
    check_scratch(
        OP,
        gbfv_polynomial_evaluate_tmp_bytes_derived(module, &*dst, x, ptxt_mod, tsk),
        scratch.available(),
    )?;
    gbfv_polynomial_evaluate_in::<BE, GBFVCiphertextOwned<BE>, D, A, H>(module, dst, x, poly, ptxt_mod, tsk, scratch.borrow())
        .map(|_| ())
}

/// Scratch of [`gbfv_polynomial_evaluate_in`] with the powers in the arena
/// ([`GBFVCiphertextViewMut`]): [`gbfv_polynomial_evaluate_tmp_bytes_derived`] beside the copy of
/// `x` and every power the evaluation of `poly` stores, each at most the layout of `x_infos`.
pub(crate) fn gbfv_polynomial_evaluate_in_arena_tmp_bytes<BE, R, A, T>(
    module: &Module<BE>,
    res_infos: &R,
    x_infos: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &T,
) -> usize
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE> + GLWEShift<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    T: GGLWEInfos,
{
    let power: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(x_infos));
    stored_powers(poly) * power + gbfv_polynomial_evaluate_tmp_bytes_derived(module, res_infos, x_infos, ptxt_mod, tsk)
}

/// The number of powers of `x` the evaluation of `poly` stores, `x` included: the powers it
/// reads and those [`insert_power`] builds them from.
fn stored_powers<BE: Backend>(poly: &GBFVPolynomialPrepared<BE>) -> usize {
    fn insert(stored: &mut std::collections::BTreeSet<usize>, power: usize) {
        if !stored.insert(power) {
            return;
        }
        if power.is_power_of_two() {
            insert(stored, power / 2);
        } else {
            let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
            insert(stored, top);
            insert(stored, power - top);
        }
    }
    let mut stored: std::collections::BTreeSet<usize> = std::collections::BTreeSet::from([1]);
    for power in required_powers(poly) {
        insert(&mut stored, power);
    }
    stored.len()
}

/// The body of [`gbfv_polynomial_evaluate_derived`], with the powers of `x` (its copy included)
/// in the storage of `S`, as the CKKS evaluation keeps them: the heap for the public evaluation,
/// the arena inside bootstrapping, sized by [`gbfv_polynomial_evaluate_in_arena_tmp_bytes`]. The
/// baby steps and the prepared giant powers stay on the heap, as in the CKKS evaluation. The
/// operands are checked by the caller. Returns what is left of `scratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_polynomial_evaluate_in<'a, BE, S, D, A, H>(
    module: &Module<BE>,
    dst: &mut D,
    x: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl,
    S: GBFVPowerStorage<'a, BE>,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    H: GetTensorKey<BE> + GGLWEInfos,
{
    let recorded = x.ptxt_mod().expect("checked by the caller").clone();
    // The powers of `x`, at its layout.
    let (mut x_copy, mut scratch) = S::carve(module, &x.glwe_layout(), scratch);
    module.glwe_lsh(&mut x_copy, x, 0, &mut scratch);
    x_copy.set_noise(None);
    x_copy.set_ptxt_mod(recorded);
    let mut basis: PowerBasis<S> = PowerBasis::new(Basis::Monomial, x_copy);
    let level_drop: TorusPrecision = poly.level_drop();
    let powers: Vec<usize> = required_powers(poly);
    for &power in &powers {
        scratch = insert_power(module, &mut basis, power, ptxt_mod, tsk, level_drop, scratch)?;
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
        module.glwe_eval_baby_step::<_, _, _, S, _>(&ops, &mut value, poly.parity(), coeffs, &basis, &mut scratch)?;
        if level_drop.as_u32() > 0 && baby_k < value.k() {
            module.gbfv_mod_switch_assign(&mut value, baby_k, &mut scratch)?;
        }
        baby_steps.push(GBFVEvaluatedBabyStep {
            degree: coeffs.len() - 1,
            value,
        });
    }
    module.glwe_eval_giant_steps::<_, D, _, GBFVCiphertextOwned<BE>, GBFVPolynomialBabyStep<BE>, S, _, H>(
        &ops,
        dst,
        &mut baby_steps,
        &basis,
        tsk,
        &mut scratch,
    )?;
    dst.set_noise(None);
    Ok(scratch)
}

/// Stores `x^power` in `basis`, with the powers it is made of: the square of `x^(power / 2)`
/// for a power of two, the product of `x^(2^b)` by `x^(power - 2^b)` otherwise, `2^b` the top
/// power of two below `power`, so `x^power` has depth `ceil(log2(power))`; each in the storage
/// of `S`. Returns what is left of `scratch`.
fn insert_power<'a, BE, S, H>(
    module: &Module<BE>,
    basis: &mut PowerBasis<S>,
    power: usize,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    level_drop: TorusPrecision,
    scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    S: GBFVPowerStorage<'a, BE>,
    H: GetTensorKey<BE>,
{
    if basis.contains_power(power) {
        return Ok(scratch);
    }
    let x_layout: GLWELayout = basis.get_stored(1).expect("the power basis holds x").glwe_layout();
    let (value, scratch): (S, ScratchArena<'a, BE>) = if power.is_power_of_two() {
        let scratch = insert_power(module, basis, power / 2, ptxt_mod, tsk, level_drop, scratch)?;
        let half: &S = basis.get_stored(power / 2).expect("inserted above");
        let k: TorusPrecision = if level_drop.as_u32() == 0 {
            x_layout.k
        } else {
            product_k(half.k(), half.k(), level_drop)
        };
        let (mut value, mut scratch) = S::carve(module, &layout_at(&x_layout, k), scratch);
        module.gbfv_square_into(&mut value, half, ptxt_mod, tsk, &mut scratch)?;
        (value, scratch)
    } else {
        let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
        let scratch = insert_power(module, basis, top, ptxt_mod, tsk, level_drop, scratch)?;
        let scratch = insert_power(module, basis, power - top, ptxt_mod, tsk, level_drop, scratch)?;
        let (a, b) = (
            basis.get_stored(top).expect("inserted above"),
            basis.get_stored(power - top).expect("inserted above"),
        );
        let k: TorusPrecision = if level_drop.as_u32() == 0 {
            x_layout.k
        } else {
            product_k(a.k(), b.k(), level_drop)
        };
        let (mut value, mut scratch) = S::carve(module, &layout_at(&x_layout, k), scratch);
        module.gbfv_mul_into(&mut value, a, b, ptxt_mod, tsk, &mut scratch)?;
        (value, scratch)
    };
    basis.set_power(power, value);
    Ok(scratch)
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::{Basis, Polynomial, SplitStrategy};

    use super::log_split;

    /// The split is the one the CKKS evaluation takes for every degree: core's
    /// `SplitStrategy::MinDepth` decomposition, through its public interface.
    #[test]
    fn log_split_is_the_ckks_min_depth_split() {
        for degree in 1..=512usize {
            let mut coeffs: Vec<f64> = vec![0.0; degree + 1];
            coeffs[degree] = 1.0;
            let ckks = Polynomial::new(Basis::Monomial, coeffs)
                .decompose_bsgs_with(SplitStrategy::MinDepth, |_| Ok(()))
                .unwrap()
                .log_split();
            assert_eq!(log_split(degree), ckks.max(1), "degree {degree}");
        }
    }
}
