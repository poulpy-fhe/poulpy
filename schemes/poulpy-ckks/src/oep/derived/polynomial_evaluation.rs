use crate::CKKSResult as Result;
use crate::api::{CKKSFactoredPolynomialEvaluationOps, CKKSPolynomialEvaluationOps};
use poulpy_core::glwe_left_operand_prepare_tmp_bytes;
use poulpy_core::layouts::{
    BSGSMeta, GGLWEInfos, GLWEInfos, GLWEPlaintextLayout, GLWEPlaintextMeta, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey,
    SetBSGSMeta,
};
use poulpy_core::layouts::{GLWELayout, LWEInfos};
use poulpy_core::{GLWEBytesOf, GLWEMulPlain, GLWENormalize};
use poulpy_hal::api::{CnvOps, ModuleN};

use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSLayout, SetCKKSInfos,
    api::{BSGSPolynomialInfos, CKKSCopyOps, CKKSMulOps, CKKSPow2Ops, CKKSRoundOps, CKKSSubOps, PolynomialInputTransform},
    ckks_ensure_operand,
    layouts::validation::{
        ensure_baby_steps, ensure_masked_constants, ensure_power_basis, ensure_scratch, unkeyed_layout, widest_product_key_k,
    },
    layouts::{CKKSCiphertextViewMut, ScratchArenaTakeCKKSCiphertext},
    power_basis::{
        PowerBasis, PowerStorage, ckks_double_product_into, ckks_power_product_tmp_bytes, double_product_k, populate_in,
        populated_powers, power_layout, square_ct_k,
    },
    reference::{factored_polynomial::ensure_budget, mul::tensor_key_at},
    shaping::MAX_PASS_BITS,
};

/// Scratch upper bound for the fused full-layout baby step into `res`: the dot product by coefficients of degree
/// at most `pt_n` on `pt_size` limbs for terms of the layout of `ct`.
pub(crate) fn eval_baby_linear_combination_tmp_bytes<BE, M, R, C, Rg: Ring>(
    module: &M,
    res: &R,
    ct: &C,
    pt_n: usize,
    pt_size: usize,
) -> usize
where
    BE: Backend,
    M: GLWEMulPlain<BE, Rg> + ?Sized,
    R: GLWEInfos,
    C: GLWEInfos,
{
    module.glwe_mul_plain_sum_tmp_bytes(res, ct, &plaintext_layout(ct, pt_n, pt_size))
}

/// The layout of a plaintext of degree `n` on `size` limbs at the radix of `ct`.
fn plaintext_layout<C: GLWEInfos>(ct: &C, n: usize, size: usize) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: n.into(),
        base2k: ct.base2k(),
        k: (size * ct.base2k().as_usize()).into(),
    }
}

/// Scratch upper bound for the shaped baby-step linear combination of a replicated layout, for terms of the layout of
/// `ct` and masked constants of `pt_size` limbs: the larger of the preparation of a term as a left operand, into a slot
/// the evaluation carves, and the wide sum [`GLWEMulPlain::glwe_mul_plain_sum`] writes up to `MAX_PASS_BITS` under the
/// scale beside the combination or the shaped rounding into the result.
pub(crate) fn eval_shaped_baby_linear_combination_tmp_bytes<BE, M, C, Rg: Ring>(module: &M, ct: &C, pt_size: usize) -> usize
where
    BE: Backend,
    M: ModuleN + GLWEMulPlain<BE, Rg> + CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg> + GLWEBytesOf<BE>,
    C: CKKSCtBounds,
{
    let cols = ct.rank().as_usize() + 1;
    let wide = CKKSLayout {
        glwe_layout: GLWELayout {
            k: (ct.k().as_usize() + MAX_PASS_BITS).into(),
            ..ct.glwe_layout()
        },
        meta: ct.meta(),
    };
    let combination =
        module.glwe_mul_plain_sum_tmp_bytes(&wide.glwe_layout, ct, &plaintext_layout(ct, ct.n().as_usize(), pt_size));
    let sum = BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), cols, wide.glwe_layout.size()))
        + combination.max(module.ckks_round_tmp_bytes(ct, &wide));
    glwe_left_operand_prepare_tmp_bytes(module, ct.size(), ct).max(sum)
}

/// The folded input (`x`, `x²`, or `T₂(x)`) of `src` for one-shot evaluation, in the storage of `A`, with what is left
/// of `scratch`. The prepared-basis kernels are selected through the backend contract. With `count_doubling`, `T₂`
/// counts its doubling in the rescale of its square ([`ckks_double_product_into`]).
pub(crate) fn polynomial_input_in<'a, BE, A, S, H, Rg: Ring>(
    module: &Module<BE>,
    src: &S,
    transform: PolynomialInputTransform,
    tsk: &H,
    count_doubling: bool,
    scratch: ScratchArena<'a, BE>,
) -> Result<(A, ScratchArena<'a, BE>)>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSCopyOps<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSPow2Ops<BE, Rg> + CKKSSubOps<BE, Rg>,
    S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    H: GetTensorKey<BE, Rg>,
{
    match transform {
        PolynomialInputTransform::Identity => {
            let (mut input, mut scratch) = A::carve(module, &power_layout(src, src.k().as_usize()), scratch);
            input.set_meta(src.meta());
            module.ckks_copy(&mut input, src, &mut scratch)?;
            Ok((input, scratch))
        }
        PolynomialInputTransform::Square | PolynomialInputTransform::SquareTimesInput => {
            let k = square_ct_k(src)?;
            let (mut squared, mut scratch) = A::carve(module, &power_layout(src, k), scratch);
            module.ckks_square_into(&mut squared, src, tsk, &mut scratch)?;
            Ok((squared, scratch))
        }
        PolynomialInputTransform::ChebyshevT2 | PolynomialInputTransform::ChebyshevT2TimesInput if count_doubling => {
            let layout = power_layout(src, double_product_k::<BE, _, _, Rg>(src, src)?);
            let (mut doubled, mut scratch) = A::carve(module, &layout, scratch);
            ckks_double_product_into(module, &mut doubled, src, None::<&S>, tsk, &mut scratch)?;
            module.ckks_sub_one_assign(&mut doubled, &mut scratch)?;
            Ok((doubled, scratch))
        }
        PolynomialInputTransform::ChebyshevT2 | PolynomialInputTransform::ChebyshevT2TimesInput => {
            let layout = power_layout(src, square_ct_k(src)?);
            let (mut doubled, mut scratch) = A::carve(module, &layout, scratch);
            scratch.scope(|scratch| -> Result<()> {
                let (mut squared, mut scratch) = scratch.take_ckks_ciphertext_scratch(&layout, GLWEPlaintextMeta::default());
                module.ckks_square_into(&mut squared, src, tsk, &mut scratch)?;
                module.ckks_double_into(&mut doubled, &squared, &mut scratch)?;
                module.ckks_sub_one_assign(&mut doubled, &mut scratch)
            })?;
            Ok((doubled, scratch))
        }
    }
}

/// `bsgs` on the power basis of `x1`, its first power, into `dst`: the powers in the storage of `A`, then the
/// evaluation from them, the power products counting their doubling with `count_doubling`. Returns what is left of
/// `scratch`.
pub(crate) fn eval_poly_on_power<'a, BE, A, R, B, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut R,
    x1: A,
    bsgs: &B,
    tsk: &H,
    count_doubling: bool,
    scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg> + BSGSMeta,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    let mut power_basis = PowerBasis::new(bsgs.basis(), x1);
    let mut scratch = populate_in(
        &mut power_basis,
        bsgs.degree(),
        bsgs.log_split(),
        bsgs.parity(),
        module,
        tsk,
        count_doubling,
        scratch,
    )?;
    module.ckks_eval_poly_from_power_basis(dst, &power_basis, bsgs, tsk, &mut scratch)?;
    Ok(scratch)
}

/// The polynomial `bsgs` of `src` into `dst`, its powers in the storage of `A`: the input transform of `bsgs`, its
/// power basis, the evaluation from it, and the product by `src` of a transform times the input. The caller checks
/// the baby steps and their constants. With `count_doubling`, the Chebyshev products count their doubling in their
/// rescale.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_poly_in<'a, BE, A, R, S, B, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut R,
    src: &S,
    bsgs: &B,
    tsk: &H,
    count_doubling: bool,
    scratch: ScratchArena<'a, BE>,
) -> Result<()>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg> + BSGSMeta,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    let transform = bsgs.input_transform();
    let (x1, scratch) = polynomial_input_in::<_, A, _, _, Rg>(module, src, transform, tsk, count_doubling, scratch)?;
    let mut scratch = eval_poly_on_power(module, dst, x1, bsgs, tsk, count_doubling, scratch)?;
    if matches!(
        transform,
        PolynomialInputTransform::SquareTimesInput | PolynomialInputTransform::ChebyshevT2TimesInput
    ) {
        module.ckks_mul_assign(dst, src, tsk, &mut scratch)?;
    }
    Ok(())
}

pub(crate) fn ckks_eval_poly_derived<BE: Backend, R, S, B, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut R,
    src: &S,
    bsgs: &B,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    const OP: &str = "ckks_eval_poly";
    crate::ensure_operand_degrees(OP, module, [dst.n(), src.n()])?;
    ensure_baby_steps(OP, bsgs)?;
    ensure_masked_constants(
        OP,
        src.slot_layout(),
        src.n().as_usize(),
        (0..bsgs.baby_steps()).map(|i| bsgs.baby_step(i)),
    )?;
    // The input transform and the power products are the products of a polynomial of degree two or more, the first of
    // them decomposing at the widest width, that of the square of `src`.
    let bytes = if bsgs.degree() >= 2 || bsgs.input_transform() != PolynomialInputTransform::Identity {
        let key = tensor_key_at(OP, tsk, widest_product_key_k(&[src]))?;
        module.ckks_eval_poly_tmp_bytes(dst, src, bsgs, &key)
    } else {
        module.ckks_eval_poly_tmp_bytes(dst, src, bsgs, &unkeyed_layout(src))
    };
    ensure_scratch(OP, scratch, bytes)?;
    eval_poly_in::<_, CKKSCiphertextViewMut<'_, BE, Rg>, _, _, _, _, Rg>(module, dst, src, bsgs, tsk, false, scratch.borrow())
}

/// Public for counting probes of the hook, which has no reference to forward to; it carries no stability promise.
#[doc(hidden)]
pub fn ckks_eval_poly_from_power_basis_derived<BE, R, B, A, G, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    basis: &G,
    poly: &B,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + BSGSMeta,
    G: crate::api::PowerBasisHelper<BE, A, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    const OP: &str = "ckks_eval_poly_from_power_basis";
    ensure_baby_steps(OP, poly)?;
    ensure_power_basis(OP, poly.basis(), basis.basis())?;
    ckks_ensure_operand!(OP, basis.has_power(1), "the power basis lacks a power the polynomial reads");
    let x = basis.get(1)?;
    crate::ensure_operand_degrees(OP, module, [res.n(), x.n()])?;
    let tables = baby_step_tables(poly);
    ensure_masked_constants(OP, x.slot_layout(), x.n().as_usize(), tables.iter().copied())?;
    // The trailing constant folds into the output when the basis holds its power.
    let fold = poly.program(true).is_some() && basis.has_power(poly.degree());
    let compiled = poly
        .program(fold)
        .ok_or_else(|| anyhow::anyhow!("{OP}: the polynomial carries no compiled program"))?;
    ckks_ensure_operand!(
        OP,
        compiled.powers().iter().all(|&n| basis.has_power(n)),
        "the power basis lacks a power the polynomial reads"
    );
    let inputs = compiled
        .powers()
        .iter()
        .map(|&n| if n == 1 { Ok(x) } else { basis.get(n) })
        .collect::<anyhow::Result<Vec<_>>>()?;
    for power in &inputs {
        ckks_ensure_operand!(
            OP,
            power.n() == x.n() && power.slot_layout() == x.slot_layout(),
            "a power differs from the first in degree or slot layout"
        );
        // The query sizes every power at the layout of the first.
        ckks_ensure_operand!(
            OP,
            power.k() <= x.k() && power.max_k() <= x.max_k(),
            "a power is wider than the first"
        );
    }
    let encoded = compiled.program().bind(tables)?;
    let bytes = match ensure_budget(OP, res, &inputs, &encoded)? {
        Some(k) => module.ckks_eval_poly_factored_tmp_bytes(res, &[x], &encoded, &tensor_key_at(OP, tsk, k)?),
        None => module.ckks_eval_poly_factored_tmp_bytes(res, &[x], &encoded, &unkeyed_layout(x)),
    };
    ensure_scratch(OP, scratch, bytes)?;
    module.ckks_eval_poly_factored(res, &inputs, &encoded, tsk, scratch)
}

/// The constants of every baby step of `poly`, one table per step.
fn baby_step_tables<BE: Backend, B: BSGSPolynomialInfos<BE, Rg>, Rg: Ring>(poly: &B) -> Vec<&[B::Coeffs]> {
    (0..poly.baby_steps()).map(|i| poly.baby_step(i)).collect()
}

/// Public for counting probes of the hook, which has no reference to forward to; it carries no stability promise.
#[doc(hidden)]
pub fn ckks_eval_poly_from_power_basis_tmp_bytes_derived<BE, R, A, B, T, Rg: Ring>(
    module: &Module<BE>,
    res: &R,
    x: &A,
    poly: &B,
    tsk: &T,
) -> usize
where
    BE: Backend,
    Module<BE>: CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
    R: CKKSCtBounds,
    A: CKKSCtBounds,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds,
    T: GGLWEInfos,
{
    let tables = baby_step_tables(poly);
    [false, true]
        .into_iter()
        .filter_map(|folded| poly.program(folded))
        .filter_map(|compiled| compiled.program().bind(tables.clone()).ok())
        .map(|encoded| module.ckks_eval_poly_factored_tmp_bytes(res, &[x], &encoded, tsk))
        .max()
        .unwrap_or(0)
}

/// The transformed input and every power the basis computes, carved at most at the width of `src`.
fn carved_powers_bytes<BE: Backend, S: CKKSCtBounds, B: BSGSPolynomialInfos<BE, Rg>, Rg: Ring>(src: &S, poly: &B) -> usize {
    let powers = 1 + populated_powers(poly.degree(), poly.log_split(), poly.parity(), poly.basis());
    powers * BE::scratch_aligned(BE::vec_znx_bytes_of(src.n().into(), 2, src.size()))
}

pub(crate) fn ckks_eval_poly_tmp_bytes_derived<BE, R, S, B, T, Rg: Ring>(
    module: &Module<BE>,
    dst: &R,
    src: &S,
    poly: &B,
    tsk: &T,
) -> usize
where
    BE: Backend,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: CKKSCtBounds,
    S: CKKSCtBounds,
    B: BSGSPolynomialInfos<BE, Rg>,
    B::Coeffs: CKKSCtBounds,
    T: GGLWEInfos,
{
    // Every power, the transformed input included, is at most as wide as `src`.
    let x = CKKSLayout {
        glwe_layout: power_layout(src, src.max_k().as_usize()),
        meta: src.meta(),
    };
    let size = x.max_size();
    let carved = carved_powers_bytes::<BE, _, _, Rg>(src, poly);
    let input = match poly.input_transform() {
        PolynomialInputTransform::Identity => module.ckks_copy_tmp_bytes(&x, src),
        PolynomialInputTransform::Square | PolynomialInputTransform::SquareTimesInput => {
            module.ckks_square_tmp_bytes(&x, src, tsk)
        }
        PolynomialInputTransform::ChebyshevT2 | PolynomialInputTransform::ChebyshevT2TimesInput => {
            BE::scratch_aligned(BE::vec_znx_bytes_of(x.n().into(), (x.rank() + 1).into(), size))
                + module
                    .ckks_square_tmp_bytes(&x, src, tsk)
                    .max(module.ckks_double_tmp_bytes(size))
                    .max(module.ckks_sub_one_tmp_bytes(size))
        }
    };
    let times_input = match poly.input_transform() {
        PolynomialInputTransform::SquareTimesInput | PolynomialInputTransform::ChebyshevT2TimesInput => {
            module.ckks_mul_tmp_bytes(dst, dst, src, tsk)
        }
        _ => 0,
    };
    // A polynomial of degree one takes no power product.
    let products = if poly.degree() >= 2 {
        ckks_power_product_tmp_bytes(module, &x, tsk)
    } else {
        0
    };
    carved
        + input
            .max(products)
            .max(module.ckks_eval_poly_from_power_basis_tmp_bytes(dst, &x, poly, tsk))
            .max(times_input)
}
