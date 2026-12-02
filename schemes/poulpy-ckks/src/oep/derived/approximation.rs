//! Approximations compose the interval map with the selected polynomial evaluation.
use poulpy_core::{
    GLWEBytesOf,
    layouts::{
        BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos, LWEInfos, SetBSGSMeta,
        SetGLWEPlaintextInfos,
    },
};
use poulpy_hal::layouts::{Module, Ring, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSResult as Result, SetCKKSInfos, SlotsKind,
    api::{CKKSAddOps, CKKSAffineOps, CKKSAllOpsTmpBytes, CKKSCopyOps, CKKSPolynomialEvaluationOps, CKKSPow2Ops},
    checked_log_budget_sub, ckks_ensure,
    layouts::{PolynomialApproximation, ScratchArenaTakeCKKSCiphertext},
    oep::CKKSApproximationImpl,
};

pub(crate) fn ckks_polynomial_approximation_eval_tmp_bytes_derived<BE, R, I, T, P, Rg: Ring>(
    module: &Module<BE>,
    res: &R,
    input: &I,
    approximation: &PolynomialApproximation<P>,
    tsk: &T,
) -> usize
where
    BE: CKKSApproximationImpl<Rg>,
    Module<BE>: CKKSAllOpsTmpBytes<BE>,
    R: CKKSCtBounds,
    I: CKKSCtBounds,
    T: GGLWEInfos,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
{
    let coeffs = &approximation.poly.baby_step(0)[0];
    let eval = module
        .ckks_all_ops_tmp_bytes(res, coeffs, tsk)
        .max(module.ckks_all_ops_tmp_bytes(input, coeffs, tsk))
        .max(module.ckks_eval_poly_tmp_bytes(res, input, &approximation.poly, tsk));
    match &approximation.affine {
        Some([_, scale]) => {
            let ct = BE::scratch_aligned(module.glwe_bytes_of_from_infos(input));
            let map = if approximation.scale_pow2.is_some() {
                eval
            } else {
                eval.max(module.ckks_affine_pt_tmp_bytes(input, input, scale))
            };
            ct + map
        }
        None => eval,
    }
}

/// The input-shaped temporary of an affine map plus the larger of its map step's selected queries, sized without a
/// tensor key: the polynomial evaluation that follows checks its constituents' queries itself.
fn map_tmp_bytes<BE, I, P, Rg: Ring>(
    module: &Module<BE>,
    input: &I,
    approximation: &PolynomialApproximation<P>,
    scale: &P,
) -> usize
where
    BE: CKKSApproximationImpl<Rg>,
    I: CKKSCtBounds,
    P: CKKSCtBounds,
{
    let map = if approximation.scale_pow2.is_some() {
        module
            .ckks_mul_pow2_tmp_bytes(input.size())
            .max(module.ckks_copy_tmp_bytes(input, input))
            .max(module.ckks_add_tmp_bytes(input.size()))
    } else {
        module.ckks_affine_pt_tmp_bytes(input, input, scale)
    };
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(input)) + map
}

pub(crate) fn ckks_polynomial_approximation_eval_derived<BE, R, I, P, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    input: &I,
    approximation: &PolynomialApproximation<P>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSApproximationImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + BSGSMeta + IntPolyInfos,
    H: GetTensorKey<BE, Rg>,
{
    const OP: &str = "ckks_polynomial_approximation_eval";
    crate::ensure_operand_degrees(OP, module, [res.n(), input.n()])?;
    checked_log_budget_sub(OP, input.log_budget(), approximation.consumed_bits(input.log_delta()))?;
    if let Some([offset, scale]) = &approximation.affine {
        ckks_ensure!(
            scratch.available() >= map_tmp_bytes(module, input, approximation, scale),
            "{OP}: scratch below its query"
        );
        scratch.scope(|scratch_local| {
            let (mut normalized, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
            if let Some(exponent) = approximation.scale_pow2 {
                if exponent > 0 {
                    module.ckks_mul_pow2_into(exponent as usize, &mut normalized, input, &mut scratch_local)?;
                } else {
                    module.ckks_copy(&mut normalized, input, &mut scratch_local)?;
                    normalized.set_slots(input.slots().join(SlotsKind::Real));
                    module.ckks_div_pow2_assign(exponent.unsigned_abs() as usize, &mut normalized)?;
                }
                module.ckks_add_assign(&mut normalized, offset, &mut scratch_local)?;
            } else {
                module.ckks_affine_pt_into(&mut normalized, input, scale, offset, &mut scratch_local)?;
            }
            module.ckks_eval_poly(res, &normalized, &approximation.poly, tsk, &mut scratch_local)
        })
    } else {
        module.ckks_eval_poly(res, input, &approximation.poly, tsk, scratch)
    }
}
