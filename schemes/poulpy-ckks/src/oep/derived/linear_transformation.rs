//! The `_assign` and self-caching evaluations compose the evaluation over a caller's baby cache with a copy and a
//! baby-step preparation.
use poulpy_core::layouts::BabyStepOperand;
use poulpy_core::{
    GLWEBytesOf, GLWEDiagonalProd, GLWELinearTransformationBabyStepsBytesOf, LinearTransformation, LinearTransformationBabySteps,
    ScratchArenaTakeGLWELinearTransformationBabySteps,
    layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LinearTransformationPlan},
};
use poulpy_hal::layouts::{Module, Ring, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSLayout, CKKSResult as Result, SetCKKSInfos, SetGLWEPlaintextInfos, SlotLayout,
    api::{CKKSCopyOps, LtDiagonalMeta},
    checked_log_budget_sub, ckks_ensure, ckks_ensure_operand,
    layouts::{ScratchArenaTakeCKKSCiphertext, validation::ensure_admissible_rotation},
    oep::CKKSLinearTransformationImpl,
    shaping::{
        ckks_round_landing, ckks_round_landing_tmp_bytes, ckks_wide_copy, ckks_wide_copy_tmp_bytes, ensure_landing,
        ensure_shaped_round, product_depth,
    },
};

pub(crate) fn ckks_linear_transformation_eval_assign_derived<BE, Dst, P, H, L: BabyStepOperand<BE, Rg>, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut Dst,
    babies: &LinearTransformationBabySteps<BE, Rg, L>,
    lt: &LinearTransformation<P>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSLinearTransformationImpl<Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    P: GLWEDiagonalProd<BE, Rg> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Rg> + poulpy_core::layouts::GetTensorKey<BE, Rg>,
{
    crate::ensure_operand_degrees("ckks_linear_transformation_eval_assign", module, [dst.n()])?;
    // The evaluation checks its own query on what the working copy leaves.
    ckks_ensure!(
        scratch.available() >= BE::scratch_aligned(module.glwe_bytes_of_from_infos(&*dst)),
        "ckks_linear_transformation_eval_assign: scratch below its query"
    );
    scratch.scope(|scratch_local| {
        let (mut tmp, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(dst);
        BE::ckks_linear_transformation_eval_into(module, &mut tmp, dst, babies, lt, keys, &mut scratch_local)?;
        // `ckks_copy` also moves the metadata the evaluation stamped, which a `glwe_copy` would leave stale.
        module.ckks_copy(dst, &tmp, &mut scratch_local)
    })
}

pub(crate) fn ckks_linear_transformation_eval_self_into_derived<BE, Dst, Src, P, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut Dst,
    src: &Src,
    lt: &LinearTransformation<P>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSLinearTransformationImpl<Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEDiagonalProd<BE, Rg> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Rg> + poulpy_core::layouts::GetTensorKey<BE, Rg>,
{
    const OP: &str = "ckks_linear_transformation_eval_self_into";
    crate::ensure_operand_degrees(OP, module, [dst.n(), src.n()])?;
    let plan = lt.index();
    if let Some(lambda) = product_depth(src.slot_layout(), src.log_delta()) {
        return eval_self_shaped(OP, module, dst, src, lt, &plan, lambda, keys, scratch);
    }
    // Only the baby cache is carved: an unprepared `lt` streams its diagonals inside the evaluation, and the nested
    // calls check their own queries on what the cache leaves.
    ckks_ensure!(
        scratch.available() >= module.glwe_linear_transformation_baby_steps_bytes_of(&plan, src),
        "ckks_linear_transformation_eval_self_into: scratch below its baby-step cache"
    );
    let (mut babies, mut scratch) = scratch
        .borrow()
        .take_glwe_linear_transformation_baby_steps_scratch(module, &plan, src);
    BE::ckks_linear_transformation_baby_steps_prepare(module, &mut babies, src, keys, &mut scratch)?;
    BE::ckks_linear_transformation_eval_into(module, dst, src, &babies, lt, keys, &mut scratch)
}

/// The evaluation of a replicated `src`: the rotations of `plan` against its period, the rank of `dst` and the shaping
/// of the layout on the ring, plaintext diagonals, the budget of
/// the diagonals' scale and of the landing into `dst`, the arena against the wide copy, then `M` on a copy of `src`
/// `lambda` bits under its scale and on the full layout, rounded into `dst` with shaping.
#[expect(clippy::too_many_arguments, reason = "the evaluation's operands, its schedule and depth")]
fn eval_self_shaped<BE, Dst, Src, P, H, Rg: Ring>(
    op: &'static str,
    module: &Module<BE>,
    dst: &mut Dst,
    src: &Src,
    lt: &LinearTransformation<P>,
    plan: &LinearTransformationPlan,
    lambda: usize,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSLinearTransformationImpl<Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEDiagonalProd<BE, Rg> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Rg> + poulpy_core::layouts::GetTensorKey<BE, Rg>,
{
    let slot_layout = src.slot_layout();
    for &p in plan.baby_galois.iter().chain(&plan.giant_galois) {
        ensure_admissible_rotation(op, slot_layout, poulpy_core::layouts::galois_parts(p).1 as i64)?;
    }
    ensure_shaped_round::<Rg, _, _>(op, dst, src)?;
    let scale = match lt.first_diagonal_plaintext() {
        Some(first) => {
            ckks_ensure_operand!(
                op,
                first.lt_ciphertext_k().is_none(),
                "a replicated source takes plaintext diagonals"
            );
            first.lt_log_scale()
        }
        None => 0,
    };
    let log_budget = checked_log_budget_sub(op, src.log_budget(), scale)?;
    ensure_landing(op, dst, log_budget, src.log_delta())?;
    let wide = crate::layouts::replicated::layout_at(src, src.k().as_usize() + lambda);
    ckks_ensure!(
        scratch.available() >= BE::scratch_aligned(module.glwe_bytes_of_from_infos(&wide)),
        "{op}: scratch below its working copy"
    );
    let (mut x, mut scratch) = ckks_wide_copy(module, src, lambda, src.log_budget(), scratch)?;
    x.set_slot_layout(SlotLayout::Full);
    BE::ckks_linear_transformation_eval_self_assign(module, &mut x, lt, keys, &mut scratch)?;
    x.set_slot_layout(slot_layout);
    ckks_round_landing(op, module, dst, &x, src.log_delta(), &mut scratch)
}

pub(crate) fn ckks_linear_transformation_eval_self_assign_derived<BE, Dst, P, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut Dst,
    lt: &LinearTransformation<P>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSLinearTransformationImpl<Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    P: GLWEDiagonalProd<BE, Rg> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Rg> + poulpy_core::layouts::GetTensorKey<BE, Rg>,
{
    crate::ensure_operand_degrees("ckks_linear_transformation_eval_self_assign", module, [dst.n()])?;
    // The evaluation checks its own query on what the working copy leaves.
    ckks_ensure!(
        scratch.available() >= BE::scratch_aligned(module.glwe_bytes_of_from_infos(&*dst)),
        "ckks_linear_transformation_eval_self_assign: scratch below its query"
    );
    scratch.scope(|scratch_local| {
        let (mut tmp, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(dst);
        BE::ckks_linear_transformation_eval_self_into(module, &mut tmp, dst, lt, keys, &mut scratch_local)?;
        module.ckks_copy(dst, &tmp, &mut scratch_local)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ckks_linear_transformation_eval_self_tmp_bytes_derived<BE, C, D, K, T, Rg: Ring>(
    module: &Module<BE>,
    streamed: bool,
    ct: &C,
    diagonal: &D,
    plan: &LinearTransformationPlan,
    tsk: &T,
    key: &K,
) -> usize
where
    BE: CKKSLinearTransformationImpl<Rg>,
    C: CKKSCtBounds,
    D: GLWEInfos,
    K: GGLWEInfos,
    T: GGLWEInfos,
{
    let working_copy = BE::scratch_aligned(module.glwe_bytes_of_from_infos(ct));
    // A replicated source evaluates on a copy the shaping depth wider, on the full layout, rounded into the result.
    if let Some(lambda) = product_depth(ct.slot_layout(), ct.log_delta()) {
        return working_copy
            + ckks_wide_copy_tmp_bytes(module, ct, lambda, ct.log_budget(), |wide| {
                let full = CKKSLayout {
                    meta: crate::GLWEPlaintextMeta {
                        slot_layout: SlotLayout::Full,
                        ..wide.meta
                    },
                    ..*wide
                };
                BE::ckks_linear_transformation_eval_self_tmp_bytes(module, streamed, &full, diagonal, plan, tsk, key)
                    .max(ckks_round_landing_tmp_bytes(module, wide))
            });
    }
    let eval = if streamed {
        BE::ckks_linear_transformation_eval_streamed_tmp_bytes(module, ct, diagonal, plan, tsk, key)
    } else {
        BE::ckks_linear_transformation_eval_tmp_bytes(module, ct, diagonal, plan, tsk, key)
    };
    // The `_assign` form copies the result back once the baby cache is released.
    working_copy
        + (module.glwe_linear_transformation_baby_steps_bytes_of(plan, ct)
            + BE::ckks_linear_transformation_baby_steps_prepare_tmp_bytes(module, ct, plan, key).max(eval))
        .max(module.ckks_copy_tmp_bytes(ct, ct))
}
