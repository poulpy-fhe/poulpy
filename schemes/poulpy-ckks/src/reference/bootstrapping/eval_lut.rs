//! LUT evaluation as a bootstrapping step, in place of EvalMod.

use poulpy_core::{
    GLWEBytesOf, GLWECopy, GLWENormalize,
    layouts::{
        BSGSMeta, GGLWEInfos, GLWELayout, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos,
        Rank, SetBSGSMeta, SetK, prepared::GLWETensorKeyPreparedToBackendRef,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena, Standard};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CKKSLayout, CKKSResult as Result, GLWEPlaintextMeta, Scale, SetCKKSInfos,
    SlotLayout,
    api::{
        CKKSAddOps, CKKSAllOpsTmpBytes, CKKSConjugateOps, CKKSCopyOps, CKKSEvalModOps, CKKSImagOps, CKKSMulOps, CKKSNegOps,
        CKKSPolynomialEvaluationOps, CKKSPow2Ops, CKKSRoundOps, CKKSSubOps,
    },
    checked_log_budget_sub, ckks_ensure, ckks_ensure_operand, ckks_log_delta,
    eval_lut::{
        ckks_eval_lut, ckks_eval_lut_binary, ckks_eval_lut_from_basis, ckks_lut_power_basis, lut_batch_shares_basis,
        lut_power_basis_count,
    },
    layouts::{
        BootstrappingKeys, BootstrappingKeysLayout, BootstrappingLinearKeys, CKKSCiphertextOwned, CKKSEvalModInfos,
        CKKSPlaintextOwned, EncodedLut, EncodedLutKind, ScratchArenaTakeCKKSCiphertext,
        bootstrapping::bootstrap_layouts,
        eval_mod::EvalModPlan,
        replicated::layout_at,
        validation::{ensure_lut_batch, eval_mod_standard, lut_relinearization_k, remove_guard_bits, required_tensor_key},
    },
    oep::derived::dft::ckks_split_halves,
    reference::mul::tensor_key_at,
};

use super::{ckks_bootstrap_real_part, recombine_halves};

/// The name of [`ckks_eval_lut`](crate::api::CKKSBootstrappingOps::ckks_eval_lut) in its refusals.
const EVAL_LUT_OP: &str = "ckks_eval_lut";

/// Backend-generic reference of LUT evaluation as a bootstrapping step, selected by
/// [`impl_ckks_bootstrapping_reference_full`](crate::oep::impl_ckks_bootstrapping_reference_full).
pub trait CKKSEvalLutReference<BE: Backend>: std::borrow::Borrow<Module<BE>> {
    /// Scratch upper bound for [`Self::ckks_eval_lut_reference`]: the halves and accumulator beside one
    /// LUT-evaluation temporary, and for a batch sharing one power basis, its exponential and powers, so the bound
    /// grows with `luts.len()` only through the union of their schedules.
    fn ckks_eval_lut_tmp_bytes_reference<R, A, P, F>(
        &self,
        res: &R,
        a: &A,
        plan: &P,
        luts: &[EncodedLut<CKKSPlaintextOwned<BE>>],
        keys_layout: &BootstrappingKeysLayout,
    ) -> usize
    where
        Module<BE>: GLWEBytesOf<BE>,
        Module<BE>: CKKSAllOpsTmpBytes<BE>
            + CKKSEvalModOps<BE>
            + CKKSPolynomialEvaluationOps<BE>
            + CKKSMulOps<BE>
            + CKKSAddOps<BE>
            + CKKSSubOps<BE>
            + CKKSRoundOps<BE>,
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSEvalModInfos<BE, F>,
    {
        let module: &Module<BE> = self.borrow();
        let (mut boot_layout, mut a_layout) = bootstrap_layouts(res, a);
        // A replicated step, which its plan's EvalMod gives, runs its operations on that layout, and EvalMod on the phase
        // of the run's message, the input's working bits rounded off.
        let slot_layout = plan.eval_mod_plan().slot_layout();
        let phase = plan.message().filter(|_| slot_layout != SlotLayout::Full).map(|message| {
            boot_layout.meta.slot_layout = slot_layout;
            a_layout.meta.slot_layout = slot_layout;
            let mut phase = layout_at(a, a.k().as_usize().saturating_sub(plan.working_bits()));
            let ratio = luts.first().map_or(0, EncodedLut::log_msg_ratio);
            phase.meta = GLWEPlaintextMeta {
                scale: Scale::Log(ckks_log_delta(&message) + ratio),
                slot_layout,
                ..message
            };
            phase
        });
        let boot_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&boot_layout));
        let a_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&a_layout));
        // The two halves of `a` and the accumulator, beside one LUT-evaluation temporary, a shared power basis, and on a
        // replicated layout with working bits the half rounded off them.
        let basis = if lut_batch_shares_basis(luts) {
            let power = |layout: &GLWELayout| {
                BE::scratch_aligned(module.glwe_bytes_of_from_infos(&GLWELayout {
                    rank: Rank(1),
                    ..*layout
                }))
            };
            lut_power_basis_count(luts) * power(&boot_layout.glwe_layout).max(power(&res.glwe_layout()))
        } else {
            0
        };
        let rounded = if plan.working_bits() > 0 { a_bytes } else { 0 };
        let carved = 2 * a_bytes + 2 * boot_bytes + basis + rounded;
        let tsk = &keys_layout.tensor_key;
        let mut nested = if plan.working_bits() > 0 {
            module.ckks_round_tmp_bytes(&a_layout, &a_layout)
        } else {
            0
        };
        if let Some(eval_mod) = plan
            .eval_mod_standard()
            .filter(|_| luts.iter().any(EncodedLut::requires_eval_mod))
        {
            nested = nested
                .max(module.ckks_eval_mod_tmp_bytes(&boot_layout, &boot_layout, eval_mod, tsk))
                .max(module.ckks_eval_mod_tmp_bytes(res, &boot_layout, eval_mod, tsk));
            if let Some(phase) = &phase {
                nested = nested
                    .max(module.ckks_eval_mod_tmp_bytes(&boot_layout, phase, eval_mod, tsk))
                    .max(module.ckks_eval_mod_tmp_bytes(res, phase, eval_mod, tsk));
            }
        }
        for atk in keys_layout.rotation_key_layouts() {
            for lut in luts {
                nested = nested
                    .max(module.ckks_all_ops_with_atk_tmp_bytes(&boot_layout, lut.coeffs(), tsk, atk))
                    .max(module.ckks_all_ops_with_atk_tmp_bytes(&a_layout, lut.coeffs(), tsk, atk));
            }
        }
        // A general series evaluates on the EvalMod output or a shared basis, a binary cosine on the input half, into
        // the accumulator carved at the effective width of the outputs or into an output itself, at its allocation.
        let output = CKKSLayout {
            glwe_layout: GLWELayout {
                k: res.max_k(),
                ..boot_layout.glwe_layout
            },
            meta: boot_layout.meta,
        };
        for lut in luts {
            for dst in [&boot_layout, &output] {
                nested = nested.max(match lut.kind() {
                    EncodedLutKind::General(series) => module
                        .ckks_eval_poly_tmp_bytes(dst, &boot_layout, series, tsk)
                        .max(module.ckks_eval_poly_from_power_basis_tmp_bytes(dst, &boot_layout, series, tsk)),
                    EncodedLutKind::Binary { cos, .. } => module.ckks_eval_poly_tmp_bytes(dst, &a_layout, cos, tsk),
                });
            }
        }
        // A double-angle chain squares into a temporary of its output's layout.
        if luts
            .iter()
            .any(|lut| matches!(lut.kind(), EncodedLutKind::Binary { chain: Some(_), .. }))
        {
            let size = res.max_size();
            nested = nested.max(
                BE::scratch_aligned(module.glwe_bytes_of_from_infos(&GLWELayout {
                    k: res.max_k(),
                    ..res.glwe_layout()
                })) + module
                    .ckks_square_tmp_bytes(res, res, tsk)
                    .max(module.ckks_add_tmp_bytes(size))
                    .max(module.ckks_sub_tmp_bytes(size)),
            );
        }
        carved + nested
    }

    /// Reference body of [`ckks_eval_lut`](crate::api::CKKSBootstrappingOps::ckks_eval_lut).
    fn ckks_eval_lut_reference<R, A, P, F, K>(
        &self,
        res: &mut [R],
        a: &A,
        plan: &P,
        luts: &[EncodedLut<CKKSPlaintextOwned<BE>>],
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: GLWEBytesOf<BE>
            + CKKSAllOpsTmpBytes<BE>
            + CKKSConjugateOps<BE>
            + CKKSAddOps<BE>
            + CKKSSubOps<BE>
            + CKKSImagOps<BE>
            + CKKSEvalModOps<BE>
            + CKKSPolynomialEvaluationOps<BE>
            + CKKSCopyOps<BE>
            + CKKSMulOps<BE>
            + CKKSPow2Ops<BE>
            + CKKSNegOps<BE>
            + CKKSRoundOps<BE>
            + GLWECopy<BE>
            + GLWENormalize<BE>,
        R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        A: GLWEToBackendRef<BE> + CKKSCtBounds,
        P: CKKSEvalModInfos<BE, F>,
        K: BootstrappingKeys<BE>,
        CKKSCiphertextOwned<BE>:
            GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + BSGSMeta,
        GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    {
        let module: &Module<BE> = self.borrow();
        const OP: &str = EVAL_LUT_OP;
        ckks_ensure_operand!(
            OP,
            !plan.eval_round_plus(),
            "the functional bootstrap does not run the EvalRound+ bypass"
        );
        ensure_lut_batch(OP, module.n(), a, res, luts, plan)?;
        // A replicated layout's input sits its working bits under the raised scale, both guard bits above the phase.
        let log_delta = remove_guard_bits(OP, a.log_delta(), plan.c2s_guard_bits() + plan.s2c_guard_bits())?;
        let w = plan.working_bits();
        let tensor_key = required_tensor_key(OP, keys.tensor_key())?;
        // Every conjugation of the step (real part, split, LUT symmetrization) switches at a width at most `a.k()`.
        keys.get_automorphism_key(-1, a.k())
            .map_err(|source| CKKSCompositionError::automorphism_key_lookup(OP, 0, a.k().into(), source))?;
        let a_k = a.k().as_usize();
        for lut in luts {
            check_lut_capacity(OP, a.log_budget(), log_delta, plan.eval_mod_plan(), lut, tensor_key)?;
            if let Some((_, k)) = plan.eval_lut_output(OP, lut, a_k)? {
                let res_k = res[0].k().as_usize();
                ckks_ensure_operand!(OP, res_k >= k, "takes outputs of at least {k} bits, got {res_k}");
            }
        }
        // The evaluation runs at the width of `res`: a narrower output can fail after it was written.
        ckks_ensure_operand!(OP, a.k() <= res[0].k(), "takes an input no wider than its output");
        if let Some(keys_layout) = keys.keys_layout() {
            let bytes = module.ckks_eval_lut_tmp_bytes_reference(&res[0], a, plan, luts, keys_layout);
            ckks_ensure!(
                scratch.available() >= bytes,
                "{OP} needs a scratch arena of {bytes} bytes, got {}",
                scratch.available()
            );
        }
        let shared = lut_batch_shares_basis(luts);
        let boot_layout = bootstrap_layouts(&res[0], a).0.glwe_layout;
        let message_slots = plan.message().map_or(a.slots(), |message| message.slots);
        scratch.scope(|scratch| {
            if message_slots.is_real() && plan.real_part_on_real_slots() {
                let (mut r0, mut scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
                ckks_bootstrap_real_part(module, &mut r0, a, keys, &mut scratch)?;
                if w == 0 {
                    r0.set_log_delta(log_delta);
                    return eval_lut_batch(module, res, &mut r0, plan, luts, keys, tensor_key, shared, &mut scratch);
                }
                let (mut re, mut scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
                round_off_working_bits(module, &mut re, &r0, w, log_delta, &mut scratch)?;
                return eval_lut_batch(module, res, &mut re, plan, luts, keys, tensor_key, shared, &mut scratch);
            }

            let (mut r0, scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
            let (mut i0, scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
            let (mut acc, mut scratch) = scratch.take_ckks_ciphertext_scratch(&boot_layout, a.meta());
            ckks_split_halves(module, &mut r0, &mut i0, a, keys, &mut scratch)?;
            // With working bits, the real half rounded beside the halves and the imaginary half into `r0`.
            let (mut re, mut scratch) = match w {
                0 => (None, scratch),
                _ => {
                    let (re, scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
                    (Some(re), scratch)
                }
            };
            let (real, i0) = match re.as_mut() {
                None => {
                    r0.set_log_delta(log_delta);
                    i0.set_log_delta(log_delta);
                    (&mut r0, &mut i0)
                }
                Some(re) => {
                    round_off_working_bits(module, re, &r0, w, log_delta, &mut scratch)?;
                    round_off_working_bits(module, &mut r0, &i0, w, log_delta, &mut scratch)?;
                    (re, &mut r0)
                }
            };

            eval_lut_batch(module, res, real, plan, luts, keys, tensor_key, shared, &mut scratch)?;

            // The accumulator takes each LUT's imaginary half and folds it into its output before the next LUT, which
            // keeps the carved working set independent of the batch size. Multiplication produces its result at the
            // destination's requested `k`, so the accumulator is restored to the full width before each reuse;
            // otherwise the first LUT's consumption would clamp every later one.
            let acc_meta = acc.meta();
            if shared {
                let (basis, mut scratch) = ckks_lut_power_basis(
                    module,
                    i0,
                    &boot_layout,
                    eval_mod_standard(OP, plan)?,
                    luts,
                    tensor_key,
                    scratch.borrow(),
                )?;
                for (ct_out, lut) in res.iter_mut().zip(luts) {
                    acc.set_meta(acc_meta);
                    acc.set_k(boot_layout.k);
                    ckks_eval_lut_from_basis(module, &mut acc, lut, &basis, keys, tensor_key, &mut scratch)?;
                    recombine_halves(module, ct_out, &mut acc, &mut scratch)?;
                }
            } else {
                for (ct_out, lut) in res.iter_mut().zip(luts) {
                    acc.set_meta(acc_meta);
                    acc.set_k(boot_layout.k);
                    ckks_eval_encoded_lut(module, &mut acc, &*i0, plan, lut, keys, tensor_key, &mut scratch)?;
                    recombine_halves(module, ct_out, &mut acc, &mut scratch)?;
                }
            }
            Result::Ok(())
        })?;
        for (out, lut) in res.iter_mut().zip(luts) {
            if let Some((meta, k)) = plan.eval_lut_output(OP, lut, a_k)? {
                ckks_ensure!(
                    out.k().as_usize() >= k,
                    "{OP} produced k={}, below required {k}",
                    out.k().as_usize()
                );
                out.set_meta(meta);
                out.set_k(k.into());
            }
        }
        Ok(())
    }
}

impl<BE: Backend> CKKSEvalLutReference<BE> for Module<BE> {}

/// `res` holding `a`, a half of the LUT step's input, rounded with shaping `w` bits under its scale, relabelled at the
/// phase's `log_delta`.
fn round_off_working_bits<BE, R, A>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    w: usize,
    log_delta: usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSRoundOps<BE>,
    R: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    res.set_k((a.log_budget() + a.log_delta() - w).into());
    module.ckks_round(res, a, scratch)?;
    res.set_log_delta(log_delta);
    Ok(())
}

/// What `lut` takes of an input of `log_budget` bits of budget at scale `log_delta`, the guard bits gone: the tensor key
/// of its widest product and the budget of its evaluation, so that neither refuses past a write.
fn check_lut_capacity<BE, T>(
    op: &'static str,
    log_budget: usize,
    log_delta: usize,
    eval_mod: &EvalModPlan,
    lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
    tensor_key: &T,
) -> Result<()>
where
    BE: Backend,
    T: GetTensorKey<BE>,
{
    let left = if lut.requires_eval_mod() {
        checked_log_budget_sub(op, log_budget, eval_mod.consumed_bits())?
    } else {
        log_budget
    };
    let widest = lut_relinearization_k(eval_mod, lut, log_budget, log_delta);
    tensor_key_at::<BE, _, Standard>(op, tensor_key, widest.into())?;
    checked_log_budget_sub(op, left, lut.consumed_bits(log_delta))?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the LUT evaluation reads the rotation keys and the tensor key of the plan's ring"
)]
fn ckks_eval_encoded_lut<BE, F, P, K, T, C, R>(
    module: &Module<BE>,
    ct_out: &mut R,
    ct_in: &C,
    plan: &P,
    lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
    keys: &K,
    tensor_key: &T,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    P: CKKSEvalModInfos<BE, F>,
    Module<BE>: CKKSConjugateOps<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSPolynomialEvaluationOps<BE>
        + CKKSMulOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSNegOps<BE>
        + GLWECopy<BE>
        + GLWENormalize<BE>,
    K: BootstrappingLinearKeys<BE>,
    T: GetTensorKey<BE>,
    C: GLWEToBackendRef<BE> + CKKSCtBounds,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + BSGSMeta,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    match lut.kind() {
        EncodedLutKind::General(series) => ckks_eval_lut(
            module,
            ct_out,
            ct_in,
            eval_mod_standard(EVAL_LUT_OP, plan)?,
            series,
            keys,
            tensor_key,
            scratch,
        )?,
        EncodedLutKind::Binary { cos, chain } => {
            ckks_eval_lut_binary(module, ct_out, ct_in, cos, chain.as_ref(), tensor_key, scratch)?
        }
    }
    Ok(())
}

/// Evaluates every LUT of a batch against one transformed half, writing into
/// `outs`. Equal-arity general LUTs share one power basis; a batch containing a
/// binary LUT falls back to evaluating each LUT against the shared input.
#[allow(clippy::too_many_arguments)]
fn eval_lut_batch<BE, F, P, K, T, C, R>(
    module: &Module<BE>,
    outs: &mut [R],
    ct: &mut C,
    plan: &P,
    luts: &[EncodedLut<CKKSPlaintextOwned<BE>>],
    keys: &K,
    tensor_key: &T,
    shared: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    P: CKKSEvalModInfos<BE, F>,
    Module<BE>: CKKSConjugateOps<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSPolynomialEvaluationOps<BE>
        + CKKSCopyOps<BE>
        + CKKSMulOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSNegOps<BE>
        + GLWECopy<BE>
        + GLWENormalize<BE>,
    K: BootstrappingLinearKeys<BE>,
    T: GetTensorKey<BE>,
    C: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + BSGSMeta,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    if shared {
        // One EvalMod reads the input, which leaves it to the basis.
        let layout = GLWELayout {
            n: outs[0].n(),
            base2k: outs[0].base2k(),
            k: outs[0].k(),
            rank: outs[0].rank(),
        };
        let (basis, mut scratch) = ckks_lut_power_basis(
            module,
            ct,
            &layout,
            eval_mod_standard(EVAL_LUT_OP, plan)?,
            luts,
            tensor_key,
            scratch.borrow(),
        )?;
        for (out, lut) in outs.iter_mut().zip(luts) {
            ckks_eval_lut_from_basis(module, out, lut, &basis, keys, tensor_key, &mut scratch)?;
        }
        return Ok(());
    }
    for (out, lut) in outs.iter_mut().zip(luts) {
        ckks_eval_encoded_lut(module, out, &*ct, plan, lut, keys, tensor_key, scratch)?;
    }
    Ok(())
}
