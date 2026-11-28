//! EvalMod as a bootstrapping step: its routes on the standard ring and the choice between the two rings.

use poulpy_core::{
    GLWEBytesOf, GLWECIEmbed, GLWECITrace, GLWEKeyswitch, GLWELinearTransformationBabyStepsBytesOf, GLWERotate, GLWESwitchDegree,
    layouts::{GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos, Rank, SetBSGSMeta, SetK},
};
use poulpy_hal::{
    execution::{TaskExecutor, worker_scratch_bytes},
    layouts::{Backend, ConjugateInvariant, Module, ScratchArena, Standard},
};

use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout, CKKSResult as Result, GLWEPlaintextInfos, GLWEPlaintextMeta, Scale, SetCKKSInfos,
    SetGLWEPlaintextInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSAllOpsTmpBytes, CKKSConjugateOps, CKKSEvalModOps, CKKSImagOps, CKKSLinearTransformationOps, CKKSMulOps,
        CKKSPow2Ops, CKKSRotateOps, CKKSRoundOps, CKKSSubOps,
    },
    checked_log_budget_sub, ckks_ensure_operand, ckks_log_delta,
    layouts::{
        BootstrappingKeys, BootstrappingKeysLayout, CKKSEvalModInfos, CKKSPlaintextOwned, EvalMod,
        ScratchArenaTakeCKKSCiphertext,
        bootstrapping::bootstrap_layouts,
        eval_mod::{EvalModPlan, EvalModType},
        masked::constant_degree,
        replicated::layout_at,
        validation::{
            check_conversion_key_widths, check_eval_mod_on_ci, ensure_eval_round_interval, ensure_one_base2k, ensure_one_degree,
            ensure_rank_one, ensure_scratch, eval_mod_standard, remove_guard_bits, required_tensor_key,
        },
    },
    oep::derived::dft::ckks_split_halves,
    reference::{eval_mod::eval_mod_key_k, mul::tensor_key_at},
};

use super::{
    ckks_bootstrap_real_part,
    eval_mod_ci::{eval_mod_on_ci, eval_mod_on_ci_tmp_bytes},
    recombine_halves,
};

/// The name of [`ckks_bootstrap_eval_mod`](crate::api::CKKSBootstrappingOps::ckks_bootstrap_eval_mod) in its refusals.
const EVAL_MOD_OP: &str = "ckks_bootstrap_eval_mod";

/// The proxy for the plaintext ops: EvalMod's encoded polynomial coefficients, the
/// widest plaintext the pipeline multiplies by, at their degree.
fn eval_mod_coeffs_layout<BE: Backend, C>(module: &Module<BE>, ct_in: &C, plan: &EvalModPlan) -> CKKSLayout
where
    C: CKKSCtBounds,
{
    let coeffs_meta = plan.coeffs_meta;
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: constant_degree::<_, Standard>(module, coeffs_meta.meta.slot_layout).into(),
            base2k: ct_in.base2k(),
            k: coeffs_meta.k,
            rank: Rank(1),
        },
        meta: coeffs_meta.meta,
    }
}

/// Scratch of [`eval_mod_real`] into `res`, of layout `boot`, from an input of layout `a` when `real`, else the larger
/// of it and [`eval_mod_complex`]. The real route: EvalMod's input, and its copy rounded `w` bits under its scale when
/// `w > 0`, beside EvalMod, the conjugation, the rounding or the rotation of a packed EvalMod. The split: its two
/// inputs, the rounded copy and the imaginary output, beside EvalMod on two worker arenas on a parallel executor, or
/// beside the split, the rounding or the subtraction of EvalRound+.
#[expect(
    clippy::too_many_arguments,
    reason = "the query reads the working bits and the route beside the layouts, the plan and the keys"
)]
fn eval_mod_standard_tmp_bytes<BE, R, P, F>(
    module: &Module<BE>,
    res: &R,
    boot: &CKKSLayout,
    a: &CKKSLayout,
    plan: &P,
    w: usize,
    real: bool,
    keys_layout: &BootstrappingKeysLayout,
) -> usize
where
    BE: Backend,
    Module<BE>: GLWEBytesOf<BE> + CKKSAllOpsTmpBytes<BE> + CKKSEvalModOps<BE> + CKKSRoundOps<BE>,
    R: CKKSCtBounds,
    P: CKKSEvalModInfos<BE, F>,
{
    let coeffs_layout = eval_mod_coeffs_layout(module, a, plan.eval_mod_plan());
    let tsk = &keys_layout.tensor_key;
    // EvalMod writes into a ciphertext of `res`'s width and into `res` itself, which
    // may be allocated wider than its `k`.
    let inputs = plan.eval_mod_standard().map(|eval_mod| {
        let (_, mut meta) = eval_mod.plan.work_layout(a);
        if let SlotLayout::Replicated(_) = meta.slot_layout {
            // EvalMod takes the part `w` bits under the scale of `a` and rounds it into a working copy at its own scale.
            meta.scale = Scale::Log(a.log_delta().saturating_sub(w));
        }
        CKKSLayout {
            glwe_layout: eval_mod.plan.input_layout(a),
            meta,
        }
    });
    let eval_mod = plan.eval_mod_standard().zip(inputs.as_ref()).map_or(0, |(eval_mod, input)| {
        module
            .ckks_eval_mod_tmp_bytes(boot, input, eval_mod, tsk)
            .max(module.ckks_eval_mod_tmp_bytes(res, input, eval_mod, tsk))
    });
    let mut linear = 0;
    for atk in keys_layout.rotation_key_layouts() {
        linear = linear
            .max(module.ckks_all_ops_with_atk_tmp_bytes(res, &coeffs_layout, tsk, atk))
            .max(module.ckks_all_ops_with_atk_tmp_bytes(boot, &coeffs_layout, tsk, atk))
            .max(module.ckks_all_ops_with_atk_tmp_bytes(a, &coeffs_layout, tsk, atk));
        if real && let Some(input) = &inputs {
            linear = linear.max(module.ckks_all_ops_with_atk_tmp_bytes(input, &coeffs_layout, tsk, atk));
        }
    }
    let rounded = inputs
        .as_ref()
        .filter(|_| w > 0)
        .map_or(0, |input| module.ckks_round_tmp_bytes(input, input));
    let input_bytes = inputs.map_or(0, |input| BE::scratch_aligned(module.glwe_bytes_of_from_infos(&input)));
    let copies = 1 + usize::from(w > 0);
    if real {
        return copies * input_bytes + eval_mod.max(linear).max(rounded);
    }
    let eval_mod = if <BE::TaskExecutor as TaskExecutor>::IS_PARALLEL {
        2 * worker_scratch_bytes::<BE>(eval_mod)
    } else {
        eval_mod
    };
    let a_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(a));
    let boot_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(boot));
    (copies + 1) * input_bytes + boot_bytes + eval_mod.max(a_bytes + linear).max(rounded)
}

/// Backend-generic reference of EvalMod as a bootstrapping step, selected by
/// [`impl_ckks_bootstrapping_reference_full`](crate::oep::impl_ckks_bootstrapping_reference_full).
pub trait CKKSBootstrapEvalModReference<BE: Backend>: std::borrow::Borrow<Module<BE>> {
    /// Scratch upper bound for [`Self::ckks_bootstrap_eval_mod_reference`].
    fn ckks_bootstrap_eval_mod_tmp_bytes_reference<R, A, P, F>(
        &self,
        res: &R,
        a: &A,
        plan: &P,
        keys_layout: &BootstrappingKeysLayout,
    ) -> usize
    where
        Module<BE>: GLWEBytesOf<BE>
            + GLWELinearTransformationBabyStepsBytesOf<BE>
            + CKKSAllOpsTmpBytes<BE>
            + CKKSEvalModOps<BE>
            + CKKSAddOps<BE>
            + CKKSMulOps<BE>
            + CKKSLinearTransformationOps<BE>
            + GLWEKeyswitch<BE>
            + GLWECITrace<BE>
            + GLWERotate<BE>
            + CKKSConjugateOps<BE>
            + CKKSSubOps<BE>
            + CKKSImagOps<BE>
            + CKKSRotateOps<BE>
            + CKKSRoundOps<BE>,
        Module<BE>:
            CKKSEvalModOps<BE, ConjugateInvariant> + CKKSPow2Ops<BE, ConjugateInvariant> + CKKSSubOps<BE, ConjugateInvariant>,
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSEvalModInfos<BE, F>,
    {
        let module: &Module<BE> = self.borrow();
        if let Some(eval_mod_ci) = plan.eval_mod_ci() {
            let (boot_layout, _) = bootstrap_layouts(res, a);
            return eval_mod_on_ci_tmp_bytes(module, &boot_layout, eval_mod_ci, plan.eval_round_plus(), keys_layout);
        }
        let Some(message) = replicated_message(plan) else {
            let (boot_layout, a_layout) = bootstrap_layouts(res, a);
            return eval_mod_standard_tmp_bytes(module, res, &boot_layout, &a_layout, plan, 0, false, keys_layout);
        };
        // The route into a ciphertext like `a`, in the layout CoeffsToSlots writes, beside it and its rounding into `res`.
        let mut out = layout_at(a, a.k().as_usize());
        out.meta.slot_layout = plan.eval_mod_plan().slot_layout();
        let real = plan.eval_mod_plan().packed || (message.slots.is_real() && plan.one_eval_mod_on_real_slots());
        let w = plan.working_bits();
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(&out))
            + eval_mod_standard_tmp_bytes(module, &out, &out, &out, plan, w, real, keys_layout)
                .max(module.ckks_round_tmp_bytes(res, &out))
    }

    /// Reference body of [`ckks_bootstrap_eval_mod`](crate::api::CKKSBootstrappingOps::ckks_bootstrap_eval_mod).
    fn ckks_bootstrap_eval_mod_reference<R, A, P, F, K>(
        &self,
        res: &mut R,
        a: &A,
        plan: &P,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        F: Sync,
        Module<BE>: GLWEBytesOf<BE>
            + GLWELinearTransformationBabyStepsBytesOf<BE>
            + CKKSAllOpsTmpBytes<BE>
            + CKKSConjugateOps<BE>
            + CKKSImagOps<BE>
            + CKKSEvalModOps<BE>
            + CKKSPow2Ops<BE>
            + CKKSSubOps<BE>
            + CKKSAddOps<BE>
            + CKKSMulOps<BE>
            + CKKSLinearTransformationOps<BE>
            + GLWEKeyswitch<BE>
            + GLWECITrace<BE>
            + GLWECIEmbed<BE>
            + GLWERotate<BE>
            + GLWESwitchDegree<BE>
            + CKKSRotateOps<BE>
            + CKKSRoundOps<BE>,
        Module<BE>:
            CKKSEvalModOps<BE, ConjugateInvariant> + CKKSPow2Ops<BE, ConjugateInvariant> + CKKSSubOps<BE, ConjugateInvariant>,
        R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + Send,
        A: GLWEToBackendRef<BE> + CKKSCtBounds,
        P: CKKSEvalModInfos<BE, F>,
        K: BootstrappingKeys<BE> + Sync,
        K::TensorKey: Sync,
    {
        let module: &Module<BE> = self.borrow();
        const OP: &str = EVAL_MOD_OP;
        let eval_mod_plan = plan.eval_mod_plan();
        ckks_ensure_operand!(
            OP,
            a.slot_layout() == eval_mod_plan.slot_layout(),
            "takes the layout of its EvalMod: the full layout, or the output of the replicated CoeffsToSlots"
        );
        ckks_ensure_operand!(
            OP,
            plan.message().is_some() || a.slot_layout() == SlotLayout::Full,
            "a plain EvalMod takes the full layout: a replicated input takes the run of a bootstrap"
        );
        ensure_rank_one(OP, a, res)?;
        ensure_one_degree(OP, module.n(), a, res)?;
        // The full layout relabels the output off the guard bits; a run on a replicated layout takes an input
        // `working_bits` above the raised scale, exactly the message ratio above the message, and rounds the output
        // with shaping to the scale of the message.
        let landing = match replicated_message(plan) {
            None => {
                ensure_one_base2k(OP, a, res)?;
                remove_guard_bits(OP, a.log_delta(), plan.c2s_guard_bits())?;
                None
            }
            Some(message) => {
                let w = plan.working_bits();
                let raised = a.log_delta().saturating_sub(w);
                let landed = ckks_log_delta(&message) + (plan.c2s_guard_bits() + plan.s2c_guard_bits()).saturating_sub(w);
                let ratio = eval_mod_plan.log_msg_ratio;
                ckks_ensure_operand!(
                    OP,
                    raised >= landed && raised - landed == ratio,
                    "takes an input {w} bits under the raised scale and {ratio} bits of message ratio above the message"
                );
                let budget = checked_log_budget_sub(OP, a.log_budget(), eval_mod_plan.consumed_bits())?;
                let k_out = budget + raised - landed + ckks_log_delta(&message);
                let max_k = res.max_k().as_usize();
                ckks_ensure_operand!(
                    OP,
                    max_k >= k_out,
                    "lands the result in an output of {k_out} bits, got an allocation of {max_k}"
                );
                Some((message, landed, k_out))
            }
        };
        let one_eval_mod =
            plan.message().map_or(a.slots(), |message| message.slots).is_real() && plan.one_eval_mod_on_real_slots();
        ckks_ensure_operand!(
            OP,
            one_eval_mod || eval_mod_plan.eval_mod_type != EvalModType::ExpCmplx,
            "the complex exponential takes a real message"
        );
        let (standard, on_ci) = match plan.eval_mod_ci() {
            Some(eval_mod_ci) => {
                let ci_keys = check_eval_mod_on_ci(OP, module, a, keys)?;
                ckks_ensure_operand!(OP, a.k() <= res.k(), "takes an input no wider than its output");
                let (tensor_key, trace_key, embed_key) = ci_keys;
                // The conversion to the conjugate-invariant ring consumes its scale before EvalMod, at the scale of `a`.
                let traced = a.k().as_usize().saturating_sub(eval_mod_ci.pre_consumed_bits());
                check_conversion_key_widths(OP, trace_key, embed_key, eval_mod_plan.conversion_widths(traced))?;
                let widest = eval_mod_plan.relinearization_k(traced.saturating_sub(a.log_delta()));
                tensor_key_at::<BE, _, ConjugateInvariant>(OP, tensor_key, widest.into())?;
                (None, Some((eval_mod_ci, ci_keys)))
            }
            None => {
                let eval_mod = eval_mod_standard(OP, plan)?;
                let tensor_key = required_tensor_key(OP, keys.tensor_key())?;
                tensor_key_at::<BE, _, Standard>(OP, tensor_key, eval_mod_key_k(a, eval_mod))?;
                // EvalMod checks this too, past the conjugation.
                checked_log_budget_sub(OP, a.log_budget(), eval_mod.consumed_bits())?;
                (Some((eval_mod, tensor_key)), None)
            }
        };
        ensure_eval_round_interval(plan)?;
        if let Some(keys_layout) = keys.keys_layout() {
            ensure_scratch(
                OP,
                scratch,
                module.ckks_bootstrap_eval_mod_tmp_bytes_reference(res, a, plan, keys_layout),
            )?;
        }
        if let Some((eval_mod, tensor_key)) = standard {
            let real = one_eval_mod || eval_mod.plan.packed;
            match landing {
                None if real => eval_mod_real(module, res, a, eval_mod, 0, tensor_key, keys, scratch)?,
                None => eval_mod_complex(module, res, a, plan, eval_mod, 0, tensor_key, keys, scratch)?,
                Some((message, landed, k_out)) => {
                    let (mut out, mut scratch) = scratch.borrow().take_ckks_ciphertext_like_scratch(a);
                    let w = plan.working_bits();
                    match real {
                        true => eval_mod_real(module, &mut out, a, eval_mod, w, tensor_key, keys, &mut scratch)?,
                        false => eval_mod_complex(module, &mut out, a, plan, eval_mod, w, tensor_key, keys, &mut scratch)?,
                    }
                    // The message lifted by the guard bits of both transforms, rounded to its scale.
                    out.set_slots(message.slots);
                    out.set_slot_layout(message.slot_layout);
                    out.set_scale(Scale::Log(landed));
                    res.set_k(k_out.into());
                    return module.ckks_round(res, &out, &mut scratch);
                }
            }
        } else if let Some((eval_mod_ci, ci_keys)) = on_ci {
            eval_mod_on_ci(module, res, a, plan, eval_mod_ci, ci_keys, keys, scratch)?;
        }
        if !plan.eval_round_plus() {
            plan.stamp_eval_mod_output(OP, res)?;
        }
        Ok(())
    }
}

impl<BE: Backend> CKKSBootstrapEvalModReference<BE> for Module<BE> {}

/// The message of a run of a plan on a replicated layout, whose output the step rounds with shaping, `None` otherwise.
fn replicated_message<BE: Backend, F, P: CKKSEvalModInfos<BE, F>>(plan: &P) -> Option<GLWEPlaintextMeta> {
    plan.message()
        .filter(|_| plan.eval_mod_plan().slot_layout() != SlotLayout::Full)
}

/// `eval_mod` on `r0` into `res_real` and on `i0` into `res_imag`, on a parallel executor at once.
#[allow(clippy::too_many_arguments)]
fn ckks_bootstrap_eval_mod_halves<BE, F, T, C1, C2, R1, R2>(
    module: &Module<BE>,
    r0: &mut C1,
    i0: &mut C2,
    res_real: &mut R1,
    res_imag: &mut R2,
    eval_mod: &EvalMod<F, CKKSPlaintextOwned<BE>>,
    tensor_key: &T,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSEvalModOps<BE>,
    F: Sync,
    T: GetTensorKey<BE> + Sync,
    C1: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + Send,
    C2: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + Send,
    R1: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + Send,
    R2: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + Send,
{
    if !<BE::TaskExecutor as TaskExecutor>::IS_PARALLEL {
        module.ckks_eval_mod(res_real, r0, eval_mod, tensor_key, scratch)?;
        module.ckks_eval_mod(res_imag, i0, eval_mod, tensor_key, scratch)?;
        return Ok(());
    }

    // The two halves share what the layout-sized query reserved for them
    // (`ckks_bootstrap_eval_mod_tmp_bytes`): two worker arenas of EvalMod's scratch.
    let task_bytes = scratch.available() / 2 / BE::SCRATCH_ALIGN * BE::SCRATCH_ALIGN;
    let (arenas, _) = scratch.borrow().split(2, task_bytes);
    let mut arenas = arenas.into_iter();
    let mut scratch_real = arenas.next().unwrap();
    let mut scratch_imag = arenas.next().unwrap();
    let (real, imag) = <BE::TaskExecutor as TaskExecutor>::join(
        || module.ckks_eval_mod(res_real, r0, eval_mod, tensor_key, &mut scratch_real),
        || module.ckks_eval_mod(res_imag, i0, eval_mod, tensor_key, &mut scratch_imag),
    );
    real?;
    imag?;
    Ok(())
}

/// One EvalMod on the real part of `a`, first rounded `w` bits under its scale when `w > 0`: on the real slots of an
/// S2C-first plan without a bypass, or on both batches of a packed EvalMod, whose second comes out times `i` and is
/// rotated onto the first.
#[expect(
    clippy::too_many_arguments,
    reason = "the route reads the working bits beside the EvalMod and the tensor key its entry resolved"
)]
fn eval_mod_real<BE, F, R, A, T, K>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    eval_mod: &EvalMod<F, CKKSPlaintextOwned<BE>>,
    w: usize,
    tensor_key: &T,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSConjugateOps<BE> + CKKSAddOps<BE> + CKKSEvalModOps<BE> + CKKSRoundOps<BE> + CKKSRotateOps<BE>,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    A: GLWEToBackendRef<BE> + CKKSCtBounds,
    T: GetTensorKey<BE>,
    K: BootstrappingKeys<BE>,
{
    let layout = eval_mod.plan.input_layout(a);
    let (mut input, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, a.meta());
    input.set_k(a.k());
    ckks_bootstrap_real_part(module, &mut input, a, keys, &mut scratch)?;
    if w == 0 {
        module.ckks_eval_mod(res, &mut input, eval_mod, tensor_key, &mut scratch)?;
    } else {
        let (mut rounded, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, a.meta());
        rounded.set_k((input.log_budget() + a.log_delta() - w).into());
        module.ckks_round(&mut rounded, &input, &mut scratch)?;
        module.ckks_eval_mod(res, &mut rounded, eval_mod, tensor_key, &mut scratch)?;
    }
    if let Some(batch) = eval_mod.plan.batch_rotation() {
        input.set_k(res.k());
        module.ckks_rotate_into(batch, &mut input, &*res, keys, &mut scratch)?;
        module.ckks_add_assign(res, &input, &mut scratch)?;
        res.set_log_sparsity(res.log_sparsity() + 1);
    }
    Ok(())
}

/// The split of `a`, each half first rounded `w` bits under its scale when `w > 0`, one EvalMod per half and their
/// recombination, from which EvalRound+ takes `K·(re + i·im) = 2K·a`.
#[expect(
    clippy::too_many_arguments,
    reason = "the route reads the plan and the working bits beside the EvalMod and the tensor key its entry resolved"
)]
fn eval_mod_complex<BE, F, R, A, P, T, K>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    plan: &P,
    eval_mod: &EvalMod<F, CKKSPlaintextOwned<BE>>,
    w: usize,
    tensor_key: &T,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    F: Sync,
    Module<BE>: CKKSConjugateOps<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSImagOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSEvalModOps<BE>
        + CKKSRoundOps<BE>,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + Send,
    A: GLWEToBackendRef<BE> + CKKSCtBounds,
    P: CKKSEvalModInfos<BE, F>,
    T: GetTensorKey<BE> + Sync,
    K: BootstrappingKeys<BE>,
{
    let layout = eval_mod.plan.input_layout(a);
    let (mut r0, scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, a.meta());
    let (mut i0, scratch) = scratch.take_ckks_ciphertext_scratch(&layout, a.meta());
    let (mut imag, mut scratch) = scratch.take_ckks_ciphertext_scratch(res, res.meta());
    r0.set_k(a.k());
    i0.set_k(a.k());
    ckks_split_halves(module, &mut r0, &mut i0, a, keys, &mut scratch)?;
    if w == 0 {
        ckks_bootstrap_eval_mod_halves(module, &mut r0, &mut i0, res, &mut imag, eval_mod, tensor_key, &mut scratch)?;
    } else {
        // The real half rounded beside the halves, the imaginary half into `r0`.
        let (mut re, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, a.meta());
        re.set_k((r0.log_budget() + a.log_delta() - w).into());
        module.ckks_round(&mut re, &r0, &mut scratch)?;
        r0.set_k((i0.log_budget() + a.log_delta() - w).into());
        module.ckks_round(&mut r0, &i0, &mut scratch)?;
        ckks_bootstrap_eval_mod_halves(module, &mut re, &mut r0, res, &mut imag, eval_mod, tensor_key, &mut scratch)?;
    }
    recombine_halves(module, res, &mut imag, &mut scratch)?;
    if plan.eval_round_plus() {
        let bits = 1 + plan.eval_mod_plan().f_mod_interval.trailing_zeros() as usize;
        let (mut scaled, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(a, a.meta());
        module.ckks_mul_pow2_into(bits, &mut scaled, a, &mut scratch)?;
        module.ckks_sub_assign(res, &scaled, &mut scratch)?;
    }
    Ok(())
}
