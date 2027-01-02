//! The bootstrap and the functional bootstrap, composed from the public steps.
use poulpy_core::{
    GLWEBytesOf,
    layouts::{GLWEToBackendMut, GLWEToBackendRef, LWEInfos, SetBSGSMeta},
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout, CKKSResult as Result, SetCKKSInfos, SlotLayout,
    api::{CKKSAddOps, CKKSBootstrappingOps, CKKSCopyOps, CKKSDFTOps, CKKSPow2Ops},
    layouts::{
        BootstrappingContextPrepared, BootstrappingKeys, BootstrappingKeysLayout, BootstrappingPipeline, BootstrappingRun,
        CKKSCiphertextOwned, CKKSDFTFactors, CKKSEvalModInfos, CKKSPlaintextOwned, Decode, Encode, EncodedLut,
        ScratchArenaTakeCKKSCiphertext, Standard,
        bootstrapping::bootstrap_layouts,
        ciphertext::CKKSWorkLayout,
        validation::{check_bootstrap_entry, check_functional_entry},
    },
    oep::CKKSBootstrappingImpl,
};

/// The largest query of `dft` over the rotation key layouts: a narrow key has a wider digit, which can need more
/// scratch than the wide key.
fn dft_tmp_bytes<BE, Dir, Fmt, D>(
    module: &Module<BE>,
    dst: &impl CKKSCtBounds,
    src: &impl CKKSCtBounds,
    dft: &D,
    keys_layout: &BootstrappingKeysLayout,
) -> usize
where
    BE: CKKSBootstrappingImpl,
    D: CKKSDFTFactors<BE, Dir, Fmt>,
{
    keys_layout
        .rotation_key_layouts()
        .map(|atk| module.ckks_dft_tmp_bytes(dst, src, dft, atk))
        .max()
        .unwrap_or(0)
}

/// `ckks_bootstrap_derived`: the raised ciphertext beside every stage, the copy of the input beside the stages up to
/// the raise, the EvalRound+ bypass beside CoeffsToSlots and EvalMod.
pub(crate) fn ckks_bootstrap_tmp_bytes_derived<BE, C1, C2, F>(
    module: &Module<BE>,
    res: &C1,
    a: &C2,
    ctx: &BootstrappingContextPrepared<BE, F>,
    luts: Option<&[EncodedLut<CKKSPlaintextOwned<BE>>]>,
    keys_layout: &BootstrappingKeysLayout,
) -> usize
where
    BE: CKKSBootstrappingImpl,
    C1: CKKSCtBounds,
    C2: CKKSCtBounds,
{
    let run = ctx.run(a.meta());
    let (working, in_layout) = s2c_layouts(res, a, &run);
    let boot_layout = ctx.raise_layout(working);
    let boot_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&boot_layout));
    let in_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&in_layout));

    let stages = ctx.stage_widths();
    let k = working.k().as_usize();
    let eval_bits = if luts.is_some() { 0 } else { stages.eval_mod_bits() };
    let starts = stages.stage_starts(k, a.k().as_usize(), eval_bits);
    // Narrowing leaves the allocation of the raised ciphertext in place.
    let z = CKKSWorkLayout::at(&boot_layout, k);
    let slots = CKKSWorkLayout::at(&boot_layout, starts.as_ref().map_or(k, |s| s.after_c2s));
    let eval = match luts {
        Some(luts) => module.ckks_eval_lut_tmp_bytes(res, &slots, &run, luts, keys_layout),
        None => module.ckks_bootstrap_eval_mod_tmp_bytes(res, &slots, &run, keys_layout),
    };
    let mut after_raise = dft_tmp_bytes::<_, Encode, Standard, _>(module, &z, &z, &run, keys_layout).max(eval);
    if let Some(bypass) = ctx.coeffs_to_slots_bypass() {
        let hp_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&working));
        let hp = CKKSWorkLayout::at(&working, k.saturating_sub(bypass.consumed_bits()));
        let evaluated = CKKSWorkLayout::at(res, starts.as_ref().map_or(k, |s| s.after_eval));
        let sum = CKKSWorkLayout::at(&working, starts.as_ref().map_or(k, |s| s.after_step));
        after_raise = hp_bytes
            + after_raise
                .max(dft_tmp_bytes(module, &working, &working, bypass, keys_layout))
                .max(module.ckks_copy_tmp_bytes(&working, &z))
                .max(module.ckks_copy_tmp_bytes(&evaluated, &sum))
                .max(module.ckks_mul_pow2_tmp_bytes(hp.size()))
                .max(module.ckks_add_tmp_bytes(hp.size()));
    }
    if boot_layout.k() > working.k() {
        after_raise = after_raise.max(module.ckks_mul_pow2_tmp_bytes(boot_layout.size()));
    }
    let input_k = a.k().as_usize();
    let coeffs = CKKSWorkLayout::at(&in_layout, stages.raise_input_k(input_k).unwrap_or(input_k));
    let raise = module.ckks_mod_raise_tmp_bytes(&boot_layout, &coeffs, ctx, keys_layout);
    let before_raise = match ctx.pipeline() {
        BootstrappingPipeline::S2CFirst => {
            let input = match ctx.slots_to_coeffs().plan().slot_layout() {
                SlotLayout::Full => module.ckks_double_tmp_bytes(in_layout.size()),
                SlotLayout::Replicated(_) => module.ckks_copy_tmp_bytes(&in_layout, a),
            };
            let copy = CKKSWorkLayout::at(&in_layout, input_k);
            dft_tmp_bytes::<_, Decode, Standard, _>(module, &copy, &copy, &run, keys_layout).max(input)
        }
        BootstrappingPipeline::C2SFirst => {
            let out = CKKSWorkLayout::at(res, starts.map_or(k, |s| s.slots_to_coeffs));
            after_raise = after_raise.max(dft_tmp_bytes(module, &out, &out, ctx.slots_to_coeffs(), keys_layout));
            module.ckks_copy_tmp_bytes(&in_layout, a)
        }
    };
    boot_bytes + after_raise.max(in_bytes + before_raise.max(raise))
}

/// The working layout of a bootstrap into `res` and the copy of `a` SlotsToCoeffs runs on, wide enough for the lift of
/// SlotsToCoeffs.
fn s2c_layouts<BE: Backend, F>(
    res: &impl CKKSCtBounds,
    a: &impl CKKSCtBounds,
    run: &BootstrappingRun<'_, BE, F>,
) -> (CKKSLayout, CKKSLayout) {
    let (boot_layout, mut in_layout) = bootstrap_layouts(res, a);
    in_layout.glwe_layout.k = (a.k().as_usize() + CKKSDFTFactors::<BE, Decode, Standard>::input_lift(run)).into();
    (boot_layout, in_layout)
}

/// SlotsToCoeffs and the raise of `a` into `z`, on a copy of layout `layout` released once `z` holds the raised
/// ciphertext: `a` doubled on the full layout and copied on a replicated one, into a copy carved wide enough for the lift
/// of SlotsToCoeffs.
fn slots_to_coeffs_and_raise<BE, F, K, Z>(
    module: &Module<BE>,
    z: &mut Z,
    a: &CKKSCiphertextOwned<BE>,
    layout: &CKKSLayout,
    run: &BootstrappingRun<'_, BE, F>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSBootstrappingImpl,
    K: BootstrappingKeys<BE>,
    Z: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    scratch.scope(|scratch| {
        let (mut coeffs, mut scratch) = scratch.take_ckks_ciphertext_scratch(layout, a.meta());
        if CKKSDFTFactors::<BE, Decode, Standard>::dft_plan(run).slot_layout() == SlotLayout::Full {
            // The split path's `2 * a`: a `Split` decode matrix equals the standard one once its halves recombine.
            module.ckks_double_into(&mut coeffs, a, &mut scratch)?;
        } else {
            // At scaling 1: halving the diagonals for a doubled input costs them a bit of precision.
            module.ckks_copy(&mut coeffs, a, &mut scratch)?;
        }
        module.ckks_slots_to_coeffs_assign(&mut coeffs, run, keys, &mut scratch)?;
        module.ckks_mod_raise(z, &mut coeffs, run, keys, &mut scratch)
    })
}

// Offset keys fix ModUp's width. Drop the excess high bits before the remaining factors.
fn narrow_after_raise<BE, Z>(
    module: &Module<BE>,
    z: &mut Z,
    working: &CKKSLayout,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSBootstrappingImpl,
    Z: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    if z.k() > working.k() {
        module.ckks_mul_pow2_assign(z.k().as_usize() - working.k().as_usize(), z, scratch)?;
        z.set_k(working.k());
    }
    Ok(())
}

/// Default body of `ckks_bootstrap`: the steps by the plan of `ctx`, through a [`BootstrappingRun`] of the input's
/// metadata.
pub(crate) fn ckks_bootstrap_derived<BE, F, K>(
    module: &Module<BE>,
    res: &mut CKKSCiphertextOwned<BE>,
    a: &CKKSCiphertextOwned<BE>,
    ctx: &BootstrappingContextPrepared<BE, F>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSBootstrappingImpl,
    F: Sync,
    K: BootstrappingKeys<BE> + Sync,
    K::TensorKey: Sync,
{
    check_bootstrap_entry(module, res, a, ctx, keys, scratch.available())?;
    let run = ctx.run(a.meta());
    let (working, in_layout) = s2c_layouts(&*res, a, &run);
    let boot_layout = ctx.raise_layout(working);
    scratch.scope(|scratch| {
        let (mut z, mut scratch) = scratch.take_ckks_ciphertext_scratch(&boot_layout, a.meta());
        match ctx.pipeline() {
            BootstrappingPipeline::S2CFirst => {
                slots_to_coeffs_and_raise(module, &mut z, a, &in_layout, &run, keys, &mut scratch)?;
            }
            BootstrappingPipeline::C2SFirst => {
                // The raise clobbers its input: it works on a copy, released once `z` holds the raised ciphertext.
                scratch.scope(|scratch| {
                    let (mut copy, mut scratch) = scratch.take_ckks_ciphertext_scratch(a, a.meta());
                    module.ckks_copy(&mut copy, a, &mut scratch)?;
                    module.ckks_mod_raise(&mut z, &mut copy, &run, keys, &mut scratch)
                })?;
            }
        }
        narrow_after_raise(module, &mut z, &working, &mut scratch)?;
        coeffs_to_slots_and_eval_mod(module, res, &mut z, &run, keys, &mut scratch)?;
        if ctx.pipeline() == BootstrappingPipeline::C2SFirst {
            module.ckks_slots_to_coeffs_assign(res, &run, keys, &mut scratch)?;
        }
        Ok(())
    })
}

/// CoeffsToSlots on `z` and EvalMod into `res`, with the EvalRound+ bypass when the plan has one.
fn coeffs_to_slots_and_eval_mod<BE, F, K, R, Z>(
    module: &Module<BE>,
    res: &mut R,
    z: &mut Z,
    run: &BootstrappingRun<'_, BE, F>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSBootstrappingImpl,
    F: Sync,
    K: BootstrappingKeys<BE> + Sync,
    K::TensorKey: Sync,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta + Send,
    Z: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    let Some(bypass) = run.bypass() else {
        module.ckks_coeffs_to_slots_assign(z, run, keys, scratch)?;
        return module.ckks_bootstrap_eval_mod(res, &*z, run, keys, scratch);
    };
    let (mut z_hp, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&*z, z.meta());
    module.ckks_copy(&mut z_hp, &*z, &mut scratch)?;
    module.ckks_coeffs_to_slots_assign(&mut z_hp, &bypass, keys, &mut scratch)?;
    module.ckks_coeffs_to_slots_assign(z, run, keys, &mut scratch)?;
    module.ckks_bootstrap_eval_mod(res, &*z, run, keys, &mut scratch)?;
    // `2·z_hp`, the bypass on the packed halves, which the split doubles as `2·Re` and `2·Im`.
    module.ckks_mul_pow2_assign(1, &mut z_hp, &mut scratch)?;
    module.ckks_add_assign(&mut z_hp, &*res, &mut scratch)?;
    module.ckks_copy(res, &z_hp, &mut scratch)?;
    run.stamp_eval_mod_output("ckks_bootstrap", res)?;
    Ok(())
}

/// Default body of `ckks_functional_bootstrap`: the steps by the plan of `ctx`, through a [`BootstrappingRun`] of the
/// input's metadata, the LUT step last.
pub(crate) fn ckks_functional_bootstrap_derived<BE, F, K>(
    module: &Module<BE>,
    res: &mut [CKKSCiphertextOwned<BE>],
    a: &CKKSCiphertextOwned<BE>,
    ctx: &BootstrappingContextPrepared<BE, F>,
    luts: &[EncodedLut<CKKSPlaintextOwned<BE>>],
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSBootstrappingImpl,
    K: BootstrappingKeys<BE>,
{
    check_functional_entry(module, res, a, ctx, luts, keys, scratch.available())?;
    let run = ctx.run(a.meta());
    let (working, in_layout) = s2c_layouts(&res[0], a, &run);
    let boot_layout = ctx.raise_layout(working);
    scratch.scope(|scratch| {
        let (mut z, mut scratch) = scratch.take_ckks_ciphertext_scratch(&boot_layout, a.meta());
        slots_to_coeffs_and_raise(module, &mut z, a, &in_layout, &run, keys, &mut scratch)?;
        narrow_after_raise(module, &mut z, &working, &mut scratch)?;
        module.ckks_coeffs_to_slots_assign(&mut z, &run, keys, &mut scratch)?;
        module.ckks_eval_lut(res, &z, &run, luts, keys, &mut scratch)
    })
}
