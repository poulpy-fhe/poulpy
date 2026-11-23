//! GBFV bootstrapping, composed of the GBFV operations: Magma's `RingBootstrapping` and
//! `FieldBootstrapping`, step by step.

use anyhow::{Result, ensure};
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        Degree, GGLWEPreparedToBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVCiphertextPreparedFactory,
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingModulus, GBFVBootstrappingSetupPrepared,
        GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulusPreparedInfos,
        ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        validation::{check_automorphism_key, check_keyswitch_key, check_scratch, check_tensor_key},
    },
    oep::GBFVBootstrappingImpl,
};

/// The layout of the sparse ciphertext of the inner product: that of `a` at the precision
/// `sparse_k`.
fn sparse_layout<A: GLWEInfos>(a: &A, sparse_k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        n: a.n(),
        base2k: a.base2k(),
        k: sparse_k,
        rank: a.rank(),
    }
}

/// The number of SlotToCoeff stages that run before the inner product: all of them but the
/// deferred ones, which only ring bootstrapping has.
fn stc_leading<BE: GBFVBootstrappingImpl>(setup: &GBFVBootstrappingSetupPrepared<BE>) -> usize {
    setup.stc_maps().len() - setup.stc_deferred()
}

/// Scratch of both bootstrapping variants: the carved ciphertext beside the largest query of
/// their steps, the automorphism keys at each layout of `keys_layout`.
pub(crate) fn gbfv_bootstrap_tmp_bytes_derived<BE, R, A>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    sparse_k: TorusPrecision,
    keys_layout: &GBFVBootstrappingKeysLayout,
) -> usize
where
    BE: GBFVBootstrappingImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE> + GLWEShift<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let layout: GLWELayout = res_infos.glwe_layout();
    let carve: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout));
    let mut steps: usize = 0;
    for key in keys_layout.automorphism_key_layouts() {
        for map in setup.stc_maps().iter().chain(setup.cts_maps()) {
            steps = steps
                .max(BE::gbfv_linear_map_apply_tmp_bytes(module, &layout, a_infos, map, key))
                .max(BE::gbfv_linear_map_apply_tmp_bytes(module, &layout, &layout, map, key));
        }
        steps = steps.max(BE::gbfv_scaled_trace_tmp_bytes(module, &layout, &layout, key));
    }
    let encapsulation = &keys_layout.encapsulation;
    let sparse_to_dense = encapsulation
        .sparse_to_dense
        .as_ref()
        .unwrap_or(&encapsulation.dense_to_sparse);
    for input in [a_infos.glwe_layout(), layout] {
        steps = steps.max(BE::gbfv_inner_product_tmp_bytes(
            module,
            &layout,
            &input,
            setup.grid(),
            sparse_k,
            &encapsulation.dense_to_sparse,
            sparse_to_dense,
        ));
    }
    steps = steps.max(BE::gbfv_polynomial_evaluate_tmp_bytes(
        module,
        &layout,
        &layout,
        setup.polynomial_ptxt_mod(),
        &keys_layout.tensor_key,
    ));
    if let Some(multiplier) = setup.stc_multiplier() {
        steps = steps.max(BE::gbfv_mul_pt_tmp_bytes(module, &layout, a_infos, multiplier));
    }
    if let Some(multiplier) = setup.cts_multiplier() {
        steps = steps.max(BE::gbfv_mul_pt_tmp_bytes(module, &layout, &layout, multiplier));
    }
    carve + steps
}

/// Refuses, before any write, the operands of a bootstrapping of the variant `ring`: a setup of
/// the other variant, a ciphertext not recording the setup's `t`, a destination of another
/// layout than the setup's, mismatched shapes, a zero `sparse_k`, a key that does not cover its
/// step, a constant left unfolded without its multiplier, and an arena below `tmp_bytes`. The
/// inner product reads `a` when no step precedes it.
#[allow(clippy::too_many_arguments)]
fn check_bootstrap<BE, D, A, K>(
    op: &'static str,
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &D,
    a: &A,
    sparse_k: TorusPrecision,
    keys: &K,
    ring: bool,
    tmp_bytes: usize,
    available: usize,
) -> Result<()>
where
    BE: GBFVBootstrappingImpl,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    let (variant, name) = match setup.params().variant {
        GBFVBootstrappingVariant::Ring { .. } => (true, "ring"),
        GBFVBootstrappingVariant::Field { .. } => (false, "field"),
    };
    ensure!(variant == ring, "{op}: the setup is one of {name} bootstrapping");
    ensure!(
        a.ptxt_mod().is_some_and(|recorded| **recorded == **setup.moduli().t()),
        "{op}: the ciphertext does not record the plaintext modulus t of the setup"
    );
    ensure!(
        setup.polynomial_ptxt_mod().serves(dst),
        "{op}: the setup is prepared for another layout than the destination"
    );
    ensure!(
        a.n() == dst.n() && a.base2k() == dst.base2k() && a.rank() == dst.rank() && dst.n().as_usize() <= module.n(),
        "{op}: the ciphertext and the destination differ in degree, base2k or rank, or exceed the module degree"
    );
    ensure!(sparse_k.as_usize() > 0, "{op}: the sparse precision must be positive");
    // The keys of every step: the automorphisms of the stages and of the trace, covering both
    // the input, which the first stage reads, and the destination; the tensor key of the
    // polynomial evaluation; and the encapsulation keys of the inner product, whose input is the
    // ciphertext when no step precedes it (ring bootstrapping with every SlotToCoeff stage
    // deferred).
    for &galois in setup.galois_elements() {
        check_automorphism_key(op, dst, keys, galois, a.k().max(dst.k()))?;
    }
    let tensor_k: TorusPrecision = TorusPrecision(dst.k().as_u32() + setup.polynomial_ptxt_mod().t_k().as_u32());
    check_tensor_key(op, dst, keys, tensor_k)?;
    let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
    let inner_input_k: TorusPrecision = if ring && stc_leading(setup) == 0 { a.k() } else { dst.k() };
    check_keyswitch_key(
        op,
        &sparse_layout(dst, sparse_k),
        dense_to_sparse,
        inner_input_k.min(sparse_k),
    )?;
    check_keyswitch_key(op, dst, sparse_to_dense, dst.k())?;
    ensure!(
        !setup.cts_maps().is_empty() || setup.cts_multiplier().is_some(),
        "{op}: the setup has neither CoeffToSlot stages nor their multiplier"
    );
    ensure!(
        ring || !setup.stc_maps().is_empty() || setup.stc_multiplier().is_some(),
        "{op}: the setup has neither SlotToCoeff stages nor their multiplier"
    );
    check_scratch(op, tmp_bytes, available)
}

/// A step from the current ciphertext (`a` before the first step) into the other of `dst` and
/// the carved `tmp`; `started` and `next_to_dst` track where the current ciphertext is.
macro_rules! step_into {
    ($started:ident, $next_to_dst:ident, $dst:ident, $tmp:ident, $a:ident, |$out:ident, $inp:ident| $body:expr) => {{
        match ($started, $next_to_dst) {
            (false, true) => {
                let ($out, $inp) = (&mut *$dst, &*$a);
                $body?;
            }
            (false, false) => {
                let ($out, $inp) = (&mut $tmp, &*$a);
                $body?;
            }
            (true, true) => {
                let ($out, $inp) = (&mut *$dst, &$tmp);
                $body?;
            }
            (true, false) => {
                let ($out, $inp) = (&mut $tmp, &*$dst);
                $body?;
            }
        }
        $started = true;
        $next_to_dst = !$next_to_dst;
    }};
}

/// A step on the current ciphertext in place, after a first step into a buffer.
macro_rules! step_assign {
    ($started:ident, $next_to_dst:ident, $dst:ident, $tmp:ident, |$cur:ident| $body:expr) => {{
        debug_assert!($started, "an in-place step runs after a step into a buffer");
        if $next_to_dst {
            let $cur = &mut $tmp;
            $body?;
        } else {
            let $cur = &mut *$dst;
            $body?;
        }
    }};
}

/// Magma's `RingBootstrapping` on `a` into `dst`, through the selected backend. Every step is
/// checked first, so that none refuses after the first write; `a` records `p` during the run and
/// `t` again at its end, with the noise estimate it had.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_ring_bootstrap_derived<BE, D, A, K>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut D,
    a: &mut A,
    sparse_k: TorusPrecision,
    keys: &K,
    keys_layout: &GBFVBootstrappingKeysLayout,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVBootstrappingImpl,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
    A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    const OP: &str = "gbfv_ring_bootstrap";
    let tmp_bytes: usize = BE::gbfv_ring_bootstrap_tmp_bytes(module, &*dst, &*a, setup, sparse_k, keys_layout);
    check_bootstrap(
        OP,
        module,
        setup,
        &*dst,
        &*a,
        sparse_k,
        keys,
        true,
        tmp_bytes,
        scratch.available(),
    )?;

    let moduli = setup.moduli();
    let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
    let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());
    let layout: GLWELayout = dst.glwe_layout();
    let (stc_leading, deferred): (usize, usize) = (stc_leading(setup), setup.stc_deferred());
    // The steps writing a new ciphertext alternate between `dst` and a carved ciphertext, the
    // first reading `a`; the first one writes into `dst` when their number is odd, so that the
    // last one does.
    let into_steps: usize = stc_leading + 1 + setup.cts_maps().len() + 1 + deferred;
    let (mut tmp, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout);
    let mut started: bool = false;
    let mut next_to_dst: bool = into_steps % 2 == 1;

    // Convert to the BFV domain. The switch clears the noise estimate of `a`, which still holds
    // once `a` records `t` again, its data unchanged.
    let a_noise = a.noise();
    BE::gbfv_switch_ptxt_mod_assign(module, a, moduli, GBFVBootstrappingModulus::P)?;

    // SlotToCoeff, but for the deferred stages.
    for map in &setup.stc_maps()[deferred..] {
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }

    // Inner product and trace: the result encrypts `p m + e` under `p^2`.
    step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_inner_product(
        module,
        setup.grid(),
        out,
        inp,
        sparse_k,
        &dense_to_sparse,
        &sparse_to_dense,
        &mut rest
    ));
    step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_scaled_trace_assign(
        module,
        Degree(setup.nb_slots() as u32),
        cur,
        keys,
        &mut rest
    ));

    // CoeffToSlot, with `beta^2` folded into its last stage.
    for map in setup.cts_maps() {
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }

    // Multiply by `beta^2` when there is no stage to fold it into, and convert to the GBFV domain.
    if setup.cts_maps().is_empty() {
        let multiplier = setup.cts_multiplier().expect("checked above");
        step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_mul_pt_assign(
            module, cur, multiplier, &mut rest
        ));
    }
    step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_switch_ptxt_mod_assign(
        module,
        cur,
        moduli,
        GBFVBootstrappingModulus::TSquare
    ));

    // Remove the noise via digit extraction.
    step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_polynomial_evaluate(
        module,
        out,
        inp,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        keys.tensor_key(),
        &mut rest
    ));

    // Remaining part of SlotToCoeff.
    step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_switch_ptxt_mod_assign(
        module,
        cur,
        moduli,
        GBFVBootstrappingModulus::P
    ));
    for map in &setup.stc_maps()[..deferred] {
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }
    debug_assert!(!next_to_dst && started, "the last step wrote into the destination");
    BE::gbfv_switch_ptxt_mod_assign(module, dst, moduli, GBFVBootstrappingModulus::T)?;

    // The ciphertext records `t` again, with its noise estimate.
    BE::gbfv_switch_ptxt_mod_assign(module, a, moduli, GBFVBootstrappingModulus::T)?;
    a.set_noise(a_noise);
    Ok(())
}

/// Magma's `FieldBootstrapping` on `a` into `dst`, through the selected backend. Every step is
/// checked first, so that none refuses after the first write; `a` records `p` during the run and
/// `t` again at its end, with the noise estimate it had.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_field_bootstrap_derived<BE, D, A, K>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut D,
    a: &mut A,
    sparse_k: TorusPrecision,
    keys: &K,
    keys_layout: &GBFVBootstrappingKeysLayout,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVBootstrappingImpl,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
    A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    const OP: &str = "gbfv_field_bootstrap";
    let tmp_bytes: usize = BE::gbfv_field_bootstrap_tmp_bytes(module, &*dst, &*a, setup, sparse_k, keys_layout);
    check_bootstrap(
        OP,
        module,
        setup,
        &*dst,
        &*a,
        sparse_k,
        keys,
        false,
        tmp_bytes,
        scratch.available(),
    )?;

    let moduli = setup.moduli();
    let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
    let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());
    let layout: GLWELayout = dst.glwe_layout();
    // The steps writing a new ciphertext, as in ring bootstrapping: SlotToCoeff, or the product
    // by its multiplier without any stage, the inner product, CoeffToSlot and the polynomial.
    let into_steps: usize = setup.stc_maps().len().max(1) + 1 + setup.cts_maps().len() + 1;
    let (mut tmp, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout);
    let mut started: bool = false;
    let mut next_to_dst: bool = into_steps % 2 == 1;

    // Convert to the BFV domain. The switch clears the noise estimate of `a`, which still holds
    // once `a` records `t` again, its data unchanged.
    let a_noise = a.noise();
    BE::gbfv_switch_ptxt_mod_assign(module, a, moduli, GBFVBootstrappingModulus::P)?;

    // SlotToCoeff, with the multiplier folded into its first stage.
    for map in setup.stc_maps() {
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }

    // Multiply by the multiplier when there is no stage to fold it into.
    if setup.stc_maps().is_empty() {
        let multiplier = setup.stc_multiplier().expect("checked above");
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_mul_pt_into(
            module, out, inp, multiplier, &mut rest
        ));
    }

    // Inner product and trace: the result encrypts `scale m + e` under `p`.
    step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_inner_product(
        module,
        setup.grid(),
        out,
        inp,
        sparse_k,
        &dense_to_sparse,
        &sparse_to_dense,
        &mut rest
    ));
    step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_scaled_trace_assign(
        module,
        Degree(setup.nb_slots() as u32),
        cur,
        keys,
        &mut rest
    ));

    // CoeffToSlot, with `beta` folded into its last stage.
    for map in setup.cts_maps() {
        step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }

    // Multiply by `beta` when there is no stage to fold it into, and convert to the GBFV domain.
    if setup.cts_maps().is_empty() {
        let multiplier = setup.cts_multiplier().expect("checked above");
        step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_mul_pt_assign(
            module, cur, multiplier, &mut rest
        ));
    }
    step_assign!(started, next_to_dst, dst, tmp, |cur| BE::gbfv_switch_ptxt_mod_assign(
        module,
        cur,
        moduli,
        GBFVBootstrappingModulus::T
    ));

    // Remove the noise and evaluate the lookup table.
    step_into!(started, next_to_dst, dst, tmp, a, |out, inp| BE::gbfv_polynomial_evaluate(
        module,
        out,
        inp,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        keys.tensor_key(),
        &mut rest
    ));
    debug_assert!(!next_to_dst && started, "the last step wrote into the destination");
    // The result records the setup's instance of `t`, the polynomial's being an equal copy.
    BE::gbfv_switch_ptxt_mod_assign(module, dst, moduli, GBFVBootstrappingModulus::T)?;

    // The ciphertext records `t` again, with its noise estimate.
    BE::gbfv_switch_ptxt_mod_assign(module, a, moduli, GBFVBootstrappingModulus::T)?;
    a.set_noise(a_noise);
    Ok(())
}
