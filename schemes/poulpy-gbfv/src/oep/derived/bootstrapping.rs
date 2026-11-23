//! GBFV bootstrapping, composed of the GBFV operations: Magma's `RingBootstrapping` and
//! `FieldBootstrapping`, step by step.

use anyhow::{Result, ensure};
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        Degree, GGLWEPreparedToBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, SetK,
        TorusPrecision,
    },
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVCiphertextPreparedFactory,
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingLevels, GBFVBootstrappingModulus,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned,
        GBFVCiphertextViewMut, GBFVInfos, GBFVPlaintextModulusPreparedInfos, ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        validation::{check_automorphism_key, check_keyswitch_key, check_scratch, check_tensor_key},
    },
    oep::{
        GBFVBootstrappingImpl,
        derived::polynomial::{gbfv_polynomial_evaluate_in, gbfv_polynomial_evaluate_in_arena_tmp_bytes},
    },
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

/// Scratch of both bootstrapping variants: two ciphertexts carved at the setup's layout beside
/// the largest query of their steps, the automorphism keys at each layout of `keys_layout`, and
/// the modulus switches of the setup's precision schedule.
/// The destination, at most the setup's layout, sizes nothing of its own.
pub(crate) fn gbfv_bootstrap_tmp_bytes_derived<BE, R, A>(
    module: &Module<BE>,
    _res_infos: &R,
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
    // Two ciphertexts carved at the setup's layout, the largest, beside the largest step at that
    // layout and the switches of the schedule: of the input down to the leading precision, and
    // before the polynomial.
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: GLWELayout = *setup.layout();
    let leading: GLWELayout = GLWELayout {
        k: levels.leading_k,
        ..layout
    };
    2 * BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout))
        + steps_tmp_bytes(module, &layout, &layout, setup, sparse_k, keys_layout)
            .max(BE::gbfv_mod_switch_tmp_bytes(module, &leading, a_infos))
            .max(BE::gbfv_mod_switch_tmp_bytes(module, &layout, &layout))
}

/// The largest query of the steps of a bootstrapping writing ciphertexts of the layout of
/// `layout` from one of the layout of `a_infos`.
fn steps_tmp_bytes<BE, A>(
    module: &Module<BE>,
    layout: &GLWELayout,
    a_infos: &A,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    sparse_k: TorusPrecision,
    keys_layout: &GBFVBootstrappingKeysLayout,
) -> usize
where
    BE: GBFVBootstrappingImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE> + GLWEShift<BE>,
    A: GLWEInfos,
{
    let layout: GLWELayout = *layout;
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
    // The polynomial keeps its powers in the arena (`gbfv_polynomial_evaluate_in`).
    steps = steps.max(gbfv_polynomial_evaluate_in_arena_tmp_bytes(
        module,
        &layout,
        &layout,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        &keys_layout.tensor_key,
    ));
    if let Some(multiplier) = setup.stc_multiplier() {
        steps = steps.max(BE::gbfv_mul_pt_tmp_bytes(module, &layout, a_infos, multiplier));
    }
    if let Some(multiplier) = setup.cts_multiplier() {
        steps = steps.max(BE::gbfv_mul_pt_tmp_bytes(module, &layout, &layout, multiplier));
    }
    steps
}

/// Refuses, before any write, the operands of a bootstrapping of the variant `ring`: a setup of
/// the other variant, a ciphertext not recording the setup's `t`, a destination of another
/// layout than the setup's or a higher precision, mismatched shapes, a zero `sparse_k`, a key
/// that does not cover its step, a constant left unfolded without its multiplier, and an arena
/// below `tmp_bytes`.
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
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: &GLWELayout = setup.layout();
    // The destination has the degree, base2k and rank of the setup's layout and any precision up
    // to its own, at which the last step writes.
    ensure!(
        dst.n() == layout.n && dst.base2k() == layout.base2k && dst.rank() == layout.rank && dst.k() <= layout.k,
        "{op}: the setup is prepared for another layout than the destination"
    );
    ensure!(
        a.n() == dst.n() && a.base2k() == dst.base2k() && a.rank() == dst.rank() && dst.n().as_usize() <= module.n(),
        "{op}: the ciphertext and the destination differ in degree, base2k or rank, or exceed the module degree"
    );
    ensure!(sparse_k.as_usize() > 0, "{op}: the sparse precision must be positive");
    // The keys of every step: the automorphisms of the stages and of the trace, the tensor key of
    // the polynomial evaluation and the encapsulation keys of the inner product. No step reads
    // the input but its switch down to the leading precision, and none writes above the setup's
    // precision.
    let stages_k: TorusPrecision = layout.k;
    for &galois in setup.galois_elements() {
        check_automorphism_key(op, dst, keys, galois, stages_k)?;
    }
    let poly_k: TorusPrecision = GBFVPlaintextModulusPreparedInfos::k(setup.polynomial_ptxt_mod());
    let tensor_k: TorusPrecision = TorusPrecision(poly_k.as_u32() + setup.polynomial_ptxt_mod().t_k().as_u32());
    check_tensor_key(op, dst, keys, tensor_k)?;
    let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
    let inner_input_k: TorusPrecision = levels.leading_k;
    let inner_k: TorusPrecision = layout.k;
    check_keyswitch_key(
        op,
        &sparse_layout(dst, sparse_k),
        dense_to_sparse,
        inner_input_k.min(sparse_k),
    )?;
    check_keyswitch_key(
        op,
        &GLWELayout {
            k: inner_k,
            ..dst.glwe_layout()
        },
        sparse_to_dense,
        inner_k,
    )?;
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

/// Magma's `RingBootstrapping` on `a` into `dst`, through the selected backend, on the setup's
/// precision schedule ([`gbfv_bootstrap_steps`]). Every step is checked first, so that none
/// refuses after the first write; `a` is only read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_ring_bootstrap_derived<BE, D, A, K>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut D,
    a: &A,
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
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    const OP: &str = "gbfv_ring_bootstrap";
    let tmp_bytes: usize = BE::gbfv_ring_bootstrap_tmp_bytes(module, &*dst, a, setup, sparse_k, keys_layout);
    check_bootstrap(
        OP,
        module,
        setup,
        &*dst,
        a,
        sparse_k,
        keys,
        true,
        tmp_bytes,
        scratch.available(),
    )?;
    gbfv_bootstrap_steps(module, setup, dst, a, sparse_k, keys, true, scratch)
}

/// Magma's `FieldBootstrapping` on `a` into `dst`, through the selected backend, on the setup's
/// precision schedule ([`gbfv_bootstrap_steps`]). Every step is checked first, so that none
/// refuses after the first write; `a` is only read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_field_bootstrap_derived<BE, D, A, K>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut D,
    a: &A,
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
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    const OP: &str = "gbfv_field_bootstrap";
    let tmp_bytes: usize = BE::gbfv_field_bootstrap_tmp_bytes(module, &*dst, a, setup, sparse_k, keys_layout);
    check_bootstrap(
        OP,
        module,
        setup,
        &*dst,
        a,
        sparse_k,
        keys,
        false,
        tmp_bytes,
        scratch.available(),
    )?;
    gbfv_bootstrap_steps(module, setup, dst, a, sparse_k, keys, false, scratch)
}

/// Bootstrapping on the setup's precision schedule `levels`, Magma's `RingBootstrapping`
/// (`ring`) or `FieldBootstrapping` with each step at its precision (every one at the setup's
/// precision without a schedule of the caller's): a copy of `a` switched down to
/// `levels.leading_k` with [`GBFVModSwitchImpl::gbfv_mod_switch_into`](crate::oep::GBFVModSwitchImpl),
/// which is switched to `p` (`a` is neither written nor relabeled), the SlotToCoeff stages before
/// the inner product at that precision, the inner product and the trace at the setup's
/// precision, each CoeffToSlot stage at its precision, the polynomial at `levels.poly_k` (its
/// input switched to it if needed) and each deferred SlotToCoeff stage at its precision. The
/// steps alternate between two ciphertexts carved at the setup's layout and narrowed in place;
/// the last one writes `dst`. The operands are checked by the caller.
#[allow(clippy::too_many_arguments)]
fn gbfv_bootstrap_steps<BE, D, A, K>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut D,
    a: &A,
    sparse_k: TorusPrecision,
    keys: &K,
    ring: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVBootstrappingImpl,
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    K: GBFVBootstrappingKeys<BE>,
{
    let moduli = setup.moduli();
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: GLWELayout = *setup.layout();
    let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
    let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());
    let (buf_a, rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout);
    let (mut buf_b, mut rest) = rest.take_gbfv_ciphertext_scratch(&layout);
    let mut buf_a = buf_a;
    // Where the current ciphertext is: the second buffer, and the destination once the last step
    // wrote it.
    let mut in_b: bool = false;
    let mut in_dst: bool = false;

    // A step from the current ciphertext into the other buffer at the precision `k`, or into
    // `dst` for the last one.
    macro_rules! step {
        ($k:expr, $last:expr, |$out:ident, $inp:ident| $body:expr) => {{
            if $last {
                if in_b {
                    let ($out, $inp) = (&mut *dst, &buf_b);
                    $body?;
                } else {
                    let ($out, $inp) = (&mut *dst, &buf_a);
                    $body?;
                }
                in_dst = true;
            } else if in_b {
                buf_a.set_k($k);
                let ($out, $inp) = (&mut buf_a, &buf_b);
                $body?;
                in_b = false;
            } else {
                buf_b.set_k($k);
                let ($out, $inp) = (&mut buf_b, &buf_a);
                $body?;
                in_b = true;
            }
        }};
    }
    // A step on the current ciphertext in place.
    macro_rules! assign {
        (|$cur:ident| $body:expr) => {{
            if in_dst {
                let $cur = &mut *dst;
                $body?;
            } else if in_b {
                let $cur = &mut buf_b;
                $body?;
            } else {
                let $cur = &mut buf_a;
                $body?;
            }
        }};
    }

    // Switch down to the leading precision, then to the BFV domain.
    buf_a.set_k(levels.leading_k);
    BE::gbfv_mod_switch_into(module, &mut buf_a, a, &mut rest)?;
    assign!(|cur| BE::gbfv_switch_ptxt_mod_assign(module, cur, moduli, GBFVBootstrappingModulus::P));

    // SlotToCoeff before the inner product, or the field multiplier without any stage.
    let deferred: usize = setup.stc_deferred();
    for map in &setup.stc_maps()[deferred..] {
        step!(levels.leading_k, false, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }
    if !ring && setup.stc_maps().is_empty() {
        let multiplier = setup.stc_multiplier().expect("checked by the caller");
        assign!(|cur| BE::gbfv_mul_pt_assign(module, cur, multiplier, &mut rest));
    }

    // Inner product and trace, at the setup's precision.
    step!(layout.k, false, |out, inp| BE::gbfv_inner_product(
        module,
        setup.grid(),
        out,
        inp,
        sparse_k,
        &dense_to_sparse,
        &sparse_to_dense,
        &mut rest
    ));
    assign!(|cur| BE::gbfv_scaled_trace_assign(module, Degree(setup.nb_slots() as u32), cur, keys, &mut rest));

    // CoeffToSlot, or the folded constant without any stage, and the switch to the GBFV domain.
    for (map, &k) in setup.cts_maps().iter().zip(&levels.cts_k) {
        step!(k, false, |out, inp| BE::gbfv_linear_map_apply_into(
            module, out, inp, map, keys, &mut rest
        ));
    }
    if setup.cts_maps().is_empty() {
        let multiplier = setup.cts_multiplier().expect("checked by the caller");
        assign!(|cur| BE::gbfv_mul_pt_assign(module, cur, multiplier, &mut rest));
    }
    let modulus: GBFVBootstrappingModulus = if ring {
        GBFVBootstrappingModulus::TSquare
    } else {
        GBFVBootstrappingModulus::T
    };
    assign!(|cur| BE::gbfv_switch_ptxt_mod_assign(module, cur, moduli, modulus));

    // The polynomial, at the precision it is prepared for.
    let current_k: TorusPrecision = if in_b { buf_b.k() } else { buf_a.k() };
    if current_k != levels.poly_k {
        step!(levels.poly_k, false, |out, inp| BE::gbfv_mod_switch_into(
            module, out, inp, &mut rest
        ));
    }
    // The powers live through this one evaluation, so they are carved from the arena, as the
    // CKKS EvalMod keeps them.
    step!(levels.poly_k, deferred == 0, |out, inp| gbfv_polynomial_evaluate_in::<
        BE,
        GBFVCiphertextViewMut<'_, BE>,
        _,
        _,
        _,
    >(
        module,
        out,
        inp,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        keys.tensor_key(),
        rest.borrow()
    )
    .map(|_| ()));

    // The deferred SlotToCoeff stages of ring bootstrapping.
    if deferred > 0 {
        assign!(|cur| BE::gbfv_switch_ptxt_mod_assign(module, cur, moduli, GBFVBootstrappingModulus::P));
        for (index, (map, &k)) in setup.stc_maps()[..deferred].iter().zip(&levels.deferred_k).enumerate() {
            step!(k, index + 1 == deferred, |out, inp| BE::gbfv_linear_map_apply_into(
                module, out, inp, map, keys, &mut rest
            ));
        }
    }
    debug_assert!(in_dst, "the last step wrote the destination");
    BE::gbfv_switch_ptxt_mod_assign(module, dst, moduli, GBFVBootstrappingModulus::T)
}
