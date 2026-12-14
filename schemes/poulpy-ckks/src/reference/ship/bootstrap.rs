//! Backend-generic SHIP half-bootstrap circuit (Algorithm 1).

use crate::{CKKSResult as Result, checked_mul_ct_log_budget, ckks_ensure, ckks_ensure_operand};
use poulpy_core::layouts::SetGLWEPlaintextInfos;
use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
use poulpy_core::{
    GLWEKeyswitch, GLWEZero,
    layouts::{Base2K, GLWEInfos, GLWELayout, GLWEToBackendRef, LWEInfos, Rank, TorusPrecision},
};
use poulpy_hal::layouts::{Backend, Module, PrepareHint, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSInfos, GLWEPlaintextMeta, Scale, SlotLayout, SlotsKind,
    api::{
        CKKSAddOps, CKKSConjugateOps, CKKSDotProductOps, CKKSImagOps, CKKSMulOps, CKKSRightOperandPreparedFactory,
        CKKSShipScalar, CKKSSubOps,
    },
    layouts::{
        CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSLeftOperandPrepared, CKKSRightOperandPrepared,
        ScratchArenaTakeCKKSCiphertext, ShipKeysPrepared, ShipPlan,
    },
    oep::CKKSEncodingImpl,
};

/// The layout of the bottom ciphertext the dense-to-sparse switch writes: one limb of the key radix.
pub(super) fn ship_bottom_layout(plan: &ShipPlan, base2k: usize) -> GLWELayout {
    GLWELayout {
        n: (plan.n() as u32).into(),
        base2k: base2k.into(),
        k: base2k.into(),
        rank: Rank(1),
    }
}

/// The layout of a `pi` encoding, which the scratch query sizes: the working scale on one limb more.
pub(super) fn ship_pi_layout(plan: &ShipPlan, base2k: usize) -> GLWELayout {
    GLWELayout {
        k: (plan.log_delta_work() + base2k).into(),
        rank: Rank(0),
        ..ship_bottom_layout(plan, base2k)
    }
}

/// The layout of a leaf, a product-tree node or a temporary of the final combination of the roots, at width `k`.
pub(super) fn ship_root_layout(plan: &ShipPlan, base2k: Base2K, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        n: (plan.n() as u32).into(),
        base2k,
        k,
        rank: Rank(1),
    }
}

/// Validates the runtime ciphertexts against the key bundle's parameters.
pub(super) fn validate_runtime<BE, Src>(
    op: &'static str,
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    keys: &ShipKeysPrepared<BE::OwnedBuf, BE>,
    complex: bool,
) -> Result<()>
where
    BE: Backend,
    Src: CKKSCtBounds,
{
    let params = keys.parameters();
    let plan = params.plan();
    let base2k = params.base2k();
    ckks_ensure_operand!(
        op,
        plan.n() <= module.n(),
        "{op}: plan degree {} exceeds the module degree {}",
        plan.n(),
        module.n()
    );
    ckks_ensure_operand!(
        op,
        !complex || params.complex(),
        "{op}: keys lack the omega_2 masks (generate with complex)"
    );
    ckks_ensure_operand!(
        op,
        input.n().as_usize() == plan.n() && input.rank().as_usize() == 1,
        "{op}: input degree {} / rank {} does not match the plan",
        input.n(),
        input.rank()
    );
    ckks_ensure_operand!(
        op,
        input.base2k().as_usize() == base2k && input.k().as_usize() == base2k,
        "{op}: input must span a single limb of base2k {base2k}, got base2k {} and width {}",
        input.base2k(),
        input.k()
    );
    ckks_ensure_operand!(
        op,
        output.n().as_usize() == plan.n() && output.rank().as_usize() == 1,
        "{op}: output degree {} / rank {} does not match the plan",
        output.n(),
        output.rank()
    );
    ckks_ensure_operand!(
        op,
        output.base2k().as_usize() == base2k,
        "{op}: output base2k {} does not match the key radix {base2k}",
        output.base2k()
    );
    ckks_ensure_operand!(
        op,
        output.max_k().as_usize() >= plan.raised_k(base2k),
        "{op}: output capacity {} is below the raised precision {}",
        output.max_k(),
        plan.raised_k(base2k)
    );
    // The masking leaves each leaf at the raised precision less the scale of its pi encodings, the working scale.
    let masked = TorusPrecision((plan.raised_k(base2k) - plan.log_delta_work()) as u32);
    for group in keys.index_keys().iter().flat_map(|ik| ik.mux_keys()) {
        super::mux::ensure_mux_group(op, masked, base2k.into(), group)?;
    }
    Ok(())
}

/// Shared core of both bootstrap entry points: encapsulation, masking, blind
/// rotations and product tree per coefficient half, returning the product-tree
/// roots in half order.
fn ship_bootstrap_roots<BE, F, Src>(
    op: &'static str,
    module: &Module<BE>,
    input: &Src,
    keys: &ShipKeysPrepared<BE::OwnedBuf, BE>,
    complex: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Vec<CKKSCiphertextOwned<BE>>>
where
    BE: super::ShipBackend + CKKSEncodingImpl<F>,
    F: CKKSShipScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    let params = keys.parameters();
    let plan = *params.plan();
    let base2k = params.base2k();
    let b2k_t: poulpy_core::layouts::Base2K = base2k.into();
    let kk = plan.raised_k(base2k);
    let ld = plan.log_delta_work();
    let theta = plan.theta();
    let halves = if complex { 2 } else { 1 };

    // Encapsulation: switch the bottom ciphertext from the dense to the
    // sparse secret at the bottom modulus.
    let enc = scratch.scope(|scratch_local| -> Result<_> {
        let (mut a_sparse, mut scratch_local) =
            scratch_local.take_ckks_ciphertext_scratch(&ship_bottom_layout(&plan, base2k), GLWEPlaintextMeta::default());
        module.glwe_keyswitch(
            &mut a_sparse,
            input,
            &keys.dense_to_sparse().to_backend_ref(),
            &mut scratch_local.borrow(),
        );
        a_sparse.set_meta_checked(input.meta())?;
        BE::ckks_ship_coeff_encodings::<F, _>(module, b2k_t, complex, &a_sparse, &plan, &mut scratch_local)
    })?;
    ckks_ensure!(
        enc.pi.len() == plan.sparse_hamming_weight() && (!complex || enc.pt0_2.is_some()),
        "{op}: malformed coefficient encodings"
    );
    let pi_layout = ship_pi_layout(&plan, base2k);
    ckks_ensure!(
        enc.pi
            .iter()
            .flatten()
            .all(|pt| pt.n() == pi_layout.n && pt.base2k() == pi_layout.base2k && pt.size() == pi_layout.size()),
        "{op}: pi encodings off the layout of the scratch query"
    );

    // The plan's Hamming weight sets the leaf count, so the leaves and their product tree stay on the heap.
    // Leaf 0 per half: trivial encryption of pt0 / pt0_2.
    let mut leaves: Vec<Vec<CKKSCiphertextOwned<BE>>> = Vec::with_capacity(halves);
    for half in 0..halves {
        let pt0 = if half == 0 {
            &enc.pt0
        } else {
            enc.pt0_2.as_ref().expect("complex encodings carry pt0_2")
        };
        let mut leaf0 = module.ckks_ciphertext_alloc_from_glwe_infos(&ship_root_layout(&plan, b2k_t, TorusPrecision(kk as u32)));
        module.glwe_zero(&mut leaf0);
        leaf0.set_meta_checked(GLWEPlaintextMeta {
            scale: Scale::Log(ld),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        })?;
        module.ckks_add_assign(&mut leaf0, pt0, scratch)?;
        let mut half_leaves = Vec::with_capacity(plan.sparse_hamming_weight() + 1);
        half_leaves.push(leaf0);
        leaves.push(half_leaves);
    }

    // Leaves 1..=h: theta-column masking then hoisted base-B mux blind
    // rotation over the remaining digits; the pi plaintexts and mux keys are
    // shared between the halves, the mask sets differ. The mux rotation
    // amounts recur across slots, so their automorphism plans are built once.
    let plans = super::ship_mux_plans(
        module,
        plan.n(),
        keys.index_keys()
            .iter()
            .flat_map(|ik| ik.mux_keys().iter().map(Vec::as_slice)),
    );
    let galois = vec![1; 4 * theta];
    // Each slot refills the same prepared `pi` operands, used once per half.
    let hint = if complex { PrepareHint::Reuse } else { PrepareHint::OneShot };
    let mut pi_prepared: Vec<CKKSRightOperandPrepared<BE>> = enc
        .pi
        .first()
        .map(|pi| {
            pi.iter()
                .map(|pt| module.ckks_right_operand_prepared_alloc_from_infos(pt, hint))
                .collect()
        })
        .unwrap_or_default();
    for (slot, ik) in keys.index_keys().iter().enumerate() {
        let pi = &enc.pi[slot];
        ckks_ensure!(pi.len() == 4 * theta, "{op}: malformed pi encodings at slot {slot}");
        for (res, pt) in pi_prepared.iter_mut().zip(pi) {
            module.ckks_right_operand_prepare(res, pt, scratch)?;
        }
        let pi: Vec<&CKKSRightOperandPrepared<BE>> = pi_prepared.iter().collect();
        for (half, half_leaves) in leaves.iter_mut().enumerate() {
            let masks: Vec<&CKKSLeftOperandPrepared<BE>> = if half == 0 { ik.masks() } else { ik.masks2() }.iter().collect();
            let mut acc =
                module.ckks_ciphertext_alloc_from_glwe_infos(&ship_root_layout(&plan, b2k_t, TorusPrecision(kk as u32)));
            module.ckks_dot_product_prepared_pt(&mut acc, &masks, &pi, &galois, scratch)?;
            for group in ik.mux_keys() {
                BE::ckks_ship_mux_rotate(module, &mut acc, group, &plans, scratch)?;
            }
            half_leaves.push(acc);
        }
    }

    // Binary product tree per half; odd leftovers carry to the next level.
    let mut roots = Vec::with_capacity(halves);
    for half_leaves in leaves {
        let mut level = half_leaves;
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut iter = level.into_iter();
            while let Some(x) = iter.next() {
                match iter.next() {
                    Some(y) => {
                        let k_dst = checked_mul_ct_log_budget(op, x.log_budget(), y.log_budget(), x.log_delta(), y.log_delta())?
                            + x.log_delta().min(y.log_delta());
                        let mut dst = module.ckks_ciphertext_alloc_from_glwe_infos(&ship_root_layout(
                            &plan,
                            b2k_t,
                            TorusPrecision(k_dst as u32),
                        ));
                        module.ckks_mul_into(&mut dst, &x, &y, keys.tensor_key(), scratch)?;
                        next.push(dst);
                    }
                    None => next.push(x),
                }
            }
            level = next;
        }
        roots.push(level.pop().expect("product tree is never empty"));
    }
    Ok(roots)
}

/// Real-case SHIP bootstrap: `output = root + Conj(root)`.
pub(super) fn ckks_ship_bootstrap_into<BE, F, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    keys: &ShipKeysPrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::ShipBackend + CKKSEncodingImpl<F>,
    F: CKKSShipScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    const OP: &str = "ckks_ship_bootstrap_into";
    validate_runtime(OP, module, output, input, keys, false)?;
    let bytes = super::preflight::ckks_ship_bootstrap_tmp_bytes::<BE, F, _>(module, &*output, input, keys)?;
    ckks_ensure!(scratch.available() >= bytes, "{OP}: scratch below its query");
    let base2k: poulpy_core::layouts::Base2K = keys.parameters().base2k().into();
    let mut roots = ship_bootstrap_roots::<BE, F, _>(OP, module, input, keys, false, scratch)?;

    let root = roots.pop().expect("real bootstrap has one root");
    let (mut conj, mut scratch_rest) = scratch.borrow().take_ckks_ciphertext_scratch(
        &ship_root_layout(keys.parameters().plan(), base2k, root.k()),
        GLWEPlaintextMeta::default(),
    );
    module.ckks_conjugate_into(&mut conj, &root, keys.conjugation_key(), &mut scratch_rest.borrow())?;
    module.ckks_add_into(output, &root, &conj, &mut scratch_rest)?;
    // `root + conj(root) = 2·Re(root)`.
    output.set_slots(SlotsKind::Real);
    Ok(())
}

/// Complex-case SHIP bootstrap:
/// `output = (v1 + i*v2) + Conj(v1 - i*v2)` over the two per-half roots.
pub(super) fn ckks_ship_bootstrap_complex_into<BE, F, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    keys: &ShipKeysPrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::ShipBackend + CKKSEncodingImpl<F>,
    F: CKKSShipScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    const OP: &str = "ckks_ship_bootstrap_complex_into";
    validate_runtime(OP, module, output, input, keys, true)?;
    let bytes = super::preflight::ckks_ship_bootstrap_tmp_bytes::<BE, F, _>(module, &*output, input, keys)?;
    ckks_ensure!(scratch.available() >= bytes, "{OP}: scratch below its query");
    let base2k: poulpy_core::layouts::Base2K = keys.parameters().base2k().into();
    let mut roots = ship_bootstrap_roots::<BE, F, _>(OP, module, input, keys, true, scratch)?;

    let v2 = roots.pop().expect("complex bootstrap has two roots");
    let v1 = roots.pop().expect("complex bootstrap has two roots");
    let k_eff = v1.k();
    let (mut iv2, scratch_rest) = scratch.borrow().take_ckks_ciphertext_scratch(
        &ship_root_layout(keys.parameters().plan(), base2k, v2.k()),
        GLWEPlaintextMeta::default(),
    );
    let (mut w_plus, scratch_rest) = scratch_rest.take_ckks_ciphertext_scratch(
        &ship_root_layout(keys.parameters().plan(), base2k, k_eff),
        GLWEPlaintextMeta::default(),
    );
    let (mut w_minus, mut scratch_rest) = scratch_rest.take_ckks_ciphertext_scratch(
        &ship_root_layout(keys.parameters().plan(), base2k, k_eff),
        GLWEPlaintextMeta::default(),
    );
    module.ckks_mul_i_into(&mut iv2, &v2, &mut scratch_rest.borrow())?;
    module.ckks_add_into(&mut w_plus, &v1, &iv2, &mut scratch_rest.borrow())?;
    module.ckks_sub_into(&mut w_minus, &v1, &iv2, &mut scratch_rest.borrow())?;
    let (mut conj, mut scratch_rest) = scratch_rest.take_ckks_ciphertext_scratch(
        &ship_root_layout(keys.parameters().plan(), base2k, w_minus.k()),
        GLWEPlaintextMeta::default(),
    );
    module.ckks_conjugate_into(&mut conj, &w_minus, keys.conjugation_key(), &mut scratch_rest.borrow())?;
    module.ckks_add_into(output, &w_plus, &conj, &mut scratch_rest)?;
    Ok(())
}
