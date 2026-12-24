#![allow(clippy::too_many_arguments)]
//! Canonical circuit bootstrap algorithms over the public core and scheme operations.
//! Plan preparation constructs its LUT on the host, then uploads it through the LUT factory.
use crate::{
    blind_rotation::{
        BlindRotationAlgo, BlindRotationExecute, BlindRotationKeyEncryptSk, BlindRotationKeyPreparedFactory, LookUpTableLayout,
        LookUpTableRotationDirection, LookupTable, LookupTableFactory, lookup_table_scale,
    },
    check_mask_precision,
    circuit_bootstrapping::{
        CircuitBootstrappingKey, CircuitBootstrappingKeyInfos, CircuitBootstrappingKeyPrepared, CircuitBootstrappingPlan,
        CircuitBootstrappingPlanLayout,
        circuit::{CircuitBootstrappingExecutionConfig, CircuitBootstrappingOutput},
        circuit_bootstrapping_log_gap_in, circuit_bootstrapping_lut_shape,
    },
};
use itertools::Itertools;
use poulpy_core::{
    GGSWExpandRows, GLWEAutomorphismKeyEncryptSk, GLWEBytesOf, GLWECopy, GLWEPack, GLWERotate, GLWETensorKeyEncryptSk, GLWETrace,
    GetDistribution, ScratchArenaTakeGLWE, ScratchArenaTakeGLWESecretPrepared,
    api::{GGLWEToGGSWKeyPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    layouts::GLWEAlloc,
    layouts::{
        GGLWEInfos, GGLWELayout, GGSWAtViewMut, GGSWAtViewRef, GGSWInfos, GGSWToBackendMut, GLWEInfos, GLWELayout,
        GLWESecretToBackendRef, GLWEToBackendMut, GLWEToBackendRef, GLWEViewMut, GetAutomorphismKey, LWEInfos,
        LWESecretToBackendRef, LWEToBackendRef, ModuleCoreAlloc, prepared::GGLWEToGGSWKeyPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::{ModuleLogN, ModuleN},
    layouts::{Backend, Data, Module, ScratchArena, ZnxWord},
    source::Source,
};
use std::collections::HashMap;

pub fn circuit_bootstrapping_execute_to_exponent_tmp_bytes_reference<R, A, M, BRA, BE>(
    module: &M,
    log_gap_out: usize,
    log_domain: usize,
    block_size: usize,
    extension_factor: usize,
    res_infos: &R,
    cbt_infos: &A,
) -> usize
where
    R: GGSWInfos,
    A: CircuitBootstrappingKeyInfos,
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    circuit_bootstrapping_prepared_tmp_bytes(
        module,
        res_infos,
        CircuitBootstrappingExecutionConfig {
            output: CircuitBootstrappingOutput::Exponent { log_gap_out },
            log_domain,
            log_gap_in: Some(circuit_bootstrapping_log_gap_in(res_infos, log_domain, extension_factor)),
            extension_factor,
        },
        block_size,
        cbt_infos,
    )
}
pub fn circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference<A, M, BRA, BE>(module: &M, infos: &A) -> usize
where
    A: CircuitBootstrappingKeyInfos,
    BRA: BlindRotationAlgo,
    BE: Backend,
    M: GLWETensorKeyEncryptSk<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + ModuleN,
{
    module
        .glwe_automorphism_key_encrypt_sk_tmp_bytes(&infos.atk_infos())
        .max(
            module
                .glwe_secret_prepared_bytes_of(infos.brk_infos().rank())
                .next_multiple_of(BE::SCRATCH_ALIGN)
                + module.blind_rotation_key_encrypt_sk_tmp_bytes(&infos.brk_infos()),
        )
        .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&infos.tsk_infos()))
}
/// Refuses, before the first key's encryption writes the scratch, what any of the three key encryptions of
/// [`circuit_bootstrapping_key_encrypt_sk_reference`] would refuse later.
pub(crate) fn circuit_bootstrapping_key_encrypt_sk_checks(
    n: usize,
    res: &CircuitBootstrappingKey<impl Data, impl BlindRotationAlgo, impl ZnxWord>,
    sk_lwe: &(impl GetDistribution + LWEInfos),
    sk_glwe: &(impl GLWEInfos + GetDistribution),
) {
    super::blind_rotation::check_key_encryption(n, res.brk.keys(), sk_lwe, sk_glwe);
    let atk = res.atk_infos();
    let tsk = res.tsk_infos();
    assert!(
        sk_glwe.n() == atk.n(),
        "the GLWE secret degree differs from the automorphism key's"
    );
    assert!(sk_glwe.n() == tsk.n(), "the GLWE secret degree differs from the tensor key's");
    assert!(
        sk_glwe.rank() == atk.rank(),
        "the GLWE secret rank differs from the automorphism key's"
    );
    assert!(
        sk_glwe.rank() == tsk.rank(),
        "the GLWE secret rank differs from the tensor key's"
    );
    // The scratch query uses one layout per component, including a one-limb blind-rotation digit.
    assert!(
        res.brk.ggsw_layout() == res.brk_infos().ggsw_layout(),
        "blind rotation key digit width differs from its radix"
    );
    assert!(
        res.atk
            .iter()
            .all(|(p, key)| p & 1 == 1 && key.gglwe_layout() == atk.gglwe_layout()),
        "invalid automorphism key element or layout"
    );
    check_mask_precision(&atk);
    check_mask_precision(&tsk);
}
pub fn circuit_bootstrapping_key_encrypt_sk_reference<S0, S1, M, BRA, BE>(
    module: &M,
    res: &mut CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
    sk_lwe: &S0,
    sk_glwe: &S1,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
    S1: GLWESecretToBackendRef<BE> + GLWEInfos + GetDistribution,
    BRA: BlindRotationAlgo,
    BE: Backend,
    M: GLWETensorKeyEncryptSk<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + ModuleN,
{
    circuit_bootstrapping_key_encrypt_sk_checks(module.n(), res, sk_lwe, sk_glwe);
    let bytes = circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference::<_, M, BRA, BE>(module, &*res);
    assert!(
        scratch.available() >= bytes,
        "circuit_bootstrapping_key_encrypt_sk: insufficient scratch"
    );
    scratch.with_wipe(bytes, |scratch| {
        let gal_els: Vec<i64> = res.atk.keys().sorted().copied().collect();
        for p in gal_els {
            let atk = res.atk.get_mut(&p).unwrap();
            module.glwe_automorphism_key_encrypt_sk(atk, p, sk_glwe, source_xe, source_xa, scratch);
        }

        {
            let (mut sk_glwe_prepared, mut op_scratch) = scratch
                .borrow()
                .take_glwe_secret_prepared_scratch(sk_glwe.n(), sk_glwe.rank());
            module.glwe_secret_prepare(&mut sk_glwe_prepared, sk_glwe);

            module.blind_rotation_key_encrypt_sk(&mut res.brk, sk_lwe, &sk_glwe_prepared, source_xe, source_xa, &mut op_scratch);
        }
        module.glwe_tensor_key_encrypt_sk(&mut res.tsk, sk_glwe, source_xe, source_xa, scratch);
    });
}
pub fn circuit_bootstrapping_key_prepare_tmp_bytes_reference<A, M, BRA, BE>(module: &M, infos: &A) -> usize
where
    A: CircuitBootstrappingKeyInfos,
    BRA: BlindRotationAlgo,
    BE: Backend,
    M: BlindRotationKeyPreparedFactory<BRA, BE> + GGLWEToGGSWKeyPreparedFactory<BE> + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    module
        .blind_rotation_key_prepare_tmp_bytes(&infos.brk_infos())
        .max(module.gglwe_to_ggsw_key_prepare_tmp_bytes(&infos.tsk_infos()))
        .max(module.glwe_automorphism_key_prepare_tmp_bytes(&infos.atk_infos()))
}
pub fn circuit_bootstrapping_key_prepare_reference<M, BRA, BE>(
    module: &M,
    res: &mut CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    other: &CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BRA: BlindRotationAlgo,
    BE: Backend,
    M: BlindRotationKeyPreparedFactory<BRA, BE> + GGLWEToGGSWKeyPreparedFactory<BE> + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    assert_eq!(res.brk_infos(), other.brk_infos(), "circuit-bootstrap BRK layout mismatch");
    assert_eq!(res.atk_infos(), other.atk_infos(), "circuit-bootstrap ATK layout mismatch");
    assert_eq!(res.tsk_infos(), other.tsk_infos(), "circuit-bootstrap TSK layout mismatch");
    assert_eq!(
        res.atk.len(),
        other.atk.len(),
        "circuit-bootstrap automorphism key count mismatch"
    );
    let atk = other.atk_infos().gglwe_layout();
    assert!(
        atk.n == other.brk.n() && other.tsk.n() == other.brk.n(),
        "circuit-bootstrap key degrees differ"
    );
    assert!(
        res.atk
            .iter()
            .all(|(p, key)| key.gglwe_layout() == atk && other.atk.get(p).is_some_and(|src| src.gglwe_layout() == atk)),
        "circuit-bootstrap automorphism keys mismatch"
    );
    assert!(
        scratch.available() >= circuit_bootstrapping_key_prepare_tmp_bytes_reference::<_, M, BRA, BE>(module, other),
        "circuit_bootstrapping_key_prepare: insufficient scratch"
    );
    res.brk.prepare(module, &other.brk, scratch);
    module.gglwe_to_ggsw_key_prepare(&mut res.tsk, &other.tsk, scratch);

    let gal_els: Vec<i64> = res.atk.keys().sorted().copied().collect();
    for k in gal_els {
        module.glwe_automorphism_key_prepare(
            res.atk.get_mut(&k).unwrap(),
            other
                .atk
                .get(&k)
                .unwrap_or_else(|| panic!("Galois element {k} is present in the prepared key but missing from the source key")),
            scratch,
        );
    }
}
fn circuit_bootstrapping_prepared_tmp_bytes<M, R, A, BRA, BE>(
    module: &M,
    res_infos: &R,
    config: CircuitBootstrappingExecutionConfig,
    block_size: usize,
    cbt_infos: &A,
) -> usize
where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    R: GGSWInfos,
    A: CircuitBootstrappingKeyInfos,
    M: GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    let brk_infos = cbt_infos.brk_infos();
    let atk_infos = cbt_infos.atk_infos();
    let tsk_infos = cbt_infos.tsk_infos();
    let glwe_brk_layout = GLWELayout {
        n: brk_infos.n_glwe,
        base2k: brk_infos.base2k,
        k: brk_infos.k(),
        rank: brk_infos.rank,
    };
    let atk_key_infos: GGLWELayout = GGLWELayout {
        n: atk_infos.n,
        base2k: atk_infos.base2k,
        dnum: atk_infos.dnum,
        k_aux: atk_infos.k_aux,
        k_digit: atk_infos.k_digit,
        k_offset: poulpy_core::layouts::TorusPrecision(0),
        rank_in: atk_infos.rank,
        rank_out: atk_infos.rank,
        stride: 1,
    };
    let glwe_atk_layout = GLWELayout {
        n: glwe_brk_layout.n,
        base2k: atk_infos.base2k,
        k: glwe_brk_layout.k.min(atk_key_infos.max_input_k()),
        rank: glwe_brk_layout.rank,
    };
    let res_glwe_layout = res_infos.glwe_layout();

    let aligned = |bytes: usize| bytes.next_multiple_of(BE::SCRATCH_ALIGN);
    let atk_bytes = aligned(module.glwe_bytes_of_from_infos(&glwe_atk_layout));
    let brk_bytes = aligned(module.glwe_bytes_of_from_infos(&glwe_brk_layout));
    let blind_rotation =
        module.blind_rotation_execute_tmp_bytes(block_size, config.extension_factor, &glwe_brk_layout, &brk_infos);
    let convert = module.glwe_copy_tmp_bytes(&glwe_atk_layout, &glwe_brk_layout);
    let blind_phase = brk_bytes + blind_rotation.max(convert);

    let trace_atk = module.glwe_trace_tmp_bytes(&glwe_atk_layout, &glwe_atk_layout, &atk_key_infos);
    let copy_res = module.glwe_copy_tmp_bytes(&res_glwe_layout, &glwe_atk_layout);
    let copy_atk = module.glwe_copy_tmp_bytes(&glwe_atk_layout, &glwe_atk_layout);
    let rotate = module.glwe_rotate_tmp_bytes();
    let row_phase = match config.output {
        CircuitBootstrappingOutput::Constant => {
            aligned(module.glwe_bytes_of_from_infos(&glwe_atk_layout)) + trace_atk.max(copy_res)
        }
        CircuitBootstrappingOutput::Exponent { log_gap_out } => {
            if config.log_gap_in.expect("prepared exponent execution requires its input gap") == log_gap_out {
                aligned(module.glwe_bytes_of_from_infos(&glwe_atk_layout)) + trace_atk.max(copy_res)
            } else {
                let steps = 1usize
                    .checked_shl(config.log_domain as u32)
                    .expect("circuit-bootstrap domain overflows usize");
                let owned = (steps + 2) * aligned(module.glwe_bytes_of_from_infos(&glwe_atk_layout));
                owned
                    + trace_atk
                        .max(rotate)
                        .max(module.glwe_pack_tmp_bytes(&glwe_atk_layout, &glwe_atk_layout, &atk_key_infos))
                        .max(copy_atk)
                        .max(copy_res)
            }
        }
    };
    let online = atk_bytes + blind_phase.max(row_phase).max(rotate);
    online.max(module.ggsw_expand_rows_assign_tmp_bytes(res_infos, &tsk_infos))
}

fn prepare_circuit_bootstrapping_plan<R, M, BRA, BE>(
    module: &M,
    res_infos: &R,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    log_domain: usize,
    extension_factor: usize,
    output: CircuitBootstrappingOutput,
) -> CircuitBootstrappingPlan<BE::OwnedBuf>
where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    R: GGSWInfos,
    M: GLWEAlloc + ModuleN + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + LookupTableFactory<BE::OwnedBuf, i64>,
{
    let shape = circuit_bootstrapping_lut_shape(res_infos, log_domain, extension_factor);
    assert_eq!(res_infos.n(), key.brk.n());
    assert_eq!(res_infos.n().as_usize(), module.n());
    assert_eq!(res_infos.rank(), key.brk.rank());
    assert_eq!(res_infos.rank(), key.atk_infos().rank);
    assert_eq!(res_infos.rank(), key.tsk.rank());
    assert_eq!(res_infos.n(), key.atk_infos().n);
    assert_eq!(res_infos.n(), key.tsk.n());
    poulpy_core::layouts::assert_key_covers("circuit_bootstrapping", res_infos.k(), &key.tsk);
    let res_base2k = res_infos.base2k().as_usize();
    let dnum_res = res_infos.dnum().as_usize();
    let to_exponent = matches!(output, CircuitBootstrappingOutput::Exponent { .. });
    let lut_precision = res_base2k
        .checked_mul(dnum_res)
        .expect("circuit-bootstrap LUT precision overflows usize");
    let (_, bound) = lookup_table_scale(key.brk.base2k().as_usize(), lut_precision);
    validate_lut_coefficients(to_exponent, res_base2k, dnum_res, shape.domain, bound);
    let mut f = vec![0i64; shape.len];

    if to_exponent {
        (0..dnum_res).for_each(|i| {
            f[i] = 1 << (res_base2k * (dnum_res - 1 - i));
        });
    } else {
        (0..shape.domain).for_each(|j| {
            (0..dnum_res).for_each(|i| {
                f[j * shape.alpha + i] = j as i64 * (1 << (res_base2k * (dnum_res - 1 - i)));
            });
        });
    }

    let lut_infos: LookUpTableLayout = LookUpTableLayout {
        n: module.n().into(),
        extension_factor,
        k: lut_precision.into(),
        base2k: key.brk.base2k(),
    };

    let mut lut: LookupTable<BE::OwnedBuf, BE::ZnxWord> = LookupTable::alloc(module, &lut_infos);
    lut.set(module, lut_precision, &f);

    if to_exponent {
        lut.set_rotation_direction(LookUpTableRotationDirection::Right);
    }

    CircuitBootstrappingPlan {
        lut,
        output_layout: res_infos.ggsw_layout(),
        output,
        log_domain,
        log_gap_in: shape.log_gap_in,
        extension_factor,
        key_layout: crate::circuit_bootstrapping::CircuitBootstrappingKeyLayout {
            brk_layout: key.brk_infos(),
            atk_layout: key.atk_infos(),
            tsk_layout: key.tsk_infos(),
        },
        block_size: key.block_size(),
    }
}

fn validate_lut_coefficients(to_exponent: bool, res_base2k: usize, dnum_res: usize, domain: usize, bound: u64) {
    let coefficient_exponent = res_base2k
        .checked_mul(dnum_res.saturating_sub(1))
        .expect("LUT coefficient exponent overflows usize");
    // Compare before shifting so the largest generated sample cannot overflow even in release.
    let multiplier = if to_exponent { 1 } else { domain - 1 };
    assert!(
        coefficient_exponent < i64::BITS as usize && multiplier as u64 <= bound >> coefficient_exponent,
        "LUT coefficient overflow after alignment to the blind rotation radix"
    );
}

/// The layout of the blind rotation's output.
fn rotated_layout<BRA: BlindRotationAlgo, BE: Backend>(
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
) -> GLWELayout {
    GLWELayout {
        n: key.brk.n(),
        base2k: key.brk.base2k(),
        k: key.brk.k(),
        rank: key.brk.rank(),
    }
}

/// The circuit bootstrap around its blind rotation: `rotated` writes the output of the rotation, at the precision of the
/// traces, into the ciphertext it is given.
fn circuit_bootstrap_prepared<R, M, BRA, BE>(
    module: &M,
    res: &mut R,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
    scratch: &mut ScratchArena<'_, BE>,
    rotated: impl FnOnce(&mut GLWEViewMut<'_, BE>, &mut ScratchArena<'_, BE>),
) where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    R: GGSWToBackendMut<BE> + GGSWAtViewRef<BE> + GGSWAtViewMut<BE> + GGSWInfos,
    M: ModuleLogN + GLWEBytesOf<BE> + GLWETrace<BE> + GLWEPack<BE> + GGSWExpandRows<BE> + GLWERotate<BE> + GLWECopy<BE>,
{
    let dnum_res = res.dnum().as_usize();
    let glwe_brk_layout = &rotated_layout(key);

    // Every rotation's key shares the layout; read it off the first one.
    let atk_layout = key
        .atk
        .lookup_automorphism_key(-1, glwe_brk_layout.k())
        .map(|key| key.gglwe_layout())
        .unwrap_or_else(|e| panic!("{e}"));
    // The traces run at the precision the keys decompose exactly.
    let glwe_atk_layout: &GLWELayout = &GLWELayout {
        n: glwe_brk_layout.n(),
        base2k: atk_layout.base2k,
        k: glwe_brk_layout.k().min(atk_layout.max_input_k()),
        rank: glwe_brk_layout.rank(),
    };

    {
        let (mut res_glwe_atk_layout, mut scratch_1) = scratch.borrow().take_glwe_scratch(glwe_atk_layout);

        rotated(&mut res_glwe_atk_layout, &mut scratch_1.borrow());

        let gap = 2 * plan.lut.drift / plan.lut.extension_factor();

        for i in 0..dnum_res {
            let mut res_row = res.at_view_mut(i, 0);

            match plan.output {
                CircuitBootstrappingOutput::Exponent { log_gap_out } => post_process(
                    module,
                    &mut res_row,
                    &res_glwe_atk_layout,
                    plan.log_gap_in,
                    log_gap_out,
                    plan.log_domain,
                    &key.atk,
                    &mut scratch_1.borrow(),
                ),
                CircuitBootstrappingOutput::Constant => {
                    let (mut traced, mut op_scratch) = scratch_1.borrow().take_glwe_scratch(glwe_atk_layout);
                    let log_n = traced.log_n();
                    module.glwe_trace(
                        &mut traced,
                        0..log_n,
                        false,
                        true,
                        &res_glwe_atk_layout,
                        &key.atk,
                        &mut op_scratch,
                    );
                    module.glwe_copy(&mut res_row, &traced, &mut op_scratch);
                }
            }

            if i + 1 < dnum_res {
                module.glwe_rotate_assign(-(gap as i64), &mut res_glwe_atk_layout, &mut scratch_1.borrow());
            }
        }
    }

    // Expands GGLWE to GGSW using GGLWE(s^2)
    module.ggsw_expand_rows_assign(res, &key.tsk.to_backend_ref(), scratch);
}

#[allow(clippy::too_many_arguments)]
fn post_process<R, A, M, H, BE>(
    module: &M,
    res: &mut R,
    a: &A,
    log_gap_in: usize,
    log_gap_out: usize,
    log_domain: usize,
    auto_keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    H: GetAutomorphismKey<BE>,
    M: ModuleLogN + GLWETrace<BE> + GLWEPack<BE> + GLWERotate<BE> + GLWECopy<BE>,
{
    if log_gap_in != log_gap_out {
        let steps = 1usize
            .checked_shl(log_domain as u32)
            .expect("circuit-bootstrap domain overflows usize");
        let (mut a_trace, scratch_1) = scratch.borrow().take_glwe_scratch(a);
        let (mut packed, scratch_2) = scratch_1.take_glwe_scratch(a);
        let (mut cts_vec, mut op_scratch) = scratch_2.take_glwe_slice_scratch(steps, a);

        let log_n = a_trace.log_n();
        module.glwe_trace(
            &mut a_trace,
            module.log_n() - log_gap_in + 1..log_n,
            false,
            true,
            a,
            auto_keys,
            &mut op_scratch.borrow(),
        );

        for (i, ct) in cts_vec.iter_mut().enumerate().take(steps) {
            if i != 0 {
                module.glwe_rotate_assign(-(1 << log_gap_in), &mut a_trace, &mut op_scratch.borrow());
            }

            module.glwe_copy(ct, &a_trace, &mut op_scratch);
        }

        let mut cts = HashMap::new();
        for (i, ct) in cts_vec.iter_mut().enumerate().take(steps) {
            cts.insert(i * (1 << log_gap_out), ct);
        }

        module.glwe_pack(&mut packed, cts, log_gap_out, auto_keys, &mut op_scratch);
        module.glwe_copy(res, &packed, &mut op_scratch);
    } else {
        let (mut traced, mut op_scratch) = scratch.borrow().take_glwe_scratch(a);
        let log_n = traced.log_n();
        module.glwe_trace(
            &mut traced,
            module.log_n() - log_gap_in + 1..log_n,
            false,
            true,
            a,
            auto_keys,
            &mut op_scratch,
        );
        module.glwe_copy(res, &traced, &mut op_scratch);
    }
}

pub fn circuit_bootstrapping_prepare_to_constant_reference<R: GGSWInfos, M, BRA, BE>(
    module: &M,
    log_domain: usize,
    extension_factor: usize,
    res_infos: &R,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
) -> CircuitBootstrappingPlan<BE::OwnedBuf>
where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: GLWEAlloc + ModuleN + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + LookupTableFactory<BE::OwnedBuf, i64>,
{
    prepare_circuit_bootstrapping_plan(
        module,
        res_infos,
        key,
        log_domain,
        extension_factor,
        CircuitBootstrappingOutput::Constant,
    )
}
pub fn circuit_bootstrapping_prepare_to_exponent_reference<R: GGSWInfos, M, BRA, BE>(
    module: &M,
    log_gap_out: usize,
    log_domain: usize,
    extension_factor: usize,
    res_infos: &R,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
) -> CircuitBootstrappingPlan<BE::OwnedBuf>
where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: GLWEAlloc + ModuleN + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + LookupTableFactory<BE::OwnedBuf, i64>,
{
    prepare_circuit_bootstrapping_plan(
        module,
        res_infos,
        key,
        log_domain,
        extension_factor,
        CircuitBootstrappingOutput::Exponent { log_gap_out },
    )
}
pub fn circuit_bootstrapping_execute_prepared_tmp_bytes_reference<A: CircuitBootstrappingKeyInfos, M, BRA, BE>(
    module: &M,
    plan: &CircuitBootstrappingPlanLayout,
    key: &A,
) -> usize
where
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    circuit_bootstrapping_prepared_tmp_bytes(
        module,
        &plan.output_layout,
        CircuitBootstrappingExecutionConfig {
            output: plan.log_gap_out.map_or(CircuitBootstrappingOutput::Constant, |log_gap_out| {
                CircuitBootstrappingOutput::Exponent { log_gap_out }
            }),
            log_domain: plan.log_domain.unwrap_or(0),
            log_gap_in: plan.log_gap_in,
            extension_factor: plan.extension_factor,
        },
        plan.block_size,
        key,
    )
}
pub fn circuit_bootstrapping_execute_prepared_reference<R, L, M, BRA, BE>(
    module: &M,
    res: &mut R,
    lwe: &L,
    plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    R: GGSWToBackendMut<BE> + GGSWAtViewRef<BE> + GGSWAtViewMut<BE> + GGSWInfos,
    L: LWEToBackendRef<BE> + LWEInfos,
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: ModuleLogN
        + GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    assert_execute_prepared(module, res, plan, key, scratch);
    circuit_bootstrap_prepared(module, res, key, plan, scratch, |atk, scratch| {
        let (mut brk, mut scratch) = scratch.borrow().take_glwe_scratch(&rotated_layout(key));
        key.brk.execute(module, &mut brk, lwe, &plan.lut, &mut scratch.borrow());
        module.glwe_copy(atk, &brk, &mut scratch);
    });
}

/// The checks of [`circuit_bootstrapping_execute_prepared_reference`].
fn assert_execute_prepared<R, M, BRA, BE>(
    module: &M,
    res: &R,
    plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    scratch: &ScratchArena<'_, BE>,
) where
    R: GGSWInfos,
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    assert_eq!(
        res.ggsw_layout(),
        plan.output_layout,
        "circuit-bootstrapping plan/output layout mismatch"
    );
    plan.assert_key_compatible(key);
    let needed = circuit_bootstrapping_execute_prepared_tmp_bytes_reference::<_, _, BRA, BE>(module, &plan.layout(), key);
    assert!(scratch.available() >= needed, "insufficient circuit-bootstrapping scratch");
}

/// [`circuit_bootstrapping_execute_prepared_reference`] from the output `rotated` of its blind rotation, which an
/// override that runs several rotations together computes itself. Takes the scratch of the whole.
///
/// # Panics
///
/// As the whole, and if the layout of `rotated` is not that of a rotation under `key`: its degree, radix, precision and
/// rank.
pub fn circuit_bootstrapping_execute_rotated_reference<R, A, M, BRA, BE>(
    module: &M,
    res: &mut R,
    rotated: &A,
    plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    R: GGSWToBackendMut<BE> + GGSWAtViewRef<BE> + GGSWAtViewMut<BE> + GGSWInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    BRA: BlindRotationAlgo,
    BE: Backend<ZnxWord = i64>,
    M: ModuleLogN
        + GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    assert_execute_prepared(module, res, plan, key, scratch);
    assert!(
        rotated.glwe_layout() == rotated_layout(key),
        "circuit-bootstrapping rotation layout mismatch"
    );
    circuit_bootstrap_prepared(module, res, key, plan, scratch, |atk, scratch| {
        module.glwe_copy(atk, rotated, scratch)
    });
}

/// Reference bodies of the [`CircuitBootstrappingExecuteImpl`](crate::oep::CircuitBootstrappingExecuteImpl) methods;
/// [`impl_circuit_bootstrapping_execute_reference_full!`](crate::impl_circuit_bootstrapping_execute_reference_full)
/// forwards the required ones to them.
pub trait CircuitBootstrappingExecuteReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn circuit_bootstrapping_execute_to_exponent_tmp_bytes_reference<R, A>(
        &self,
        log_gap_out: usize,
        log_domain: usize,
        block_size: usize,
        extension_factor: usize,
        res_infos: &R,
        cbt_infos: &A,
    ) -> usize
    where
        R: GGSWInfos,
        A: CircuitBootstrappingKeyInfos;

    fn circuit_bootstrapping_prepare_to_constant_reference<R: GGSWInfos>(
        &self,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    ) -> CircuitBootstrappingPlan<BE::OwnedBuf>;

    fn circuit_bootstrapping_prepare_to_exponent_reference<R: GGSWInfos>(
        &self,
        log_gap_out: usize,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    ) -> CircuitBootstrappingPlan<BE::OwnedBuf>;

    fn circuit_bootstrapping_execute_prepared_tmp_bytes_reference<A: CircuitBootstrappingKeyInfos>(
        &self,
        plan: &CircuitBootstrappingPlanLayout,
        key: &A,
    ) -> usize;

    fn circuit_bootstrapping_execute_prepared_reference<R, L>(
        &self,
        res: &mut R,
        lwe: &L,
        plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE> + GGSWAtViewRef<BE> + GGSWAtViewMut<BE> + GGSWInfos,
        L: LWEToBackendRef<BE> + LWEInfos;
}

impl<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>> CircuitBootstrappingExecuteReference<BRA, BE> for Module<BE>
where
    Module<BE>: ModuleLogN
        + ModuleN
        + GLWEAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + LookupTableFactory<BE::OwnedBuf, i64>
        + GLWEBytesOf<BE>
        + BlindRotationExecute<BRA, BE>
        + GLWETrace<BE>
        + GLWEPack<BE>
        + GGSWExpandRows<BE>
        + GLWERotate<BE>
        + GLWECopy<BE>,
{
    fn circuit_bootstrapping_execute_to_exponent_tmp_bytes_reference<R, A>(
        &self,
        log_gap_out: usize,
        log_domain: usize,
        block_size: usize,
        extension_factor: usize,
        res_infos: &R,
        cbt_infos: &A,
    ) -> usize
    where
        R: GGSWInfos,
        A: CircuitBootstrappingKeyInfos,
    {
        circuit_bootstrapping_execute_to_exponent_tmp_bytes_reference::<R, A, Self, BRA, BE>(
            self,
            log_gap_out,
            log_domain,
            block_size,
            extension_factor,
            res_infos,
            cbt_infos,
        )
    }

    fn circuit_bootstrapping_prepare_to_constant_reference<R: GGSWInfos>(
        &self,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    ) -> CircuitBootstrappingPlan<BE::OwnedBuf> {
        circuit_bootstrapping_prepare_to_constant_reference::<R, Self, BRA, BE>(
            self,
            log_domain,
            extension_factor,
            res_infos,
            key,
        )
    }

    fn circuit_bootstrapping_prepare_to_exponent_reference<R: GGSWInfos>(
        &self,
        log_gap_out: usize,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
    ) -> CircuitBootstrappingPlan<BE::OwnedBuf> {
        circuit_bootstrapping_prepare_to_exponent_reference::<R, Self, BRA, BE>(
            self,
            log_gap_out,
            log_domain,
            extension_factor,
            res_infos,
            key,
        )
    }

    fn circuit_bootstrapping_execute_prepared_tmp_bytes_reference<A: CircuitBootstrappingKeyInfos>(
        &self,
        plan: &CircuitBootstrappingPlanLayout,
        key: &A,
    ) -> usize {
        circuit_bootstrapping_execute_prepared_tmp_bytes_reference::<A, Self, BRA, BE>(self, plan, key)
    }

    fn circuit_bootstrapping_execute_prepared_reference<R, L>(
        &self,
        res: &mut R,
        lwe: &L,
        plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
        key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE> + GGSWAtViewRef<BE> + GGSWAtViewMut<BE> + GGSWInfos,
        L: LWEToBackendRef<BE> + LWEInfos,
    {
        circuit_bootstrapping_execute_prepared_reference::<R, L, Self, BRA, BE>(self, res, lwe, plan, key, scratch)
    }
}

/// Reference bodies of the [`CircuitBootstrappingKeyEncryptSkImpl`](crate::oep::CircuitBootstrappingKeyEncryptSkImpl)
/// methods, which
/// [`impl_circuit_bootstrapping_key_encrypt_sk_reference_full!`](crate::impl_circuit_bootstrapping_key_encrypt_sk_reference_full)
/// forwards to.
pub trait CircuitBootstrappingKeyEncryptSkReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: CircuitBootstrappingKeyInfos;

    fn circuit_bootstrapping_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
        S1: GLWESecretToBackendRef<BE> + GLWEInfos + GetDistribution;
}

impl<BRA: BlindRotationAlgo, BE: Backend> CircuitBootstrappingKeyEncryptSkReference<BRA, BE> for Module<BE>
where
    Module<BE>: GLWETensorKeyEncryptSk<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + ModuleN,
{
    fn circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: CircuitBootstrappingKeyInfos,
    {
        circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference::<A, Self, BRA, BE>(self, infos)
    }

    fn circuit_bootstrapping_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
        S1: GLWESecretToBackendRef<BE> + GLWEInfos + GetDistribution,
    {
        circuit_bootstrapping_key_encrypt_sk_reference::<S0, S1, Self, BRA, BE>(
            self, res, sk_lwe, sk_glwe, source_xe, source_xa, scratch,
        )
    }
}

/// Reference bodies of the
/// [`CircuitBootstrappingKeyPreparedFactoryImpl`](crate::oep::CircuitBootstrappingKeyPreparedFactoryImpl) methods,
/// which
/// [`impl_circuit_bootstrapping_key_prepared_factory_reference_full!`](crate::impl_circuit_bootstrapping_key_prepared_factory_reference_full)
/// forwards to.
pub trait CircuitBootstrappingKeyPreparedFactoryReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn circuit_bootstrapping_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: CircuitBootstrappingKeyInfos;

    fn circuit_bootstrapping_key_prepare_reference(
        &self,
        res: &mut CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
        other: &CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

impl<BRA: BlindRotationAlgo, BE: Backend> CircuitBootstrappingKeyPreparedFactoryReference<BRA, BE> for Module<BE>
where
    Module<BE>:
        BlindRotationKeyPreparedFactory<BRA, BE> + GGLWEToGGSWKeyPreparedFactory<BE> + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    fn circuit_bootstrapping_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: CircuitBootstrappingKeyInfos,
    {
        circuit_bootstrapping_key_prepare_tmp_bytes_reference::<A, Self, BRA, BE>(self, infos)
    }

    fn circuit_bootstrapping_key_prepare_reference(
        &self,
        res: &mut CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE>,
        other: &CircuitBootstrappingKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        circuit_bootstrapping_key_prepare_reference::<Self, BRA, BE>(self, res, other, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::validate_lut_coefficients;

    #[test]
    fn exponent_lut_does_not_apply_constant_message_scaling_bound() {
        validate_lut_coefficients(true, 20, 3, 1 << 24, 1 << 62);
    }

    #[test]
    #[should_panic(expected = "LUT coefficient overflow")]
    fn constant_lut_rejects_message_scaling_overflow() {
        validate_lut_coefficients(false, 20, 3, 1 << 24, 1 << 62);
    }
}
