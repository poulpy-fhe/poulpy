//! Slot rotation tests (out-of-place and in-place).
//!
//! # Test inventory
//!
//! ## Operations-layer rotation (`ckks_rotate_into`)
//!
//! | Function | Path exercised |
//! |----------|----------------|
//! | [`test_rotate_aligned`] | out-of-place rotation for each requested shift |
//!
//! ## Operations-layer rotation (`ckks_rotate_assign`)
//!
//! | Function | Path exercised |
//! |----------|----------------|
//! | [`test_rotate_assign`] | in-place rotation for each requested shift |

use crate::{
    CKKSCompositionError, CKKSInfos,
    api::{CKKSModuleInfos, CKKSRotateOps},
};
use std::collections::HashMap;

use super::helpers::{
    TestContextBackend, TestContextModule, TestScalar, alloc_ct, alloc_scratch, assert_ct_meta, assert_decrypt_precision,
    assert_unary_output_meta, ckks_encrypt, gen_atk, gen_sk_with_raw, test_vector_1, want_rotate,
};
use super::parity::helpers::{snapshot, with_scratch};
use poulpy_core::layouts::GLWEAutomorphismKeyPrepared;
use poulpy_core::{GLWEAutomorphism, GLWEShift};
use poulpy_hal::{
    api::{ReimNew, ScratchAvailable, ScratchOwnedBorrow},
    layouts::{HostBytesBackend, Module, ScratchArena, Standard, galois_element},
};

use crate::{test_suite::CKKSTestParams, test_suite::reference_encoder::ReferenceEncoder};

pub fn test_rotate_aligned<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    rotations: &[i64],
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + GLWEAutomorphism<BE, Standard> + GLWEShift<BE, Standard> + CKKSRotateOps<BE, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    rotate_aligned::<BE, F, E>(params, module, host_module, rotations);
    // Operands of half the module's degree rotate under the Galois elements of their own order.
    rotate_aligned::<BE, F, E>(params, &Module::<BE>::new(2 * params.n as u64), host_module, rotations);
}

fn rotate_aligned<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    rotations: &[i64],
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + GLWEAutomorphism<BE, Standard> + GLWEShift<BE, Standard> + CKKSRotateOps<BE, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mut atks = HashMap::new();
    for &r in rotations {
        let gal = galois_element(r.rem_euclid(m as i64), 2 * params.n as i64);
        let atk = gen_atk(&params, module, gal, &sk_raw, &mut scratch.borrow());
        atks.insert(gal, atk);
    }

    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &re1,
        &im1,
        &mut scratch.borrow(),
    );
    for &r in rotations {
        let (want_re, want_im) = want_rotate(&re1, &im1, r, m);
        let mut ct_res = alloc_ct(&params, module, params.k);
        with_scratch::<BE, _>(module.ckks_rotate_tmp_bytes(&ct, &params.atk_layout()), |s| {
            module.ckks_rotate_into(r, &mut ct_res, &ct, &atks, s)
        })
        .unwrap();
        assert_unary_output_meta(&format!("rotate({r})"), &ct_res, params.k, &ct);
        assert_decrypt_precision(
            &format!("rotate({r})"),
            &params,
            module,
            &encoder,
            &ct_res,
            &sk,
            &want_re,
            &want_im,
            &mut scratch.borrow(),
        );
    }
    let before = snapshot::<BE, _, Standard>(&ct);
    let mut powers = HashMap::new();
    for step in [1, 2] {
        let p = galois_element(step, 2 * params.n as i64);
        powers.insert(
            p,
            atks.remove(&p)
                .unwrap_or_else(|| gen_atk(&params, module, p, &sk_raw, &mut scratch.borrow())),
        );
    }
    let bytes = module.ckks_rotate_tmp_bytes(&ct, &params.atk_layout());
    let mut out = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(bytes, |s| module.ckks_rotate_into(3 - m as i64, &mut out, &ct, &powers, s)).unwrap();
    assert_unary_output_meta("binary rotation", &out, params.k, &ct);
    let (want_re, want_im) = want_rotate(&re1, &im1, 3, m);
    assert_decrypt_precision(
        "binary rotation",
        &params,
        module,
        &encoder,
        &out,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
    assert_eq!(before, snapshot::<BE, _, Standard>(&ct));
}

pub fn test_rotate_smaller_output<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    rotations: &[i64],
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + GLWEAutomorphism<BE, Standard> + GLWEShift<BE, Standard> + CKKSRotateOps<BE, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mut atks = HashMap::new();
    for &r in rotations {
        let gal = module.ckks_galois_element::<Standard>(r);
        let atk = gen_atk(&params, module, gal, &sk_raw, &mut scratch.borrow());
        atks.insert(gal, atk);
    }

    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &re1,
        &im1,
        &mut scratch.borrow(),
    );
    for &r in rotations {
        let (want_re, want_im) = want_rotate(&re1, &im1, r, m);
        let dst_k = params.k - params.base2k - 1;
        let mut ct_res = alloc_ct(&params, module, dst_k);
        with_scratch::<BE, _>(module.ckks_rotate_tmp_bytes(&ct, &params.atk_layout()), |s| {
            module.ckks_rotate_into(r, &mut ct_res, &ct, &atks, s)
        })
        .unwrap();
        assert_unary_output_meta(&format!("rotate smaller_output({r})"), &ct_res, dst_k, &ct);
        assert_decrypt_precision(
            &format!("rotate({r})"),
            &params,
            module,
            &encoder,
            &ct_res,
            &sk,
            &want_re,
            &want_im,
            &mut scratch.borrow(),
        );
    }
}

pub fn test_rotate_assign<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    rotations: &[i64],
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + GLWEAutomorphism<BE, Standard> + GLWEShift<BE, Standard> + CKKSRotateOps<BE, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mut atks = HashMap::new();
    for &r in rotations {
        let gal = module.ckks_galois_element::<Standard>(r);
        let atk = gen_atk(&params, module, gal, &sk_raw, &mut scratch.borrow());
        atks.insert(gal, atk);
    }

    for &r in rotations {
        let (want_re, want_im) = want_rotate(&re1, &im1, r, m);
        let mut ct = ckks_encrypt(
            &params,
            module,
            host_module,
            &encoder,
            &sk,
            params.k,
            &re1,
            &im1,
            &mut scratch.borrow(),
        );
        let expected_log_delta = ct.log_delta();
        let expected_log_budget = ct.log_budget();
        with_scratch::<BE, _>(module.ckks_rotate_tmp_bytes(&ct, &params.atk_layout()), |s| {
            module.ckks_rotate_assign(r, &mut ct, &atks, s)
        })
        .unwrap();
        assert_ct_meta(&format!("rotate_assign({r})"), &ct, expected_log_delta, expected_log_budget);
        assert_decrypt_precision(
            &format!("rotate_assign({r})"),
            &params,
            module,
            &encoder,
            &ct,
            &sk,
            &want_re,
            &want_im,
            &mut scratch.borrow(),
        );
    }
}

pub fn test_rotate_assign_rejects_missing_key<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + GLWEAutomorphism<BE, Standard> + GLWEShift<BE, Standard> + CKKSRotateOps<BE, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let sk = super::helpers::gen_sk(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mut ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &re1,
        &im1,
        &mut scratch.borrow(),
    );
    let empty_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Standard>> = HashMap::new();
    let before = snapshot::<BE, _, Standard>(&ct);
    let err = with_scratch::<BE, _>(0, |s| module.ckks_rotate_assign(1, &mut ct, &empty_keys, s)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::MissingAutomorphismKey { op: "ckks_rotate_assign", rotation: 1, k, .. })
                if *k == params.k as u32
        ),
        "rotate_assign missing_key: unexpected error: {err}"
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&ct),
        before,
        "a refused ckks_rotate_assign wrote res"
    );
}
