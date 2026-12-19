use poulpy_hal::AlignedBuf;
use std::time::Instant;

use poulpy_hal::{
    api::{ModuleN, ScalarZnxAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxRotateAssign},
    layouts::{
        Backend, HostBackend, HostDataMut, HostDataRef, ReaderFrom, ScalarZnx, ScratchOwned, WriterTo, ZnxView, ZnxViewMut,
    },
    source::Source,
};

use crate::{
    blind_rotation::{BlindRotationAlgo, BlindRotationKeyLayout, BlindRotationKeyPreparedFactory},
    circuit_bootstrapping::{
        CircuitBootstrappingExecute, CircuitBootstrappingKey, CircuitBootstrappingKeyEncryptSk, CircuitBootstrappingKeyLayout,
        CircuitBootstrappingKeyPrepared, CircuitBootstrappingKeyPreparedFactory,
    },
};

use crate::test_suite::parity::{assert_short_scratch_panics, snapshot_ggsw};
use poulpy_core::test_suite::noise::glwe_decrypt_checked;
use poulpy_core::test_suite::{assert_refuses_before_scratch, with_scratch};
use poulpy_core::{
    GGSWNoise, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, LWEEncryptSk,
    api::{GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        GGSWAlloc, GGSWInfos, GGSWLayout, GLWEAlloc, GLWEAutomorphismKeyLayout, GLWEInfos, GLWEPlaintextAlloc, GLWESecretAlloc,
        GLWETensorKeyLayout, LWEAlloc, LWELayout, LWEPlaintextAlloc, LWESecretAlloc, ModuleCoreAlloc, SetGaloisElement,
    },
};

use poulpy_core::api::{GLWESecretSampling, LWESecretSampling};
use poulpy_core::layouts::prepared::GGSWPreparedToBackendRef;
use poulpy_core::layouts::{
    GGSW, GLWE, GLWEAutomorphismKeyAlloc, GLWEPlaintext, GLWESecret, GLWETensorKeyAlloc, LWE, LWEPlaintext, LWESecret,
    prepared::{GGSWPrepared, GLWESecretPrepared},
};

pub fn test_circuit_bootstrapping_to_exponent<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    M,
    BRA: BlindRotationAlgo,
>(
    module: &M,
) where
    M: GLWEAutomorphismKeyAlloc
        + GLWETensorKeyAlloc
        + ModuleN
        + poulpy_hal::api::ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GGSWAlloc
        + GLWEAlloc
        + GLWEPlaintextAlloc
        + GLWESecretAlloc
        + LWEAlloc
        + LWEPlaintextAlloc
        + LWESecretAlloc
        + GLWESecretPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GGSWNoise<BE>
        + GLWEEncryptSk<BE>
        + ScalarZnxAlloc<BE>
        + VecZnxRotateAssign<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + AsMut<[u8]> + AsRef<[u8]> + Sync,
{
    let n_glwe: usize = module.n();
    let res_base2k: usize = 15;
    let base2k_lwe: usize = 14;
    let base2k_brk: usize = 13;
    let tsk_base2k: usize = 12;
    let a_base2ktk: usize = 11;
    let extension_factor: usize = 1;
    let rank: usize = 1;

    let n_lwe: usize = 77;
    let k_lwe_pt: usize = 4;
    let k_lwe_ct: usize = 22;
    let block_size: usize = 7;

    let rows_ggsw_res: usize = 3;

    let rows_brk: usize = 4;

    let rows_atk: usize = 4;

    // Covers the output GGSW, which the row expansion switches.
    let rows_tsk: usize = 6;

    let lwe_infos: LWELayout = LWELayout {
        n: n_lwe.into(),
        k: k_lwe_ct.into(),
        base2k: base2k_lwe.into(),
    };

    let cbt_infos: CircuitBootstrappingKeyLayout = CircuitBootstrappingKeyLayout {
        brk_layout: BlindRotationKeyLayout {
            n_glwe: n_glwe.into(),
            n_lwe: n_lwe.into(),
            base2k: base2k_brk.into(),
            dnum: rows_brk.into(),
            k_aux: (base2k_brk + n_glwe.ilog2() as usize).into(),
            rank: rank.into(),
        },
        atk_layout: GLWEAutomorphismKeyLayout {
            n: n_glwe.into(),
            base2k: a_base2ktk.into(),
            dnum: rows_atk.into(),
            k_aux: (a_base2ktk + n_glwe.ilog2() as usize).into(),
            rank: rank.into(),
            k_digit: a_base2ktk.into(),
        },
        tsk_layout: GLWETensorKeyLayout {
            n: n_glwe.into(),
            base2k: tsk_base2k.into(),
            dnum: rows_tsk.into(),
            k_aux: (tsk_base2k + n_glwe.ilog2() as usize).into(),
            k_digit: tsk_base2k.into(),
            rank: rank.into(),
        },
    };

    let ggsw_infos: GGSWLayout = GGSWLayout {
        n: n_glwe.into(),
        base2k: res_base2k.into(),
        k_aux: (res_base2k + n_glwe.ilog2() as usize).into(),
        dnum: rows_ggsw_res.into(),
        k_digit: res_base2k.into(),
        rank: rank.into(),
    };

    // Setup: key generation and preparation, encryptions, and the noise, product and decryption checks.
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .lwe_encrypt_sk_tmp_bytes(&lwe_infos)
            .max(module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&cbt_infos))
            .max(module.circuit_bootstrapping_key_prepare_tmp_bytes(&cbt_infos))
            .max(module.ggsw_noise_tmp_bytes(&ggsw_infos))
            .max(module.glwe_encrypt_sk_tmp_bytes(&ggsw_infos))
            .max(module.ggsw_prepare_tmp_bytes(&ggsw_infos))
            .max(module.glwe_external_product_tmp_bytes(&ggsw_infos, &ggsw_infos, &ggsw_infos))
            .max(module.glwe_decrypt_tmp_bytes(&ggsw_infos)),
    );

    let mut source_xs: Source = module.source([1u8; 32]);
    let mut source_xa: Source = module.source([1u8; 32]);
    let mut source_xe: Source = module.source([1u8; 32]);

    let mut sk_lwe: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
    module.lwe_secret_fill_binary_block(&mut sk_lwe, block_size, &mut source_xs);

    let mut sk_glwe: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(rank.into());
    module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);

    let mut sk_glwe_prepared: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc(rank.into());
    module.glwe_secret_prepare(&mut sk_glwe_prepared, &sk_glwe);

    let data: i64 = 1;

    let mut pt_lwe: LWEPlaintext<AlignedBuf, i64> = module.lwe_plaintext_alloc(base2k_lwe.into(), k_lwe_pt.into());
    pt_lwe.encode_i64(data, (k_lwe_pt + 1).into());

    println!("pt_lwe: {pt_lwe}");

    let mut ct_lwe: LWE<AlignedBuf, i64> = module.lwe_alloc_from_infos(&lwe_infos);
    module.lwe_encrypt_sk(
        &mut ct_lwe,
        &pt_lwe,
        &sk_lwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let now: Instant = Instant::now();
    let mut cbt_key: CircuitBootstrappingKey<AlignedBuf, BRA, i64> =
        CircuitBootstrappingKey::alloc_from_infos(module, &cbt_infos);
    println!("CBT-ALLOC: {} ms", now.elapsed().as_millis());

    let now: Instant = Instant::now();
    module.circuit_bootstrapping_key_encrypt_sk(
        &mut cbt_key,
        &sk_lwe,
        &sk_glwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );
    println!("CBT-ENCRYPT: {} ms", now.elapsed().as_millis());

    let mut res: GGSW<AlignedBuf, i64> = module.ggsw_alloc_from_infos(&ggsw_infos);

    let log_gap_out = 1;

    let mut cbt_prepared: CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE> =
        CircuitBootstrappingKeyPrepared::alloc_from_infos(module, &cbt_infos);
    cbt_prepared.prepare(module, &cbt_key, &mut scratch.borrow());

    let now: Instant = Instant::now();
    let execute_bytes = module.circuit_bootstrapping_execute_to_exponent_tmp_bytes(
        log_gap_out,
        k_lwe_pt,
        block_size,
        extension_factor,
        &ggsw_infos,
        &cbt_infos,
    );
    let before = snapshot_ggsw::<BE, _>(&res);
    assert_short_scratch_panics::<BE, _>(execute_bytes, "insufficient circuit-bootstrapping scratch", |s| {
        cbt_prepared.execute_to_exponent(module, log_gap_out, k_lwe_pt, extension_factor, &mut res, &ct_lwe, s)
    });
    assert_eq!(before, snapshot_ggsw::<BE, _>(&res));
    with_scratch::<BE, _>(execute_bytes, |s| {
        cbt_prepared.execute_to_exponent(module, log_gap_out, k_lwe_pt, extension_factor, &mut res, &ct_lwe, s)
    });
    println!("CBT: {} ms", now.elapsed().as_millis());

    // X^{data * 2^log_gap_out}
    let mut pt_ggsw: ScalarZnx<AlignedBuf, i64> = module.scalar_znx_alloc(module.n(), 1);
    pt_ggsw.at_mut(0, 0)[data as usize * (1 << log_gap_out)] = 1;
    let pt_ggsw_ref = ScalarZnx::from_data(pt_ggsw.data.as_slice(), pt_ggsw.n(), pt_ggsw.cols());

    for row in 0..res.dnum().as_usize() {
        for col in 0..res.rank().as_usize() + 1 {
            println!(
                "row:{row} col:{col} -> {}",
                res.noise_stats(module, row, col, &pt_ggsw_ref, &sk_glwe_prepared, &mut scratch.borrow())
                    .std()
                    .log2()
            )
        }
    }

    let mut ct_glwe: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&ggsw_infos);
    let mut pt_glwe: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
    pt_glwe.data_mut().at_mut(0, 0)[0] = 1 << (res_base2k - 2);

    module.glwe_encrypt_sk(
        &mut ct_glwe,
        &pt_glwe,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let mut res_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&res);
    module.ggsw_prepare(&mut res_prepared, &res, &mut scratch.borrow());

    {
        module.glwe_external_product_assign(&mut ct_glwe, &res_prepared.to_backend_ref(), &mut scratch.borrow());
    }

    let mut pt_res: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
    glwe_decrypt_checked(module, &ct_glwe, &mut pt_res, &sk_glwe_prepared, &mut scratch.borrow());

    // Parameters are set such that the first limb should be noiseless.
    let mut pt_want: Vec<i64> = vec![0i64; module.n()];
    pt_want[data as usize * (1 << log_gap_out)] = pt_glwe.data().at(0, 0)[0];
    assert_eq!(pt_res.data().at(0, 0), pt_want);
}

pub fn test_circuit_bootstrapping_to_constant<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    M,
    BRA: BlindRotationAlgo,
>(
    module: &M,
) where
    M: GLWEAutomorphismKeyAlloc
        + GLWETensorKeyAlloc
        + ModuleN
        + poulpy_hal::api::ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GGSWAlloc
        + GLWEAlloc
        + GLWEPlaintextAlloc
        + GLWESecretAlloc
        + LWEAlloc
        + LWEPlaintextAlloc
        + LWESecretAlloc
        + GLWESecretPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GGSWNoise<BE>
        + GLWEEncryptSk<BE>
        + ScalarZnxAlloc<BE>
        + VecZnxRotateAssign<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + AsMut<[u8]> + AsRef<[u8]> + Sync,
{
    let n_glwe: usize = module.n();
    let res_base2k: usize = 15;
    let base2k_lwe: usize = 14;
    let base2k_brk: usize = 13;
    let tsk_base2k: usize = 12;
    let a_base2ktk: usize = 11;
    let extension_factor: usize = 1;
    let rank: usize = 1;

    let n_lwe: usize = 77;
    let k_lwe_pt: usize = 1;
    let k_lwe_ct: usize = 13;
    let block_size: usize = 7;

    let rows_ggsw_res: usize = 3;

    let rows_brk: usize = 4;

    let rows_atk: usize = 4;

    // Covers the output GGSW, which the row expansion switches.
    let rows_tsk: usize = 6;

    let lwe_infos: LWELayout = LWELayout {
        n: n_lwe.into(),
        k: k_lwe_ct.into(),
        base2k: base2k_lwe.into(),
    };

    let cbt_infos: CircuitBootstrappingKeyLayout = CircuitBootstrappingKeyLayout {
        brk_layout: BlindRotationKeyLayout {
            n_glwe: n_glwe.into(),
            n_lwe: n_lwe.into(),
            base2k: base2k_brk.into(),
            dnum: rows_brk.into(),
            k_aux: (base2k_brk + n_glwe.ilog2() as usize).into(),
            rank: rank.into(),
        },
        atk_layout: GLWEAutomorphismKeyLayout {
            n: n_glwe.into(),
            base2k: a_base2ktk.into(),
            dnum: rows_atk.into(),
            k_aux: (a_base2ktk + n_glwe.ilog2() as usize).into(),
            rank: rank.into(),
            k_digit: a_base2ktk.into(),
        },
        tsk_layout: GLWETensorKeyLayout {
            n: n_glwe.into(),
            base2k: tsk_base2k.into(),
            dnum: rows_tsk.into(),
            k_aux: (tsk_base2k + n_glwe.ilog2() as usize).into(),
            k_digit: tsk_base2k.into(),
            rank: rank.into(),
        },
    };

    let ggsw_infos: GGSWLayout = GGSWLayout {
        n: n_glwe.into(),
        base2k: res_base2k.into(),
        k_aux: (res_base2k + n_glwe.ilog2() as usize).into(),
        dnum: rows_ggsw_res.into(),
        k_digit: res_base2k.into(),
        rank: rank.into(),
    };

    // Setup: key generation and preparation, encryptions, and the noise, product and decryption checks.
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .lwe_encrypt_sk_tmp_bytes(&lwe_infos)
            .max(module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&cbt_infos))
            .max(module.circuit_bootstrapping_key_prepare_tmp_bytes(&cbt_infos))
            .max(module.ggsw_noise_tmp_bytes(&ggsw_infos))
            .max(module.glwe_encrypt_sk_tmp_bytes(&ggsw_infos))
            .max(module.ggsw_prepare_tmp_bytes(&ggsw_infos))
            .max(module.glwe_external_product_tmp_bytes(&ggsw_infos, &ggsw_infos, &ggsw_infos))
            .max(module.glwe_decrypt_tmp_bytes(&ggsw_infos)),
    );

    let mut source_xs: Source = module.source([1u8; 32]);
    let mut source_xa: Source = module.source([1u8; 32]);
    let mut source_xe: Source = module.source([1u8; 32]);

    let mut sk_lwe: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
    module.lwe_secret_fill_binary_block(&mut sk_lwe, block_size, &mut source_xs);

    let mut sk_glwe: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(rank.into());
    module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);

    let mut sk_glwe_prepared: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc(rank.into());
    module.glwe_secret_prepare(&mut sk_glwe_prepared, &sk_glwe);

    let data: i64 = 1;

    let mut pt_lwe: LWEPlaintext<AlignedBuf, i64> = module.lwe_plaintext_alloc(base2k_lwe.into(), k_lwe_pt.into());
    pt_lwe.encode_i64(data, (k_lwe_pt + 1).into());

    println!("pt_lwe: {pt_lwe}");

    let mut ct_lwe: LWE<AlignedBuf, i64> = module.lwe_alloc_from_infos(&lwe_infos);
    module.lwe_encrypt_sk(
        &mut ct_lwe,
        &pt_lwe,
        &sk_lwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let now: Instant = Instant::now();
    let mut cbt_key: CircuitBootstrappingKey<AlignedBuf, BRA, i64> =
        CircuitBootstrappingKey::alloc_from_infos(module, &cbt_infos);
    println!("CBT-ALLOC: {} ms", now.elapsed().as_millis());

    let now: Instant = Instant::now();
    module.circuit_bootstrapping_key_encrypt_sk(
        &mut cbt_key,
        &sk_lwe,
        &sk_glwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );
    println!("CBT-ENCRYPT: {} ms", now.elapsed().as_millis());

    let mut res: GGSW<AlignedBuf, i64> = module.ggsw_alloc_from_infos(&ggsw_infos);

    let mut cbt_prepared: CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE> =
        CircuitBootstrappingKeyPrepared::alloc_from_infos(module, &cbt_infos);
    cbt_prepared.prepare(module, &cbt_key, &mut scratch.borrow());

    let now: Instant = Instant::now();
    let execute_bytes =
        module.circuit_bootstrapping_execute_to_constant_tmp_bytes(block_size, extension_factor, &ggsw_infos, &cbt_infos);
    let before = snapshot_ggsw::<BE, _>(&res);
    assert_short_scratch_panics::<BE, _>(execute_bytes, "insufficient circuit-bootstrapping scratch", |s| {
        cbt_prepared.execute_to_constant(module, k_lwe_pt, extension_factor, &mut res, &ct_lwe, s)
    });
    assert_eq!(before, snapshot_ggsw::<BE, _>(&res));
    with_scratch::<BE, _>(execute_bytes, |s| {
        cbt_prepared.execute_to_constant(module, k_lwe_pt, extension_factor, &mut res, &ct_lwe, s)
    });
    println!("CBT: {} ms", now.elapsed().as_millis());

    // X^{data * 2^log_gap_out}
    let mut pt_ggsw: ScalarZnx<AlignedBuf, i64> = module.scalar_znx_alloc(module.n(), 1);
    pt_ggsw.at_mut(0, 0)[0] = data;
    let pt_ggsw_ref = ScalarZnx::from_data(pt_ggsw.data.as_slice(), pt_ggsw.n(), pt_ggsw.cols());

    for row in 0..res.dnum().as_usize() {
        for col in 0..res.rank().as_usize() + 1 {
            println!(
                "row:{row} col:{col} -> {}",
                res.noise_stats(module, row, col, &pt_ggsw_ref, &sk_glwe_prepared, &mut scratch.borrow())
                    .std()
                    .log2()
            )
        }
    }

    let mut ct_glwe: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&ggsw_infos);
    let mut pt_glwe: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
    pt_glwe.data_mut().at_mut(0, 0)[0] = 1 << (res_base2k - k_lwe_pt - 1);

    module.glwe_encrypt_sk(
        &mut ct_glwe,
        &pt_glwe,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let mut res_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&res);
    module.ggsw_prepare(&mut res_prepared, &res, &mut scratch.borrow());

    {
        module.glwe_external_product_assign(&mut ct_glwe, &res_prepared.to_backend_ref(), &mut scratch.borrow());
    }

    let mut pt_res: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
    glwe_decrypt_checked(module, &ct_glwe, &mut pt_res, &sk_glwe_prepared, &mut scratch.borrow());

    // Parameters are set such that the first limb should be noiseless.
    let mut pt_want: Vec<i64> = vec![0i64; module.n()];
    pt_want[0] = pt_glwe.data().at(0, 0)[0].wrapping_mul(data);
    println!("pt_res: {pt_res}");
    assert_eq!(pt_res.data().at(0, 0), pt_want);
}

/// Each refusal of the key encryption, on its full query poisoned and once one byte short, before any scratch write
/// or draw: an LWE secret of another dimension than the blind rotation key, a GLWE secret of another degree than the
/// blind rotation, automorphism and tensor keys, then of another rank than each key, an unset GLWE secret, an LWE
/// secret of a distribution other than binary, mismatched module degree or sub-key layouts. An automorphism key
/// with another Galois element than its entry's is refused by `read_from` before reading the key and by `write_to`
/// before any write.
pub fn test_circuit_bootstrapping_key_encrypt_sk_rejects_secret_shape<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + poulpy_hal::oep::HalModuleImpl,
    BRA: BlindRotationAlgo,
>(
    module: &poulpy_hal::layouts::Module<BE>,
) where
    poulpy_hal::layouts::Module<BE>: poulpy_hal::api::ModuleNew<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWESecretAlloc
        + LWESecretAlloc,
{
    let n = module.n();
    let half = poulpy_hal::layouts::Module::<BE>::new((n / 2) as u64);
    let wide = poulpy_hal::layouts::Module::<BE>::new((2 * n) as u64);
    let shaped = |n: [usize; 3], rank: [usize; 3]| CircuitBootstrappingKeyLayout {
        brk_layout: BlindRotationKeyLayout {
            n_glwe: n[0].into(),
            n_lwe: 8_usize.into(),
            base2k: 13_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            rank: rank[0].into(),
        },
        atk_layout: GLWEAutomorphismKeyLayout {
            n: n[1].into(),
            base2k: 11_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            rank: rank[1].into(),
            k_digit: 11_usize.into(),
        },
        tsk_layout: GLWETensorKeyLayout {
            n: n[2].into(),
            base2k: 12_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            k_digit: 12_usize.into(),
            rank: rank[2].into(),
        },
    };
    let layout = |n_brk: usize, n_atk: usize, n_tsk: usize| shaped([n_brk, n_atk, n_tsk], [1, 1, 1]);
    let mut source_xs = half.source([1u8; 32]);
    let mut sk_lwe = |n_lwe: usize, binary: bool| {
        let mut sk: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
        if binary {
            module.lwe_secret_fill_binary_block(&mut sk, 1, &mut source_xs);
        } else {
            module.lwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        }
        sk
    };
    let sk_unset: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1_usize.into());
    let mut sk_full: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1_usize.into());
    module.glwe_secret_fill_ternary_prob(&mut sk_full, 0.5, &mut half.source([4u8; 32]));
    let sk_half: GLWESecret<AlignedBuf, i64> = half.glwe_secret_alloc(1_usize.into());
    let refusals = [
        "the key count differs from the LWE secret dimension",
        "operand degrees differ",
        "the GLWE secret degree differs from the automorphism key's",
        "the GLWE secret degree differs from the tensor key's",
        "the GLWE secret rank differs from the key rank",
        "the GLWE secret rank differs from the tensor key's",
        "the GLWE secret rank differs from the automorphism key's",
        "glwe secret distribution is NONE (have you prepared the key?)",
        "invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)",
        "circuit_bootstrapping_key_encrypt_sk: insufficient scratch",
        "operand degrees differ",
        "blind rotation key layouts differ",
        "blind rotation key digit width differs from its radix",
        "invalid automorphism key element or layout",
    ];
    for (case, message) in refusals.into_iter().enumerate() {
        let infos = match case {
            2 => layout(n, n / 2, n),
            3 => layout(n, n, n / 2),
            4 => shaped([n; 3], [2, 1, 1]),
            5 => shaped([n; 3], [1, 1, 2]),
            6 => shaped([n; 3], [1, 2, 1]),
            _ => layout(n, n, n),
        };
        let sk_lwe = sk_lwe(if case == 0 { 9 } else { 8 }, case != 8);
        let sk_glwe = match case {
            1 => &sk_half,
            7 => &sk_unset,
            _ => &sk_full,
        };
        let mut res: CircuitBootstrappingKey<AlignedBuf, BRA, i64> = CircuitBootstrappingKey::alloc_from_infos(module, &infos);
        let module = if case == 10 { &wide } else { module };
        if case == 11 {
            let mut row = infos.brk_layout;
            row.k_aux = 19usize.into();
            res.brk.keys_mut()[3] = module.ggsw_alloc_from_infos(&row);
        }
        if case == 12 {
            let mut row = infos.brk_layout.ggsw_layout();
            row.k_digit = 12usize.into();
            for entry in res.brk.keys_mut() {
                *entry = module.ggsw_alloc_from_infos(&row);
            }
        }
        if case == 13 {
            let mut row = infos.atk_layout;
            row.k_aux = 19usize.into();
            let p = *res.atk.keys().max().unwrap();
            let key = res.atk.get_mut(&p).unwrap();
            *key = module.glwe_automorphism_key_alloc_from_infos(&row);
            key.set_p(p);
        }
        let bytes = |key: &CircuitBootstrappingKey<AlignedBuf, BRA, i64>| {
            let mut out = Vec::new();
            key.write_to(&mut out).unwrap();
            out
        };
        let before = bytes(&res);
        let mut source_xe = half.source([3u8; 32]);
        let mut source_xa = half.source([2u8; 32]);
        let query = module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&infos) - usize::from(case == 9);
        assert_refuses_before_scratch::<BE>(query, message, |s| {
            module.circuit_bootstrapping_key_encrypt_sk(&mut res, &sk_lwe, sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        assert!(bytes(&res) == before, "a refused key encryption changed its destination");
        assert!(
            source_xe.new_public_seed() == half.source([3u8; 32]).new_public_seed()
                && source_xa.new_public_seed() == half.source([2u8; 32]).new_public_seed(),
            "a refused key encryption drew from its sources"
        );
    }

    let mut key: CircuitBootstrappingKey<AlignedBuf, BRA, i64> =
        CircuitBootstrappingKey::alloc_from_infos(module, &layout(n, n, n));
    let mut gal_els: Vec<i64> = key.atk.keys().copied().collect();
    gal_els.sort_unstable();
    let (first, other) = (gal_els[0], gal_els[1]);
    let mut stream = Vec::new();
    key.write_to(&mut stream).unwrap();
    let mut brk = Vec::new();
    key.brk.write_to(&mut brk).unwrap();
    // The first entry's key opens after the blind rotation key, the entry count and the entry's Galois element.
    let at = brk.len() + 16;
    assert!(stream[at..at + 8] == first.to_le_bytes());
    stream[at..at + 8].copy_from_slice(&other.to_le_bytes());
    let err = key.read_from(&mut stream.as_slice()).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(key.atk[&first].p(), first);
    key.atk.get_mut(&first).unwrap().set_p(other);
    let mut out = Vec::new();
    assert_eq!(key.write_to(&mut out).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    assert!(out.is_empty());
}
