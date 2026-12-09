use itertools::Itertools;
use poulpy_core::test_suite::noise::glwe_decrypt_checked;
use poulpy_core::{
    GGSWEncryptSk, GLWEDecrypt, GLWEEncryptSk, Noise,
    api::GGSWPreparedFactory,
    layouts::{GGSW, GGSWAlloc, GGSWPrepared, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecretPrepared},
};
use poulpy_hal::AlignedBuf;
use poulpy_hal::layouts::{HostDataMut, HostDataRef};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, Module, ScalarZnx, ScratchOwned, ZnxViewMut},
    source::Source,
};
use rand::Rng;

use crate::test_suite::bdd_arithmetic::decrypt_checked;
use crate::test_suite::bdd_arithmetic::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext};
use crate::test_suite::parity::{assert_short_scratch_panics, snapshot_glwe};
use crate::{
    bdd_arithmetic::{FheUint, FheUintPrepared, GLWEBlindRetrieval, GLWEBlindRetriever, GLWECmux, GLWECswap},
    blind_rotation::BlindRotationAlgo,
};
use poulpy_core::layouts::prepared::GGSWPreparedToBackendRef;
use poulpy_core::test_suite::with_scratch;

/// Setup arena: the largest query of the encryptions, preparations and decryptions the tests below set up with.
fn setup_scratch<BE>(
    module: &Module<BE>,
    glwe_infos: &GLWELayout,
    ggsw_infos: &poulpy_core::layouts::GGSWLayout,
) -> ScratchOwned<BE>
where
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
{
    let ct = FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, glwe_infos);
    ScratchOwned::alloc(
        ct.encrypt_sk_tmp_bytes::<_, BE>(module)
            .max(ct.decrypt_tmp_bytes::<_, BE>(module))
            .max(module.glwe_encrypt_sk_tmp_bytes(glwe_infos))
            .max(module.ggsw_encrypt_sk_tmp_bytes(ggsw_infos))
            .max(module.ggsw_prepare_tmp_bytes(ggsw_infos))
            .max(crate::api::FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, ggsw_infos)),
    )
}

pub fn test_glwe_cmux_direct<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWECmux<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: poulpy_core::layouts::GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut scratch = setup_scratch(module, &glwe_infos, &ggsw_infos);

    let t: i64 = 11;
    let f: i64 = 37;
    let k_pt: usize = 8;

    for bit in [0_i64, 1_i64] {
        let mut pt_t: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        let mut pt_f: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        pt_t.encode_coeff_i64(t, k_pt.into(), 0);
        pt_f.encode_coeff_i64(f, k_pt.into(), 0);

        let mut ct_t = module.glwe_alloc_from_infos(&glwe_infos);
        let mut ct_f = module.glwe_alloc_from_infos(&glwe_infos);
        module.glwe_encrypt_sk(
            &mut ct_t,
            &pt_t,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.glwe_encrypt_sk(
            &mut ct_f,
            &pt_f,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        let mut s: GGSW<BE::OwnedBuf, BE::ZnxWord> = module.ggsw_alloc_from_infos(&ggsw_infos);
        let mut s_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&ggsw_infos);
        let mut pt_sel: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
        pt_sel.raw_mut()[0] = bit;
        module.ggsw_encrypt_sk(
            &mut s,
            &pt_sel,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.ggsw_prepare(&mut s_prepared, &s, &mut scratch.borrow());

        let mut ct_res = module.glwe_alloc_from_infos(&glwe_infos);
        let cmux_bytes = module.glwe_cmux_tmp_bytes(&ct_res, &ct_t, &s_prepared.to_backend_ref());
        let before = snapshot_glwe::<BE, _>(&ct_res);
        assert_short_scratch_panics::<BE, _>(cmux_bytes, "glwe_cmux: insufficient scratch", |s| {
            module.glwe_cmux(&mut ct_res, &ct_t, &ct_f, &s_prepared.to_backend_ref(), s)
        });
        assert_eq!(before, snapshot_glwe::<BE, _>(&ct_res));
        with_scratch::<BE, _>(cmux_bytes, |s| {
            module.glwe_cmux(&mut ct_res, &ct_t, &ct_f, &s_prepared.to_backend_ref(), s)
        });

        let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        glwe_decrypt_checked(module, &ct_res, &mut pt_have, sk, &mut scratch.borrow());

        let want = if bit == 0 { f } else { t };
        assert_eq!(want, pt_have.decode_coeff_i64(k_pt.into(), 0));
    }
}

pub fn test_glwe_cswap_assign_direct<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWECswap<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: poulpy_core::layouts::GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut scratch = setup_scratch(module, &glwe_infos, &ggsw_infos);

    let a: i64 = 19;
    let b: i64 = 53;
    let k_pt: usize = 8;

    for bit in [0_i64, 1_i64] {
        let mut pt_a: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        let mut pt_b: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        pt_a.encode_coeff_i64(a, k_pt.into(), 0);
        pt_b.encode_coeff_i64(b, k_pt.into(), 0);

        let mut ct_a = module.glwe_alloc_from_infos(&glwe_infos);
        let mut ct_b = module.glwe_alloc_from_infos(&glwe_infos);
        module.glwe_encrypt_sk(
            &mut ct_a,
            &pt_a,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.glwe_encrypt_sk(
            &mut ct_b,
            &pt_b,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        let mut s: GGSW<BE::OwnedBuf, BE::ZnxWord> = module.ggsw_alloc_from_infos(&ggsw_infos);
        let mut s_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&ggsw_infos);
        let mut pt_sel: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
        pt_sel.raw_mut()[0] = bit;
        module.ggsw_encrypt_sk(
            &mut s,
            &pt_sel,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.ggsw_prepare(&mut s_prepared, &s, &mut scratch.borrow());

        let cswap_bytes = module.glwe_cswap_assign_tmp_bytes(&ct_a, &ct_b, &s_prepared.to_backend_ref());
        let before = (snapshot_glwe::<BE, _>(&ct_a), snapshot_glwe::<BE, _>(&ct_b));
        assert_short_scratch_panics::<BE, _>(cswap_bytes, "glwe_cswap_assign: insufficient scratch", |s| {
            module.glwe_cswap_assign(&mut ct_a, &mut ct_b, &s_prepared.to_backend_ref(), s)
        });
        assert_eq!(before, (snapshot_glwe::<BE, _>(&ct_a), snapshot_glwe::<BE, _>(&ct_b)));
        with_scratch::<BE, _>(cswap_bytes, |s| {
            module.glwe_cswap_assign(&mut ct_a, &mut ct_b, &s_prepared.to_backend_ref(), s)
        });

        let mut pt_a_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        let mut pt_b_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        glwe_decrypt_checked(module, &ct_a, &mut pt_a_have, sk, &mut scratch.borrow());
        glwe_decrypt_checked(module, &ct_b, &mut pt_b_have, sk, &mut scratch.borrow());

        let (a_want, b_want) = if bit == 0 { (a, b) } else { (b, a) };
        assert_eq!(a_want, pt_a_have.decode_coeff_i64(k_pt.into(), 0));
        assert_eq!(b_want, pt_b_have.decode_coeff_i64(k_pt.into(), 0));
    }
}

pub fn test_fhe_uint_swap<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWECswap<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: poulpy_core::layouts::GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut scratch = setup_scratch(module, &glwe_infos, &ggsw_infos);

    let mut s: GGSW<BE::OwnedBuf, BE::ZnxWord> = module.ggsw_alloc_from_infos(&ggsw_infos);
    let mut s_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&ggsw_infos);

    let a: u32 = source_xa.next_u32();
    let b: u32 = source_xa.next_u32();

    for bit in [0, 1] {
        let mut a_enc: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> =
            FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, &glwe_infos);
        let mut b_enc: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> =
            FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, &glwe_infos);

        a_enc.encrypt_sk(module, a, sk, &mut source_xe, &mut source_xa, &mut scratch.borrow());

        b_enc.encrypt_sk(module, b, sk, &mut source_xe, &mut source_xa, &mut scratch.borrow());

        let mut pt: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
        pt.raw_mut()[0] = bit;
        module.ggsw_encrypt_sk(
            &mut s,
            &pt,
            sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.ggsw_prepare(&mut s_prepared, &s, &mut scratch.borrow());

        let cswap_bytes = module.glwe_cswap_assign_tmp_bytes(&a_enc, &b_enc, &s_prepared.to_backend_ref());
        with_scratch::<BE, _>(cswap_bytes, |s| {
            module.glwe_cswap_assign(&mut a_enc, &mut b_enc, &s_prepared.to_backend_ref(), s)
        });

        let (a_want, b_want) = if bit == 0 { (a, b) } else { (b, a) };

        assert_eq!(a_want, decrypt_checked(module, &a_enc, sk));
        assert_eq!(b_want, decrypt_checked(module, &b_enc, sk));
    }
}

pub fn test_glwe_blind_retrieval_stateful_assign<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + poulpy_core::GLWEZero<BE>
        + GLWEBlindRetrieval<BE>
        + GLWECmux<BE>
        + poulpy_core::GLWECopy<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: poulpy_core::layouts::GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut scratch = setup_scratch(module, &glwe_infos, &ggsw_infos);

    let data: Vec<u32> = (0..32).map(|i| i as u32).collect_vec();

    let mut data_enc: Vec<FheUint<BE::OwnedBuf, u32, BE::ZnxWord>> = (0..data.len())
        .map(|i| {
            let mut ct: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> =
                FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, &glwe_infos);
            ct.encrypt_sk(module, data[i], sk, &mut source_xe, &mut source_xa, &mut scratch.borrow());
            ct
        })
        .collect_vec();

    for idx in 0..data.len() as u32 {
        let mut idx_enc = FheUintPrepared::alloc_from_infos(module, &ggsw_infos);
        idx_enc.encrypt_sk(module, idx, sk, &mut source_xe, &mut source_xa, &mut scratch.borrow());

        let retrieval_bytes = module.glwe_blind_retrieval_tmp_bytes(&glwe_infos, &ggsw_infos);
        with_scratch::<BE, _>(retrieval_bytes, |s| {
            module.glwe_blind_retrieval_stateful_assign(0, 5, &mut data_enc, &idx_enc, s)
        });

        assert_eq!(data[idx as usize], decrypt_checked(module, &data_enc[0], sk));

        with_scratch::<BE, _>(retrieval_bytes, |s| {
            module.glwe_blind_retrieval_stateful_rev_assign(0, 5, &mut data_enc, &idx_enc, s)
        });

        for i in 0..data.len() {
            assert_eq!(data[i], decrypt_checked(module, &data_enc[i], sk))
        }
    }
}

pub fn test_glwe_blind_retriever<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + poulpy_core::GLWEZero<BE>
        + GLWEBlindRetrieval<BE>
        + GLWECmux<BE>
        + poulpy_core::GLWECopy<BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>,
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: poulpy_core::layouts::GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut scratch = setup_scratch(module, &glwe_infos, &ggsw_infos);

    let data: Vec<u32> = (0..25).map(|i| i as u32).collect_vec();

    let data_enc: Vec<FheUint<BE::OwnedBuf, u32, BE::ZnxWord>> = (0..data.len())
        .map(|i| {
            let mut ct: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> =
                FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, &glwe_infos);
            ct.encrypt_sk(module, data[i], sk, &mut source_xe, &mut source_xa, &mut scratch.borrow());
            ct
        })
        .collect_vec();

    let mut retriever: GLWEBlindRetriever<BE::OwnedBuf, BE::ZnxWord> = GLWEBlindRetriever::alloc(module, &glwe_infos, data.len());
    for idx in 0..data.len() as u32 {
        let offset = 2;
        let mut idx_enc: FheUintPrepared<BE::OwnedBuf, u32, BE> = FheUintPrepared::alloc_from_infos(module, &ggsw_infos);
        idx_enc.encrypt_sk(
            module,
            idx << offset,
            sk,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        let mut res: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> = FheUint::alloc_from_infos(module, &glwe_infos);
        let retrieve_bytes = GLWEBlindRetriever::<BE::OwnedBuf, BE::ZnxWord>::retrieve_tmp_bytes(module, &res, &ggsw_infos);
        with_scratch::<BE, _>(retrieve_bytes, |s| {
            retriever.retrieve(module, &mut res, &data_enc, &idx_enc, offset, s)
        });

        assert_eq!(data[idx as usize], decrypt_checked(module, &res, sk));
    }
}
