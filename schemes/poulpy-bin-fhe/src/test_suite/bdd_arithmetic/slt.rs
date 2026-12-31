use poulpy_core::{
    GGSWNoise, GLWEDecrypt, GLWEEncryptSk, GLWENoise,
    api::GLWESecretPreparedFactory,
    layouts::{GGSWLayout, GLWELayout, prepared::GLWESecretPrepared},
};
use poulpy_hal::layouts::{HostDataMut, HostDataRef};
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, Module, ScratchOwned},
    source::Source,
};
use rand::Rng;

use crate::test_suite::bdd_arithmetic::decrypt_checked;
use crate::test_suite::bdd_arithmetic::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext};
use crate::{
    bdd_arithmetic::{
        BDDCircuitExecute2WTo1W, BDDKeyEncryptSk, BDDKeyPrepared, BDDKeyPreparedFactory, FheUint, FheUintPrepare,
        FheUintPrepareDebug, FheUintPrepared, FheUintPreparedEncryptSk, FheUintPreparedFactory, FheUintSlt,
    },
    blind_rotation::BlindRotationAlgo,
};
use poulpy_core::test_suite::with_scratch;

pub fn test_bdd_slt<BRA: BlindRotationAlgo, BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend>(
    test_context: &TestContext<BRA, BE>,
) where
    Module<BE>: ModuleNew<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + GLWENoise<BE>
        + FheUintPreparedFactory<u32, BE>
        + FheUintPreparedEncryptSk<u32, BE>
        + FheUintPrepareDebug<BRA, u32, BE>
        + BDDKeyEncryptSk<BRA, BE>
        + BDDKeyPreparedFactory<BRA, BE>
        + GGSWNoise<BE>
        + FheUintPrepare<BRA, BE>
        + BDDCircuitExecute2WTo1W<BE>
        + GLWEEncryptSk<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let glwe_infos: GLWELayout = TEST_GLWE_INFOS;
    let ggsw_infos: GGSWLayout = TEST_GGSW_INFOS;

    let module: &Module<BE> = &test_context.module;
    let sk_glwe_prep: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;
    let bdd_key_prepared: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE> = &test_context.bdd_key;

    let mut source: Source = module.source([6u8; 32]);
    let mut source_xa: Source = module.source([2u8; 32]);
    let mut source_xe: Source = module.source([3u8; 32]);

    let mut res: FheUint<BE::OwnedBuf, u32, BE::ZnxWord> =
        FheUint::<BE::OwnedBuf, u32, i64>::alloc_from_infos(module, &glwe_infos);
    let mut a_enc_prep: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::<BE::OwnedBuf, u32, BE>::alloc_from_infos(module, &ggsw_infos);
    let mut b_enc_prep: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::<BE::OwnedBuf, u32, BE>::alloc_from_infos(module, &ggsw_infos);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, &ggsw_infos)
            .max(res.decrypt_tmp_bytes::<_, BE>(module)),
    );

    let a: u32 = source.next_u32();
    let b: u32 = source.next_u32();

    source.fill_bytes(scratch.data.as_mut());
    a_enc_prep.encrypt_sk(module, a, sk_glwe_prep, &mut source_xe, &mut source_xa, &mut scratch.borrow());
    source.fill_bytes(scratch.data.as_mut());
    b_enc_prep.encrypt_sk(module, b, sk_glwe_prep, &mut source_xe, &mut source_xa, &mut scratch.borrow());

    // d + a
    let op_bytes = res.slt_tmp_bytes(module, &glwe_infos, &ggsw_infos, &ggsw_infos, bdd_key_prepared);
    with_scratch::<BE, _>(op_bytes, |s| res.slt(module, &a_enc_prep, &b_enc_prep, bdd_key_prepared, s));

    assert_eq!(decrypt_checked(module, &res, sk_glwe_prep), ((a as i32) < (b as i32)) as u32);
}
