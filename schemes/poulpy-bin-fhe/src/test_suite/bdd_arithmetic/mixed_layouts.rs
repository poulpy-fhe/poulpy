use super::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext, arithmetic::check_scratch, decrypt_checked};
use crate::{
    api::{BDDCircuitExecute2WTo1W, FheUintAdd, FheUintPreparedEncryptSk, FheUintRotl, FheUintSltu, FheUintSra, FheUintSub},
    bootstrapping::BlindRotationAlgo,
    layouts::{FheUint, FheUintPrepared, FheUintPreparedFactory},
    test_suite::parity::{ParityBackend, fixture_glwe},
};
use poulpy_core::{
    GLWEDecrypt,
    layouts::{Base2K, GGSWInfos, GGSWLayout, GLWELayout, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module};
use std::marker::PhantomData;

/// Checks two-word circuits in both orders across a selector limb boundary.
pub fn test_bdd_mixed_layouts<BRA, BE>(ctx: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend + ParityBackend,
    Module<BE>:
        GLWEDecrypt<BE> + FheUintPreparedFactory<u32, BE> + FheUintPreparedEncryptSk<u32, BE> + BDDCircuitExecute2WTo1W<BE>,
{
    let module = &ctx.module;
    let key = &ctx.bdd_key;
    let glwe = GLWELayout {
        base2k: Base2K(15),
        ..TEST_GLWE_INFOS
    };
    let small = GGSWLayout {
        base2k: Base2K(15),
        k_digit: TorusPrecision(15),
        k_aux: TorusPrecision(15),
        ..TEST_GGSW_INFOS
    };
    let large = GGSWLayout {
        k_aux: TorusPrecision(16),
        ..small
    };
    let mut xe = module.source([13; 32]);
    let mut xa = module.source([14; 32]);
    let mut encrypt = |value, layout: &GGSWLayout| {
        let mut word = FheUintPrepared::<_, u32, BE>::alloc_from_infos(module, layout);
        let bytes = FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, layout);
        with_scratch::<BE, _>(bytes, |s| word.encrypt_sk(module, value, &ctx.sk_glwe, &mut xe, &mut xa, s));
        word
    };
    let (x, y) = (u32::MAX - 1, 7u32);
    let a = encrypt(x, &small);
    let b = encrypt(y, &large);
    let mut res = FheUint::<_, u32, i64> {
        bits: fixture_glwe(module, &glwe, 15),
        _phantom: PhantomData,
    };
    let threads = 4;
    for (a, b, x, y) in [(&a, &b, x, y), (&b, &a, y, x)] {
        let (left, right) = (a.ggsw_layout(), b.ggsw_layout());
        let add_bytes = res.add_multi_thread_tmp_bytes(module, threads, &glwe, &left, &right, key);
        check_scratch(&mut res, [a, b], add_bytes, |res, s| {
            res.add_multi_thread(module, threads, a, b, key, s)
        });
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), x.wrapping_add(y));

        let sub_bytes = res.sub_tmp_bytes(module, &glwe, &left, &right, key);
        check_scratch(&mut res, [a, b], sub_bytes, |res, s| res.sub(module, a, b, key, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), x.wrapping_sub(y));

        let sltu_bytes = res.sltu_tmp_bytes(module, &glwe, &left, &right, key);
        check_scratch(&mut res, [a, b], sltu_bytes, |res, s| res.sltu(module, a, b, key, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), u32::from(x < y));

        let rotl_bytes = res.rotl_multi_thread_tmp_bytes(module, threads, &glwe, &left, &right, key);
        check_scratch(&mut res, [a, b], rotl_bytes, |res, s| {
            res.rotl_multi_thread(module, threads, a, b, key, s)
        });
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), x.rotate_left(y));

        let sra_bytes = res.sra_multi_thread_tmp_bytes(module, threads, &glwe, &left, &right, key);
        check_scratch(&mut res, [a, b], sra_bytes, |res, s| {
            res.sra_multi_thread(module, threads, a, b, key, s)
        });
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), (x as i32).wrapping_shr(y) as u32);
    }
}
