use super::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext, decrypt_checked};
use crate::{
    bdd_arithmetic::{
        BDDCircuitExecute2WTo1W, FheUint, FheUintAdd, FheUintPrepared, FheUintPreparedEncryptSk, FheUintPreparedFactory,
        FheUintSltu, FheUintSub,
    },
    blind_rotation::BlindRotationAlgo,
    test_suite::parity::{assert_short_scratch_panics, snapshot_glwe},
};
use poulpy_core::{
    GLWEDecrypt,
    layouts::{Base2K, GGSWLayout, GLWELayout, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module};

/// Checks two-word circuits in both orders across a selector limb boundary.
pub fn test_bdd_mixed_layouts<BRA, BE>(ctx: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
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
    let mut res = FheUint::<_, u32, i64>::alloc_from_infos(module, &glwe);
    let threads = 4;
    let layouts = [&small, &large];
    let [add_a, add_b] = layouts.map(|g| res.add_multi_thread_tmp_bytes(module, threads, &glwe, g, key));
    let [sub_a, sub_b] = layouts.map(|g| res.sub_tmp_bytes(module, &glwe, g, key));
    let [sltu_a, sltu_b] = layouts.map(|g| res.sltu_tmp_bytes(module, &glwe, g, key));
    let add_bytes = add_a.max(add_b);
    for (a, b, x, y) in [(&a, &b, x, y), (&b, &a, y, x)] {
        let before = snapshot_glwe::<BE, _>(&res);
        assert_short_scratch_panics::<BE, _>(add_bytes, "bdd_circuit_execute_2w_to_1w: insufficient scratch", |s| {
            res.add_multi_thread(module, threads, a, b, key, s)
        });
        assert_eq!(before, snapshot_glwe::<BE, _>(&res));
        with_scratch::<BE, _>(add_bytes, |s| res.add_multi_thread(module, threads, a, b, key, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), x.wrapping_add(y));
        with_scratch::<BE, _>(sub_a.max(sub_b), |s| res.sub(module, a, b, key, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), x.wrapping_sub(y));
        with_scratch::<BE, _>(sltu_a.max(sltu_b), |s| res.sltu(module, a, b, key, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), u32::from(x < y));
    }
}
