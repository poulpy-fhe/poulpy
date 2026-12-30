use super::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext, decrypt_checked};
use crate::{
    api::{
        BDDCircuitExecute2WTo1W, FheUintAdd, FheUintAnd, FheUintOr, FheUintPreparedEncryptSk, FheUintSll, FheUintSlt,
        FheUintSltu, FheUintSra, FheUintSrl, FheUintSub, FheUintXor,
    },
    bootstrapping::BlindRotationAlgo,
    layouts::{FheUint, FheUintPrepared, FheUintPreparedFactory},
    test_suite::parity::{assert_short_scratch_panics, snapshot_glwe, snapshot_prepared_bits},
};
use paste::paste;
use poulpy_core::{GLWEDecrypt, test_suite::with_scratch};
use poulpy_hal::{
    api::ModuleNew,
    layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module, ScratchArena, ZnxViewMut},
};
use rand::Rng;

type PreparedWord<BE> = FheUintPrepared<<BE as Backend>::OwnedBuf, u32, BE>;

pub(super) fn check_scratch<BE: Backend<ZnxWord = i64, OwnedBuf: HostDataMut>>(
    res: &mut FheUint<BE::OwnedBuf, u32, i64>,
    inputs: [&PreparedWord<BE>; 2],
    bytes: usize,
    run: impl Fn(&mut FheUint<BE::OwnedBuf, u32, i64>, &mut ScratchArena<'_, BE>),
) {
    res.bits.data_mut().raw_mut().fill(1);
    let snapshot = || inputs.map(|word| snapshot_prepared_bits(&word.bits));
    let inputs_before = snapshot();
    let before = snapshot_glwe::<BE, _>(res);
    assert_short_scratch_panics::<BE, _>(bytes, "bdd_circuit_execute_2w_to_1w: insufficient scratch", |s| run(res, s));
    assert_eq!(before, snapshot_glwe::<BE, _>(res));
    assert!(inputs_before == snapshot());
    with_scratch::<BE, _>(bytes, |s| run(res, s));
    assert!(inputs_before == snapshot());
}

fn operands<BRA, BE>(ctx: &TestContext<BRA, BE>, shift: bool) -> [(u32, PreparedWord<BE>); 2]
where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    Module<BE>: ModuleNew<BE> + FheUintPreparedFactory<u32, BE> + FheUintPreparedEncryptSk<u32, BE>,
{
    let module = &ctx.module;
    let mut source = module.source([6; 32]);
    let mut source_xa = module.source([2; 32]);
    let mut source_xe = module.source([3; 32]);
    let a = source.next_u32();
    let b = source.next_u32();
    let bytes = module.fhe_uint_prepared_encrypt_sk_tmp_bytes(&TEST_GGSW_INFOS);
    [a, if shift { b & 15 } else { b }].map(|value| {
        let mut prepared = FheUintPrepared::alloc_from_infos(module, &TEST_GGSW_INFOS);
        with_scratch::<BE, _>(bytes, |s| {
            prepared.encrypt_sk(module, value, &ctx.sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        (value, prepared)
    })
}

macro_rules! word_test {
    ($op:ident, |$a:ident, $b:ident| $expected:expr, $shift:expr) => {
        paste! {
            pub fn [<test_bdd_ $op>]<BRA, BE>(ctx: &TestContext<BRA, BE>)
            where
                BRA: BlindRotationAlgo,
                BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
                Module<BE>: ModuleNew<BE> + FheUintPreparedFactory<u32, BE> + FheUintPreparedEncryptSk<u32, BE>
                    + BDDCircuitExecute2WTo1W<BE> + GLWEDecrypt<BE>,
            {
                let module = &ctx.module;
                let keys = &ctx.bdd_key;
                let [($a, left), ($b, right)] = operands(ctx, $shift);
                let mut res = FheUint::<_, u32, i64>::alloc_from_infos(module, &TEST_GLWE_INFOS);
                let inputs = [&left, &right];
                let bytes = res.[<$op _tmp_bytes>](module, &res, &left, &right, keys);
                check_scratch(&mut res, inputs, bytes, |out, s| out.$op(module, &left, &right, keys, s));
                assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), $expected);
                let serial = snapshot_glwe::<BE, _>(&res);

                let threads = 4;
                let bytes = res.[<$op _multi_thread_tmp_bytes>](module, threads, &res, &left, &right, keys);
                check_scratch(&mut res, inputs, bytes, |out, s| {
                    out.[<$op _multi_thread>](module, threads, &left, &right, keys, s)
                });
                assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), $expected);
                assert_eq!(serial, snapshot_glwe::<BE, _>(&res));
            }
        }
    };
}

word_test!(add, |a, b| a.wrapping_add(b), false);
word_test!(sub, |a, b| a.wrapping_sub(b), false);
word_test!(and, |a, b| a & b, false);
word_test!(or, |a, b| a | b, false);
word_test!(xor, |a, b| a ^ b, false);
word_test!(slt, |a, b| ((a as i32) < (b as i32)) as u32, false);
word_test!(sltu, |a, b| (a < b) as u32, false);
word_test!(sll, |a, b| a.wrapping_shl(b), true);
word_test!(srl, |a, b| a >> b, true);
word_test!(sra, |a, b| ((a as i32) >> b) as u32, true);
