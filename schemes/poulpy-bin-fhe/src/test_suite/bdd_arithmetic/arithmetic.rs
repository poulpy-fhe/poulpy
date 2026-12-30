use super::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext, decrypt_checked};
use crate::{
    api::{
        BDDCircuitExecute1WTo1W, BDDCircuitExecute2WTo1W, CircuitBootstrappingExecute, FheUintAdd, FheUintAnd, FheUintIdentity,
        FheUintOr, FheUintPrepare, FheUintPreparedEncryptSk, FheUintSll, FheUintSlt, FheUintSltu, FheUintSra, FheUintSrl,
        FheUintSub, FheUintXor,
    },
    bootstrapping::BlindRotationAlgo,
    circuits,
    encoding::{FromBits, ToBits, UnsignedInteger},
    layouts::{FheUint, FheUintPrepared, FheUintPreparedFactory},
    test_suite::parity::{assert_short_scratch_panics, snapshot_glwe, snapshot_prepared_bits},
};
use paste::paste;
use poulpy_core::{GLWEDecrypt, GLWEEncryptSk, GLWENoise, test_suite::with_scratch};
use poulpy_hal::{
    api::ModuleNew,
    layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module, ScratchArena, ZnxViewMut},
};
use rand::Rng;
use std::fmt::Debug;

type PreparedWord<BE, T> = FheUintPrepared<<BE as Backend>::OwnedBuf, T, BE>;

pub(super) fn check_scratch<BE: Backend<ZnxWord = i64, OwnedBuf: HostDataMut>, T: UnsignedInteger, const N: usize>(
    res: &mut FheUint<BE::OwnedBuf, T, i64>,
    inputs: [&PreparedWord<BE, T>; N],
    bytes: usize,
    run: impl Fn(&mut FheUint<BE::OwnedBuf, T, i64>, &mut ScratchArena<'_, BE>),
) {
    res.bits.data_mut().raw_mut().fill(1);
    let snapshot = || inputs.map(|word| snapshot_prepared_bits(&word.bits));
    let inputs_before = snapshot();
    let before = snapshot_glwe::<BE, _>(res);
    let message = if N == 1 {
        "bdd_circuit_execute_1w_to_1w: insufficient scratch"
    } else {
        "bdd_circuit_execute_2w_to_1w: insufficient scratch"
    };
    assert_short_scratch_panics::<BE, _>(bytes, message, |s| run(res, s));
    assert_eq!(before, snapshot_glwe::<BE, _>(res));
    assert!(inputs_before == snapshot());
    with_scratch::<BE, _>(bytes, |s| run(res, s));
    assert!(inputs_before == snapshot());
}

fn operands<BRA, BE, T: UnsignedInteger + ToBits>(ctx: &TestContext<BRA, BE>, values: [T; 2]) -> [PreparedWord<BE, T>; 2]
where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    Module<BE>: ModuleNew<BE> + FheUintPreparedFactory<T, BE> + FheUintPreparedEncryptSk<T, BE>,
{
    let module = &ctx.module;
    let mut source_xa = module.source([2; 32]);
    let mut source_xe = module.source([3; 32]);
    let bytes = module.fhe_uint_prepared_encrypt_sk_tmp_bytes(&TEST_GGSW_INFOS);
    values.map(|value| {
        let mut prepared = FheUintPrepared::alloc_from_infos(module, &TEST_GGSW_INFOS);
        with_scratch::<BE, _>(bytes, |s| {
            prepared.encrypt_sk(module, value, &ctx.sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        prepared
    })
}

/// Checks integer identity, both workspace queries and the parallel packing result.
pub fn test_bdd_identity<BRA, BE>(ctx: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    Module<BE>: ModuleNew<BE>
        + FheUintPreparedFactory<u32, BE>
        + FheUintPrepare<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + BDDCircuitExecute1WTo1W<BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>,
{
    check_identity(ctx, 0xa53c_f00d_u32);
}

fn check_identity<BRA, BE, T>(ctx: &TestContext<BRA, BE>, value: T)
where
    T: UnsignedInteger + ToBits + FromBits + Eq + Debug,
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    FheUint<BE::OwnedBuf, T, i64>: FheUintIdentity<T, BE>,
    Module<BE>: ModuleNew<BE>
        + FheUintPreparedFactory<T, BE>
        + FheUintPrepare<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + BDDCircuitExecute1WTo1W<BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>,
{
    let module = &ctx.module;
    let keys = &ctx.bdd_key;
    let mut packed = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
    with_scratch::<BE, _>(packed.encrypt_sk_tmp_bytes(module), |s| {
        packed.encrypt_sk(
            module,
            value,
            &ctx.sk_glwe,
            &mut module.source([3; 32]),
            &mut module.source([2; 32]),
            s,
        )
    });
    let plan = keys.cbt.prepare_to_constant(module, 1, 1, &TEST_GGSW_INFOS);
    let mut word = FheUintPrepared::alloc_from_infos(module, &TEST_GGSW_INFOS);
    let bytes = module.fhe_uint_prepare_tmp_bytes(plan.block_size(), 1, &word, &packed, keys);
    with_scratch::<BE, _>(bytes, |s| word.prepare_with_plan(module, &packed, &plan, keys, s));
    let mut res = FheUint::<_, T, i64>::alloc_from_infos(module, &TEST_GLWE_INFOS);
    let bytes = res.identity_tmp_bytes(module, &res, &word, keys);
    check_scratch(&mut res, [&word], bytes, |out, s| out.identity(module, &word, keys, s));
    assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), value);
    let serial = snapshot_glwe::<BE, _>(&res);
    let threads = 4;
    let bytes = res.identity_multi_thread_tmp_bytes(module, threads, &res, &word, keys);
    check_scratch(&mut res, [&word], bytes, |out, s| {
        out.identity_multi_thread(module, threads, &word, keys, s)
    });
    assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), value);
    assert_eq!(serial, snapshot_glwe::<BE, _>(&res));
}

macro_rules! check_shift {
    ($ctx:ident, $op:ident, $left:ident, $right:ident, $expected:expr) => {
        check_shift!($ctx, $op, u32, $left, $right, $expected)
    };
    ($ctx:ident, $op:ident, $ty:ident, $left:ident, $right:ident, $expected:expr) => {{
        paste! {
            let actual = check_binary!($ctx, $op, $left, $right, $expected);
            let module = &$ctx.module;
            let key = &$ctx.bdd_key;
            let circuit = &circuits::$ty::[<$op _codegen>]::OUTPUT_CIRCUITS;
            let mut reference = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
            let bytes = module.bdd_circuit_execute_2w_to_1w_tmp_bytes::<_, $ty, _, _, _, _>(
                &reference, &$left, &$right, circuit, key,
            );
            with_scratch::<BE, _>(bytes, |s| {
                module.bdd_circuit_execute_2w_to_1w(&mut reference, &$left, &$right, circuit, key, s)
            });
            assert_eq!(snapshot_glwe::<BE, _>(&actual), snapshot_glwe::<BE, _>(&reference));
        }
    }};
}

macro_rules! check_binary {
    ($ctx:ident, $op:ident, $left:ident, $right:ident, $expected:expr) => {{
        paste! {
            let module = &$ctx.module;
            let keys = &$ctx.bdd_key;
            let mut res = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
            let inputs = [&$left, &$right];
            let bytes = res.[<$op _tmp_bytes>](module, &res, &$left, &$right, keys);
            check_scratch(&mut res, inputs, bytes, |out, s| out.$op(module, &$left, &$right, keys, s));
            assert_eq!(decrypt_checked(module, &res, &$ctx.sk_glwe), $expected);
            let serial = snapshot_glwe::<BE, _>(&res);
            let threads = 4;
            let bytes = res.[<$op _multi_thread_tmp_bytes>](module, threads, &res, &$left, &$right, keys);
            check_scratch(&mut res, inputs, bytes, |out, s| {
                out.[<$op _multi_thread>](module, threads, &$left, &$right, keys, s)
            });
            assert_eq!(decrypt_checked(module, &res, &$ctx.sk_glwe), $expected);
            assert_eq!(serial, snapshot_glwe::<BE, _>(&res));
            res
        }
    }};
}

macro_rules! word_test {
    ($check:ident, $op:ident, |$a:ident, $b:ident| $expected:expr) => {
        paste! {
            pub fn [<test_bdd_ $op>]<BRA, BE>(ctx: &TestContext<BRA, BE>)
            where
                BRA: BlindRotationAlgo,
                BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
                Module<BE>: ModuleNew<BE> + FheUintPreparedFactory<u32, BE> + FheUintPreparedEncryptSk<u32, BE>
                    + BDDCircuitExecute2WTo1W<BE> + GLWEDecrypt<BE>,
            {
                let mut source = ctx.module.source([6; 32]);
                let $a = source.next_u32();
                let $b = source.next_u32();
                let [left, right] = operands(ctx, [$a, $b]);
                $check!(ctx, $op, left, right, $expected);
            }
        }
    };
}

word_test!(check_binary, add, |a, b| a.wrapping_add(b));
word_test!(check_binary, sub, |a, b| a.wrapping_sub(b));
word_test!(check_binary, and, |a, b| a & b);
word_test!(check_binary, or, |a, b| a | b);
word_test!(check_binary, xor, |a, b| a ^ b);
word_test!(check_binary, slt, |a, b| ((a as i32) < (b as i32)) as u32);
word_test!(check_binary, sltu, |a, b| (a < b) as u32);
word_test!(check_shift, sll, |a, b| a.wrapping_shl(b));
word_test!(check_shift, srl, |a, b| a.wrapping_shr(b));
word_test!(check_shift, sra, |a, b| (a as i32).wrapping_shr(b) as u32);

macro_rules! width_test {
    ($ty:ident, $signed:ident) => {
        paste! {
            /// Exercises all integer operations on encrypted inputs with the high bit set in the left operand.
            pub fn [<test_bdd_ $ty>]<BRA, BE>(ctx: &TestContext<BRA, BE>)
            where
                BRA: BlindRotationAlgo,
                BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
                for<'a> BE::BufRef<'a>: HostDataRef,
                for<'a> BE::BufMut<'a>: HostDataMut,
                Module<BE>: ModuleNew<BE> + FheUintPreparedFactory<$ty, BE> + FheUintPreparedEncryptSk<$ty, BE>
                    + FheUintPrepare<BRA, BE> + CircuitBootstrappingExecute<BRA, BE>
                    + BDDCircuitExecute1WTo1W<BE> + BDDCircuitExecute2WTo1W<BE>
                    + GLWEEncryptSk<BE> + GLWEDecrypt<BE> + GLWENoise<BE>,
            {
                let a = 0xa53c_f00d_90ab_cdef_81d5_e836_f4aa_c397_u128 as $ty;
                let b = ($ty::MAX >> 1) - 2;
                check_identity(ctx, a);
                let [left, right] = operands(ctx, [a, b]);
                check_binary!(ctx, add, left, right, a.wrapping_add(b));
                check_binary!(ctx, sub, right, left, b.wrapping_sub(a));
                check_binary!(ctx, and, left, right, a & b);
                check_binary!(ctx, or, left, right, a | b);
                let xor = check_binary!(ctx, xor, left, right, a ^ b);
                let bytes = ctx.module.glwe_noise_tmp_bytes(&xor);
                with_scratch::<BE, _>(bytes, |s| {
                    let stats = xor.noise_stats(&ctx.module, a ^ b, &ctx.sk_glwe, s);
                    assert!(stats.max() < 0.125);
                });
                check_binary!(ctx, slt, left, right, ((a as $signed) < (b as $signed)) as $ty);
                check_binary!(ctx, sltu, left, right, (a < b) as $ty);
                check_shift!(ctx, sll, $ty, left, right, a.wrapping_shl(b as u32));
                check_shift!(ctx, srl, $ty, left, right, a.wrapping_shr(b as u32));
                check_shift!(ctx, sra, $ty, left, right, (a as $signed).wrapping_shr(b as u32) as $ty);
            }
        }
    };
}

width_test!(u8, i8);
width_test!(u16, i16);
width_test!(u64, i64);
width_test!(u128, i128);
