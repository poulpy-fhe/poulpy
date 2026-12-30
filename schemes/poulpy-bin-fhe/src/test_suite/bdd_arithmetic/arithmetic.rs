use super::{TEST_GGSW_INFOS, TEST_GLWE_INFOS, TestContext, decrypt_checked};
use crate::{
    api::{
        BDDCircuitExecute1WTo1W, BDDCircuitExecute2WTo1W, CircuitBootstrappingExecute, FheUintAdd, FheUintAnd, FheUintDiv,
        FheUintDivu, FheUintEq, FheUintIdentity, FheUintMax, FheUintMaxu, FheUintMin, FheUintMinu, FheUintMul, FheUintNe,
        FheUintNeg, FheUintNot, FheUintOr, FheUintPrepare, FheUintPreparedEncryptSk, FheUintRotl, FheUintRotr, FheUintSelect,
        FheUintSge, FheUintSgeu, FheUintSgt, FheUintSgtu, FheUintSle, FheUintSleu, FheUintSll, FheUintSlt, FheUintSltu,
        FheUintSra, FheUintSrl, FheUintSub, FheUintXor, GLWECmux,
    },
    bootstrapping::BlindRotationAlgo,
    circuits,
    encoding::{FromBits, ToBits, UnsignedInteger},
    layouts::{FheUint, FheUintDivisionPlan, FheUintPrepared, FheUintPreparedFactory, GetGGSWBit},
    test_suite::parity::{assert_panics_with, assert_short_scratch_panics, snapshot_glwe, snapshot_prepared_bits},
};
use paste::paste;
use poulpy_core::{
    GLWEAdd, GLWECopy, GLWEDecrypt, GLWEEncryptSk, GLWENoise, GLWENormalize, GLWEPack, GLWERotate, GLWESub, GLWETrace, GLWEZero,
    layouts::{GGSWLayout, GLWELayout},
    test_suite::with_scratch,
};
use poulpy_hal::{
    api::{ModuleNew, VecZnxAddAssign},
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
    let message = if N == 1 {
        "bdd_circuit_execute_1w_to_1w: insufficient scratch"
    } else {
        "bdd_circuit_execute_2w_to_1w: insufficient scratch"
    };
    check_budget(res, inputs, bytes, message, run);
}

fn check_budget<BE: Backend<ZnxWord = i64, OwnedBuf: HostDataMut>, T: UnsignedInteger, const N: usize>(
    res: &mut FheUint<BE::OwnedBuf, T, i64>,
    inputs: [&PreparedWord<BE, T>; N],
    bytes: usize,
    message: &str,
    mut run: impl FnMut(&mut FheUint<BE::OwnedBuf, T, i64>, &mut ScratchArena<'_, BE>),
) {
    res.bits.data_mut().raw_mut().fill(1);
    let snapshot = || inputs.map(|word| snapshot_prepared_bits(&word.bits));
    let inputs_before = snapshot();
    let before = snapshot_glwe::<BE, _>(res);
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

/// Per-output circuits for comparing the shared and independent 32-bit shift paths.
pub mod per_bit {
    use crate::circuits::{GetBitCircuitInfo, u32};
    macro_rules! circuit {
        ($($op:ident),*) => {
            paste::paste! { $(
                #[doc = concat!("Independent output circuits for `", stringify!($op), "`.")]
                pub fn $op() -> &'static impl GetBitCircuitInfo {
                    &u32::[<$op _codegen>]::OUTPUT_CIRCUITS
                }
            )* }
        };
    }
    circuit!(sll, srl, sra, rotl, rotr);
}

macro_rules! check_shift {
    ($ctx:ident, $op:ident, $left:ident, $right:ident, $expected:expr) => {
        check_shift!($ctx, $op, u32, $left, $right, $expected)
    };
    ($ctx:ident, $op:ident, $ty:ident, $left:ident, $right:ident, $expected:expr) => {{
        paste! {
            let actual = check_word!($ctx, $op, $left, $right, $expected);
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

macro_rules! check_word {
    ($ctx:ident, $op:ident, $left:ident, $right:ident, $expected:expr) => {
        check_word!($ctx, $op, [$left, $right], $expected)
    };
    ($ctx:ident, $op:ident, [$($arg:ident),+], $expected:expr) => {{
        paste! {
            let module = &$ctx.module;
            let keys = &$ctx.bdd_key;
            let mut res = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
            let inputs = [$(&$arg),+];
            let bytes = res.[<$op _tmp_bytes>](module, &res, $(&$arg),+, keys);
            check_scratch(&mut res, inputs, bytes, |out, s| out.$op(module, $(&$arg),+, keys, s));
            assert_eq!(decrypt_checked(module, &res, &$ctx.sk_glwe), $expected);
            let serial = snapshot_glwe::<BE, _>(&res);
            let threads = 4;
            let bytes = res.[<$op _multi_thread_tmp_bytes>](module, threads, &res, $(&$arg),+, keys);
            check_scratch(&mut res, inputs, bytes, |out, s| {
                out.[<$op _multi_thread>](module, threads, $(&$arg),+, keys, s)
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

word_test!(check_word, add, |a, b| a.wrapping_add(b));
word_test!(check_word, sub, |a, b| a.wrapping_sub(b));
word_test!(check_word, and, |a, b| a & b);
word_test!(check_word, or, |a, b| a | b);
word_test!(check_word, xor, |a, b| a ^ b);
word_test!(check_word, slt, |a, b| ((a as i32) < (b as i32)) as u32);
word_test!(check_word, sltu, |a, b| (a < b) as u32);
word_test!(check_shift, sll, |a, b| a.wrapping_shl(b));
word_test!(check_shift, srl, |a, b| a.wrapping_shr(b));
word_test!(check_shift, sra, |a, b| (a as i32).wrapping_shr(b) as u32);

fn check_select<BRA, BE, T>(
    ctx: &TestContext<BRA, BE>,
    predicate: &PreparedWord<BE, T>,
    if_true: &FheUint<BE::OwnedBuf, T, i64>,
    if_false: &FheUint<BE::OwnedBuf, T, i64>,
    expected: [T; 2],
) where
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    T: UnsignedInteger + FromBits + Debug + Eq,
    Module<BE>: GLWECmux<BE> + GLWEDecrypt<BE>,
{
    let module = &ctx.module;
    let mut res = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
    let inputs = || {
        (
            snapshot_prepared_bits(&predicate.bits),
            snapshot_glwe::<BE, _>(if_true),
            snapshot_glwe::<BE, _>(if_false),
        )
    };
    let before = inputs();
    for (bit, value) in [0, 3].into_iter().zip(expected) {
        let selector = predicate.get_bit(bit);
        let bytes = res.select_tmp_bytes(module, &res, selector, if_true, if_false);
        res.bits.data_mut().raw_mut().fill(1);
        let original = snapshot_glwe::<BE, _>(&res);
        assert_short_scratch_panics::<BE, _>(bytes, "glwe_cmux: insufficient scratch", |s| {
            res.select(module, selector, if_true, if_false, s)
        });
        assert_eq!(original, snapshot_glwe::<BE, _>(&res));
        with_scratch::<BE, _>(bytes, |s| res.select(module, selector, if_true, if_false, s));
        assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), value);
        assert!(before == inputs());
    }
}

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
                    + GLWEEncryptSk<BE> + GLWEDecrypt<BE> + GLWENoise<BE> + GLWECmux<BE>,
            {
                let a = 0xa53c_f00d_90ab_cdef_81d5_e836_f4aa_c397_u128 as $ty;
                let b = ($ty::MAX >> 1) - 2;
                check_identity(ctx, a);
                let [left, right] = operands(ctx, [a, b]);
                check_word!(ctx, add, left, right, a.wrapping_add(b));
                check_word!(ctx, sub, right, left, b.wrapping_sub(a));
                check_word!(ctx, not, [left], !a);
                check_word!(ctx, neg, [left], a.wrapping_neg());
                let and = check_word!(ctx, and, left, right, a & b);
                check_word!(ctx, or, left, right, a | b);
                let xor = check_word!(ctx, xor, left, right, a ^ b);
                let bytes = ctx.module.glwe_noise_tmp_bytes(&xor);
                with_scratch::<BE, _>(bytes, |s| {
                    let stats = xor.noise_stats(&ctx.module, a ^ b, &ctx.sk_glwe, s);
                    assert!(stats.max() < 0.125);
                });
                check_word!(ctx, eq, left, right, 0);
                check_word!(ctx, ne, left, right, 1);
                check_word!(ctx, eq, left, left, 1);
                check_word!(ctx, ne, left, left, 0);
                check_word!(ctx, sge, left, right, ((a as $signed) >= (b as $signed)) as $ty);
                check_word!(ctx, sgeu, left, right, (a >= b) as $ty);
                check_word!(ctx, sgt, left, right, ((a as $signed) > (b as $signed)) as $ty);
                check_word!(ctx, sgtu, left, right, (a > b) as $ty);
                check_word!(ctx, sle, left, right, ((a as $signed) <= (b as $signed)) as $ty);
                check_word!(ctx, sleu, left, right, (a <= b) as $ty);
                check_word!(ctx, sge, left, left, 1);
                check_word!(ctx, sgt, left, left, 0);
                check_word!(ctx, sle, left, left, 1);
                check_word!(ctx, sgeu, left, left, 1);
                check_word!(ctx, sgtu, left, left, 0);
                check_word!(ctx, sleu, left, left, 1);
                check_word!(ctx, min, left, right, (a as $signed).min(b as $signed) as $ty);
                check_word!(ctx, minu, left, right, a.min(b));
                check_word!(ctx, max, left, right, (a as $signed).max(b as $signed) as $ty);
                check_word!(ctx, maxu, left, right, a.max(b));
                check_shift!(ctx, rotl, $ty, left, right, a.rotate_left(b as u32));
                check_shift!(ctx, rotr, $ty, left, right, a.rotate_right(b as u32));
                check_select(ctx, &left, &and, &xor, [a & b, a ^ b]);
                check_word!(ctx, slt, left, right, ((a as $signed) < (b as $signed)) as $ty);
                check_word!(ctx, sltu, left, right, (a < b) as $ty);
                check_shift!(ctx, sll, $ty, left, right, a.wrapping_shl(b as u32));
                check_shift!(ctx, srl, $ty, left, right, a.wrapping_shr(b as u32));
                check_shift!(ctx, sra, $ty, left, right, (a as $signed).wrapping_shr(b as u32) as $ty);
            }
        }
    };
}

width_test!(u8, i8);
width_test!(u16, i16);
width_test!(u32, i32);
width_test!(u64, i64);
width_test!(u128, i128);

/// Each case gives the operands, wrapping product, signed quotient and unsigned quotient.
pub fn test_bdd_mul_div<BRA, BE, T>(ctx: &TestContext<BRA, BE>, cases: &[[T; 5]])
where
    BRA: BlindRotationAlgo,
    T: UnsignedInteger + ToBits + FromBits + Debug + Eq,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    Module<BE>: ModuleNew<BE>
        + FheUintPreparedFactory<T, BE>
        + FheUintPreparedEncryptSk<T, BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWEPack<BE>
        + GLWENormalize<BE>
        + GLWETrace<BE>
        + GLWECopy<BE>
        + GLWERotate<BE>
        + GLWEZero<BE>
        + VecZnxAddAssign<BE>
        + GLWECmux<BE>
        + GLWEDecrypt<BE>
        + FheUintPrepare<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>,
{
    let (module, key) = (&ctx.module, &ctx.bdd_key);
    let mut res = FheUint::alloc_from_infos(module, &TEST_GLWE_INFOS);
    let mut signed = FheUintDivisionPlan::new(module, &TEST_GLWE_INFOS, &TEST_GGSW_INFOS, key);
    let mut unsigned = FheUintDivisionPlan::new(module, &TEST_GLWE_INFOS, &TEST_GGSW_INFOS, key);
    let mismatch = GLWELayout {
        k: 25usize.into(),
        ..TEST_GLWE_INFOS
    };
    assert_panics_with("division plan layout mismatch", || {
        res.div_tmp_bytes(module, &mismatch, &TEST_GGSW_INFOS, &TEST_GGSW_INFOS, signed.layout(), key)
    });
    let narrow = GLWELayout {
        k: 2usize.into(),
        ..TEST_GLWE_INFOS
    };
    assert_panics_with("staged word needs at least three bits of precision", || {
        res.mul_tmp_bytes(module, &narrow, &TEST_GGSW_INFOS, &TEST_GGSW_INFOS, key)
    });
    assert_panics_with("staged word needs at least three bits of precision", || {
        FheUintDivisionPlan::<T, BE, false>::new(module, &narrow, &TEST_GGSW_INFOS, key)
    });
    let other_rank = GLWELayout {
        rank: 1usize.into(),
        ..TEST_GLWE_INFOS
    };
    let selector = GGSWLayout {
        rank: other_rank.rank,
        ..TEST_GGSW_INFOS
    };
    assert_panics_with("incompatible word extraction key", || {
        FheUintDivisionPlan::<T, BE, true>::new(module, &other_rank, &selector, key)
    });
    assert_panics_with("packing key rank differs from the output rank", || {
        res.mul_tmp_bytes(module, &other_rank, &selector, &selector, key)
    });
    for &[x, y, product, quotient, unsigned_quotient] in cases {
        let [a, b] = operands(ctx, [x, y]);
        macro_rules! check {
            ($op:ident, $expected:expr $(, $plan:ident)?) => {
                paste! {
                    let bytes = res.[<$op _tmp_bytes>](module, &res, &a, &b, $($plan.layout(),)? key);
                    let message = concat!(stringify!($op), ": insufficient scratch");
                    check_budget(&mut res, [&a, &b], bytes, message, |out, s| {
                        out.$op(module, &a, &b, $(&mut $plan,)? key, s)
                    });
                    assert_eq!(decrypt_checked(module, &res, &ctx.sk_glwe), $expected);
                }
            };
        }
        check!(mul, product);
        check!(div, quotient, signed);
        check!(divu, unsigned_quotient, unsigned);
    }
}
