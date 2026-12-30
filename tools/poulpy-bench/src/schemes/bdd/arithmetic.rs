use super::BddBenchModule;
use crate::{BenchOp, bench_ops, timed};
use criterion::{Bencher, Criterion, measurement::Measurement};
use poulpy_bin_fhe::{
    api::*,
    bootstrapping::CGGI,
    layouts::{FheUint, FheUintDivisionPlan, FheUintPrepared},
    test_suite::bdd_arithmetic::{TestContext, per_bit},
};
use poulpy_core::{
    GLWEAdd, GLWEDecrypt, GLWENormalize, GLWEPack, GLWERotate, GLWESub, GLWETrace, GLWEZero, api::GLWESecretPreparedFactory,
};
use poulpy_hal::{
    AlignedBuf,
    api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddAssign},
    layouts::{Backend, HostBackend, HostDataMut, Module, ScratchOwned},
    oep::HalModuleImpl,
};

macro_rules! runner {
    ($name:ident, $query:ident, $method:ident, $expected:expr $(, $plan:ident)? $(; $shift:ident)?) => {
        fn $name<B, M: Measurement, const PER_BIT: bool>(b: &mut Bencher<'_, M>, params: &&str)
        where
            B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + HalModuleImpl + 'static,
            for<'a> B::BufMut<'a>: HostDataMut,
            Module<B>: BddBenchModule<B> + GLWESecretPreparedFactory<B> + FheUintPreparedEncryptSk<u32, B>
                + GLWEAdd<B> + GLWESub<B> + GLWEPack<B> + GLWENormalize<B> + GLWETrace<B>
                + GLWERotate<B> + GLWEZero<B> + VecZnxAddAssign<B> + GLWECmux<B> + GLWEDecrypt<B>
                + BDDCircuitExecute2WTo1W<B>,
        {
            let name = if PER_BIT { concat!("bdd_circuit_execute_2w_to_1w_", stringify!($method)) } else { stringify!($method) };
            timed::<B, _, _>(b, name, params, || {
                let ctx = TestContext::<CGGI, B>::new();
                let (gl, gg) = (ctx.glwe_infos(), ctx.ggsw_infos());
                let (module, key) = (ctx.module, ctx.bdd_key);
                let mut xe = module.source([11; 32]);
                let mut xa = module.source([12; 32]);
                let mut scratch = ScratchOwned::<B>::alloc(module.fhe_uint_prepared_encrypt_sk_tmp_bytes(&gg));
                let (x, y) = (0xdabc_def1u32, 0x2317u32);
                let [a, b] = [x, y].map(|v| {
                    let mut word = FheUintPrepared::alloc_from_infos(&module, &gg);
                    word.encrypt_sk(&module, v, &ctx.sk_glwe, &mut xe, &mut xa, &mut scratch.borrow());
                    word
                });
                let mut res = FheUint::<_, u32, i64>::alloc_from_infos(&module, &gl);
                $(let mut $plan = FheUintDivisionPlan::new(&module, &gl, &gg, &key);)?
                let bytes = match PER_BIT {
                    $(true => module.bdd_circuit_execute_2w_to_1w_tmp_bytes::<_, u32, _, _, _, _>(
                        &gl, &gg, &gg, per_bit::$shift(), &key,
                    ),)?
                    _ => res.$query(&module, &gl, &gg, &gg, $($plan.layout(),)? &key),
                };
                let mut scratch = ScratchOwned::<B>::alloc(bytes);
                macro_rules! evaluate {
                    () => {
                        match PER_BIT {
                            $(true => module.bdd_circuit_execute_2w_to_1w(
                                &mut res, &a, &b, per_bit::$shift(), &key, &mut scratch.borrow(),
                            ),)?
                            _ => res.$method(&module, &a, &b, $(&mut $plan,)? &key, &mut scratch.borrow()),
                        }
                    };
                }
                evaluate!();
                let mut check = ScratchOwned::<B>::alloc(res.decrypt_tmp_bytes(&module));
                assert_eq!(res.decrypt(&module, &ctx.sk_glwe, &mut check.borrow()), ($expected)(x, y));
                module.synchronize();
                Box::new(move || {
                    evaluate!();
                    module.synchronize();
                })
            })
        }
    };
}

runner!(runner_maxu, maxu_tmp_bytes, maxu, u32::max);
runner!(runner_sge, sge_tmp_bytes, sge, |x: u32, y: u32| u32::from(
    x as i32 >= y as i32
));
runner!(runner_mul, mul_tmp_bytes, mul, u32::wrapping_mul);
runner!(
    runner_div,
    div_tmp_bytes,
    div,
    |x: u32, y: u32| (x as i32 / y as i32) as u32,
    plan
);
runner!(runner_divu, divu_tmp_bytes, divu, |x: u32, y: u32| x / y, plan);

runner!(runner_sll, sll_tmp_bytes, sll, u32::wrapping_shl; sll);
runner!(runner_srl, srl_tmp_bytes, srl, u32::wrapping_shr; srl);
runner!(runner_sra, sra_tmp_bytes, sra, |x: u32, y: u32| (x as i32).wrapping_shr(y) as u32; sra);
runner!(runner_rotl, rotl_tmp_bytes, rotl, u32::rotate_left; rotl);
runner!(runner_rotr, rotr_tmp_bytes, rotr, u32::rotate_right; rotr);

/// Encrypted 32-bit arithmetic at the shared integer correctness dimensions.
pub fn bench_word_arithmetic<B>(c: &mut Criterion)
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + HalModuleImpl + 'static,
    for<'a> B::BufMut<'a>: HostDataMut,
    Module<B>: BddBenchModule<B>
        + GLWESecretPreparedFactory<B>
        + FheUintPreparedEncryptSk<u32, B>
        + GLWEAdd<B>
        + GLWESub<B>
        + GLWEPack<B>
        + GLWENormalize<B>
        + GLWETrace<B>
        + GLWERotate<B>
        + GLWEZero<B>
        + VecZnxAddAssign<B>
        + GLWECmux<B>
        + GLWEDecrypt<B>
        + BDDCircuitExecute2WTo1W<B>,
{
    macro_rules! op {
        ($name:literal, $runner:ident, $per_bit:literal) => {
            BenchOp {
                layer: "bin_fhe",
                name: $name,
                runner: $runner::<B, _, $per_bit>,
            }
        };
    }
    let ops = [
        op!("maxu", runner_maxu, false),
        op!("sge", runner_sge, false),
        op!("mul", runner_mul, false),
        op!("div", runner_div, false),
        op!("divu", runner_divu, false),
        op!("sll", runner_sll, false),
        op!("bdd_circuit_execute_2w_to_1w_sll", runner_sll, true),
        op!("srl", runner_srl, false),
        op!("bdd_circuit_execute_2w_to_1w_srl", runner_srl, true),
        op!("sra", runner_sra, false),
        op!("bdd_circuit_execute_2w_to_1w_sra", runner_sra, true),
        op!("rotl", runner_rotl, false),
        op!("bdd_circuit_execute_2w_to_1w_rotl", runner_rotl, true),
        op!("rotr", runner_rotr, false),
        op!("bdd_circuit_execute_2w_to_1w_rotr", runner_rotr, true),
    ];
    bench_ops(
        std::marker::PhantomData::<B>,
        &ops,
        ["u32,n_glwe=256,n_lwe=77,rank=2,base2k=13,k=26,block_size=7"],
        c,
    );
}
