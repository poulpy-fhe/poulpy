use super::BddBenchModule;
use crate::{BenchOp, bench_ops, timed};
use criterion::{Bencher, Criterion, measurement::Measurement};
use poulpy_bin_fhe::{
    api::*,
    bootstrapping::CGGI,
    layouts::{FheUint, FheUintDivisionPlan, FheUintPrepared},
    test_suite::bdd_arithmetic::TestContext,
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
    ($name:ident, $query:ident, $method:ident, $expected:expr $(, $plan:ident)?) => {
        fn $name<B, M: Measurement>(b: &mut Bencher<'_, M>, params: &&str)
        where
            B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + HalModuleImpl + 'static,
            for<'a> B::BufMut<'a>: HostDataMut,
            Module<B>: BddBenchModule<B> + GLWESecretPreparedFactory<B> + FheUintPreparedEncryptSk<u32, B>
                + GLWEAdd<B> + GLWESub<B> + GLWEPack<B> + GLWENormalize<B> + GLWETrace<B>
                + GLWERotate<B> + GLWEZero<B> + VecZnxAddAssign<B> + GLWECmux<B> + GLWEDecrypt<B>
                + CircuitBootstrappingExecute<CGGI, B>,
        {
            timed::<B, _, _>(b, stringify!($method), params, || {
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
                let bytes = res.$query(&module, &gl, &gg, &gg, $($plan.layout(),)? &key);
                let mut scratch = ScratchOwned::<B>::alloc(bytes);
                res.$method(&module, &a, &b, $(&mut $plan,)? &key, &mut scratch.borrow());
                let mut check = ScratchOwned::<B>::alloc(res.decrypt_tmp_bytes(&module));
                assert_eq!(res.decrypt(&module, &ctx.sk_glwe, &mut check.borrow()), ($expected)(x, y));
                module.synchronize();
                Box::new(move || {
                    res.$method(&module, &a, &b, $(&mut $plan,)? &key, &mut scratch.borrow());
                    module.synchronize();
                })
            })
        }
    };
}

runner!(runner_mul, mul_tmp_bytes, mul, u32::wrapping_mul);
runner!(
    runner_div,
    div_tmp_bytes,
    div,
    |x: u32, y: u32| (x as i32 / y as i32) as u32,
    plan
);
runner!(runner_divu, divu_tmp_bytes, divu, |x: u32, y: u32| x / y, plan);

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
        + CircuitBootstrappingExecute<CGGI, B>,
{
    let ops = [
        BenchOp {
            layer: "bin_fhe",
            name: "mul",
            runner: runner_mul::<B, _>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "div",
            runner: runner_div::<B, _>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "divu",
            runner: runner_divu::<B, _>,
        },
    ];
    bench_ops(
        std::marker::PhantomData::<B>,
        &ops,
        ["u32,n_glwe=256,n_lwe=77,rank=2,base2k=13,k=26,block_size=7"],
        c,
    );
}
