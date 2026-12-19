use poulpy_hal::api::ModuleSynchronize;
use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use poulpy_hal::{
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxMulXpMinusOne, VecZnxMulXpMinusOneAssign,
        VecZnxMulXpMinusOneAssignTmpBytes,
    },
    layouts::{Backend, Module, ScratchOwned, Standard},
    source::Source,
};

use crate::hal::helpers::{random_host_vec_znx, upload_host_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref};
use crate::hal::params::HalSweepParms;

pub fn runner_vec_znx_mul_xp_minus_one<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxMulXpMinusOne<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<B>(&a);
    let mut res = module.vec_znx_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_backend_ref::<B, Standard>(&a);
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut res);
        for i in 0..sweep.cols {
            module.vec_znx_mul_xp_minus_one(-7, &mut res, i, &a, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_mul_xp_minus_one_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>:
        VecZnxMulXpMinusOneAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxMulXpMinusOneAssignTmpBytes + VecZnxAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let mut scratch = ScratchOwned::alloc(module.vec_znx_mul_xp_minus_one_assign_tmp_bytes(sweep.size));

    let res = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res = upload_host_vec_znx::<B>(&res);

    bencher.iter(|| {
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut res);
        for i in 0..sweep.cols {
            module.vec_znx_mul_xp_minus_one_assign(-7, &mut res, i, &mut scratch.borrow());
        }
        module.synchronize();
        black_box(());
    });
}
