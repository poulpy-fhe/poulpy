use poulpy_hal::api::ModuleSynchronize;
use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use poulpy_hal::{
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxBigAlloc, VecZnxDftAdd, VecZnxDftAddAssign,
        VecZnxDftAlloc, VecZnxDftApply, VecZnxDftSub, VecZnxDftSubAssign, VecZnxDftSubNegateAssign, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{Backend, Module, ScratchOwned, Standard, VecZnxBigOwned, VecZnxDftOwned},
    source::Source,
};

use crate::hal::helpers::{
    random_backend_vec_znx_dft, random_host_vec_znx, upload_host_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref,
    vec_znx_big_backend_mut, vec_znx_dft_backend_mut, vec_znx_dft_backend_ref,
};
use crate::hal::params::HalSweepParms;

pub fn runner_vec_znx_dft_add<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxDftAdd<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let rhs: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let rhs = vec_znx_dft_backend_ref::<B>(&rhs);
        let mut c = vec_znx_dft_backend_mut::<B>(&mut c);
        for i in 0..sweep.cols {
            module.vec_znx_dft_add(&mut c, i, &a, i, &rhs, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_dft_add_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxDftAddAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let mut c = vec_znx_dft_backend_mut::<B>(&mut c);
        for i in 0..sweep.cols {
            module.vec_znx_dft_add_assign(&mut c, i, &a, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_dft_apply<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxDftApply<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let mut res: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);
    let a = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<B>(&a);

    bencher.iter(|| {
        let a = vec_znx_backend_ref::<B, Standard>(&a);
        let mut res = vec_znx_dft_backend_mut(&mut res);
        for i in 0..sweep.cols {
            module.vec_znx_dft_apply(1, 0, &mut res, i, &a, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_idft_apply<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxIdftApply<B>
        + ModuleNew<B>
        + ModuleSynchronize<B>
        + VecZnxIdftApplyTmpBytes
        + VecZnxDftAlloc<B>
        + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let mut res: VecZnxBigOwned<B> = module.vec_znx_big_alloc(module.n(), sweep.cols, sweep.size);
    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    let mut scratch = ScratchOwned::alloc(module.vec_znx_idft_apply_tmp_bytes());

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let mut res = vec_znx_big_backend_mut(&mut res);
        for i in 0..sweep.cols {
            module.vec_znx_idft_apply(&mut res, i, &a, i, &mut scratch.borrow());
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_dft_sub<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxDftSub<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let rhs: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let rhs = vec_znx_dft_backend_ref::<B>(&rhs);
        let mut c = vec_znx_dft_backend_mut::<B>(&mut c);
        for i in 0..sweep.cols {
            module.vec_znx_dft_sub(&mut c, i, &a, i, &rhs, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_dft_sub_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxDftSubAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let mut c = vec_znx_dft_backend_mut::<B>(&mut c);
        for i in 0..sweep.cols {
            module.vec_znx_dft_sub_assign(&mut c, i, &a, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_dft_sub_negate_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxDftSubNegateAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxDftAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxDftOwned<B> = module.vec_znx_dft_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let a = vec_znx_dft_backend_ref::<B>(&a);
        let mut c = vec_znx_dft_backend_mut::<B>(&mut c);
        for i in 0..sweep.cols {
            module.vec_znx_dft_sub_negate_assign(&mut c, i, &a, i);
        }
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_idft_normalize<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: ModuleNew<B>
        + ModuleSynchronize<B>
        + VecZnxDftAlloc<B>
        + VecZnxAlloc<B>
        + VecZnxIdftNormalize<B>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let base2k: usize = 50;

    let mut source: Source = module.source([0u8; 32]);

    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(module.vec_znx_idft_normalize_tmp_bytes(sweep.size, sweep.size));

    let mut a: VecZnxDftOwned<B> = random_backend_vec_znx_dft::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res = module.vec_znx_alloc(module.n(), sweep.cols, sweep.size);

    bencher.iter(|| {
        let mut a = vec_znx_dft_backend_mut::<B>(&mut a);
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut res);
        for i in 0..sweep.cols {
            module.vec_znx_idft_normalize(
                &mut res,
                base2k,
                base2k * sweep.size,
                0,
                i,
                &mut a,
                i,
                base2k,
                None,
                None,
                &mut scratch.borrow(),
            );
        }
        module.synchronize();
        black_box(());
    });
}
