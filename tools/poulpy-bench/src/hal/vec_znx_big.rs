use poulpy_hal::api::ModuleSynchronize;
use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use poulpy_hal::{
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddAssign, VecZnxAlloc, VecZnxBigAdd, VecZnxBigAddAssign,
        VecZnxBigAddSmall, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigAutomorphism, VecZnxBigAutomorphismAssign,
        VecZnxBigAutomorphismAssignTmpBytes, VecZnxBigNegate, VecZnxBigNegateAssign, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxBigSub, VecZnxBigSubAssign, VecZnxBigSubNegateAssign, VecZnxBigSubSmallA,
        VecZnxBigSubSmallB, VecZnxSubAssign,
    },
    layouts::{Backend, Module, ScratchOwned, Standard, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef},
    source::Source,
};

use crate::hal::helpers::{
    random_backend_vec_znx_big, random_host_vec_znx, random_normalization_vec_znx_big, upload_host_vec_znx, vec_znx_backend_mut,
    vec_znx_backend_ref,
};
use crate::hal::params::{HalSweepParms, NormalizeSweepParams};

pub fn runner_vec_znx_big_add<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxBigAdd<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let b: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let b = b.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_add(sweep.cols, &mut c, 0, &a, 0, &b, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_add_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigAddAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_add_assign(sweep.cols, &mut c, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_add_small<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigAddSmall<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let b = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let b = upload_host_vec_znx::<B>(&b);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let b = vec_znx_backend_ref::<B, Standard>(&b);
        let mut c = c.to_backend_mut();
        module.vec_znx_big_add_small(sweep.cols, &mut c, 0, &a, 0, &b, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_add_small_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigAddSmallAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<B>(&a);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = vec_znx_backend_ref::<B, Standard>(&a);
        let mut c = c.to_backend_mut();
        module.vec_znx_big_add_small_assign(sweep.cols, &mut c, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_automorphism<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigAutomorphism<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut res = res.to_backend_mut();
        module.vec_znx_big_automorphism(sweep.cols, -7, &mut res, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_automorphism_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigAutomorphismAssign<B>
        + ModuleNew<B>
        + ModuleSynchronize<B>
        + VecZnxBigAutomorphismAssignTmpBytes
        + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let mut res: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(module.vec_znx_big_automorphism_assign_tmp_bytes());

    bencher.iter(|| {
        let mut res = res.to_backend_mut();
        module.vec_znx_big_automorphism_assign(sweep.cols, -7, &mut res, 0, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_negate<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxBigNegate<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut b: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut b = b.to_backend_mut();
        module.vec_znx_big_negate(sweep.cols, &mut b, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_negate_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigNegateAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let mut a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let mut a = a.to_backend_mut();
        module.vec_znx_big_negate_assign(sweep.cols, &mut a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_normalize<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigNormalize<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigNormalizeTmpBytes + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    runner_vec_znx_big_normalize_sweep::<B, M>(
        bencher,
        &NormalizeSweepParams {
            shape: sweep.clone(),
            a_size: sweep.size,
            a_base2k: 50,
            res_base2k: 50,
            res_offset: 0,
            drop_bits: 0,
        },
    );
}

pub fn runner_vec_znx_big_normalize_sweep<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    params: &NormalizeSweepParams,
) where
    Module<B>: VecZnxBigNormalize<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigNormalizeTmpBytes + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let sweep = &params.shape;
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_normalization_vec_znx_big::<B>(module.n(), sweep.cols, params.a_size, &mut source);
    let res = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res = upload_host_vec_znx::<B>(&res);

    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(module.vec_znx_big_normalize_tmp_bytes());

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut res);
        module.vec_znx_big_normalize(
            sweep.cols,
            &mut res,
            params.res_base2k,
            sweep.size * params.res_base2k - params.drop_bits,
            params.res_offset,
            0,
            &a,
            params.a_base2k,
            0,
            &mut [],
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_normalize_add_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxAddAssign<B>
        + VecZnxAlloc<B>
        + VecZnxBigNormalize<B>
        + ModuleNew<B>
        + ModuleSynchronize<B>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);
    let base2k: usize = 50;
    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_normalization_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let res = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res = upload_host_vec_znx::<B>(&res);
    let tmp = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut tmp = upload_host_vec_znx::<B>(&tmp);

    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(module.vec_znx_big_normalize_tmp_bytes());

    bencher.iter(|| {
        module.vec_znx_big_normalize(
            sweep.cols,
            &mut vec_znx_backend_mut::<B, Standard>(&mut tmp),
            base2k,
            sweep.size * base2k,
            0,
            0,
            &a.to_backend_ref(),
            base2k,
            0,
            &mut [],
            &mut scratch.borrow(),
        );
        module.vec_znx_add_assign(
            sweep.cols,
            &mut vec_znx_backend_mut::<B, Standard>(&mut res),
            0,
            &vec_znx_backend_ref::<B, Standard>(&tmp),
            0,
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_normalize_sub_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxAlloc<B>
        + VecZnxBigNormalize<B>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigAlloc<B>
        + VecZnxSubAssign<B>
        + ModuleNew<B>
        + ModuleSynchronize<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);
    let base2k: usize = 50;
    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_normalization_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let res = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut res = upload_host_vec_znx::<B>(&res);
    let tmp = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let mut tmp = upload_host_vec_znx::<B>(&tmp);

    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(module.vec_znx_big_normalize_tmp_bytes());

    bencher.iter(|| {
        module.vec_znx_big_normalize(
            sweep.cols,
            &mut vec_znx_backend_mut::<B, Standard>(&mut tmp),
            base2k,
            sweep.size * base2k,
            0,
            0,
            &a.to_backend_ref(),
            base2k,
            0,
            &mut [],
            &mut scratch.borrow(),
        );
        module.vec_znx_sub_assign(
            sweep.cols,
            &mut vec_znx_backend_mut::<B, Standard>(&mut res),
            0,
            &vec_znx_backend_ref::<B, Standard>(&tmp),
            0,
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_sub<B: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &HalSweepParms)
where
    Module<B>: VecZnxBigSub<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let b: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let b = b.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_sub(sweep.cols, &mut c, 0, &a, 0, &b, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_sub_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigSubAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_sub_assign(sweep.cols, &mut c, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_sub_negate_assign<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigSubNegateAssign<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_sub_negate_assign(sweep.cols, &mut c, 0, &a, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_sub_small_a<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigSubSmallA<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<B>(&a);
    let b: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = vec_znx_backend_ref::<B, Standard>(&a);
        let b = b.to_backend_ref();
        let mut c = c.to_backend_mut();
        module.vec_znx_big_sub_small_a(sweep.cols, &mut c, 0, &a, 0, &b, 0);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_vec_znx_big_sub_small_b<B: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    sweep: &HalSweepParms,
) where
    Module<B>: VecZnxBigSubSmallB<B> + ModuleNew<B> + ModuleSynchronize<B> + VecZnxBigAlloc<B>,
{
    let module: Module<B> = Module::<B>::new(sweep.n as u64);

    let mut source: Source = module.source([0u8; 32]);

    let a: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);
    let b = random_host_vec_znx(module.n(), sweep.cols, sweep.size, &mut source);
    let b = upload_host_vec_znx::<B>(&b);
    let mut c: VecZnxBigOwned<B> = random_backend_vec_znx_big::<B>(module.n(), sweep.cols, sweep.size, &mut source);

    bencher.iter(|| {
        let a = a.to_backend_ref();
        let b = vec_znx_backend_ref::<B, Standard>(&b);
        let mut c = c.to_backend_mut();
        module.vec_znx_big_sub_small_b(sweep.cols, &mut c, 0, &a, 0, &b, 0);
        module.synchronize();
        black_box(());
    });
}
