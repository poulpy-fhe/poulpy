use poulpy_core::{
    GLWEAdd, GLWEFill, GLWEMulPlain, GLWENormalize, GLWEShift, GLWESub,
    layouts::{
        Base2K, Degree, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, LWEInfos, ModuleCoreAlloc, Rank,
        TorusPrecision,
    },
};
use poulpy_hal::api::ModuleSynchronize;
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, Module, ScratchArena, ScratchOwned},
    source::Source,
};

use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use crate::core::params::CoreParams;

fn glwe_layout(cp: &CoreParams) -> GLWELayout {
    GLWELayout {
        n: Degree(cp.n),
        base2k: Base2K(cp.base2k),
        k: TorusPrecision(cp.k),
        rank: Rank(cp.rank),
    }
}

pub fn runner_glwe_add_into<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEAdd<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut a: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut b: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut a, &mut source);
    module.glwe_fill_from_source(&mut b, &mut source);

    bencher.iter(|| {
        module.glwe_add_into(&mut res, &a, &b);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_add_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEAdd<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut b: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut b, &mut source);

    bencher.iter(|| {
        module.glwe_add_assign(&mut res, &b);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_sub<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWESub<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut a: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut b: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut a, &mut source);
    module.glwe_fill_from_source(&mut b, &mut source);

    bencher.iter(|| {
        module.glwe_sub(&mut res, &a, &b);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_sub_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWESub<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut b: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut b, &mut source);

    bencher.iter(|| {
        module.glwe_sub_assign(&mut res, &b);
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_normalize<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWENormalize<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut a: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut a, &mut source);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_normalize_tmp_bytes());

    bencher.iter(|| {
        module.glwe_normalize(&mut res, &a, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_normalize_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWENormalize<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_normalize_tmp_bytes());

    bencher.iter(|| {
        module.glwe_normalize_assign(&mut res, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

/// Times `shift` by one bit less than a limb, from a second ciphertext or in place.
#[allow(clippy::type_complexity)]
fn bench_shift<BE: Backend<ZnxWord = i64>, M: Measurement>(
    bencher: &mut Bencher<'_, M>,
    cp: &CoreParams,
    shift: impl Fn(&Module<BE>, &mut GLWE<BE::OwnedBuf, i64>, &GLWE<BE::OwnedBuf, i64>, usize, &mut ScratchArena<'_, BE>),
) where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut a: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut res, &mut source);
    module.glwe_fill_from_source(&mut a, &mut source);
    let k = cp.base2k as usize - 1;
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_shift_tmp_bytes(res.max_size()));

    bencher.iter(|| {
        shift(&module, &mut res, &a, k, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_lsh<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_shift::<BE, M>(bencher, cp, |module, res, a, k, scratch| module.glwe_lsh(res, a, k, scratch));
}

pub fn runner_glwe_lsh_add<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_shift::<BE, M>(bencher, cp, |module, res, a, k, scratch| {
        module.glwe_lsh_add(res, a, k, scratch)
    });
}

pub fn runner_glwe_lsh_sub<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_shift::<BE, M>(bencher, cp, |module, res, a, k, scratch| {
        module.glwe_lsh_sub(res, a, k, scratch)
    });
}

pub fn runner_glwe_lsh_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_shift::<BE, M>(bencher, cp, |module, res, _, k, scratch| {
        module.glwe_lsh_assign(res, k, scratch)
    });
}

pub fn runner_glwe_rsh_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEShift<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_shift::<BE, M>(bencher, cp, |module, res, _, k, scratch| {
        module.glwe_rsh_assign(k, res, scratch)
    });
}

pub fn runner_glwe_mul_plain<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEMulPlain<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut ct_out: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut ct_in: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut pt: GLWEPlaintext<BE::OwnedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut ct_out, &mut source);
    module.glwe_fill_from_source(&mut ct_in, &mut source);
    module.glwe_fill_from_source(&mut pt, &mut source);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_mul_plain_tmp_bytes(&ct_out, &ct_in, &pt));

    bencher.iter(|| {
        module.glwe_mul_plain(0, &mut ct_out, &ct_in, &pt, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_glwe_mul_plain_assign<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEMulPlain<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = glwe_layout(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut ct: GLWE<BE::OwnedBuf, i64> = module.glwe_alloc_from_infos(&infos);
    let mut pt: GLWEPlaintext<BE::OwnedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&infos);
    module.glwe_fill_from_source(&mut ct, &mut source);
    module.glwe_fill_from_source(&mut pt, &mut source);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_mul_plain_tmp_bytes(&infos, &ct, &pt));

    bencher.iter(|| {
        module.glwe_mul_plain_assign(0, &mut ct, &pt, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}
