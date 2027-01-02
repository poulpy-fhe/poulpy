use poulpy_hal::api::ModuleSynchronize;
use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc, VecZnxDftAlloc},
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLOwned, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecROwned, CnvPVecRToBackendMut,
        CnvPVecRToBackendRef, Module, PrepareHint, ScratchOwned, Standard, VecZnxBigOwned, VecZnxBigToBackendMut,
        VecZnxDftToBackendMut,
    },
    source::Source,
};

use crate::hal::helpers::{
    random_backend_cnv_pvec_left, random_backend_cnv_pvec_right, random_host_vec_znx, upload_host_vec_znx, vec_znx_backend_ref,
};
use crate::hal::params::CnvSweepParms;

pub fn runner_cnv_pvec_left_prepare<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut a_prep: CnvPVecLOwned<BE> = module.cnv_pvec_left_alloc(module.n(), 1, sweep.size, PrepareHint::Reuse);

    let a = random_host_vec_znx(module.n(), 1, sweep.size, &mut source);
    let a = upload_host_vec_znx::<BE>(&a);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.cnv_pvec_left_prepare_tmp_bytes(c_size, sweep.size));

    bencher.iter(|| {
        let mut a_prep_backend = a_prep.to_backend_mut();
        let a_backend = vec_znx_backend_ref::<BE, Standard>(&a);
        module.cnv_pvec_left_prepare(&mut a_prep_backend, &a_backend, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_pvec_right_prepare<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut a_prep: CnvPVecROwned<BE> = module.cnv_pvec_right_alloc(module.n(), 1, sweep.size, PrepareHint::Reuse);

    let a = random_host_vec_znx(module.n(), 1, sweep.size, &mut source);
    let a = upload_host_vec_znx::<BE>(&a);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.cnv_pvec_right_prepare_tmp_bytes(c_size, sweep.size));

    bencher.iter(|| {
        let mut a_prep_backend = a_prep.to_backend_mut();
        let a_backend = vec_znx_backend_ref::<BE, Standard>(&a);
        module.cnv_pvec_right_prepare(&mut a_prep_backend, &a_backend, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

fn cnv_apply_dft_runner<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms, b_galois: i64)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let a_prep: CnvPVecLOwned<BE> = random_backend_cnv_pvec_left::<BE>(module.n(), 1, sweep.size, &mut source);
    let b_prep: CnvPVecROwned<BE> = random_backend_cnv_pvec_right::<BE>(module.n(), 1, sweep.size, &mut source);
    let mut c_dft = module.vec_znx_dft_alloc(module.n(), 1, c_size);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .cnv_apply_dft_tmp_bytes(0, c_size, sweep.size, sweep.size)
            .max(module.cnv_pvec_left_prepare_tmp_bytes(c_size, sweep.size))
            .max(module.cnv_pvec_right_prepare_tmp_bytes(c_size, sweep.size)),
    );

    bencher.iter(|| {
        let mut c_dft_backend = c_dft.to_backend_mut();
        module.cnv_apply_dft(
            1,
            0,
            &mut c_dft_backend,
            0,
            &a_prep.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            0,
            0,
            b_galois,
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_apply_dft<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    cnv_apply_dft_runner::<BE, M>(bencher, sweep, 1);
}

/// Galois element of the timed apply: 5 generates the slot rotations.
const BENCH_GALOIS: i64 = 5;

pub fn runner_cnv_apply_dft_galois<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    cnv_apply_dft_runner::<BE, M>(bencher, sweep, BENCH_GALOIS);
}

pub fn runner_cnv_apply_dft_add<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let a_prep: CnvPVecLOwned<BE> = random_backend_cnv_pvec_left::<BE>(module.n(), 1, sweep.size, &mut source);
    let b_prep: CnvPVecROwned<BE> = random_backend_cnv_pvec_right::<BE>(module.n(), 1, sweep.size, &mut source);
    let mut c_dft = module.vec_znx_dft_alloc(module.n(), 1, c_size);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .cnv_apply_dft_add_tmp_bytes(0, c_size, sweep.size, sweep.size)
            .max(module.cnv_pvec_left_prepare_tmp_bytes(c_size, sweep.size))
            .max(module.cnv_pvec_right_prepare_tmp_bytes(c_size, sweep.size)),
    );
    {
        let mut c_dft_backend = c_dft.to_backend_mut();
        module.cnv_apply_dft(
            1,
            0,
            &mut c_dft_backend,
            0,
            &a_prep.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            0,
            0,
            1,
            &mut scratch.borrow(),
        );
    }

    bencher.iter(|| {
        let mut c_dft_backend = c_dft.to_backend_mut();
        module.cnv_apply_dft_add(
            1,
            0,
            &mut c_dft_backend,
            0,
            &a_prep.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            0,
            0,
            1,
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

/// Terms per `cnv_apply_dft_sum` call: the giant-step fan-in the linear
/// transformation hands the kernel.
const SUM_TERMS: usize = 4;

/// `cnv_apply_dft_sum` over `SUM_TERMS` terms into one output column. With
/// `EMBEDDED` the right operand is prepared at half the module degree, the
/// shape a diagonal stored at its period's degree has; the runner asserts that half
/// still clears the backend floor.
pub fn runner_cnv_apply_dft_sum<BE, M: Measurement, const EMBEDDED: bool>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let b_n: usize = if EMBEDDED {
        assert!(
            module.n() / 2 >= BE::MIN_DEGREE,
            "embedded sum runner below the backend floor"
        );
        module.n() / 2
    } else {
        module.n()
    };
    let a_prep: CnvPVecLOwned<BE> = random_backend_cnv_pvec_left::<BE>(module.n(), SUM_TERMS, sweep.size, &mut source);
    let b_prep: CnvPVecROwned<BE> = random_backend_cnv_pvec_right::<BE>(b_n, SUM_TERMS, sweep.size, &mut source);
    let mut c_dft = module.vec_znx_dft_alloc(module.n(), 1, c_size);

    let mut scratch: ScratchOwned<BE> =
        ScratchOwned::alloc(module.cnv_apply_dft_sum_tmp_bytes(0, c_size, sweep.size, sweep.size));

    let mut terms: Vec<CnvDftAccTerm<'_, BE>> = (0..SUM_TERMS)
        .map(|t| CnvDftAccTerm {
            a: a_prep.to_backend_ref(),
            a_col: t,
            b: b_prep.to_backend_ref(),
            b_col: t,
            b_galois: 1,
        })
        .collect();

    bencher.iter(|| {
        let mut c_dft_backend = c_dft.to_backend_mut();
        module.cnv_apply_dft_sum(1, 0, &mut c_dft_backend, 0, &mut terms, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_pairwise_apply_dft<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxDftAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let cols = 2;
    let c_size: usize = sweep.size + sweep.size - 1;

    let a_prep: CnvPVecLOwned<BE> = random_backend_cnv_pvec_left::<BE>(module.n(), cols, sweep.size, &mut source);
    let b_prep: CnvPVecROwned<BE> = random_backend_cnv_pvec_right::<BE>(module.n(), cols, sweep.size, &mut source);
    let mut c_dft = module.vec_znx_dft_alloc(module.n(), 1, c_size);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .cnv_pairwise_apply_dft_tmp_bytes(0, c_size, sweep.size, sweep.size)
            .max(module.cnv_pvec_left_prepare_tmp_bytes(c_size, sweep.size))
            .max(module.cnv_pvec_right_prepare_tmp_bytes(c_size, sweep.size)),
    );

    bencher.iter(|| {
        let mut c_dft_backend = c_dft.to_backend_mut();
        module.cnv_pairwise_apply_dft(
            0,
            &mut c_dft_backend,
            0,
            &a_prep.to_backend_ref(),
            &b_prep.to_backend_ref(),
            0,
            1,
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_by_const_apply<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxBigAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let cols = 2;
    let c_size: usize = sweep.size + sweep.size - 1;

    let a = random_host_vec_znx(module.n(), cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<BE>(&a);
    let mut c_big: VecZnxBigOwned<BE> = module.vec_znx_big_alloc(module.n(), 1, c_size);

    let b = random_host_vec_znx(1, 1, sweep.size, &mut source);
    let b = upload_host_vec_znx::<BE>(&b);

    let mut scratch: ScratchOwned<BE> =
        ScratchOwned::alloc(module.cnv_by_const_apply_tmp_bytes(0, c_size, sweep.size, sweep.size));

    bencher.iter(|| {
        let mut c_big_backend = c_big.to_backend_mut();
        let a_backend = vec_znx_backend_ref::<BE, Standard>(&a);
        let b_backend = vec_znx_backend_ref::<BE, Standard>(&b);
        module.cnv_by_const_apply(
            1,
            0,
            &mut c_big_backend,
            0,
            &a_backend,
            0,
            &b_backend,
            0,
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_by_const_apply_add<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + VecZnxBigAlloc<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let cols = 2;
    let c_size: usize = sweep.size + sweep.size - 1;

    let a = random_host_vec_znx(module.n(), cols, sweep.size, &mut source);
    let a = upload_host_vec_znx::<BE>(&a);
    let mut c_big: VecZnxBigOwned<BE> = module.vec_znx_big_alloc(module.n(), 1, c_size);

    let b = random_host_vec_znx(1, 1, sweep.size, &mut source);
    let b = upload_host_vec_znx::<BE>(&b);

    let mut scratch: ScratchOwned<BE> =
        ScratchOwned::alloc(module.cnv_by_const_apply_add_tmp_bytes(0, c_size, sweep.size, sweep.size));

    bencher.iter(|| {
        let mut c_big_backend = c_big.to_backend_mut();
        let a_backend = vec_znx_backend_ref::<BE, Standard>(&a);
        let b_backend = vec_znx_backend_ref::<BE, Standard>(&b);
        module.cnv_by_const_apply_add(
            1,
            0,
            &mut c_big_backend,
            0,
            &a_backend,
            0,
            &b_backend,
            0,
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

pub fn runner_cnv_pvec_self_prepare<BE, M: Measurement>(bencher: &mut Bencher<'_, M>, sweep: &CnvSweepParms)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CnvOps<BE> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let c_size: usize = sweep.size + sweep.size - 1;

    let module: Module<BE> = Module::<BE>::new(sweep.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut left: CnvPVecLOwned<BE> = module.cnv_pvec_left_alloc(module.n(), 1, sweep.size, PrepareHint::Reuse);
    let mut right: CnvPVecROwned<BE> = module.cnv_pvec_right_alloc(module.n(), 1, sweep.size, PrepareHint::Reuse);

    let a = random_host_vec_znx(module.n(), 1, sweep.size, &mut source);
    let a = upload_host_vec_znx::<BE>(&a);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.cnv_pvec_self_prepare_tmp_bytes(c_size, sweep.size));

    bencher.iter(|| {
        let mut left_backend = left.to_backend_mut();
        let mut right_backend = right.to_backend_mut();
        let a_backend = vec_znx_backend_ref::<BE, Standard>(&a);
        module.cnv_pvec_self_prepare(&mut left_backend, &mut right_backend, &a_backend, &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}
