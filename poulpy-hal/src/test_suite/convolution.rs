use super::{TestParams, download_vec_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref};
use crate::AlignedBuf;
use crate::api::ModuleSource;
use crate::api::VecZnxBigFromSmall;
use crate::layouts::CnvPVecLToBackendMut;
use crate::layouts::CnvPVecLToBackendRef;
use crate::layouts::CnvPVecRToBackendMut;
use crate::layouts::CnvPVecRToBackendRef;
use crate::layouts::VecZnxBigToBackendMut;
use crate::layouts::VecZnxBigToBackendRef;
use crate::layouts::VecZnxDftToBackendMut;
use crate::layouts::VecZnxDftToBackendRef;
use rand::Rng;

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        CnvOps, CnvPVecAlloc, ModuleN, VecZnxAdd, VecZnxAlloc, VecZnxAutomorphism, VecZnxBigAlloc, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxCopy, VecZnxDftAddAssign, VecZnxDftAlloc, VecZnxDftApply, VecZnxFillUniformSourceAll,
        VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes, VecZnxSwitchRing,
    },
    layouts::{
        CnvDftAccTerm, CnvPVecL, CnvPVecR, DataView, Module, PrepareHint, Ring, ScratchArena, Standard, VecZnx, VecZnxOwned,
        ZnxView, ZnxViewMut, ZnxZero,
    },
    source::Source,
};

use crate::layouts::VecZnxDftOwned;
use crate::layouts::{CnvPVecLOwned, CnvPVecROwned, VecZnxBigOwned};

pub fn test_convolution_by_const<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([0u8; 32]);

    let a_cols: usize = 2;
    let b_cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 15;
    let res_size: usize = a_size + b_size;

    let mut a_backend = module.vec_znx_alloc(n, a_cols, a_size);
    let mut b = VecZnx::alloc(1, b_cols, b_size);
    // The constants embedded at degree n, for the naive convolution.
    let mut b_embedded = VecZnx::alloc(n, b_cols, b_size);

    let mut res_want = VecZnx::alloc(n, 1, res_size);
    let mut res_big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);

    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    let a = download_vec_znx::<BE, Rg>(&a_backend);

    let mask = (1 << base2k) - 1;
    for col in 0..b_cols {
        for j in 0..b_size {
            let r = source.next_u64() & mask;
            let digit = ((r << (64 - 17)) as i64) >> (64 - 17);
            b.at_mut(col, j)[0] = digit;
            b_embedded.at_mut(col, j)[0] = digit;
        }
    }

    let b_backend = upload_vec_znx::<BE, Rg>(&b);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.cnv_by_const_apply_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .vec_znx_big_normalize_tmp_bytes()
            .max(module.vec_znx_normalize_tmp_bytes()),
    );

    for (a_col, b_col) in (0..a_cols).flat_map(|a_col| (0..b_cols).map(move |b_col| (a_col, b_col))) {
        for cnv_offset in 0..res_size {
            module.cnv_by_const_apply(
                1,
                cnv_offset,
                &mut res_big.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                a_col,
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                b_col,
                &mut scratch.arena(),
            );

            let res_host_template = VecZnx::alloc(n, 1, res_size);
            let mut res_have_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
            module.vec_znx_big_normalize(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res_have_backend),
                base2k,
                res_size * base2k,
                0,
                0,
                &res_big.to_backend_ref(),
                base2k,
                0,
                &mut [],
                &mut scratch_setup.arena(),
            );
            let res_have = download_vec_znx::<BE, Rg>(&res_have_backend);

            bivariate_convolution_naive(
                module,
                base2k,
                (cnv_offset + 1) as i64,
                &mut res_want,
                0,
                &a,
                a_col,
                &b_embedded,
                b_col,
                &mut scratch_setup.arena(),
            );

            assert_eq!(res_want, res_have);
        }
    }
}

/// Verifies `cnv_by_const_apply_add` against `cnv_by_const_apply` +
/// `vec_znx_big_add_assign`, including the untouched-limb contract.
pub fn test_convolution_by_const_add<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + crate::api::VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([0u8; 32]);

    let a_cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 3;
    let res_size: usize = a_size + b_size;

    let mut a_backend = module.vec_znx_alloc(n, a_cols, a_size);
    let mut b_backend = module.vec_znx_alloc(1, 2, b_size);
    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_backend, &mut source);

    let mut acc_have: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);
    let mut acc_want: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);
    let mut term: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);
    let mut scratch_apply: PoisonedArena<BE> = poisoned_arena(module.cnv_by_const_apply_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_add: PoisonedArena<BE> = poisoned_arena(module.cnv_by_const_apply_add_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());

    // `cnv_offset` is a limb count; the tail values are clamped out of range.
    for base_offset in [0, 1, 2, res_size / 2, res_size - 1] {
        for add_offset in [0, 1, 2, res_size / 2, res_size - 1, res_size, res_size + 1] {
            // Fused: apply the first term, accumulate the second in place.
            module.cnv_by_const_apply(
                1,
                base_offset,
                &mut acc_have.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                0,
                &mut scratch_apply.arena(),
            );
            module.cnv_by_const_apply_add(
                1,
                add_offset,
                &mut acc_have.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                1,
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                1,
                &mut scratch_add.arena(),
            );

            // Composition: both terms into separate BIG buffers, then added.
            module.cnv_by_const_apply(
                1,
                base_offset,
                &mut acc_want.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                0,
                &mut scratch_apply.arena(),
            );
            module.cnv_by_const_apply(
                1,
                add_offset,
                &mut term.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                1,
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                1,
                &mut scratch_apply.arena(),
            );
            module.vec_znx_big_add_assign(1, &mut acc_want.to_backend_mut(), 0, &term.to_backend_ref(), 0);

            let normalized = |big: &VecZnxBigOwned<BE, Rg>, scratch: &mut PoisonedArena<BE>| {
                let res_host_template = VecZnx::alloc(n, 1, res_size);
                let mut res_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_backend),
                    base2k,
                    res_size * base2k,
                    0,
                    0,
                    &big.to_backend_ref(),
                    base2k,
                    0,
                    &mut [],
                    &mut scratch.arena(),
                );
                download_vec_znx::<BE, Rg>(&res_backend)
            };
            let res_have = normalized(&acc_have, &mut scratch_setup);
            let res_want = normalized(&acc_want, &mut scratch_setup);
            assert_eq!(
                res_want, res_have,
                "cnv_by_const_apply_add != apply + big add for offsets ({base_offset}, {add_offset})"
            );
        }
    }
}

pub fn test_convolution<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([0u8; 32]);

    let a_cols: usize = 2;
    let b_cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 15;
    let res_size: usize = a_size + b_size;

    let mut a_backend = module.vec_znx_alloc(n, a_cols, a_size);
    let mut b_backend = module.vec_znx_alloc(n, b_cols, b_size);

    let mut res_want = VecZnx::alloc(n, 1, res_size);
    // Two-column DFT destination written at column 1: covers the
    // column-interleaved `VecZnxDft` indexing of the backend kernels.
    let res_dft_col: usize = 1;
    let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
    let mut res_big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);

    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    let a = download_vec_znx::<BE, Rg>(&a_backend);
    module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);
    let b = download_vec_znx::<BE, Rg>(&b_backend);

    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, a_cols, a_size, PrepareHint::Reuse);
    let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, b_cols, b_size, PrepareHint::Reuse);

    let mut scratch_apply: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(res_size, a_size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(res_size, b_size))
            .max(module.vec_znx_big_normalize_tmp_bytes())
            .max(module.vec_znx_idft_apply_tmp_bytes())
            .max(module.vec_znx_normalize_tmp_bytes()),
    );

    {
        let mut a_prep_backend = a_prep.to_backend_mut();
        module.cnv_pvec_left_prepare(
            &mut a_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut scratch_setup.arena(),
        );
    }
    {
        let mut b_prep_backend = b_prep.to_backend_mut();
        module.cnv_pvec_right_prepare(
            &mut b_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut scratch_setup.arena(),
        );
    }

    for a_col in 0..a.cols() {
        for b_col in 0..b.cols() {
            for cnv_offset in 0..res_size {
                module.cnv_apply_dft(
                    1,
                    cnv_offset,
                    &mut res_dft.to_backend_mut(),
                    res_dft_col,
                    &a_prep.to_backend_ref(),
                    a_col,
                    &b_prep.to_backend_ref(),
                    b_col,
                    0,
                    1,
                    &mut scratch_apply.arena(),
                );

                module.vec_znx_idft_apply(
                    1,
                    &mut res_big.to_backend_mut(),
                    0,
                    &res_dft.to_backend_ref(),
                    res_dft_col,
                    &mut scratch_setup.arena(),
                );

                let res_host_template = VecZnx::alloc(n, 1, res_size);
                let mut res_have_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_have_backend),
                    base2k,
                    res_size * base2k,
                    0,
                    0,
                    &res_big.to_backend_ref(),
                    base2k,
                    0,
                    &mut [],
                    &mut scratch_setup.arena(),
                );
                let res_have = download_vec_znx::<BE, Rg>(&res_have_backend);

                bivariate_convolution_naive(
                    module,
                    base2k,
                    (cnv_offset + 1) as i64,
                    &mut res_want,
                    0,
                    &a,
                    a_col,
                    &b,
                    b_col,
                    &mut scratch_setup.arena(),
                );

                assert_eq!(res_want, res_have);
            }
        }
    }
    convolution_shapes::<M, BE, Rg>(module, n, base2k);
}

/// Operand and result sizes on both sides of 32 limbs, as `(a_size, b_size, res_size)`, where kernels may change path.
const GATE_SHAPES: [(usize, usize, usize); 7] = [
    (1, 2, 1),
    (3, 5, 4),
    (32, 2, 8),
    (2, 32, 8),
    (33, 4, 6),
    (4, 33, 6),
    (32, 32, 12),
];

/// Offsets that end the result within the product of `a_size` and `b_size` limbs and past it.
fn gate_offsets(a_size: usize, b_size: usize, res_size: usize) -> Vec<usize> {
    let mut offsets = vec![
        0,
        1,
        (a_size + b_size).saturating_sub(res_size + 1),
        a_size + b_size - res_size + 1,
    ];
    offsets.dedup();
    offsets
}

/// [`test_convolution`] on [`GATE_SHAPES`], with a result within the product or past it, against the naive convolution.
fn convolution_shapes<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([4u8; 32]);
    let res_col = 1;
    // The naive model costs n^2 per pair of limbs, and the gates do not depend on the degree.
    let n = n.min(64);
    for (a_size, b_size, res_size) in GATE_SHAPES {
        let mut a_backend = module.vec_znx_alloc(n, 2, a_size);
        let mut b_backend = module.vec_znx_alloc(n, 2, b_size);
        module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
        module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);
        let (a, b) = (download_vec_znx::<BE, Rg>(&a_backend), download_vec_znx::<BE, Rg>(&b_backend));
        let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, 2, a_size, PrepareHint::Reuse);
        let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, 2, b_size, PrepareHint::Reuse);
        module.cnv_pvec_left_prepare(
            &mut a_prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size)).arena(),
        );
        module.cnv_pvec_right_prepare(
            &mut b_prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut poisoned_arena::<BE>(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size)).arena(),
        );
        let apply = |cnv_offset: usize, res: &mut VecZnxDftOwned<BE, Rg>, a_col: usize, b_col: usize| {
            module.cnv_apply_dft(
                1,
                cnv_offset,
                &mut res.to_backend_mut(),
                res_col,
                &a_prep.to_backend_ref(),
                a_col,
                &b_prep.to_backend_ref(),
                b_col,
                0,
                1,
                &mut poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b_size)).arena(),
            )
        };
        let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
        // A product of other columns, which every offset below overwrites.
        apply(0, &mut res_dft, 1, 0);
        for cnv_offset in gate_offsets(a_size, b_size, res_size) {
            apply(cnv_offset, &mut res_dft, 0, 1);
            let have = idft_normalized(module, base2k, &res_dft, res_col);
            let mut want = VecZnx::alloc(n, 1, res_size);
            bivariate_convolution_naive(
                module,
                base2k,
                (cnv_offset + 1) as i64,
                &mut want,
                0,
                &a,
                0,
                &b,
                1,
                &mut poisoned_arena::<BE>(module.vec_znx_normalize_tmp_bytes()).arena(),
            );
            assert_eq!(
                want, have,
                "cnv_apply_dft a_size={a_size} b_size={b_size} res_size={res_size} cnv_offset={cnv_offset}"
            );
        }
    }
}

/// `cnv_apply_dft_add` matches `cnv_apply_dft` followed by a DFT add,
/// bit-for-bit on the raw prepared data.
pub fn test_convolution_add<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, _base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([0u8; 32]);

    let cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 15;
    let res_size: usize = a_size + b_size;

    let mut a_backend = module.vec_znx_alloc(n, cols, a_size);
    let mut b_backend = module.vec_znx_alloc(n, cols, b_size);
    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);

    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, cols, a_size, PrepareHint::Reuse);
    let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, b_size, PrepareHint::Reuse);

    // Two-column accumulators exercised at both columns: covers the
    // column-interleaved `VecZnxDft` indexing of the backend kernels.
    let res_cols: usize = 2;
    let mut res_acc: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, res_cols, res_size);
    let mut res_ref: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, res_cols, res_size);
    let mut tmp_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 1, res_size);

    let mut scratch_apply: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_add: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_add_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(res_size, a_size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(res_size, b_size)),
    );

    {
        let mut a_prep_backend = a_prep.to_backend_mut();
        module.cnv_pvec_left_prepare(
            &mut a_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut scratch_setup.arena(),
        );
    }
    {
        let mut b_prep_backend = b_prep.to_backend_mut();
        module.cnv_pvec_right_prepare(
            &mut b_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut scratch_setup.arena(),
        );
    }

    for res_col in 0..res_cols {
        // Identical deterministic initial accumulator content for both paths.
        module.cnv_apply_dft(
            1,
            0,
            &mut res_acc.to_backend_mut(),
            res_col,
            &a_prep.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            0,
            0,
            1,
            &mut scratch_apply.arena(),
        );
        module.cnv_apply_dft(
            1,
            0,
            &mut res_ref.to_backend_mut(),
            res_col,
            &a_prep.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            0,
            0,
            1,
            &mut scratch_apply.arena(),
        );

        for a_col in 0..cols {
            for b_col in 0..cols {
                for cnv_offset in (0..res_size).step_by(3) {
                    module.cnv_apply_dft_add(
                        1,
                        cnv_offset,
                        &mut res_acc.to_backend_mut(),
                        res_col,
                        &a_prep.to_backend_ref(),
                        a_col,
                        &b_prep.to_backend_ref(),
                        b_col,
                        0,
                        1,
                        &mut scratch_add.arena(),
                    );

                    module.cnv_apply_dft(
                        1,
                        cnv_offset,
                        &mut tmp_dft.to_backend_mut(),
                        0,
                        &a_prep.to_backend_ref(),
                        a_col,
                        &b_prep.to_backend_ref(),
                        b_col,
                        0,
                        1,
                        &mut scratch_apply.arena(),
                    );
                    module.vec_znx_dft_add_assign(1, &mut res_ref.to_backend_mut(), res_col, &tmp_dft.to_backend_ref(), 0);

                    assert!(
                        BE::to_host_bytes(res_acc.data()) == BE::to_host_bytes(res_ref.data()),
                        "accumulate != apply + add (res_col={res_col} a_col={a_col} b_col={b_col} cnv_offset={cnv_offset})"
                    );
                }
            }
        }
    }
}

/// `cnv_apply_dft_sum` matches the per-term `cnv_apply_dft` +
/// `cnv_apply_dft_add` sequence after normalization to the coefficient
/// domain (the fused path reduces once per output, so the raw q120 lazy
/// representatives may differ).
pub fn test_convolution_sum<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    use crate::layouts::CnvDftAccTerm;

    let mut source: Source = module.source([0u8; 32]);

    let cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 15;
    let res_size: usize = a_size + b_size;
    // Two-column destination written at column 1: covers the column-interleaved
    // `VecZnxDft` indexing of the backend kernels.
    let res_col: usize = 1;

    let mut a_backend = module.vec_znx_alloc(n, cols, a_size);
    let mut b_backend = module.vec_znx_alloc(n, cols, b_size);
    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);

    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, cols, a_size, PrepareHint::Reuse);
    let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, b_size, PrepareHint::Reuse);

    let mut res_fused: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
    let mut res_ref: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
    let mut big_fused: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);
    let mut big_ref: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);

    let mut scratch_sum: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_sum_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_apply: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_add: PoisonedArena<BE> = poisoned_arena(module.cnv_apply_dft_add_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(res_size, a_size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(res_size, b_size))
            .max(module.vec_znx_big_normalize_tmp_bytes())
            .max(module.vec_znx_idft_apply_tmp_bytes()),
    );

    {
        let mut a_prep_backend = a_prep.to_backend_mut();
        module.cnv_pvec_left_prepare(
            &mut a_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut scratch_setup.arena(),
        );
    }
    {
        let mut b_prep_backend = b_prep.to_backend_mut();
        module.cnv_pvec_right_prepare(
            &mut b_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut scratch_setup.arena(),
        );
    }

    // Three terms mixing operand columns, like one BSGS giant step.
    let term_cols: [(usize, usize); 3] = [(0, 0), (1, 1), (0, 1)];

    for cnv_offset in (0..res_size).step_by(3) {
        {
            let mut terms: Vec<CnvDftAccTerm<'_, BE, Rg>> = term_cols
                .iter()
                .map(|&(a_col, b_col)| CnvDftAccTerm {
                    a: a_prep.to_backend_ref(),
                    a_col,
                    b: b_prep.to_backend_ref(),
                    b_col,
                    b_galois: 1,
                })
                .collect();
            module.cnv_apply_dft_sum(
                1,
                cnv_offset,
                &mut res_fused.to_backend_mut(),
                res_col,
                &mut terms,
                &mut scratch_sum.arena(),
            );
        }

        for (idx, &(a_col, b_col)) in term_cols.iter().enumerate() {
            if idx == 0 {
                module.cnv_apply_dft(
                    1,
                    cnv_offset,
                    &mut res_ref.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    a_col,
                    &b_prep.to_backend_ref(),
                    b_col,
                    0,
                    1,
                    &mut scratch_apply.arena(),
                );
            } else {
                module.cnv_apply_dft_add(
                    1,
                    cnv_offset,
                    &mut res_ref.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    a_col,
                    &b_prep.to_backend_ref(),
                    b_col,
                    0,
                    1,
                    &mut scratch_add.arena(),
                );
            }
        }

        // Compare in the normalized coefficient domain.
        module.vec_znx_idft_apply(
            1,
            &mut big_fused.to_backend_mut(),
            0,
            &res_fused.to_backend_ref(),
            res_col,
            &mut scratch_setup.arena(),
        );
        module.vec_znx_idft_apply(
            1,
            &mut big_ref.to_backend_mut(),
            0,
            &res_ref.to_backend_ref(),
            res_col,
            &mut scratch_setup.arena(),
        );

        let host_template = VecZnx::alloc(n, 1, res_size);
        let mut have_backend = upload_vec_znx::<BE, Rg>(&host_template);
        let mut want_backend = upload_vec_znx::<BE, Rg>(&host_template);
        module.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut have_backend),
            base2k,
            res_size * base2k,
            0,
            0,
            &big_fused.to_backend_ref(),
            base2k,
            0,
            &mut [],
            &mut scratch_setup.arena(),
        );
        module.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut want_backend),
            base2k,
            res_size * base2k,
            0,
            0,
            &big_ref.to_backend_ref(),
            base2k,
            0,
            &mut [],
            &mut scratch_setup.arena(),
        );
        let have = download_vec_znx::<BE, Rg>(&have_backend);
        let want = download_vec_znx::<BE, Rg>(&want_backend);
        assert_eq!(have, want, "fused accumulate != per-term sequence (cnv_offset={cnv_offset})");
    }
    convolution_sum_shapes::<M, BE, Rg>(module, n, base2k);
}

/// [`test_convolution_sum`] on shapes reaching every fused path: one-limb right operands at offset 0 summed over the
/// result's width by one to four terms and over several limbs, sums of more terms than a fused batch of 16, Galois
/// reads and right operands of half the degree.
fn convolution_sum_shapes<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    const GALOIS: [i64; 4] = [1, -1, 5, 3];
    let mut source: Source = module.source([3u8; 32]);
    let res_col = 1;
    // (terms, a_size, b_size, res_size, cnv_offset)
    let mut shapes: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for terms in 1..=4 {
        for limbs in [1, 2, 5] {
            shapes.push((terms, limbs, 1, limbs, 0));
        }
    }
    shapes.extend([
        (0, 3, 2, 4, 0),
        (1, 1, 1, 1, 1),
        (3, 3, 1, 3, 1),
        (4, 2, 1, 3, 0),
        (5, 4, 3, 5, 2),
        (17, 3, 4, 6, 1),
        (21, 2, 1, 2, 0),
    ]);
    for b_n in [n, n / 2].into_iter().filter(|&d| d >= BE::MIN_DEGREE) {
        for &(count, a_size, b_size, res_size, cnv_offset) in &shapes {
            let mut a_backend = module.vec_znx_alloc(n, 3, a_size);
            let mut b_backend = module.vec_znx_alloc(b_n, 3, b_size);
            module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
            module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);
            let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, 3, a_size, PrepareHint::Reuse);
            let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(b_n, 3, b_size, PrepareHint::Reuse);
            module.cnv_pvec_left_prepare(
                &mut a_prep.to_backend_mut(),
                &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                &mut poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size)).arena(),
            );
            module.cnv_pvec_right_prepare(
                &mut b_prep.to_backend_mut(),
                &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                &mut poisoned_arena::<BE>(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size)).arena(),
            );
            // Distinct terms below 24: a kernel dropping one term and doubling another cannot match.
            let mut terms: Vec<CnvDftAccTerm<'_, BE, Rg>> = (0..count)
                .map(|t| CnvDftAccTerm {
                    a: a_prep.to_backend_ref(),
                    a_col: t % 3,
                    b: b_prep.to_backend_ref(),
                    b_col: (t / 3) % 3,
                    b_galois: GALOIS[t % 4],
                })
                .collect();
            let apply_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b_size));
            let add_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_add_tmp_bytes(cnv_offset, res_size, a_size, b_size));
            let mut fused: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
            let mut want: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
            // Both destinations start from a product the operations overwrite.
            for res in [&mut fused, &mut want] {
                module.cnv_apply_dft(
                    1,
                    0,
                    &mut res.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    1,
                    &b_prep.to_backend_ref(),
                    0,
                    0,
                    1,
                    &mut poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size)).arena(),
                );
            }
            module.cnv_apply_dft_sum(
                1,
                cnv_offset,
                &mut fused.to_backend_mut(),
                res_col,
                &mut terms,
                &mut poisoned_arena::<BE>(module.cnv_apply_dft_sum_tmp_bytes(cnv_offset, res_size, a_size, b_size)).arena(),
            );
            for (t, term) in terms.iter().enumerate() {
                if t == 0 {
                    module.cnv_apply_dft(
                        1,
                        cnv_offset,
                        &mut want.to_backend_mut(),
                        res_col,
                        &term.a,
                        term.a_col,
                        &term.b,
                        term.b_col,
                        0,
                        term.b_galois,
                        &mut apply_arena().arena(),
                    );
                } else {
                    module.cnv_apply_dft_add(
                        1,
                        cnv_offset,
                        &mut want.to_backend_mut(),
                        res_col,
                        &term.a,
                        term.a_col,
                        &term.b,
                        term.b_col,
                        0,
                        term.b_galois,
                        &mut add_arena().arena(),
                    );
                }
            }
            let have = idft_normalized(module, base2k, &fused, res_col);
            // The empty sum is zero.
            let want = if count == 0 {
                VecZnx::alloc(n, 1, res_size)
            } else {
                idft_normalized(module, base2k, &want, res_col)
            };
            assert_eq!(
                have, want,
                "fused accumulate != per-term sequence (terms={count} a_size={a_size} b_size={b_size} b.n()={b_n} \
                 res_size={res_size} cnv_offset={cnv_offset})"
            );
        }
    }
}

pub fn test_convolution_pairwise<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAdd<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([0u8; 32]);

    let cols: usize = 2;
    let a_size: usize = 15;
    let b_size: usize = 15;
    let res_size: usize = a_size + b_size;

    let mut a_backend = module.vec_znx_alloc(n, cols, a_size);
    let mut b_backend = module.vec_znx_alloc(n, cols, b_size);
    let mut tmp_a = VecZnx::alloc(n, 1, a_size);
    let mut tmp_b = VecZnx::alloc(n, 1, b_size);

    let mut res_want = VecZnx::alloc(n, 1, res_size);
    // Two-column DFT destination written at column 1: covers the
    // column-interleaved `VecZnxDft` indexing of the backend kernels.
    let res_dft_col: usize = 1;
    let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
    let mut res_big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);

    module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
    module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);

    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, cols, a_size, PrepareHint::Reuse);
    let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, b_size, PrepareHint::Reuse);

    let mut scratch_pairwise: PoisonedArena<BE> =
        poisoned_arena(module.cnv_pairwise_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(res_size, a_size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(res_size, b_size))
            .max(module.vec_znx_big_normalize_tmp_bytes())
            .max(module.vec_znx_idft_apply_tmp_bytes())
            .max(module.vec_znx_normalize_tmp_bytes()),
    );

    {
        let mut a_prep_backend = a_prep.to_backend_mut();
        module.cnv_pvec_left_prepare(
            &mut a_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut scratch_setup.arena(),
        );
    }
    {
        let mut b_prep_backend = b_prep.to_backend_mut();
        module.cnv_pvec_right_prepare(
            &mut b_prep_backend,
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut scratch_setup.arena(),
        );
    }

    for col_i in 0..cols {
        for col_j in 0..cols {
            for cnv_offset in 0..res_size {
                module.cnv_pairwise_apply_dft(
                    cnv_offset,
                    &mut res_dft.to_backend_mut(),
                    res_dft_col,
                    &a_prep.to_backend_ref(),
                    &b_prep.to_backend_ref(),
                    col_i,
                    col_j,
                    &mut scratch_pairwise.arena(),
                );

                module.vec_znx_idft_apply(
                    1,
                    &mut res_big.to_backend_mut(),
                    0,
                    &res_dft.to_backend_ref(),
                    res_dft_col,
                    &mut scratch_setup.arena(),
                );

                let res_host_template = VecZnx::alloc(n, 1, res_size);
                let mut res_have_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_have_backend),
                    base2k,
                    res_size * base2k,
                    0,
                    0,
                    &res_big.to_backend_ref(),
                    base2k,
                    0,
                    &mut [],
                    &mut scratch_setup.arena(),
                );
                let res_have = download_vec_znx::<BE, Rg>(&res_have_backend);

                let mut tmp_a_backend = upload_vec_znx::<BE, Rg>(&tmp_a);
                let mut tmp_b_backend = upload_vec_znx::<BE, Rg>(&tmp_b);
                if col_i != col_j {
                    module.vec_znx_add(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut tmp_a_backend),
                        0,
                        &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                        col_i,
                        &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                        col_j,
                    );
                    module.vec_znx_add(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut tmp_b_backend),
                        0,
                        &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                        col_i,
                        &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                        col_j,
                    );
                } else {
                    module.vec_znx_copy(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut tmp_a_backend),
                        0,
                        &vec_znx_backend_ref::<BE, Rg>(&a_backend),
                        col_i,
                    );
                    module.vec_znx_copy(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut tmp_b_backend),
                        0,
                        &vec_znx_backend_ref::<BE, Rg>(&b_backend),
                        col_j,
                    );
                }

                tmp_a = download_vec_znx::<BE, Rg>(&tmp_a_backend);
                tmp_b = download_vec_znx::<BE, Rg>(&tmp_b_backend);

                bivariate_convolution_naive(
                    module,
                    base2k,
                    (cnv_offset + 1) as i64,
                    &mut res_want,
                    0,
                    &tmp_a,
                    0,
                    &tmp_b,
                    0,
                    &mut scratch_setup.arena(),
                );

                assert_eq!(res_want, res_have);
            }
        }
    }
    convolution_pairwise_shapes::<M, BE, Rg>(module, n, base2k);
}

/// [`test_convolution_pairwise`] on [`GATE_SHAPES`], with a result within the product or past it, on two columns and
/// on one, against the naive convolution of the column sums.
fn convolution_pairwise_shapes<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(module: &M, n: usize, base2k: usize)
where
    M: ModuleN
        + ModuleSource
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxAdd<BE, Rg>
        + VecZnxAlloc<BE>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let mut source: Source = module.source([5u8; 32]);
    let res_col = 1;
    // The naive model costs n^2 per pair of limbs, and the gates do not depend on the degree.
    let n = n.min(64);
    for (a_size, b_size, res_size) in GATE_SHAPES {
        let mut a_backend = module.vec_znx_alloc(n, 2, a_size);
        let mut b_backend = module.vec_znx_alloc(n, 2, b_size);
        module.vec_znx_fill_uniform_source_all(17, a_size * 17, &mut a_backend, &mut source);
        module.vec_znx_fill_uniform_source_all(17, b_size * 17, &mut b_backend, &mut source);
        let mut a_sum = module.vec_znx_alloc(n, 1, a_size);
        let mut b_sum = module.vec_znx_alloc(n, 1, b_size);
        for (sum, operand) in [(&mut a_sum, &a_backend), (&mut b_sum, &b_backend)] {
            let operand = vec_znx_backend_ref::<BE, Rg>(operand);
            module.vec_znx_add(1, &mut vec_znx_backend_mut::<BE, Rg>(sum), 0, &operand, 0, &operand, 1);
        }
        let (a, b) = (download_vec_znx::<BE, Rg>(&a_backend), download_vec_znx::<BE, Rg>(&b_backend));
        let (a_sum, b_sum) = (download_vec_znx::<BE, Rg>(&a_sum), download_vec_znx::<BE, Rg>(&b_sum));
        let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, 2, a_size, PrepareHint::Reuse);
        let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, 2, b_size, PrepareHint::Reuse);
        module.cnv_pvec_left_prepare(
            &mut a_prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_backend),
            &mut poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size)).arena(),
        );
        module.cnv_pvec_right_prepare(
            &mut b_prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&b_backend),
            &mut poisoned_arena::<BE>(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size)).arena(),
        );
        let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
        // A product of other columns, which the first offset below overwrites.
        module.cnv_apply_dft(
            1,
            0,
            &mut res_dft.to_backend_mut(),
            res_col,
            &a_prep.to_backend_ref(),
            1,
            &b_prep.to_backend_ref(),
            0,
            0,
            1,
            &mut poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size)).arena(),
        );
        for cnv_offset in gate_offsets(a_size, b_size, res_size) {
            // Columns (0, 1) convolve the column sums, columns (1, 1) the columns alone.
            for (i, j, x, y, col) in [(0, 1, &a_sum, &b_sum, 0), (1, 1, &a, &b, 1)] {
                module.cnv_pairwise_apply_dft(
                    cnv_offset,
                    &mut res_dft.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    &b_prep.to_backend_ref(),
                    i,
                    j,
                    &mut poisoned_arena::<BE>(module.cnv_pairwise_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b_size))
                        .arena(),
                );
                let have = idft_normalized(module, base2k, &res_dft, res_col);
                let mut want = VecZnx::alloc(n, 1, res_size);
                bivariate_convolution_naive(
                    module,
                    base2k,
                    (cnv_offset + 1) as i64,
                    &mut want,
                    0,
                    x,
                    col,
                    y,
                    col,
                    &mut poisoned_arena::<BE>(module.vec_znx_normalize_tmp_bytes()).arena(),
                );
                assert_eq!(
                    want, have,
                    "cnv_pairwise_apply_dft i={i} j={j} a_size={a_size} b_size={b_size} res_size={res_size} \
                     cnv_offset={cnv_offset}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bivariate_convolution_naive<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    module: &M,
    base2k: usize,
    k: i64,
    res: &mut VecZnxOwned<BE::ZnxWord, Rg>,
    res_col: usize,
    a: &VecZnxOwned<BE::ZnxWord, Rg>,
    a_col: usize,
    b: &VecZnxOwned<BE::ZnxWord, Rg>,
    b_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    M: VecZnxNormalizeAssign<BE, Rg>,
{
    for j in 0..res.size() {
        res.zero_at(res_col, j);
    }

    for a_limb in 0..a.size() {
        for b_limb in 0..b.size() {
            let res_scale_abs = k.unsigned_abs() as usize;

            let mut res_limb: usize = a_limb + b_limb + 1;

            if k <= 0 {
                res_limb += res_scale_abs;

                if res_limb < res.size() {
                    ring_convolution_naive_add::<Rg>(res.at_mut(res_col, res_limb), a.at(a_col, a_limb), b.at(b_col, b_limb));
                }
            } else if res_limb >= res_scale_abs {
                res_limb -= res_scale_abs;

                if res_limb < res.size() {
                    ring_convolution_naive_add::<Rg>(res.at_mut(res_col, res_limb), a.at(a_col, a_limb), b.at(b_col, b_limb));
                }
            }
        }
    }

    let mut res_backend = upload_vec_znx::<BE, Rg>(res);
    module.vec_znx_normalize_assign(
        1,
        base2k,
        res_backend.size() * base2k,
        0,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res_backend),
        res_col,
        scratch,
    );
    *res = download_vec_znx::<BE, Rg>(&res_backend);
}

fn bivariate_tensoring_naive<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    module: &M,
    base2k: usize,
    k: i64,
    res: &mut VecZnxOwned<BE::ZnxWord, Rg>,
    a: &VecZnxOwned<BE::ZnxWord, Rg>,
    b: &VecZnxOwned<BE::ZnxWord, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    M: VecZnxNormalizeAssign<BE, Rg>,
{
    let cols = res.cols();

    assert!(res.cols() >= a.cols() + b.cols() - 1);

    res.zero();

    for a_col in 0..a.cols() {
        for a_limb in 0..a.size() {
            for b_col in 0..b.cols() {
                for b_limb in 0..b.size() {
                    let res_scale_abs = k.unsigned_abs() as usize;

                    let mut res_limb: usize = a_limb + b_limb + 1;

                    if k <= 0 {
                        res_limb += res_scale_abs;

                        if res_limb < res.size() {
                            ring_convolution_naive_add::<Rg>(
                                res.at_mut(a_col + b_col, res_limb),
                                a.at(a_col, a_limb),
                                b.at(b_col, b_limb),
                            );
                        }
                    } else if res_limb >= res_scale_abs {
                        res_limb -= res_scale_abs;

                        if res_limb < res.size() {
                            ring_convolution_naive_add::<Rg>(
                                res.at_mut(a_col + b_col, res_limb),
                                a.at(a_col, a_limb),
                                b.at(b_col, b_limb),
                            );
                        }
                    }
                }
            }
        }
    }

    let mut res_backend = upload_vec_znx::<BE, Rg>(res);
    for i in 0..cols {
        module.vec_znx_normalize_assign(
            1,
            base2k,
            res_backend.size() * base2k,
            0,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_backend),
            i,
            scratch,
        );
    }
    *res = download_vec_znx::<BE, Rg>(&res_backend);
}

/// Adds to `res` the product `a b` in the ring `Rg` of degree `res.len()`.
fn ring_convolution_naive_add<Rg: Ring>(res: &mut [i64], a: &[i64], b: &[i64]) {
    if Rg::CYCLOTOMIC_ORDER_FACTOR == Standard::CYCLOTOMIC_ORDER_FACTOR {
        return negacyclic_convolution_naive_add(res, a, b);
    }
    // The conjugate-invariant element `a_0 + sum_j a_j (X^j + X^-j)`, multiplied in the negacyclic ring of degree 2n.
    let n: usize = res.len();
    let unfold = |a: &[i64]| -> Vec<i64> {
        let mut r: Vec<i64> = vec![0; 2 * n];
        r[..n].copy_from_slice(a);
        for j in 1..n {
            r[2 * n - j] = -a[j];
        }
        r
    };
    let mut product: Vec<i64> = vec![0; 2 * n];
    negacyclic_convolution_naive_add(&mut product, &unfold(a), &unfold(b));
    res.iter_mut().zip(&product).for_each(|(r, p)| *r += p);
}

fn negacyclic_convolution_naive_add(res: &mut [i64], a: &[i64], b: &[i64]) {
    let n: usize = res.len();
    for i in 0..n {
        let ai: i64 = a[i];
        let lim: usize = n - i;
        for j in 0..lim {
            res[i + j] += ai * b[j];
        }
        for j in lim..n {
            res[i + j - n] -= ai * b[j];
        }
    }
}

fn negacyclic_convolution_naive(res: &mut [i64], a: &[i64], b: &[i64]) {
    let n: usize = res.len();
    res.fill(0);
    for i in 0..n {
        let ai: i64 = a[i];
        let lim: usize = n - i;
        for j in 0..lim {
            res[i + j] += ai * b[j];
        }
        for j in lim..n {
            res[i + j - n] -= ai * b[j];
        }
    }
}

/// The prepare kernels take their column count from the operand they write
/// and read `a` by it, so `a.cols()` must equal it; `cnv_pvec_self_prepare` writes
/// `right` with `left`'s shape, so the pair must agree in columns and size.
/// Every backend must reject a mismatch, writing nothing, rather than index
/// past an operand.
pub fn test_cnv_prepare_rejects_mismatched_shape<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &crate::layouts::Module<BE>,
) where
    crate::layouts::Module<BE>: CnvPVecAlloc<BE> + CnvOps<BE, Rg>,
{
    let (cols, size) = (2usize, 2usize);
    let mut source = module.source([5u8; 32]);
    let mut operand = |cols: usize, size: usize| {
        let mut a = module.vec_znx_alloc(params.n, cols, size);
        module.vec_znx_fill_uniform_source_all(params.base2k, size * params.base2k, &mut a, &mut source);
        a
    };
    let a_be = operand(cols, size);
    let a_narrow = operand(cols - 1, size);
    let a_short = operand(cols, size - 1);
    let mut scratch_left: PoisonedArena<BE> = poisoned_arena(module.cnv_pvec_left_prepare_tmp_bytes(size, size));
    let mut scratch_right: PoisonedArena<BE> = poisoned_arena(module.cnv_pvec_right_prepare_tmp_bytes(size, size));
    let mut scratch_self: PoisonedArena<BE> = poisoned_arena(module.cnv_pvec_self_prepare_tmp_bytes(size, size));
    let mut scratch_setup: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(size, size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(size, size)),
    );

    macro_rules! rejects {
        ($op:literal, $condition:literal, [$($dst:expr),+], $call:expr) => {{
            let before = [$(BE::to_host_bytes(DataView::data(&$dst))),+];
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $call)).is_err();
            assert!(panicked, concat!($op, " accepted ", $condition, " instead of panicking"));
            assert!(
                before == [$(BE::to_host_bytes(DataView::data(&$dst))),+],
                concat!($op, " wrote its destination before rejecting ", $condition)
            );
        }};
    }

    let mut narrow_left = module.cnv_pvec_left_alloc(params.n, cols - 1, size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut narrow_left.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_narrow),
        &mut scratch_setup.arena(),
    );
    rejects!(
        "cnv_pvec_left_prepare",
        "res.cols() != a.cols()",
        [narrow_left],
        module.cnv_pvec_left_prepare(
            &mut narrow_left.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_be),
            &mut scratch_left.arena(),
        )
    );

    let mut narrow_right = module.cnv_pvec_right_alloc(params.n, cols - 1, size, PrepareHint::Reuse);
    module.cnv_pvec_right_prepare(
        &mut narrow_right.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_narrow),
        &mut scratch_setup.arena(),
    );
    rejects!(
        "cnv_pvec_right_prepare",
        "res.cols() != a.cols()",
        [narrow_right],
        module.cnv_pvec_right_prepare(
            &mut narrow_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_be),
            &mut scratch_right.arena(),
        )
    );

    let mut left = module.cnv_pvec_left_alloc(params.n, cols, size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut left.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_be),
        &mut scratch_setup.arena(),
    );
    let mut short_right = module.cnv_pvec_right_alloc(params.n, cols, size - 1, PrepareHint::Reuse);
    module.cnv_pvec_right_prepare(
        &mut short_right.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_short),
        &mut scratch_setup.arena(),
    );
    rejects!(
        "cnv_pvec_self_prepare",
        "right.size() != left.size()",
        [left, short_right],
        module.cnv_pvec_self_prepare(
            &mut left.to_backend_mut(),
            &mut short_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_be),
            &mut scratch_self.arena(),
        )
    );
    rejects!(
        "cnv_pvec_self_prepare",
        "right.cols() != left.cols()",
        [left, narrow_right],
        module.cnv_pvec_self_prepare(
            &mut left.to_backend_mut(),
            &mut narrow_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&a_be),
            &mut scratch_self.arena(),
        )
    );
}

/// `cnv_by_const_apply` and `cnv_by_const_apply_add` reject a first operand
/// whose degree is not the module degree, and a constant whose degree is not 1,
/// in release builds too: the kernels would otherwise truncate the coefficient
/// loop to the shorter operand or read one coefficient of a polynomial. The
/// destination is left unchanged.
pub fn test_cnv_by_const_rejects_degree_mismatch<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &crate::layouts::Module<BE>,
) where
    crate::layouts::Module<BE>: CnvOps<BE, Rg> + VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    let size = 2usize;
    let mut source = module.source([6u8; 32]);
    let mut operand = |n: usize| {
        let mut x = module.vec_znx_alloc(n, 1, size);
        module.vec_znx_fill_uniform_source_all(params.base2k, size * params.base2k, &mut x, &mut source);
        x
    };
    let (a_half, a_full, b_const, b_full) = (operand(params.n / 2), operand(params.n), operand(1), operand(params.n));
    let mut res: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, 1, size);
    module.vec_znx_big_from_small(1, &mut res.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&b_full), 0);
    let mut scratch_apply: PoisonedArena<BE> = poisoned_arena(module.cnv_by_const_apply_tmp_bytes(0, size, size, size));
    let mut scratch_add: PoisonedArena<BE> = poisoned_arena(module.cnv_by_const_apply_add_tmp_bytes(0, size, size, size));

    for (case, a, b) in [("a.n() != res.n()", &a_half, &b_const), ("b.n() != 1", &a_full, &b_full)] {
        let (a, b) = (vec_znx_backend_ref::<BE, Rg>(a), vec_znx_backend_ref::<BE, Rg>(b));
        for add in [false, true] {
            let before = BE::to_host_bytes(DataView::data(&res));
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if add {
                    module.cnv_by_const_apply_add(1, 0, &mut res.to_backend_mut(), 0, &a, 0, &b, 0, &mut scratch_add.arena())
                } else {
                    module.cnv_by_const_apply(1, 0, &mut res.to_backend_mut(), 0, &a, 0, &b, 0, &mut scratch_apply.arena())
                }
            }))
            .is_err();
            assert!(
                panicked,
                "cnv_by_const_apply (add {add}) accepted {case} instead of panicking"
            );
            assert!(
                before == BE::to_host_bytes(DataView::data(&res)),
                "cnv_by_const_apply (add {add}) wrote its destination before rejecting {case}"
            );
        }
    }
}

/// `switch_ring_{a.n() -> n}(a)` on the backend, a copy when `a` is dense.
fn switch_ring_up<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    module: &M,
    n: usize,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
) -> VecZnx<BE::OwnedBuf, i64, Rg>
where
    M: ModuleN + VecZnxSwitchRing<BE, Rg>,
{
    let mut res = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, a.cols(), a.size()));
    for col in 0..a.cols() {
        module.vec_znx_switch_ring(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            col,
            &vec_znx_backend_ref::<BE, Rg>(a),
            col,
        );
    }
    res
}

/// `idft` of column `res_col` of `res_dft`, normalized at `base2k` over `res_size` limbs.
fn idft_normalized<M, BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    module: &M,
    base2k: usize,
    res_dft: &VecZnxDftOwned<BE, Rg>,
    res_col: usize,
) -> VecZnx<AlignedBuf, i64, Rg>
where
    M: ModuleN
        + ModuleSource
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let n = res_dft.n();
    let res_size = res_dft.size();
    let mut res_big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, res_size);
    module.vec_znx_idft_apply(
        1,
        &mut res_big.to_backend_mut(),
        0,
        &res_dft.to_backend_ref(),
        res_col,
        &mut poisoned_arena::<BE>(module.vec_znx_idft_apply_tmp_bytes()).arena(),
    );
    let mut out = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, 1, res_size));
    module.vec_znx_big_normalize(
        1,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut out),
        base2k,
        res_size * base2k,
        0,
        0,
        &res_big.to_backend_ref(),
        base2k,
        0,
        &mut [],
        &mut poisoned_arena::<BE>(module.vec_znx_big_normalize_tmp_bytes()).arena(),
    );
    download_vec_znx::<BE, Rg>(&out)
}

/// One convolution form under test: it writes `res` from the shared prepared
/// left operand and the given right operand, on poisoned arenas of its own.
type ConvolutionForm<'a, BE, Rg> = dyn Fn(&mut VecZnxDftOwned<BE, Rg>, &CnvPVecROwned<BE, Rg>) + 'a;

/// Embedded operands: a lower-degree right operand, prepared at its own degree under the
/// degree-`n` module, gives the convolution that the dense prepare of
/// `switch_ring_{b_n->n}` of the same input gives, through `cnv_apply_dft`,
/// `cnv_apply_dft_add`, `cnv_apply_dft_sum` and `cnv_pairwise_apply_dft`, compared
/// after `idft` and normalization. The left and self prepares are not embedding-aware, `res` and `a`
/// share one degree: `cnv_pvec_left_prepare` and `cnv_pvec_self_prepare` with a
/// degree-`n/2` input into a degree-`n` destination panic, `cnv_pvec_self_prepare`
/// rejects a `right` whose degree differs from `left`'s, and `cnv_apply_dft`
/// rejects a prepared left operand whose degree differs from `res`'s, and
/// `cnv_apply_dft` rejects a right operand below `BE::MIN_DEGREE` without writing `res`.
pub fn test_convolution_embed<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ModuleN
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxSwitchRing<BE, Rg>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let n = params.n;
    let base2k = params.base2k;
    let cols = 2usize;
    let (a_size, b_size, res_size) = (3usize, 4usize, 6usize);
    let res_col = 1usize;
    let mut source = module.source([3u8; 32]);
    let apply_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let add_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_add_tmp_bytes(0, res_size, a_size, b_size));
    let sum_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_sum_tmp_bytes(0, res_size, a_size, b_size));
    let pairwise_arena = || poisoned_arena::<BE>(module.cnv_pairwise_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let prepare_left_arena = || poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size));
    let prepare_right_arena = || poisoned_arena::<BE>(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size));
    let prepare_self_arena = || poisoned_arena::<BE>(module.cnv_pvec_self_prepare_tmp_bytes(a_size, a_size));

    // The left operand is dense at the module degree, shared by every form.
    let mut a_be = module.vec_znx_alloc(n, cols, a_size);
    module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_be, &mut source);
    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(params.n, cols, a_size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut a_prep.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_be),
        &mut prepare_left_arena().arena(),
    );

    // At params.n == BE::MIN_DEGREE no embedded degree exists below it, so that leg of the
    // sweep runs only the rejection block; the lower-degree prepare under the one module is
    // checked on the full-degree leg.
    for b_n in (1..=4).map(|g| n >> g).filter(|&d| d >= BE::MIN_DEGREE) {
        let mut b_be = module.vec_znx_alloc(b_n, cols, b_size);
        module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_be, &mut source);
        let b_dense = switch_ring_up(module, n, &b_be);

        let mut b_prep_dense: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(params.n, cols, b_size, PrepareHint::Reuse);
        module.cnv_pvec_right_prepare(
            &mut b_prep_dense.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&b_dense),
            &mut prepare_right_arena().arena(),
        );
        // The operand at its own degree, prepared under the same module; the
        // apply below crosses the two degrees.
        let mut b_prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(b_n, cols, b_size, PrepareHint::Reuse);
        module.cnv_pvec_right_prepare(
            &mut b_prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&b_be),
            &mut prepare_right_arena().arena(),
        );

        let label = format!("b.n()={b_n}");
        // Runs `form` on the dense right operand and on the embedded one; both must agree after idft + normalize.
        let check = |what: &str, form: &ConvolutionForm<'_, BE, Rg>| {
            let mut want_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(params.n, 2, res_size);
            let mut have_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(params.n, 2, res_size);
            form(&mut want_dft, &b_prep_dense);
            form(&mut have_dft, &b_prep);
            let want = idft_normalized(module, base2k, &want_dft, res_col);
            let have = idft_normalized(module, base2k, &have_dft, res_col);
            assert_eq!(want, have, "{what} {label}");
        };

        for cnv_offset in [0usize, 1, 3] {
            check(&format!("cnv_apply_dft cnv_offset={cnv_offset}"), &|res, b| {
                module.cnv_apply_dft(
                    1,
                    cnv_offset,
                    &mut res.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    0,
                    &b.to_backend_ref(),
                    1,
                    0,
                    1,
                    &mut apply_arena().arena(),
                );
            });
            check(&format!("cnv_apply_dft_add cnv_offset={cnv_offset}"), &|res, b| {
                // The seed is the same dense product in both runs; only the added term is embedded.
                module.cnv_apply_dft(
                    1,
                    cnv_offset,
                    &mut res.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    1,
                    &b_prep_dense.to_backend_ref(),
                    0,
                    0,
                    1,
                    &mut apply_arena().arena(),
                );
                module.cnv_apply_dft_add(
                    1,
                    cnv_offset,
                    &mut res.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    0,
                    &b.to_backend_ref(),
                    1,
                    0,
                    1,
                    &mut add_arena().arena(),
                );
            });
            check(&format!("cnv_apply_dft_sum cnv_offset={cnv_offset}"), &|res, b| {
                let mut terms = [
                    CnvDftAccTerm {
                        a: a_prep.to_backend_ref(),
                        a_col: 0,
                        b: b.to_backend_ref(),
                        b_col: 1,
                        b_galois: 1,
                    },
                    CnvDftAccTerm {
                        a: a_prep.to_backend_ref(),
                        a_col: 1,
                        b: b.to_backend_ref(),
                        b_col: 0,
                        b_galois: 1,
                    },
                ];
                module.cnv_apply_dft_sum(
                    1,
                    cnv_offset,
                    &mut res.to_backend_mut(),
                    res_col,
                    &mut terms,
                    &mut sum_arena().arena(),
                );
            });
            check(&format!("cnv_pairwise_apply_dft cnv_offset={cnv_offset}"), &|res, b| {
                module.cnv_pairwise_apply_dft(
                    cnv_offset,
                    &mut res.to_backend_mut(),
                    res_col,
                    &a_prep.to_backend_ref(),
                    &b.to_backend_ref(),
                    0,
                    1,
                    &mut pairwise_arena().arena(),
                );
            });
        }
    }

    // A right operand below the backend's minimum degree is rejected, with the dirty destination untouched.
    let below = BE::MIN_DEGREE / 2;
    if below >= 1 {
        let mut dirty: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(params.n, 2, res_size);
        let mut seed_be = module.vec_znx_alloc(n, cols, b_size);
        module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut seed_be, &mut source);
        let mut seed_right: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(params.n, cols, b_size, PrepareHint::Reuse);
        module.cnv_pvec_right_prepare(
            &mut seed_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&seed_be),
            &mut prepare_right_arena().arena(),
        );
        module.cnv_apply_dft(
            1,
            0,
            &mut dirty.to_backend_mut(),
            res_col,
            &a_prep.to_backend_ref(),
            0,
            &seed_right.to_backend_ref(),
            1,
            0,
            1,
            &mut apply_arena().arena(),
        );
        let narrow_right: CnvPVecROwned<BE, Rg> = CnvPVecR::alloc(below, cols, b_size, PrepareHint::Reuse);
        let before = BE::to_host_bytes(DataView::data(&dirty));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.cnv_apply_dft(
                1,
                0,
                &mut dirty.to_backend_mut(),
                res_col,
                &a_prep.to_backend_ref(),
                0,
                &narrow_right.to_backend_ref(),
                1,
                0,
                1,
                &mut apply_arena().arena(),
            );
        }))
        .is_err();
        assert!(panicked, "cnv_apply_dft accepted b.n() < BE::MIN_DEGREE instead of panicking");
        assert!(
            before == BE::to_host_bytes(DataView::data(&dirty)),
            "cnv_apply_dft wrote its destination before rejecting b.n() < BE::MIN_DEGREE"
        );

        // The invalid term comes after more valid terms than any fused group holds.
        let mut terms: Vec<CnvDftAccTerm<'_, BE, Rg>> = (0..17)
            .map(|_| CnvDftAccTerm {
                a: a_prep.to_backend_ref(),
                a_col: 0,
                b: seed_right.to_backend_ref(),
                b_col: 1,
                b_galois: 1,
            })
            .collect();
        terms.push(CnvDftAccTerm {
            a: a_prep.to_backend_ref(),
            a_col: 0,
            b: narrow_right.to_backend_ref(),
            b_col: 1,
            b_galois: 1,
        });
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.cnv_apply_dft_sum(
                1,
                0,
                &mut dirty.to_backend_mut(),
                res_col,
                &mut terms,
                &mut sum_arena().arena(),
            );
        }))
        .is_err();
        assert!(
            panicked,
            "cnv_apply_dft_sum accepted a last term with b.n() < BE::MIN_DEGREE instead of panicking"
        );
        assert!(
            before == BE::to_host_bytes(DataView::data(&dirty)),
            "cnv_apply_dft_sum wrote its destination before rejecting its last term"
        );

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.cnv_pairwise_apply_dft(
                0,
                &mut dirty.to_backend_mut(),
                res_col,
                &a_prep.to_backend_ref(),
                &seed_right.to_backend_ref(),
                0,
                cols,
                &mut pairwise_arena().arena(),
            );
        }))
        .is_err();
        assert!(panicked, "cnv_pairwise_apply_dft accepted j >= cols instead of panicking");
        assert!(
            before == BE::to_host_bytes(DataView::data(&dirty)),
            "cnv_pairwise_apply_dft wrote its destination before rejecting j >= cols"
        );
    }

    // Under the degree-N module the left and self prepares reject a degree-N/2 input.
    let mut half_be = module.vec_znx_alloc(n / 2, cols, a_size);
    module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut half_be, &mut source);
    let mut full_left: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(params.n, cols, a_size, PrepareHint::Reuse);
    let mut full_right: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(params.n, cols, a_size, PrepareHint::Reuse);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_left_prepare(
            &mut full_left.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&half_be),
            &mut prepare_left_arena().arena(),
        );
    }))
    .is_err();
    assert!(panicked, "cnv_pvec_left_prepare accepted a.n() != res.n()");
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_self_prepare(
            &mut full_left.to_backend_mut(),
            &mut full_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&half_be),
            &mut prepare_self_arena().arena(),
        );
    }))
    .is_err();
    assert!(panicked, "cnv_pvec_self_prepare accepted a.n() != left.n()");
    // A degree-n/2 prepared right operand is served by this module like any other
    // degree it covers, so it is only a stand-in for the mismatch check below.
    let mut half_right: CnvPVecROwned<BE, Rg> = CnvPVecR::alloc(n / 2, cols, a_size, PrepareHint::Reuse);

    // `cnv_pvec_self_prepare` prepares one input into both halves, so the two must share a degree:
    // the parallel path writes into `right` at offsets computed from `left`'s degree.
    let mut full_be = module.vec_znx_alloc(n, cols, a_size);
    module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut full_be, &mut source);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_self_prepare(
            &mut full_left.to_backend_mut(),
            &mut half_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&full_be),
            &mut prepare_self_arena().arena(),
        );
    }))
    .is_err();
    assert!(panicked, "cnv_pvec_self_prepare accepted right.n() != left.n()");
    let mut half_left_self: CnvPVecLOwned<BE, Rg> = CnvPVecL::alloc(n / 2, cols, a_size, PrepareHint::Reuse);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_self_prepare(
            &mut half_left_self.to_backend_mut(),
            &mut full_right.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(&half_be),
            &mut prepare_self_arena().arena(),
        );
    }))
    .is_err();
    assert!(panicked, "cnv_pvec_self_prepare accepted right.n() == 2 * left.n()");

    // The left operand of an apply takes the module degree: the entry assert fires
    // before the kernel reads the zeroed half-degree operand.
    let half_left: CnvPVecLOwned<BE, Rg> = CnvPVecL::alloc(n / 2, cols, a_size, PrepareHint::Reuse);
    let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(params.n, 2, res_size);
    let mut b_full: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(params.n, cols, a_size, PrepareHint::Reuse);
    module.cnv_pvec_right_prepare(
        &mut b_full.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&full_be),
        &mut prepare_right_arena().arena(),
    );
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_apply_dft(
            1,
            0,
            &mut res_dft.to_backend_mut(),
            res_col,
            &half_left.to_backend_ref(),
            0,
            &b_full.to_backend_ref(),
            1,
            0,
            1,
            &mut apply_arena().arena(),
        );
    }))
    .is_err();
    assert!(panicked, "cnv_apply_dft accepted a.n() != res.n()");
}

/// The right prepare embeds its input: for every power-of-two degree `d` from `params.n` down to 1,
/// below `BE::MIN_DEGREE` included, `cnv_pvec_right_prepare` of a degree-`d` input into a dirty
/// degree-`params.n` right operand gives through `cnv_apply_dft` the convolution of the input lifted
/// by `vec_znx_switch_ring`, bit for bit after `idft` and normalization, at prepared sizes below, at
/// and above the input's. An input whose degree does not divide the destination's is rejected
/// without writing the destination.
pub fn test_convolution_embed_right_prepare<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: ModuleN
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxSwitchRing<BE, Rg>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let n = params.n;
    let base2k = params.base2k;
    let cols = 2usize;
    let (a_size, b_size, res_size) = (3usize, 3usize, 6usize);
    let res_col = 1usize;
    let mut source = module.source([7u8; 32]);

    let mut a_be = module.vec_znx_alloc(n, cols, a_size);
    module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_be, &mut source);
    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, cols, a_size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut a_prep.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_be),
        &mut poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size)).arena(),
    );
    let mut dirty_be = module.vec_znx_alloc(n, cols, b_size + 1);
    module.vec_znx_fill_uniform_source_all(base2k, (b_size + 1) * base2k, &mut dirty_be, &mut source);

    let prepare = |res: &mut CnvPVecROwned<BE, Rg>, b: &VecZnx<BE::OwnedBuf, i64, Rg>| {
        let arena = module.cnv_pvec_right_prepare_tmp_bytes(res.size(), b.size());
        module.cnv_pvec_right_prepare(
            &mut res.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(b),
            &mut poisoned_arena::<BE>(arena).arena(),
        );
    };
    let apply = |b: &CnvPVecROwned<BE, Rg>, cnv_offset: usize| {
        let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
        let arena = module.cnv_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b.size());
        module.cnv_apply_dft(
            1,
            cnv_offset,
            &mut res_dft.to_backend_mut(),
            res_col,
            &a_prep.to_backend_ref(),
            0,
            &b.to_backend_ref(),
            1,
            0,
            1,
            &mut poisoned_arena::<BE>(arena).arena(),
        );
        idft_normalized(module, base2k, &res_dft, res_col)
    };

    for d in (0..=n.trailing_zeros()).map(|g| n >> g) {
        let mut b_be = module.vec_znx_alloc(d, cols, b_size);
        module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_be, &mut source);
        let b_lifted = switch_ring_up(module, n, &b_be);
        for prep_size in [b_size - 1, b_size, b_size + 1] {
            let mut want: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, prep_size, PrepareHint::Reuse);
            prepare(&mut want, &b_lifted);
            let mut have: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, prep_size, PrepareHint::Reuse);
            prepare(&mut have, &dirty_be);
            prepare(&mut have, &b_be);
            for cnv_offset in [0usize, 2] {
                assert_eq!(
                    apply(&want, cnv_offset),
                    apply(&have, cnv_offset),
                    "b.n()={d} res.size()={prep_size} cnv_offset={cnv_offset}"
                );
            }
        }
    }

    let wide_be = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(2 * n, cols, b_size));
    let mut res: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(n, cols, b_size, PrepareHint::Reuse);
    prepare(&mut res, &dirty_be);
    let before = BE::to_host_bytes(DataView::data(&res));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&mut res, &wide_be))).is_err();
    assert!(panicked, "cnv_pvec_right_prepare accepted a.n() > res.n()");
    assert!(
        before == BE::to_host_bytes(DataView::data(&res)),
        "cnv_pvec_right_prepare wrote its destination before rejecting a.n() > res.n()"
    );
}

/// Galois reads: the apply of a prepared right operand `b` through `σ_p` equals, bit for bit after `idft` and
/// normalization, the identity apply of the operand prepared from `σ_p` of the coefficients of `b`, for
/// `cnv_apply_dft`, `cnv_apply_dft_add` and `cnv_apply_dft_sum` (the sum mixing two Galois elements), on dense and
/// embedded right operands; an even `b_galois` is rejected.
pub fn test_convolution_galois<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ModuleN
        + CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxAutomorphism<BE, Rg>
        + VecZnxFillUniformSourceAll<BE, Rg>,
{
    let n = params.n;
    let base2k = params.base2k;
    let cols = 2usize;
    let (a_size, b_size, res_size) = (3usize, 4usize, 6usize);
    let res_col = 1usize;
    let mut source = module.source([5u8; 32]);
    let apply_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_tmp_bytes(0, res_size, a_size, b_size));
    let add_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_add_tmp_bytes(0, res_size, a_size, b_size));
    let sum_arena = || poisoned_arena::<BE>(module.cnv_apply_dft_sum_tmp_bytes(0, res_size, a_size, b_size));
    let prepare_left_arena = || poisoned_arena::<BE>(module.cnv_pvec_left_prepare_tmp_bytes(a_size, a_size));
    let prepare_right_arena = || poisoned_arena::<BE>(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size));
    let mut a_be = module.vec_znx_alloc(n, cols, a_size);
    module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_be, &mut source);
    let mut a_prep: CnvPVecLOwned<BE, Rg> = module.cnv_pvec_left_alloc(n, cols, a_size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut a_prep.to_backend_mut(),
        &vec_znx_backend_ref::<BE, Rg>(&a_be),
        &mut prepare_left_arena().arena(),
    );

    let a_ref = &a_prep;
    let prepare_right = |b: &VecZnx<BE::OwnedBuf, i64, Rg>| {
        let mut prep: CnvPVecROwned<BE, Rg> = module.cnv_pvec_right_alloc(b.n(), cols, b_size, PrepareHint::Reuse);
        module.cnv_pvec_right_prepare(
            &mut prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Rg>(b),
            &mut prepare_right_arena().arena(),
        );
        prep
    };
    let automorphism = |p: i64, b: &VecZnx<BE::OwnedBuf, i64, Rg>| {
        let mut res = module.vec_znx_alloc(b.n(), cols, b_size);
        for col in 0..cols {
            module.vec_znx_automorphism(
                1,
                p,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                col,
                &vec_znx_backend_ref::<BE, Rg>(b),
                col,
            );
        }
        res
    };

    for b_n in (0..=2).map(|g| n >> g).filter(|&d| d >= BE::MIN_DEGREE) {
        let mut b_be = module.vec_znx_alloc(b_n, cols, b_size);
        module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_be, &mut source);
        let b_prep = prepare_right(&b_be);
        let b_auto5 = prepare_right(&automorphism(5, &b_be));
        let auto5_ref = &b_auto5;
        let two_n = 2 * b_n as i64;
        for p in [1i64, 5, 25, 3, -1, two_n - 1, two_n + 5, 4 * two_n - 7] {
            let b_auto = prepare_right(&automorphism(p, &b_be));
            let label = format!("b.n()={b_n} p={p}");
            let check = |what: &str, want_form: &ConvolutionForm<'_, BE, Rg>, have_form: &ConvolutionForm<'_, BE, Rg>| {
                let mut want_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
                let mut have_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
                want_form(&mut want_dft, &b_auto);
                have_form(&mut have_dft, &b_prep);
                let want = idft_normalized(module, base2k, &want_dft, res_col);
                let have = idft_normalized(module, base2k, &have_dft, res_col);
                assert_eq!(want, have, "{what} {label}");
            };
            for cnv_offset in [0usize, 1, 3] {
                let apply = |galois: i64| {
                    move |res: &mut VecZnxDftOwned<BE, Rg>, b: &CnvPVecROwned<BE, Rg>| {
                        module.cnv_apply_dft(
                            1,
                            cnv_offset,
                            &mut res.to_backend_mut(),
                            res_col,
                            &a_ref.to_backend_ref(),
                            0,
                            &b.to_backend_ref(),
                            1,
                            0,
                            galois,
                            &mut apply_arena().arena(),
                        );
                    }
                };
                check(&format!("cnv_apply_dft cnv_offset={cnv_offset}"), &apply(1), &apply(p));
                let add = |galois: i64| {
                    move |res: &mut VecZnxDftOwned<BE, Rg>, b: &CnvPVecROwned<BE, Rg>| {
                        module.cnv_apply_dft(
                            1,
                            cnv_offset,
                            &mut res.to_backend_mut(),
                            res_col,
                            &a_ref.to_backend_ref(),
                            1,
                            &b.to_backend_ref(),
                            0,
                            0,
                            galois,
                            &mut apply_arena().arena(),
                        );
                        module.cnv_apply_dft_add(
                            1,
                            cnv_offset,
                            &mut res.to_backend_mut(),
                            res_col,
                            &a_ref.to_backend_ref(),
                            0,
                            &b.to_backend_ref(),
                            1,
                            0,
                            galois,
                            &mut add_arena().arena(),
                        );
                    }
                };
                check(&format!("cnv_apply_dft_add cnv_offset={cnv_offset}"), &add(1), &add(p));
                // Term 0 reads `b` through `p` (want: the pre-automorphed operand); term 1 reads `b` through `5`
                // (want: `b_auto5`).
                let sum = |first_galois: i64, second_is_b: bool, second_galois: i64| {
                    move |res: &mut VecZnxDftOwned<BE, Rg>, b: &CnvPVecROwned<BE, Rg>| {
                        let mut terms = [
                            CnvDftAccTerm {
                                a: a_ref.to_backend_ref(),
                                a_col: 0,
                                b: b.to_backend_ref(),
                                b_col: 1,
                                b_galois: first_galois,
                            },
                            CnvDftAccTerm {
                                a: a_ref.to_backend_ref(),
                                a_col: 1,
                                b: (if second_is_b { b } else { auto5_ref }).to_backend_ref(),
                                b_col: 0,
                                b_galois: second_galois,
                            },
                        ];
                        module.cnv_apply_dft_sum(
                            1,
                            cnv_offset,
                            &mut res.to_backend_mut(),
                            res_col,
                            &mut terms,
                            &mut sum_arena().arena(),
                        );
                    }
                };
                check(
                    &format!("cnv_apply_dft_sum cnv_offset={cnv_offset}"),
                    &sum(1, false, 1),
                    &sum(p, true, 5),
                );
            }
        }
    }

    let mut b_be = module.vec_znx_alloc(n, cols, b_size);
    module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_be, &mut source);
    let b_prep = prepare_right(&b_be);
    let mut res_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 2, res_size);
    // A product the rejected terms below would overwrite: a rejection must leave it in place.
    module.cnv_apply_dft(
        1,
        0,
        &mut res_dft.to_backend_mut(),
        res_col,
        &a_ref.to_backend_ref(),
        0,
        &b_prep.to_backend_ref(),
        1,
        0,
        1,
        &mut apply_arena().arena(),
    );
    let mut expect_rejected = |what: &str, run: &mut dyn FnMut(&mut VecZnxDftOwned<BE, Rg>)| {
        let before = idft_normalized(module, base2k, &res_dft, res_col);
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut res_dft)));
        let payload = rejected.expect_err(what);
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        assert_eq!(message, "convolution: b_galois must be odd", "{what}");
        let after = idft_normalized(module, base2k, &res_dft, res_col);
        assert_eq!(before, after, "{what}: res written before the rejection");
    };
    expect_rejected("cnv_apply_dft rejects an even b_galois", &mut |res| {
        module.cnv_apply_dft(
            1,
            0,
            &mut res.to_backend_mut(),
            res_col,
            &a_ref.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            1,
            0,
            4,
            &mut apply_arena().arena(),
        );
    });
    expect_rejected("cnv_apply_dft_add rejects an even b_galois", &mut |res| {
        module.cnv_apply_dft_add(
            1,
            0,
            &mut res.to_backend_mut(),
            res_col,
            &a_ref.to_backend_ref(),
            0,
            &b_prep.to_backend_ref(),
            1,
            0,
            4,
            &mut add_arena().arena(),
        );
    });
    // 17 terms put the even one past a fused group of 16.
    for count in [2usize, 17] {
        expect_rejected(
            &format!("cnv_apply_dft_sum rejects an even b_galois in term {}", count - 1),
            &mut |res| {
                let mut terms: Vec<_> = (0..count)
                    .map(|t| CnvDftAccTerm {
                        a: a_ref.to_backend_ref(),
                        a_col: 1,
                        b: b_prep.to_backend_ref(),
                        b_col: 0,
                        b_galois: if t + 1 == count { 4 } else { 1 },
                    })
                    .collect();
                module.cnv_apply_dft_sum(1, 0, &mut res.to_backend_mut(), res_col, &mut terms, &mut sum_arena().arena());
            },
        );
    }
}
