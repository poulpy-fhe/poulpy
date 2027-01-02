use super::{
    TestParams, download_vec_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref, vec_znx_big::check_empty_normalize,
    window::download_big,
};
use crate::layouts::VecZnxBigToBackendMut;
use crate::layouts::VecZnxBigToBackendRef;
use crate::layouts::VecZnxDftToBackendMut;
use crate::layouts::VecZnxDftToBackendRef;

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        VecZnxAutomorphism, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigFromSmall, VecZnxBigNormalize,
        VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxDftAdd, VecZnxDftAddAssign, VecZnxDftAlloc,
        VecZnxDftApply, VecZnxDftAutomorphism, VecZnxDftAutomorphismAddWithPlanTmpBytes, VecZnxDftAutomorphismPlan,
        VecZnxDftCopy, VecZnxDftSub, VecZnxDftSubAssign, VecZnxDftSubNegateAssign, VecZnxDftZero, VecZnxFillUniformSourceAll,
        VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeCarryTmpBytes,
        VecZnxIdftNormalizeTmpBytes, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes,
    },
    layouts::{
        Module, Ring, RoundingCarry, RoundingWitness, VecZnx, VecZnxOwned, VecZnxShape, VecZnxToBackendMut, VecZnxToBackendRef,
        ZnxView, ZnxViewMut, rounding_remainder_size,
    },
    source::Source,
};

use crate::layouts::VecZnxBigOwned;
use crate::layouts::VecZnxDftOwned;

/// Invalid operands must be rejected before any destination bytes are changed.
///
/// Extra backing limbs keep the regression cases in bounds even if a kernel
/// accidentally uses the invalid column or the result degree for a source.
pub fn test_vec_znx_dft_rejects_invalid_operands<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxDftApply<BE, Rg>
        + VecZnxDftAdd<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxDftSub<BE, Rg>
        + VecZnxDftSubAssign<BE, Rg>
        + VecZnxDftSubNegateAssign<BE, Rg>
        + VecZnxDftCopy<BE, Rg>
        + VecZnxDftZero<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes,
{
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (n, cols) = (params.n, 2);
    let other_n = if n == params.size { n / 2 } else { params.size };
    assert!(other_n >= BE::MIN_DEGREE && other_n != n);
    let seeded = |degree, size| {
        let mut input = module.vec_znx_alloc(degree, cols, 2 * (size + 1));
        module.vec_znx_fill_uniform_source_all(8, 8 * input.size(), &mut input, &mut module.source([17; 32]));
        dft_of_uploaded_vec_znx(module, &input, 1, 0).with_shape(VecZnxShape::new(degree, cols, size))
    };
    let plan = module.vec_znx_dft_automorphism_plan(n, 5);

    for size in [0, 3] {
        let b = seeded(n, size);
        for (degree, res_col, a_col) in [(n, cols, 0), (n, 0, cols), (other_n, 0, 0)] {
            let a = seeded(degree, size);
            let mut res = seeded(n, size);
            let mut scratch = poisoned_arena(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(size, size));
            macro_rules! rejects {
                ($op:expr) => {{
                    let before = BE::to_host_bytes(&res.data);
                    let panicked = catch_unwind(AssertUnwindSafe(|| $op)).is_err();
                    assert!(
                        before == BE::to_host_bytes(&res.data),
                        "{} wrote before rejecting its operands",
                        stringify!($op)
                    );
                    assert!(
                        panicked,
                        "{} accepted degree={degree}, res_col={res_col}, a_col={a_col}, size={size}",
                        stringify!($op)
                    );
                }};
            }
            rejects!(module.vec_znx_dft_add(
                1,
                &mut res.to_backend_mut(),
                res_col,
                &a.to_backend_ref(),
                a_col,
                &b.to_backend_ref(),
                0
            ));
            rejects!(module.vec_znx_dft_add(
                1,
                &mut res.to_backend_mut(),
                res_col,
                &b.to_backend_ref(),
                0,
                &a.to_backend_ref(),
                a_col
            ));
            rejects!(module.vec_znx_dft_sub(
                1,
                &mut res.to_backend_mut(),
                res_col,
                &a.to_backend_ref(),
                a_col,
                &b.to_backend_ref(),
                0
            ));
            rejects!(module.vec_znx_dft_sub(
                1,
                &mut res.to_backend_mut(),
                res_col,
                &b.to_backend_ref(),
                0,
                &a.to_backend_ref(),
                a_col
            ));
            rejects!(module.vec_znx_dft_add_assign(1, &mut res.to_backend_mut(), res_col, &a.to_backend_ref(), a_col));
            rejects!(module.vec_znx_dft_sub_assign(1, &mut res.to_backend_mut(), res_col, &a.to_backend_ref(), a_col));
            rejects!(module.vec_znx_dft_sub_negate_assign(1, &mut res.to_backend_mut(), res_col, &a.to_backend_ref(), a_col));
            rejects!(module.vec_znx_dft_copy(1, 1, 0, &mut res.to_backend_mut(), res_col, &a.to_backend_ref(), a_col));
            // An offset past the source must not hide an invalid column/degree.
            rejects!(module.vec_znx_dft_copy(1, 1, size, &mut res.to_backend_mut(), res_col, &a.to_backend_ref(), a_col));
            rejects!(module.vec_znx_dft_automorphism_with_plan(
                1,
                &plan,
                &mut res.to_backend_mut(),
                res_col,
                &a.to_backend_ref(),
                a_col
            ));
            rejects!(module.vec_znx_dft_automorphism_add_with_plan(
                1,
                &plan,
                &mut res.to_backend_mut(),
                res_col,
                &a.to_backend_ref(),
                a_col,
                &mut scratch.arena()
            ));
            if res_col == cols {
                rejects!(module.vec_znx_dft_zero(1, &mut res.to_backend_mut(), res_col));
            }
        }
    }
}

/// Forward and inverse transforms reject invalid shapes before touching either
/// their result or an in-place input, including empty vectors.
pub fn test_vec_znx_dft_transforms_reject_invalid_operands<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxDftApply<BE, Rg> + VecZnxIdftApply<BE, Rg> + VecZnxIdftApplyTmpBytes,
{
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (n, cols) = (params.n, 2);
    let other_n = if n == params.size { n / 2 } else { params.size };
    assert!(other_n >= BE::MIN_DEGREE && other_n != n);
    for size in [0, 3] {
        for (degree, res_col, a_col) in [(n, cols, 0), (n, 0, cols), (other_n, 0, 0)] {
            let mut input = module.vec_znx_alloc(degree, cols, 2 * (size + 1));
            module.vec_znx_fill_uniform_source_all(8, 8 * input.size(), &mut input, &mut module.source([23; 32]));
            let a = dft_of_uploaded_vec_znx(module, &input, 1, 0).with_shape(VecZnxShape::new(degree, cols, size));
            let input = input.with_shape(VecZnxShape::new(degree, cols, size));
            let mut res = module
                .vec_znx_dft_alloc(n, cols, 2 * (size + 1))
                .with_shape(VecZnxShape::new(n, cols, size));
            macro_rules! rejects {
                ($dst:ident, $op:expr) => {{
                    let before = BE::to_host_bytes(&$dst.data);
                    let panicked = catch_unwind(AssertUnwindSafe(|| $op)).is_err();
                    assert!(
                        before == BE::to_host_bytes(&$dst.data),
                        "{} wrote before rejecting its operands",
                        stringify!($op)
                    );
                    assert!(
                        panicked,
                        "{} accepted degree={degree}, res_col={res_col}, a_col={a_col}, size={size}",
                        stringify!($op)
                    );
                }};
            }
            rejects!(
                res,
                module.vec_znx_dft_apply(
                    1,
                    1,
                    0,
                    &mut res.to_backend_mut(),
                    res_col,
                    &vec_znx_backend_ref::<BE, Rg>(&input),
                    a_col
                )
            );
            rejects!(
                res,
                module.vec_znx_dft_apply(
                    1,
                    1,
                    size,
                    &mut res.to_backend_mut(),
                    res_col,
                    &vec_znx_backend_ref::<BE, Rg>(&input),
                    a_col
                )
            );

            let mut big = module
                .vec_znx_big_alloc(n, cols, 2 * (size + 1))
                .with_shape(VecZnxShape::new(n, cols, size));
            let mut scratch = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
            rejects!(
                big,
                module.vec_znx_idft_apply(
                    1,
                    &mut big.to_backend_mut(),
                    res_col,
                    &a.to_backend_ref(),
                    a_col,
                    &mut scratch.arena()
                )
            );
        }
    }
}

pub(crate) fn idft_into_alloc<BE, Rg: Ring>(module: &Module<BE>, a: &VecZnxDftOwned<BE, Rg>) -> VecZnxBigOwned<BE, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxIdftApply<BE, Rg> + VecZnxIdftApplyTmpBytes,
{
    let mut res = module.vec_znx_big_alloc(a.n(), a.cols(), a.size());
    let mut scratch = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
    for j in 0..a.cols() {
        module.vec_znx_idft_apply(1, &mut res.to_backend_mut(), j, &a.to_backend_ref(), j, &mut scratch.arena());
    }
    res
}

pub(crate) fn dft_of_uploaded_vec_znx<BE, Rg: Ring>(
    module: &Module<BE>,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
    steps: usize,
    offset: usize,
) -> VecZnxDftOwned<BE, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxDftAlloc<BE> + VecZnxDftApply<BE, Rg>,
{
    let mut out = module.vec_znx_dft_alloc(a.n(), a.cols(), a.size());
    for j in 0..a.cols() {
        module.vec_znx_dft_apply(
            1,
            steps,
            offset,
            &mut out.to_backend_mut(),
            j,
            &<VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(a),
            j,
        );
    }
    out
}

fn normalize_big_to_host<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    big: &VecZnxBigOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg>,
{
    let mut backend = module.vec_znx_alloc(big.n(), big.cols(), big.size());
    for j in 0..big.cols() {
        module.vec_znx_big_normalize(
            1,
            &mut <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut backend),
            base2k,
            big.size() * base2k,
            0,
            j,
            &big.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch.arena(),
        );
    }
    download_vec_znx::<BE, Rg>(&backend)
}

fn idft_to_host<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    dft: &VecZnxDftOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxIdftApply<BE, Rg> + VecZnxIdftApplyTmpBytes + VecZnxBigNormalize<BE, Rg>,
{
    let big = idft_into_alloc(module, dft);
    normalize_big_to_host(module, base2k, &big, scratch)
}

pub(crate) fn idft_apply_to_host<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    dft: &VecZnxDftOwned<BE, Rg>,
    res_size: usize,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxIdftApply<BE, Rg> + VecZnxIdftApplyTmpBytes + VecZnxBigNormalize<BE, Rg>,
{
    let mut big = module.vec_znx_big_alloc(dft.n(), dft.cols(), res_size);
    let mut scratch_idft = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
    for j in 0..dft.cols() {
        module.vec_znx_idft_apply(
            1,
            &mut big.to_backend_mut(),
            j,
            &dft.to_backend_ref(),
            j,
            &mut scratch_idft.arena(),
        );
    }
    normalize_big_to_host(module, base2k, &big, scratch)
}

pub fn test_vec_znx_dft_add<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAdd<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftAdd<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)), 1, 0);

        for b_size in [1, 2, 3, 4] {
            let mut b = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);
            let b_dft_ref = dft_of_uploaded_vec_znx(module_ref, &b, 1, 0);
            let b_dft_test =
                dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&b)), 1, 0);

            for res_size in [1, 2, 3, 4] {
                let res_init = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &upload_vec_znx::<BR, Rg>(&res_init), 1, 0);
                let mut res_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&res_init), 1, 0);

                for i in 0..cols {
                    module_ref.vec_znx_dft_add(
                        1,
                        &mut res_dft_ref.to_backend_mut(),
                        i,
                        &a_dft_ref.to_backend_ref(),
                        i,
                        &b_dft_ref.to_backend_ref(),
                        i,
                    );
                    module_test.vec_znx_dft_add(
                        1,
                        &mut res_dft_test.to_backend_mut(),
                        i,
                        &a_dft_test.to_backend_ref(),
                        i,
                        &b_dft_test.to_backend_ref(),
                        i,
                    );
                }

                let res_ref = idft_to_host(module_ref, base2k, &res_dft_ref, &mut scratch_ref);
                let res_test = idft_to_host(module_test, base2k, &res_dft_test, &mut scratch_test);
                assert_eq!(res_ref, res_test);
            }
        }
    }
}

pub fn test_vec_znx_dft_add_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAddAssign<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftAddAssign<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let _n = params.n;
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)), 1, 0);

        for _res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut res, &mut source);
            let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &res, 1, 0);
            let mut res_dft_test = dft_of_uploaded_vec_znx(
                module_test,
                &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)),
                1,
                0,
            );

            for i in 0..cols {
                module_ref.vec_znx_dft_add_assign(1, &mut res_dft_ref.to_backend_mut(), i, &a_dft_ref.to_backend_ref(), i);
                module_test.vec_znx_dft_add_assign(1, &mut res_dft_test.to_backend_mut(), i, &a_dft_test.to_backend_ref(), i);
            }

            let res_ref = idft_to_host(module_ref, base2k, &res_dft_ref, &mut scratch_ref);
            let res_test = idft_to_host(module_test, base2k, &res_dft_test, &mut scratch_test);
            assert_eq!(res_ref, res_test);
        }
    }
}

/// `step == 0` is outside the contract of `vec_znx_dft_apply` and
/// `vec_znx_dft_copy`. Every kernel must reject it, writing nothing, rather
/// than read the same source limb into every output limb.
pub fn test_vec_znx_dft_rejects_zero_step<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxDftAlloc<BE> + VecZnxDftApply<BE, Rg> + VecZnxDftCopy<BE, Rg>,
{
    let (cols, size) = (1usize, 2usize);
    let mut source = module.source([7u8; 32]);
    let mut a_be = module.vec_znx_alloc(params.n, cols, size);
    module.vec_znx_fill_uniform_source_all(params.base2k, size * params.base2k, &mut a_be, &mut source);
    let mut seed = module.vec_znx_alloc(params.n, cols, size);
    module.vec_znx_fill_uniform_source_all(params.base2k, size * params.base2k, &mut seed, &mut source);

    macro_rules! rejects {
        ($op:literal, $dst:ident, $call:expr) => {{
            let before = BE::to_host_bytes(&$dst.data);
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $call)).is_err();
            assert!(panicked, concat!($op, " accepted step == 0 instead of panicking"));
            assert!(
                before == BE::to_host_bytes(&$dst.data),
                concat!($op, " wrote its destination before rejecting step == 0")
            );
        }};
    }

    let mut dft = dft_of_uploaded_vec_znx(module, &seed, 1, 0);
    rejects!(
        "vec_znx_dft_apply",
        dft,
        module.vec_znx_dft_apply(
            1,
            0,
            0,
            &mut dft.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&a_be),
            0
        )
    );

    let src = dft_of_uploaded_vec_znx(module, &seed, 1, 0);
    let mut res = dft_of_uploaded_vec_znx(module, &seed, 1, 0);
    rejects!(
        "vec_znx_dft_copy",
        res,
        module.vec_znx_dft_copy(1, 0, 0, &mut res.to_backend_mut(), 0, &src.to_backend_ref(), 0)
    );
}

pub fn test_vec_znx_dft_copy<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftCopy<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftCopy<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 6, 11] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_host = download_vec_znx::<BR, Rg>(&a);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&a_host), 1, 0);

        for res_size in [1, 2, 6, 11] {
            for step_offset in [[1, 0], [1, 1], [1, 2], [2, 2]] {
                let steps = step_offset[0];
                let offset = step_offset[1];
                let mut res_init = poisoned_host(params.n, cols, res_size);
                let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &upload_vec_znx::<BR, Rg>(&res_init), 1, 0);
                let mut res_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&res_init), 1, 0);

                for i in 0..cols {
                    module_ref.vec_znx_dft_copy(
                        1,
                        steps,
                        offset,
                        &mut res_dft_ref.to_backend_mut(),
                        i,
                        &a_dft_ref.to_backend_ref(),
                        i,
                    );
                    module_test.vec_znx_dft_copy(
                        1,
                        steps,
                        offset,
                        &mut res_dft_test.to_backend_mut(),
                        i,
                        &a_dft_test.to_backend_ref(),
                        i,
                    );
                }

                for col in 0..cols {
                    set_expected_idft_column(&mut res_init, col, &a_host, steps, offset);
                }
                let big_ref = idft_into_alloc(module_ref, &res_dft_ref);
                let big_test = idft_into_alloc(module_test, &res_dft_test);
                assert_idft_integer_limbs(module_ref, &big_ref, &res_init, &mut scratch_ref);
                assert_idft_integer_limbs(module_test, &big_test, &res_init, &mut scratch_test);
            }
        }
    }
}

// Observe each integer limb separately through HAL normalization and coefficient
// transfers. Three 62-bit limbs retain the entire supported big-word range:
// shifting a single input limb by -124 gives a / 2^186. This prevents carries
// between input limbs or reduction modulo the sampling base from hiding errors.
fn assert_idft_integer_limbs<BE, Rg: Ring>(
    module: &Module<BE>,
    big: &VecZnxBigOwned<BE, Rg>,
    expected: &VecZnxOwned<i64, Rg>,
    scratch: &mut PoisonedArena<BE>,
) where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg>,
{
    assert_eq!(big.shape(), expected.shape());
    let mut observed = module.vec_znx_alloc(big.n(), 1, 3);
    for col in 0..big.cols() {
        for limb in 0..big.size() {
            module.vec_znx_big_normalize(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut observed),
                62,
                186,
                -124,
                0,
                &big.to_backend_ref().window_limbs(limb, 1, 1),
                62,
                col,
                &mut [],
                &mut scratch.arena(),
            );
            let observed = download_vec_znx::<BE, Rg>(&observed);
            assert!(observed.at(0, 0).iter().all(|&x| x == 0), "col {col}, limb {limb}: high bits");
            assert!(observed.at(0, 1).iter().all(|&x| x == 0), "col {col}, limb {limb}: high bits");
            assert_eq!(observed.at(0, 2), expected.at(col, limb), "col {col}, limb {limb}");
        }
    }
}

fn poisoned_host<Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnxOwned<i64, Rg> {
    let mut host = VecZnxOwned::<i64, Rg>::alloc(n, cols, size);
    for col in 0..cols {
        for limb in 0..size {
            host.at_mut(col, limb).fill(17 + col as i64);
        }
    }
    host
}

fn poison_idft_destination<BE, Rg: Ring>(module: &Module<BE>, host: &VecZnxOwned<i64, Rg>) -> VecZnxBigOwned<BE, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    let uploaded = upload_vec_znx::<BE, Rg>(host);
    let mut big = module.vec_znx_big_alloc(host.n(), host.cols(), host.size());
    for col in 0..host.cols() {
        module.vec_znx_big_from_small(
            1,
            &mut big.to_backend_mut(),
            col,
            &vec_znx_backend_ref::<BE, Rg>(&uploaded),
            col,
        );
    }
    big
}

fn set_expected_idft_column<Rg: Ring>(
    expected: &mut VecZnxOwned<i64, Rg>,
    col: usize,
    a: &VecZnxOwned<i64, Rg>,
    step: usize,
    offset: usize,
) {
    for limb in 0..expected.size() {
        let source_limb = offset + limb * step;
        if source_limb < a.size() {
            expected.at_mut(col, limb).copy_from_slice(a.at(col, source_limb));
        } else {
            expected.at_mut(col, limb).fill(0);
        }
    }
}

pub fn test_vec_znx_idft_apply<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftApply<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes,
    Module<BT>: VecZnxDftApply<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes,
{
    assert_eq!(module_ref.n(), module_test.n());
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref_idft = poisoned_arena(module_ref.vec_znx_idft_apply_tmp_bytes());
    let mut scratch_test_idft = poisoned_arena(module_test.vec_znx_idft_apply_tmp_bytes());
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(params.base2k, a_size * params.base2k, &mut a, &mut source);
        let a_host = download_vec_znx::<BR, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            for [step, offset] in [[1, 0], [1, 1], [1, 2], [2, 2]] {
                let dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, step, offset);
                let dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&a_host), step, offset);
                let mut expected = poisoned_host(params.n, cols, res_size);
                let mut big_ref = poison_idft_destination(module_ref, &expected);
                let mut big_test = poison_idft_destination(module_test, &expected);
                // Repeating the immutable operation also checks source preservation.
                for _ in 0..2 {
                    for col in 0..cols {
                        module_ref.vec_znx_idft_apply(
                            1,
                            &mut big_ref.to_backend_mut(),
                            col,
                            &dft_ref.to_backend_ref(),
                            col,
                            &mut scratch_ref_idft.arena(),
                        );
                        module_test.vec_znx_idft_apply(
                            1,
                            &mut big_test.to_backend_mut(),
                            col,
                            &dft_test.to_backend_ref(),
                            col,
                            &mut scratch_test_idft.arena(),
                        );
                        set_expected_idft_column(&mut expected, col, &a_host, step, offset);
                        assert_idft_integer_limbs(module_ref, &big_ref, &expected, &mut scratch_ref);
                        assert_idft_integer_limbs(module_test, &big_test, &expected, &mut scratch_test);
                    }
                }
            }
        }
    }
}

pub fn test_vec_znx_dft_sub<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftSub<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftSub<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let _n = params.n;
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)), 1, 0);

        for b_size in [1, 2, 3, 4] {
            let mut b = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);
            let b_dft_ref = dft_of_uploaded_vec_znx(module_ref, &b, 1, 0);
            let b_dft_test =
                dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&b)), 1, 0);

            for res_size in [1, 2, 3, 4] {
                let res_init = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &upload_vec_znx::<BR, Rg>(&res_init), 1, 0);
                let mut res_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&res_init), 1, 0);

                for i in 0..cols {
                    module_ref.vec_znx_dft_sub(
                        1,
                        &mut res_dft_ref.to_backend_mut(),
                        i,
                        &a_dft_ref.to_backend_ref(),
                        i,
                        &b_dft_ref.to_backend_ref(),
                        i,
                    );
                    module_test.vec_znx_dft_sub(
                        1,
                        &mut res_dft_test.to_backend_mut(),
                        i,
                        &a_dft_test.to_backend_ref(),
                        i,
                        &b_dft_test.to_backend_ref(),
                        i,
                    );
                }

                let res_ref = idft_to_host(module_ref, base2k, &res_dft_ref, &mut scratch_ref);
                let res_test = idft_to_host(module_test, base2k, &res_dft_test, &mut scratch_test);
                assert_eq!(res_ref, res_test);
            }
        }
    }
}

pub fn test_vec_znx_dft_sub_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftSubAssign<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftSubAssign<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let _n = params.n;
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)), 1, 0);

        for _res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut res, &mut source);
            let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &res, 1, 0);
            let mut res_dft_test = dft_of_uploaded_vec_znx(
                module_test,
                &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)),
                1,
                0,
            );

            for i in 0..cols {
                module_ref.vec_znx_dft_sub_assign(1, &mut res_dft_ref.to_backend_mut(), i, &a_dft_ref.to_backend_ref(), i);
                module_test.vec_znx_dft_sub_assign(1, &mut res_dft_test.to_backend_mut(), i, &a_dft_test.to_backend_ref(), i);
            }

            let res_ref = idft_to_host(module_ref, base2k, &res_dft_ref, &mut scratch_ref);
            let res_test = idft_to_host(module_test, base2k, &res_dft_test, &mut scratch_test);
            assert_eq!(res_ref, res_test);
        }
    }
}

pub fn test_vec_znx_dft_sub_negate_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftSubNegateAssign<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftSubNegateAssign<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let _n = params.n;
    let cols = 2;
    let mut source = module_ref.source([0u8; 32]);
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let a_dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let a_dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)), 1, 0);

        for _res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut res, &mut source);
            let mut res_dft_ref = dft_of_uploaded_vec_znx(module_ref, &res, 1, 0);
            let mut res_dft_test = dft_of_uploaded_vec_znx(
                module_test,
                &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)),
                1,
                0,
            );

            for i in 0..cols {
                module_ref.vec_znx_dft_sub_negate_assign(1, &mut res_dft_ref.to_backend_mut(), i, &a_dft_ref.to_backend_ref(), i);
                module_test.vec_znx_dft_sub_negate_assign(
                    1,
                    &mut res_dft_test.to_backend_mut(),
                    i,
                    &a_dft_test.to_backend_ref(),
                    i,
                );
            }

            let res_ref = idft_to_host(module_ref, base2k, &res_dft_ref, &mut scratch_ref);
            let res_test = idft_to_host(module_test, base2k, &res_dft_test, &mut scratch_test);
            assert_eq!(res_ref, res_test);
        }
    }
}

/// Compares the DFT and coefficient automorphisms after normalizing both results at full precision.
fn contract_check_one_backend<BE, Rg: Ring>(
    base2k: usize,
    n: usize,
    module: &Module<BE>,
    scratch: &mut PoisonedArena<BE>,
    cols: usize,
    p_values: &[i64],
) where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxAutomorphism<BE, Rg>,
{
    let mut source = module.source([0u8; 32]);
    let mut scratch_coeff = poisoned_arena(module.vec_znx_normalize_tmp_bytes());

    for size in [1, 2, 3, 4] {
        let mut a = module.vec_znx_alloc(n, cols, size);
        module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a, &mut source);
        let a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);

        for &p in p_values {
            let mut res_dft = module.vec_znx_dft_alloc(n, cols, size);
            let plan = module.vec_znx_dft_automorphism_plan(n, p);
            for j in 0..cols {
                module.vec_znx_dft_automorphism_with_plan(1, &plan, &mut res_dft.to_backend_mut(), j, &a_dft.to_backend_ref(), j);
            }
            let res_dft_normalized = idft_to_host(module, base2k, &res_dft, scratch);

            // Negating the minimum signed digit produces a positive half-radix, which can carry into the next limb.
            let mut res_coeff_backend = module.vec_znx_alloc(n, cols, size);
            for j in 0..cols {
                module.vec_znx_automorphism(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_coeff_backend),
                    j,
                    &vec_znx_backend_ref::<BE, Rg>(&a),
                    j,
                );
                module.vec_znx_normalize_assign(
                    1,
                    base2k,
                    size * base2k,
                    0,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_coeff_backend),
                    j,
                    &mut scratch_coeff.arena(),
                );
            }
            let res_coeff = download_vec_znx::<BE, Rg>(&res_coeff_backend);

            assert_eq!(
                res_dft_normalized, res_coeff,
                "DFT-domain automorphism != coefficient-domain automorphism for p={p}, size={size}"
            );
        }
    }
}

/// Verifies that for every odd `p`, `IDFT(VecZnxDftAutomorphism(p, DFT(a)))`
/// matches `VecZnxAutomorphism(p, a)` after normalization. Runs the contract
/// on both `module_ref` and `module_test`.
pub fn test_vec_znx_dft_automorphism<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxDftAutomorphism<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxAutomorphism<BR, Rg>,
    Module<BT>: VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxDftAutomorphism<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxAutomorphism<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let cols = 2;
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    // Cover both residue classes mod 4 to exercise the conj/no-conj arms
    // of the floating-point FFT plan and a range of orbits under odd-p multiplication.
    let p_values: &[i64] = &[1, 5, 9, 13, 3, 7, 11, 15, -1, -5];

    contract_check_one_backend::<BR, Rg>(base2k, params.n, module_ref, &mut scratch_ref, cols, p_values);
    contract_check_one_backend::<BT, Rg>(base2k, params.n, module_test, &mut scratch_test, cols, p_values);
}

/// Runs the fused-accumulation check `automorphism_add(res, a) ==
/// add_assign(res, automorphism(a))` on a single backend, including a `res`
/// wider than `a` (limbs beyond `a.size()` must stay untouched).
fn automorphism_add_check_one_backend<BE, Rg: Ring>(
    base2k: usize,
    n: usize,
    module: &Module<BE>,
    scratch: &mut PoisonedArena<BE>,
    cols: usize,
    p_values: &[i64],
) where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let mut source = module.source([1u8; 32]);

    for (a_size, res_size) in [(1, 1), (3, 3), (3, 4), (4, 4)] {
        let mut a = module.vec_znx_alloc(n, cols, a_size);
        module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let mut seed = module.vec_znx_alloc(n, cols, res_size);
        module.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut seed, &mut source);

        // Sized by the op's own `_tmp_bytes` alone, so a default that
        // under-reports its scratch panics here.
        let mut op_scratch: PoisonedArena<BE> =
            poisoned_arena(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res_size, a_size));

        for &p in p_values {
            let plan = module.vec_znx_dft_automorphism_plan(n, p);
            let a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);

            // Fused: res += automorphism(a) in one pass.
            let mut res_have = dft_of_uploaded_vec_znx(module, &seed, 1, 0);
            for j in 0..cols {
                module.vec_znx_dft_automorphism_add_with_plan(
                    1,
                    &plan,
                    &mut res_have.to_backend_mut(),
                    j,
                    &a_dft.to_backend_ref(),
                    j,
                    &mut op_scratch.arena(),
                );
            }

            // Composition: automorphism into a temporary, then DFT-domain add.
            let mut res_want = dft_of_uploaded_vec_znx(module, &seed, 1, 0);
            let mut rot = module.vec_znx_dft_alloc(n, cols, a_size);
            for j in 0..cols {
                module.vec_znx_dft_automorphism_with_plan(1, &plan, &mut rot.to_backend_mut(), j, &a_dft.to_backend_ref(), j);
                module.vec_znx_dft_add_assign(1, &mut res_want.to_backend_mut(), j, &rot.to_backend_ref(), j);
            }

            let have = idft_to_host(module, base2k, &res_have, scratch);
            let want = idft_to_host(module, base2k, &res_want, scratch);
            assert_eq!(
                want, have,
                "automorphism_add != automorphism + add for p={p}, a_size={a_size}, res_size={res_size}"
            );
        }
    }
}

/// Verifies `vec_znx_dft_automorphism_add_with_plan` against the composition
/// of `vec_znx_dft_automorphism_with_plan` and `vec_znx_dft_add_assign`, on
/// both `module_ref` and `module_test`.
pub fn test_vec_znx_dft_automorphism_add<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxDftAutomorphism<BR, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxDftAddAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxDftAutomorphism<BT, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxDftAddAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let cols = 2;
    let mut scratch_ref = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    let p_values: &[i64] = &[1, 5, 3, 7, -1, -5];

    automorphism_add_check_one_backend::<BR, Rg>(base2k, params.n, module_ref, &mut scratch_ref, cols, p_values);
    automorphism_add_check_one_backend::<BT, Rg>(base2k, params.n, module_test, &mut scratch_test, cols, p_values);
}

/// Runs the fused check `idft_normalize(res, a, addend) ==
/// normalize(idft(a) + addend)` on a single backend, over size and base2k
/// combinations and both addend arms. With a witness the result is the same:
/// the column of a sum holds `idft(a) + addend` limb for limb and its other
/// column is unchanged, and a carry is the one `vec_znx_big_normalize`
/// writes for that sum. A sum of another shape is refused before any write.
fn idft_normalize_check_one_backend<BE, Rg: Ring>(base2k: usize, n: usize, module: &Module<BE>, cols: usize)
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxIdftNormalizeCarryTmpBytes,
{
    let mut source = module.source([2u8; 32]);

    let mut empty = VecZnxDftOwned::<BE, Rg>::alloc(n, 1, 0);
    let mut addend = module.vec_znx_alloc(n, 1, 1);
    module.vec_znx_fill_uniform_source_all(8, 8, &mut addend, &mut source);
    let before = BE::to_host_bytes(addend.data());
    for with_addend in [false, true] {
        check_empty_normalize::<BE, Rg>(n, |res, offset, witnesses, carry| {
            let bytes = carry.map_or_else(
                || module.vec_znx_idft_normalize_tmp_bytes(res.size(), 0),
                |(quotient, remainder)| module.vec_znx_idft_normalize_carry_tmp_bytes(res.size(), 0, quotient, remainder),
            );
            let add = vec_znx_backend_ref::<BE, Rg>(&addend);
            module.vec_znx_idft_normalize(
                1,
                res,
                8,
                res.size() * 8,
                offset,
                1,
                &mut empty.to_backend_mut(),
                0,
                8,
                with_addend.then_some((&add, 0..1)),
                witnesses,
                &mut poisoned_arena::<BE>(bytes).arena(),
            );
        });
        assert!(before == BE::to_host_bytes(addend.data()));
    }

    for (a_size, res_size) in [(1, 0), (1, 1), (4, 4), (4, 3), (3, 4)] {
        for res_base2k in [base2k, base2k - 2] {
            for with_addend in [false, true] {
                let mut a = module.vec_znx_alloc(n, cols, a_size);
                module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
                let mut addend_backend = module.vec_znx_alloc(n, 1, a_size);
                module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut addend_backend, &mut source);
                let addend_ref = vec_znx_backend_ref::<BE, Rg>(&addend_backend);

                let mut scratch_fused: PoisonedArena<BE> =
                    poisoned_arena(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size));
                let mut scratch_idft: PoisonedArena<BE> = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
                let mut scratch_normalize: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());

                // Zero, a few bits either way, and more than one limb.
                let offsets = [0i64, 7, -5, base2k as i64 + 3];
                for (col, res_offset) in (0..cols).flat_map(|col| offsets.map(|offset| (col, offset))) {
                    // Fused: res = normalize(idft(a) + addend), clobbering a.
                    let mut a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);
                    let res_host_template = VecZnx::alloc(n, 1, res_size);
                    let mut res_have_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut res_have_backend),
                        res_base2k,
                        res_size * res_base2k,
                        res_offset,
                        0,
                        &mut a_dft.to_backend_mut(),
                        col,
                        base2k,
                        with_addend.then_some((&addend_ref, 0..1)),
                        &mut [],
                        &mut scratch_fused.arena(),
                    );
                    let res_have = download_vec_znx::<BE, Rg>(&res_have_backend);

                    // Composition: idft into BIG, small add, normalize.
                    let a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);
                    let mut big = module.vec_znx_big_alloc(n, 1, a_size);
                    module.vec_znx_idft_apply(
                        1,
                        &mut big.to_backend_mut(),
                        0,
                        &a_dft.to_backend_ref(),
                        col,
                        &mut scratch_idft.arena(),
                    );
                    if with_addend {
                        module.vec_znx_big_add_small_assign(1, &mut big.to_backend_mut(), 0, &addend_ref, 0);
                    }
                    let mut res_want_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                    module.vec_znx_big_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut res_want_backend),
                        res_base2k,
                        res_size * res_base2k,
                        res_offset,
                        0,
                        &big.to_backend_ref(),
                        base2k,
                        0,
                        &mut [],
                        &mut scratch_normalize.arena(),
                    );
                    let res_want = download_vec_znx::<BE, Rg>(&res_want_backend);

                    assert_eq!(
                        res_want, res_have,
                        "idft_normalize != idft + add_small + normalize for a_size={a_size}, res_size={res_size}, \
                         res_base2k={res_base2k}, addend={with_addend}, col={col}, res_offset={res_offset}"
                    );

                    // With a witness: the same result, and the sum before its normalization in the column asked for.
                    let mut a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);
                    let mut res_witnessed_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                    let mut witness = module.vec_znx_big_alloc(n, 2, a_size);
                    let untouched = download_big(&witness);
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut res_witnessed_backend),
                        res_base2k,
                        res_size * res_base2k,
                        res_offset,
                        0,
                        &mut a_dft.to_backend_mut(),
                        col,
                        base2k,
                        with_addend.then_some((&addend_ref, 0..1)),
                        &mut [RoundingWitness::Sum(witness.to_backend_mut(), 1)],
                        &mut scratch_fused.arena(),
                    );
                    assert_eq!(
                        res_want,
                        download_vec_znx::<BE, Rg>(&res_witnessed_backend),
                        "idft_normalize with a witness != without for a_size={a_size}, res_size={res_size}, \
                         res_base2k={res_base2k}, addend={with_addend}, col={col}, res_offset={res_offset}"
                    );
                    let (witness, sum) = (download_big(&witness), download_big(&big));
                    for limb in 0..a_size {
                        assert!(
                            witness.at(1, limb) == sum.at(0, limb),
                            "idft_normalize: the witness is not idft + add_small at limb {limb} for a_size={a_size}, \
                             res_size={res_size}, res_base2k={res_base2k}, addend={with_addend}, col={col}, \
                             res_offset={res_offset}"
                        );
                        assert!(
                            witness.at(0, limb) == untouched.at(0, limb),
                            "idft_normalize: the witness wrote a column it was not given, at limb {limb}"
                        );
                    }

                    // With a carry: the same result, and what the carrying normalization of that sum writes, with
                    // the remainder and without.
                    let res_k = res_size * res_base2k;
                    let dropped = rounding_remainder_size(res_k, res_offset, a_size, base2k);
                    for with_remainder in [true, false] {
                        let remainder_size = if with_remainder { dropped } else { 0 };
                        let carry_bytes = module.vec_znx_big_normalize_carry_tmp_bytes(res_size, 2, remainder_size);
                        let mut scratch_carrying: PoisonedArena<BE> =
                            poisoned_arena(module.vec_znx_idft_normalize_carry_tmp_bytes(res_size, a_size, 2, remainder_size));
                        let mut scratch_carry: PoisonedArena<BE> = poisoned_arena(carry_bytes);
                        let mut carried = Vec::new();
                        for fused in [true, false] {
                            let mut res_backend = upload_vec_znx::<BE, Rg>(&res_host_template);
                            let mut quotient = module.vec_znx_alloc(n, 2, 2);
                            let mut remainder = module.vec_znx_alloc(n, 2, dropped.max(1));
                            let carry = RoundingCarry {
                                quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
                                remainder: with_remainder.then(|| (vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
                            };
                            if fused {
                                let mut a_dft = dft_of_uploaded_vec_znx(module, &a, 1, 0);
                                module.vec_znx_idft_normalize(
                                    1,
                                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_backend),
                                    res_base2k,
                                    res_k,
                                    res_offset,
                                    0,
                                    &mut a_dft.to_backend_mut(),
                                    col,
                                    base2k,
                                    with_addend.then_some((&addend_ref, 0..1)),
                                    &mut [RoundingWitness::Carry(carry)],
                                    &mut scratch_carrying.arena(),
                                );
                            } else {
                                module.vec_znx_big_normalize(
                                    1,
                                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_backend),
                                    res_base2k,
                                    res_k,
                                    res_offset,
                                    0,
                                    &big.to_backend_ref(),
                                    base2k,
                                    0,
                                    &mut [RoundingWitness::Carry(carry)],
                                    &mut scratch_carry.arena(),
                                );
                            }
                            carried.push((
                                download_vec_znx::<BE, Rg>(&res_backend),
                                download_vec_znx::<BE, Rg>(&quotient),
                                download_vec_znx::<BE, Rg>(&remainder),
                            ));
                        }
                        assert_eq!(
                            res_want, carried[0].0,
                            "idft_normalize with a carry != without for a_size={a_size}, res_size={res_size}, \
                             res_base2k={res_base2k}, addend={with_addend}, col={col}, res_offset={res_offset}"
                        );
                        assert!(
                            carried[0] == carried[1],
                            "idft_normalize: the carry is not the one of the normalization of idft + add_small for \
                             a_size={a_size}, res_size={res_size}, res_base2k={res_base2k}, addend={with_addend}, col={col}, \
                             res_offset={res_offset}, remainder={with_remainder}"
                        );
                    }
                }
            }
        }
    }

    // Refuse the request before consuming the transform or writing a partial witness.
    let mut dirty = |size| {
        let mut v = module.vec_znx_alloc::<Rg>(n, 1, size);
        module.vec_znx_fill_uniform_source_all(base2k, base2k * size, &mut v, &mut source);
        v
    };
    let mut dft = dft_of_uploaded_vec_znx(module, &dirty(3), 1, 0);
    let (mut res, mut q, mut r) = (dirty(3), dirty(1), dirty(2));
    let mut sum = VecZnxBigOwned::<BE, Rg>::from_bytes(n, 1, 3, vec![0xA5; BE::vec_znx_big_bytes_of(n, 1, 3)]);
    let before = [&dft.data, res.data(), &sum.data, q.data(), r.data()].map(BE::to_host_bytes);
    let mut reject = |witness: RoundingWitness<'_, BE, Rg>, bytes, reason: &str| {
        super::assert_refused(reason, || {
            module.vec_znx_idft_normalize(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                base2k,
                3 * base2k,
                -1,
                0,
                &mut dft.to_backend_mut(),
                0,
                base2k,
                None,
                &mut [witness],
                &mut poisoned_arena::<BE>(bytes).arena(),
            );
        });
    };
    let bytes = module.vec_znx_idft_normalize_tmp_bytes(3, 3);
    for (shape, col, reason) in [
        (VecZnxShape::new(n, 1, 2), 0, "witness has another limb count"),
        (VecZnxShape::new(n, 1, 4), 0, "witness has another limb count"),
        (VecZnxShape::new(n * 2, 1, 3), 0, "witness has another degree"),
        (VecZnxShape::new(n, 1, 3), 1, "witness has no such column"),
        (
            VecZnxShape::new(n, 1, 5).window_limbs(0, 2, 3),
            0,
            "witness is a windowed view",
        ),
        (VecZnxShape::new(n, 2, 3), 0, "exceeds the backing buffer"),
    ] {
        reject(
            RoundingWitness::Sum(sum.to_backend_mut().with_shape(shape), col),
            bytes,
            reason,
        );
    }
    if let Some(short) = bytes.checked_sub(1) {
        reject(
            RoundingWitness::Sum(sum.to_backend_mut(), 0),
            short,
            "vec_znx_idft_normalize: insufficient scratch",
        );
    }
    let carry_bytes = module.vec_znx_idft_normalize_carry_tmp_bytes(3, 3, 1, rounding_remainder_size(3 * base2k, -1, 3, base2k));
    if let Some(short) = carry_bytes.checked_sub(1) {
        let carry = RoundingCarry {
            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut q), 0),
            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut r), 0)),
        };
        reject(
            RoundingWitness::Carry(carry),
            short,
            "vec_znx_idft_normalize: insufficient scratch",
        );
    }
    assert!(before == [&dft.data, res.data(), &sum.data, q.data(), r.data()].map(BE::to_host_bytes));
}

/// Verifies `vec_znx_idft_normalize` against the composition of
/// `vec_znx_idft_apply`, `vec_znx_big_add_small_assign` and
/// `vec_znx_big_normalize`, on both `module_ref` and `module_test`.
pub fn test_vec_znx_idft_normalize<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxBigAddSmallAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxIdftNormalizeCarryTmpBytes,
    Module<BT>: VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxBigAddSmallAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxIdftNormalizeCarryTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());
    let cols = 2;

    idft_normalize_check_one_backend::<BR, Rg>(base2k, params.n, module_ref, cols);
    idft_normalize_check_one_backend::<BT, Rg>(base2k, params.n, module_test, cols);
}

/// Pins the limb selection of `vec_znx_dft_apply`: limb `j` of the result is
/// limb `offset + j * step` of the input, and every limb whose source falls
/// past the input is zero. Checked against a host oracle and across backends.
pub fn test_vec_znx_dft_apply<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 5, 8] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 5, 8] {
            for [step, offset] in [[1, 0], [1, 1], [1, 3], [2, 0], [2, 1], [3, 2]] {
                let mut res_ref = module_ref.vec_znx_dft_alloc(params.n, cols, res_size);
                let mut res_test = module_test.vec_znx_dft_alloc(params.n, cols, res_size);

                for j in 0..cols {
                    module_ref.vec_znx_dft_apply(
                        1,
                        step,
                        offset,
                        &mut res_ref.to_backend_mut(),
                        j,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        j,
                    );
                    module_test.vec_znx_dft_apply(
                        1,
                        step,
                        offset,
                        &mut res_test.to_backend_mut(),
                        j,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        j,
                    );
                }

                let got_ref = idft_to_host(module_ref, base2k, &res_ref, &mut scratch_ref);
                let got_test = idft_to_host(module_test, base2k, &res_test, &mut scratch_test);
                assert_eq!(got_ref, got_test, "step {step} offset {offset}");

                let mut want = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                for col in 0..cols {
                    set_expected_idft_column(&mut want, col, &a, step, offset);
                }
                assert_eq!(got_ref, want, "step {step} offset {offset}");
            }
        }
    }
}

/// Pins `vec_znx_dft_zero`: the column reads back as zero through the inverse
/// transform, and the other columns are untouched.
pub fn test_vec_znx_dft_zero<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxDftAlloc<BR>
        + VecZnxDftApply<BR, Rg>
        + VecZnxDftZero<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxDftAlloc<BT>
        + VecZnxDftApply<BT, Rg>
        + VecZnxDftZero<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for size in [1, 2, 5] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a, &mut source);
        let a_host = download_vec_znx::<BR, Rg>(&a);

        let mut dft_ref = dft_of_uploaded_vec_znx(module_ref, &a, 1, 0);
        let mut dft_test = dft_of_uploaded_vec_znx(module_test, &upload_vec_znx::<BT, Rg>(&a_host), 1, 0);

        module_ref.vec_znx_dft_zero(1, &mut dft_ref.to_backend_mut(), 0);
        module_test.vec_znx_dft_zero(1, &mut dft_test.to_backend_mut(), 0);

        let got_ref = idft_to_host(module_ref, base2k, &dft_ref, &mut scratch_ref);
        let got_test = idft_to_host(module_test, base2k, &dft_test, &mut scratch_test);
        assert_eq!(got_ref, got_test);

        let mut want = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, size);
        for limb in 0..size {
            want.at_mut(0, limb).fill(0);
            for j in 1..cols {
                want.at_mut(j, limb).copy_from_slice(a_host.at(j, limb));
            }
        }
        assert_eq!(got_ref, want);
    }
}
