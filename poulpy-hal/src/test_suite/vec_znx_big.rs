use super::{
    TestBackend, TestParams, download_vec_znx, scalar_znx_backend_ref, upload_scalar_znx, upload_vec_znx, vec_znx_backend_mut,
    vec_znx_backend_ref,
};
use dashu_int::IBig;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::layouts::VecZnxBigToBackendMut;
use crate::layouts::VecZnxBigToBackendRef;

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        VecZnxAddAssign, VecZnxBigAdd, VecZnxBigAddAssign, VecZnxBigAddSmall, VecZnxBigAddSmallAssign, VecZnxBigAlloc,
        VecZnxBigAutomorphism, VecZnxBigAutomorphismAssign, VecZnxBigAutomorphismAssignTmpBytes, VecZnxBigColWeightedSum,
        VecZnxBigFromSmall, VecZnxBigInnerSum, VecZnxBigNegate, VecZnxBigNegateAssign, VecZnxBigNormalize,
        VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxBigScalarProduct, VecZnxBigSub, VecZnxBigSubAssign,
        VecZnxBigSubNegateAssign, VecZnxBigSubSmallA, VecZnxBigSubSmallAssign, VecZnxBigSubSmallB, VecZnxBigSubSmallNegateAssign,
        VecZnxFillUniformSourceAll, VecZnxSubNegateAssign,
    },
    layouts::{
        Backend, DataView, DigestU64, HostDataRef, Module, Ring, RoundingCarry, RoundingWitness, ScalarZnx, ScalarZnxOwned,
        VecZnx, VecZnxBackendMut, VecZnxBig, VecZnxOwned, VecZnxShape, VecZnxToBackendMut, ZnxView, ZnxViewMut,
        rounding_remainder_size,
    },
    oep::{HalVecZnxBigImpl, vec_znx_big_normalize_carry_tmp_bytes_derived},
    source::Source,
};

use crate::layouts::VecZnxBigOwned;

fn assert_canonical<Rg: Ring>(a: &VecZnx<impl HostDataRef, i64, Rg>, base2k: usize, k: usize) {
    let active_size = k.div_ceil(base2k);
    let half = 1i64 << (base2k - 1);
    for col in 0..a.cols() {
        for limb in 0..active_size.min(a.size()) {
            assert!(
                a.at(col, limb).iter().all(|&digit| (-half..half).contains(&digit)),
                "col {col} limb {limb}: digit outside [-2^{}, 2^{})",
                base2k - 1,
                base2k - 1
            );
        }
        for limb in active_size..a.size() {
            assert!(a.at(col, limb).iter().all(|&digit| digit == 0));
        }
        let padding = (base2k - k % base2k) % base2k;
        if active_size != 0 && padding != 0 {
            let mask = (1u64 << padding) - 1;
            assert!(a.at(col, active_size - 1).iter().all(|&digit| digit as u64 & mask == 0));
        }
    }
}

fn big_from_small<BE, Rg: Ring>(module: &Module<BE>, a: &VecZnx<BE::OwnedBuf, i64, Rg>) -> VecZnxBigOwned<BE, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    let mut res = module.vec_znx_big_alloc(a.n(), a.cols(), a.size());
    module.vec_znx_big_from_small(a.cols(), &mut res.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(a), 0);
    res
}

fn normalize_big_to_host<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    backend: &VecZnxBigOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg>,
{
    normalize_big_to_host_with_offset(module, base2k, 0, backend.shape().size(), backend, scratch)
}

fn normalize_big_to_host_with_offset<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    res_offset: i64,
    res_size: usize,
    backend: &VecZnxBigOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg>,
{
    normalize_big_to_host_with_precision(
        module,
        (base2k, base2k),
        res_size * base2k,
        res_offset,
        res_size,
        backend,
        scratch,
    )
}

fn normalize_big_to_host_with_precision<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: (usize, usize),
    res_k: usize,
    res_offset: i64,
    res_size: usize,
    backend: &VecZnxBigOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<BE::ZnxWord, Rg>
where
    BE: crate::test_suite::TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg>,
{
    let (a_base2k, res_base2k) = base2k;
    let shape = backend.shape();
    let mut res_backend = module.vec_znx_alloc(shape.n(), shape.cols(), res_size);
    module.vec_znx_big_normalize(
        shape.cols(),
        &mut <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut res_backend),
        res_base2k,
        res_k,
        res_offset,
        0,
        &backend.to_backend_ref(),
        a_base2k,
        0,
        &mut [],
        &mut scratch.arena(),
    );
    download_vec_znx::<BE, Rg>(&res_backend)
}

/// Fills a `ScalarZnx` with ternary coefficients.
///
/// The scalar operands of `vec_znx_big_col_weighted_sum` and
/// `vec_znx_big_scalar_product` are secret-key-like in practice, and a small one
/// keeps the host oracle's products inside `i64` at every `base2k` the suites
/// run at.
fn fill_ternary<Rg: Ring>(a: &mut ScalarZnx<impl crate::layouts::HostDataMut, i64, Rg>, source: &mut Source) {
    for col in 0..a.cols() {
        for slot in a.at_mut(col, 0).iter_mut() {
            *slot = (source.next_u64n(3, 3) as i64) - 1;
        }
    }
}

pub fn test_vec_znx_big_add<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAdd<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAdd<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a = download_vec_znx::<BR, Rg>(&a);
        let a_digest = a.digest_u64();

        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&a));

        assert_eq!(a.digest_u64(), a_digest);

        for b_size in [1, 2, 3, 4] {
            let mut b = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);

            let b_ref = big_from_small(module_ref, &b);
            let b = download_vec_znx::<BR, Rg>(&b);
            let b_digest = b.digest_u64();

            let b_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&b));

            assert_eq!(b.digest_u64(), b_digest);

            for res_size in [1, 2, 3, 4] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_add(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &a_ref.to_backend_ref(),
                    0,
                    &b_ref.to_backend_ref(),
                    0,
                );
                module_test.vec_znx_big_add(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &a_test.to_backend_ref(),
                    0,
                    &b_test.to_backend_ref(),
                    0,
                );

                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_add_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAddAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAddAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_add_assign(cols, &mut res_big_ref.to_backend_mut(), 0, &a_ref.to_backend_ref(), 0);
            module_test.vec_znx_big_add_assign(cols, &mut res_big_test.to_backend_mut(), 0, &a_test.to_backend_ref(), 0);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_add_small<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAddSmall<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAddSmall<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for b_size in [1, 2, 3, 4] {
            let mut b_ref = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Rg>(&b_ref);
            let b_digest: u64 = b.digest_u64();
            let b_test = upload_vec_znx::<BT, Rg>(&b);

            for res_size in [1, 2, 3, 4] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_add_small(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &a_ref.to_backend_ref(),
                    0,
                    &vec_znx_backend_ref::<BR, Rg>(&b_ref),
                    0,
                );
                module_test.vec_znx_big_add_small(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &a_test.to_backend_ref(),
                    0,
                    &vec_znx_backend_ref::<BT, Rg>(&b_test),
                    0,
                );

                assert_eq!(b.digest_u64(), b_digest);
                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_add_small_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAddSmallAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAddSmallAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);

        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_add_small_assign(
                cols,
                &mut res_big_ref.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                0,
            );
            module_test.vec_znx_big_add_small_assign(
                cols,
                &mut res_big_test.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BT, Rg>(&a_test),
                0,
            );

            assert_eq!(a.digest_u64(), a_digest);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_automorphism<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAutomorphism<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAutomorphism<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            for p in [-5, 5] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_automorphism(cols, p, &mut res_big_ref.to_backend_mut(), 0, &a_ref.to_backend_ref(), 0);
                module_test.vec_znx_big_automorphism(cols, p, &mut res_big_test.to_backend_mut(), 0, &a_test.to_backend_ref(), 0);

                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_automorphism_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAutomorphismAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigAutomorphismAssignTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAutomorphismAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigAutomorphismAssignTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref_automorphism: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_automorphism_assign_tmp_bytes());
    let mut scratch_test_automorphism: PoisonedArena<BT> =
        poisoned_arena(module_test.vec_znx_big_automorphism_assign_tmp_bytes());
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for res_size in [1, 2, 3, 4] {
        let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);
        for p in [-5, 5] {
            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_automorphism_assign(
                cols,
                p,
                &mut res_big_ref.to_backend_mut(),
                0,
                &mut scratch_ref_automorphism.arena(),
            );
            module_test.vec_znx_big_automorphism_assign(
                cols,
                p,
                &mut res_big_test.to_backend_mut(),
                0,
                &mut scratch_test_automorphism.arena(),
            );

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_negate<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigNegate<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigNegate<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
            let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

            // Reference
            module_ref.vec_znx_big_negate(cols, &mut res_big_ref.to_backend_mut(), 0, &a_ref.to_backend_ref(), 0);
            module_test.vec_znx_big_negate(cols, &mut res_big_test.to_backend_mut(), 0, &a_test.to_backend_ref(), 0);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_negate_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigNegateAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigAutomorphismAssignTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigNegateAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigAutomorphismAssignTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for res_size in [1, 2, 3, 4] {
        let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

        let mut res_big_ref = big_from_small(module_ref, &res);
        let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

        module_ref.vec_znx_big_negate_assign(cols, &mut res_big_ref.to_backend_mut(), 0);
        module_test.vec_znx_big_negate_assign(cols, &mut res_big_test.to_backend_mut(), 0);

        let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
        let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

        assert_eq!(res_small_ref, res_small_test);
    }
}

/// Checks `vec_znx_big_normalize` without a witness against the reference backend at every offset and at precisions
/// between limb boundaries, and that it refuses an invalid call with the messages of `check_big_normalize` before any
/// write.
pub fn test_vec_znx_big_normalize<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxAddAssign<BR, Rg>
        + VecZnxSubNegateAssign<BR, Rg>,
    Module<BT>: VecZnxBigAlloc<BT> + VecZnxBigFromSmall<BT, Rg> + VecZnxBigNormalize<BT, Rg> + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    check_plain_refusals::<BT, Rg>(module_test, params.n);
    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        // 2x - y (x at radix 62, y at radix 1) is uniform on [-2^62, 2^62), the radix-63 digits the fill cannot draw.
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        let mut x = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(1, a_size, &mut a, &mut source);
        module_ref.vec_znx_fill_uniform_source_all(62, a_size * 62, &mut x, &mut source);
        module_ref.vec_znx_sub_negate_assign(
            cols,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut a),
            0,
            &vec_znx_backend_ref::<BR, Rg>(&x),
            0,
        );
        module_ref.vec_znx_add_assign(
            cols,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut a),
            0,
            &vec_znx_backend_ref::<BR, Rg>(&x),
            0,
        );

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            for res_offset in -(base2k as i64)..=(base2k as i64) {
                let res_ref =
                    normalize_big_to_host_with_offset(module_ref, base2k, res_offset, res_size, &a_ref, &mut scratch_ref);
                let res_test =
                    normalize_big_to_host_with_offset(module_test, base2k, res_offset, res_size, &a_test, &mut scratch_test);

                assert_eq!(res_ref, res_test);

                let res_k = res_size.saturating_sub(1).max(1) * base2k - 1;
                let res_ref = normalize_big_to_host_with_precision(
                    module_ref,
                    (base2k, base2k),
                    res_k,
                    res_offset,
                    res_size,
                    &a_ref,
                    &mut scratch_ref,
                );
                let res_test = normalize_big_to_host_with_precision(
                    module_test,
                    (base2k, base2k),
                    res_k,
                    res_offset,
                    res_size,
                    &a_test,
                    &mut scratch_test,
                );
                assert_eq!(res_ref, res_test);
                assert_canonical(&res_test, base2k, res_k);
            }
            for (a_base, res_base, res_k, offset) in super::vec_znx::cross_normalization_cases(a_size, res_size) {
                let res_ref = normalize_big_to_host_with_precision(
                    module_ref,
                    (a_base, res_base),
                    res_k,
                    offset,
                    res_size,
                    &a_ref,
                    &mut scratch_ref,
                );
                let res_test = normalize_big_to_host_with_precision(
                    module_test,
                    (a_base, res_base),
                    res_k,
                    offset,
                    res_size,
                    &a_test,
                    &mut scratch_test,
                );
                assert_eq!(
                    res_ref, res_test,
                    "a_base={a_base} res_base={res_base} k={res_k} offset={offset}"
                );
                assert_canonical(&res_test, res_base, res_k);
            }
        }
    }
}

/// A rounding of [`test_vec_znx_big_normalize_carry`]: `(a_base2k, res_base2k, res_k, res_offset)`.
type Rounding = (usize, usize, usize, i64);

/// What a carrying normalization writes, on the host: its output, the quotient, and the remainder when one is taken.
type Carried<BE, Rg> = (
    VecZnxOwned<<BE as Backend>::ZnxWord, Rg>,
    VecZnxOwned<<BE as Backend>::ZnxWord, Rg>,
    Option<VecZnxOwned<<BE as Backend>::ZnxWord, Rg>>,
);

/// What `vec_znx_big_normalize` writes for every column of `backend`: the output on `res_size` limbs, the
/// quotient on `quotient_size` and the remainder on `remainder_size`, each column of the source to the same
/// column of each, in an arena of the bytes the query names.
#[doc(hidden)]
pub fn normalize_carry_to_host<BE, Rg: Ring>(
    module: &Module<BE>,
    (a_base2k, res_base2k, res_k, res_offset): Rounding,
    (res_size, quotient_size, remainder_size): (usize, usize, Option<usize>),
    backend: &VecZnxBigOwned<BE, Rg>,
) -> Carried<BE, Rg>
where
    BE: TestBackend<Rg>,
    Module<BE>: VecZnxBigNormalize<BE, Rg> + VecZnxBigNormalizeCarryTmpBytes,
{
    let shape = backend.shape();
    let dropped = remainder_size.map_or(0, |_| rounding_remainder_size(res_k, res_offset, shape.size(), a_base2k));
    let mut scratch: PoisonedArena<BE> =
        poisoned_arena(module.vec_znx_big_normalize_carry_tmp_bytes(res_size, quotient_size, dropped));
    // Every output starts dirty: a limb the kernel leaves unwritten cannot pass for a zero of the model.
    let mut res = dirty::<BE, Rg>(shape.n(), shape.cols(), res_size);
    let (n, cols) = (shape.n(), shape.cols());
    let kept = with_witnesses::<BE, Rg>(n, cols, Taken::Carry(quotient_size, remainder_size), |witnesses| {
        module.vec_znx_big_normalize(
            cols,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            res_base2k,
            res_k,
            res_offset,
            0,
            &backend.to_backend_ref(),
            a_base2k,
            0,
            witnesses,
            &mut scratch.arena(),
        );
    });
    let taken = |part: usize, size: usize| {
        let mut host = VecZnxOwned::alloc(n, cols, size);
        for (col, kept) in kept.iter().enumerate() {
            let words = kept[part]
                .chunks_exact(8)
                .map(|word| i64::from_ne_bytes(word.try_into().unwrap()));
            for (i, word) in words.enumerate() {
                host.at_mut(col, i / n)[i % n] = word;
            }
        }
        host
    };
    (
        download_vec_znx::<BE, Rg>(&res),
        taken(0, quotient_size),
        remainder_size.map(|size| taken(1, size)),
    )
}

/// The limbs each witness of [`with_witnesses`] takes: those of the sum, or of the quotient and of the remainder.
#[derive(Clone, Copy, Debug)]
pub(super) enum Taken {
    Sum(usize),
    Carry(usize, Option<usize>),
}

/// Hands `run` one witness per column, on vectors of their own that follow each other in one dirty buffer, and returns the
/// bytes each holds after it: the sum, or the quotient then the remainder.
pub(super) fn with_witnesses<BE: Backend, Rg: Ring>(
    n: usize,
    cols: usize,
    taken: Taken,
    run: impl FnOnce(&mut [RoundingWitness<'_, BE, Rg>]),
) -> Vec<Vec<Vec<u8>>> {
    let bytes: Vec<usize> = match taken {
        Taken::Sum(size) => vec![BE::vec_znx_big_bytes_of(n, 1, size)],
        Taken::Carry(quotient, remainder) => [Some(quotient), remainder]
            .into_iter()
            .flatten()
            .map(|size| BE::vec_znx_bytes_of(n, 1, size))
            .collect(),
    };
    let mut buffer = poisoned_arena::<BE>(cols * bytes.iter().map(|&bytes| BE::scratch_aligned(bytes)).sum::<usize>());
    {
        let (mut arena, mut regions) = (buffer.arena(), Vec::new());
        for _ in 0..cols {
            for &bytes in &bytes {
                let (region, rest) = arena.take_region(bytes);
                regions.push(region);
                arena = rest;
            }
        }
        let mut regions = regions.into_iter();
        let mut region = || regions.next().expect("one region per vector");
        let mut witnesses: Vec<_> = (0..cols)
            .map(|_| match taken {
                Taken::Sum(size) => RoundingWitness::Sum(VecZnxBig::from_data(region(), n, 1, size), 0),
                Taken::Carry(quotient, remainder) => RoundingWitness::Carry(RoundingCarry {
                    quotient: (VecZnx::from_data(region(), n, 1, quotient), 0),
                    remainder: remainder.map(|size| (VecZnx::from_data(region(), n, 1, size), 0)),
                }),
            })
            .collect();
        run(&mut witnesses);
    }
    let host = BE::to_host_bytes(&buffer.owned.data);
    let mut at = 0;
    (0..cols)
        .map(|_| {
            let mut vector = |&bytes: &usize| {
                let start = at;
                at += BE::scratch_aligned(bytes);
                host[start..start + bytes].to_vec()
            };
            bytes.iter().map(&mut vector).collect()
        })
        .collect()
}

/// Asserts that the sums [`with_witnesses`] returns are the columns of `want`, zero past their limbs.
pub(super) fn assert_sums<BE: Backend, Rg: Ring>(sums: &[Vec<Vec<u8>>], want: &VecZnxBigOwned<BE, Rg>, case: &str) {
    // A dense vector is limb-major.
    let host = BE::to_host_bytes(want.data());
    let column_bytes = host.len() / (want.cols() * want.size());
    for (col, sum) in sums.iter().enumerate() {
        let (limbs, past) = sum[0].split_at(want.size() * column_bytes);
        for (limb, have) in limbs.chunks_exact(column_bytes).enumerate() {
            let want = &host[(limb * want.cols() + col) * column_bytes..][..column_bytes];
            assert!(have == want, "the sum of column {col} differs at limb {limb}: {case}");
        }
        assert!(
            past.iter().all(|&byte| byte == 0),
            "the sum of column {col} is not zero past the source: {case}"
        );
    }
}

fn dirty<BE: Backend<ZnxWord = i64>, Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnx<BE::OwnedBuf, i64, Rg> {
    let mut host = VecZnxOwned::alloc(n, cols, size);
    host.raw_mut().fill(7);
    upload_vec_znx::<BE, Rg>(&host)
}

/// A plain normalization refuses an invalid call with the message of the shared check `check_big_normalize`, as one
/// with a witness does, before any write: a radix out of range, a precision past the destination, a column out of
/// range and a destination of another degree.
fn check_plain_refusals<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize)
where
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg> + VecZnxBigNormalize<BE, Rg> + VecZnxBigNormalizeTmpBytes,
{
    let (size, base2k): (usize, usize) = (2, 8);
    let mut input = VecZnxOwned::<i64, Rg>::alloc(n, 1, size);
    for (i, x) in input.raw_mut().iter_mut().enumerate() {
        *x = (i % 7) as i64 - 3;
    }
    let a = big_from_small(module, &upload_vec_znx::<BE, Rg>(&input));
    let wide: bool = BE::size_of_big_word() == size_of::<i128>();
    let (source_max, destination_max): (usize, usize) = if wide { (127, 64) } else { (62, 62) };
    let (k, bytes): (usize, usize) = (size * base2k, module.vec_znx_big_normalize_tmp_bytes());
    let source_radix = "normalize: source radix out of range";
    let destination_radix = "normalize: destination radix out of range";
    let column = "operand column out of range";
    // (res degree, res_base2k, res_k, res_col, a_base2k, a_col, message)
    for (res_n, res_base2k, res_k, res_col, a_base2k, a_col, message) in [
        (n, base2k, k, 0, 0, 0, source_radix),
        (n, base2k, k, 0, source_max + 1, 0, source_radix),
        (n, 0, 0, 0, base2k, 0, destination_radix),
        (n, destination_max + 1, k, 0, base2k, 0, destination_radix),
        (n, base2k, k + 1, 0, base2k, 0, "normalize: precision exceeds the destination"),
        (n, base2k, k, 1, base2k, 0, column),
        (n, base2k, k, 0, base2k, 1, column),
        (
            2 * n,
            base2k,
            k,
            0,
            base2k,
            0,
            "normalize: operand degree differs from the result degree",
        ),
    ] {
        let mut res = dirty::<BE, Rg>(res_n, 1, size);
        let before = BE::to_host_bytes(res.data());
        let refused = catch_unwind(AssertUnwindSafe(|| {
            module.vec_znx_big_normalize(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                res_base2k,
                res_k,
                0,
                res_col,
                &a.to_backend_ref(),
                a_base2k,
                a_col,
                &mut [],
                &mut poisoned_arena::<BE>(bytes).arena(),
            )
        }))
        .expect_err(message);
        let refused = refused
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| refused.downcast_ref::<&str>().copied());
        assert_eq!(refused, Some(message), "a plain normalization refused with another message");
        assert_eq!(
            BE::to_host_bytes(res.data()),
            before,
            "{message}: the destination was written"
        );
    }
}

// An empty source represents zero even when the shift puts the rounding boundary
// above it. `normalize` sizes a carry by its query at the quotient and full remainder
// limbs it is handed.
pub(super) fn check_empty_normalize<BE: TestBackend<Rg>, Rg: Ring>(
    n: usize,
    mut normalize: impl FnMut(&mut VecZnxBackendMut<'_, BE, Rg>, i64, &mut [RoundingWitness<'_, BE, Rg>], Option<(usize, usize)>),
) {
    let check = |v: &VecZnx<BE::OwnedBuf, i64, Rg>| {
        let host = download_vec_znx::<BE, Rg>(v);
        for j in 0..host.size() {
            assert!(host.at(0, j).iter().all(|&x| x == 7));
            assert!(host.at(1, j).iter().all(|&x| x == 0));
        }
    };
    for (size, offset) in [(0, -1), (1, -9)] {
        let mut sum = VecZnxBigOwned::<BE, Rg>::alloc(n, 1, 0);
        let mut q = dirty::<BE, Rg>(n, 2, 1);
        let mut r = dirty::<BE, Rg>(n, 2, 2);
        let carry = RoundingCarry {
            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut q), 1),
            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut r), 1)),
        };
        let dropped = rounding_remainder_size(size * 8, offset, 0, 8);
        for (mut witnesses, extra) in [
            (vec![], None),
            (vec![RoundingWitness::Sum(sum.to_backend_mut(), 0)], None),
            (vec![RoundingWitness::Carry(carry)], Some((1, dropped))),
        ] {
            let mut res = dirty::<BE, Rg>(n, 2, size);
            normalize(&mut vec_znx_backend_mut::<BE, Rg>(&mut res), offset, &mut witnesses, extra);
            check(&res);
        }
        check(&q);
        check(&r);
    }
}

// Interpret two 4-bit limbs as a signed numerator over 256. Round once with integer
// division, then split the result and the exact error into centered digits. Neither
// calculation relies on a backend normalizer or the production remainder query.
fn check_carry<BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg>, Rg: Ring>(module: &Module<BE>, n: usize)
where
    Module<BE>: VecZnxBigNormalizeTmpBytes + VecZnxBigNormalizeCarryTmpBytes,
{
    fn centered(x: i64, base: i64) -> i64 {
        (x + base / 2).rem_euclid(base) - base / 2
    }
    let mut input = VecZnxOwned::<i64, Rg>::alloc(n, 1, 3);
    // The logical source skips a nonzero limb. A dense read changes every answer.
    input.at_mut(0, 1).fill(91);
    for i in 0..n {
        input.at_mut(0, 0)[i] = [8, -9, 7, -8, 24, -23, 0, 1][i % 8];
        input.at_mut(0, 2)[i] = [8, -8, 8, -8, 7, -9, 1, -1][i % 8];
    }
    let big = big_from_small(module, &upload_vec_znx::<BE, Rg>(&input)).window_limbs(0, 2, 2);
    for (width, k, offset, limbs) in [(4, 4, 0, 2), (5, 3, -1, 3), (3, 3, 2, 2)] {
        let (res, q, r) = normalize_carry_to_host(module, (4, width, k, offset), (1, 1, Some(limbs)), &big);
        let r = r.unwrap();
        let bits = (8 - offset) as usize;
        let divisor = 1_i64 << (bits - k);
        for i in 0..n {
            let x = 16 * input.at(0, 0)[i] + input.at(0, 2)[i];
            let y = x.div_euclid(divisor);
            let twice = 2 * x.rem_euclid(divisor);
            let rounded = y + i64::from(twice > divisor || (twice == divisor && y % 2 != 0));
            let scaled = rounded << (width - k);
            let low = centered(scaled, 1 << width);
            assert_eq!(res.at(0, 0)[i], low);
            assert_eq!(q.at(0, 0)[i], centered((scaled - low) >> width, 1 << width));
            let mut error = (x - divisor * rounded) << (4 * limbs - bits);
            for j in (0..limbs).rev() {
                let digit = centered(error, 16);
                assert_eq!(r.at(0, j)[i], digit);
                error = (error - digit) / 16;
            }
        }
    }
    for offset in (i64::MIN..=i64::MIN + 8).chain([i64::MAX]) {
        let (res, q, _) = normalize_carry_to_host(module, (4, 8, 8, offset), (1, 1, None), &big);
        for value in [res, q] {
            assert!(value.at(0, 0).iter().all(|&x| x == 0));
        }
    }
    let empty = VecZnxBigOwned::<BE, Rg>::alloc(n, 1, 0);
    check_empty_normalize::<BE, Rg>(n, |res, offset, witnesses, carry| {
        let bytes = carry.map_or_else(
            || module.vec_znx_big_normalize_tmp_bytes(),
            |(quotient, remainder)| module.vec_znx_big_normalize_carry_tmp_bytes(res.size(), quotient, remainder),
        );
        module.vec_znx_big_normalize(
            1,
            res,
            8,
            res.size() * 8,
            offset,
            1,
            &empty.to_backend_ref(),
            8,
            0,
            witnesses,
            &mut poisoned_arena::<BE>(bytes).arena(),
        );
    });
    super::assert_refused("carry limb count overflow", || {
        vec_znx_big_normalize_carry_tmp_bytes_derived::<BE, Rg>(module, usize::MAX, 1, 0);
    });

    let bytes = module.vec_znx_big_normalize_carry_tmp_bytes(input.size(), 1, 2);
    let mut res = upload_vec_znx::<BE, Rg>(&input);
    let mut q = dirty::<BE, Rg>(n, 1, 1);
    let mut r = dirty::<BE, Rg>(n, 1, 2);
    let before = [&big.data, res.data(), q.data(), r.data()].map(BE::to_host_bytes);
    for (width, col, step, available, reason) in [
        (63, 0, 1, Some(bytes), "source radix"),
        (4, 1, 1, Some(bytes), "quotient has no such column"),
        (4, 0, 2, Some(bytes), "exceeds the backing buffer"),
        (4, 0, 1, bytes.checked_sub(1), "vec_znx_big_normalize: insufficient scratch"),
    ] {
        let Some(available) = available else { continue };
        let shape = VecZnxShape::new(n, 1, 3).window_limbs(0, step, 2);
        super::assert_refused(reason, || {
            let carry = RoundingCarry {
                quotient: (vec_znx_backend_mut::<BE, Rg>(&mut q), col),
                remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut r).with_shape(shape), 0)),
            };
            module.vec_znx_big_normalize(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                4,
                4,
                0,
                0,
                &big.to_backend_ref(),
                width,
                0,
                &mut [RoundingWitness::Carry(carry)],
                &mut poisoned_arena::<BE>(available).arena(),
            );
        });
        assert!(before == [&big.data, res.data(), q.data(), r.data()].map(BE::to_host_bytes));
    }

    // The sum must hold both logical source limbs even when the result takes only one.
    let mut res = dirty::<BE, Rg>(n, 1, 1);
    let mut sum = big_from_small(module, &res);
    let before = [&big.data, res.data(), &sum.data].map(BE::to_host_bytes);
    super::assert_refused("vec_znx_big_normalize: the witness has fewer limbs than the source", || {
        module.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            4,
            4,
            0,
            0,
            &big.to_backend_ref(),
            4,
            0,
            &mut [RoundingWitness::Sum(sum.to_backend_mut(), 0)],
            &mut poisoned_arena::<BE>(module.vec_znx_big_normalize_tmp_bytes()).arena(),
        );
    });
    assert!(before == [&big.data, res.data(), &sum.data].map(BE::to_host_bytes));
}

/// `p * 2^-shift` rounded to the nearest integer, ties to the even one; a negative `shift` scales up exactly.
fn model_round(p: &IBig, shift: i128) -> IBig {
    if shift <= 0 {
        return p << usize::try_from(-shift).unwrap();
    }
    let shift = usize::try_from(shift).unwrap();
    let floor: IBig = p >> shift;
    let rest: IBig = p - (&floor << shift);
    let half: IBig = IBig::ONE << (shift - 1);
    let odd: bool = &floor - ((&floor >> 1) << 1) != IBig::ZERO;
    if rest > half || (rest == half && odd) {
        floor + IBig::ONE
    } else {
        floor
    }
}

/// The last `count` limbs, most significant first, of the canonical digits at radix width `b` of `y * 2^pad`: each
/// limb in `[-2^(b-1), 2^(b-1))`, taken from the least significant up, the integer part above them dropped.
fn model_digits(y: &IBig, b: usize, pad: usize, count: usize) -> Vec<i64> {
    let (base, half): (IBig, IBig) = (IBig::ONE << b, IBig::ONE << (b - 1));
    let mut z: IBig = y << pad;
    let mut digits: Vec<i64> = vec![0; count];
    for digit in digits.iter_mut().rev() {
        let mut low: IBig = &z - ((&z >> b) << b);
        if low >= half {
            low -= &base;
        }
        z = (z - &low) >> b;
        *digit = i64::try_from(low).unwrap();
    }
    digits
}

/// What the contract of `vec_znx_big_normalize` defines for one coefficient of a carrying normalization of the
/// source limbs `a`, computed exactly from its definition and notation: the output on `res_size` limbs, the
/// quotient on `quotient_size` and the remainder on `remainder_size`. No backend, normalizer or production size
/// takes part.
fn carry_model(
    a: &[i64],
    (a_base2k, res_base2k, res_k, res_offset): Rounding,
    (res_size, quotient_size, remainder_size): (usize, usize, usize),
) -> [Vec<i64>; 3] {
    let (w, k, offset): (i128, i128, i128) = (a_base2k as i128, res_k as i128, res_offset as i128);
    let (mut res, mut quotient, mut remainder) = (vec![0; res_size], vec![0; quotient_size], vec![0; remainder_size]);
    // v is the scaled sum over the limbs from the first that weighs less than one, as n / 2^e.
    let first: i128 = offset.div_euclid(w).max(0);
    if first >= a.len() as i128 {
        return [res, quotient, remainder];
    }
    let e: i128 = w * a.len() as i128 - offset;
    let n: IBig = a[first as usize..]
        .iter()
        .fold(IBig::ZERO, |sum, &limb| (sum << a_base2k) + IBig::from(limb));
    // rnd(v, res_k) * 2^res_k. Its canonical digits at precision res_k are the output, and the m above them those
    // of canon(v * 2^(-b * m), b, b * m + res_k, m + res.size()), whose first m limbs are the quotient.
    let rounded: IBig = model_round(&n, e - k);
    let live: usize = res_k.div_ceil(res_base2k);
    let digits: Vec<i64> = model_digits(&rounded, res_base2k, live * res_base2k - res_k, quotient_size + live);
    quotient.copy_from_slice(&digits[..quotient_size]);
    res[..live].copy_from_slice(&digits[quotient_size..]);
    // R from its definition: B = a_base2k * a.size() - res_offset bits, none past res_k when B <= res_k.
    let limbs: usize = if e <= k {
        0
    } else {
        usize::try_from((e + w - 1).div_euclid(w) - (k + w - 1).div_euclid(w) + 1).unwrap()
    };
    if limbs > 0 {
        // (v - rnd(v, res_k)) * 2^(a_base2k * (l - 1)) is error / 2^g, with l = ceil(res_k / a_base2k).
        let l: i128 = (k + w - 1).div_euclid(w);
        let error: IBig = (&n << res_k) - (&rounded << usize::try_from(e).unwrap());
        let g: i128 = e + k - w * (l - 1);
        let digits: Vec<i64> = model_digits(&model_round(&error, g - w * limbs as i128), a_base2k, 0, limbs);
        let shared: usize = limbs.min(remainder_size);
        remainder[..shared].copy_from_slice(&digits[..shared]);
    }
    [res, quotient, remainder]
}

/// The coefficients the exact model checks: it is slow, and the first 64 and last 8 of each column keep the
/// emulated lanes fast while covering both ends of every limb.
fn model_coefficients(n: usize) -> impl Iterator<Item = usize> {
    (0..n.min(64)).chain(n.saturating_sub(8).max(64)..n)
}

/// Checks `vec_znx_big_normalize` with a carry against the reference backend and an exact model. Covers one- and
/// two-limb quotients and exact, short, extended and omitted remainders. A sum witness receives the whole source
/// with zero extension. A shorter witness is refused before any write, and so is an invalid call without a witness,
/// with the messages of `check_big_normalize`. Both witnesses preserve the ordinary result
/// across radices, precisions on and between limb boundaries, zero precision and offsets of both signs.
pub fn test_vec_znx_big_normalize_carry<BR: TestBackend<Rg>, BT: TestBackend<Rg> + HalVecZnxBigImpl<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxAddAssign<BR, Rg>
        + VecZnxSubNegateAssign<BR, Rg>,
    Module<BT>: VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigNormalizeCarryTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    check_carry::<BT, Rg>(module_test, params.n);
    check_plain_refusals::<BT, Rg>(module_test, params.n);
    let mut source: Source = module_ref.source([7u8; 32]);
    let cols: usize = 2;
    let mut scratch_plain: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        // 2x - y (x at radix 62, y at radix 1) is uniform on [-2^62, 2^62): the widest words the kernel takes.
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        let mut x = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(1, a_size, &mut a, &mut source);
        module_ref.vec_znx_fill_uniform_source_all(62, a_size * 62, &mut x, &mut source);
        module_ref.vec_znx_sub_negate_assign(
            cols,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut a),
            0,
            &vec_znx_backend_ref::<BR, Rg>(&x),
            0,
        );
        module_ref.vec_znx_add_assign(
            cols,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut a),
            0,
            &vec_znx_backend_ref::<BR, Rg>(&x),
            0,
        );
        let source_host = download_vec_znx::<BR, Rg>(&a);
        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&source_host));

        for res_size in [1, 2, 4] {
            let mut roundings: Vec<Rounding> = vec![(base2k, base2k, 0, 0)];
            for res_offset in [0, 5, -3, base2k as i64, -(base2k as i64) - 1] {
                roundings.push((base2k, base2k, res_size * base2k, res_offset));
                roundings.push((base2k, base2k, res_size * base2k - 1, res_offset));
            }
            roundings.extend(super::vec_znx::cross_normalization_cases(a_size, res_size));
            // A source far below the precision: the limbs of the remainder past it are its sign extension, zero
            // from a radix width of 2 on, and -1 over a positive value at a radix width of 1.
            roundings.push((base2k, base2k, res_size * base2k, -(((a_size + 140) * base2k) as i64) - 1));
            roundings.push((1, 1, res_size, -(a_size as i64 + 140) - 1));

            for rounding in roundings {
                let (a_base2k, res_base2k, res_k, res_offset) = rounding;
                let dropped: usize = rounding_remainder_size(res_k, res_offset, a_size, a_base2k);
                let plain = normalize_big_to_host_with_precision(
                    module_test,
                    (a_base2k, res_base2k),
                    res_k,
                    res_offset,
                    res_size,
                    &a_test,
                    &mut scratch_plain,
                );
                for (quotient_size, remainder_size) in [
                    (1, None),
                    (1, Some(dropped.max(1))),
                    (2, Some(dropped + 1)),
                    (2, Some(dropped.saturating_sub(1).max(1))),
                ] {
                    let sizes = (res_size, quotient_size, remainder_size);
                    let want = normalize_carry_to_host(module_ref, rounding, sizes, &a_ref);
                    let have = normalize_carry_to_host(module_test, rounding, sizes, &a_test);
                    let case = format!(
                        "a_size={a_size} a_base2k={a_base2k} res_size={res_size} res_base2k={res_base2k} k={res_k} \
                         offset={res_offset} quotient_size={quotient_size} remainder_size={remainder_size:?}"
                    );
                    assert_eq!(plain, have.0, "the carrying kernel rounds to another output: {case}");
                    assert_eq!(want.0, have.0, "output: {case}");
                    assert_eq!(want.1, have.1, "quotient: {case}");
                    assert_eq!(want.2, have.2, "remainder: {case}");
                    for col in 0..cols {
                        for i in model_coefficients(params.n) {
                            let limbs: Vec<i64> = (0..a_size).map(|j| source_host.at(col, j)[i]).collect();
                            let [res, quotient, remainder] =
                                carry_model(&limbs, rounding, (res_size, quotient_size, remainder_size.unwrap_or(0)));
                            let at = |v: &VecZnxOwned<i64, Rg>, j: usize| v.at(col, j)[i];
                            for (j, &digit) in res.iter().enumerate() {
                                assert_eq!(at(&have.0, j), digit, "output limb {j} != model at {col},{i}: {case}");
                            }
                            for (j, &digit) in quotient.iter().enumerate() {
                                assert_eq!(at(&have.1, j), digit, "quotient limb {j} != model at {col},{i}: {case}");
                            }
                            if let Some(have) = &have.2 {
                                for (j, &digit) in remainder.iter().enumerate() {
                                    assert_eq!(at(have, j), digit, "remainder limb {j} != model at {col},{i}: {case}");
                                }
                            }
                        }
                    }
                }
                for sum_size in [a_size, a_size + 1] {
                    let case = format!(
                        "a_size={a_size} a_base2k={a_base2k} res_size={res_size} res_base2k={res_base2k} k={res_k} \
                         offset={res_offset} sum_size={sum_size}"
                    );
                    let mut res = module_test.vec_znx_alloc(params.n, cols, res_size);
                    let sums = with_witnesses::<BT, Rg>(params.n, cols, Taken::Sum(sum_size), |witnesses| {
                        module_test.vec_znx_big_normalize(
                            cols,
                            &mut vec_znx_backend_mut::<BT, Rg>(&mut res),
                            res_base2k,
                            res_k,
                            res_offset,
                            0,
                            &a_test.to_backend_ref(),
                            a_base2k,
                            0,
                            witnesses,
                            &mut scratch_plain.arena(),
                        );
                    });
                    assert_eq!(
                        plain,
                        download_vec_znx::<BT, Rg>(&res),
                        "a sum witness changes the output: {case}"
                    );
                    assert_sums(&sums, &a_test, &case);
                }
            }
        }
    }
}

pub fn test_vec_znx_big_sub<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSub<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSub<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for b_size in [1, 2, 3, 4] {
            let mut b = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);

            let b_ref = big_from_small(module_ref, &b);
            let b_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&b)));

            for res_size in [1, 2, 3, 4] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_sub(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &a_ref.to_backend_ref(),
                    0,
                    &b_ref.to_backend_ref(),
                    0,
                );
                module_test.vec_znx_big_sub(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &a_test.to_backend_ref(),
                    0,
                    &b_test.to_backend_ref(),
                    0,
                );

                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_sub_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_sub_assign(cols, &mut res_big_ref.to_backend_mut(), 0, &a_ref.to_backend_ref(), 0);
            module_test.vec_znx_big_sub_assign(cols, &mut res_big_test.to_backend_mut(), 0, &a_test.to_backend_ref(), 0);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_sub_negate_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubNegateAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubNegateAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_sub_negate_assign(cols, &mut res_big_ref.to_backend_mut(), 0, &a_ref.to_backend_ref(), 0);
            module_test.vec_znx_big_sub_negate_assign(cols, &mut res_big_test.to_backend_mut(), 0, &a_test.to_backend_ref(), 0);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_sub_small_a<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubSmallA<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubSmallA<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for b_size in [1, 2, 3, 4] {
            let mut b_ref = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Rg>(&b_ref);
            let b_test = upload_vec_znx::<BT, Rg>(&b);

            for res_size in [1, 2, 3, 4] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_sub_small_a(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &vec_znx_backend_ref::<BR, Rg>(&b_ref),
                    0,
                    &a_ref.to_backend_ref(),
                    0,
                );
                module_test.vec_znx_big_sub_small_a(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &vec_znx_backend_ref::<BT, Rg>(&b_test),
                    0,
                    &a_test.to_backend_ref(),
                    0,
                );

                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_sub_small_b<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubSmallB<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubSmallB<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&a)));

        for b_size in [1, 2, 3, 4] {
            let mut b_ref = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Rg>(&b_ref);
            let b_test = upload_vec_znx::<BT, Rg>(&b);

            for res_size in [1, 2, 3, 4] {
                let mut res_big_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
                let mut res_big_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

                // Reference
                module_ref.vec_znx_big_sub_small_b(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &a_ref.to_backend_ref(),
                    0,
                    &vec_znx_backend_ref::<BR, Rg>(&b_ref),
                    0,
                );
                module_test.vec_znx_big_sub_small_b(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &a_test.to_backend_ref(),
                    0,
                    &vec_znx_backend_ref::<BT, Rg>(&b_test),
                    0,
                );

                let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

pub fn test_vec_znx_big_sub_small_a_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubSmallAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubSmallAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);

        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

            let mut res_big_ref = big_from_small(module_ref, &res);
            let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

            module_ref.vec_znx_big_sub_small_assign(
                cols,
                &mut res_big_ref.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                0,
            );
            module_test.vec_znx_big_sub_small_assign(
                cols,
                &mut res_big_test.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BT, Rg>(&a_test),
                0,
            );

            assert_eq!(a.digest_u64(), a_digest);

            let res_small_ref = normalize_big_to_host(module_ref, base2k, &res_big_ref, &mut scratch_ref);
            let res_small_test = normalize_big_to_host(module_test, base2k, &res_big_test, &mut scratch_test);

            assert_eq!(res_small_ref, res_small_test);
        }
    }
}

pub fn test_vec_znx_big_sub_small_b_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigSubSmallNegateAssign<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigSubSmallNegateAssign<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);

        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            for res_offset in -(base2k as i64)..=(base2k as i64) {
                let mut res = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut source);

                let mut res_big_ref = big_from_small(module_ref, &res);
                let mut res_big_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&download_vec_znx::<BR, Rg>(&res)));

                module_ref.vec_znx_big_sub_small_negate_assign(
                    cols,
                    &mut res_big_ref.to_backend_mut(),
                    0,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    0,
                );
                module_test.vec_znx_big_sub_small_negate_assign(
                    cols,
                    &mut res_big_test.to_backend_mut(),
                    0,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    0,
                );

                assert_eq!(a.digest_u64(), a_digest);

                let res_small_ref =
                    normalize_big_to_host_with_offset(module_ref, base2k, res_offset, res_size, &res_big_ref, &mut scratch_ref);
                let res_small_test = normalize_big_to_host_with_offset(
                    module_test,
                    base2k,
                    res_offset,
                    res_size,
                    &res_big_test,
                    &mut scratch_test,
                );

                assert_eq!(res_small_ref, res_small_test);
            }
        }
    }
}

/// Pins `vec_znx_big_from_small`: the promoted column holds the input limb by
/// limb and zeroes the limbs past it, so normalizing it back returns the input.
pub fn test_vec_znx_big_from_small<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR> + VecZnxBigFromSmall<BR, Rg> + VecZnxBigNormalize<BR, Rg> + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAlloc<BT> + VecZnxBigFromSmall<BT, Rg> + VecZnxBigNormalize<BT, Rg> + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref_backend, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
        let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_ref: VecZnxBigOwned<BR, Rg> = module_ref.vec_znx_big_alloc(params.n, cols, res_size);
            let mut res_test: VecZnxBigOwned<BT, Rg> = module_test.vec_znx_big_alloc(params.n, cols, res_size);

            module_ref.vec_znx_big_from_small(
                cols,
                &mut res_ref.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
                0,
            );
            module_test.vec_znx_big_from_small(
                cols,
                &mut res_test.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
                0,
            );

            let got_ref = normalize_big_to_host(module_ref, base2k, &res_ref, &mut scratch_ref);
            let got_test = normalize_big_to_host(module_test, base2k, &res_test, &mut scratch_test);
            assert_eq!(got_ref, got_test);

            // The input is canonical, so with room to hold it the round trip is
            // the identity and the limbs past it are zero.
            if res_size >= a_size {
                let mut want = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                for j in 0..cols {
                    for limb in 0..res_size {
                        if limb < a_size {
                            want.at_mut(j, limb).copy_from_slice(a.at(j, limb));
                        } else {
                            want.at_mut(j, limb).fill(0);
                        }
                    }
                }
                assert_eq!(got_ref, want);
            }
        }
    }
}

/// Pins `vec_znx_big_inner_sum`: one destination coefficient per limb receives
/// the sum of that limb's coefficients, and nothing else is written.
pub fn test_vec_znx_big_inner_sum<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigInnerSum<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigInnerSum<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    let n: usize = params.n;
    assert_eq!(n, params.n);

    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    for a_size in [1, 2, 4] {
        let mut a = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);

        let a_ref = big_from_small(module_ref, &a);
        let a = download_vec_znx::<BR, Rg>(&a);
        let a_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&a));

        for res_size in [1, 2, 4] {
            if res_size > a_size {
                continue;
            }
            for res_coeff in [0, 1, n - 1] {
                let zeros = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                let mut res_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&zeros));
                let mut res_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&zeros));

                module_ref.vec_znx_big_inner_sum(cols, &mut res_ref.to_backend_mut(), 0, res_coeff, &a_ref.to_backend_ref(), 0);
                module_test.vec_znx_big_inner_sum(
                    cols,
                    &mut res_test.to_backend_mut(),
                    0,
                    res_coeff,
                    &a_test.to_backend_ref(),
                    0,
                );

                let got_ref = normalize_big_to_host(module_ref, base2k, &res_ref, &mut scratch_ref);
                let got_test = normalize_big_to_host(module_test, base2k, &res_test, &mut scratch_test);
                assert_eq!(got_ref, got_test);

                let mut want_host = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
                for j in 0..cols {
                    for limb in 0..res_size {
                        let slice = want_host.at_mut(j, limb);
                        slice.fill(0);
                        slice[res_coeff] = a.at(j, limb).iter().sum();
                    }
                }
                let want_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&want_host));
                let want = normalize_big_to_host(module_ref, base2k, &want_ref, &mut scratch_ref);
                assert_eq!(got_ref, want, "res_coeff {res_coeff}");
            }
        }
    }
}

/// Pins `vec_znx_big_col_weighted_sum`: every destination coefficient below
/// `coeffs` is the weighted sum over the selected columns, and the rest is zero.
pub fn test_vec_znx_big_col_weighted_sum<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigColWeightedSum<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigColWeightedSum<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    let n: usize = params.n;
    assert_eq!(n, params.n);

    let cols: usize = 3;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    let mut weights = ScalarZnxOwned::<i64, Rg>::alloc(params.n, 2);
    fill_ternary(&mut weights, &mut source);
    let weights_ref = upload_scalar_znx::<BR, Rg>(&weights);
    let weights_test = upload_scalar_znx::<BT, Rg>(&weights);

    for a_size in [1, 2, 4] {
        let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref_backend, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
        let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 4] {
            if res_size > a_size {
                continue;
            }
            for weights_col in [0, 1] {
                for coeffs in [1, n / 2, n] {
                    let take: usize = 2;
                    let zeros = VecZnxOwned::<i64, Rg>::alloc(params.n, 1, res_size);
                    let mut res_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&zeros));
                    let mut res_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&zeros));

                    module_ref.vec_znx_big_col_weighted_sum(
                        &mut res_ref.to_backend_mut(),
                        0,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
                        &scalar_znx_backend_ref::<BR, Rg>(&weights_ref),
                        weights_col,
                        take,
                        coeffs,
                    );
                    module_test.vec_znx_big_col_weighted_sum(
                        &mut res_test.to_backend_mut(),
                        0,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
                        &scalar_znx_backend_ref::<BT, Rg>(&weights_test),
                        weights_col,
                        take,
                        coeffs,
                    );

                    let got_ref = normalize_big_to_host(module_ref, base2k, &res_ref, &mut scratch_ref);
                    let got_test = normalize_big_to_host(module_test, base2k, &res_test, &mut scratch_test);
                    assert_eq!(got_ref, got_test);

                    let mut want_host = VecZnxOwned::<i64, Rg>::alloc(params.n, 1, res_size);
                    for limb in 0..res_size {
                        let mut acc: Vec<i64> = vec![0; n];
                        for col in 0..take {
                            let weight: i64 = weights.at(weights_col, 0)[col];
                            for (k, slot) in acc.iter_mut().enumerate().take(coeffs) {
                                *slot += a.at(col, limb)[k] * weight;
                            }
                        }
                        want_host.at_mut(0, limb).copy_from_slice(&acc);
                    }
                    let want_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&want_host));
                    let want = normalize_big_to_host(module_ref, base2k, &want_ref, &mut scratch_ref);
                    assert_eq!(got_ref, want, "weights_col {weights_col} coeffs {coeffs}");
                }
            }
        }
    }
}

/// Pins `vec_znx_big_scalar_product`: the coefficient-wise product of a `VecZnx`
/// limb with a `ScalarZnx`, widened to big words.
pub fn test_vec_znx_big_scalar_product<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigScalarProduct<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigScalarProduct<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    let n: usize = params.n;
    assert_eq!(n, params.n);

    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_big_normalize_tmp_bytes());

    let mut b = ScalarZnxOwned::<i64, Rg>::alloc(params.n, cols);
    fill_ternary(&mut b, &mut source);
    let b_ref = upload_scalar_znx::<BR, Rg>(&b);
    let b_test = upload_scalar_znx::<BT, Rg>(&b);

    for a_size in [1, 2, 4] {
        let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref_backend, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
        let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 4] {
            if res_size > a_size {
                continue;
            }
            let zeros = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let mut res_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&zeros));
            let mut res_test = big_from_small(module_test, &upload_vec_znx::<BT, Rg>(&zeros));

            module_ref.vec_znx_big_scalar_product(
                cols,
                &mut res_ref.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
                0,
                &scalar_znx_backend_ref::<BR, Rg>(&b_ref),
                0,
            );
            module_test.vec_znx_big_scalar_product(
                cols,
                &mut res_test.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
                0,
                &scalar_znx_backend_ref::<BT, Rg>(&b_test),
                0,
            );

            let got_ref = normalize_big_to_host(module_ref, base2k, &res_ref, &mut scratch_ref);
            let got_test = normalize_big_to_host(module_test, base2k, &res_test, &mut scratch_test);
            assert_eq!(got_ref, got_test);

            let mut want_host = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            for j in 0..cols {
                for limb in 0..res_size {
                    let product: Vec<i64> = (0..n).map(|k| a.at(j, limb)[k] * b.at(j, 0)[k]).collect();
                    want_host.at_mut(j, limb).copy_from_slice(&product);
                }
            }
            let want_ref = big_from_small(module_ref, &upload_vec_znx::<BR, Rg>(&want_host));
            let want = normalize_big_to_host(module_ref, base2k, &want_ref, &mut scratch_ref);
            assert_eq!(got_ref, want);
        }
    }
}
