use super::{
    TestParams, download_scalar_znx, download_vec_znx, scalar_znx_backend_mut, scalar_znx_backend_ref, upload_scalar_znx,
    upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref,
};

use rand_core::Rng;

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        ScalarZnxAutomorphism, ScalarZnxCIEmbed, VecZnxAdd, VecZnxAddAssign, VecZnxAddScalarAssign, VecZnxAutomorphism,
        VecZnxAutomorphismAssign, VecZnxAutomorphismAssignTmpBytes, VecZnxCIEmbed, VecZnxCITrace, VecZnxCopy,
        VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxLsh,
        VecZnxLshAssign, VecZnxLshTmpBytes, VecZnxMulXpMinusOne, VecZnxMulXpMinusOneAssign, VecZnxMulXpMinusOneAssignTmpBytes,
        VecZnxNegate, VecZnxNegateAssign, VecZnxNormalize, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes, VecZnxRotate,
        VecZnxRotateAssign, VecZnxRotateAssignTmpBytes, VecZnxRsh, VecZnxRshAssign, VecZnxRshTmpBytes, VecZnxSub,
        VecZnxSubAssign, VecZnxSubNegateAssign, VecZnxSwitchRing, VecZnxZero,
    },
    layouts::{
        ConjugateInvariant, DigestU64, HostDataRef, Module, Ring, ScalarZnxAsVecZnxBackendMut, Standard, VecZnx, VecZnxOwned,
        ZnxView, ZnxViewMut,
    },
    source::Source,
};

pub(crate) fn assert_canonical<Rg: Ring>(a: &VecZnx<impl HostDataRef, i64, Rg>, base2k: usize, k: usize) {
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

pub(super) fn cross_normalization_cases(a_size: usize, res_size: usize) -> Vec<(usize, usize, usize, i64)> {
    let mut cases = Vec::new();
    if matches!(a_size, 1 | 4) && matches!(res_size, 1 | 4) {
        for (a_base, res_base) in [(1, 2), (2, 1), (17, 50), (50, 17), (50, 51), (51, 50), (51, 62), (62, 51)] {
            for k in [
                res_size * res_base - res_base / 2 - 1,
                res_size.saturating_sub(1).max(1) * res_base - 1,
            ] {
                for offset in [-(a_base as i64) - 1, 0, a_base as i64 + 1] {
                    cases.push((a_base, res_base, k, offset));
                }
            }
        }
    }
    cases
}

pub fn test_vec_znx_zero_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxZero<BT, Rg>,
{
    let base2k = params.base2k;
    let _n: usize = params.n;
    let cols: usize = 2;
    let mut source: Source = _module_ref.source([5u8; 32]);

    for size in [1, 2, 3, 4] {
        for col_i in 0..cols {
            let mut backend = module_test.vec_znx_alloc(params.n, cols, size);
            module_test.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut backend, &mut source);
            let mut expected = download_vec_znx::<BT, Rg>(&backend);

            for limb in 0..size {
                expected.at_mut(col_i, limb).fill(0);
            }
            module_test.vec_znx_zero(1, &mut vec_znx_backend_mut::<BT, Rg>(&mut backend), col_i);

            assert_eq!(expected, download_vec_znx::<BT, Rg>(&backend));
        }
    }
}

pub fn test_vec_znx_add_scalar_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAddScalarAssign<BR, Rg>,
    Module<BT>: VecZnxAddScalarAssign<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut b_ref = module_ref.scalar_znx_alloc(params.n, cols);
    for col in 0..cols {
        module_ref.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BR, Rg>::as_vec_znx_backend_mut(&mut b_ref),
            col,
            &mut source,
        );
    }
    let b = download_scalar_znx::<BR, Rg>(&b_ref);
    let b_digest: u64 = b.digest_u64();
    let b_test = upload_scalar_znx::<BT, Rg>(&b);

    for res_size in [1usize, 2, 3, 4] {
        let mut rest_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut rest_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

        let rest_ref = download_vec_znx::<BR, Rg>(&rest_ref_backend);
        res_test.raw_mut().copy_from_slice(rest_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

        for i in 0..cols {
            module_ref.vec_znx_add_scalar_assign(
                1,
                &mut vec_znx_backend_mut::<BR, Rg>(&mut rest_ref_backend),
                i,
                res_size - 1,
                &scalar_znx_backend_ref::<BR, Rg>(&b_ref),
                i,
            );
            module_test.vec_znx_add_scalar_assign(
                1,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                i,
                res_size - 1,
                &scalar_znx_backend_ref::<BT, Rg>(&b_test),
                i,
            );
        }

        assert_eq!(b.digest_u64(), b_digest);
        assert_eq!(
            download_vec_znx::<BR, Rg>(&rest_ref_backend),
            download_vec_znx::<BT, Rg>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_add_matches_reference<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAdd<BR, Rg>,
    Module<BT>: VecZnxAdd<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let mut source: Source = module_ref.source([13u8; 32]);

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for b_size in [1, 2, 3, 4] {
            let mut b_ref = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Rg>(&b_ref);
            let b_digest: u64 = b.digest_u64();
            let b_test = upload_vec_znx::<BT, Rg>(&b);

            for res_size in [1, 2, 3, 4] {
                let mut wrapper_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
                let mut backend = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

                let wrapper = download_vec_znx::<BR, Rg>(&wrapper_backend);
                backend.data_mut().copy_from_slice(wrapper.data());
                let mut backend_owned = upload_vec_znx::<BT, Rg>(&backend);

                for col_i in 0..cols {
                    module_ref.vec_znx_add(
                        1,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut wrapper_backend),
                        col_i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        col_i,
                        &vec_znx_backend_ref::<BR, Rg>(&b_ref),
                        col_i,
                    );
                    module_test.vec_znx_add(
                        1,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_owned),
                        col_i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        col_i,
                        &vec_znx_backend_ref::<BT, Rg>(&b_test),
                        col_i,
                    );
                }

                assert_eq!(a.digest_u64(), a_digest);
                assert_eq!(b.digest_u64(), b_digest);
                assert_eq!(
                    download_vec_znx::<BR, Rg>(&wrapper_backend),
                    download_vec_znx::<BT, Rg>(&backend_owned)
                );
            }
        }
    }
}

pub fn test_vec_znx_add_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAddAssign<BR, Rg>,
    Module<BT>: VecZnxAddAssign<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_ref.vec_znx_add_assign(
                    1,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
                module_test.vec_znx_add_assign(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_add_assign_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxAddAssign<BT, Rg>,
{
    let base2k = params.base2k;
    let _n: usize = params.n;
    let cols: usize = 2;
    let mut source: Source = _module_ref.source([14u8; 32]);

    for a_size in [1, 2, 3, 4] {
        let mut a_backend = module_test.vec_znx_alloc(params.n, cols, a_size);
        module_test.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_backend, &mut source);
        let a = download_vec_znx::<BT, Rg>(&a_backend);
        let a_digest: u64 = a.digest_u64();

        for res_size in [1, 2, 3, 4] {
            let mut wrapper_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
            module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
            let mut backend = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let wrapper = download_vec_znx::<BT, Rg>(&wrapper_backend);
            backend.data_mut().copy_from_slice(wrapper.data());
            let mut backend_backend = upload_vec_znx::<BT, Rg>(&backend);

            for col_i in 0..cols {
                module_test.vec_znx_add_assign(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut wrapper_backend),
                    col_i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                    col_i,
                );
                module_test.vec_znx_add_assign(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_backend),
                    col_i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                    col_i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BT, Rg>(&wrapper_backend),
                download_vec_znx::<BT, Rg>(&backend_backend)
            );
        }
    }
}

pub fn test_vec_znx_automorphism<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAutomorphism<BR, Rg>,
    Module<BT>: VecZnxAutomorphism<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let res_ref = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let mut res_ref_backend = upload_vec_znx::<BR, Rg>(&res_ref);
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            let p: i64 = -5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_automorphism(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
                module_test.vec_znx_automorphism(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );

            let p: i64 = 5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_automorphism(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
                module_test.vec_znx_automorphism(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_automorphism_assign<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAutomorphismAssign<BR, Rg> + VecZnxAutomorphismAssignTmpBytes,
    Module<BT>: VecZnxAutomorphismAssign<BT, Rg> + VecZnxAutomorphismAssignTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_automorphism_assign_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_automorphism_assign_tmp_bytes());

    for size in [1, 2, 3, 4] {
        let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, size);

        let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
        res_test.raw_mut().copy_from_slice(res_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

        let p: i64 = -7;

        // Normalize on c
        for i in 0..cols {
            module_ref.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Rg>(&res_ref_backend),
            download_vec_znx::<BT, Rg>(&res_test_backend)
        );

        let p: i64 = 7;

        // Normalize on c
        for i in 0..cols {
            module_ref.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Rg>(&res_ref_backend),
            download_vec_znx::<BT, Rg>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_copy<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxCopy<BR, Rg>,
    Module<BT>: VecZnxCopy<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_0_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_0_backend, &mut source);
            let mut res_1_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
            module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_1_backend, &mut source);

            // Set d to garbage

            // Reference
            for i in 0..cols {
                module_ref.vec_znx_copy(
                    1,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_0_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
                module_test.vec_znx_copy(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_1_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_0_backend),
                download_vec_znx::<BT, Rg>(&res_1_backend)
            );
        }
    }
}

pub fn test_vec_znx_copy_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxCopy<BT, Rg>,
{
    let base2k = params.base2k;
    let _n: usize = params.n;
    let cols: usize = 2;
    let a_col: usize = 0;
    let res_col: usize = 1;
    let mut source: Source = _module_ref.source([3u8; 32]);

    for a_size in [1, 2, 3, 4] {
        let mut a_backend = module_test.vec_znx_alloc(params.n, cols, a_size);
        module_test.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_backend, &mut source);

        for res_size in [1, 2, 3, 4] {
            let mut wrapper_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
            module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
            let mut backend = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let wrapper = download_vec_znx::<BT, Rg>(&wrapper_backend);
            backend.data_mut().copy_from_slice(wrapper.data());
            let mut backend_backend = upload_vec_znx::<BT, Rg>(&backend);

            module_test.vec_znx_copy(
                1,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut wrapper_backend),
                res_col,
                &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                a_col,
            );
            module_test.vec_znx_copy(
                1,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_backend),
                res_col,
                &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                a_col,
            );

            assert_eq!(
                download_vec_znx::<BT, Rg>(&wrapper_backend),
                download_vec_znx::<BT, Rg>(&backend_backend)
            );
        }
    }
}

pub fn test_scalar_znx_automorphism<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: ScalarZnxAutomorphism<BR, Rg>,
    Module<BT>: ScalarZnxAutomorphism<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut a_ref = module_ref.scalar_znx_alloc(params.n, cols);
    for col in 0..cols {
        module_ref.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BR, Rg>::as_vec_znx_backend_mut(&mut a_ref),
            col,
            &mut source,
        );
    }
    let a = download_scalar_znx::<BR, Rg>(&a_ref);
    let a_digest: u64 = a.digest_u64();
    let a_test = upload_scalar_znx::<BT, Rg>(&a);

    let mut res_ref_backend = module_ref.scalar_znx_alloc(params.n, cols);
    let mut res_test_backend = module_test.scalar_znx_alloc(params.n, cols);
    for col in 0..cols {
        module_ref.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BR, Rg>::as_vec_znx_backend_mut(&mut res_ref_backend),
            col,
            &mut source,
        );
    }
    for col in 0..cols {
        module_test.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BT, Rg>::as_vec_znx_backend_mut(&mut res_test_backend),
            col,
            &mut source,
        );
    }

    for p in [-5, 5] {
        for i in 0..cols {
            module_ref.scalar_znx_automorphism(
                1,
                p,
                &mut scalar_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                i,
                &scalar_znx_backend_ref::<BR, Rg>(&a_ref),
                i,
            );
            module_test.scalar_znx_automorphism(
                1,
                p,
                &mut scalar_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                i,
                &scalar_znx_backend_ref::<BT, Rg>(&a_test),
                i,
            );
        }

        assert_eq!(a.digest_u64(), a_digest);
        assert_eq!(
            download_scalar_znx::<BR, Rg>(&res_ref_backend),
            download_scalar_znx::<BT, Rg>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_mul_xp_minus_one<BR: crate::test_suite::TestBackend, BT: crate::test_suite::TestBackend>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxMulXpMinusOne<BR>,
    Module<BT>: VecZnxMulXpMinusOne<BT>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Standard>(&a_ref);

        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Standard>(&a);

        for res_size in [1, 2, 3, 4] {
            let res_ref = VecZnxOwned::<i64>::alloc(params.n, cols, res_size);
            let res_test = VecZnxOwned::<i64>::alloc(params.n, cols, res_size);
            let mut res_ref_backend = upload_vec_znx::<BR, Standard>(&res_ref);
            let mut res_test_backend = upload_vec_znx::<BT, Standard>(&res_test);

            let p: i64 = -5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_mul_xp_minus_one(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Standard>(&a_ref),
                    i,
                );
                module_test.vec_znx_mul_xp_minus_one(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Standard>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BT, Standard>(&res_test_backend),
                download_vec_znx::<BR, Standard>(&res_ref_backend)
            );

            let p: i64 = 5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_mul_xp_minus_one(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Standard>(&a_ref),
                    i,
                );
                module_test.vec_znx_mul_xp_minus_one(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Standard>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BT, Standard>(&res_test_backend),
                download_vec_znx::<BR, Standard>(&res_ref_backend)
            );
        }
    }
}

pub fn test_vec_znx_mul_xp_minus_one_assign<BR: crate::test_suite::TestBackend, BT: crate::test_suite::TestBackend>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxMulXpMinusOneAssign<BR> + VecZnxMulXpMinusOneAssignTmpBytes,
    Module<BT>: VecZnxMulXpMinusOneAssign<BT> + VecZnxMulXpMinusOneAssignTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for size in [1, 2, 3, 4] {
        let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_mul_xp_minus_one_assign_tmp_bytes(size));
        let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_mul_xp_minus_one_assign_tmp_bytes(size));
        let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64>::alloc(params.n, cols, size);

        let res_ref = download_vec_znx::<BR, Standard>(&res_ref_backend);
        res_test.raw_mut().copy_from_slice(res_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Standard>(&res_test);

        let p: i64 = -7;

        for i in 0..cols {
            module_ref.vec_znx_mul_xp_minus_one_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_mul_xp_minus_one_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Standard>(&res_ref_backend),
            download_vec_znx::<BT, Standard>(&res_test_backend)
        );

        let p: i64 = 7;

        for i in 0..cols {
            module_ref.vec_znx_mul_xp_minus_one_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_mul_xp_minus_one_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Standard>(&res_ref_backend),
            download_vec_znx::<BT, Standard>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_negate<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxNegate<BR, Rg>,
    Module<BT>: VecZnxNegate<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_ref.vec_znx_negate(
                    1,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
                module_test.vec_znx_negate(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_negate_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxNegate<BT, Rg>,
{
    let base2k = params.base2k;
    let _n: usize = params.n;
    let cols: usize = 2;
    let a_col: usize = 0;
    let res_col: usize = 1;
    let mut source: Source = _module_ref.source([6u8; 32]);

    for a_size in [1, 2, 3, 4] {
        let mut a_backend = module_test.vec_znx_alloc(params.n, cols, a_size);
        module_test.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_backend, &mut source);

        for res_size in [1, 2, 3, 4] {
            let mut wrapper_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
            module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
            let mut backend = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let wrapper = download_vec_znx::<BT, Rg>(&wrapper_backend);
            backend.data_mut().copy_from_slice(wrapper.data());
            let mut backend_backend = upload_vec_znx::<BT, Rg>(&backend);

            module_test.vec_znx_negate(
                1,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut wrapper_backend),
                res_col,
                &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                a_col,
            );
            module_test.vec_znx_negate(
                1,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_backend),
                res_col,
                &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                a_col,
            );

            assert_eq!(
                download_vec_znx::<BT, Rg>(&wrapper_backend),
                download_vec_znx::<BT, Rg>(&backend_backend)
            );
        }
    }
}

pub fn test_vec_znx_negate_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxNegateAssign<BR, Rg>,
    Module<BT>: VecZnxNegateAssign<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for res_size in [1, 2, 3, 4] {
        let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

        let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
        res_test.raw_mut().copy_from_slice(res_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

        for i in 0..cols {
            module_ref.vec_znx_negate_assign(1, &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend), i);
            module_test.vec_znx_negate_assign(1, &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend), i);
        }

        assert_eq!(
            download_vec_znx::<BR, Rg>(&res_ref_backend),
            download_vec_znx::<BT, Rg>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_negate_assign_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxNegateAssign<BT, Rg>,
{
    let base2k = params.base2k;
    let _n: usize = params.n;
    let cols: usize = 2;
    let mut source: Source = _module_ref.source([7u8; 32]);

    for res_size in [1, 2, 3, 4] {
        for col_i in 0..cols {
            let mut wrapper_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
            module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
            let mut backend = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);
            let wrapper = download_vec_znx::<BT, Rg>(&wrapper_backend);
            backend.data_mut().copy_from_slice(wrapper.data());
            let mut backend_backend = upload_vec_znx::<BT, Rg>(&backend);

            module_test.vec_znx_negate_assign(1, &mut vec_znx_backend_mut::<BT, Rg>(&mut wrapper_backend), col_i);
            module_test.vec_znx_negate_assign(1, &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_backend), col_i);

            assert_eq!(
                download_vec_znx::<BT, Rg>(&wrapper_backend),
                download_vec_znx::<BT, Rg>(&backend_backend)
            );
        }
    }
}

pub fn test_vec_znx_normalize<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxNormalize<BR, Rg> + VecZnxNormalizeTmpBytes,
    Module<BT>: VecZnxNormalize<BT, Rg> + VecZnxNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_normalize_tmp_bytes());

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            for res_offset in -(base2k as i64)..=(base2k as i64) {
                // Set d to garbage
                let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                let mut res_test_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);

                // Reference
                for i in 0..cols {
                    module_ref.vec_znx_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                        base2k,
                        res_size * base2k,
                        res_offset,
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        base2k,
                        i,
                        &mut scratch_ref.arena(),
                    );
                    module_test.vec_znx_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                        base2k,
                        res_size * base2k,
                        res_offset,
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        base2k,
                        i,
                        &mut scratch_test.arena(),
                    );
                }

                assert_eq!(a.digest_u64(), a_digest);
                assert_eq!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend),
                    download_vec_znx::<BT, Rg>(&res_test_backend)
                );
            }

            let same_base = (base2k, base2k, res_size.saturating_sub(1).max(1) * base2k - 1, 0);
            for (a_base, res_base, res_k, offset) in std::iter::once(same_base).chain(cross_normalization_cases(a_size, res_size))
            {
                let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                let mut res_test_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);
                for i in 0..cols {
                    module_ref.vec_znx_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                        res_base,
                        res_k,
                        offset,
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        a_base,
                        i,
                        &mut scratch_ref.arena(),
                    );
                    module_test.vec_znx_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                        res_base,
                        res_k,
                        offset,
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        a_base,
                        i,
                        &mut scratch_test.arena(),
                    );
                }
                let res_ref_host = download_vec_znx::<BR, Rg>(&res_ref_backend);
                let res_test_host = download_vec_znx::<BT, Rg>(&res_test_backend);
                assert_eq!(
                    res_ref_host, res_test_host,
                    "a_base={a_base} res_base={res_base} k={res_k} offset={offset}"
                );
                assert_canonical(&res_test_host, res_base, res_k);
            }
        }
    }
}

pub fn test_vec_znx_normalize_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxNormalizeAssign<BR, Rg> + VecZnxNormalizeTmpBytes,
    Module<BT>: VecZnxNormalizeAssign<BT, Rg> + VecZnxNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_normalize_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_normalize_tmp_bytes());

    for res_size in [1usize, 2, 3, 4] {
        let res_k = res_size.saturating_sub(1).max(1) * base2k - 1;
        let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

        let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
        res_test.raw_mut().copy_from_slice(res_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

        // Reference
        for i in 0..cols {
            module_ref.vec_znx_normalize_assign(
                1,
                base2k,
                res_k,
                0,
                &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_normalize_assign(
                1,
                base2k,
                res_k,
                0,
                &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        let res_ref_host = download_vec_znx::<BR, Rg>(&res_ref_backend);
        let res_test_host = download_vec_znx::<BT, Rg>(&res_test_backend);
        assert_eq!(res_ref_host, res_test_host);
        assert_canonical(&res_test_host, base2k, res_k);
    }
}

pub fn test_vec_znx_rotate<BR: crate::test_suite::TestBackend, BT: crate::test_suite::TestBackend>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxRotate<BR>,
    Module<BT>: VecZnxRotate<BT>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Standard>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Standard>(&a);

        for res_size in [1, 2, 3, 4] {
            let res_ref = VecZnxOwned::<i64>::alloc(params.n, cols, res_size);
            let res_test = VecZnxOwned::<i64>::alloc(params.n, cols, res_size);
            let mut res_ref_backend = upload_vec_znx::<BR, Standard>(&res_ref);
            let mut res_test_backend = upload_vec_znx::<BT, Standard>(&res_test);

            let p: i64 = -5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_rotate(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Standard>(&a_ref),
                    i,
                );
                module_test.vec_znx_rotate(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Standard>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Standard>(&res_ref_backend),
                download_vec_znx::<BT, Standard>(&res_test_backend)
            );

            let p: i64 = 5;

            // Normalize on c
            for i in 0..cols {
                module_ref.vec_znx_rotate(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Standard>(&a_ref),
                    i,
                );
                module_test.vec_znx_rotate(
                    1,
                    p,
                    &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Standard>(&a_test),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Standard>(&res_ref_backend),
                download_vec_znx::<BT, Standard>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_rotate_assign<BR: crate::test_suite::TestBackend, BT: crate::test_suite::TestBackend>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxRotateAssign<BR> + VecZnxRotateAssignTmpBytes,
    Module<BT>: VecZnxRotateAssign<BT> + VecZnxRotateAssignTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_rotate_assign_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_rotate_assign_tmp_bytes());

    for size in [1, 2, 3, 4] {
        let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_ref_backend, &mut source);
        let mut res_test = VecZnxOwned::<i64>::alloc(params.n, cols, size);

        let res_ref = download_vec_znx::<BR, Standard>(&res_ref_backend);
        res_test.raw_mut().copy_from_slice(res_ref.raw());
        let mut res_test_backend = upload_vec_znx::<BT, Standard>(&res_test);

        let p: i64 = -5;

        // Normalize on c
        for i in 0..cols {
            module_ref.vec_znx_rotate_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_rotate_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Standard>(&res_ref_backend),
            download_vec_znx::<BT, Standard>(&res_test_backend)
        );

        let p: i64 = 5;

        // Normalize on c
        for i in 0..cols {
            module_ref.vec_znx_rotate_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BR, Standard>(&mut res_ref_backend),
                i,
                &mut scratch_ref.arena(),
            );
            module_test.vec_znx_rotate_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BT, Standard>(&mut res_test_backend),
                i,
                &mut scratch_test.arena(),
            );
        }

        assert_eq!(
            download_vec_znx::<BR, Standard>(&res_ref_backend),
            download_vec_znx::<BT, Standard>(&res_test_backend)
        );
    }
}

pub fn test_vec_znx_fill_uniform<B: crate::test_suite::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<B>) {
    let n: usize = params.n;
    let base2k: usize = 17;
    let size: usize = 5;
    let mut source: Source = module.source([0u8; 32]);
    let cols: usize = 2;
    let k = base2k * size;
    let zero: Vec<i64> = vec![0; n];
    let one_12_sqrt: f64 = 0.28867513459481287;
    // The estimate averages the `n` coefficients of one column, so its standard
    // error is `sigma * sqrt(1 / 5n)`; five of those give the historical 0.01 at
    // n = 4096. At a small degree the band is loose, at n = 8 it is wider than the
    // 0.5 a sample standard deviation can reach at all, so the small-degree leg of
    // the sweep is a smoke test and the tight check is the full-degree leg.
    let std_tol: f64 = 5.0 * one_12_sqrt * (0.2 / n as f64).sqrt();
    (0..cols).for_each(|col_i| {
        let host_init = VecZnx::alloc(params.n, cols, size);
        let mut a = upload_vec_znx::<B, Rg>(&host_init);
        module.vec_znx_fill_uniform_source(1, base2k, k, &mut vec_znx_backend_mut::<B, Rg>(&mut a), col_i, &mut source);
        let a = download_vec_znx::<B, Rg>(&a);
        (0..cols).for_each(|col_j| {
            if col_j != col_i {
                (0..size).for_each(|limb_i| {
                    assert_eq!(a.at(col_j, limb_i), zero);
                })
            } else {
                let std: f64 = a.stats(base2k, col_i).std();
                assert!(
                    (std - one_12_sqrt).abs() < std_tol,
                    "std={std} ~!= {one_12_sqrt} (tolerance {std_tol})",
                );
            }
        })
    });

    // Verify the specified stream and draw order independently of the backend's
    // sampling helpers. Include the radix endpoints, partial final limbs, and
    // poisoned destination tails and unselected columns.
    for (seed, prefix_len) in [([0u8; 32], 0), ([0xa5u8; 32], 13), (std::array::from_fn(|i| i as u8), 61)] {
        for base2k in [1, 17, 62] {
            for k in [1, base2k, 3 * base2k + 1, size * base2k] {
                for col in 0..cols {
                    let mut expected = VecZnx::alloc(n, cols, size);
                    for (i, value) in expected.raw_mut().iter_mut().enumerate() {
                        *value = i64::MIN + i as i64;
                    }
                    let mut actual = upload_vec_znx::<B, Rg>(&expected);
                    let mut source = module.source(seed);
                    let mut expected_source = module.source(seed);
                    // Exercise both fresh and previously consumed caller streams.
                    let mut prefix = [0u8; 61];
                    source.fill_bytes(&mut prefix[..prefix_len]);
                    expected_source.fill_bytes(&mut prefix[..prefix_len]);
                    let mut child_seed = [0u8; 32];
                    expected_source.fill_bytes(&mut child_seed);
                    let mut draws = module.source_under(module.sampling_prngs().uniform, child_seed);
                    let live_size = k.div_ceil(base2k);
                    let padding = (base2k - k % base2k) % base2k;
                    let mask = (1u64 << base2k) - 1;
                    let half = 1i64 << (base2k - 1);
                    for limb in 0..size {
                        for value in expected.at_mut(col, limb) {
                            *value = if limb < live_size {
                                let digit = (draws.next_u64() & mask) as i64 - half;
                                if limb == live_size - 1 {
                                    let unit = 1i64 << padding;
                                    digit.div_euclid(unit) * unit
                                } else {
                                    digit
                                }
                            } else {
                                0
                            };
                        }
                    }

                    module.vec_znx_fill_uniform_source(
                        1,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<B, Rg>(&mut actual),
                        col,
                        &mut source,
                    );
                    assert_eq!(
                        download_vec_znx::<B, Rg>(&actual),
                        expected,
                        "uniform sampling differs from the contract: seed={seed:?}, base2k={base2k}, k={k}, col={col}"
                    );
                    // The call consumes exactly one 32-byte seed from its caller,
                    // regardless of the number of generated limbs or coefficients.
                    let mut actual_next = [0u8; 96];
                    let mut expected_next = [0u8; 96];
                    source.fill_bytes(&mut actual_next);
                    expected_source.fill_bytes(&mut expected_next);
                    assert_eq!(
                        actual_next, expected_next,
                        "uniform sampling advanced the caller source incorrectly"
                    );
                }
            }
        }
    }
}

pub fn test_vec_znx_lsh<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxLsh<BR, Rg> + VecZnxLshTmpBytes,
    Module<BT>: VecZnxLsh<BT, Rg> + VecZnxLshTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_lsh_tmp_bytes(res_size));
            let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_lsh_tmp_bytes(res_size));
            for k in (0..res_size * base2k).chain([
                res_size * base2k,
                res_size * base2k + 1,
                a_size * base2k,
                a_size * base2k + 1,
                usize::MAX,
            ]) {
                let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                let mut res_test_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);

                // Set d to garbage

                // Reference
                for i in 0..cols {
                    module_ref.vec_znx_lsh(
                        1,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        i,
                        &mut scratch_ref.arena(),
                    );
                    module_test.vec_znx_lsh(
                        1,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        i,
                        &mut scratch_test.arena(),
                    );
                }

                assert_eq!(a.digest_u64(), a_digest);
                assert_eq!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend),
                    download_vec_znx::<BT, Rg>(&res_test_backend)
                );
                // A left shift by the source width has moved every bit of `a`
                // above the integer part, whatever the destination width.
                if k >= a_size * base2k {
                    assert!(
                        download_vec_znx::<BR, Rg>(&res_ref_backend).raw().iter().all(|&x| x == 0),
                        "k = {k} past the source width must zero the destination"
                    );
                }
            }
        }
    }
}

pub fn test_vec_znx_lsh_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxLshAssign<BR, Rg> + VecZnxLshTmpBytes,
    Module<BT>: VecZnxLshAssign<BT, Rg> + VecZnxLshTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for res_size in [1, 2, 3, 4] {
        let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_lsh_tmp_bytes(res_size));
        let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_lsh_tmp_bytes(res_size));
        for k in (0..res_size * base2k).chain([res_size * base2k, res_size * base2k + 1, usize::MAX]) {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_ref.vec_znx_lsh_assign(
                    1,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &mut scratch_ref.arena(),
                );
                module_test.vec_znx_lsh_assign(
                    1,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &mut scratch_test.arena(),
                );
            }

            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
            if k >= res_size * base2k {
                assert!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend).raw().iter().all(|&x| x == 0),
                    "k = {k} past the width must zero the destination"
                );
            }
        }
    }
}

pub fn test_vec_znx_rsh<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxRsh<BR, Rg> + VecZnxRshTmpBytes,
    Module<BT>: VecZnxRsh<BT, Rg> + VecZnxRshTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_rsh_tmp_bytes(res_size));
            let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_rsh_tmp_bytes(res_size));
            for k in (0..res_size * base2k).chain([res_size * base2k, res_size * base2k + 1, usize::MAX]) {
                let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                let mut res_test_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);

                // Set d to garbage

                // Reference
                for i in 0..cols {
                    module_ref.vec_znx_rsh(
                        1,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        i,
                        &mut scratch_ref.arena(),
                    );
                    module_test.vec_znx_rsh(
                        1,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        i,
                        &mut scratch_test.arena(),
                    );
                }

                assert_eq!(a.digest_u64(), a_digest);
                assert_eq!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend),
                    download_vec_znx::<BT, Rg>(&res_test_backend)
                );
                // At exactly the width a source just past half a unit of the last
                // limb still rounds to one, so zero is only promised past it.
                if k > res_size * base2k {
                    assert!(
                        download_vec_znx::<BR, Rg>(&res_ref_backend).raw().iter().all(|&x| x == 0),
                        "k = {k} past the width must zero the destination"
                    );
                }
            }
        }
    }
}

pub fn test_vec_znx_rsh_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxRshAssign<BR, Rg> + VecZnxRshTmpBytes,
    Module<BT>: VecZnxRshAssign<BT, Rg> + VecZnxRshTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for res_size in [1, 2, 3, 4] {
        let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_rsh_tmp_bytes(res_size));
        let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_rsh_tmp_bytes(res_size));
        for k in (0..res_size * base2k).chain([res_size * base2k, res_size * base2k + 1, usize::MAX]) {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_ref.vec_znx_rsh_assign(
                    1,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &mut scratch_ref.arena(),
                );
                module_test.vec_znx_rsh_assign(
                    1,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &mut scratch_test.arena(),
                );
            }

            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
            // At exactly the width a source just past half a unit of the last
            // limb still rounds to one, so zero is only promised past it.
            if k > res_size * base2k {
                assert!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend).raw().iter().all(|&x| x == 0),
                    "k = {k} past the width must zero the destination"
                );
            }
        }
    }
}

pub fn test_vec_znx_sub<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxSub<BR, Rg>,
    Module<BT>: VecZnxSub<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for b_size in [1, 2, 3, 4] {
            let mut b_ref = module_ref.vec_znx_alloc(params.n, cols, b_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Rg>(&b_ref);
            let b_digest: u64 = b.digest_u64();
            let b_test = upload_vec_znx::<BT, Rg>(&b);

            for res_size in [1, 2, 3, 4] {
                let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
                module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                let mut res_test_backend = module_test.vec_znx_alloc(params.n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);

                // Set d to garbage

                // Reference
                for i in 0..cols {
                    module_test.vec_znx_sub(
                        1,
                        &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test),
                        i,
                        &vec_znx_backend_ref::<BT, Rg>(&b_test),
                        i,
                    );
                    module_ref.vec_znx_sub(
                        1,
                        &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                        i,
                        &vec_znx_backend_ref::<BR, Rg>(&b_ref),
                        i,
                    );
                }

                assert_eq!(a.digest_u64(), a_digest);
                assert_eq!(b.digest_u64(), b_digest);

                assert_eq!(
                    download_vec_znx::<BR, Rg>(&res_ref_backend),
                    download_vec_znx::<BT, Rg>(&res_test_backend)
                );
            }
        }
    }
}

pub fn test_vec_znx_sub_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxSubAssign<BR, Rg>,
    Module<BT>: VecZnxSubAssign<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_test.vec_znx_sub_assign(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
                module_ref.vec_znx_sub_assign(
                    1,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_sub_negate_assign<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxSubNegateAssign<BR, Rg>,
    Module<BT>: VecZnxSubNegateAssign<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for a_size in [1, 2, 3, 4] {
        let mut a_ref = module_ref.vec_znx_alloc(params.n, cols, a_size);
        module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
        let a = download_vec_znx::<BR, Rg>(&a_ref);
        let a_digest: u64 = a.digest_u64();
        let a_test = upload_vec_znx::<BT, Rg>(&a);

        for res_size in [1, 2, 3, 4] {
            let mut res_ref_backend = module_ref.vec_znx_alloc(params.n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
            let mut res_test = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, res_size);

            let res_ref = download_vec_znx::<BR, Rg>(&res_ref_backend);
            res_test.raw_mut().copy_from_slice(res_ref.raw());
            let mut res_test_backend = upload_vec_znx::<BT, Rg>(&res_test);

            for i in 0..cols {
                module_test.vec_znx_sub_negate_assign(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                    i,
                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                    i,
                );
                module_ref.vec_znx_sub_negate_assign(
                    1,
                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                    i,
                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                    i,
                );
            }

            assert_eq!(a.digest_u64(), a_digest);
            assert_eq!(
                download_vec_znx::<BR, Rg>(&res_ref_backend),
                download_vec_znx::<BT, Rg>(&res_test_backend)
            );
        }
    }
}

pub fn test_vec_znx_ci_embed_trace<
    BR: crate::test_suite::TestBackend<ConjugateInvariant>,
    BT: crate::test_suite::TestBackend<ConjugateInvariant>,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxCIEmbed<BR> + VecZnxCITrace<BR>,
    Module<BT>: VecZnxCIEmbed<BT> + VecZnxCITrace<BT>,
{
    let base2k = params.base2k;
    let n: usize = params.n;
    let half: usize = n >> 1;
    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);

    for a_size in [1, 2, 3] {
        for res_size in [1, 2, 4] {
            let mut a_ref = module_ref.vec_znx_alloc::<ConjugateInvariant>(half, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);
            let a = download_vec_znx::<BR, ConjugateInvariant>(&a_ref);
            let a_test = upload_vec_znx::<BT, ConjugateInvariant>(&a);
            let mut embedded_ref = module_ref.vec_znx_alloc(n, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut embedded_ref, &mut source);
            let mut embedded_test = upload_vec_znx::<BT, Standard>(&download_vec_znx::<BR, Standard>(&embedded_ref));
            for col in 0..cols {
                module_ref.vec_znx_ci_embed(
                    1,
                    &mut vec_znx_backend_mut::<BR, Standard>(&mut embedded_ref),
                    col,
                    &vec_znx_backend_ref::<BR, ConjugateInvariant>(&a_ref),
                    col,
                );
                module_test.vec_znx_ci_embed(
                    1,
                    &mut vec_znx_backend_mut::<BT, Standard>(&mut embedded_test),
                    col,
                    &vec_znx_backend_ref::<BT, ConjugateInvariant>(&a_test),
                    col,
                );
            }
            let embedded = download_vec_znx::<BR, Standard>(&embedded_ref);
            assert_eq!(embedded, download_vec_znx::<BT, Standard>(&embedded_test));
            for col in 0..cols {
                for limb in 0..res_size {
                    let res = embedded.at(col, limb);
                    if limb >= a_size {
                        assert!(res.iter().all(|&x| x == 0));
                        continue;
                    }
                    let a = a.at(col, limb);
                    assert_eq!((res[0], res[half]), (a[0], 0));
                    for i in 1..half {
                        assert_eq!((res[i], res[n - i]), (a[i], a[i].wrapping_neg()));
                    }
                }
            }

            let mut b_ref = module_ref.vec_znx_alloc(n, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut b_ref, &mut source);
            let b = download_vec_znx::<BR, Standard>(&b_ref);
            let b_test = upload_vec_znx::<BT, Standard>(&b);
            let mut traced_ref = module_ref.vec_znx_alloc::<ConjugateInvariant>(half, cols, res_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut traced_ref, &mut source);
            let mut traced_test =
                upload_vec_znx::<BT, ConjugateInvariant>(&download_vec_znx::<BR, ConjugateInvariant>(&traced_ref));
            let mut round_trip = module_ref.vec_znx_alloc::<ConjugateInvariant>(half, cols, res_size);
            for col in 0..cols {
                module_ref.vec_znx_ci_trace(
                    1,
                    &mut vec_znx_backend_mut::<BR, ConjugateInvariant>(&mut traced_ref),
                    col,
                    &vec_znx_backend_ref::<BR, Standard>(&b_ref),
                    col,
                );
                module_test.vec_znx_ci_trace(
                    1,
                    &mut vec_znx_backend_mut::<BT, ConjugateInvariant>(&mut traced_test),
                    col,
                    &vec_znx_backend_ref::<BT, Standard>(&b_test),
                    col,
                );
                module_ref.vec_znx_ci_trace(
                    1,
                    &mut vec_znx_backend_mut::<BR, ConjugateInvariant>(&mut round_trip),
                    col,
                    &vec_znx_backend_ref::<BR, Standard>(&embedded_ref),
                    col,
                );
            }
            let traced = download_vec_znx::<BR, ConjugateInvariant>(&traced_ref);
            let round_trip = download_vec_znx::<BR, ConjugateInvariant>(&round_trip);
            assert_eq!(traced, download_vec_znx::<BT, ConjugateInvariant>(&traced_test));
            for col in 0..cols {
                for limb in 0..res_size {
                    let (res, twice) = (traced.at(col, limb), round_trip.at(col, limb));
                    if limb >= a_size {
                        assert!(res.iter().chain(twice).all(|&x| x == 0));
                        continue;
                    }
                    let (b, a) = (b.at(col, limb), a.at(col, limb));
                    assert_eq!(res[0], b[0].wrapping_mul(2));
                    for i in 1..half {
                        assert_eq!(res[i], b[i].wrapping_sub(b[n - i]));
                    }
                    assert!(twice.iter().zip(a).all(|(&t, &a)| t == a.wrapping_mul(2)));
                }
            }
        }
    }
}

pub fn test_scalar_znx_ci_embed<
    BR: crate::test_suite::TestBackend<ConjugateInvariant>,
    BT: crate::test_suite::TestBackend<ConjugateInvariant>,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: ScalarZnxCIEmbed<BR>,
    Module<BT>: ScalarZnxCIEmbed<BT>,
{
    let base2k = params.base2k;
    let n: usize = params.n;
    let half: usize = n >> 1;
    let cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);

    let mut a_ref = module_ref.scalar_znx_alloc::<ConjugateInvariant>(half, cols);
    for col in 0..cols {
        module_ref.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BR, ConjugateInvariant>::as_vec_znx_backend_mut(&mut a_ref),
            col,
            &mut source,
        );
    }
    let a = download_scalar_znx::<BR, ConjugateInvariant>(&a_ref);
    let a_test = upload_scalar_znx::<BT, ConjugateInvariant>(&a);
    let mut res_ref = module_ref.scalar_znx_alloc(n, cols);
    let mut res_test = module_test.scalar_znx_alloc(n, cols);
    for col in 0..cols {
        module_ref.scalar_znx_ci_embed(
            1,
            &mut scalar_znx_backend_mut::<BR, Standard>(&mut res_ref),
            col,
            &scalar_znx_backend_ref::<BR, ConjugateInvariant>(&a_ref),
            col,
        );
        module_test.scalar_znx_ci_embed(
            1,
            &mut scalar_znx_backend_mut::<BT, Standard>(&mut res_test),
            col,
            &scalar_znx_backend_ref::<BT, ConjugateInvariant>(&a_test),
            col,
        );
    }
    let res = download_scalar_znx::<BR, Standard>(&res_ref);
    assert_eq!(res, download_scalar_znx::<BT, Standard>(&res_test));
    for col in 0..cols {
        let (res, a) = (res.at(col, 0), a.at(col, 0));
        assert_eq!((res[0], res[half]), (a[0], 0));
        for i in 1..half {
            assert_eq!((res[i], res[n - i]), (a[i], a[i].wrapping_neg()));
        }
    }
}

/// `vec_znx_switch_ring` matches the reference from every source degree from 1 up to `params.n`, into twice and, from
/// degree 2, half that degree.
pub fn test_vec_znx_switch_ring<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxSwitchRing<BR, Rg>,
    Module<BT>: VecZnxSwitchRing<BT, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let mut source: Source = module_ref.source([0u8; 32]);
    let cols: usize = 2;

    for n in (0..=params.n.ilog2()).map(|log| 1usize << log) {
        for a_size in [1, 2, 3, 4] {
            let mut a_ref = module_ref.vec_znx_alloc(n, cols, a_size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_ref, &mut source);

            let a = download_vec_znx::<BR, Rg>(&a_ref);
            let a_digest: u64 = a.digest_u64();
            let a_test = upload_vec_znx::<BT, Rg>(&a);

            for res_size in [1, 2, 3, 4] {
                for res_n in [n << 1, n >> 1].into_iter().filter(|&res_n| res_n > 0) {
                    let mut res_ref_backend = module_ref.vec_znx_alloc(res_n, cols, res_size);
                    module_ref.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_ref_backend, &mut source);
                    let mut res_test_backend = module_test.vec_znx_alloc(res_n, cols, res_size);
                    module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res_test_backend, &mut source);

                    for i in 0..cols {
                        module_ref.vec_znx_switch_ring(
                            1,
                            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
                            i,
                            &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                            i,
                        );
                        module_test.vec_znx_switch_ring(
                            1,
                            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
                            i,
                            &vec_znx_backend_ref::<BT, Rg>(&a_test),
                            i,
                        );
                    }

                    assert_eq!(a.digest_u64(), a_digest);
                    assert_eq!(
                        download_vec_znx::<BR, Rg>(&res_ref_backend),
                        download_vec_znx::<BT, Rg>(&res_test_backend),
                        "n={n} res_n={res_n}"
                    );
                }
            }
        }
    }
}

pub fn test_vec_znx_switch_ring_matches_wrapper<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    _module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BT>: VecZnxSwitchRing<BT, Rg>,
{
    let base2k = params.base2k;
    let n: usize = params.n;
    let cols: usize = 2;
    let a_col: usize = 0;
    let res_col: usize = 1;
    let mut source: Source = _module_ref.source([4u8; 32]);

    for a_size in [1, 2, 3, 4] {
        let mut a_backend = module_test.vec_znx_alloc(params.n, cols, a_size);
        module_test.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a_backend, &mut source);

        for res_n in [n >> 1, n << 1] {
            for res_size in [1, 2, 3, 4] {
                let mut wrapper_backend = module_test.vec_znx_alloc(res_n, cols, res_size);
                module_test.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut wrapper_backend, &mut source);
                let mut backend = VecZnx::alloc(res_n, cols, res_size);
                let wrapper = download_vec_znx::<BT, Rg>(&wrapper_backend);
                backend.data_mut().copy_from_slice(wrapper.data());
                let mut backend_backend = upload_vec_znx::<BT, Rg>(&backend);

                module_test.vec_znx_switch_ring(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut wrapper_backend),
                    res_col,
                    &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                    a_col,
                );
                module_test.vec_znx_switch_ring(
                    1,
                    &mut vec_znx_backend_mut::<BT, Rg>(&mut backend_backend),
                    res_col,
                    &vec_znx_backend_ref::<BT, Rg>(&a_backend),
                    a_col,
                );

                assert_eq!(
                    download_vec_znx::<BT, Rg>(&wrapper_backend),
                    download_vec_znx::<BT, Rg>(&backend_backend)
                );
            }
        }
    }
}

/// `vec_znx_gadget_decompose` against the reference backend and against its
/// contract.
///
/// Sweeps radixes, digit widths on and off limb boundaries, input sizes and
/// digit counts that round the input or pad it, on uniform canonical inputs,
/// inputs of extreme digits (rounding and centering ties) and non-canonical
/// inputs at the edge of the domain. Each result is compared bit for bit with
/// the reference, checked for its limb ranges and centered digits, and
/// recomposed with `vec_znx_normalize` to the input rounded at the gadget
/// precision. One case per shape also writes a window of one column of a
/// prefilled vector, which must leave every other limb and column as it was.
///
/// The sweep runs at `params.n` and again, on a reduced set of shapes, at the
/// module degree, which the suites register above the kernel's chunk length.
pub fn test_vec_znx_gadget_decompose<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxGadgetDecompose<BR, Rg>
        + VecZnxGadgetDecomposeTmpBytes
        + VecZnxFillUniformSourceAll<BR, Rg>
        + VecZnxNormalize<BR, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxAddAssign<BR, Rg>,
    Module<BT>: VecZnxGadgetDecompose<BT, Rg> + VecZnxGadgetDecomposeTmpBytes,
{
    assert_eq!(module_ref.n(), module_test.n());
    let mut source: Source = module_ref.source([7u8; 32]);
    let mut scratch_ref: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_gadget_decompose_tmp_bytes());
    let mut scratch_test: PoisonedArena<BT> = poisoned_arena(module_test.vec_znx_gadget_decompose_tmp_bytes());
    let mut scratch_normalize: PoisonedArena<BR> = poisoned_arena(module_ref.vec_znx_normalize_tmp_bytes());
    let cols: usize = 2;

    let mut degrees = vec![(params.n, false)];
    if module_ref.n() != params.n {
        degrees.push((module_ref.n(), true));
    }
    for (n, reduced) in degrees {
        let radixes: &[usize] = if reduced { &[12, 52] } else { &[1, 5, 12, 17, 30, 52, 62] };
        for &base2k in radixes {
            let mut k_digits: Vec<usize> = if reduced {
                vec![base2k - 1, base2k + 1, 3 * base2k - 1]
            } else {
                vec![1, base2k, 2 * base2k, base2k + 1, 3 * base2k - 1, 7, 61]
            };
            k_digits.dedup();
            for k_digit in k_digits {
                let r = k_digit.div_ceil(base2k);
                let w = k_digit - (r - 1) * base2k;
                let a_sizes: &[usize] = if reduced { &[5] } else { &[1, 2, 5] };
                for &a_size in a_sizes {
                    for dnum in [1usize, 2, 3] {
                        for pattern in 0..5 {
                            let case =
                                format!("n={n} base2k={base2k} k_digit={k_digit} a_size={a_size} dnum={dnum} pattern={pattern}");
                            let mut a = module_ref.vec_znx_alloc(n, cols, a_size);
                            module_ref.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
                            let mut a_host = download_vec_znx::<BR, Rg>(&a);
                            let half = 1i64 << (base2k - 1);
                            for col in 0..cols {
                                for limb in 0..a_size {
                                    for (i, x) in a_host.at_mut(col, limb).iter_mut().enumerate() {
                                        *x = match pattern {
                                            1 | 2 => match (pattern + i + limb) % 3 {
                                                0 => -half,
                                                1 => half - 1,
                                                _ => 0,
                                            },
                                            // Non-canonical, at the edge of the domain.
                                            3 => source.next_i64() >> 2,
                                            _ => *x,
                                        };
                                    }
                                }
                            }
                            // A rounding tie off a limb boundary: the bits below the gadget
                            // precision are exactly one half of its last unit.
                            let gadget_k = dnum * k_digit;
                            let (j0, low) = (gadget_k.div_ceil(base2k) - 1, gadget_k.div_ceil(base2k) * base2k - gadget_k);
                            if pattern == 4 && low > 0 && j0 < a_size {
                                for col in 0..cols {
                                    for x in a_host.at_mut(col, j0).iter_mut() {
                                        *x = ((*x >> low) << low) + (1i64 << (low - 1));
                                    }
                                    for limb in j0 + 1..a_size {
                                        a_host.at_mut(col, limb).fill(0);
                                    }
                                }
                            }
                            let a_ref = upload_vec_znx::<BR, Rg>(&a_host);
                            let a_test = upload_vec_znx::<BT, Rg>(&a_host);
                            let mut res_ref = module_ref.vec_znx_alloc(n, cols, dnum * r);
                            let mut res_test = module_test.vec_znx_alloc(n, cols, dnum * r);
                            for col in 0..cols {
                                module_ref.vec_znx_gadget_decompose(
                                    1,
                                    &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref),
                                    col,
                                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                                    col,
                                    base2k,
                                    k_digit,
                                    &mut scratch_ref.arena(),
                                );
                                module_test.vec_znx_gadget_decompose(
                                    1,
                                    &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test),
                                    col,
                                    &vec_znx_backend_ref::<BT, Rg>(&a_test),
                                    col,
                                    base2k,
                                    k_digit,
                                    &mut scratch_test.arena(),
                                );
                            }
                            let res_host = download_vec_znx::<BR, Rg>(&res_ref);
                            assert_eq!(res_host, download_vec_znx::<BT, Rg>(&res_test), "{case}");

                            // Limb ranges, and centered digits where they fit an i128.
                            let top_half = 1i64 << (w - 1);
                            for col in 0..cols {
                                for q in 0..dnum {
                                    assert!(
                                        res_host.at(col, q * r).iter().all(|&d| (-top_half..=top_half).contains(&d)),
                                        "{case}: top limb out of range"
                                    );
                                    for t in 1..r {
                                        assert!(
                                            res_host.at(col, q * r + t).iter().all(|&d| (-half..half).contains(&d)),
                                            "{case}: lower limb out of range"
                                        );
                                    }
                                    if r * base2k <= 120 {
                                        for i in 0..n {
                                            let d: i128 = (0..r)
                                                .map(|t| (res_host.at(col, q * r + r - 1 - t)[i] as i128) << (t * base2k))
                                                .sum();
                                            assert!(
                                                (-(1i128 << (k_digit - 1))..(1i128 << (k_digit - 1))).contains(&d),
                                                "{case}: digit {q} of coefficient {i} is not centered"
                                            );
                                        }
                                    }
                                }
                            }

                            // Recomposition: the digits sum to the input rounded at the gadget precision.
                            let size = gadget_k.div_ceil(base2k);
                            for col in 0..cols {
                                let mut want = module_ref.vec_znx_alloc(n, 1, size);
                                module_ref.vec_znx_normalize(
                                    1,
                                    &mut vec_znx_backend_mut::<BR, Rg>(&mut want),
                                    base2k,
                                    gadget_k,
                                    0,
                                    0,
                                    &vec_znx_backend_ref::<BR, Rg>(&a_ref),
                                    base2k,
                                    col,
                                    &mut scratch_normalize.arena(),
                                );
                                let mut sum = module_ref.vec_znx_alloc(n, 1, size);
                                let mut term = module_ref.vec_znx_alloc(n, 1, size);
                                for q in 0..dnum {
                                    let block = vec_znx_backend_ref::<BR, Rg>(&res_ref).window_limbs(q * r, 1, r);
                                    module_ref.vec_znx_normalize(
                                        1,
                                        &mut vec_znx_backend_mut::<BR, Rg>(&mut term),
                                        base2k,
                                        gadget_k,
                                        (r * base2k) as i64 - ((q + 1) * k_digit) as i64,
                                        0,
                                        &block,
                                        base2k,
                                        col,
                                        &mut scratch_normalize.arena(),
                                    );
                                    module_ref.vec_znx_add_assign(
                                        1,
                                        &mut vec_znx_backend_mut::<BR, Rg>(&mut sum),
                                        0,
                                        &vec_znx_backend_ref::<BR, Rg>(&term),
                                        0,
                                    );
                                }
                                let mut have = module_ref.vec_znx_alloc(n, 1, size);
                                module_ref.vec_znx_normalize(
                                    1,
                                    &mut vec_znx_backend_mut::<BR, Rg>(&mut have),
                                    base2k,
                                    gadget_k,
                                    0,
                                    0,
                                    &vec_znx_backend_ref::<BR, Rg>(&sum),
                                    base2k,
                                    0,
                                    &mut scratch_normalize.arena(),
                                );
                                assert_eq!(
                                    download_vec_znx::<BR, Rg>(&have),
                                    download_vec_znx::<BR, Rg>(&want),
                                    "{case}: recomposition"
                                );
                            }

                            // Windows, plain and strided, of both operands, decomposing column 1 of
                            // `a` into column 0 of `res`: everything else stays as it was.
                            if pattern == 0 {
                                for step in [1usize, 2] {
                                    let res_len = 2 + step * (dnum * r);
                                    let mut wide = module_ref.vec_znx_alloc(n, cols, res_len);
                                    module_ref.vec_znx_fill_uniform_source_all(base2k, res_len * base2k, &mut wide, &mut source);
                                    let before = download_vec_znx::<BR, Rg>(&wide);
                                    let mut wide_test = upload_vec_znx::<BT, Rg>(&before);
                                    let a_len = 1 + step * a_size;
                                    let mut a_wide = module_ref.vec_znx_alloc(n, cols, a_len);
                                    module_ref.vec_znx_fill_uniform_source_all(base2k, a_len * base2k, &mut a_wide, &mut source);
                                    let mut a_wide_host = download_vec_znx::<BR, Rg>(&a_wide);
                                    for col in 0..cols {
                                        for limb in 0..a_size {
                                            a_wide_host.at_mut(col, 1 + step * limb).copy_from_slice(a_host.at(col, limb));
                                        }
                                    }
                                    let a_wide_test = upload_vec_znx::<BT, Rg>(&a_wide_host);
                                    {
                                        let mut view =
                                            vec_znx_backend_mut::<BT, Rg>(&mut wide_test).window_limbs(1, step, dnum * r);
                                        let a_view = vec_znx_backend_ref::<BT, Rg>(&a_wide_test).window_limbs(1, step, a_size);
                                        module_test.vec_znx_gadget_decompose(
                                            1,
                                            &mut view,
                                            0,
                                            &a_view,
                                            1,
                                            base2k,
                                            k_digit,
                                            &mut scratch_test.arena(),
                                        );
                                    }
                                    let after = download_vec_znx::<BT, Rg>(&wide_test);
                                    for limb in 0..res_len {
                                        assert_eq!(
                                            after.at(1, limb),
                                            before.at(1, limb),
                                            "{case} step={step}: other column written"
                                        );
                                        let inside = limb >= 1 && (limb - 1).is_multiple_of(step) && (limb - 1) / step < dnum * r;
                                        if inside {
                                            assert_eq!(
                                                after.at(0, limb),
                                                res_host.at(1, (limb - 1) / step),
                                                "{case} step={step}: window result"
                                            );
                                        } else {
                                            assert_eq!(
                                                after.at(0, limb),
                                                before.at(0, limb),
                                                "{case} step={step}: limb outside the window written"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
