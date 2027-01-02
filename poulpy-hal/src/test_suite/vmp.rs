use super::{
    TestParams, download_mat_znx, download_vec_znx, upload_mat_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref,
};
use crate::layouts::DataView;
use crate::layouts::VecZnxBigToBackendRef;
use crate::layouts::VecZnxDftToBackendMut;
use crate::layouts::VecZnxDftToBackendRef;
use crate::layouts::VmpPMatToBackendMut;
use crate::layouts::VmpPMatToBackendRef;
use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        VecZnxBigAlloc, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftAddAssign, VecZnxDftAlloc, VecZnxDftApply,
        VecZnxDftZero, VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VmpApplyDft, VmpApplyDftTmpBytes, VmpApplyDftToDft, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes,
        VmpApplyDftToDftTmpBytes, VmpExtractSelectedRows, VmpPMatAlloc, VmpPMatPrepare, VmpPMatPrepareTmpBytes, VmpZero,
    },
    layouts::{DigestU64, MatZnx, MatZnxAtBackendMut, MatZnxOwned, MatZnxToBackendRef, Module, PrepareHint, Ring, VecZnxOwned},
    source::Source,
};

use crate::layouts::VecZnxDftOwned;
use crate::layouts::VmpPMatOwned;
use crate::test_suite::{TestBackend, vec_znx_dft::idft_into_alloc};

pub fn test_vmp_apply_dft<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VmpApplyDftTmpBytes
        + VmpApplyDft<BR, Rg>
        + VmpPMatAlloc<BR>
        + VecZnxDftAlloc<BR>
        + VmpPMatPrepare<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftTmpBytes
        + VmpApplyDft<BT, Rg>
        + VmpPMatAlloc<BT>
        + VecZnxDftAlloc<BT>
        + VmpPMatPrepare<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let max_size: usize = 4;
    let max_cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);

    let mut scratch_ref_setup: PoisonedArena<BR> = poisoned_arena(
        module_ref
            .vmp_pmat_prepare_tmp_bytes(max_size, max_cols, max_cols, max_size)
            .max(module_ref.vec_znx_big_normalize_tmp_bytes()),
    );
    let mut scratch_test_setup: PoisonedArena<BT> = poisoned_arena(
        module_test
            .vmp_pmat_prepare_tmp_bytes(max_size, max_cols, max_cols, max_size)
            .max(module_test.vec_znx_big_normalize_tmp_bytes()),
    );

    for cols_in in 1..max_cols + 1 {
        for cols_out in 1..max_cols + 1 {
            for size_in in 1..max_size + 1 {
                for size_out in 1..max_size + 1 {
                    let rows: usize = cols_in;

                    let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols_in, size_in);
                    module_ref.vec_znx_fill_uniform_source_all(base2k, size_in * base2k, &mut a_ref_backend, &mut source);
                    let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
                    let a_digest: u64 = a.digest_u64();
                    let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

                    let mut mat_ref_backend = module_ref.mat_znx_alloc(params.n, rows, cols_in, cols_out, size_out);
                    for row in 0..rows {
                        for col_in in 0..cols_in {
                            for col in 0..cols_out {
                                module_ref.vec_znx_fill_uniform_source(
                                    1,
                                    base2k,
                                    size_out * base2k,
                                    &mut MatZnxAtBackendMut::<BR, Rg>::at_backend_mut(&mut mat_ref_backend, row, col_in),
                                    col,
                                    &mut source,
                                );
                            }
                        }
                    }
                    let mat = download_mat_znx::<BR, Rg>(&mat_ref_backend);
                    let mat_digest: u64 = mat.digest_u64();
                    let mat_test_backend = upload_mat_znx::<BT, Rg>(&mat);

                    let mut pmat_ref: VmpPMatOwned<BR, Rg> =
                        module_ref.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size_out, PrepareHint::Reuse);
                    let mut pmat_test: VmpPMatOwned<BT, Rg> =
                        module_test.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size_out, PrepareHint::Reuse);

                    module_ref.vmp_pmat_prepare(
                        &mut pmat_ref.to_backend_mut(),
                        &<MatZnx<BR::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BR, Rg>>::to_backend_ref(&mat_ref_backend),
                        &mut scratch_ref_setup.arena(),
                    );
                    module_test.vmp_pmat_prepare(
                        &mut pmat_test.to_backend_mut(),
                        &<MatZnx<BT::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BT, Rg>>::to_backend_ref(&mat_test_backend),
                        &mut scratch_test_setup.arena(),
                    );

                    assert_eq!(mat.digest_u64(), mat_digest);

                    let mut res_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_out, size_out);
                    let mut res_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_out, size_out);

                    let mut scratch_ref_apply: PoisonedArena<BR> =
                        poisoned_arena(module_ref.vmp_apply_dft_tmp_bytes(size_out, size_in, rows, cols_in, cols_out, size_out));
                    let mut scratch_test_apply: PoisonedArena<BT> =
                        poisoned_arena(module_test.vmp_apply_dft_tmp_bytes(size_out, size_in, rows, cols_in, cols_out, size_out));

                    module_ref.vmp_apply_dft(
                        &mut res_dft_ref,
                        &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
                        &pmat_ref.to_backend_ref(),
                        &mut scratch_ref_apply.arena(),
                    );
                    module_test.vmp_apply_dft(
                        &mut res_dft_test,
                        &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
                        &pmat_test.to_backend_ref(),
                        &mut scratch_test_apply.arena(),
                    );

                    assert_eq!(a.digest_u64(), a_digest);

                    let res_big_ref = idft_into_alloc(module_ref, &res_dft_ref);
                    let res_big_test = idft_into_alloc(module_test, &res_dft_test);

                    let res_host_template = VecZnxOwned::<i64, Rg>::alloc(params.n, cols_out, size_out);
                    let mut res_small_ref_backend = upload_vec_znx::<BR, Rg>(&res_host_template);
                    let mut res_small_test_backend = upload_vec_znx::<BT, Rg>(&res_host_template);

                    for j in 0..cols_out {
                        module_ref.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_small_ref_backend),
                            base2k,
                            size_out * base2k,
                            0,
                            j,
                            &res_big_ref.to_backend_ref(),
                            base2k,
                            j,
                            &mut [],
                            &mut scratch_ref_setup.arena(),
                        );
                        module_test.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_small_test_backend),
                            base2k,
                            size_out * base2k,
                            0,
                            j,
                            &res_big_test.to_backend_ref(),
                            base2k,
                            j,
                            &mut [],
                            &mut scratch_test_setup.arena(),
                        );
                    }

                    let res_small_ref = download_vec_znx::<BR, Rg>(&res_small_ref_backend);
                    let res_small_test = download_vec_znx::<BT, Rg>(&res_small_test_backend);
                    assert_eq!(res_small_ref, res_small_test);
                }
            }
        }
    }
}

pub fn test_vmp_apply_dft_to_dft<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BR, Rg>
        + VmpPMatAlloc<BR>
        + VecZnxDftAlloc<BR>
        + VmpPMatPrepare<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxDftApply<BR, Rg>
        + VecZnxDftZero<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BT, Rg>
        + VmpPMatAlloc<BT>
        + VecZnxDftAlloc<BT>
        + VmpPMatPrepare<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxDftApply<BT, Rg>
        + VecZnxDftZero<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let max_size: usize = 4;
    let max_cols: usize = 2;

    let mut source: Source = module_ref.source([0u8; 32]);

    let mut scratch_ref_setup: PoisonedArena<BR> = poisoned_arena(
        module_ref
            .vmp_pmat_prepare_tmp_bytes(max_size, max_cols, max_cols, max_size)
            .max(module_ref.vec_znx_big_normalize_tmp_bytes()),
    );
    let mut scratch_test_setup: PoisonedArena<BT> = poisoned_arena(
        module_test
            .vmp_pmat_prepare_tmp_bytes(max_size, max_cols, max_cols, max_size)
            .max(module_test.vec_znx_big_normalize_tmp_bytes()),
    );

    for cols_in in 1..max_cols + 1 {
        for cols_out in 1..max_cols + 1 {
            for size_in in 1..max_size + 1 {
                for size_out in 1..max_size + 1 {
                    let rows: usize = size_in;

                    let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols_in, size_in);
                    module_ref.vec_znx_fill_uniform_source_all(base2k, size_in * base2k, &mut a_ref_backend, &mut source);
                    let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
                    let a_digest: u64 = a.digest_u64();
                    let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

                    let mut a_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_in, size_in);
                    let mut a_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_in, size_in);

                    for j in 0..cols_in {
                        module_ref.vec_znx_dft_apply(
                            1,
                            1,
                            0,
                            &mut a_dft_ref.to_backend_mut(),
                            j,
                            &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
                            j,
                        );
                        module_test.vec_znx_dft_apply(
                            1,
                            1,
                            0,
                            &mut a_dft_test.to_backend_mut(),
                            j,
                            &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
                            j,
                        );
                    }
                    // Narrowed DFT views are an optional layout capability. The
                    // VMP operation itself is tested for every backend below.
                    if BR::DFT_LIMBS_CONTIGUOUS
                        && BT::DFT_LIMBS_CONTIGUOUS
                        && cols_in == 1
                        && cols_out == 1
                        && size_in == max_size
                        && size_out == max_size
                    {
                        let prefix_size = size_in - 1;
                        let mut a_dft_ref = a_dft_ref.to_backend_mut();
                        let mut prefix_ref = a_dft_ref.with_limb_range_mut(0, prefix_size);
                        module_ref.vec_znx_dft_zero(1, &mut prefix_ref, 0);

                        let mut a_dft_test = a_dft_test.to_backend_mut();
                        let mut prefix_test = a_dft_test.with_limb_range_mut(0, prefix_size);
                        module_test.vec_znx_dft_zero(1, &mut prefix_test, 0);
                    }

                    assert_eq!(a.digest_u64(), a_digest);

                    let mut mat_ref_backend = module_ref.mat_znx_alloc(params.n, rows, cols_in, cols_out, size_out);
                    for row in 0..rows {
                        for col_in in 0..cols_in {
                            for col in 0..cols_out {
                                module_ref.vec_znx_fill_uniform_source(
                                    1,
                                    base2k,
                                    size_out * base2k,
                                    &mut MatZnxAtBackendMut::<BR, Rg>::at_backend_mut(&mut mat_ref_backend, row, col_in),
                                    col,
                                    &mut source,
                                );
                            }
                        }
                    }
                    let mat = download_mat_znx::<BR, Rg>(&mat_ref_backend);
                    let mat_digest: u64 = mat.digest_u64();
                    let mat_test_backend = upload_mat_znx::<BT, Rg>(&mat);

                    let mut pmat_ref: VmpPMatOwned<BR, Rg> =
                        module_ref.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size_out, PrepareHint::Reuse);
                    let mut pmat_test: VmpPMatOwned<BT, Rg> =
                        module_test.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size_out, PrepareHint::Reuse);

                    module_ref.vmp_pmat_prepare(
                        &mut pmat_ref.to_backend_mut(),
                        &<MatZnx<BR::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BR, Rg>>::to_backend_ref(&mat_ref_backend),
                        &mut scratch_ref_setup.arena(),
                    );
                    module_test.vmp_pmat_prepare(
                        &mut pmat_test.to_backend_mut(),
                        &<MatZnx<BT::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BT, Rg>>::to_backend_ref(&mat_test_backend),
                        &mut scratch_test_setup.arena(),
                    );

                    assert_eq!(mat.digest_u64(), mat_digest);

                    let mut res_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_out, size_out);
                    let mut res_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_out, size_out);

                    let mut scratch_ref_apply: PoisonedArena<BR> = poisoned_arena(
                        module_ref.vmp_apply_dft_to_dft_tmp_bytes(size_out, size_in, rows, cols_in, cols_out, size_out),
                    );
                    let mut scratch_test_apply: PoisonedArena<BT> = poisoned_arena(
                        module_test.vmp_apply_dft_to_dft_tmp_bytes(size_out, size_in, rows, cols_in, cols_out, size_out),
                    );

                    module_ref.vmp_apply_dft_to_dft(
                        &mut res_dft_ref.to_backend_mut(),
                        &a_dft_ref.to_backend_ref(),
                        &pmat_ref.to_backend_ref(),
                        0,
                        &mut scratch_ref_apply.arena(),
                    );
                    module_test.vmp_apply_dft_to_dft(
                        &mut res_dft_test.to_backend_mut(),
                        &a_dft_test.to_backend_ref(),
                        &pmat_test.to_backend_ref(),
                        0,
                        &mut scratch_test_apply.arena(),
                    );

                    let res_big_ref = idft_into_alloc(module_ref, &res_dft_ref);
                    let res_big_test = idft_into_alloc(module_test, &res_dft_test);

                    let res_host_template = VecZnxOwned::<i64, Rg>::alloc(params.n, cols_out, size_out);
                    let mut res_small_ref_backend = upload_vec_znx::<BR, Rg>(&res_host_template);
                    let mut res_small_test_backend = upload_vec_znx::<BT, Rg>(&res_host_template);

                    for j in 0..cols_out {
                        module_ref.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_small_ref_backend),
                            base2k,
                            size_out * base2k,
                            0,
                            j,
                            &res_big_ref.to_backend_ref(),
                            base2k,
                            j,
                            &mut [],
                            &mut scratch_ref_setup.arena(),
                        );
                        module_test.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_small_test_backend),
                            base2k,
                            size_out * base2k,
                            0,
                            j,
                            &res_big_test.to_backend_ref(),
                            base2k,
                            j,
                            &mut [],
                            &mut scratch_test_setup.arena(),
                        );
                    }

                    let res_small_ref = download_vec_znx::<BR, Rg>(&res_small_ref_backend);
                    let res_small_test = download_vec_znx::<BT, Rg>(&res_small_test_backend);
                    assert_eq!(res_small_ref, res_small_test);
                }
            }
        }
    }
}

/// Extracting rows `first + i * step` of a prepared matrix must be bit-identical
/// to preparing a matrix built from exactly those rows and limbs.
pub fn test_vmp_extract_selected_rows<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VmpPMatAlloc<BR> + VmpPMatPrepare<BR, Rg> + VmpPMatPrepareTmpBytes + VmpExtractSelectedRows<BR, Rg>,
    Module<BT>: VmpPMatAlloc<BT> + VmpPMatPrepare<BT, Rg> + VmpPMatPrepareTmpBytes + VmpExtractSelectedRows<BT, Rg>,
{
    check_extract_selected_rows(params, module_ref);
    check_extract_selected_rows(params, module_test);
}

fn check_extract_selected_rows<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VmpPMatAlloc<BE> + VmpPMatPrepare<BE, Rg> + VmpPMatPrepareTmpBytes + VmpExtractSelectedRows<BE, Rg>,
{
    let n: usize = params.n;
    let mut source: Source = module.source([0u8; 32]);
    let (max_cols, size, rows) = (2usize, 4usize, 6usize);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vmp_pmat_prepare_tmp_bytes(rows, max_cols, max_cols, size));

    for cols_in in 1..max_cols + 1 {
        for cols_out in 1..max_cols + 1 {
            let mut mat = module.mat_znx_alloc(params.n, rows, cols_in, cols_out, size);
            for row in 0..rows {
                for col_in in 0..cols_in {
                    for col in 0..cols_out {
                        module.vec_znx_fill_uniform_source(
                            1,
                            params.base2k,
                            size * params.base2k,
                            &mut MatZnxAtBackendMut::<BE, Rg>::at_backend_mut(&mut mat, row, col_in),
                            col,
                            &mut source,
                        );
                    }
                }
            }
            let mat = download_mat_znx::<BE, Rg>(&mat);
            let mut pmat: VmpPMatOwned<BE, Rg> =
                module.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size, PrepareHint::Reuse);
            module.vmp_pmat_prepare(
                &mut pmat.to_backend_mut(),
                &<MatZnx<BE::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&upload_mat_znx::<BE, Rg>(&mat)),
                &mut scratch.arena(),
            );

            for step in 1..4usize {
                for res_rows in 0..rows / step + 1 {
                    for res_size in 1..size + 1 {
                        let first: usize = step - 1;
                        if res_rows > 0 && first + (res_rows - 1) * step >= rows {
                            continue;
                        }
                        // Oracle: the same rows and limb prefix, prepared densely.
                        let (a_ncols, res_ncols) = (cols_out * size, cols_out * res_size);
                        let mut sel = MatZnxOwned::<i64, Rg>::alloc(params.n, res_rows, cols_in, cols_out, res_size);
                        for i in 0..res_rows {
                            for c in 0..cols_in {
                                let src_row: usize = (first + i * step) * cols_in + c;
                                let dst_row: usize = i * cols_in + c;
                                for col in 0..res_ncols {
                                    let src: usize = n * (src_row * a_ncols + col);
                                    let dst: usize = n * (dst_row * res_ncols + col);
                                    sel.raw_mut()[dst..dst + n].copy_from_slice(&mat.raw()[src..src + n]);
                                }
                            }
                        }
                        let mut expected: VmpPMatOwned<BE, Rg> =
                            module.vmp_pmat_alloc(params.n, res_rows, cols_in, cols_out, res_size, PrepareHint::Reuse);
                        module.vmp_pmat_prepare(
                            &mut expected.to_backend_mut(),
                            &<MatZnx<BE::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&upload_mat_znx::<
                                BE,
                                Rg,
                            >(
                                &sel
                            )),
                            &mut scratch.arena(),
                        );

                        let mut got: VmpPMatOwned<BE, Rg> =
                            module.vmp_pmat_alloc(params.n, res_rows, cols_in, cols_out, res_size, PrepareHint::Reuse);
                        module.vmp_extract_selected_rows(&mut got.to_backend_mut(), &pmat.to_backend_ref(), first, step);
                        // Compared through the backend's host download rather
                        // than `digest_u64`, which needs host-resident buffers.
                        assert!(
                            BE::to_host_bytes(DataView::data(&got)) == BE::to_host_bytes(DataView::data(&expected)),
                            "cols_in={cols_in} cols_out={cols_out} step={step} rows={res_rows} size={res_size}"
                        );
                    }
                }
            }
        }
    }

    let parent: VmpPMatOwned<BE, Rg> = module.vmp_pmat_alloc(params.n, rows, max_cols, max_cols, size, PrepareHint::Reuse);
    check_extract_rejects_bad_selections(module, &parent);
}

/// A selection that would index out of range is rejected in release by
/// `assert_extractable` at the top of every kernel, so a backend may index
/// without bounds checks past that point.
///
/// Without it, a bounds-checked backend would still trip a slice panic on the
/// out-of-range cases but a zero step would return quietly, and a backend
/// indexing raw pointers would have neither guard.
fn check_extract_rejects_bad_selections<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    a: &VmpPMatOwned<BE, Rg>,
) where
    Module<BE>: VmpPMatAlloc<BE> + VmpExtractSelectedRows<BE, Rg>,
{
    let n = a.n();
    let (rows, cols_in, cols_out, size) = (a.rows(), a.cols_in(), a.cols_out(), a.size());
    // (res rows, res size, first row, step, what is wrong)
    let cases: [(usize, usize, usize, usize, &str); 4] = [
        (rows, size, 1, 1, "last row past a.rows()"),
        (rows, size, 0, 2, "step walks past a.rows()"),
        (1, size + 1, 0, 1, "truncation widens"),
        (1, size, 0, 0, "zero step"),
    ];
    for (res_rows, res_size, first, step, what) in cases {
        let mut res: VmpPMatOwned<BE, Rg> = module.vmp_pmat_alloc(n, res_rows, cols_in, cols_out, res_size, PrepareHint::Reuse);
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.vmp_extract_selected_rows(&mut res.to_backend_mut(), &a.to_backend_ref(), first, step);
        }));
        std::panic::set_hook(hook);
        assert!(caught.is_err(), "{what} was accepted");
    }

    // A destination naming the other representation must be rejected before any
    // byte moves, even though every dimension matches.
    let mut res: VmpPMatOwned<BE, Rg> = module.vmp_pmat_alloc(n, rows, cols_in, cols_out, size, PrepareHint::OneShot);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vmp_extract_selected_rows(&mut res.to_backend_mut(), &a.to_backend_ref(), 0, 1);
    }));
    std::panic::set_hook(hook);
    assert!(caught.is_err(), "mismatched PrepareHint was accepted");
}

/// `vmp_apply_dft_to_dft` and `vmp_apply_dft_to_dft_add` agree across
/// backends, including with `res` narrower or wider than the prepared matrix
/// and with `limb_offset > 0`.
///
/// Output limb `c` reads matrix limb `c + limb_offset`, so the consumed window
/// must be `limb_offset..res.size() + limb_offset` regardless of `res.size()`.
/// The gadget product relies on this when it narrows the accumulating digits
/// (`gglwe_product_digit_output_size` in `poulpy-core`); a backend that clamps
/// the window at `res.size()` loses the top `limb_offset` limbs of every
/// narrowed pass, which only a comparison against another family can see.
pub fn test_vmp_apply_dft_to_dft_add<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BR, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BR, Rg>
        + VmpPMatAlloc<BR>
        + VecZnxDftAlloc<BR>
        + VecZnxDftAddAssign<BR, Rg>
        + VecZnxDftZero<BR, Rg>
        + VmpPMatPrepare<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxDftApply<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BT, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BT, Rg>
        + VmpPMatAlloc<BT>
        + VecZnxDftAlloc<BT>
        + VecZnxDftAddAssign<BT, Rg>
        + VecZnxDftZero<BT, Rg>
        + VmpPMatPrepare<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxDftApply<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    assert_eq!(module_ref.n(), module_test.n());

    let max_size: usize = 4;
    let max_cols: usize = 2;
    let mut source: Source = module_ref.source([0u8; 32]);

    for cols_in in 1..max_cols + 1 {
        for cols_out in 1..max_cols + 1 {
            for size_in in 1..max_size + 1 {
                for size_out in 1..max_size + 1 {
                    for mat_size in 1..max_size + 1 {
                        for limb_offset in 0..3 {
                            let shape = VmpAddShape {
                                cols_in,
                                cols_out,
                                size_in,
                                size_out,
                                mat_size,
                                limb_offset,
                            };
                            vmp_apply_dft_to_dft_add_case(params, module_ref, module_test, &shape, &mut source);
                        }
                    }
                }
            }
        }
    }
}

/// A shape of [`test_vmp_apply_dft_to_dft_add`]: `rows = size_in`.
#[derive(Clone, Copy, Debug)]
pub struct VmpAddShape {
    pub cols_in: usize,
    pub cols_out: usize,
    pub size_in: usize,
    pub size_out: usize,
    pub mat_size: usize,
    pub limb_offset: usize,
}

/// One configuration of [`test_vmp_apply_dft_to_dft_add`], for checks that
/// need a large degree but not the shape sweep.
pub fn test_vmp_apply_dft_to_dft_add_shape<
    BR: crate::test_suite::TestBackend<Rg>,
    BT: crate::test_suite::TestBackend<Rg>,
    Rg: Ring,
>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    shape: &VmpAddShape,
) where
    Module<BR>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BR, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BR, Rg>
        + VmpPMatAlloc<BR>
        + VecZnxDftAlloc<BR>
        + VecZnxDftAddAssign<BR, Rg>
        + VecZnxDftZero<BR, Rg>
        + VmpPMatPrepare<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxDftApply<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BT, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BT, Rg>
        + VmpPMatAlloc<BT>
        + VecZnxDftAlloc<BT>
        + VecZnxDftAddAssign<BT, Rg>
        + VecZnxDftZero<BT, Rg>
        + VmpPMatPrepare<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxDftApply<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    assert_eq!(module_ref.n(), module_test.n());
    let mut source = module_ref.source([0u8; 32]);
    vmp_apply_dft_to_dft_add_case(params, module_ref, module_test, shape, &mut source);
}

fn vmp_apply_dft_to_dft_add_case<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    shape: &VmpAddShape,
    source: &mut Source,
) where
    Module<BR>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BR, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BR, Rg>
        + VmpPMatAlloc<BR>
        + VecZnxDftAlloc<BR>
        + VecZnxDftAddAssign<BR, Rg>
        + VecZnxDftZero<BR, Rg>
        + VmpPMatPrepare<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxDftApply<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BT, Rg>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BT, Rg>
        + VmpPMatAlloc<BT>
        + VecZnxDftAlloc<BT>
        + VecZnxDftAddAssign<BT, Rg>
        + VecZnxDftZero<BT, Rg>
        + VmpPMatPrepare<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxDftApply<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    let VmpAddShape {
        cols_in,
        cols_out,
        size_in,
        size_out,
        mat_size,
        limb_offset,
    } = *shape;
    let rows: usize = size_in;
    let mut scratch_ref_apply: PoisonedArena<BR> =
        poisoned_arena(module_ref.vmp_apply_dft_to_dft_tmp_bytes(size_out, size_in, size_in, cols_in, cols_out, mat_size));
    let mut scratch_test_apply: PoisonedArena<BT> =
        poisoned_arena(module_test.vmp_apply_dft_to_dft_tmp_bytes(size_out, size_in, size_in, cols_in, cols_out, mat_size));
    let mut scratch_ref_add: PoisonedArena<BR> =
        poisoned_arena(module_ref.vmp_apply_dft_to_dft_add_tmp_bytes(size_out, size_in, size_in, cols_in, cols_out, mat_size));
    let mut scratch_test_add: PoisonedArena<BT> =
        poisoned_arena(module_test.vmp_apply_dft_to_dft_add_tmp_bytes(size_out, size_in, size_in, cols_in, cols_out, mat_size));
    let mut scratch_ref_setup: PoisonedArena<BR> = poisoned_arena(
        module_ref
            .vmp_pmat_prepare_tmp_bytes(size_in, cols_in, cols_out, mat_size)
            .max(module_ref.vec_znx_big_normalize_tmp_bytes()),
    );
    let mut scratch_test_setup: PoisonedArena<BT> = poisoned_arena(
        module_test
            .vmp_pmat_prepare_tmp_bytes(size_in, cols_in, cols_out, mat_size)
            .max(module_test.vec_znx_big_normalize_tmp_bytes()),
    );

    let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols_in, size_in);
    module_ref.vec_znx_fill_uniform_source_all(base2k, size_in * base2k, &mut a_ref_backend, source);
    let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
    let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

    let mut res_init_ref_backend = module_ref.vec_znx_alloc(params.n, cols_out, size_out);
    module_ref.vec_znx_fill_uniform_source_all(base2k, size_out * base2k, &mut res_init_ref_backend, source);
    let res_init = download_vec_znx::<BR, Rg>(&res_init_ref_backend);
    let res_init_test_backend = upload_vec_znx::<BT, Rg>(&res_init);

    let mut mat_ref_backend = module_ref.mat_znx_alloc(params.n, rows, cols_in, cols_out, mat_size);
    for row in 0..rows {
        for col_in in 0..cols_in {
            for col in 0..cols_out {
                module_ref.vec_znx_fill_uniform_source(
                    1,
                    base2k,
                    mat_size * base2k,
                    &mut MatZnxAtBackendMut::<BR, Rg>::at_backend_mut(&mut mat_ref_backend, row, col_in),
                    col,
                    source,
                );
            }
        }
    }
    let mat = download_mat_znx::<BR, Rg>(&mat_ref_backend);
    let mat_test_backend = upload_mat_znx::<BT, Rg>(&mat);

    let mut a_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_in, size_in);
    let mut a_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_in, size_in);
    for j in 0..cols_in {
        module_ref.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut a_dft_ref.to_backend_mut(),
            j,
            &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
            j,
        );
        module_test.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut a_dft_test.to_backend_mut(),
            j,
            &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
            j,
        );
    }

    let mut res_init_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_out, size_out);
    let mut res_init_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_out, size_out);
    for j in 0..cols_out {
        module_ref.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut res_init_dft_ref.to_backend_mut(),
            j,
            &vec_znx_backend_ref::<BR, Rg>(&res_init_ref_backend),
            j,
        );
        module_test.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut res_init_dft_test.to_backend_mut(),
            j,
            &vec_znx_backend_ref::<BT, Rg>(&res_init_test_backend),
            j,
        );
    }

    let mut pmat_ref: VmpPMatOwned<BR, Rg> =
        module_ref.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, mat_size, PrepareHint::Reuse);
    let mut pmat_test: VmpPMatOwned<BT, Rg> =
        module_test.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, mat_size, PrepareHint::Reuse);
    module_ref.vmp_pmat_prepare(
        &mut pmat_ref.to_backend_mut(),
        &<MatZnx<BR::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BR, Rg>>::to_backend_ref(&mat_ref_backend),
        &mut scratch_ref_setup.arena(),
    );
    module_test.vmp_pmat_prepare(
        &mut pmat_test.to_backend_mut(),
        &<MatZnx<BT::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BT, Rg>>::to_backend_ref(&mat_test_backend),
        &mut scratch_test_setup.arena(),
    );

    let mut res_apply_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols_out, size_out);
    let mut res_apply_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols_out, size_out);
    module_ref.vmp_apply_dft_to_dft(
        &mut res_apply_ref.to_backend_mut(),
        &a_dft_ref.to_backend_ref(),
        &pmat_ref.to_backend_ref(),
        limb_offset,
        &mut scratch_ref_apply.arena(),
    );
    module_test.vmp_apply_dft_to_dft(
        &mut res_apply_test.to_backend_mut(),
        &a_dft_test.to_backend_ref(),
        &pmat_test.to_backend_ref(),
        limb_offset,
        &mut scratch_test_apply.arena(),
    );
    for j in 0..cols_out {
        module_ref.vec_znx_dft_add_assign(
            1,
            &mut res_apply_ref.to_backend_mut(),
            j,
            &res_init_dft_ref.to_backend_ref(),
            j,
        );
        module_test.vec_znx_dft_add_assign(
            1,
            &mut res_apply_test.to_backend_mut(),
            j,
            &res_init_dft_test.to_backend_ref(),
            j,
        );
    }

    let mut res_acc_ref = res_init_dft_ref;
    let mut res_acc_test = res_init_dft_test;
    module_ref.vmp_apply_dft_to_dft_add(
        &mut res_acc_ref.to_backend_mut(),
        &a_dft_ref.to_backend_ref(),
        &pmat_ref.to_backend_ref(),
        limb_offset,
        &mut scratch_ref_add.arena(),
    );
    module_test.vmp_apply_dft_to_dft_add(
        &mut res_acc_test.to_backend_mut(),
        &a_dft_test.to_backend_ref(),
        &pmat_test.to_backend_ref(),
        limb_offset,
        &mut scratch_test_add.arena(),
    );

    let res_apply_big_ref = idft_into_alloc(module_ref, &res_apply_ref);
    let res_apply_big_test = idft_into_alloc(module_test, &res_apply_test);
    let res_acc_big_ref = idft_into_alloc(module_ref, &res_acc_ref);
    let res_acc_big_test = idft_into_alloc(module_test, &res_acc_test);

    let res_host_template = VecZnxOwned::<i64, Rg>::alloc(params.n, cols_out, size_out);
    let mut res_apply_small_ref = upload_vec_znx::<BR, Rg>(&res_host_template);
    let mut res_apply_small_test = upload_vec_znx::<BT, Rg>(&res_host_template);
    let mut res_acc_small_ref = upload_vec_znx::<BR, Rg>(&res_host_template);
    let mut res_acc_small_test = upload_vec_znx::<BT, Rg>(&res_host_template);

    for j in 0..cols_out {
        module_ref.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_apply_small_ref),
            base2k,
            size_out * base2k,
            0,
            j,
            &res_apply_big_ref.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_ref_setup.arena(),
        );
        module_test.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_apply_small_test),
            base2k,
            size_out * base2k,
            0,
            j,
            &res_apply_big_test.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_test_setup.arena(),
        );
        module_ref.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_acc_small_ref),
            base2k,
            size_out * base2k,
            0,
            j,
            &res_acc_big_ref.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_ref_setup.arena(),
        );
        module_test.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_acc_small_test),
            base2k,
            size_out * base2k,
            0,
            j,
            &res_acc_big_test.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_test_setup.arena(),
        );
    }

    let res_apply_small_ref_v = download_vec_znx::<BR, Rg>(&res_apply_small_ref);
    let res_apply_small_test_v = download_vec_znx::<BT, Rg>(&res_apply_small_test);
    let res_acc_small_ref_v = download_vec_znx::<BR, Rg>(&res_acc_small_ref);
    let res_acc_small_test_v = download_vec_znx::<BT, Rg>(&res_acc_small_test);

    assert_eq!(res_apply_small_ref_v, res_acc_small_ref_v);
    assert_eq!(res_apply_small_test_v, res_acc_small_test_v);
    assert_eq!(
        res_apply_small_ref_v, res_apply_small_test_v,
        "cols_in={cols_in} cols_out={cols_out} size_in={size_in} size_out={size_out} mat_size={mat_size} limb_offset={limb_offset}"
    );
}

/// Pins `vmp_zero`: after it, a vector-matrix product through the prepared
/// matrix is zero, whatever the matrix held before.
pub fn test_vmp_zero<BR: crate::test_suite::TestBackend<Rg>, BT: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VmpApplyDftTmpBytes
        + VmpApplyDft<BR, Rg>
        + VmpPMatAlloc<BR>
        + VmpPMatPrepare<BR, Rg>
        + VmpZero<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxBigAlloc<BR>
        + VecZnxIdftApply<BR, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BR, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VmpApplyDftTmpBytes
        + VmpApplyDft<BT, Rg>
        + VmpPMatAlloc<BT>
        + VmpPMatPrepare<BT, Rg>
        + VmpZero<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxBigAlloc<BT>
        + VecZnxIdftApply<BT, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BT, Rg>
        + VmpPMatPrepareTmpBytes
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k: usize = params.base2k;
    assert_eq!(module_ref.n(), module_test.n());

    let cols: usize = 2;
    let size: usize = 3;
    let rows: usize = cols;
    let mut source: Source = module_ref.source([0u8; 32]);

    let mut scratch_ref_apply: PoisonedArena<BR> =
        poisoned_arena(module_ref.vmp_apply_dft_tmp_bytes(size, size, rows, cols, cols, size));
    let mut scratch_test_apply: PoisonedArena<BT> =
        poisoned_arena(module_test.vmp_apply_dft_tmp_bytes(size, size, rows, cols, cols, size));
    let mut scratch_ref_setup: PoisonedArena<BR> = poisoned_arena(
        module_ref
            .vmp_pmat_prepare_tmp_bytes(rows, cols, cols, size)
            .max(module_ref.vec_znx_big_normalize_tmp_bytes()),
    );
    let mut scratch_test_setup: PoisonedArena<BT> = poisoned_arena(
        module_test
            .vmp_pmat_prepare_tmp_bytes(rows, cols, cols, size)
            .max(module_test.vec_znx_big_normalize_tmp_bytes()),
    );

    let mut a_ref_backend = module_ref.vec_znx_alloc(params.n, cols, size);
    module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_ref_backend, &mut source);
    let a = download_vec_znx::<BR, Rg>(&a_ref_backend);
    let a_test_backend = upload_vec_znx::<BT, Rg>(&a);

    let mut mat_ref_backend = module_ref.mat_znx_alloc(params.n, rows, cols, cols, size);
    for row in 0..rows {
        for col_in in 0..cols {
            for col in 0..cols {
                module_ref.vec_znx_fill_uniform_source(
                    1,
                    base2k,
                    size * base2k,
                    &mut MatZnxAtBackendMut::<BR, Rg>::at_backend_mut(&mut mat_ref_backend, row, col_in),
                    col,
                    &mut source,
                );
            }
        }
    }
    let mat = download_mat_znx::<BR, Rg>(&mat_ref_backend);
    let mat_test_backend = upload_mat_znx::<BT, Rg>(&mat);

    let mut pmat_ref: VmpPMatOwned<BR, Rg> = module_ref.vmp_pmat_alloc(params.n, rows, cols, cols, size, PrepareHint::Reuse);
    let mut pmat_test: VmpPMatOwned<BT, Rg> = module_test.vmp_pmat_alloc(params.n, rows, cols, cols, size, PrepareHint::Reuse);

    module_ref.vmp_pmat_prepare(
        &mut pmat_ref.to_backend_mut(),
        &<MatZnx<BR::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BR, Rg>>::to_backend_ref(&mat_ref_backend),
        &mut scratch_ref_setup.arena(),
    );
    module_test.vmp_pmat_prepare(
        &mut pmat_test.to_backend_mut(),
        &<MatZnx<BT::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BT, Rg>>::to_backend_ref(&mat_test_backend),
        &mut scratch_test_setup.arena(),
    );

    module_ref.vmp_zero(&mut pmat_ref.to_backend_mut());
    module_test.vmp_zero(&mut pmat_test.to_backend_mut());

    let mut res_dft_ref: VecZnxDftOwned<BR, Rg> = module_ref.vec_znx_dft_alloc(params.n, cols, size);
    let mut res_dft_test: VecZnxDftOwned<BT, Rg> = module_test.vec_znx_dft_alloc(params.n, cols, size);

    module_ref.vmp_apply_dft(
        &mut res_dft_ref,
        &vec_znx_backend_ref::<BR, Rg>(&a_ref_backend),
        &pmat_ref.to_backend_ref(),
        &mut scratch_ref_apply.arena(),
    );
    module_test.vmp_apply_dft(
        &mut res_dft_test,
        &vec_znx_backend_ref::<BT, Rg>(&a_test_backend),
        &pmat_test.to_backend_ref(),
        &mut scratch_test_apply.arena(),
    );

    let res_big_ref = idft_into_alloc(module_ref, &res_dft_ref);
    let res_big_test = idft_into_alloc(module_test, &res_dft_test);

    let template = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, size);
    let mut res_ref_backend = upload_vec_znx::<BR, Rg>(&template);
    let mut res_test_backend = upload_vec_znx::<BT, Rg>(&template);

    for j in 0..cols {
        module_ref.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BR, Rg>(&mut res_ref_backend),
            base2k,
            size * base2k,
            0,
            j,
            &res_big_ref.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_ref_setup.arena(),
        );
        module_test.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BT, Rg>(&mut res_test_backend),
            base2k,
            size * base2k,
            0,
            j,
            &res_big_test.to_backend_ref(),
            base2k,
            j,
            &mut [],
            &mut scratch_test_setup.arena(),
        );
    }

    let want = VecZnxOwned::<i64, Rg>::alloc(params.n, cols, size);
    assert_eq!(download_vec_znx::<BR, Rg>(&res_ref_backend), want);
    assert_eq!(download_vec_znx::<BT, Rg>(&res_test_backend), want);
}

/// `vmp_apply_dft_to_dft` and `vmp_apply_dft_to_dft_add` panic when `a` or
/// `res` has a column count other than the matrix's, leaving `res` unchanged.
pub fn test_vmp_apply_dft_to_dft_rejects_column_mismatch<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VmpPMatAlloc<BE>
        + VmpPMatPrepare<BE, Rg>
        + VmpPMatPrepareTmpBytes
        + crate::api::MatZnxAlloc<BE>
        + crate::api::VecZnxAlloc<BE>
        + VecZnxFillUniformSource<BE, Rg>
        + VecZnxFillUniformSourceAll<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDftAddTmpBytes,
{
    let (rows, cols, size) = (2usize, 2usize, 2usize);
    let base2k = params.base2k;
    let mut source = module.source([8u8; 32]);
    let mut mat = module.mat_znx_alloc(params.n, rows, cols, cols, size);
    for row in 0..rows {
        for col_in in 0..cols {
            for col in 0..cols {
                module.vec_znx_fill_uniform_source(
                    1,
                    base2k,
                    size * base2k,
                    &mut MatZnxAtBackendMut::<BE, Rg>::at_backend_mut(&mut mat, row, col_in),
                    col,
                    &mut source,
                );
            }
        }
    }
    let mut pmat: VmpPMatOwned<BE, Rg> = module.vmp_pmat_alloc(params.n, rows, cols, cols, size, PrepareHint::Reuse);
    module.vmp_pmat_prepare(
        &mut pmat.to_backend_mut(),
        &<MatZnx<BE::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&mat),
        &mut poisoned_arena::<BE>(module.vmp_pmat_prepare_tmp_bytes(rows, cols, cols, size)).arena(),
    );
    let mut random_dft = |dft_cols: usize| {
        let mut input = module.vec_znx_alloc(params.n, dft_cols, size);
        module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut input, &mut source);
        let mut dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(params.n, dft_cols, size);
        for col in 0..dft_cols {
            module.vec_znx_dft_apply(
                1,
                1,
                0,
                &mut dft.to_backend_mut(),
                col,
                &vec_znx_backend_ref::<BE, Rg>(&input),
                col,
            );
        }
        dft
    };
    let mut scratch_apply: PoisonedArena<BE> =
        poisoned_arena(module.vmp_apply_dft_to_dft_tmp_bytes(size, size, rows, cols, cols, size));
    let mut scratch_add: PoisonedArena<BE> =
        poisoned_arena(module.vmp_apply_dft_to_dft_add_tmp_bytes(size, size, rows, cols, cols, size));

    macro_rules! rejects {
        ($op:literal, $condition:expr, $res:ident, $call:expr) => {{
            let before = BE::to_host_bytes(DataView::data(&$res));
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $call)).is_err();
            assert!(panicked, "{} accepted {} instead of panicking", $op, $condition);
            assert!(
                before == BE::to_host_bytes(DataView::data(&$res)),
                "{} wrote res before rejecting {}",
                $op,
                $condition
            );
        }};
    }

    for (a_cols, res_cols) in [(cols - 1, cols), (cols, cols - 1)] {
        let a = random_dft(a_cols);
        let mut res = random_dft(res_cols);
        let condition = format!("a.cols() = {a_cols}, res.cols() = {res_cols} against a {cols}-column matrix");
        rejects!(
            "vmp_apply_dft_to_dft",
            condition,
            res,
            module.vmp_apply_dft_to_dft(
                &mut res.to_backend_mut(),
                &a.to_backend_ref(),
                &pmat.to_backend_ref(),
                0,
                &mut scratch_apply.arena(),
            )
        );
        rejects!(
            "vmp_apply_dft_to_dft_add",
            condition,
            res,
            module.vmp_apply_dft_to_dft_add(
                &mut res.to_backend_mut(),
                &a.to_backend_ref(),
                &pmat.to_backend_ref(),
                0,
                &mut scratch_add.arena(),
            )
        );
    }
}
