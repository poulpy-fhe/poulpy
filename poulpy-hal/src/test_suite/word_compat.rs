//! Word-compatibility tests: execute declared cross-backend layout
//! compatibility for word-keyed prepared containers.
//!
//! Instantiate via [`cross_backend_test_suite!`](crate::cross_backend_test_suite)
//! with a pair of backends declaring the same `DftWord` (enforced at
//! compile time by the equality bounds on each test function):
//!
//! - The `*_bytes` tests assert **byte-identical** prepared/DFT buffers and
//!   are only valid for exact-arithmetic words (NTT/CRT families), where both
//!   backends must produce the same bytes for the same input.
//! - [`test_word_compat_dft_cross_idft`] asserts **cross-consumption**: a DFT
//!   buffer produced by one backend is consumed by the other. This holds for
//!   every pair that declares [`VecZnxDftLayoutCompatible`],
//!   including `f64` FFT backends whose DFT-domain values may differ in final ulps.
//!
//! A backend whose byte layout deviates in any aspect must either mint a new
//! word type or omit the corresponding layout-compatibility marker; these tests
//! make declared compatibility executable.

use super::{
    TestParams, download_mat_znx, download_scalar_znx, download_vec_znx, scalar_znx_backend_ref, upload_mat_znx,
    upload_scalar_znx, upload_vec_znx,
    vec_znx_dft::{dft_of_uploaded_vec_znx, idft_apply_to_host},
};
use crate::layouts::SvpPPolToBackendMut;
use crate::layouts::VmpPMatToBackendMut;

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        SvpPPolAlloc, SvpPPolPrepare, VecZnxBigAlloc, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftAlloc,
        VecZnxDftApply, VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VmpPMatAlloc, VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, DataView, MatZnx, MatZnxAtBackendMut, MatZnxToBackendRef, Module, PrepareHint, Ring,
        ScalarZnxAsVecZnxBackendMut, SvpPPolLayoutCompatible, SvpPPolOwned, VecZnxDftLayoutCompatible, VecZnxDftOwned,
        VmpPMatLayoutCompatible, VmpPMatOwned,
    },
};

/// Same input, DFT on each backend: the resulting `VecZnxDft` buffers must be
/// byte-identical. Exact-arithmetic (NTT/CRT) words only.
pub fn test_word_compat_dft_bytes<BA, BB, Rg: Ring>(params: &TestParams, module_a: &Module<BA>, module_b: &Module<BB>)
where
    BA: crate::test_suite::TestBackend<Rg> + VecZnxDftLayoutCompatible<BB>,
    BB: crate::test_suite::TestBackend<Rg>,
    Module<BA>: VecZnxDftAlloc<BA> + VecZnxDftApply<BA, Rg>,
    Module<BB>: VecZnxDftAlloc<BB> + VecZnxDftApply<BB, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_a.n(), module_b.n());
    let cols = 2;
    let mut source = module_a.source([0u8; 32]);

    for size in [1, 2, 3, 4] {
        let mut a = module_a.vec_znx_alloc(params.n, cols, size);
        module_a.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a, &mut source);
        let dft_a = dft_of_uploaded_vec_znx(module_a, &a, 1, 0);
        let dft_b = dft_of_uploaded_vec_znx(module_b, &upload_vec_znx::<BB, Rg>(&download_vec_znx::<BA, Rg>(&a)), 1, 0);
        assert!(
            BA::to_host_bytes(&dft_a.data) == BB::to_host_bytes(&dft_b.data),
            "shared DftWord but different DFT buffer bytes (size={size}): one backend violates the word contract"
        );
    }
}

/// Same input, `svp_ppol_prepare` on each backend: the resulting `SvpPPol` buffers
/// must be byte-identical. Exact-arithmetic (NTT/CRT) words only.
pub fn test_word_compat_svp_ppol_prepare_bytes<BA, BB, Rg: Ring>(
    params: &TestParams,
    module_a: &Module<BA>,
    module_b: &Module<BB>,
) where
    BA: crate::test_suite::TestBackend<Rg> + SvpPPolLayoutCompatible<BB>,
    BB: crate::test_suite::TestBackend<Rg>,
    Module<BA>: SvpPPolAlloc<BA> + SvpPPolPrepare<BA, Rg>,
    Module<BB>: SvpPPolAlloc<BB> + SvpPPolPrepare<BB, Rg>,
{
    let base2k = params.base2k;
    assert_eq!(module_a.n(), module_b.n());
    let cols = 2;
    let mut source = module_a.source([0u8; 32]);

    let mut scalar_a = module_a.scalar_znx_alloc(params.n, cols);
    for col in 0..cols {
        module_a.vec_znx_fill_uniform_source(
            1,
            base2k,
            base2k,
            &mut ScalarZnxAsVecZnxBackendMut::<BA, Rg>::as_vec_znx_backend_mut(&mut scalar_a),
            col,
            &mut source,
        );
    }
    let scalar = download_scalar_znx::<BA, Rg>(&scalar_a);
    let scalar_b = upload_scalar_znx::<BB, Rg>(&scalar);

    let mut svp_a: SvpPPolOwned<BA, Rg> = module_a.svp_ppol_alloc(params.n, cols, PrepareHint::Reuse);
    let mut svp_b: SvpPPolOwned<BB, Rg> = module_b.svp_ppol_alloc(params.n, cols, PrepareHint::Reuse);
    for j in 0..cols {
        module_a.svp_ppol_prepare(
            1,
            &mut svp_a.to_backend_mut(),
            j,
            &scalar_znx_backend_ref::<BA, Rg>(&scalar_a),
            j,
        );
        module_b.svp_ppol_prepare(
            1,
            &mut svp_b.to_backend_mut(),
            j,
            &scalar_znx_backend_ref::<BB, Rg>(&scalar_b),
            j,
        );
    }
    assert!(
        BA::to_host_bytes(&svp_a.data) == BB::to_host_bytes(&svp_b.data),
        "shared DftWord but different SvpPPol buffer bytes: one backend violates the word contract"
    );
}

/// Same input, `vmp_pmat_prepare` on each backend: the resulting `VmpPMat` buffers
/// must be byte-identical. Exact-arithmetic (NTT/CRT) words only.
///
/// A backend pair that packs `VmpPMat` differently must not declare
/// [`VmpPMatLayoutCompatible`] and therefore cannot instantiate this test,
/// notably a pair with a prime-major planar layout on one side and a
/// block-interleaved layout on the other: their divergence under a shared
/// DFT word is now prevented by construction, the backends being distinct
/// container types with no `VmpPMat` marker.
pub fn test_word_compat_vmp_pmat_prepare_bytes<BA, BB, Rg: Ring>(
    params: &TestParams,
    module_a: &Module<BA>,
    module_b: &Module<BB>,
) where
    BA: crate::test_suite::TestBackend<Rg> + VmpPMatLayoutCompatible<BB>,
    BB: crate::test_suite::TestBackend<Rg>,
    Module<BA>: VmpPMatAlloc<BA> + VmpPMatPrepare<BA, Rg> + VmpPMatPrepareTmpBytes,
    Module<BB>: VmpPMatAlloc<BB> + VmpPMatPrepare<BB, Rg> + VmpPMatPrepareTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_a.n(), module_b.n());
    let (rows, cols_in, cols_out, size) = (2, 2, 2, 3);
    let mut source = module_a.source([0u8; 32]);

    let mut scratch_a: PoisonedArena<BA> = poisoned_arena(module_a.vmp_pmat_prepare_tmp_bytes(rows, cols_in, cols_out, size));
    let mut scratch_b: PoisonedArena<BB> = poisoned_arena(module_b.vmp_pmat_prepare_tmp_bytes(rows, cols_in, cols_out, size));

    let mut mat_a = module_a.mat_znx_alloc(params.n, rows, cols_in, cols_out, size);
    for row in 0..rows {
        for col_in in 0..cols_in {
            for col in 0..cols_out {
                module_a.vec_znx_fill_uniform_source(
                    1,
                    base2k,
                    size * base2k,
                    &mut MatZnxAtBackendMut::<BA, Rg>::at_backend_mut(&mut mat_a, row, col_in),
                    col,
                    &mut source,
                );
            }
        }
    }
    let mat = download_mat_znx::<BA, Rg>(&mat_a);
    let mat_b = upload_mat_znx::<BB, Rg>(&mat);

    let mut pmat_a: VmpPMatOwned<BA, Rg> = module_a.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size, PrepareHint::Reuse);
    let mut pmat_b: VmpPMatOwned<BB, Rg> = module_b.vmp_pmat_alloc(params.n, rows, cols_in, cols_out, size, PrepareHint::Reuse);
    module_a.vmp_pmat_prepare(
        &mut pmat_a.to_backend_mut(),
        &<MatZnx<BA::OwnedBuf, BA::ZnxWord, Rg> as MatZnxToBackendRef<BA, Rg>>::to_backend_ref(&mat_a),
        &mut scratch_a.arena(),
    );
    module_b.vmp_pmat_prepare(
        &mut pmat_b.to_backend_mut(),
        &<MatZnx<BB::OwnedBuf, BB::ZnxWord, Rg> as MatZnxToBackendRef<BB, Rg>>::to_backend_ref(&mat_b),
        &mut scratch_b.arena(),
    );
    assert!(
        BA::to_host_bytes(pmat_a.data()) == BB::to_host_bytes(pmat_b.data()),
        "shared DftWord but different VmpPMat buffer bytes: one backend violates the word contract"
    );
}

/// Cross-consumption: a DFT buffer produced by one backend is consumed
/// (IDFT + normalize) by the other, in both directions, and must yield the
/// same coefficient-domain result as native consumption. Valid for every
/// shared-word pair, including `f64` FFT backends.
pub fn test_word_compat_dft_cross_idft<BA, BB, Rg: Ring>(params: &TestParams, module_a: &Module<BA>, module_b: &Module<BB>)
where
    BA: crate::test_suite::TestBackend<Rg> + VecZnxDftLayoutCompatible<BB>,
    BB: crate::test_suite::TestBackend<Rg, OwnedBuf = BA::OwnedBuf, DftWord = BA::DftWord, ZnxWord = BA::ZnxWord>
        + VecZnxDftLayoutCompatible<BA>,
    Module<BA>: VecZnxDftAlloc<BA>
        + VecZnxDftApply<BA, Rg>
        + VecZnxBigAlloc<BA>
        + VecZnxIdftApply<BA, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BA, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BB>: VecZnxDftAlloc<BB>
        + VecZnxDftApply<BB, Rg>
        + VecZnxBigAlloc<BB>
        + VecZnxIdftApply<BB, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BB, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let base2k = params.base2k;
    assert_eq!(module_a.n(), module_b.n());
    let cols = 2;
    let mut source = module_a.source([0u8; 32]);
    let mut scratch_a: PoisonedArena<BA> = poisoned_arena(module_a.vec_znx_big_normalize_tmp_bytes());
    let mut scratch_b: PoisonedArena<BB> = poisoned_arena(module_b.vec_znx_big_normalize_tmp_bytes());

    for size in [1, 2, 3, 4] {
        let mut a = module_a.vec_znx_alloc(params.n, cols, size);
        module_a.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a, &mut source);

        let dft_a = dft_of_uploaded_vec_znx(module_a, &a, 1, 0);
        let dft_b = dft_of_uploaded_vec_znx(module_b, &upload_vec_znx::<BB, Rg>(&download_vec_znx::<BA, Rg>(&a)), 1, 0);

        // Native consumption on each backend first (the re-tag consumes the
        // buffer), then each backend consuming the other's buffer via the
        // marker-guarded zero-copy re-tag: all four must agree in the
        // coefficient domain.
        let res_aa = idft_apply_to_host(module_a, base2k, &dft_a, size, &mut scratch_a);
        let res_bb = idft_apply_to_host(module_b, base2k, &dft_b, size, &mut scratch_b);
        let dft_ab: VecZnxDftOwned<BB, Rg> = dft_a.into_backend::<BB>();
        let dft_ba: VecZnxDftOwned<BA, Rg> = dft_b.into_backend::<BA>();
        let res_ab = idft_apply_to_host(module_b, base2k, &dft_ab, size, &mut scratch_b);
        let res_ba = idft_apply_to_host(module_a, base2k, &dft_ba, size, &mut scratch_a);

        assert_eq!(res_aa, res_ab, "consuming A's DFT buffer on B diverges (size={size})");
        assert_eq!(res_bb, res_ba, "consuming B's DFT buffer on A diverges (size={size})");
    }
}

/// Every backend in the workspace has one prepared representation, so both hints size identically
/// and the hint round-trips through allocation.
pub fn test_word_compat_prepare_hint_sizes<BA: Backend, BB: Backend, Rg: Ring>(
    params: &TestParams,
    _module_a: &Module<BA>,
    _module_b: &Module<BB>,
) {
    fn check<BE: Backend, Rg: Ring>(n: usize) {
        for hint in [PrepareHint::Reuse, PrepareHint::OneShot] {
            assert_eq!(
                BE::svp_ppol_bytes_of(n, 2, hint),
                BE::svp_ppol_bytes_of(n, 2, PrepareHint::Reuse)
            );
            assert_eq!(
                BE::vmp_pmat_bytes_of(n, 3, 2, 2, 4, hint),
                BE::vmp_pmat_bytes_of(n, 3, 2, 2, 4, PrepareHint::Reuse)
            );
            assert_eq!(
                BE::cnv_pvec_left_bytes_of(n, 2, 3, hint),
                BE::cnv_pvec_left_bytes_of(n, 2, 3, PrepareHint::Reuse)
            );
            assert_eq!(
                BE::cnv_pvec_right_bytes_of(n, 2, 3, hint),
                BE::cnv_pvec_right_bytes_of(n, 2, 3, PrepareHint::Reuse)
            );
            let pmat = VmpPMatOwned::<BE, Rg>::alloc(n, 3, 2, 2, 4, hint);
            assert_eq!(pmat.hint(), hint);
            assert_eq!(pmat.shape().hint(), hint);
            let ppol = SvpPPolOwned::<BE, Rg>::alloc(n, 2, hint);
            assert_eq!(ppol.hint(), hint);
        }
    }
    check::<BA, Rg>(params.size);
    check::<BB, Rg>(params.size);
}
