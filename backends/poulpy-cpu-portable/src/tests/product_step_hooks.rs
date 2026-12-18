//! The key-switch sum forwards each batch to the selected product step on its queried budget.
//! Counting probes of the step hooks of `GGLWEProductDigitsStridedImpl` the linear
//! transformations reach: a transformation on powers-of-two rotations enters
//! `gglwe_products_from_dft` and, through the default of `gglwe_products_idft_normalize`,
//! `gglwe_product_idft_normalize`, on the exact budgets the queries return with the probes'
//! extra scratch, and matches `FFT64Portable`.

use crate::{FFT64Portable, hal_impl::delegating_backend::ProductStepsFFT64Portable as Probed};
use poulpy_core::{
    GGLWEPreparedFactory, GLWEKeyswitch,
    layouts::{
        BackendGLWE, Base2K, Degree, Dnum, GGLWEInfos, GGLWELayout, GGLWEPreparedToBackendRef, GLWEAlloc, GLWELayout, LWEInfos,
        Rank, TorusPrecision, prepared::GGLWEPreparedBackendRef,
    },
    oep::{GGLWEProductDigitsStridedImpl, gglwe_products_sum_derived},
    reference::keyswitching::GGLWEProductDigitsStridedReference,
    test_suite::parity::{ParityShapes, test_linear_transformation_powers_of_two_parity},
    test_suite::{assert_refuses_before_scratch, with_scratch},
};
use poulpy_hal::{
    api::{VecZnxDftAlloc, VecZnxDftBytesOf},
    layouts::{
        Backend, Module, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
        VecZnxDftToBackendMut, VmpPMatBackendRef,
    },
    test_suite::TestParams,
};
use std::cell::Cell;

/// Scratch each probe takes beside its reference.
const EXTRA: usize = 512;

thread_local! {
    static SUM_CALLS: Cell<usize> = const { Cell::new(0) };
    static PRODUCTS_FROM_DFT: Cell<usize> = const { Cell::new(0) };
    static PRODUCT_IDFT_NORMALIZE: Cell<usize> = const { Cell::new(0) };
}

/// Counts a call in `counter`, then runs `body` on `scratch` past an `EXTRA` region whose
/// pattern it must leave intact.
fn probed(
    counter: &'static std::thread::LocalKey<Cell<usize>>,
    scratch: &mut ScratchArena<'_, Probed>,
    body: impl FnOnce(&mut ScratchArena<'_, Probed>),
) {
    counter.with(|calls| calls.set(calls.get() + 1));
    let (mut marker, mut rest) = scratch.borrow().take_region(EXTRA);
    Probed::copy_host_to_view(&mut marker, &[0x5A; EXTRA]);
    body(&mut rest);
    assert!(marker.iter().all(|&byte| byte == 0x5A), "the reference wrote past its share");
}

crate::impl_sampling_host!(Probed, fft64);
poulpy_core::impl_ggsw_conversion_reference_full!(Probed, Standard);
poulpy_core::impl_decryption_reference_full!(Probed, Standard);
poulpy_core::impl_encryption_reference_full!(Probed, Standard);
poulpy_core::impl_operations_reference_full!(Probed, Standard);
poulpy_core::impl_glwe_factored_evaluation_derived_full!(Probed, Standard);
poulpy_core::impl_preparation_reference_full!(Probed, Standard);
poulpy_core::impl_secret_reference_full!(Probed, Standard);
poulpy_core::impl_gglwe_external_product_derived_full!(Probed, Standard);
poulpy_core::impl_gglwe_keyswitch_derived_full!(Probed, Standard);
poulpy_core::impl_ggsw_external_product_derived_full!(Probed, Standard);
poulpy_core::impl_ggsw_keyswitch_derived_full!(Probed, Standard);
poulpy_core::impl_automorphism_reference_full!(Probed, Standard);
poulpy_core::impl_glwe_external_product_reference_full!(Probed, Standard);
poulpy_core::impl_glwe_keyswitch_reference_full!(Probed, Standard);
poulpy_core::impl_lwe_keyswitch_reference_full!(Probed);
poulpy_core::impl_glwe_tensoring_reference_full!(Probed, Standard);
poulpy_core::impl_glwe_trace_derived_full!(Probed, Standard);
poulpy_core::impl_glwe_linear_transformation_reference_full!(Probed, Standard);

unsafe impl poulpy_core::oep::GGLWEProductDigitsStridedImpl<Standard> for Probed {
    fn gglwe_product_digits_strided_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_cols: usize,
        a_size: usize,
        dsize: usize,
        pmat_rows: usize,
        pmat_cols_in: usize,
        pmat_cols_out: usize,
        pmat_size: usize,
    ) -> usize {
        GGLWEProductDigitsStridedReference::<Probed, Standard>::gglwe_product_digits_strided_tmp_bytes_reference(
            module,
            res_size,
            a_cols,
            a_size,
            dsize,
            pmat_rows,
            pmat_cols_in,
            pmat_cols_out,
            pmat_size,
        )
    }

    fn gglwe_product_digits_strided(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        module.gglwe_product_digits_strided_reference(res, a, dsize, product_limbs, pmat, scratch)
    }

    fn gglwe_product_fused_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        EXTRA
            + GGLWEProductDigitsStridedReference::<Probed, Standard>::gglwe_product_fused_tmp_bytes_reference(
                module,
                res_size,
                product_size,
                a_size,
                key_infos,
            )
    }

    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Standard>, usize)>],
        automorphism: Option<&<Self as poulpy_hal::oep::HalVecZnxDftImpl>::AutomorphismPlan>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        module.gglwe_product_fused_reference(
            res,
            product_size,
            a,
            key,
            term_count,
            addends,
            automorphism,
            accumulate,
            scratch,
        )
    }

    fn gglwe_products_batch_size<K: GGLWEInfos>(_key: &K) -> usize {
        2
    }

    fn gglwe_products_sum_tmp_bytes<K: GGLWEInfos>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize {
        // Simulate an unrepresentable combined budget without allocating a large operand.
        if res_size == usize::MAX {
            return usize::MAX;
        }
        EXTRA + Self::gglwe_product_fused_tmp_bytes(module, res_size, product_size, a_size, key_infos)
    }

    fn gglwe_products_sum(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        product_size: usize,
        a: &[&VecZnxDftBackendRef<'_, Self, Standard>],
        keys: &[&GGLWEPreparedBackendRef<'_, Self, Standard>],
        term_count: usize,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        SUM_CALLS.set(SUM_CALLS.get() + 1);
        gglwe_products_sum_derived(module, res, product_size, a, keys, term_count, accumulate, scratch);
    }

    fn gglwe_products_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        count: usize,
        rank: usize,
        source_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        EXTRA
            + GGLWEProductDigitsStridedReference::<Probed, Standard>::gglwe_products_from_dft_tmp_bytes_reference(
                module,
                count,
                rank,
                source_size,
                key_infos,
            )
    }

    fn gglwe_products_from_dft(
        module: &Module<Self>,
        p: i64,
        term_count: usize,
        res: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        output_size: usize,
        accumulate: &[bool],
        sources: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        source_sizes: &[usize],
        source_base2k: usize,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        probed(&PRODUCTS_FROM_DFT, scratch, |rest| {
            module.gglwe_products_from_dft_reference(
                p,
                term_count,
                res,
                output_size,
                accumulate,
                sources,
                source_sizes,
                source_base2k,
                key,
                rest,
            )
        });
    }

    fn gglwe_product_idft_normalize_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        EXTRA
            + GGLWEProductDigitsStridedReference::<Probed, Standard>::gglwe_product_idft_normalize_tmp_bytes_reference(
                module,
                res_size,
                product_size,
                a_size,
                key_infos,
            )
    }

    fn gglwe_product_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Standard>, usize)>],
        body: Option<(&VecZnxBackendRef<'_, Self, Standard>, usize)>,
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        probed(&PRODUCT_IDFT_NORMALIZE, scratch, |rest| {
            module.gglwe_product_idft_normalize_reference(
                res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, rest,
            )
        });
    }
}

#[test]
fn powers_of_two_linear_transformation_enters_the_step_hooks() {
    let params = TestParams {
        size: 1 << 8,
        base2k: 12,
        n: 1 << 8,
    };
    let counters = [&PRODUCTS_FROM_DFT, &PRODUCT_IDFT_NORMALIZE];
    let before = counters.map(|counter| counter.get());
    test_linear_transformation_powers_of_two_parity::<FFT64Portable, Probed, Standard>(
        &params,
        &ParityShapes::default(),
        &Module::<FFT64Portable>::new(params.size as u64),
        &Module::<Probed>::new(params.size as u64),
    );
    let after = counters.map(|counter| counter.get());
    for ((hook, before), after) in ["gglwe_products_from_dft", "gglwe_product_idft_normalize"]
        .into_iter()
        .zip(before)
        .zip(after)
    {
        assert!(after > before, "the evaluation did not enter {hook}");
    }
}

fn sum_layouts() -> (GLWELayout, GGLWELayout) {
    let a = GLWELayout {
        n: Degree(64),
        base2k: Base2K(12),
        k: TorusPrecision(48),
        rank: Rank(1),
    };
    let key = GGLWELayout {
        n: a.n,
        base2k: a.base2k,
        k_digit: TorusPrecision(24),
        dnum: Dnum(2),
        k_aux: TorusPrecision(24),
        k_offset: TorusPrecision(0),
        rank_in: a.rank,
        rank_out: a.rank,
        stride: 1,
    };
    (a, key)
}

#[test]
#[should_panic(expected = "glwe_keyswitch_dft_sum: scratch size overflows usize")]
fn sum_rejects_overflow_adding_the_product_workspace() {
    let (a, key) = sum_layouts();
    Module::<Probed>::new(64).glwe_keyswitch_dft_sum_tmp_bytes(usize::MAX, &a, &key);
}

#[test]
fn keyswitch_sum_checks_all_terms_before_dispatching_bounded_batches() {
    let module = Module::<Probed>::new(64);
    let (layout, key) = sum_layouts();
    let input: BackendGLWE<Probed> = module.glwe_alloc_from_infos(&layout);
    let prepared = module.gglwe_prepared_alloc_from_infos(&key);
    let pk = prepared.to_backend_ref();
    let bad = module.glwe_alloc_from_infos(&GLWELayout {
        k: TorusPrecision(49),
        ..layout
    });
    let mut res = module.vec_znx_dft_alloc(64, 2, key.size());
    let bytes = module.glwe_keyswitch_dft_sum_tmp_bytes(key.size(), &layout, &key);
    let operand = Probed::scratch_aligned(module.vec_znx_dft_bytes_of(64, 1, layout.size()));
    let step = Probed::gglwe_products_sum_tmp_bytes(&module, key.size(), key.size(), layout.size(), &key);
    assert_eq!(module.glwe_keyswitch_dft_sum_batch_size(&key), 2);
    assert_eq!(bytes, 2 * operand + step);
    SUM_CALLS.set(0);
    assert_refuses_before_scratch::<Probed>(bytes, "the input is wider", |scratch| {
        module.glwe_keyswitch_dft_sum(&mut res.to_backend_mut(), &[&input, &input, &bad], &[&pk; 3], false, scratch);
    });
    assert_eq!(SUM_CALLS.get(), 0);
    with_scratch::<Probed, _>(bytes, |scratch| {
        module.glwe_keyswitch_dft_sum(&mut res.to_backend_mut(), &[&input; 5], &[&pk; 5], false, scratch);
    });
    assert_eq!(SUM_CALLS.get(), 3);
}
