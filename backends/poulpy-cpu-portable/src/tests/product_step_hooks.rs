//! The key-switch sum forwards each batch to the selected product step on its queried budget.
//! Counting probes of the step hooks of `GGLWEProductDigitsStridedImpl` the linear
//! transformations reach: a transformation on powers-of-two rotations enters
//! `gglwe_products_from_dft` and, through the default of `gglwe_products_idft_normalize`,
//! `gglwe_product_idft_normalize`, and any transformation with rotated baby and giant steps enters
//! `gglwe_product_idft_normalize_automorphism` and `gglwe_gadget_operands_from_dft`, on the exact budgets the queries return with the probes'
//! extra scratch, and matches `FFT64Portable`.

mod capacity;

use crate::{FFT64Portable, NTT4x30Portable, hal_impl::delegating_backend::ProductStepsFFT64Portable as Probed};
use poulpy_core::{
    GGLWEPreparedFactory, GLWEKeyswitch,
    gadget::gglwe_gadget_dft_apply_from_dft_tmp_bytes,
    layouts::{
        BackendGLWE, Base2K, Degree, Dnum, GGLWEInfos, GGLWELayout, GGLWEPreparedToBackendRef, GLWEAlloc, GLWELayout, LWEInfos,
        Rank, TorusPrecision, assert_gglwe_products_sum, prepared::GGLWEPreparedBackendRef,
    },
    oep::{
        GGLWEProductDigitsStridedImpl, gglwe_gadget_operands_from_dft_derived, gglwe_product_idft_normalize_automorphism_derived,
        gglwe_product_idft_normalize_automorphism_tmp_bytes_derived, gglwe_products_sum_derived,
        gglwe_products_sum_tmp_bytes_derived,
    },
    reference::keyswitching::GGLWEProductDigitsStridedReference,
    test_suite::parity::{ParityShapes, test_linear_transformation_parity, test_linear_transformation_powers_of_two_parity},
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
    static PRODUCT_AUTOMORPHISM: Cell<usize> = const { Cell::new(0) };
    static GADGET_OPERANDS: Cell<usize> = const { Cell::new(0) };
}

// Make the smaller operand cost more, so a rounded-up limb count cannot stand in for the actual shape.
fn sum_marker(a_size: usize) -> usize {
    if a_size == 2 { 32 * 1024 } else { EXTRA }
}

/// Counts a call and checks that the body leaves the caller's workspace intact.
fn probed(
    counter: &'static std::thread::LocalKey<Cell<usize>>,
    bytes: usize,
    scratch: &mut ScratchArena<'_, Probed>,
    body: impl FnOnce(&mut ScratchArena<'_, Probed>),
) {
    counter.with(|calls| calls.set(calls.get() + 1));
    let (marker, mut rest) = scratch.borrow().take_region(bytes);
    marker.fill(0x5A);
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
        sum_marker(a_size)
            + gglwe_products_sum_tmp_bytes_derived::<Self, _, Standard>(module, res_size, product_size, a_size, key_infos)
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
        assert_gglwe_products_sum(
            module,
            res,
            product_size,
            a,
            keys,
            scratch,
            <Self as GGLWEProductDigitsStridedImpl<Standard>>::gglwe_products_sum_tmp_bytes,
        );
        probed(&SUM_CALLS, sum_marker(a[0].size()), scratch, |rest| {
            gglwe_products_sum_derived(module, res, product_size, a, keys, term_count, accumulate, rest);
        });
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
        probed(&PRODUCTS_FROM_DFT, EXTRA, scratch, |rest| {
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
        witness: Option<&mut dyn poulpy_core::oep::GGLWEProductRoundings<Self, Standard>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(witness.is_none(), "the probe takes no witness");
        probed(&PRODUCT_IDFT_NORMALIZE, EXTRA, scratch, |rest| {
            module.gglwe_product_idft_normalize_reference(
                res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, rest,
            )
        });
    }

    fn gglwe_gadget_operands_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        _count: usize,
        a_size: usize,
        output_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        EXTRA + gglwe_gadget_dft_apply_from_dft_tmp_bytes::<Self, _, _>(module, a_size, output_size, key_infos)
    }

    fn gglwe_gadget_operands_from_dft<K>(
        module: &Module<Self>,
        res: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        a: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        a_base2k: usize,
        key_infos: &K,
        output_size: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        K: GGLWEInfos,
    {
        probed(&GADGET_OPERANDS, EXTRA, scratch, |rest| {
            gglwe_gadget_operands_from_dft_derived(module, res, a, a_base2k, key_infos, output_size, rest);
        });
    }

    fn gglwe_product_idft_normalize_automorphism_tmp_bytes<K>(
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
            + gglwe_product_idft_normalize_automorphism_tmp_bytes_derived::<Self, _, Standard>(
                module,
                res_size,
                product_size,
                a_size,
                key_infos,
            )
    }

    fn gglwe_product_idft_normalize_automorphism(
        module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_base2k: usize,
        res_k: usize,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        body: Option<(&VecZnxBackendRef<'_, Self, Standard>, usize)>,
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        probed(&PRODUCT_AUTOMORPHISM, EXTRA, scratch, |rest| {
            gglwe_product_idft_normalize_automorphism_derived(
                module, p, res, res_base2k, res_k, res_dft, a, key, body, a_base2k, rest,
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

#[test]
fn linear_transformation_enters_the_baby_and_giant_step_hooks() {
    let params = TestParams {
        size: 1 << 8,
        base2k: 12,
        n: 1 << 8,
    };
    PRODUCT_AUTOMORPHISM.set(0);
    GADGET_OPERANDS.set(0);
    test_linear_transformation_parity::<FFT64Portable, Probed, Standard>(
        &params,
        &ParityShapes::default(),
        &Module::<FFT64Portable>::new(params.size as u64),
        &Module::<Probed>::new(params.size as u64),
    );
    assert!(
        PRODUCT_AUTOMORPHISM.get() > 0,
        "the evaluation did not enter gglwe_product_idft_normalize_automorphism"
    );
    assert!(
        GADGET_OPERANDS.get() > 0,
        "the evaluation did not enter gglwe_gadget_operands_from_dft"
    );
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
    GLWEKeyswitch::<Probed, Standard>::glwe_keyswitch_dft_sum_tmp_bytes(&Module::<Probed>::new(64), usize::MAX, &a, &key);
}

#[test]
#[should_panic(expected = "gglwe_product_fused: scratch size overflows usize")]
fn sum_rejects_overflow_inside_the_fused_product_query() {
    let module = Module::<NTT4x30Portable>::new(64);
    let (mut layout, mut key) = sum_layouts();
    layout.k = TorusPrecision(216);
    key.dnum = Dnum(9);
    // The DFT buffer itself fits. Adding the product workspace must fail even in release.
    let size = usize::MAX / module.vec_znx_dft_bytes_of(64, 2, 1);
    GLWEKeyswitch::<NTT4x30Portable, Standard>::glwe_keyswitch_dft_sum_tmp_bytes(&module, size, &layout, &key);
}

#[test]
fn keyswitch_sum_checks_all_terms_before_dispatching_bounded_batches() {
    let (layout, key) = sum_layouts();
    check_batches(layout, key);
}

#[test]
fn keyswitch_sum_queries_the_exact_off_grid_operand() {
    let (mut layout, mut key) = sum_layouts();
    layout.k = TorusPrecision(13);
    key.k_digit = layout.k;
    key.k_aux = layout.k;
    // At 13 bits the transform has one two-limb digit. Rounding to 24 bits would select two digits.
    check_batches(layout, key);
}

fn check_batches(layout: GLWELayout, key: GGLWELayout) {
    let module = Module::<Probed>::new(64);
    let input: BackendGLWE<Probed> = module.glwe_alloc_from_infos(&layout);
    let prepared = GGLWEPreparedFactory::<Probed, Standard>::gglwe_prepared_alloc_from_infos(&module, &key);
    let pk = prepared.to_backend_ref();
    let bad = module.glwe_alloc_from_infos(&GLWELayout {
        k: TorusPrecision(49),
        ..layout
    });
    let mut res = module.vec_znx_dft_alloc(64, 2, key.size());
    let bytes = GLWEKeyswitch::<Probed, Standard>::glwe_keyswitch_dft_sum_tmp_bytes(&module, key.size(), &layout, &key);
    let operand = Probed::scratch_aligned(module.vec_znx_dft_bytes_of(64, 1, layout.size()));
    let step = <Probed as GGLWEProductDigitsStridedImpl<Standard>>::gglwe_products_sum_tmp_bytes(
        &module,
        key.size(),
        key.size(),
        layout.size(),
        &key,
    );
    assert_eq!(
        GLWEKeyswitch::<Probed, Standard>::glwe_keyswitch_dft_sum_batch_size(&module, &key),
        2
    );
    assert_eq!(bytes, 2 * operand + step);
    SUM_CALLS.set(0);
    assert_refuses_before_scratch::<Probed>(bytes, "the input is wider", |scratch| {
        module.glwe_keyswitch_dft_sum(&mut res.to_backend_mut(), &[&input, &input, &bad], &[&pk; 3], scratch);
    });
    assert_refuses_before_scratch::<Probed>(bytes - 1, "scratch below its query", |scratch| {
        module.glwe_keyswitch_dft_sum_add(&mut res.to_backend_mut(), &[&input; 5], &[&pk; 5], scratch);
    });
    assert_eq!(SUM_CALLS.get(), 0);
    with_scratch::<Probed, _>(bytes, |scratch| {
        module.glwe_keyswitch_dft_sum(&mut res.to_backend_mut(), &[&input; 5], &[&pk; 5], scratch);
    });
    assert_eq!(SUM_CALLS.get(), 3);
}
