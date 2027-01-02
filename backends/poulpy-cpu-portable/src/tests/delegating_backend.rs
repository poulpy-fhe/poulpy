mod external_product;

use poulpy_core::{
    GLWEFill,
    api::{
        GGSWRotate, GLWEAdd, GLWEAutomorphism, GLWEAutomorphismKeyPreparedFactory, GLWEMulXpMinusOne, GLWENormalize, GLWERotate,
        GLWEShift, GLWETrace,
    },
    layouts::{
        Base2K, Degree, Dnum, GGLWEInfos, GGSWAlloc, GGSWAtViewMut, GGSWInfos, GGSWLayout, GGSWToBackendMut, GLWE, GLWEAlloc,
        GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef,
        GetAutomorphismKey, LWEInfos, Rank, SetGaloisElement, TorusPrecision,
    },
    oep::{GGLWEProductDigitsStridedImpl, GGSWRotateImpl, GLWEAddImpl, GLWERotateImpl, GLWETraceImpl},
    reference::{
        keyswitching::GGLWEProductDigitsStridedReference,
        operations::{GLWEAddReference, GLWERotateReference},
    },
    test_suite::keys::fill_by_digit,
};
use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxFillUniformSource},
    layouts::{
        Backend, Module, ScratchArena, ScratchOwned, Standard, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef,
        vec_znx_backend_mut,
    },
};

use crate::{FFT64Portable, hal_impl::delegating_backend::DelegatingFFT64Portable};
use std::{cell::Cell, collections::HashMap, ops::Range};

thread_local! {
    static ROTATE_OVERRIDE_CALLS: Cell<usize> = const { Cell::new(0) };
    static ROTATE_ASSIGN_CALLS: Cell<usize> = const { Cell::new(0) };
    static ADD_IMPL_CALLS: Cell<usize> = const { Cell::new(0) };
    static GGSW_ASSIGN_CALLS: Cell<usize> = const { Cell::new(0) };
    static TRACE_ASSIGN_CALLS: Cell<usize> = const { Cell::new(0) };
    static DIGIT_PRODUCT_CALLS: Cell<usize> = const { Cell::new(0) };
    static DIGIT_PRODUCT_QUERY_CALLS: Cell<usize> = const { Cell::new(0) };
}

const ROTATE_EXTRA_SCRATCH: usize = 512;
const TRACE_EXTRA_SCRATCH: usize = 4096;
const DIGIT_PRODUCT_EXTRA_SCRATCH: usize = 256;

#[test]
fn downstream_baby_step_preparation_preserves_cache_shape() {
    use poulpy_core::layouts::{LinearTransformationBabySteps, galois_of_rotation};
    use poulpy_hal::api::CnvOps;
    let module = Module::<FFT64Portable>::new(256);
    let input = sample_glwe();
    let mut normalized = module.glwe_alloc_from_infos(&input);
    let mut scratch = ScratchOwned::<FFT64Portable>::alloc(
        <Module<FFT64Portable> as GLWENormalize<FFT64Portable, Standard>>::glwe_normalize_tmp_bytes(&module),
    );
    module.glwe_normalize(&mut normalized, &input, &mut scratch.borrow());
    let g = galois_of_rotation;
    let mut cache = LinearTransformationBabySteps::alloc(&module, &[g(0), g(1), g(1)], &normalized);
    let mut expected = LinearTransformationBabySteps::alloc(&module, &[g(0)], &normalized);
    let mut scratch = ScratchOwned::<FFT64Portable>::alloc(
        <Module<FFT64Portable> as CnvOps<FFT64Portable, Standard>>::cnv_pvec_left_prepare_tmp_bytes(
            &module,
            cache.size(),
            normalized.size(),
        ),
    );
    module.cnv_pvec_left_prepare(
        &mut expected.baby_mut(g(0)),
        GLWEToBackendRef::<FFT64Portable>::to_backend_ref(&normalized).data(),
        &mut scratch.borrow(),
    );
    for (_, mut operand) in cache.babies_mut() {
        module.cnv_pvec_left_prepare(
            &mut operand,
            GLWEToBackendRef::<FFT64Portable>::to_backend_ref(&normalized).data(),
            &mut scratch.borrow(),
        );
    }
    assert_eq!(cache.baby_galois().collect::<Vec<_>>(), vec![g(0), g(1)]);
    for galois in cache.baby_galois() {
        assert_eq!(cache.baby(galois), expected.baby(g(0)), "baby step {galois}");
        assert_eq!(cache.baby(galois).cols(), 3);
        assert_eq!(cache.baby(galois).size(), normalized.size());
    }
}

// The backend can use reference helpers while overriding its public dispatch.
unsafe impl GLWERotateImpl for DelegatingFFT64Portable {
    fn glwe_rotate_tmp_bytes(module: &Module<Self>) -> usize {
        module.glwe_rotate_tmp_bytes_reference() + ROTATE_EXTRA_SCRATCH
    }

    fn glwe_rotate<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<DelegatingFFT64Portable>,
        A: GLWEToBackendRef<DelegatingFFT64Portable>,
    {
        ROTATE_OVERRIDE_CALLS.set(ROTATE_OVERRIDE_CALLS.get() + 1);
        module.glwe_rotate_reference(k, res, a);
    }

    fn glwe_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, DelegatingFFT64Portable>)
    where
        R: GLWEToBackendMut<DelegatingFFT64Portable>,
    {
        ROTATE_ASSIGN_CALLS.set(ROTATE_ASSIGN_CALLS.get() + 1);
        let (marker, mut remaining) = scratch.borrow().take_region(ROTATE_EXTRA_SCRATCH);
        marker.fill(0x6D);
        module.glwe_rotate_assign_reference(k, res, &mut remaining);
        assert!(marker.iter().all(|&byte| byte == 0x6D));
    }
}

// Selecting a backend implementation is independent of reference helper availability.
unsafe impl GLWEAddImpl<Standard> for DelegatingFFT64Portable {
    fn glwe_add_into<R, A, B>(module: &Module<Self>, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<Self, Standard>,
        A: GLWEToBackendRef<Self, Standard>,
        B: GLWEToBackendRef<Self, Standard>,
    {
        ADD_IMPL_CALLS.set(ADD_IMPL_CALLS.get() + 1);
        module.glwe_add_into_reference(res, a, b);
    }

    fn glwe_add_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Standard>,
        A: GLWEToBackendRef<Self, Standard>,
    {
        module.glwe_add_assign_reference(res, a);
    }
}

// Other families independently select their portable bodies.
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(DelegatingFFT64Portable);
poulpy_core::impl_glwe_sub_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_glwe_negate_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_glwe_copy_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_glwe_normalize_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_glwe_shift_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_glwe_keyswitch_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_encryption_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_decryption_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_preparation_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_secret_reference_full!(DelegatingFFT64Portable, Standard);
crate::impl_sampling_host!(DelegatingFFT64Portable, fft64);
// The pairwise suite must use a selected comparison backend's implementation
// and its own scratch query, even when that backend delegates its arithmetic.
unsafe impl GGLWEProductDigitsStridedImpl<Standard> for DelegatingFFT64Portable {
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
        DIGIT_PRODUCT_QUERY_CALLS.set(DIGIT_PRODUCT_QUERY_CALLS.get() + 1);
        DIGIT_PRODUCT_EXTRA_SCRATCH
            + <Module<DelegatingFFT64Portable> as GGLWEProductDigitsStridedReference<
                DelegatingFFT64Portable,
                Standard,
            >>::gglwe_product_digits_strided_tmp_bytes_reference(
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
        DIGIT_PRODUCT_CALLS.set(DIGIT_PRODUCT_CALLS.get() + 1);
        let (marker, mut remaining) = scratch.borrow().take_region(DIGIT_PRODUCT_EXTRA_SCRATCH);
        marker.fill(0x39);
        module.gglwe_product_digits_strided_reference(res, a, dsize, product_limbs, pmat, &mut remaining);
        assert!(marker.iter().all(|&byte| byte == 0x39));
    }

    ::poulpy_core::impl_gglwe_product_digits_strided_reference!(Standard);
}
poulpy_core::impl_conversion_reference_full!(DelegatingFFT64Portable);
poulpy_core::impl_ggsw_conversion_reference_full!(DelegatingFFT64Portable, Standard);
poulpy_core::impl_automorphism_reference_full!(DelegatingFFT64Portable, Standard);

// Inherit derived rotate and sizing, and override only the derived assign hook.
unsafe impl GGSWRotateImpl for DelegatingFFT64Portable {
    fn ggsw_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGSWToBackendMut<Self> + GGSWInfos,
    {
        GGSW_ASSIGN_CALLS.set(GGSW_ASSIGN_CALLS.get() + 1);
        res.set_noise(None);
        let mut res = res.to_backend_mut();
        for row in 0..res.dnum().as_usize() {
            for col in 0..res.rank().as_usize() + 1 {
                module.glwe_rotate_assign(k, &mut res.at_view_mut(row, col), &mut scratch.borrow());
            }
        }
    }
}

// The out-of-place trace inherits its derived body and scratch query. Its
// selected assign operation deliberately needs more workspace than FFT64Portable.
unsafe impl GLWETraceImpl<Standard> for DelegatingFFT64Portable {
    fn glwe_trace_assign_tmp_bytes<A, K>(module: &Module<Self>, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        let layout = GLWELayout {
            n: a_infos.n(),
            base2k: key_infos.base2k(),
            k: a_infos.k(),
            rank: a_infos.rank(),
        };
        let mut bytes = module
            .glwe_shift_tmp_bytes(layout.size())
            .max(module.glwe_automorphism_tmp_bytes(&layout, &layout, key_infos));
        if a_infos.base2k() != key_infos.base2k() {
            // This test override allocates conversion storage on the heap.
            bytes = bytes.max(module.glwe_normalize_tmp_bytes());
        }
        Self::scratch_aligned(bytes) + TRACE_EXTRA_SCRATCH
    }

    fn glwe_trace_assign<R, H>(
        module: &Module<Self>,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos,
        H: GetAutomorphismKey<Self, Standard>,
    {
        TRACE_ASSIGN_CALLS.set(TRACE_ASSIGN_CALLS.get() + 1);
        let (marker, mut remaining) = scratch.borrow().take_region(TRACE_EXTRA_SCRATCH);
        marker.fill(0xB7);
        let rotations = module.glwe_trace_galois_elements(res.n(), levels, reverse);
        if let Some(&first) = rotations.first() {
            let key = keys.get_automorphism_key(first, res.k()).unwrap();
            let mut converted = (res.base2k() != key.base2k()).then(|| {
                module.glwe_alloc_from_infos(&GLWELayout {
                    n: res.n(),
                    base2k: key.base2k(),
                    k: res.k(),
                    rank: res.rank(),
                })
            });
            if let Some(converted) = &mut converted {
                module.glwe_normalize(converted, res, &mut remaining.borrow());
            }
            {
                let mut work = match &mut converted {
                    Some(converted) => GLWEToBackendMut::<Self, Standard>::to_backend_mut(converted),
                    None => res.to_backend_mut(),
                };
                let mut work = &mut work;
                for &p in &rotations {
                    if normalize {
                        module.glwe_rsh_assign(1, &mut work, &mut remaining.borrow());
                    }
                    let key = keys.get_automorphism_key(p, work.k()).unwrap();
                    module.glwe_automorphism_add_assign(&mut work, &key, &mut remaining.borrow());
                }
            }
            if let Some(converted) = &converted {
                module.glwe_normalize(res, converted, &mut remaining.borrow());
            }
        }
        res.set_noise(None);
        assert!(marker.iter().all(|&byte| byte == 0xB7));
    }
}

fn poisoned_scratch<B>(bytes: usize) -> ScratchOwned<B>
where
    B: Backend<OwnedBuf = AlignedBuf>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    scratch.data.fill(0xA5);
    scratch.data.truncate(bytes);
    scratch
}

fn sample_glwe() -> GLWE<AlignedBuf, i64, Standard> {
    let layout = GLWELayout {
        n: Degree(256),
        base2k: Base2K(17),
        k: TorusPrecision(50),
        rank: Rank(2),
    };
    let module: Module<FFT64Portable> = Module::new(256);
    let mut ct: GLWE<AlignedBuf, i64, Standard> = module.glwe_alloc_from_infos(&layout);
    let mut source = module.source([7u8; 32]);
    for col in 0..layout.rank.as_usize() + 1 {
        module.vec_znx_fill_uniform_source(
            1,
            40,
            ct.size() * 40,
            &mut vec_znx_backend_mut::<FFT64Portable, Standard>(ct.data_mut()),
            col,
            &mut source,
        );
    }
    ct
}

#[test]
fn delegating_backend_manual_family_matches_fft64_portable() {
    for squaring in [false, true] {
        assert_eq!(
            Module::<DelegatingFFT64Portable>::max_base2k::<Standard>(1 << 16, 32, 128, squaring),
            Module::<FFT64Portable>::max_base2k::<Standard>(1 << 16, 32, 128, squaring)
        );
    }
    let module_delegating: Module<DelegatingFFT64Portable> = Module::new(256);
    let module_ref: Module<FFT64Portable> = Module::new(256);

    let input = sample_glwe();
    let mut delegating_out = module_delegating.glwe_alloc_from_infos(&input);
    let mut ref_out = module_ref.glwe_alloc_from_infos(&input);

    module_delegating.glwe_mul_xp_minus_one(-7, &mut delegating_out, &input);
    module_ref.glwe_mul_xp_minus_one(-7, &mut ref_out, &input);

    assert_eq!(delegating_out, ref_out);
}

#[test]
fn public_core_dispatch_reaches_override_and_forwards_assign() {
    let module_delegating: Module<DelegatingFFT64Portable> = Module::new(256);
    let module_ref: Module<FFT64Portable> = Module::new(256);

    let input = sample_glwe();
    let mut delegating_out = module_delegating.glwe_alloc_from_infos(&input);
    let mut ref_out = module_ref.glwe_alloc_from_infos(&input);

    let before = ROTATE_OVERRIDE_CALLS.get();
    module_delegating.glwe_rotate(11, &mut delegating_out, &input);
    assert_eq!(ROTATE_OVERRIDE_CALLS.get(), before + 1);
    module_ref.glwe_rotate(11, &mut ref_out, &input);

    assert_eq!(delegating_out, ref_out);
}

#[test]
fn public_core_dispatch_forwards_unchanged_method_with_own_scratch() {
    let module_delegating = Module::<DelegatingFFT64Portable>::new(256);
    let module_ref = Module::<FFT64Portable>::new(256);
    let mut actual = sample_glwe();
    let mut expected = actual.clone();
    let mut actual_scratch = ScratchOwned::<DelegatingFFT64Portable>::alloc(module_delegating.glwe_rotate_tmp_bytes());
    let mut expected_scratch = ScratchOwned::<FFT64Portable>::alloc(module_ref.glwe_rotate_tmp_bytes());
    module_delegating.glwe_rotate_assign(-11, &mut actual, &mut actual_scratch.borrow());
    module_ref.glwe_rotate_assign(-11, &mut expected, &mut expected_scratch.borrow());
    assert_eq!(actual, expected);
}

#[test]
fn public_core_dispatch_accepts_direct_impl_with_callable_reference() {
    let module = Module::<DelegatingFFT64Portable>::new(256);
    let reference = Module::<FFT64Portable>::new(256);
    let a = sample_glwe();
    let b = sample_glwe();
    let mut actual = module.glwe_alloc_from_infos(&a);
    let mut expected = reference.glwe_alloc_from_infos(&a);
    let before = ADD_IMPL_CALLS.get();
    module.glwe_add_into(&mut actual, &a, &b);
    reference.glwe_add_into(&mut expected, &a, &b);
    assert_eq!(ADD_IMPL_CALLS.get(), before + 1);
    assert_eq!(actual, expected);
    module.glwe_add_assign(&mut actual, &a);
    reference.glwe_add_assign(&mut expected, &a);
    assert_eq!(actual, expected);
}

#[test]
fn direct_reference_rotation_bypasses_backend_override() {
    let module = Module::<DelegatingFFT64Portable>::new(256);
    let reference = Module::<FFT64Portable>::new(256);
    let input = sample_glwe();
    let mut actual = module.glwe_alloc_from_infos(&input);
    let mut expected = reference.glwe_alloc_from_infos(&input);
    let before = ROTATE_OVERRIDE_CALLS.get();
    module.glwe_rotate_reference(19, &mut actual, &input);
    reference.glwe_rotate(19, &mut expected, &input);
    assert_eq!(ROTATE_OVERRIDE_CALLS.get(), before);
    assert_eq!(actual, expected);
}

#[test]
fn derived_ggsw_rotation_uses_selected_glwe_methods_and_scratch() {
    let module = Module::<DelegatingFFT64Portable>::new(256);
    let reference = Module::<FFT64Portable>::new(256);
    let layout = GGSWLayout {
        n: Degree(256),
        base2k: Base2K(17),
        dnum: Dnum(2),
        k_digit: TorusPrecision(17),
        k_aux: TorusPrecision(18),
        rank: Rank(2),
    };
    let mut input = reference.ggsw_alloc_from_infos(&layout);
    let mut source = reference.source([43; 32]);
    for row in 0..layout.dnum.as_usize() {
        for col in 0..layout.rank.as_usize() + 1 {
            let mut entry = GGSWAtViewMut::<FFT64Portable>::at_view_mut(&mut input, row, col);
            reference.glwe_fill_from_source(&mut entry, &mut source);
        }
    }
    let mut actual = module.ggsw_alloc_from_infos(&layout);
    let mut expected = reference.ggsw_alloc_from_infos(&layout);
    let rows = layout.dnum.as_usize() * (layout.rank.as_usize() + 1);

    let before = ROTATE_OVERRIDE_CALLS.get();
    module.ggsw_rotate(-13, &mut actual, &input);
    reference.ggsw_rotate(-13, &mut expected, &input);
    assert_eq!(ROTATE_OVERRIDE_CALLS.get(), before + rows);
    assert_eq!(actual, expected);

    let actual_bytes = module.ggsw_rotate_tmp_bytes();
    let expected_bytes = reference.ggsw_rotate_tmp_bytes();
    assert_eq!(actual_bytes, expected_bytes + ROTATE_EXTRA_SCRATCH);
    let before = ROTATE_ASSIGN_CALLS.get();
    let before_ggsw = GGSW_ASSIGN_CALLS.get();
    module.ggsw_rotate_assign(
        7,
        &mut actual,
        &mut poisoned_scratch::<DelegatingFFT64Portable>(actual_bytes).borrow(),
    );
    reference.ggsw_rotate_assign(
        7,
        &mut expected,
        &mut poisoned_scratch::<FFT64Portable>(expected_bytes).borrow(),
    );
    assert_eq!(ROTATE_ASSIGN_CALLS.get(), before + rows);
    assert_eq!(GGSW_ASSIGN_CALLS.get(), before_ggsw + 1);
    assert_eq!(actual, expected);
}

#[test]
fn derived_trace_uses_selected_assign_and_its_larger_scratch_query() {
    let module = Module::<DelegatingFFT64Portable>::new(256);
    let reference = Module::<FFT64Portable>::new(256);
    let mut input = sample_glwe();
    reference.glwe_fill_from_source(&mut input, &mut reference.source([61; 32]));
    let saved_input = input.clone();
    let key_layout = GLWEAutomorphismKeyLayout {
        n: input.n(),
        base2k: input.base2k(),
        dnum: Dnum(3),
        k_digit: TorusPrecision::from(input.base2k()),
        k_aux: TorusPrecision(18),
        rank: input.rank(),
    };
    let levels = input.log_n() - 1..input.log_n();
    let p = <Module<FFT64Portable> as GLWETrace<FFT64Portable, Standard>>::glwe_trace_galois_elements(
        &reference,
        input.n(),
        levels.clone(),
        false,
    )[0];
    let mut key = reference.glwe_automorphism_key_alloc_from_infos(&key_layout);
    fill_by_digit(&reference, &mut key, 1, &mut reference.source([89; 32]));
    key.set_p(p);
    let saved_key = key.clone();
    let mut prepared_actual = module.glwe_automorphism_key_prepared_alloc_from_infos(&key);
    let mut prepared_expected = reference.glwe_automorphism_key_prepared_alloc_from_infos(&key);
    module.glwe_automorphism_key_prepare(
        &mut prepared_actual,
        &key,
        &mut poisoned_scratch::<DelegatingFFT64Portable>(
            <Module<DelegatingFFT64Portable> as GLWEAutomorphismKeyPreparedFactory<
                DelegatingFFT64Portable,
                Standard,
            >>::glwe_automorphism_key_prepare_tmp_bytes(&module, &key),
        )
        .borrow(),
    );
    reference.glwe_automorphism_key_prepare(
        &mut prepared_expected,
        &key,
        &mut poisoned_scratch::<FFT64Portable>(<Module<FFT64Portable> as GLWEAutomorphismKeyPreparedFactory<
            FFT64Portable,
            Standard,
        >>::glwe_automorphism_key_prepare_tmp_bytes(&reference, &key))
        .borrow(),
    );
    let keys_actual = HashMap::from([(p, prepared_actual)]);
    let keys_expected = HashMap::from([(p, prepared_expected)]);
    let mut actual = module.glwe_alloc_from_infos(&input);
    let mut expected = reference.glwe_alloc_from_infos(&input);
    let actual_bytes = <Module<DelegatingFFT64Portable> as GLWETrace<DelegatingFFT64Portable, Standard>>::glwe_trace_tmp_bytes(
        &module, &actual, &input, &key,
    );
    let expected_bytes =
        <Module<FFT64Portable> as GLWETrace<FFT64Portable, Standard>>::glwe_trace_tmp_bytes(&reference, &expected, &input, &key);
    assert_eq!(
        <Module<DelegatingFFT64Portable> as GLWETrace<DelegatingFFT64Portable, Standard>>::glwe_trace_assign_tmp_bytes(
            &module, &input, &key
        ),
        <Module<FFT64Portable> as GLWETrace<FFT64Portable, Standard>>::glwe_trace_assign_tmp_bytes(&reference, &input, &key)
            + TRACE_EXTRA_SCRATCH,
    );
    assert_eq!(actual_bytes, expected_bytes + TRACE_EXTRA_SCRATCH);
    let before = TRACE_ASSIGN_CALLS.get();
    module.glwe_trace(
        &mut actual,
        levels.clone(),
        false,
        true,
        &input,
        &keys_actual,
        &mut poisoned_scratch::<DelegatingFFT64Portable>(actual_bytes).borrow(),
    );
    reference.glwe_trace(
        &mut expected,
        levels,
        false,
        true,
        &input,
        &keys_expected,
        &mut poisoned_scratch::<FFT64Portable>(expected_bytes).borrow(),
    );
    assert_eq!(TRACE_ASSIGN_CALLS.get(), before + 1);
    assert_eq!(actual, expected);
    assert_eq!(input, saved_input);
    assert_eq!(key, saved_key);
}

#[test]
fn core_parity_dispatches_comparison_backend_override_and_scratch() {
    let comparison = Module::<DelegatingFFT64Portable>::new(64);
    let tested = Module::<FFT64Portable>::new(64);
    let calls = DIGIT_PRODUCT_CALLS.get();
    let queries = DIGIT_PRODUCT_QUERY_CALLS.get();
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity::<_, _, Standard>(
        &poulpy_hal::test_suite::TestParams {
            size: 64,
            n: 64,
            base2k: 12,
        },
        &poulpy_core::test_suite::parity::ParityShapes::default(),
        &comparison,
        &tested,
    );
    assert!(DIGIT_PRODUCT_CALLS.get() > calls, "comparison backend override was bypassed");
    assert_eq!(DIGIT_PRODUCT_QUERY_CALLS.get() - queries, DIGIT_PRODUCT_CALLS.get() - calls);
}
