//! Independent bin-FHE overrides and host staging with opaque storage.
use crate::hal_impl::delegating_backend::BinFheOverrideFFT64 as OverrideBackend;
use crate::hal_impl::delegating_backend::take_declarations;
use poulpy_bin_fhe::{api::*, blind_rotation::*, oep::*, reference::blind_rotation::BlindRotationExecuteReference};
use poulpy_bin_fhe::{
    bdd_arithmetic::{BitSize, FheUint, GetBitCircuitInfo, GetGGSWBit, encode_word_host},
    circuit_bootstrapping::CircuitBootstrappingKeyInfos,
    reference::bdd::{BDDCircuitExecuteReference, for_each_word_bit},
    test_suite::bdd_arithmetic::{
        TestContext, test_fhe_uint_encrypt_sk_rejects_degree, test_fhe_uint_from_fhe_uint_prepared,
        test_fhe_uint_prepared_encrypt_sk_rejects_degree,
    },
    test_suite::parity::lifecycle::test_lifecycle_parity,
};
use poulpy_bin_fhe::{
    encoding::UnsignedInteger,
    layouts::{BDDKeyHelper, BDDKeyInfos, CircuitBootstrappingPlan, FheUintPrepared},
    reference::bdd::FheUintPrepareReference,
};
use poulpy_core::test_suite::assert_refuses_before_scratch;
use poulpy_core::{layouts::*, reference::keyswitching::GLWEKeyswitchReference};
use poulpy_hal::AlignedBuf;
use poulpy_hal::{api::*, layouts::*, oep::HalModuleImpl};
use std::{cell::Cell, marker::PhantomData, ptr::NonNull};

crate::impl_sampling_host!(OverrideBackend, fft64);
poulpy_core::impl_conversion_reference_full!(OverrideBackend);
poulpy_core::impl_ggsw_conversion_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_decompression_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_decryption_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_encryption_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_preparation_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_secret_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_ggsw_rotate_derived_full!(OverrideBackend);
poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(OverrideBackend);
poulpy_core::impl_glwe_mul_plain_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_add_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_sub_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_negate_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_zero_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_rotate_reference_full!(OverrideBackend);
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(OverrideBackend);
poulpy_core::impl_glwe_shift_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_normalize_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_factored_evaluation_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_gglwe_external_product_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_gglwe_keyswitch_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_ggsw_external_product_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_ggsw_keyswitch_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_automorphism_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_external_product_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_pack_derived_full!(OverrideBackend);
poulpy_core::impl_glwe_trace_derived_full!(OverrideBackend, Standard);
poulpy_core::impl_glwe_linear_transformation_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_lwe_keyswitch_reference_full!(OverrideBackend);
poulpy_core::impl_lwe_key_encryption_reference_full!(OverrideBackend);
poulpy_core::impl_lwe_key_preparation_derived_full!(OverrideBackend);
poulpy_core::impl_lwe_key_decompression_derived_full!(OverrideBackend);
poulpy_core::impl_glwe_tensoring_reference_full!(OverrideBackend, Standard);
poulpy_core::impl_gglwe_product_digits_strided_reference_full!(OverrideBackend, Standard);
const COPY_PER_LIMB: usize = 4096;
fn copy_override_bytes<R: GLWEInfos, A: GLWEInfos>(res: &R, source: &A) -> usize {
    // Non-monotonic source costs detect queries that substitute a supposedly
    // worst-case precision or ignore the source layout altogether.
    COPY_PER_LIMB * res.max_size()
        + usize::from(source.max_size() == 5) * 65_536
        + usize::from(source.base2k().as_usize() == 10) * 32_768
}
unsafe impl poulpy_core::oep::GLWECopyImpl<Standard> for OverrideBackend {
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(module: &Module<Self>, res: &R, a: &A) -> usize {
        use poulpy_core::reference::operations::GLWECopyReference;
        copy_override_bytes(res, a) + GLWECopyReference::<Self, Standard>::glwe_copy_tmp_bytes_reference(module, res, a)
    }
    fn glwe_copy<R: GLWEToBackendMut<Self, Standard>, A: GLWEToBackendRef<Self, Standard>>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        use poulpy_core::reference::operations::GLWECopyReference;
        let bytes = copy_override_bytes(&res.to_backend_mut(), &a.to_backend_ref());
        let (mut marker, mut rest) = scratch.borrow().take_region(bytes);
        Self::copy_host_to_view(&mut marker, &vec![0x39; bytes]);
        module.glwe_copy_reference(res, a, &mut rest);
        assert!(marker.iter().all(|&x| x == 0x39));
    }
    fn glwe_extract_int_tmp_bytes(module: &Module<Self>) -> usize {
        use poulpy_core::reference::operations::GLWECopyReference;
        GLWECopyReference::<Self, Standard>::glwe_extract_int_tmp_bytes_reference(module)
    }
    fn glwe_extract_int<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        a_k: TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + IntPolyInfos,
        A: GLWEToBackendRef<Self, Standard>,
    {
        use poulpy_core::reference::operations::GLWECopyReference;
        module.glwe_extract_int_reference(res, a, a_k, scratch)
    }
}
const KEYSWITCH_PER_LIMB: usize = 4096;
/// A key switch whose workspace grows with the source's allocated capacity, as the contract allows.
unsafe impl poulpy_core::oep::GLWEKeyswitchImpl<Standard> for OverrideBackend {
    fn glwe_keyswitch_tmp_bytes<R: GLWEInfos, A: GLWEInfos, B: GGLWEInfos>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        key_infos: &B,
    ) -> usize {
        KEYSWITCH_PER_LIMB * a_infos.max_size()
            + GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_tmp_bytes_reference(module, res_infos, a_infos, key_infos)
    }

    fn glwe_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        key: &prepared::GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos,
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos,
    {
        let bytes = KEYSWITCH_PER_LIMB * a.max_size();
        let (mut marker, mut rest) = scratch.borrow().take_region(bytes);
        Self::copy_host_to_view(&mut marker, &vec![0x3a; bytes]);
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_reference(module, res, a, key, &mut rest);
        assert!(marker.iter().all(|&x| x == 0x3a));
    }

    fn glwe_keyswitch_assign<R>(
        module: &Module<Self>,
        res: &mut R,
        key: &prepared::GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos,
    {
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_assign_reference(module, res, key, scratch)
    }

    fn glwe_keyswitch_dft_tmp_bytes<A: GLWEInfos, K: GGLWEInfos>(
        module: &Module<Self>,
        res_size: usize,
        a_infos: &A,
        key_infos: &K,
    ) -> usize {
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_dft_tmp_bytes_reference(module, res_size, a_infos, key_infos)
    }

    fn glwe_keyswitch_dft_add_tmp_bytes<A: GLWEInfos, K: GGLWEInfos>(
        module: &Module<Self>,
        res_size: usize,
        a_infos: &A,
        key_infos: &K,
    ) -> usize {
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_dft_add_tmp_bytes_reference(module, res_size, a_infos, key_infos)
    }

    fn glwe_keyswitch_dft_add<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &A,
        key: &prepared::GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos,
    {
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_dft_add_reference(module, res, a, key, scratch)
    }

    fn glwe_keyswitch_dft<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &A,
        key: &prepared::GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos,
    {
        GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_dft_reference(module, res, a, key, scratch)
    }
}

#[test]
fn capacity_sensitive_keyswitch_is_covered_by_the_extraction_budget() {
    use poulpy_bin_fhe::bdd_arithmetic::FheUint;
    use poulpy_core::{GLWESwitchingKeyPreparedFactory, GLWEToLWEKeyPreparedFactory};

    let module = Module::<OverrideBackend>::new(32);
    let ks_layout = GLWESwitchingKeyLayout {
        n: 32usize.into(),
        base2k: 12usize.into(),
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
        dnum: 1usize.into(),
        k_aux: 12usize.into(),
        k_digit: 12usize.into(),
        k_offset: 0usize.into(),
    };
    let ks_glwe = module.glwe_switching_key_prepared_alloc_from_infos(&ks_layout);
    let ks_lwe = module.glwe_to_lwe_key_prepared_alloc_from_infos(&ks_layout);
    let ks_glwe = prepared::GGLWEPreparedToBackendRef::to_backend_ref(&ks_glwe);
    let ks_lwe = prepared::GGLWEPreparedToBackendRef::to_backend_ref(&ks_lwe);
    // Three limbs, narrowed to the one limb the keys decompose: the view keeps all three.
    let a = FheUint::<_, u8, i64>::alloc(&module, 12usize.into(), 36usize.into(), 1usize.into());
    let mut lwe = module.lwe_alloc_from_infos(&LWELayout {
        n: 32usize.into(),
        base2k: 12usize.into(),
        k: 12usize.into(),
    });
    for ks_glwe in [Some(&ks_glwe), None] {
        let bytes = FheUint::<poulpy_hal::AlignedBuf, u8, i64>::get_bit_lwe_tmp_bytes(&module, &lwe, &a, ks_glwe, &ks_lwe);
        poulpy_core::test_suite::with_scratch::<OverrideBackend, _>(bytes, |s| {
            a.get_bit_lwe(&module, 0, &mut lwe, ks_glwe, &ks_lwe, s)
        });
    }
}

thread_local! {
    static PROJECTIONS: Cell<usize> = const { Cell::new(0) };
    static MONOMIALS: Cell<usize> = const { Cell::new(0) };
}

impl BlindRotationDeclare for OverrideBackend {
    fn declare_coefficient(
        _: &Module<Self>,
        dst: &mut ScalarZnxBackendMut<'_, Self>,
        src: &ScalarZnxBackendRef<'_, Self>,
        index: usize,
    ) {
        assert_eq!(dst.at(0, 0)[0], src.at(0, 0)[index]);
        assert!(dst.at(0, 0)[1..].iter().all(|&x| x == 0));
        PROJECTIONS.set(PROJECTIONS.get() + 1);
    }

    fn declare_monomial(module: &Module<Self>, dst: &mut ScalarZnxBackendMut<'_, Self>, power: usize) {
        let n = module.n();
        assert_eq!(power, MONOMIALS.get() % (2 * n));
        for (i, &word) in dst.at(0, 0).iter().enumerate() {
            let sign = if power < n { 1 } else { -1 };
            assert_eq!(word, if i == power % n { sign } else { 0 });
        }
        MONOMIALS.set(MONOMIALS.get() + 1);
    }
}

#[test]
fn blind_rotation_declares_each_projection_only_after_preflight() {
    use poulpy_bin_fhe::test_suite::{
        blind_rotation::key_encryption::*, parity::blind_rotation::test_blind_rotation_key_lifecycle,
    };

    let module = Module::<OverrideBackend>::new(64);
    PROJECTIONS.set(0);
    test_blind_rotation_key_encrypt_sk_rejects_secret_shape(&module);
    test_blind_rotation_key_compressed_encrypt_sk_rejects_secret_shape(&module);
    assert_eq!(PROJECTIONS.get(), 0);
    test_blind_rotation_key_lifecycle(&module);
    // Four distributions, four rows, both formats, selected and reference bodies.
    assert_eq!(PROJECTIONS.get(), 4 * 4 * 2 * 2);
}

poulpy_bin_fhe::impl_blind_rotation_key_encrypt_sk_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_blind_rotation_key_compressed_encrypt_sk_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_blind_rotation_key_decompress_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_lookup_table_factory_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_circuit_bootstrapping_key_encrypt_sk_reference_full!(OverrideBackend, CGGI);
poulpy_bin_fhe::impl_circuit_bootstrapping_key_prepared_factory_reference_full!(OverrideBackend, CGGI);
// Make the selected circuit bound dominate packing, even for one-word circuits.
const BDD_WORKER_EXTRA: usize = 1 << 16;
thread_local! { static UNARY_CIRCUIT_QUERIES: Cell<usize> = const { Cell::new(0) }; }

unsafe impl BDDCircuitExecuteImpl for OverrideBackend {
    fn bdd_circuit_execute_tmp_bytes<R: GLWEInfos, G: GGSWInfos>(
        module: &Module<Self>,
        state_size: usize,
        res: &R,
        selector: &G,
    ) -> usize {
        module
            .bdd_circuit_execute_tmp_bytes_reference(state_size, res, selector)
            .checked_add(2 * BDD_WORKER_EXTRA)
            .unwrap()
    }

    fn bdd_circuit_execute_circuit_tmp_bytes<R: GLWEInfos, G: GGSWInfos, C: GetBitCircuitInfo>(
        module: &Module<Self>,
        res: &R,
        selector: &G,
        circuit: &C,
    ) -> usize {
        if circuit.input_size() == circuit.output_size() {
            UNARY_CIRCUIT_QUERIES.set(UNARY_CIRCUIT_QUERIES.get() + 1);
        }
        module
            .bdd_circuit_execute_tmp_bytes_reference(circuit.max_state_size(), res, selector)
            .checked_add(BDD_WORKER_EXTRA)
            .unwrap()
    }

    fn bdd_circuit_execute_multi_thread<C, G, O>(
        module: &Module<Self>,
        threads: usize,
        out: &mut [O],
        inputs: &G,
        circuit: &C,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        G: GetGGSWBit<Self> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<Self> + GLWEInfos + Send,
    {
        let extra = if circuit.output_size() == 0 { 0 } else { BDD_WORKER_EXTRA };
        let (_, mut rest) = scratch.borrow().split_at(extra);
        module.bdd_circuit_execute_multi_thread_reference(threads, out, inputs, circuit, &mut rest);
    }
}

#[test]
fn test_bdd_word_scratch_includes_circuit_override() {
    UNARY_CIRCUIT_QUERIES.set(0);
    test_lifecycle_parity(&Module::<crate::FFT64Portable>::new(64), &Module::<OverrideBackend>::new(64));
    assert!(UNARY_CIRCUIT_QUERIES.get() > 0);
}

poulpy_bin_fhe::impl_glwe_cmux_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_ggsw_blind_rotation_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_glwe_blind_rotation_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_glwe_blind_selection_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_glwe_blind_retrieval_derived_full!(OverrideBackend);
poulpy_bin_fhe::impl_bdd_circuit_execute_1w_to_1w_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_bdd_circuit_execute_2w_to_1w_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_fhe_uint_prepared_encrypt_sk_reference_full!(OverrideBackend);

// Five selectors are an intermediate batch of both byte division schedules.
const PARTIAL_BATCH_EXTRA: usize = 1 << 20;

fn batch_extra(count: usize) -> usize {
    if count == 5 { PARTIAL_BATCH_EXTRA } else { 0 }
}
unsafe impl FheUintPrepareImpl<CGGI> for OverrideBackend {
    fn fhe_uint_prepare_tmp_bytes<R: GGSWInfos, A: GLWEInfos, B: BDDKeyInfos>(
        module: &Module<Self>,
        block: usize,
        extension: usize,
        res: &R,
        bits: &A,
        key: &B,
    ) -> usize {
        module.fhe_uint_prepare_tmp_bytes_reference(block, extension, res, bits, key) + PARTIAL_BATCH_EXTRA
    }

    fn fhe_uint_prepare_custom_multi_thread_tmp_bytes<R: GGSWInfos, A: GLWEInfos, B: BDDKeyInfos>(
        module: &Module<Self>,
        threads: usize,
        count: usize,
        block: usize,
        res: &R,
        bits: &A,
        key: &B,
    ) -> usize {
        let workers = poulpy_hal::execution::worker_count::<Self::TaskExecutor>(threads, count);
        if workers == 0 {
            return 0;
        }
        let bytes = module.fhe_uint_prepare_tmp_bytes_reference(block, 1, res, bits, key);
        workers * bytes + batch_extra(count)
    }

    fn fhe_uint_prepare_custom_multi_thread<K, T: UnsignedInteger>(
        module: &Module<Self>,
        threads: usize,
        res: &mut FheUintPrepared<Self::OwnedBuf, T, Self>,
        bits: &FheUint<Self::OwnedBuf, T, i64>,
        start: usize,
        count: usize,
        plan: Option<&CircuitBootstrappingPlan<Self::OwnedBuf>>,
        key: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        K: BDDKeyHelper<Self::OwnedBuf, CGGI, Self> + BDDKeyInfos,
    {
        let extra = batch_extra(count);
        let (_, mut work) = scratch.borrow().split_at(extra);
        module.fhe_uint_prepare_custom_multi_thread_reference(threads, res, bits, start, count, plan, key, &mut work)
    }
}

#[test]
fn division_budgets_the_largest_partial_preparation() {
    let ctx = TestContext::<CGGI, OverrideBackend>::new();
    poulpy_bin_fhe::test_suite::bdd_arithmetic::test_bdd_mul_div(&ctx, &[[21u8, 3, 63, 7, 7]]);
}
poulpy_bin_fhe::impl_bdd_key_encrypt_sk_reference_full!(OverrideBackend, CGGI);
poulpy_bin_fhe::impl_bdd_key_prepared_factory_reference_full!(OverrideBackend, CGGI);

thread_local! {
    static CSWAP_CALLS: Cell<usize> = const { Cell::new(0) };
    static CSWAP_QUERY_CALLS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GLWECswapImpl for OverrideBackend {
    fn glwe_cswap_assign_tmp_bytes<R: GLWEInfos, A: GLWEInfos, S: GGSWInfos>(
        module: &Module<Self>,
        res_a: &R,
        res_b: &A,
        selector: &S,
    ) -> usize {
        CSWAP_QUERY_CALLS.set(CSWAP_QUERY_CALLS.get() + 1);
        <Module<Self> as poulpy_bin_fhe::reference::bdd::GLWECswapReference<Self>>::glwe_cswap_assign_tmp_bytes_reference(
            module, res_a, res_b, selector,
        )
    }

    fn glwe_cswap_assign<A, B>(
        module: &Module<Self>,
        res_a: &mut A,
        res_b: &mut B,
        selector: &GGSWPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendMut<Self, Standard> + GLWEToBackendRef<Self, Standard> + GLWEInfos,
        B: GLWEToBackendMut<Self, Standard> + GLWEToBackendRef<Self, Standard> + GLWEInfos,
    {
        CSWAP_CALLS.set(CSWAP_CALLS.get() + 1);
        <Module<Self> as poulpy_bin_fhe::reference::bdd::GLWECswapReference<Self>>::glwe_cswap_assign_reference(
            module, res_a, res_b, selector, scratch,
        );
    }
}

#[test]
fn independent_cswap_override_coexists_with_bdd_reference_opt_ins() {
    CSWAP_CALLS.set(0);
    CSWAP_QUERY_CALLS.set(0);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_cswap_assign_parity(
        &Module::<crate::FFT64Portable>::new(32),
        &Module::<OverrideBackend>::new(32),
    );
    assert!(CSWAP_CALLS.get() > 0);
    assert_eq!(CSWAP_CALLS.get(), CSWAP_QUERY_CALLS.get());
}

thread_local! {
    static EXECUTION_CALLS: Cell<usize> = const { Cell::new(0) };
    static QUERY_CALLS: Cell<usize> = const { Cell::new(0) };
    static STAGING_CALLS: Cell<usize> = const { Cell::new(0) };
}
const EXTRA: usize = 256;
poulpy_bin_fhe::impl_blind_rotation_key_prepared_factory_reference_full!(OverrideBackend);
poulpy_bin_fhe::impl_blind_rotation_mod_switch_reference_full!(OverrideBackend);
unsafe impl BlindRotationExecuteImpl<CGGI> for OverrideBackend {
    fn blind_rotation_execute_tmp_bytes<G: GLWEInfos, K: BlindRotationKeyInfos>(
        module: &Module<Self>,
        block_size: usize,
        extension: usize,
        output: &G,
        key: &K,
    ) -> usize {
        QUERY_CALLS.set(QUERY_CALLS.get() + 1);
        EXTRA + module.blind_rotation_execute_tmp_bytes_reference(block_size, extension, output, key)
    }
    fn blind_rotation_execute<R: GLWEToBackendMut<Self, Standard> + GLWEInfos, L: LWEToBackendRef<Self, Standard> + LWEInfos>(
        module: &Module<Self>,
        res: &mut R,
        lwe: &L,
        lut: &LookupTable<Self::OwnedBuf, i64>,
        key: &BlindRotationKeyPrepared<Self::OwnedBuf, CGGI, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        EXECUTION_CALLS.set(EXECUTION_CALLS.get() + 1);
        assert_blind_rotation_execute(module, res, lwe, lut, key);
        let (mut marker, mut rest) = scratch.borrow().take_region(EXTRA);
        assert!(
            rest.available()
                >= module.blind_rotation_execute_tmp_bytes_reference(key.block_size(), lut.extension_factor(), res, key),
            "blind_rotation_execute: insufficient scratch"
        );
        Self::copy_host_to_view(&mut marker, &[0x5A; EXTRA]);
        module.blind_rotation_execute_reference(res, lwe, lut, key, &mut rest);
        let mut marker_after = [0u8; EXTRA];
        Self::copy_view_to_host(&Self::view_ref_mut(&marker), &mut marker_after);
        assert_eq!(marker_after, [0x5A; EXTRA]);
    }
}

#[test]
fn independent_blind_rotation_override_and_query_preserve_parity() {
    let reference = Module::<crate::FFT64Portable>::new(32);
    let tested = Module::<OverrideBackend>::new(32);
    EXECUTION_CALLS.set(0);
    QUERY_CALLS.set(0);
    poulpy_bin_fhe::test_suite::parity::blind_rotation::test_blind_rotation_parity(&reference, &tested);
    assert!(EXECUTION_CALLS.get() > 0);
    assert_eq!(EXECUTION_CALLS.get(), QUERY_CALLS.get());
    // Calling the reference query never calls the backend's selected query.
    let layout = BlindRotationKeyLayout {
        n_glwe: 32usize.into(),
        n_lwe: 4usize.into(),
        base2k: 12usize.into(),
        dnum: 2usize.into(),
        k_aux: 12usize.into(),
        rank: 1usize.into(),
    };
    let before = QUERY_CALLS.get();
    let plain = tested.blind_rotation_execute_tmp_bytes_reference(1, 1, &layout, &layout);
    assert_eq!(QUERY_CALLS.get(), before);
    assert_eq!(tested.blind_rotation_execute_tmp_bytes(1, 1, &layout, &layout), plain + EXTRA);
}

// Deliberately no AsRef/AsMut implementations: neither owned buffers nor views
// satisfy HostDataRef or HostDataMut. Access is possible only through transfers.
#[derive(Default, PartialEq, Eq)]
struct OpaqueOwned(poulpy_hal::AlignedBuf);
impl CopyToHost for OpaqueOwned {
    fn len_bytes(&self) -> usize {
        self.0.len()
    }
    fn copy_to_host(&self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.0);
    }
}
impl CopyFromHost for OpaqueOwned {
    fn len_bytes(&self) -> usize {
        self.0.len()
    }
    fn copy_from_host(&mut self, src: &[u8]) {
        self.0.copy_from_slice(src);
    }
}
#[derive(Default, PartialEq, Eq)]
struct OpaqueRef<'a>(&'a [u8]);
#[derive(Default, PartialEq, Eq)]
struct OpaqueMut<'a>(&'a mut [u8]);
// Model a device backend whose context borrows an external environment.
#[derive(Default, PartialEq, Eq)]
struct OpaqueBackend<'env>(PhantomData<&'env ()>);
impl<'env> OpaqueBackend<'env> {
    fn module(_environment: &'env ()) -> Module<Self> {
        Module::new(32)
    }
}
impl Backend for OpaqueBackend<'_> {
    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type ZnxWord = i64;
    type BigWord = i64;
    type DftWord = f64;
    type OwnedBuf = OpaqueOwned;
    type BufRef<'a>
        = OpaqueRef<'a>
    where
        Self: 'a;
    type BufMut<'a>
        = OpaqueMut<'a>
    where
        Self: 'a;
    type Handle = ();
    type Location = Device;

    fn source(_module: &Module<Self>, prng: poulpy_hal::prng::PRNGId, seed: [u8; 32]) -> poulpy_hal::source::Source {
        crate::source_under(prng, seed)
    }
    fn alloc_bytes(len: usize) -> Self::OwnedBuf {
        OpaqueOwned(poulpy_hal::alloc_aligned(len))
    }
    fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf {
        OpaqueOwned(poulpy_hal::AlignedBuf::from(bytes))
    }
    fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8> {
        buf.0.to_vec()
    }
    fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]) {
        dst.copy_from_slice(&buf.0[..dst.len()]);
    }
    fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]) {
        buf.0[..src.len()].copy_from_slice(src);
        buf.0[src.len()..].fill(0);
    }
    fn copy_view_to_host(buf: &OpaqueRef<'_>, dst: &mut [u8]) {
        dst.copy_from_slice(&buf.0[..dst.len()]);
    }
    fn copy_host_to_view(buf: &mut OpaqueMut<'_>, src: &[u8]) {
        buf.0[..src.len()].copy_from_slice(src);
        buf.0[src.len()..].fill(0);
    }
    fn wipe_view(buf: &mut OpaqueMut<'_>) {
        poulpy_hal::wipe_bytes(buf.0);
    }
    fn len_bytes(buf: &Self::OwnedBuf) -> usize {
        buf.0.len()
    }
    fn len_bytes_ref(buf: &OpaqueRef<'_>) -> usize {
        buf.0.len()
    }
    fn len_bytes_mut(buf: &OpaqueMut<'_>) -> usize {
        buf.0.len()
    }
    fn view(buf: &Self::OwnedBuf) -> OpaqueRef<'_> {
        OpaqueRef(&buf.0)
    }
    fn view_mut(buf: &mut Self::OwnedBuf) -> OpaqueMut<'_> {
        OpaqueMut(&mut buf.0)
    }
    fn view_ref<'a, 'b>(buf: &'a Self::BufRef<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        OpaqueRef(buf.0)
    }
    fn view_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        OpaqueRef(buf.0)
    }
    fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        OpaqueMut(buf.0)
    }
    fn region(buf: &Self::OwnedBuf, offset: usize, len: usize) -> OpaqueRef<'_> {
        OpaqueRef(&buf.0[offset..offset + len])
    }
    fn region_mut(buf: &mut Self::OwnedBuf, offset: usize, len: usize) -> OpaqueMut<'_> {
        OpaqueMut(buf.0.region_mut(offset, len))
    }
    fn region_ref<'a, 'b>(buf: &'a Self::BufRef<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        OpaqueRef(&buf.0[offset..offset + len])
    }
    fn region_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        OpaqueRef(&buf.0[offset..offset + len])
    }
    fn region_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        OpaqueMut(&mut buf.0[offset..offset + len])
    }
    unsafe fn destroy(_: NonNull<()>) {}
}
thread_local! { static SYNCHRONIZE_CALLS: Cell<usize> = const { Cell::new(0) }; }
unsafe impl HalModuleImpl for OpaqueBackend<'_> {
    fn new(n: u64) -> Module<Self> {
        unsafe { Module::from_nonnull(NonNull::dangling(), n) }
    }
    fn synchronize(_: &Module<Self>) {
        SYNCHRONIZE_CALLS.set(SYNCHRONIZE_CALLS.get() + 1);
    }
}
unsafe impl BlindRotationModSwitchImpl for OpaqueBackend<'_> {
    fn blind_rotation_mod_switch<L: LWEToBackendRef<Self, Standard> + LWEInfos>(
        module: &Module<Self>,
        modulus: usize,
        direction: LookUpTableRotationDirection,
        res: &mut [i64],
        lwe: &L,
    ) {
        STAGING_CALLS.set(STAGING_CALLS.get() + 1);
        <Module<Self> as poulpy_bin_fhe::reference::blind_rotation::BlindRotationModSwitchReference<Self>>::blind_rotation_mod_switch_reference(
            module, modulus, direction, res, lwe,
        );
    }
}

// This compile-time contract is deliberately generic over a borrowed backend's
// lifetime. It checks dispatch and reference bodies without requiring a second
// arithmetic implementation: restoring a `'static` bound makes it fail to compile.
const _: () = {
    use poulpy_bin_fhe::{bdd_arithmetic::GetGGSWBit, reference::bdd::*};
    use poulpy_core::*;
    use std::collections::HashMap;

    #[allow(dead_code)]
    fn bdd_accepts_borrowed_backend<'env, K: GetGGSWBit<OpaqueBackend<'env>>>(
        module: &Module<OpaqueBackend<'env>>,
        res: &mut GLWE<OpaqueOwned, i64>,
        input: &GLWE<OpaqueOwned, i64>,
        selector: &GGSWPrepared<OpaqueOwned, OpaqueBackend<'env>>,
        value: &K,
        scratch: &mut ScratchArena<'_, OpaqueBackend<'env>>,
    ) where
        OpaqueBackend<'env>:
            Backend<ZnxWord = i64, OwnedBuf = OpaqueOwned> + GLWECmuxImpl + GLWEBlindRotationImpl + GLWEBlindSelectionImpl<u8>,
        Module<OpaqueBackend<'env>>: GLWEExternalProductDft<OpaqueBackend<'env>>
            + GLWECopy<OpaqueBackend<'env>>
            + GLWESub<OpaqueBackend<'env>>
            + GLWEZero<OpaqueBackend<'env>>
            + GLWERotate<OpaqueBackend<'env>>
            + GLWENormalize<OpaqueBackend<'env>>
            + VecZnxBigAddSmallAssign<OpaqueBackend<'env>>
            + VecZnxBigBytesOf
            + VecZnxDftBytesOf
            + VecZnxIdftApply<OpaqueBackend<'env>>
            + VecZnxIdftApplyTmpBytes
            + VecZnxBigNormalize<OpaqueBackend<'env>>
            + VecZnxBigNormalizeTmpBytes,
    {
        let selector = selector.to_backend_ref();
        module.glwe_cmux_tmp_bytes(res, input, &selector);
        module.glwe_cmux(res, input, input, &selector, scratch);
        module.glwe_cmux_assign(res, input, &selector, scratch);
        module.glwe_cmux_neg_assign(res, input, &selector, scratch);
        module.glwe_cmux_tmp_bytes_reference(res, input, &selector);
        module.glwe_cmux_reference(res, input, input, &selector, scratch);
        module.glwe_cmux_assign_reference(res, input, &selector, scratch);
        module.glwe_cmux_neg_assign_reference(res, input, &selector, scratch);

        module.glwe_blind_rotation_tmp_bytes(res, input, &selector);
        module.glwe_blind_rotation(true, 0, 1, 0, res, input, value, scratch);
        module.glwe_blind_rotation_assign(true, 0, 1, 0, res, value, scratch);
        module.glwe_blind_rotation_tmp_bytes_reference(res, input, &selector);
        module.glwe_blind_rotation_reference(true, 0, 1, 0, res, input, value, scratch);
        module.glwe_blind_rotation_assign_reference(true, 0, 1, 0, res, value, scratch);

        let input_infos = [input.glwe_layout()];
        GLWEBlindSelection::<u8, _>::glwe_blind_selection_tmp_bytes(module, res, &input_infos, &selector);
        GLWEBlindSelection::<u8, _>::glwe_blind_selection::<_, GLWE<OpaqueOwned, i64>, _>(
            module,
            0,
            1,
            res,
            HashMap::new(),
            value,
            scratch,
        );
        GLWEBlindSelectionReference::<u8, _>::glwe_blind_selection_tmp_bytes_reference(module, res, &input_infos, &selector);
        GLWEBlindSelectionReference::<u8, _>::glwe_blind_selection_reference::<_, GLWE<OpaqueOwned, i64>, _>(
            module,
            0,
            1,
            res,
            HashMap::new(),
            value,
            scratch,
        );
    }
};

#[test]
fn modulus_switch_accepts_opaque_storage_and_dispatches_override() {
    fn requires_parity_backend<B: poulpy_bin_fhe::test_suite::parity::ParityBackend>(_: &Module<B>) {}
    let environment = ();
    let module = OpaqueBackend::module(&environment);
    requires_parity_backend(&module);
    let layout = LWELayout {
        n: 4usize.into(),
        base2k: 4usize.into(),
        k: 12usize.into(),
    };
    let mut lwe = module.lwe_alloc_from_infos(&layout);
    let body = [1i64, 7, -1].into_iter().flat_map(i64::to_ne_bytes).collect::<Vec<_>>();
    let mask = [0i64, 1, -1, 2, 0, -8, 7, -2, 1, -1, 0, 0]
        .into_iter()
        .flat_map(i64::to_ne_bytes)
        .collect::<Vec<_>>();
    OpaqueBackend::copy_from_host(lwe.body_mut().data_mut(), &body);
    OpaqueBackend::copy_from_host(lwe.mask_mut().data_mut(), &mask);
    STAGING_CALLS.set(0);
    for direction in [LookUpTableRotationDirection::Left, LookUpTableRotationDirection::Right] {
        let mut expected = [0i64; 5];
        let mut actual = [0i64; 5];
        <Module<OpaqueBackend<'_>> as poulpy_bin_fhe::reference::blind_rotation::BlindRotationModSwitchReference<
            OpaqueBackend<'_>,
        >>::blind_rotation_mod_switch_reference(&module, 64, direction, &mut expected, &lwe);
        module.blind_rotation_mod_switch(64, direction, &mut actual, &lwe);
        assert_eq!(actual, expected);
    }
    assert_eq!(STAGING_CALLS.get(), 2);
}

#[test]
fn constituent_copy_override_is_covered_by_scheme_budgets() {
    let reference = Module::<crate::FFT64Portable>::new(32);
    let tested = Module::<OverrideBackend>::new(32);
    poulpy_bin_fhe::test_suite::parity::circuit_bootstrapping::test_circuit_bootstrapping_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_cmux_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_cswap_assign_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_blind_rotation_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_blind_selection_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_blind_retrieval_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_glwe_blind_retriever_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_bdd_circuit_execute_parity(&reference, &tested);
    poulpy_bin_fhe::test_suite::parity::bdd::test_ggsw_blind_rotation_parity(&reference, &tested);
}

#[test]
fn blind_rotation_rejects_invalid_shapes_before_writes() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let module = Module::<crate::FFT64Portable>::new(32);
    let layout = BlindRotationKeyLayout {
        n_glwe: 32usize.into(),
        n_lwe: 4usize.into(),
        base2k: 12usize.into(),
        dnum: 2usize.into(),
        k_aux: 12usize.into(),
        rank: 1usize.into(),
    };
    let mut key = module.blind_rotation_key_prepared_alloc_from_infos(&layout);
    key.set_distribution(poulpy_core::Distribution::ZERO);
    let mut output = module.glwe_alloc_from_infos(&layout);
    output.data_mut().data_mut().fill(0x55);
    let before = output.data().clone();
    let lut_layout = LookUpTableLayout {
        n: 32usize.into(),
        extension_factor: 1,
        k: 12usize.into(),
        base2k: 12usize.into(),
    };
    let lut = LookupTable::alloc(&module, &lut_layout);
    for (n_lwe, distribution) in [
        (8usize, poulpy_core::Distribution::ZERO),
        (4, poulpy_core::Distribution::BinaryBlock(3)),
    ] {
        let lwe = module.lwe_alloc_from_infos(&LWELayout {
            n: n_lwe.into(),
            base2k: 12usize.into(),
            k: 24usize.into(),
        });
        key.set_distribution(distribution);
        let mut scratch =
            ScratchOwned::<crate::FFT64Portable>::alloc(module.blind_rotation_execute_tmp_bytes(1, 1, &layout, &layout));
        assert!(
            catch_unwind(AssertUnwindSafe(|| module.blind_rotation_execute(
                &mut output,
                &lwe,
                &lut,
                &key,
                &mut scratch.borrow()
            )))
            .is_err()
        );
        assert_eq!(output.data(), &before, "invalid shape mutated output");
    }
}

const CIRCUIT_EXTRA: usize = 4096;
thread_local! { static PREPARED_CIRCUIT_CALLS: Cell<usize> = const { Cell::new(0) }; }
unsafe impl CircuitBootstrappingExecuteImpl<CGGI> for OverrideBackend {
    fn circuit_bootstrapping_prepare_to_constant<R: GGSWInfos>(
        module: &Module<Self>,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingKeyPrepared<Self::OwnedBuf, CGGI, Self>,
    ) -> poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingPlan<Self::OwnedBuf> {
        <Module<Self> as poulpy_bin_fhe::reference::circuit_bootstrapping::CircuitBootstrappingExecuteReference<CGGI, Self>>::circuit_bootstrapping_prepare_to_constant_reference(
            module,
            log_domain,
            extension_factor,
            res_infos,
            key,
        )
    }
    fn circuit_bootstrapping_prepare_to_exponent<R: GGSWInfos>(
        module: &Module<Self>,
        log_gap_out: usize,
        log_domain: usize,
        extension_factor: usize,
        res_infos: &R,
        key: &poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingKeyPrepared<Self::OwnedBuf, CGGI, Self>,
    ) -> poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingPlan<Self::OwnedBuf> {
        <Module<Self> as poulpy_bin_fhe::reference::circuit_bootstrapping::CircuitBootstrappingExecuteReference<CGGI, Self>>::circuit_bootstrapping_prepare_to_exponent_reference(
            module,
            log_gap_out,
            log_domain,
            extension_factor,
            res_infos,
            key,
        )
    }
    fn circuit_bootstrapping_execute_prepared_tmp_bytes<
        A: poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingKeyInfos,
    >(
        module: &Module<Self>,
        plan: &poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingPlanLayout,
        key: &A,
    ) -> usize {
        CIRCUIT_EXTRA
            + <Module<Self> as poulpy_bin_fhe::reference::circuit_bootstrapping::CircuitBootstrappingExecuteReference<
                CGGI,
                Self,
            >>::circuit_bootstrapping_execute_prepared_tmp_bytes_reference(module, plan, key)
    }
    fn circuit_bootstrapping_execute_prepared<R, L>(
        module: &Module<Self>,
        res: &mut R,
        lwe: &L,
        plan: &poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingPlan<Self::OwnedBuf>,
        key: &poulpy_bin_fhe::circuit_bootstrapping::CircuitBootstrappingKeyPrepared<Self::OwnedBuf, CGGI, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GGSWToBackendMut<Self, Standard> + GGSWAtViewRef<Self, Standard> + GGSWAtViewMut<Self, Standard> + GGSWInfos,
        L: LWEToBackendRef<Self, Standard> + LWEInfos,
    {
        PREPARED_CIRCUIT_CALLS.set(PREPARED_CIRCUIT_CALLS.get() + 1);
        let (mut marker, mut remaining) = scratch.borrow().take_region(CIRCUIT_EXTRA);
        Self::copy_host_to_view(&mut marker, &[0x63; CIRCUIT_EXTRA]);
        <Module<Self> as poulpy_bin_fhe::reference::circuit_bootstrapping::CircuitBootstrappingExecuteReference<CGGI, Self>>::circuit_bootstrapping_execute_prepared_reference(
            module,
            res,
            lwe,
            plan,
            key,
            &mut remaining,
        );
        assert!(marker.iter().all(|&byte| byte == 0x63));
    }
}

#[test]
fn prepared_circuit_override_propagates_to_direct_scratch_queries() {
    PREPARED_CIRCUIT_CALLS.set(0);
    MONOMIALS.set(0);
    let tested = Module::<OverrideBackend>::new(64);
    poulpy_bin_fhe::test_suite::parity::circuit_bootstrapping::test_circuit_bootstrapping_parity(
        &Module::<crate::FFT64Portable>::new(64),
        &tested,
    );
    // Two block keys, each preparing all powers modulo 2N.
    assert_eq!(MONOMIALS.get(), 2 * 2 * tested.n());
    assert!(PREPARED_CIRCUIT_CALLS.get() > 0);
}

#[test]
fn word_and_plan_declarations_follow_successful_materialization() {
    let ctx = TestContext::<CGGI, OverrideBackend>::new();
    let module = &ctx.module;
    let layout = ctx.ggsw_infos();
    take_declarations();
    test_fhe_uint_encrypt_sk_rejects_degree(&ctx);
    test_fhe_uint_prepared_encrypt_sk_rejects_degree(&ctx);
    assert!(take_declarations().is_empty());

    test_fhe_uint_from_fhe_uint_prepared(&ctx);
    let mut expected = vec![EncodedRole::Plaintext; u32::BITS as usize];
    expected.push(EncodedRole::Constant);
    assert_eq!(take_declarations(), expected);

    let word = 0xa5u8;
    let pt = encode_word_host(module, layout.base2k, word);
    assert_eq!(FheUint::<AlignedBuf, u8, i64>::decode_plaintext_host(&pt), word);
    assert_eq!(take_declarations(), [EncodedRole::Plaintext]);
    for_each_word_bit(module, layout.base2k, word, |i, digit| {
        assert_eq!(take_declarations(), [EncodedRole::Plaintext]);
        assert_eq!(digit.at(0, 0)[0], i64::from((word >> i) & 1));
    });

    let key = ctx.bdd_key.parts().0;
    let mut output = module.ggsw_alloc_from_infos(&layout);
    let input = module.lwe_alloc_from_infos(&LWELayout {
        n: key.brk_infos().n_lwe,
        base2k: layout.base2k,
        k: layout.k(),
    });
    let bytes = module.circuit_bootstrapping_execute_to_constant_tmp_bytes(key.block_size(), 1, &layout, key);
    let full = (module.n() / layout.dnum.as_usize().next_power_of_two()).ilog2() as usize;
    assert_refuses_before_scratch::<OverrideBackend>(bytes, "LUT domain exceeds the available polynomial domain", |s| {
        key.execute_to_constant(module, full, 1, &mut output, &input, s)
    });
    assert!(take_declarations().is_empty());
    assert_refuses_before_scratch::<OverrideBackend>(bytes - 1, "insufficient circuit-bootstrapping scratch", |s| {
        key.execute_to_constant(module, 1, 1, &mut output, &input, s)
    });
    assert!(take_declarations().is_empty());
    let bytes = module.circuit_bootstrapping_execute_to_exponent_tmp_bytes(1, 1, key.block_size(), 1, &layout, key);
    assert_refuses_before_scratch::<OverrideBackend>(bytes - 1, "insufficient circuit-bootstrapping scratch", |s| {
        key.execute_to_exponent(module, 1, 1, 1, &mut output, &input, s)
    });
    assert!(take_declarations().is_empty());

    let mut plan = key.prepare_to_constant(module, 1, 2, &layout);
    assert_eq!(take_declarations(), [EncodedRole::Constant; 2]);
    plan.declare(module);
    assert_eq!(take_declarations(), [EncodedRole::Constant; 2]);
}

thread_local! {
    static LUT_SET_CALLS: Cell<usize> = const { Cell::new(0) };
    static LUT_ROTATE_CALLS: Cell<usize> = const { Cell::new(0) };
}

// The LUT override uses only storage transfers. OpaqueBackend has no
// polynomial arithmetic implementations or host-accessible buffer views.

fn opaque_lut_coefficients(lut: &LookupTable<OpaqueOwned, i64>) -> Vec<i64> {
    assert_eq!(lut.extension_factor(), 1);
    assert_eq!(lut.size(), 1);
    OpaqueBackend::to_host_bytes(lut.polynomials()[0].data().data())
        .chunks_exact(size_of::<i64>())
        .map(|word| i64::from_ne_bytes(word.try_into().unwrap()))
        .collect()
}

fn write_opaque_lut(lut: &mut LookupTable<OpaqueOwned, i64>, coefficients: &[i64]) {
    let bytes: Vec<u8> = coefficients.iter().flat_map(|word| word.to_ne_bytes()).collect();
    OpaqueBackend::copy_from_host(lut.polynomials_mut()[0].data_mut().data_mut(), &bytes);
}

fn rotate_opaque_lut(lut: &mut LookupTable<OpaqueOwned, i64>, k: i64) {
    let input = opaque_lut_coefficients(lut);
    let n = input.len();
    let mut output = vec![0; n];
    for (i, value) in input.into_iter().enumerate() {
        let index = (i as i64 + k).rem_euclid(2 * n as i64) as usize;
        output[index % n] = if index < n { value } else { -value };
    }
    write_opaque_lut(lut, &output);
}

unsafe impl LookupTableFactoryImpl for OpaqueBackend<'_> {
    fn lookup_table_set(module: &Module<Self>, k: usize, res: &mut LookupTable<Self::OwnedBuf, i64>, f: &[i64]) {
        // This independent test implementation supports one normalized limb.
        assert_eq!(res.extension_factor(), 1);
        assert_eq!(res.size(), 1);
        assert_eq!(res.n().as_usize(), module.n());
        assert_eq!(res.k().as_usize(), res.base2k().as_usize());
        assert!(!f.is_empty() && module.n().is_multiple_of(f.len()));
        let base2k = res.base2k().as_usize();
        assert!((1..=base2k).contains(&k));
        let scale = 1i64 << (base2k - k);
        let bound = 1i64 << (base2k - 1);
        let step = module.n() / f.len();
        let mut coefficients = vec![0; module.n()];
        for (chunk, value) in coefficients.chunks_mut(step).zip(f) {
            let encoded = value * scale;
            assert!((-bound..bound).contains(&encoded));
            chunk.fill(encoded);
        }
        LUT_SET_CALLS.set(LUT_SET_CALLS.get() + 1);
        write_opaque_lut(res, &coefficients);
        let drift = step / 2;
        rotate_opaque_lut(res, -(drift as i64));
        res.set_drift(drift);
    }

    fn lookup_table_rotate_assign(module: &Module<Self>, k: i64, res: &mut LookupTable<Self::OwnedBuf, i64>) {
        assert_eq!(res.n().as_usize(), module.n());
        LUT_ROTATE_CALLS.set(LUT_ROTATE_CALLS.get() + 1);
        rotate_opaque_lut(res, k);
    }
}

#[test]
fn compressed_key_allocation_is_direct_on_opaque_storage() {
    let environment = ();
    let module = OpaqueBackend::module(&environment);
    let layout = BlindRotationKeyLayout {
        n_glwe: 32usize.into(),
        n_lwe: 3usize.into(),
        base2k: 12usize.into(),
        dnum: 2usize.into(),
        k_aux: 12usize.into(),
        rank: 1usize.into(),
    };
    let direct = module.blind_rotation_key_compressed_alloc_from_infos(&layout);
    let wrapped = BlindRotationKeyCompressed::<poulpy_hal::AlignedBuf, CGGI, i64>::alloc(&module, &layout);
    for key in [&direct, &wrapped] {
        assert_eq!(key.keys().len(), layout.n_lwe.as_usize());
        assert_eq!(key.distribution(), poulpy_core::Distribution::NONE);
        for element in key.keys() {
            assert_eq!(element.n(), layout.n_glwe);
            assert_eq!(element.base2k(), layout.base2k);
            assert_eq!(element.dnum(), layout.dnum);
            assert_eq!(element.dsize(), layout.dsize());
            assert_eq!(element.k_aux(), layout.k_aux);
            assert_eq!(element.rank(), layout.rank);
        }
    }
}

#[test]
fn lookup_table_api_dispatches_without_reference_arithmetic_bounds() {
    LUT_SET_CALLS.set(0);
    LUT_ROTATE_CALLS.set(0);
    let environment = ();
    let module = OpaqueBackend::module(&environment);
    let layout = LookUpTableLayout {
        n: 32usize.into(),
        extension_factor: 1,
        k: 12usize.into(),
        base2k: 12usize.into(),
    };
    let mut direct = LookupTable::alloc(&module, &layout);
    let mut wrapped = LookupTable::alloc(&module, &layout);
    direct.set_rotation_direction(LookUpTableRotationDirection::Right);
    wrapped.set_rotation_direction(LookUpTableRotationDirection::Right);
    module.lookup_table_set(4, &mut direct, &[1, -1, 2, -2]);
    assert_eq!(LUT_SET_CALLS.get(), 1);
    wrapped.set(&module, 4, &[1, -1, 2, -2]);
    assert_eq!(LUT_SET_CALLS.get(), 2);
    let expected = [vec![256; 4], vec![-256; 8], vec![512; 8], vec![-512; 8], vec![-256; 4]].concat();
    for lut in [&direct, &wrapped] {
        assert_eq!(opaque_lut_coefficients(lut), expected);
        assert_eq!(lut.drift(), 4);
        assert!(matches!(lut.rotation_direction(), LookUpTableRotationDirection::Right));
    }
    module.lookup_table_rotate_assign(3, &mut direct);
    assert_eq!(LUT_ROTATE_CALLS.get(), 1);
    let rotated = [vec![256; 7], vec![-256; 8], vec![512; 8], vec![-512; 8], vec![-256; 1]].concat();
    assert_eq!(opaque_lut_coefficients(&direct), rotated);
    assert_eq!(opaque_lut_coefficients(&wrapped), expected);
    assert_eq!(direct.drift(), 4);
    assert!(matches!(direct.rotation_direction(), LookUpTableRotationDirection::Right));
}

unsafe impl poulpy_core::oep::GLWEExternalProductImpl<Standard> for OpaqueBackend<'static> {
    fn glwe_external_product_dft_tmp_bytes<R: GLWEInfos, A: GLWEInfos, B: GGSWInfos>(
        _: &Module<Self>,
        _: &R,
        _: &A,
        _: &B,
    ) -> usize {
        256
    }

    fn glwe_external_product_dft<'r, A: GLWEToBackendRef<Self, Standard>>(
        _: &Module<Self>,
        _: &mut VecZnxDftBackendMut<'r, Self, Standard>,
        _: &A,
        _: &GGSWPreparedBackendRef<'_, Self, Standard>,
        _: &mut ScratchArena<'_, Self>,
    ) {
        panic!("opaque DFT dispatch probe")
    }

    fn glwe_external_product_tmp_bytes<R: GLWEInfos, A: GLWEInfos, B: GGSWInfos>(_: &Module<Self>, _: &R, _: &A, _: &B) -> usize {
        panic!("unused public external product probe")
    }

    fn glwe_external_product<R: GLWEToBackendMut<Self, Standard> + GLWEInfos, A: GLWEToBackendRef<Self, Standard> + GLWEInfos>(
        _: &Module<Self>,
        _: &mut R,
        _: &A,
        _: &GGSWPreparedBackendRef<'_, Self, Standard>,
        _: &mut ScratchArena<'_, Self>,
    ) {
        panic!("unused public external product probe")
    }

    fn glwe_external_product_assign<R: GLWEToBackendMut<Self, Standard> + GLWEInfos>(
        _: &Module<Self>,
        _: &mut R,
        _: &GGSWPreparedBackendRef<'_, Self, Standard>,
        _: &mut ScratchArena<'_, Self>,
    ) {
        panic!("unused public external product probe")
    }
}

// Resolving dispatch must not require host access or contiguous DFT limbs.
const _: () = {
    #[allow(dead_code)]
    fn opaque_external_product_dft(
        module: &Module<OpaqueBackend<'static>>,
        res: &mut VecZnxDftBackendMut<'_, OpaqueBackend<'static>, Standard>,
        a: &GLWE<OpaqueOwned, i64, Standard>,
        key: &GGSWPreparedBackendRef<'_, OpaqueBackend<'static>>,
        scratch: &mut ScratchArena<'_, OpaqueBackend<'static>>,
    ) {
        use poulpy_core::GLWEExternalProductDft;
        module.glwe_external_product_dft(res, a, key, scratch);
    }
};

#[test]
fn synchronize_dispatches_to_the_backend_hook() {
    let module = Module::<OpaqueBackend<'static>>::new(32);
    SYNCHRONIZE_CALLS.set(0);
    module.synchronize();
    assert_eq!(SYNCHRONIZE_CALLS.get(), 1);
    // The default hook of a backend that completes each call is a no-op.
    Module::<crate::FFT64Portable>::new(32).synchronize();
    assert_eq!(SYNCHRONIZE_CALLS.get(), 1);
}

#[test]
fn external_product_dft_query_accepts_opaque_noncontiguous_backend() {
    let module = Module::<OpaqueBackend<'static>>::new(32);
    const { assert!(!<OpaqueBackend as Backend>::DFT_LIMBS_CONTIGUOUS) };
    let ct = GLWELayout {
        n: Degree(32),
        base2k: Base2K(16),
        k: TorusPrecision(32),
        rank: Rank(1),
    };
    let key = GGSWLayout {
        n: ct.n,
        base2k: ct.base2k,
        rank: ct.rank,
        k_aux: TorusPrecision(16),
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(ct.base2k),
    };
    assert_eq!(
        <poulpy_hal::layouts::Module<OpaqueBackend<'static>> as poulpy_core::GLWEExternalProductDft<
            OpaqueBackend<'static>,
            Standard,
        >>::glwe_external_product_dft_tmp_bytes(&module, &ct, &ct, &key),
        256
    );
}
