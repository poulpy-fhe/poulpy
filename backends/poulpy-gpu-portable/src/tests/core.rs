//! The upstream `poulpy-core` suites, with `NTT4x30Portable` as the comparison backend.

use poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};

type Gpu = crate::NTT4x30Gpu<super::Runtime>;

poulpy_core::core_parity_test_suite! {
    mod core_parity,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    // computes at the module degree, no sweep
    params = TestParams { size: 1 << 8, base2k: 52, n: 1 << 8 },
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        gglwe_keyswitch => poulpy_core::test_suite::parity::test_gglwe_keyswitch_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_extract_int => poulpy_core::test_suite::parity::test_glwe_extract_int_parity,
        glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
        glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
        glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
        gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
        gadget_conversion => poulpy_core::test_suite::parity::test_gadget_conversion_parity,
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
        glwe_eval_factored => poulpy_core::test_suite::parity::test_glwe_eval_factored_parity,
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
        preparation => poulpy_core::test_suite::parity::test_preparation_contract,
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
    }
}

// The products at a degree whose inverse transform takes two launches, where the products
// with the first inverse launch fused in run.
poulpy_core::core_parity_test_suite! {
    mod core_parity_n8192,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    params = TestParams { size: 1 << 13, base2k: 52, n: 1 << 13 },
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
    }
}

poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu
);

// Check the step hooks at a degree that selects the fused inverse.
poulpy_hal::backend_test_suite! {
    mod step_hook_refusals,
    backend = super::Gpu,
    params = TestParams { size: 1 << 13, base2k: 52, n: 1 << 13 },
    tests = {
        gglwe_product_fused_rejects_invalid_operands =>
            poulpy_core::test_suite::step_hooks::test_gglwe_product_fused_rejects_invalid_operands,
        gglwe_product_idft_normalize_rejects_invalid_operands =>
            poulpy_core::test_suite::step_hooks::test_gglwe_product_idft_normalize_rejects_invalid_operands,
        gglwe_products_idft_normalize_rejects_invalid_items =>
            poulpy_core::test_suite::step_hooks::test_gglwe_products_idft_normalize_rejects_invalid_items,
        gglwe_products_from_dft_rejects_invalid_items =>
            poulpy_core::test_suite::step_hooks::test_gglwe_products_from_dft_rejects_invalid_items,
        gglwe_gadget_dft_apply_from_dft_rejects_invalid_operands =>
            poulpy_core::test_suite::step_hooks::test_gglwe_gadget_dft_apply_from_dft_rejects_invalid_operands,
    }
}

/// Rank-one tensor on enough limbs for the convolution kernel to fold its accumulators several times per output.
#[test]
fn test_glwe_tensor_many_limbs() {
    use poulpy_core::{
        layouts::{Base2K, Degree, GLWELayout, Rank, TorusPrecision},
        test_suite::parity::test_glwe_tensor_parity_for_layout,
    };
    let layout = GLWELayout {
        n: Degree(1 << 10),
        base2k: Base2K(52),
        k: TorusPrecision(52 * 29 + 1),
        rank: Rank(1),
    };
    let comparison = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(u64::from(layout.n.0));
    let tested = Module::<Gpu>::new(u64::from(layout.n.0));
    test_glwe_tensor_parity_for_layout::<_, _, Standard>(&layout, &[0, 51], &comparison, &tested);
}

poulpy_cpu_portable::conjugate_invariant_core_test_suite!(
    conjugate_invariant_core,
    crate::tests::Gpu,
    reference = poulpy_cpu_portable::NTT4x30Portable,
    device_memory
);

/// The conjugate-invariant key switches at a degree whose inverse transform takes two launches,
/// where the products with the first inverse launch fused in run.
#[test]
fn conjugate_invariant_core_parity_n8192() {
    let n = 1 << 13;
    let reference = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(n as u64);
    let module = Module::<Gpu>::new(n as u64);
    let params = poulpy_hal::test_suite::TestParams { size: n, n, base2k: 10 };
    let shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: Some(vec![1, 2]),
        unaligned_digits: false,
    };
    poulpy_core::test_suite::parity::test_glwe_keyswitch_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
    poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
    poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
    poulpy_core::test_suite::parity::test_gglwe_product_fused_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
    poulpy_core::test_suite::parity::test_gglwe_products_sum_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
    poulpy_core::test_suite::parity::test_glwe_automorphism_parity::<_, _, ConjugateInvariant>(
        &params, &shapes, &reference, &module,
    );
}

#[cfg(feature = "enable-capture-tests")]
mod vhe {
    use super::*;

    /// The key switch on the capturing backend of the device, under taps that take nothing, the sums or the carries
    /// of its roundings, and into a trace of each kind: at a degree whose inverse transform is one launch, where the
    /// product step is its reference, and at one where the product runs the first launch of the inverse transform,
    /// where a witness is taken by the fused step of the device.
    #[test]
    fn glwe_keyswitch_captured_and_traced() {
        for log_n in [8, 14] {
            let module = Module::<Gpu>::new(1 << log_n);
            poulpy_core::test_suite::capture::test_glwe_keyswitch_captured::<Gpu, Standard>(&module, 50);
            poulpy_core::test_suite::vhe::test_glwe_keyswitch_traced::<Gpu, Standard>(&module, 50);
            poulpy_core::test_suite::capture::test_glwe_keyswitch_captured::<Gpu, ConjugateInvariant>(&module, 50);
            poulpy_core::test_suite::vhe::test_glwe_keyswitch_traced::<Gpu, ConjugateInvariant>(&module, 50);
        }
    }

    /// The refusals of the product step, at the degrees of
    /// [`glwe_keyswitch_captured_and_traced`]: by its reference and by the fused step of the device.
    #[test]
    fn gglwe_product_idft_normalize_captured_refusals() {
        use poulpy_core::test_suite::capture::test_gglwe_product_idft_normalize_captured_refusals as refusals;

        for log_n in [8, 14] {
            let module = Module::<Gpu>::new(1 << log_n);
            refusals::<Gpu, Standard>(&module, 50);
            refusals::<Gpu, ConjugateInvariant>(&module, 50);
        }
    }

    /// The launches and the device allocations of a key switch of rank 1 at degree `2^14`: plain, then under a trace
    /// that keeps values, carries and sums.
    fn traced_launches<BE>() -> [(u64, u64); 4]
    where
        BE: poulpy_core::capture::CaptureBase<Standard>,
        Module<BE>: poulpy_hal::api::ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + poulpy_core::layouts::ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + poulpy_core::GLWEKeyswitch<BE>
            + poulpy_core::api::GGLWEPreparedFactory<BE>
            + poulpy_core::GLWEFill<BE>
            + poulpy_hal::api::VecZnxBigAlloc<BE>,
        Module<poulpy_vhe::capture::Capturing<BE>>: poulpy_core::GLWEKeyswitch<poulpy_vhe::capture::Capturing<BE>>,
        poulpy_hal::layouts::ScratchOwned<BE>: poulpy_hal::api::ScratchOwnedAlloc<BE> + poulpy_hal::api::ScratchOwnedBorrow<BE>,
    {
        use poulpy_bench::core::params::switching_key_dnum_k_aux;
        use poulpy_core::{
            GLWEFill, GLWEKeyswitch,
            api::GGLWEPreparedFactory,
            capture::{Captured, captured_key},
            layouts::{
                Base2K, Degree, Dnum, GGLWEAlloc, GGLWELayout, GLWEAlloc, GLWELayout, Rank, TorusPrecision, k_digit_of,
                prepared::GGLWEPreparedToBackendRef,
            },
            test_suite::keys::fill_by_digit,
            vhe::glwe_keyswitch_circuit,
        };
        use poulpy_hal::{
            api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
            layouts::ScratchOwned,
            source::Source,
        };
        use poulpy_vhe::capture::Capturing;
        use poulpy_vhe::{
            capture::trace_run,
            layouts::{Circuit, Rounding, Trace},
        };
        let (n, base2k, k, dsize) = (1u32 << 14, 52u32, 324u32, 1u32);
        let glwe = GLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k),
            k: TorusPrecision(k),
            rank: Rank(1),
        };
        let (dnum, k_aux) = switching_key_dnum_k_aux(k, base2k, dsize);
        let key_infos = GGLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k),
            k_aux: TorusPrecision(k_aux),
            rank_in: Rank(1),
            rank_out: Rank(1),
            dnum: Dnum(dnum),
            k_digit: k_digit_of(base2k, dsize),
            k_offset: TorusPrecision(0),
            stride: 1,
        };
        let module: Module<BE> = Module::<BE>::new(n as u64);
        let captured: &Module<Capturing<BE>> = module.reinterpret::<Capturing<BE>>();
        let mut source: Source = captured.source([0u8; 32]);
        let mut ct_in = module.glwe_alloc_from_infos(&glwe);
        let mut ct_out = module.glwe_alloc_from_infos(&glwe);
        let mut key_coeffs = module.gglwe_alloc_from_infos(&key_infos);
        module.glwe_fill_from_source(&mut ct_in, &mut source);
        fill_by_digit(&module, &mut key_coeffs, 1, &mut source);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .gglwe_prepare_tmp_bytes(&key_infos)
                .max(captured.glwe_keyswitch_tmp_bytes(&glwe, &glwe, &key_infos)),
        );
        let mut key = module.gglwe_prepared_alloc_from_infos(&key_infos);
        module.gglwe_prepare(&mut key, &key_coeffs, &mut scratch.borrow());
        let circuit: Circuit<Standard> = glwe_keyswitch_circuit(&glwe, &glwe, &key_infos, key_infos.k_digit, false);
        let rounds: Vec<Option<usize>> = (0..=1).map(Some).collect();
        let mut traces: [Trace<BE, Standard>; 3] =
            [Rounding::Values, Rounding::Carry, Rounding::Sum].map(|kept| Trace::alloc(&module, &circuit, kept));
        let mut counted = [(0, 0); 4];
        for (variant, counted) in counted.iter_mut().enumerate() {
            // The second run is counted: the first compiles kernels and sets buffers aside.
            for _ in 0..2 {
                crate::reset_launch_counters();
                match variant {
                    0 => module.glwe_keyswitch(&mut ct_out, &ct_in, &key.to_backend_ref(), &mut scratch.borrow()),
                    kept => trace_run(&module, &mut traces[kept - 1], &rounds, |captured| {
                        captured.glwe_keyswitch(
                            &mut Captured::new(&mut ct_out),
                            &Captured::new(&ct_in),
                            &captured_key(&key.to_backend_ref()),
                            &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                        )
                    }),
                }
                module.synchronize();
            }
            let counters = crate::launch_counters();
            *counted = (counters.launches, counters.allocations);
        }
        counted
    }

    /// A key switch that leaves a trace is the launches of the plain one, whatever the trace keeps: the fused step
    /// of the device takes the witness of each rounding, and the launch that normalizes writes it, the carry or the
    /// sum. None allocates on the device.
    #[test]
    fn a_traced_key_switch_is_the_launches_of_the_plain_one() {
        // The counters are those of the process: no other test launches meanwhile.
        let _exclusive = crate::runtime::access::exclusive();
        let [plain, values, carries, sums] = traced_launches::<Gpu>();
        assert_eq!(values, plain, "a trace of values");
        assert_eq!(carries, plain, "a trace of carries");
        assert_eq!(sums, plain, "a trace of sums");
        assert_eq!(plain.1, 0, "the plain key switch allocates on the device");
    }
}
