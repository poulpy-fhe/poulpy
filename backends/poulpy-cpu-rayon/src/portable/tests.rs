//! Conformance of the portable Rayon variants against their serial bases.

use poulpy_hal::{
    backend_test_suite, cross_backend_test_suite,
    layouts::{Module, Standard},
    test_suite::convolution::{
        test_convolution, test_convolution_add, test_convolution_by_const_add, test_convolution_pairwise, test_convolution_sum,
    },
};

use super::FFT64PortableRayon;

mod prng_parity {
    poulpy_cpu_oracle::oracle_prng_test_suite! {
        #[cfg(feature = "enable-poseidon2")] samples poulpy_cpu_portable::Poseidon2;
        test_prng_parity_fft64: crate::FFT64PortableRayon;
        test_prng_parity_ntt4x30: crate::NTT4x30PortableRayon;
    }
}

// The size crosses the parallel-work floors of the overrides that have them.
cross_backend_test_suite! {
    mod vec_znx_dft_fft64,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64PortableRayon,
    params = TestParams { size: 1<<14, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
        test_vec_znx_dft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_apply,
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
        test_vec_znx_big_normalize_carry => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_normalize_carry,
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
    }
}

cross_backend_test_suite! {
    mod vmp_fft64,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64PortableRayon,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vmp_apply_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft,
        test_vmp_apply_dft_to_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft,
        test_vmp_extract_selected_rows => poulpy_hal::test_suite::vmp::test_vmp_extract_selected_rows,
        test_vmp_apply_dft_to_dft_add => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add,
        test_vmp_zero => poulpy_hal::test_suite::vmp::test_vmp_zero,
    }
}

backend_test_suite! {
    mod window_fft64,
    backend = crate::FFT64PortableRayon,
    params = TestParams { size: 1 << 8, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_window_ops => poulpy_hal::test_suite::window::test_vec_znx_window_ops,
        test_vec_znx_big_window_ops => poulpy_hal::test_suite::window::test_vec_znx_big_window_ops,
        test_vec_znx_window_normalize_ops => poulpy_hal::test_suite::window::test_vec_znx_window_normalize_ops,
        test_vec_znx_big_window_normalize => poulpy_hal::test_suite::window::test_vec_znx_big_window_normalize,
        test_vec_znx_dft_rejects_zero_step => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_zero_step,
        test_cnv_prepare_rejects_mismatched_shape => poulpy_hal::test_suite::convolution::test_cnv_prepare_rejects_mismatched_shape,
        test_vmp_apply_dft_to_dft_rejects_column_mismatch => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_rejects_column_mismatch,
        test_vec_znx_embed_add_sub => poulpy_hal::test_suite::embed::test_vec_znx_embed_add_sub,
        test_vec_znx_big_embed_add_sub => poulpy_hal::test_suite::embed::test_vec_znx_big_embed_add_sub,
        test_convolution_embed => poulpy_hal::test_suite::convolution::test_convolution_embed,
        test_convolution_embed_right_prepare => poulpy_hal::test_suite::convolution::test_convolution_embed_right_prepare,
        test_convolution_galois => poulpy_hal::test_suite::convolution::test_convolution_galois,
        test_cnv_by_const_rejects_degree_mismatch => poulpy_hal::test_suite::convolution::test_cnv_by_const_rejects_degree_mismatch,
    },
    ring_free_tests = {
        test_vec_znx_window_rejected_by_ring_ops => poulpy_hal::test_suite::window::test_vec_znx_window_rejected_by_ring_ops,
    }
}

#[test]
fn test_convolution_fft64() {
    let module = Module::<FFT64PortableRayon>::new(1 << 8);
    test_convolution::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_add::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_znx_normalize_portable_rayon() {
    use poulpy_cpu_portable::test_suite::znx_normalize::test_znx_normalize;
    test_znx_normalize::<crate::FFT64PortableRayon>();
    test_znx_normalize::<crate::NTT4x30PortableRayon>();
}

poulpy_cpu_portable::conjugate_invariant_test_suite!(
    ci_fft64,
    crate::FFT64PortableRayon,
    reference = poulpy_cpu_portable::FFT64Portable
);

use super::NTT4x30PortableRayon;

// The size crosses the parallel-work floors of the overrides that have them.
cross_backend_test_suite! {
    mod vec_znx_dft_ntt4x30,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30PortableRayon,
    params = TestParams { size: 1<<14, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
        test_vec_znx_dft_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add,
        test_vec_znx_dft_add_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add_assign,
        test_vec_znx_dft_sub => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub,
        test_vec_znx_dft_sub_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_assign,
        test_vec_znx_dft_sub_negate_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_negate_assign,
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_dft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_apply,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
        test_vec_znx_big_normalize_carry => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_normalize_carry,
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
    }
}

cross_backend_test_suite! {
    mod vmp_ntt4x30,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30PortableRayon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_vmp_apply_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft,
        test_vmp_apply_dft_to_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft,
        test_vmp_extract_selected_rows => poulpy_hal::test_suite::vmp::test_vmp_extract_selected_rows,
        test_vmp_apply_dft_to_dft_add => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add,
        test_vmp_zero => poulpy_hal::test_suite::vmp::test_vmp_zero,
    }
}

cross_backend_test_suite! {
    mod svp_ntt4x30,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30PortableRayon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_svp_apply_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        test_svp_apply_dft_to_dft_assign => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign,
    }
}

backend_test_suite! {
    mod window_ntt4x30,
    backend = crate::NTT4x30PortableRayon,
    params = TestParams { size: 1 << 8, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_window_ops => poulpy_hal::test_suite::window::test_vec_znx_window_ops,
        test_vec_znx_big_window_ops => poulpy_hal::test_suite::window::test_vec_znx_big_window_ops,
        test_vec_znx_window_normalize_ops => poulpy_hal::test_suite::window::test_vec_znx_window_normalize_ops,
        test_vec_znx_big_window_normalize => poulpy_hal::test_suite::window::test_vec_znx_big_window_normalize,
        test_vec_znx_dft_rejects_zero_step => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_zero_step,
        test_cnv_prepare_rejects_mismatched_shape => poulpy_hal::test_suite::convolution::test_cnv_prepare_rejects_mismatched_shape,
        test_vmp_apply_dft_to_dft_rejects_column_mismatch => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_rejects_column_mismatch,
        test_vec_znx_embed_add_sub => poulpy_hal::test_suite::embed::test_vec_znx_embed_add_sub,
        test_vec_znx_big_embed_add_sub => poulpy_hal::test_suite::embed::test_vec_znx_big_embed_add_sub,
        test_convolution_embed => poulpy_hal::test_suite::convolution::test_convolution_embed,
        test_convolution_embed_right_prepare => poulpy_hal::test_suite::convolution::test_convolution_embed_right_prepare,
        test_convolution_galois => poulpy_hal::test_suite::convolution::test_convolution_galois,
        test_cnv_by_const_rejects_degree_mismatch => poulpy_hal::test_suite::convolution::test_cnv_by_const_rejects_degree_mismatch,
    },
    ring_free_tests = {
        test_vec_znx_window_rejected_by_ring_ops => poulpy_hal::test_suite::window::test_vec_znx_window_rejected_by_ring_ops,
    }
}

backend_test_suite! {
    mod operand_validation_ntt4x30,
    backend = crate::NTT4x30PortableRayon,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

#[test]
fn test_convolution_ntt4x30() {
    let module = Module::<NTT4x30PortableRayon>::new(1 << 8);
    for n in [module.n(), module.n() >> 1, module.n() >> 2] {
        test_convolution::<_, _, Standard>(&module, n, 50);
        test_convolution_add::<_, _, Standard>(&module, n, 50);
        test_convolution_pairwise::<_, _, Standard>(&module, n, 50);
        test_convolution_sum::<_, _, Standard>(&module, n, 50);
    }
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 50);
}

/// The degree gives the apply more than one task of blocks, so the staged outputs of several workers meet.
#[test]
fn test_convolution_ntt4x30_multi_task() {
    let module = Module::<NTT4x30PortableRayon>::new(1 << 11);
    test_convolution::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 50);
}

poulpy_cpu_portable::conjugate_invariant_test_suite!(
    ci_ntt4x30,
    crate::NTT4x30PortableRayon,
    reference = poulpy_cpu_portable::NTT4x30Portable
);

#[cfg(feature = "enable-core")]
mod core {
    use poulpy_core::test_suite::noise::glwe_tensor::test_glwe_mul_plain_plaintext_degree;
    use poulpy_hal::{
        layouts::{Module, Standard},
        test_suite::TestParams,
    };

    #[test]
    fn glwe_mul_plain_plaintext_degree() {
        let params = |base2k| TestParams {
            size: 256,
            base2k,
            n: 256,
        };
        test_glwe_mul_plain_plaintext_degree::<_, Standard>(&params(17), &Module::<crate::FFT64PortableRayon>::new(256));
        test_glwe_mul_plain_plaintext_degree::<_, Standard>(&params(52), &Module::<crate::NTT4x30PortableRayon>::new(256));
    }

    poulpy_core::core_parity_test_suite! {
        mod parity_ntt4x30,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        // computes at the module degree, no sweep
        params = TestParams { size: 1<<8, base2k: 12, n: 1<<8 },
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
            glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
            glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
            glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
            gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
            gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
            tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
            linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
            linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
            glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        }
    }

    poulpy_core::core_parity_test_suite! {
        mod parity_fft64,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        // computes at the module degree, no sweep
        params = TestParams { size: 1<<8, base2k: 12, n: 1<<8 },
        tests = {
            glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
            glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
            glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
            gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
            gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
            glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
            glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
            glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
            glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
            glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
            gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
            glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        }
    }

    /// The fused interleaved-digit product against the core reference body, on the same backend.
    #[test]
    fn test_gglwe_product_digits_strided_bit_identical() {
        poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(
            &Module::<crate::NTT4x30PortableRayon>::new(64),
            50,
        );
    }

    poulpy_cpu_portable::conjugate_invariant_core_test_suite!(
        ci_core_fft64,
        crate::FFT64PortableRayon,
        reference = poulpy_cpu_portable::FFT64Portable
    );

    poulpy_cpu_portable::conjugate_invariant_core_test_suite!(
        ci_core_ntt4x30,
        crate::NTT4x30PortableRayon,
        reference = poulpy_cpu_portable::NTT4x30Portable
    );

    poulpy_core::core_encryption_parity_test_suite!(
        mod encryption_fft64,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
    );

    poulpy_core::core_encryption_parity_test_suite!(
        mod encryption_ntt4x30,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
    );
}

#[cfg(feature = "enable-ckks")]
mod ckks {
    #[test]
    fn ntt4x30_small_c2s_preset_meets_precision() {
        poulpy_ckks::test_suite::presets::small_c2s_preset_meets_precision::<crate::NTT4x30PortableRayon>();
    }

    #[test]
    #[ignore = "runs full logN14 to logN16 replicated bootstraps per preset; opt in with --ignored"]
    fn ntt4x30_ckks_bootstrap_replicated_presets() {
        poulpy_ckks::test_suite::presets::test_ckks_bootstrap_replicated_presets_with_client::<
            crate::NTT4x30PortableRayon,
            crate::NTT4x30PortableRayon,
        >(52);
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask::<crate::NTT4x30PortableRayon>();
    }

    #[test]
    fn ntt4x30_ckks_bootstrap_eval_mod_exponential() {
        poulpy_ckks::test_suite::presets::test_ckks_bootstrap_eval_mod_exponential::<crate::NTT4x30PortableRayon>();
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask_rejects_invalid_inputs() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_rejects_invalid_inputs::<crate::NTT4x30PortableRayon>();
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask_subring() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_subring::<crate::NTT4x30PortableRayon>();
    }

    #[test]
    fn ntt4x30_merged_s2c_factor() {
        poulpy_ckks::test_suite::presets::test_merged_s2c_factor::<crate::NTT4x30PortableRayon>();
    }

    poulpy_ckks::conjugate_invariant_ckks_test_suite!(
        ckks_ci_fft64,
        crate::FFT64PortableRayon,
        poulpy_ckks::test_suite::BASE19_PARAMS_F64,
        observer = shaping_observer
    );

    poulpy_ckks::conjugate_invariant_ckks_test_suite!(
        ckks_ci_ntt4x30,
        crate::NTT4x30PortableRayon,
        poulpy_ckks::test_suite::BASE52_PARAMS_F64,
        observer = shaping_observer
    );

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ntt4x30_f64,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
            encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
            slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
            real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
            factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        },
        ring_free_tests = {
            imag => poulpy_ckks::test_suite::parity::test_imag_parity,
            conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
            paco_encoding => poulpy_ckks::test_suite::parity::test_paco_encoding_parity,
            ship_encoding => poulpy_ckks::test_suite::parity::test_ship_encoding_parity,
            dft => poulpy_ckks::test_suite::parity::test_dft_parity,
            polynomial_eval_mod => poulpy_ckks::test_suite::parity::test_polynomial_eval_mod_parity,
            encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
            bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
            fold => poulpy_ckks::test_suite::parity::test_fold_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_fft64_f64,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        },
        ring_free_tests = {
            encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
            bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ntt4x30_rank2,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        },
        ring_free_tests = {
            imag => poulpy_ckks::test_suite::parity::test_imag_parity,
            conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ci_ntt4x30_f64,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
            encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
            slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
            real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
            factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ci_ntt4x30_quad,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        scalar = poulpy_ckks::Quad,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
            encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
            slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
            real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
            factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_fft64_rank2,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        },
        ring_free_tests = {
            imag => poulpy_ckks::test_suite::parity::test_imag_parity,
            conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ci_fft64_f64,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        scalar = f64,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
            encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
            slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
            real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
            factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        }
    }

    poulpy_ckks::ckks_parity_test_suite! {
        mod parity_ci_fft64_quad,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        scalar = poulpy_ckks::Quad,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
        tests = {
            arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
            multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
            rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
            plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
            encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
            slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
            real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
            factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
            replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        }
    }

    poulpy_ckks::ckks_encryption_parity_test_suite! {
        mod parity_fft64_encryption,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    }

    poulpy_ckks::ckks_encryption_parity_test_suite! {
        mod parity_fft64_encryption_rank2,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    }

    poulpy_ckks::ckks_encryption_parity_test_suite! {
        mod parity_ci_fft64_encryption,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    }

    poulpy_ckks::ckks_encryption_parity_test_suite! {
        mod parity_ci_fft64_encryption_rank2,
        backend_ref = poulpy_cpu_portable::FFT64Portable,
        backend_test = crate::FFT64PortableRayon,
        ring = ::poulpy_hal::layouts::ConjugateInvariant,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    }

    poulpy_ckks::ckks_encryption_parity_test_suite! {
        mod parity_ntt4x30_encryption,
        backend_ref = poulpy_cpu_portable::NTT4x30Portable,
        backend_test = crate::NTT4x30PortableRayon,
        params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    }
}

backend_test_suite! {
    mod operand_validation_fft64,
    backend = crate::FFT64PortableRayon,
    params = TestParams { size: 16, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

// Capture accepts and refuses what the Rayon variants do, though they need less scratch than their queries.
#[cfg(feature = "enable-capture-tests")]
mod vhe {
    use poulpy_cpu_portable::ChaCha8;
    use poulpy_hal::{
        layouts::{ConjugateInvariant, Module, Standard},
        test_suite::TestParams,
    };
    use poulpy_vhe::test_suite::capture::test_capture;

    poulpy_vhe::vhe_capture_test_suite!(mod fft, backend = crate::FFT64PortableRayon, prng = poulpy_cpu_portable::ChaCha8, n = 64, base2k = 12);
    poulpy_vhe::vhe_capture_test_suite!(mod ntt, backend = crate::NTT4x30PortableRayon, prng = poulpy_cpu_portable::ChaCha8, n = 64, base2k = 12);

    poulpy_core::core_capture_test_suite! {
        core_fft64: crate::FFT64PortableRayon, n = 1 << 13, base2k = 17;
        core_ntt4x30: crate::NTT4x30PortableRayon, n = 1 << 13, base2k = 50;
    }

    #[cfg(feature = "enable-ckks")]
    poulpy_ckks::ckks_capture_test_suite! {
        ckks_fft64: crate::FFT64PortableRayon, n = 1 << 13, base2k = 17;
        ckks_ntt4x30: crate::NTT4x30PortableRayon, n = 1 << 13, base2k = 50;
    }

    // The suites stay below the floor at which a normalization splits: these runs are at the first degree that does.
    macro_rules! test_capture_split {
        ($name:ident, $twin:ty) => {
            #[test]
            fn $name() {
                let n = 2 * <$twin as crate::RayonTuning>::NORMALIZE_MIN_TASK;
                let params = TestParams { size: n, n, base2k: 12 };
                let module = Module::<$twin>::with_prng::<ChaCha8>(n as u64);
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap()
                    .install(|| {
                        assert_eq!(crate::normalize::normalize_tasks::<$twin>(n), 2);
                        test_capture::<$twin, ChaCha8, Standard>(&params, &module);
                        test_capture::<$twin, ChaCha8, ConjugateInvariant>(&params, &module);
                    });
            }
        };
    }
    test_capture_split!(test_capture_split_fft64, crate::FFT64PortableRayon);
    test_capture_split!(test_capture_split_ntt4x30, crate::NTT4x30PortableRayon);
}

#[cfg(feature = "enable-gbfv")]
mod gbfv_tests {
    poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64portablerayon, backend = crate::FFT64PortableRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64portablerayon, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64PortableRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64portablerayon_encryption, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64PortableRayon);

    poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30portablerayon, backend = crate::NTT4x30PortableRayon, base2k_47);
    poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30portablerayon, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30PortableRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30portablerayon_encryption, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30PortableRayon);
}
