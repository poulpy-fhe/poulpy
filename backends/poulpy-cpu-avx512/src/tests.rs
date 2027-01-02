#[cfg(feature = "enable-blas")]
mod blas_tests;
#[cfg(feature = "enable-ckks")]
mod ckks_tests;
mod core_emulated_tensor;
#[cfg(feature = "enable-gbfv")]
mod gbfv_tests;
#[cfg(feature = "enable-rayon")]
mod idft_normalize_parity;
#[cfg(feature = "enable-ckks")]
mod libm_tests;
#[cfg(feature = "enable-ifma")]
mod one_pass_parity;
mod prng_parity;

pub(crate) use poulpy_cpu_portable::test_suite::bounded_emulation_params;

#[test]
fn glwe_copy() {
    use poulpy_core::test_suite::copy::test_glwe_copy;
    use poulpy_hal::{layouts::Module, test_suite::TestParams};

    let fft = TestParams {
        size: 256,
        base2k: 17,
        n: 256,
    };
    let ntt = TestParams {
        size: 256,
        base2k: 52,
        n: 256,
    };
    test_glwe_copy(&fft, &Module::<crate::FFT64Avx512>::new(256));
    test_glwe_copy(&ntt, &Module::<crate::NTT4x30Avx512>::new(256));
    #[cfg(feature = "enable-rayon")]
    {
        test_glwe_copy(&fft, &Module::<crate::FFT64Avx512Rayon>::new(256));
        test_glwe_copy(&ntt, &Module::<crate::NTT4x30Avx512Rayon>::new(256));
    }
    #[cfg(feature = "enable-ifma")]
    {
        let ifma = TestParams {
            size: 256,
            base2k: 42,
            n: 256,
        };
        test_glwe_copy(&ifma, &Module::<crate::NTT3x42Ifma>::new(256));
        #[cfg(feature = "enable-rayon")]
        test_glwe_copy(&ifma, &Module::<crate::NTT3x42IfmaRayon>::new(256));
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_fft64,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 17, n: 1<<8 }, 64),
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_addend_limit,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = TestParams { n: 64, size: 64, base2k: 50 },
    shapes = poulpy_core::test_suite::parity::ParityShapes { ranks: vec![4], dsizes: Some(vec![2]), unaligned_digits: false },
    tests = {
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_addend_limit_rayon,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = TestParams { n: 64, size: 64, base2k: 50 },
    shapes = poulpy_core::test_suite::parity::ParityShapes { ranks: vec![4], dsizes: Some(vec![2]), unaligned_digits: false },
    tests = {
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_rayon,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes { unaligned_digits: false, ..Default::default() },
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

// The fused NTT4x30 gadget product at the bootstrap degree.
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_full_degree,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx512,
    params = TestParams { size: 1<<16, base2k: 50, n: 1<<16 },
    tests = {
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_full_degree_rayon,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = TestParams { size: 1<<16, base2k: 50, n: 1<<16 },
    tests = {
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
    }
}

// Exercise the rank-one specialization at degrees above the general suites.
// Rank-two fallback coverage stays in the small-ring suites, so backend
// comparisons at these degrees only sweep the specialized rank-one path.
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_fused,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = TestParams { size: 1<<15, base2k: 52, n: 1<<15 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_rayon_fused,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = TestParams { size: 1<<15, base2k: 52, n: 1<<15 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_fused_n16,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = TestParams { size: 1<<16, base2k: 52, n: 1<<16 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt3x42_ifma_fused,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    params = TestParams { size: 1<<15, base2k: 52, n: 1<<15 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt3x42_ifma_fused_n16,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    params = TestParams { size: 1<<16, base2k: 52, n: 1<<16 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt3x42_ifma_rayon_fused,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    params = TestParams { size: 1<<15, base2k: 52, n: 1<<15 },
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: None,
        unaligned_digits: true,
    },
    tests = {
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt3x42_ifma,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt3x42_ifma_rayon,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes { unaligned_digits: false, ..Default::default() },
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

/// On-demand thread-count diagnostic; see `docs/guides/performance.md`.
#[cfg(feature = "enable-rayon")]
mod tuning {
    use poulpy_cpu_rayon::tuning::{Mode, ProbeShape, default_thread_sweep, thread_scaling};
    use poulpy_hal::layouts::Standard;

    const LOG_N: usize = 15;
    const SIZE: usize = 12;
    /// GLWE rank of the workload; the probes take `rank + 1` columns.
    const RANK: usize = 1;
    const MODE: Mode = Mode::Fast;

    #[test]
    #[ignore = "diagnostic: run on the machine you deploy on"]
    fn thread_scaling_report() {
        let sweep = default_thread_sweep();
        thread_scaling::<crate::FFT64Avx512Rayon, Standard>(ProbeShape::square(1 << LOG_N, SIZE, RANK + 1), &sweep, MODE)
            .print("FFT64Avx512Rayon");
        thread_scaling::<crate::NTT4x30Avx512Rayon, Standard>(ProbeShape::square(1 << LOG_N, SIZE, RANK + 1), &sweep, MODE)
            .print("NTT4x30Avx512Rayon");
        #[cfg(feature = "enable-ifma")]
        thread_scaling::<crate::NTT3x42IfmaRayon, Standard>(ProbeShape::square(1 << LOG_N, SIZE, RANK + 1), &sweep, MODE)
            .print("NTT3x42IfmaRayon");
    }
}
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_fft64avx512,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt4x30avx512,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-ifma")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt3x42ifma,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-rayon")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_fft64avx512rayon,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-rayon")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt4x30avx512rayon,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(all(feature = "enable-rayon", feature = "enable-ifma"))]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt3x42ifmarayon,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_fft64_rayon,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 17, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes { unaligned_digits: false, ..Default::default() },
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
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_ci_conversion => poulpy_core::test_suite::parity::test_glwe_ci_conversion_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}
