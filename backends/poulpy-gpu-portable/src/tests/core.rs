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
    mod core_parity_operations_ci,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = super::ConjugateInvariant,
    params = TestParams { size: 1 << 8, base2k: 52, n: 1 << 8 },
    tests = {
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_lower_rank_operand => poulpy_core::test_suite::parity::test_glwe_lower_rank_operand_parity,
        glwe_operation_refusals => poulpy_core::test_suite::parity::test_glwe_operation_refusals_parity,
        gadget_copy => poulpy_core::test_suite::parity::test_gadget_copy_parity,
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
        gglwe_product_idft_normalize_automorphism_rejects_invalid_operands =>
            poulpy_core::test_suite::step_hooks::test_gglwe_product_idft_normalize_automorphism_rejects_invalid_operands,
        gglwe_gadget_operands_from_dft_rejects_invalid_items =>
            poulpy_core::test_suite::step_hooks::test_gglwe_gadget_operands_from_dft_rejects_invalid_items,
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
