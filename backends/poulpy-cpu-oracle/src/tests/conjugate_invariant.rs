//! HAL suites of the oracles on the conjugate-invariant ring. Monomial
//! operations are absent from that ring and have no suites here.

use poulpy_hal::{backend_test_suite, cross_backend_test_suite};

cross_backend_test_suite! {
    mod vec_znx_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_zero_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_zero_matches_wrapper,
        test_vec_znx_add_matches_reference => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_matches_reference,
        test_vec_znx_add_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_assign,
        test_mat_znx_add_assign => poulpy_hal::test_suite::mat_znx::test_mat_znx_add_assign,
        test_mat_znx_copy => poulpy_hal::test_suite::mat_znx::test_mat_znx_copy,
        test_mat_znx_normalize => poulpy_hal::test_suite::mat_znx::test_mat_znx_normalize,
        test_vec_znx_add_assign_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_assign_matches_wrapper,
        test_vec_znx_add_scalar_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_scalar_assign,
        test_vec_znx_sub => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub,
        test_vec_znx_sub_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub_assign,
        test_vec_znx_sub_negate_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub_negate_assign,
        test_vec_znx_rsh => poulpy_hal::test_suite::vec_znx::test_vec_znx_rsh,
        test_vec_znx_rsh_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_rsh_assign,
        test_vec_znx_lsh => poulpy_hal::test_suite::vec_znx::test_vec_znx_lsh,
        test_vec_znx_lsh_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_lsh_assign,
        test_vec_znx_negate => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate,
        test_vec_znx_negate_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate_matches_wrapper,
        test_vec_znx_negate_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate_assign,
        test_vec_znx_negate_assign_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate_assign_matches_wrapper,
        test_vec_znx_automorphism => poulpy_hal::test_suite::vec_znx::test_vec_znx_automorphism,
        test_vec_znx_automorphism_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_automorphism_assign,
        test_scalar_znx_automorphism => poulpy_hal::test_suite::vec_znx::test_scalar_znx_automorphism,
        test_vec_znx_normalize => poulpy_hal::test_suite::vec_znx::test_vec_znx_normalize,
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
        test_vec_znx_normalize_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_normalize_assign,
        test_vec_znx_switch_ring => poulpy_hal::test_suite::vec_znx::test_vec_znx_switch_ring,
        test_vec_znx_switch_ring_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_switch_ring_matches_wrapper,
        test_vec_znx_copy => poulpy_hal::test_suite::vec_znx::test_vec_znx_copy,
        test_vec_znx_copy_matches_wrapper => poulpy_hal::test_suite::vec_znx::test_vec_znx_copy_matches_wrapper,
    }
}

cross_backend_test_suite! {
    mod svp_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_svp_apply_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        test_svp_apply_dft_to_dft_assign => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign,
    }
}

cross_backend_test_suite! {
    mod vec_znx_big_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_big_add => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add,
        test_vec_znx_big_add_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_assign,
        test_vec_znx_big_add_small => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_small,
        test_vec_znx_big_add_small_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_small_assign,
        test_vec_znx_big_sub => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub,
        test_vec_znx_big_sub_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_assign,
        test_vec_znx_big_automorphism => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_automorphism,
        test_vec_znx_big_automorphism_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_automorphism_assign,
        test_vec_znx_big_negate => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_negate,
        test_vec_znx_big_negate_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_negate_assign,
        test_vec_znx_big_normalize => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_normalize,
        test_vec_znx_big_normalize_carry => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_normalize_carry,
        test_vec_znx_big_sub_negate_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_negate_assign,
        test_vec_znx_big_sub_small_a => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_small_a,
        test_vec_znx_big_sub_small_a_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_small_a_assign,
        test_vec_znx_big_sub_small_b => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_small_b,
        test_vec_znx_big_sub_small_b_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_small_b_assign,
        test_vec_znx_big_from_small => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_from_small,
        test_vec_znx_big_inner_sum => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_inner_sum,
        test_vec_znx_big_col_weighted_sum => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_col_weighted_sum,
        test_vec_znx_big_scalar_product => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_scalar_product,
    }
}

cross_backend_test_suite! {
    mod vec_znx_dft_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_dft_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add,
        test_vec_znx_dft_add_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add_assign,
        test_vec_znx_dft_sub => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub,
        test_vec_znx_dft_sub_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_assign,
        test_vec_znx_dft_sub_negate_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_negate_assign,
        test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_dft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_apply,
        test_vec_znx_dft_zero => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_zero,
    }
}

cross_backend_test_suite! {
    mod vec_znx_dft_automorphism_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_dft_automorphism => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
    }
}

cross_backend_test_suite! {
    mod vmp_ci,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vmp_apply_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft,
        test_vmp_apply_dft_to_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft,
        test_vmp_extract_selected_rows => poulpy_hal::test_suite::vmp::test_vmp_extract_selected_rows,
        test_vmp_apply_dft_to_dft_add => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add,
        test_vmp_zero => poulpy_hal::test_suite::vmp::test_vmp_zero,
        test_word_compat_prepare_hint_sizes => poulpy_hal::test_suite::word_compat::test_word_compat_prepare_hint_sizes,
    }
}

backend_test_suite! {
    mod derived_fft64_ci,
    backend = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vmp_apply_dft_derived => poulpy_hal::test_suite::derived::test_vmp_apply_dft_derived,
        test_vmp_apply_dft_to_dft_add_derived => poulpy_hal::test_suite::derived::test_vmp_apply_dft_to_dft_add_derived,
        test_vec_znx_lsh_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_derived,
        test_vec_znx_rsh_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_derived,
        test_vec_znx_lsh_add_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_add_derived,
        test_vec_znx_lsh_sub_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_sub_derived,
        test_vec_znx_rsh_add_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_add_derived,
        test_vec_znx_rsh_sub_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_sub_derived,
        test_vec_znx_lsh_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_assign_derived,
        test_vec_znx_rsh_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_assign_derived,
        test_vec_znx_fill_uniform_source_all_derived => poulpy_hal::test_suite::derived::test_vec_znx_fill_uniform_source_all_derived,
        test_vec_znx_add_scalar_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_add_scalar_assign_derived,
        test_scalar_znx_automorphism_derived => poulpy_hal::test_suite::derived::test_scalar_znx_automorphism_derived,
        test_vec_znx_columns => poulpy_hal::test_suite::columns::test_vec_znx_columns,
        test_scalar_znx_columns => poulpy_hal::test_suite::columns::test_scalar_znx_columns,
        test_vec_znx_big_columns => poulpy_hal::test_suite::columns::test_vec_znx_big_columns,
        test_vec_znx_dft_columns => poulpy_hal::test_suite::columns::test_vec_znx_dft_columns,
        test_sampling_columns => poulpy_hal::test_suite::columns::test_sampling_columns,
        test_svp_columns => poulpy_hal::test_suite::columns::test_svp_columns,
        test_convolution_columns => poulpy_hal::test_suite::columns::test_convolution_columns,
        test_vec_znx_big_add_small_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_add_small_derived,
        test_vec_znx_big_sub_small_a_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_sub_small_a_derived,
        test_vec_znx_big_sub_small_b_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_sub_small_b_derived,
        test_vec_znx_idft_normalize_derived => poulpy_hal::test_suite::derived::test_vec_znx_idft_normalize_derived,
        test_vec_znx_dft_automorphism_add_with_plan_derived => poulpy_hal::test_suite::derived::test_vec_znx_dft_automorphism_add_with_plan_derived,
        test_vec_znx_dft_automorphism_derived => poulpy_hal::test_suite::derived::test_vec_znx_dft_automorphism_derived,
        test_svp_apply_dft_derived => poulpy_hal::test_suite::derived::test_svp_apply_dft_derived,
        test_cnv_pvec_self_prepare_derived => poulpy_hal::test_suite::derived::test_cnv_pvec_self_prepare_derived,
        test_cnv_apply_dft_add_derived => poulpy_hal::test_suite::derived::test_cnv_apply_dft_add_derived,
        test_cnv_apply_dft_sum_derived => poulpy_hal::test_suite::derived::test_cnv_apply_dft_sum_derived,
        test_cnv_pairwise_apply_dft_derived => poulpy_hal::test_suite::derived::test_cnv_pairwise_apply_dft_derived,
        test_cnv_by_const_apply_add_derived => poulpy_hal::test_suite::derived::test_cnv_by_const_apply_add_derived,
    }
}

backend_test_suite! {
    mod derived_ntt4x30_ci,
    backend = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    tests = {
        test_vmp_apply_dft_derived => poulpy_hal::test_suite::derived::test_vmp_apply_dft_derived,
        test_vmp_apply_dft_to_dft_add_derived => poulpy_hal::test_suite::derived::test_vmp_apply_dft_to_dft_add_derived,
        test_vec_znx_lsh_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_derived,
        test_vec_znx_rsh_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_derived,
        test_vec_znx_lsh_add_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_add_derived,
        test_vec_znx_lsh_sub_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_sub_derived,
        test_vec_znx_rsh_add_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_add_derived,
        test_vec_znx_rsh_sub_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_sub_derived,
        test_vec_znx_lsh_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_lsh_assign_derived,
        test_vec_znx_rsh_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_rsh_assign_derived,
        test_vec_znx_fill_uniform_source_all_derived => poulpy_hal::test_suite::derived::test_vec_znx_fill_uniform_source_all_derived,
        test_vec_znx_add_scalar_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_add_scalar_assign_derived,
        test_scalar_znx_automorphism_derived => poulpy_hal::test_suite::derived::test_scalar_znx_automorphism_derived,
        test_vec_znx_columns => poulpy_hal::test_suite::columns::test_vec_znx_columns,
        test_scalar_znx_columns => poulpy_hal::test_suite::columns::test_scalar_znx_columns,
        test_vec_znx_big_columns => poulpy_hal::test_suite::columns::test_vec_znx_big_columns,
        test_vec_znx_dft_columns => poulpy_hal::test_suite::columns::test_vec_znx_dft_columns,
        test_sampling_columns => poulpy_hal::test_suite::columns::test_sampling_columns,
        test_svp_columns => poulpy_hal::test_suite::columns::test_svp_columns,
        test_convolution_columns => poulpy_hal::test_suite::columns::test_convolution_columns,
        test_vec_znx_big_add_small_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_add_small_derived,
        test_vec_znx_big_sub_small_a_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_sub_small_a_derived,
        test_vec_znx_big_sub_small_b_derived => poulpy_hal::test_suite::derived::test_vec_znx_big_sub_small_b_derived,
        test_vec_znx_idft_normalize_derived => poulpy_hal::test_suite::derived::test_vec_znx_idft_normalize_derived,
        test_vec_znx_dft_automorphism_add_with_plan_derived => poulpy_hal::test_suite::derived::test_vec_znx_dft_automorphism_add_with_plan_derived,
        test_vec_znx_dft_automorphism_derived => poulpy_hal::test_suite::derived::test_vec_znx_dft_automorphism_derived,
        test_svp_apply_dft_derived => poulpy_hal::test_suite::derived::test_svp_apply_dft_derived,
        test_cnv_pvec_self_prepare_derived => poulpy_hal::test_suite::derived::test_cnv_pvec_self_prepare_derived,
        test_cnv_apply_dft_add_derived => poulpy_hal::test_suite::derived::test_cnv_apply_dft_add_derived,
        test_cnv_apply_dft_sum_derived => poulpy_hal::test_suite::derived::test_cnv_apply_dft_sum_derived,
        test_cnv_pairwise_apply_dft_derived => poulpy_hal::test_suite::derived::test_cnv_pairwise_apply_dft_derived,
        test_cnv_by_const_apply_add_derived => poulpy_hal::test_suite::derived::test_cnv_by_const_apply_add_derived,
    }
}

backend_test_suite! {
    mod sampling_ci,
    backend = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<12, base2k: 12, n: 8 },
    tests = {
        test_vec_znx_fill_uniform => poulpy_hal::test_suite::vec_znx::test_vec_znx_fill_uniform,
        test_vec_znx_fill_uniform_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_fill_uniform_refusals,
    }
}

backend_test_suite! {
    mod sampling_ntt4x30_ci,
    backend = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    // the suite computes at the module degree, no sweep
    params = TestParams { size: 1<<12, base2k: 12, n: 1<<12 },
    tests = {
        test_scalar_znx_fill_distribution => poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution,
        test_scalar_znx_fill_distribution_refusals =>
            poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution_refusals,
        test_vec_znx_add_noise => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise,
        test_vec_znx_big_add_noise => poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise,
        test_vec_znx_add_noise_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise_refusals,
        test_vec_znx_big_add_noise_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise_refusals,
    }
}

backend_test_suite! {
    mod sampling_fft64_ci,
    backend = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    // the suite computes at the module degree, no sweep
    params = TestParams { size: 1<<12, base2k: 17, n: 1<<12 },
    tests = {
        test_scalar_znx_fill_distribution => poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution,
        test_scalar_znx_fill_distribution_refusals =>
            poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution_refusals,
        test_vec_znx_add_noise => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise,
        test_vec_znx_big_add_noise => poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise,
        test_vec_znx_add_noise_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise_refusals,
        test_vec_znx_big_add_noise_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise_refusals,
    }
}

cross_backend_test_suite! {
    mod sampling_reference_ci,
    backend_ref = crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<11, base2k: 12, n: 1<<11 },
    tests = {
        test_scalar_znx_fill_distribution_matches_reference =>
            poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution_matches_reference,
        test_vec_znx_add_noise_matches_reference => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise_matches_reference,
        test_vec_znx_big_add_noise_matches_reference =>
            poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise_matches_reference,
    }
}

backend_test_suite! {
    mod window_fft64_ci,
    backend = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

backend_test_suite! {
    mod window_ntt4x30_ci,
    backend = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

cross_backend_test_suite! {
    mod vec_znx_ci_maps,
    backend_ref =  crate::FFT64Oracle,
    backend_test = crate::NTT4x30Oracle,
    params = TestParams { size: 1<<8, base2k: 12, n: 8 },
    ring_free_tests = {
        test_vec_znx_ci_embed_trace => poulpy_hal::test_suite::vec_znx::test_vec_znx_ci_embed_trace,
        test_scalar_znx_ci_embed => poulpy_hal::test_suite::vec_znx::test_scalar_znx_ci_embed,
    }
}

// Core parity between the two oracles on the conjugate-invariant ring, over the families
// that do not need monomial multiplication.
#[cfg(feature = "enable-core")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ci,
    backend_ref = crate::NTT4x30Oracle,
    backend_test = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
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
    }
}

// Encryption parity and noise suites on the conjugate-invariant ring; their ring-free tests run once, in the standard ones.
#[cfg(feature = "enable-core")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ci,
    backend_ref = crate::NTT4x30Oracle,
    backend_test = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = ::poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 },
);

#[cfg(feature = "enable-core")]
poulpy_core::core_backend_test_suite!(
    mod core_noise_ci_fft64,
    backend = crate::FFT64Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    // computes at the module degree, no sweep
    params = TestParams { size: 1<<8, base2k: 17, n: 1<<8 },
);

#[cfg(feature = "enable-core")]
poulpy_core::core_backend_test_suite!(
    mod core_noise_ci_ntt4x30,
    backend = crate::NTT4x30Oracle,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    // computes at the module degree, no sweep
    params = TestParams { size: 1<<8, base2k: 52, n: 1<<8 },
);
