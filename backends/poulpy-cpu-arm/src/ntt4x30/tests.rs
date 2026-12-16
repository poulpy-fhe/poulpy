use poulpy_hal::{backend_test_suite, cross_backend_test_suite};
use poulpy_hal::{
    layouts::{Module, Standard},
    test_suite::convolution::{
        test_convolution, test_convolution_by_const, test_convolution_by_const_add, test_convolution_pairwise,
        test_convolution_sum,
    },
};

use crate::NTT4x30Neon;

cross_backend_test_suite! {
    mod vec_znx,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_add_matches_reference => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_matches_reference,
        test_vec_znx_add_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_assign,
        test_mat_znx_add_assign => poulpy_hal::test_suite::mat_znx::test_mat_znx_add_assign,
        test_mat_znx_copy => poulpy_hal::test_suite::mat_znx::test_mat_znx_copy,
        test_mat_znx_normalize => poulpy_hal::test_suite::mat_znx::test_mat_znx_normalize,
        test_vec_znx_add_scalar_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_add_scalar_assign,
        test_vec_znx_sub => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub,
        test_vec_znx_sub_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub_assign,
        test_vec_znx_sub_negate_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_sub_negate_assign,
        test_vec_znx_rsh => poulpy_hal::test_suite::vec_znx::test_vec_znx_rsh,
        test_vec_znx_rsh_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_rsh_assign,
        test_vec_znx_lsh => poulpy_hal::test_suite::vec_znx::test_vec_znx_lsh,
        test_vec_znx_lsh_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_lsh_assign,
        test_vec_znx_negate => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate,
        test_vec_znx_negate_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_negate_assign,
        test_vec_znx_automorphism => poulpy_hal::test_suite::vec_znx::test_vec_znx_automorphism,
        test_vec_znx_automorphism_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_automorphism_assign,
        test_vec_znx_normalize => poulpy_hal::test_suite::vec_znx::test_vec_znx_normalize,
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
        test_vec_znx_normalize_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_normalize_assign,
        test_vec_znx_switch_ring => poulpy_hal::test_suite::vec_znx::test_vec_znx_switch_ring,
        test_vec_znx_copy => poulpy_hal::test_suite::vec_znx::test_vec_znx_copy,
    },
    ring_free_tests = {
        test_vec_znx_rotate => poulpy_hal::test_suite::vec_znx::test_vec_znx_rotate,
        test_vec_znx_rotate_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_rotate_assign,
        test_vec_znx_mul_xp_minus_one => poulpy_hal::test_suite::vec_znx::test_vec_znx_mul_xp_minus_one,
        test_vec_znx_mul_xp_minus_one_assign => poulpy_hal::test_suite::vec_znx::test_vec_znx_mul_xp_minus_one_assign,
    }
}

cross_backend_test_suite! {
    mod svp,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_svp_apply_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        test_svp_apply_dft_to_dft_assign => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign,
    }
}

cross_backend_test_suite! {
    mod vec_znx_big,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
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
    mod vec_znx_dft,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
        test_vec_znx_dft_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add,
        test_vec_znx_dft_add_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_add_assign,
        test_vec_znx_dft_sub => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub,
        test_vec_znx_dft_sub_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_assign,
        test_vec_znx_dft_sub_negate_assign => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_sub_negate_assign,
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_dft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_apply,
        test_vec_znx_dft_zero => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_zero,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
    }
}

cross_backend_test_suite! {
    mod vmp,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_vmp_apply_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft,
        test_vmp_apply_dft_to_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft,
        test_vmp_extract_selected_rows => poulpy_hal::test_suite::vmp::test_vmp_extract_selected_rows,
        test_vmp_apply_dft_to_dft_add => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add,
        test_vmp_zero => poulpy_hal::test_suite::vmp::test_vmp_zero,
    }
}

backend_test_suite! {
    mod derived,
    backend = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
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
    },
    ring_free_tests = {
        test_vec_znx_mul_xp_minus_one_derived => poulpy_hal::test_suite::derived::test_vec_znx_mul_xp_minus_one_derived,
        test_vec_znx_mul_xp_minus_one_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_mul_xp_minus_one_assign_derived,
        test_scalar_znx_ci_embed_derived => poulpy_hal::test_suite::derived::test_scalar_znx_ci_embed_derived,
        test_transfer_padded_lengths => poulpy_hal::test_suite::transfer::test_transfer_padded_lengths,
    }
}

backend_test_suite! {
    mod sampling,
    backend = crate::NTT4x30Neon,
    params = TestParams { size: 1<<12, base2k: 50, n: 1<<12 },
    tests = {
        test_vec_znx_fill_uniform => poulpy_hal::test_suite::vec_znx::test_vec_znx_fill_uniform,
        test_vec_znx_fill_uniform_refusals => poulpy_hal::test_suite::sampling::test_vec_znx_fill_uniform_refusals,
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
    mod sampling_reference,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<11, base2k: 50, n: 1<<11 },
    tests = {
        test_scalar_znx_fill_distribution_matches_reference =>
            poulpy_hal::test_suite::sampling::test_scalar_znx_fill_distribution_matches_reference,
        test_vec_znx_add_noise_matches_reference => poulpy_hal::test_suite::sampling::test_vec_znx_add_noise_matches_reference,
        test_vec_znx_big_add_noise_matches_reference =>
            poulpy_hal::test_suite::sampling::test_vec_znx_big_add_noise_matches_reference,
    }
}

backend_test_suite! {
    mod window,
    backend = crate::NTT4x30Neon,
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

#[cfg(feature = "enable-rayon")]
backend_test_suite! {
    mod window_rayon,
    backend = crate::NTT4x30NeonRayon,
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

// NTT CHANGE_MODE_N boundary tests.
// CHANGE_MODE_N = 1024: for n <= 1024 the AVX NTT runs fully by-block;
// for n > 1024 it first completes upper levels by-level then switches to
// by-block for the remaining levels. These suites ensure both modes are
// exercised and agree with the oracle.

// n = 1024: last size that uses by-block only.
cross_backend_test_suite! {
    mod ntt_n1024,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<10, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
    }
}

// n = 8192: large size exercising many by-level stages.
cross_backend_test_suite! {
    mod ntt_n8192,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<13, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
    }
}

// n = 16384: largest size before the AVX NTT switches to by-level mode only.
cross_backend_test_suite! {
    mod ntt_n16384,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<14, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
    }
}

// n = 32768: largest size (still by-level only) included in the test suite.
cross_backend_test_suite! {
    mod ntt_n32768,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<15, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
    }
}

#[test]
fn test_convolution_direct() {
    let module = Module::<NTT4x30Neon>::new(1 << 8);
    const FLOOR: usize = <NTT4x30Neon as poulpy_hal::layouts::Backend>::MIN_DEGREE;
    test_convolution::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_pairwise::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 50);
    // Embedded right operands one and two halvings below the module degree take distinct expansion paths.
    for gap in [1, 2] {
        test_convolution::<_, _, Standard>(&module, module.n() >> gap, 50);
        test_convolution_pairwise::<_, _, Standard>(&module, module.n() >> gap, 50);
        test_convolution_sum::<_, _, Standard>(&module, module.n() >> gap, 50);
    }
    test_convolution_sum::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 50);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_sum_rayon() {
    let module = Module::<crate::NTT4x30NeonRayon>::new(1 << 8);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_sum::<_, _, Standard>(&module, module.n() >> 1, 50);
}

#[test]
fn test_transform_domain_packed_byte_sizes() {
    use poulpy_hal::layouts::{Backend, PrepareHint};
    let (n, cols, size) = (256, 3, 5);
    let packed_bytes = n * cols * size * 4 * size_of::<u32>();
    assert_eq!(<NTT4x30Neon as Backend>::vec_znx_dft_bytes_of(n, cols, size), packed_bytes);
    assert_eq!(
        <NTT4x30Neon as Backend>::cnv_pvec_left_bytes_of(n, cols, size, PrepareHint::Reuse),
        packed_bytes
    );
    assert_eq!(
        <NTT4x30Neon as Backend>::cnv_pvec_right_bytes_of(n, cols, size, PrepareHint::Reuse),
        packed_bytes
    );
    assert_eq!(
        <NTT4x30Neon as Backend>::svp_ppol_bytes_of(n, cols, PrepareHint::Reuse),
        n * cols * 4 * size_of::<u32>()
    );
    let (rows, cols_in, cols_out) = (3, 2, 4);
    assert_eq!(
        <NTT4x30Neon as Backend>::vmp_pmat_bytes_of(n, rows, cols_in, cols_out, size, PrepareHint::Reuse),
        n * rows * cols_in * cols_out * size * 4 * size_of::<u32>()
    );
}

cross_backend_test_suite! {
    mod word_compat,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_word_compat_dft_bytes => poulpy_hal::test_suite::word_compat::test_word_compat_dft_bytes,
        test_word_compat_svp_ppol_prepare_bytes => poulpy_hal::test_suite::word_compat::test_word_compat_svp_ppol_prepare_bytes,
        test_word_compat_dft_cross_idft => poulpy_hal::test_suite::word_compat::test_word_compat_dft_cross_idft,
        test_word_compat_prepare_hint_sizes => poulpy_hal::test_suite::word_compat::test_word_compat_prepare_hint_sizes,
    }
}

cross_backend_test_suite! {
    mod word_compat_ci,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = TestParams { size: 1<<8, base2k: 50, n: 8 },
    tests = {
        test_word_compat_dft_bytes => poulpy_hal::test_suite::word_compat::test_word_compat_dft_bytes,
        test_word_compat_svp_ppol_prepare_bytes => poulpy_hal::test_suite::word_compat::test_word_compat_svp_ppol_prepare_bytes,
        test_word_compat_dft_cross_idft => poulpy_hal::test_suite::word_compat::test_word_compat_dft_cross_idft,
        test_word_compat_prepare_hint_sizes => poulpy_hal::test_suite::word_compat::test_word_compat_prepare_hint_sizes,
    }
}

// Fused-op conformance on the Rayon variant; the size crosses the parallel-work floors of the overrides that have them,
// the gadget digit layout among them.
#[cfg(feature = "enable-rayon")]
cross_backend_test_suite! {
    mod vec_znx_dft_rayon,
    backend_ref =  crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
    }
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_by_const_add_rayon() {
    let module = Module::<crate::NTT4x30NeonRayon>::new(1 << 8);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 50);
}

#[test]
fn large_ring_ntt_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT4x30Neon>(1 << 17);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn large_ring_ntt_rayon_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT4x30NeonRayon>(1 << 17);
}

#[test]
fn test_gglwe_product_digits_strided_bit_identical() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(&Module::<NTT4x30Neon>::new(64), 50);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_gglwe_product_digits_strided_bit_identical_rayon() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(
        &Module::<crate::NTT4x30NeonRayon>::new(64),
        50,
    );
}

/// Rank-one tensor on enough limbs for the convolution kernels to reduce their accumulators several times per output.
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
    let tested = Module::<NTT4x30Neon>::new(u64::from(layout.n.0));
    test_glwe_tensor_parity_for_layout::<_, _, Standard>(&layout, &[0, 51], &comparison, &tested);
    #[cfg(feature = "enable-rayon")]
    {
        let tested = Module::<crate::NTT4x30NeonRayon>::new(u64::from(layout.n.0));
        test_glwe_tensor_parity_for_layout::<_, _, Standard>(&layout, &[0, 51], &comparison, &tested);
    }
}

poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation,
    backend = crate::NTT4x30Neon,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation_rayon,
    backend = crate::NTT4x30NeonRayon,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

/// Both NEON backends against `NTT4x30Portable` through the HAL on random shapes, compared after the inverse transform:
/// the three convolutions, sums of convolutions, and the gadget product.
mod portable_parity {
    use poulpy_core::oep::GGLWEProductDigitsStridedImpl;
    use poulpy_cpu_portable::NTT4x30Portable as P;
    use poulpy_hal::{api::*, layouts::*, test_suite::*};

    use crate::NTT4x30Neon as A;
    #[cfg(feature = "enable-rayon")]
    use crate::NTT4x30NeonRayon as R;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn below(state: &mut u64, bound: usize) -> usize {
        (next(state) % bound as u64) as usize
    }

    /// Coefficients of up to 40 bits, a tenth of them at an end of that range.
    fn fill(data: &mut [u8], state: &mut u64) {
        for v in bytemuck::cast_slice_mut::<_, i64>(data) {
            let r = next(state);
            *v = match r % 10 {
                0 => (1 << 40) - 1,
                1 => -(1 << 40),
                _ => (r as i64) >> 24,
            };
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Conv {
        a_size: usize,
        b_size: usize,
        b_n: usize,
        galois: i64,
        offset: usize,
        res_size: usize,
        a_col: usize,
        b_col: usize,
        pair: (usize, usize),
        terms: usize,
    }

    impl Conv {
        /// Every fourth shape is a one-limb diagonal at offset zero, the dot product's fast shape.
        fn draw(n: usize, max_limbs: usize, case: usize, state: &mut u64) -> Self {
            let degrees: Vec<usize> = [n, n / 2, n / 8, 8].into_iter().filter(|&d| d >= 8).collect();
            let a_size = 1 + below(state, max_limbs);
            let diagonal = case.is_multiple_of(4);
            let b_size = if diagonal { 1 } else { 1 + below(state, max_limbs) };
            Self {
                a_size,
                b_size,
                b_n: degrees[below(state, degrees.len())],
                galois: [1, -1, 3, 5][below(state, 4)],
                offset: if diagonal { 0 } else { below(state, a_size + b_size + 2) },
                res_size: if diagonal { a_size } else { 1 + below(state, a_size + b_size) },
                a_col: below(state, 2),
                b_col: below(state, 2),
                pair: (below(state, 2), below(state, 2)),
                terms: below(state, 4),
            }
        }
    }

    /// The big-word result of each convolution form on backend `$be`, every column of a two-column result whose
    /// column 1 is written.
    macro_rules! conv_outputs {
        ($be:ty, $ring:ty, $n:expr, $c:expr, $ha:expr, $hb:expr, $hf:expr, $hr:expr) => {{
            let (n, c): (usize, Conv) = ($n, $c);
            let m = Module::<$be>::new(n as u64);
            let (xa, xb, xf, xr) = (
                upload_vec_znx::<$be, $ring>($ha),
                upload_vec_znx::<$be, $ring>($hb),
                upload_vec_znx::<$be, $ring>($hf),
                upload_vec_znx::<$be, $ring>($hr),
            );
            let limbs = c.a_size.max(c.b_size).max(c.res_size);
            let bytes = [
                CnvOps::<$be, $ring>::cnv_pvec_left_prepare_tmp_bytes(&m, limbs, limbs),
                CnvOps::<$be, $ring>::cnv_pvec_right_prepare_tmp_bytes(&m, limbs, limbs),
                CnvOps::<$be, $ring>::cnv_apply_dft_tmp_bytes(&m, c.offset, c.res_size, c.a_size, limbs),
                CnvOps::<$be, $ring>::cnv_pairwise_apply_dft_tmp_bytes(&m, c.offset, c.res_size, c.a_size, limbs),
                CnvOps::<$be, $ring>::cnv_apply_dft_sum_tmp_bytes(&m, c.offset, c.res_size, c.a_size, limbs),
                m.vec_znx_idft_apply_tmp_bytes(),
            ]
            .into_iter()
            .max()
            .unwrap();
            let mut scratch = ScratchOwned::<$be>::alloc(bytes);
            let mut l: CnvPVecLOwned<$be, $ring> = m.cnv_pvec_left_alloc(n, 2, c.a_size, PrepareHint::Reuse);
            let mut r: CnvPVecROwned<$be, $ring> = m.cnv_pvec_right_alloc(c.b_n, 2, c.b_size, PrepareHint::Reuse);
            let mut f: CnvPVecROwned<$be, $ring> = m.cnv_pvec_right_alloc(n, 2, c.a_size, PrepareHint::Reuse);
            m.cnv_pvec_left_prepare(&mut l.to_backend_mut(), &vec_znx_backend_ref::<$be, $ring>(&xa), &mut scratch.arena());
            m.cnv_pvec_right_prepare(&mut r.to_backend_mut(), &vec_znx_backend_ref::<$be, $ring>(&xb), &mut scratch.arena());
            m.cnv_pvec_right_prepare(&mut f.to_backend_mut(), &vec_znx_backend_ref::<$be, $ring>(&xf), &mut scratch.arena());
            let mut outputs = Vec::new();
            for form in 0..4 {
                let mut res: VecZnxDftOwned<$be, $ring> = m.vec_znx_dft_alloc(n, 2, c.res_size);
                for col in 0..2 {
                    m.vec_znx_dft_apply(1, 0, &mut res.to_backend_mut(), col, &vec_znx_backend_ref::<$be, $ring>(&xr), col);
                }
                let (lr, rr, fr) = (l.to_backend_ref(), r.to_backend_ref(), f.to_backend_ref());
                match form {
                    0 => m.cnv_apply_dft(c.offset, &mut res.to_backend_mut(), 1, &lr, c.a_col, &rr, c.b_col, c.galois, &mut scratch.arena()),
                    1 => m.cnv_apply_dft_add(c.offset, &mut res.to_backend_mut(), 1, &lr, c.a_col, &rr, c.b_col, c.galois, &mut scratch.arena()),
                    2 => m.cnv_pairwise_apply_dft(c.offset, &mut res.to_backend_mut(), 1, &lr, &fr, c.pair.0, c.pair.1, &mut scratch.arena()),
                    _ => {
                        let term = |t: usize| match t % 3 {
                            0 => CnvDftAccTerm { a: l.to_backend_ref(), a_col: c.a_col, b: r.to_backend_ref(), b_col: c.b_col, b_galois: c.galois },
                            1 => CnvDftAccTerm { a: l.to_backend_ref(), a_col: 1 - c.a_col, b: f.to_backend_ref(), b_col: c.b_col, b_galois: 1 },
                            _ => CnvDftAccTerm { a: l.to_backend_ref(), a_col: c.a_col, b: r.to_backend_ref(), b_col: 1 - c.b_col, b_galois: -1 },
                        };
                        // Up to 21 terms, so that a sum spans more than one batch of the fused kernel.
                        let count = if c.offset == 0 && c.b_size == 1 && c.res_size == c.a_size { 1 + c.terms % 3 } else { 7 * c.terms };
                        let terms: Vec<_> = (0..count).map(term).collect();
                        m.cnv_apply_dft_sum(c.offset, &mut res.to_backend_mut(), 1, &terms, &mut scratch.arena())
                    }
                }
                let mut big: VecZnxBigOwned<$be, $ring> = m.vec_znx_big_alloc(n, 2, c.res_size);
                for col in 0..2 {
                    m.vec_znx_idft_apply(&mut big.to_backend_mut(), col, &res.to_backend_ref(), col, &mut scratch.arena());
                }
                outputs.push(big.data().as_ref().to_vec());
            }
            outputs
        }};
    }

    macro_rules! conv_sweep {
        ($ring:ty, $n:expr, $cases:expr, $max_limbs:expr) => {{
            let (n, cases, max_limbs): (usize, usize, usize) = ($n, $cases, $max_limbs);
            let m = Module::<P>::new(n as u64);
            let mut state = 0x9e37_79b9_7f4a_7c15 ^ n as u64;
            for case in 0..cases {
                let c = Conv::draw(n, max_limbs, case, &mut state);
                let host = |degree: usize, size: usize, state: &mut u64| {
                    let mut h = download_vec_znx::<P, $ring>(&m.vec_znx_alloc(degree, 2, size));
                    fill(h.data_mut().as_mut(), state);
                    h
                };
                let (ha, hb, hf, hr) = (
                    host(n, c.a_size, &mut state),
                    host(c.b_n, c.b_size, &mut state),
                    host(n, c.a_size, &mut state),
                    host(n, c.res_size, &mut state),
                );
                let want = conv_outputs!(P, $ring, n, c, &ha, &hb, &hf, &hr);
                let have = conv_outputs!(A, $ring, n, c, &ha, &hb, &hf, &hr);
                for (form, (h, w)) in have.iter().zip(&want).enumerate() {
                    assert!(h == w, "convolution form {form} n={n} case={case} {c:?}");
                }
                #[cfg(feature = "enable-rayon")]
                {
                    let have = conv_outputs!(R, $ring, n, c, &ha, &hb, &hf, &hr);
                    for (form, (h, w)) in have.iter().zip(&want).enumerate() {
                        assert!(h == w, "rayon convolution form {form} n={n} case={case} {c:?}");
                    }
                }
            }
        }};
    }

    #[derive(Clone, Copy, Debug)]
    struct Gadget {
        rows: usize,
        cols_in: usize,
        cols_out: usize,
        key: usize,
        dsize: usize,
        a_size: usize,
        res_size: usize,
        product_limbs: usize,
    }

    impl Gadget {
        /// Every third shape is a rank-one key of 1, 3, 5 or 7 rows, the fast kernel's shape.
        fn draw(max_rows: usize, max_limbs: usize, case: usize, state: &mut u64) -> Self {
            let fast = case.is_multiple_of(3);
            let rows = if fast {
                [1, 3, 5, 7][below(state, 4)].min(max_rows)
            } else {
                1 + below(state, max_rows)
            };
            let dsize = if fast {
                1 + below(state, (32 / rows).min(16))
            } else {
                1 + below(state, 20)
            };
            let key = if fast {
                dsize + below(state, max_limbs.min(33) - dsize.min(max_limbs.min(33)) + 1)
            } else {
                1 + below(state, max_limbs)
            };
            let key = key.max(1);
            Self {
                rows,
                cols_in: if fast { 1 } else { 1 + below(state, 3) },
                cols_out: if fast { 2 } else { 1 + below(state, 3) },
                key,
                dsize,
                a_size: 1 + below(state, (rows * dsize + 2).min(max_limbs)),
                res_size: 1 + below(state, key),
                product_limbs: below(state, dsize + 1),
            }
        }
    }

    /// The big-word result of the gadget product on backend `$be`, from a result first set to the transform of `$hr`.
    macro_rules! gadget_output {
        ($be:ty, $ring:ty, $n:expr, $g:expr, $ha:expr, $hm:expr, $hr:expr) => {{
            let (n, g): (usize, Gadget) = ($n, $g);
            let m = Module::<$be>::new(n as u64);
            let (xa, xm, xr) = (upload_vec_znx::<$be, $ring>($ha), upload_mat_znx::<$be, $ring>($hm), upload_vec_znx::<$be, $ring>($hr));
            let bytes = [
                m.vmp_pmat_prepare_tmp_bytes(g.rows, g.cols_in, g.cols_out, g.key),
                <$be as GGLWEProductDigitsStridedImpl<$ring>>::gglwe_product_digits_strided_tmp_bytes(
                    &m, g.res_size, g.cols_in, g.a_size, g.dsize, g.rows, g.cols_in, g.cols_out, g.key,
                ),
                m.vec_znx_idft_apply_tmp_bytes(),
            ]
            .into_iter()
            .max()
            .unwrap();
            let mut scratch = ScratchOwned::<$be>::alloc(bytes);
            let mut pmat: VmpPMatOwned<$be, $ring> = m.vmp_pmat_alloc(n, g.rows, g.cols_in, g.cols_out, g.key, PrepareHint::Reuse);
            m.vmp_pmat_prepare(&mut pmat.to_backend_mut(), &MatZnxToBackendRef::<$be, $ring>::to_backend_ref(&xm), &mut scratch.arena());
            let mut a: VecZnxDftOwned<$be, $ring> = m.vec_znx_dft_alloc(n, g.cols_in, g.a_size);
            for col in 0..g.cols_in {
                m.vec_znx_dft_apply(1, 0, &mut a.to_backend_mut(), col, &vec_znx_backend_ref::<$be, $ring>(&xa), col);
            }
            let mut res: VecZnxDftOwned<$be, $ring> = m.vec_znx_dft_alloc(n, g.cols_out, g.res_size);
            for col in 0..g.cols_out {
                m.vec_znx_dft_apply(1, 0, &mut res.to_backend_mut(), col, &vec_znx_backend_ref::<$be, $ring>(&xr), col);
            }
            <$be as GGLWEProductDigitsStridedImpl<$ring>>::gglwe_product_digits_strided(
                &m,
                &mut res.to_backend_mut(),
                &a.to_backend_ref(),
                g.dsize,
                g.product_limbs,
                &pmat.to_backend_ref(),
                &mut scratch.arena(),
            );
            let mut big: VecZnxBigOwned<$be, $ring> = m.vec_znx_big_alloc(n, g.cols_out, g.res_size);
            for col in 0..g.cols_out {
                m.vec_znx_idft_apply(&mut big.to_backend_mut(), col, &res.to_backend_ref(), col, &mut scratch.arena());
            }
            big.data().as_ref().to_vec()
        }};
    }

    macro_rules! gadget_sweep {
        ($ring:ty, $n:expr, $cases:expr, $max_rows:expr, $max_limbs:expr) => {{
            let (n, cases): (usize, usize) = ($n, $cases);
            let m = Module::<P>::new(n as u64);
            let mut state = 0x6a09_e667_f3bc_c909 ^ n as u64;
            for case in 0..cases {
                let g = Gadget::draw($max_rows, $max_limbs, case, &mut state);
                let mut ha = download_vec_znx::<P, $ring>(&m.vec_znx_alloc(n, g.cols_in, g.a_size));
                fill(ha.data_mut().as_mut(), &mut state);
                let mut hm = download_mat_znx::<P, $ring>(&m.mat_znx_alloc(n, g.rows, g.cols_in, g.cols_out, g.key));
                fill(hm.data_mut().as_mut(), &mut state);
                let mut hr = download_vec_znx::<P, $ring>(&m.vec_znx_alloc(n, g.cols_out, g.res_size));
                fill(hr.data_mut().as_mut(), &mut state);
                let want = gadget_output!(P, $ring, n, g, &ha, &hm, &hr);
                assert!(gadget_output!(A, $ring, n, g, &ha, &hm, &hr) == want, "gadget product n={n} case={case} {g:?}");
                #[cfg(feature = "enable-rayon")]
                assert!(gadget_output!(R, $ring, n, g, &ha, &hm, &hr) == want, "rayon gadget product n={n} case={case} {g:?}");
            }
        }};
    }

    macro_rules! sweeps {
        ($conv:ident, $gadget:ident, $ring:ty) => {
            #[test]
            fn $conv() {
                conv_sweep!($ring, 8, 300, 40);
                conv_sweep!($ring, 64, 120, 40);
                conv_sweep!($ring, 1 << 12, 24, 20);
                conv_sweep!($ring, 1 << 16, 4, 6);
            }

            #[test]
            fn $gadget() {
                gadget_sweep!($ring, 8, 300, 12, 40);
                gadget_sweep!($ring, 64, 120, 12, 40);
                gadget_sweep!($ring, 1 << 12, 24, 5, 12);
                gadget_sweep!($ring, 1 << 16, 4, 3, 6);
            }
        };
    }

    sweeps!(convolutions_standard, gadget_product_standard, Standard);
    sweeps!(
        convolutions_conjugate_invariant,
        gadget_product_conjugate_invariant,
        ConjugateInvariant
    );
}
