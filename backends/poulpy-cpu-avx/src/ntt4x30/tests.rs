use std::mem::size_of;

use poulpy_hal::{backend_test_suite, cross_backend_test_suite};
use poulpy_hal::{
    layouts::{Backend, Module, PrepareHint, Standard},
    test_suite::convolution::{
        test_convolution, test_convolution_add, test_convolution_by_const, test_convolution_by_const_add,
        test_convolution_pairwise, test_convolution_sum,
    },
};

use crate::NTT4x30Avx;

cross_backend_test_suite! {
    mod vec_znx,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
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

#[test]
fn test_vmp_pmat_packed_byte_size() {
    let (n, rows, cols_in, cols_out, size) = (256, 3, 2, 4, 5);
    assert_eq!(
        <NTT4x30Avx as Backend>::vmp_pmat_bytes_of(n, rows, cols_in, cols_out, size, PrepareHint::Reuse),
        n * rows * cols_in * cols_out * size * 2 * size_of::<u64>()
    );
}

#[test]
fn test_transform_domain_packed_byte_sizes() {
    let (n, cols, size) = (256, 3, 5);
    let packed_bytes = n * cols * size * 4 * size_of::<u32>();
    assert_eq!(<NTT4x30Avx as Backend>::vec_znx_dft_bytes_of(n, cols, size), packed_bytes);
    assert_eq!(
        <NTT4x30Avx as Backend>::cnv_pvec_left_bytes_of(n, cols, size, PrepareHint::Reuse),
        packed_bytes
    );
    assert_eq!(
        <NTT4x30Avx as Backend>::cnv_pvec_right_bytes_of(n, cols, size, PrepareHint::Reuse),
        packed_bytes
    );
    assert_eq!(
        <NTT4x30Avx as Backend>::svp_ppol_bytes_of(n, cols, PrepareHint::Reuse),
        n * cols * 4 * size_of::<u32>()
    );
}

cross_backend_test_suite! {
    mod svp,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
    tests = {
        test_svp_apply_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        test_svp_apply_dft_to_dft_assign => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign,
    }
}

cross_backend_test_suite! {
    mod vec_znx_big,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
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
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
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
        test_vec_znx_dft_automorphism => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
    }
}

cross_backend_test_suite! {
    mod vmp,
    backend_ref =  poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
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
    backend = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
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
    backend = crate::NTT4x30Avx,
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

// Emulation caps the swept degree at one chunk of 256 coefficients; a native run sweeps several chunks.
cross_backend_test_suite! {
    mod sampling_reference,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<11, base2k: 50, n: 1<<11 }, 256),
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
    backend = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1 << 8, base2k: 50, n: 8 }, 256),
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
    backend = crate::NTT4x30AvxRayon,
    // Native degree crosses NORMALIZE_MIN_TASK; emulated CI bounds the degree.
    params = crate::tests::bounded_emulation_params(TestParams { size: 1 << 13, base2k: 50, n: 8 }, 256),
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
    mod lwe_matrix,
    backend = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 1<<8 }, 256),
    ring_free_tests = {
        glwe_expand_lwe_matrix_decrypt => poulpy_core::test_suite::noise::test_glwe_expand_lwe_matrix_decrypt,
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
    backend_test = crate::NTT4x30Avx,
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
    backend_test = crate::NTT4x30Avx,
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
    backend_test = crate::NTT4x30Avx,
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
    backend_test = crate::NTT4x30Avx,
    params = TestParams { size: 1<<15, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
    }
}

#[test]
fn test_convolution_direct() {
    let module = Module::<NTT4x30Avx>::new(1 << 8);
    const FLOOR: usize = <NTT4x30Avx as poulpy_hal::layouts::Backend>::MIN_DEGREE;
    test_convolution::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_pairwise::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_add::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_sum::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 50);
}

#[test]
fn test_gglwe_product_digits_strided_bit_identical() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(&Module::<NTT4x30Avx>::new(64), 50);
}
#[cfg(feature = "enable-rayon")]
#[test]
fn test_gglwe_product_digits_strided_bit_identical_rayon() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(
        &Module::<crate::NTT4x30AvxRayon>::new(64),
        50,
    );
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_gglwe_product_digits_strided_rayon_scratch_workers() {
    use poulpy_core::oep::GGLWEProductDigitsStridedImpl;

    type BE = crate::NTT4x30AvxRayon;
    let module = Module::<BE>::new(64);
    let dsize = 4;
    let digits = crate::ntt4x30::center::gadget_product_tmp_bytes(1, 28, dsize, 0);
    let one_worker = crate::ntt4x30::center::gadget_product_tmp_bytes(1, 28, dsize, 1);
    let workers = poulpy_cpu_rayon::workers(<BE as poulpy_hal::execution::ScratchWorkers>::VMP);
    let actual = <BE as GGLWEProductDigitsStridedImpl<Standard>>::gglwe_product_digits_strided_tmp_bytes(
        &module, 28, 1, 28, dsize, 7, 1, 2, 28,
    );
    assert_eq!(actual, digits + workers * (one_worker - digits));
}

// Fused-op conformance on Rayon; native degrees cross the parallel-work floors, while emulated CI bounds the degree.
#[cfg(feature = "enable-rayon")]
cross_backend_test_suite! {
    mod vec_znx_dft_rayon,
    backend_ref =  crate::NTT4x30Avx,
    backend_test = crate::NTT4x30AvxRayon,
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<14, base2k: 50, n: 8 }, 256),
    tests = {
        test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
        test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
        test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
    }
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_direct_rayon() {
    let module = Module::<crate::NTT4x30AvxRayon>::new(1 << 8);
    const FLOOR: usize = <crate::NTT4x30AvxRayon as poulpy_hal::layouts::Backend>::MIN_DEGREE;
    test_convolution::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_pairwise::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_add::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_add::<_, _, Standard>(&module, module.n(), 50);
    test_convolution_sum::<_, _, Standard>(&module, FLOOR, 50);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 50);
}

#[test]
fn large_ring_ntt_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT4x30Avx>(1 << 17);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn large_ring_ntt_rayon_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT4x30AvxRayon>(1 << 17);
}

poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation,
    backend = crate::NTT4x30Avx,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation_rayon,
    backend = crate::NTT4x30AvxRayon,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

// The fused kernels at the bootstrap degree, on both backends.
cross_backend_test_suite! {
    mod vec_znx_dft_full_degree,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = TestParams { size: 1 << 16, base2k: 50, n: 1 << 16 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
    }
}

#[cfg(feature = "enable-rayon")]
cross_backend_test_suite! {
    mod vec_znx_dft_full_degree_rayon,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30AvxRayon,
    params = TestParams { size: 1 << 16, base2k: 50, n: 1 << 16 },
    tests = {
        test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
    }
}

backend_test_suite! {
    mod convolution_full_degree,
    backend = crate::NTT4x30Avx,
    params = TestParams { size: 1 << 16, base2k: 50, n: 1 << 16 },
    tests = {
        test_convolution_embed => poulpy_hal::test_suite::convolution::test_convolution_embed,
        test_convolution_embed_right_prepare => poulpy_hal::test_suite::convolution::test_convolution_embed_right_prepare,
        test_convolution_galois => poulpy_hal::test_suite::convolution::test_convolution_galois,
    }
}

#[cfg(feature = "enable-rayon")]
backend_test_suite! {
    mod convolution_full_degree_rayon,
    backend = crate::NTT4x30AvxRayon,
    params = TestParams { size: 1 << 16, base2k: 50, n: 1 << 16 },
    tests = {
        test_convolution_embed => poulpy_hal::test_suite::convolution::test_convolution_embed,
        test_convolution_embed_right_prepare => poulpy_hal::test_suite::convolution::test_convolution_embed_right_prepare,
        test_convolution_galois => poulpy_hal::test_suite::convolution::test_convolution_galois,
    }
}

/// The instruction-level identities the build's bound checks rest on, at the ends of their input ranges:
/// `canonical` on any u64, `fold` on any i64 and `mul` up to its signed-lane limit, with extreme twiddles.
mod bound_extremes {
    use std::arch::x86_64::__m256i;

    use super::super::{
        arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, canonical},
        split::{FOLD, INVERSE, fold, mul, mul_bound, twiddle},
    };

    fn lanes(v: __m256i) -> [u64; 4] {
        unsafe { std::mem::transmute(v) }
    }
    fn vector(x: [u64; 4]) -> __m256i {
        unsafe { std::mem::transmute(x) }
    }
    fn random(count: usize) -> impl Iterator<Item = u64> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        (0..count).map(move |_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
    }

    #[test]
    fn canonical_any_word() {
        let mut words = vec![0, 1, u32::MAX as u64, 1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX];
        for &q in &Q_VEC {
            let top = u64::MAX - u64::MAX % q;
            words.extend([q - 1, q, 2 * q - 1, 2 * q, top - 1, top, u64::MAX - q]);
        }
        words.extend(random(1 << 16));
        for &v in &words {
            let got = lanes(unsafe { canonical(vector([v; 4]), vector(Q_VEC), vector(BARRETT_MU), vector(POW32)) });
            for (p, &q) in Q_VEC.iter().enumerate() {
                assert_eq!(got[p], v % q, "canonical({v}) mod {q}");
            }
        }
    }

    #[test]
    fn fold_any_i64() {
        let mut xs = vec![
            i64::MIN,
            i64::MIN + 1,
            -(1 << 32),
            -1,
            0,
            1,
            u32::MAX as i64,
            1 << 32,
            i64::MAX - 1,
            i64::MAX,
        ];
        xs.extend(random(1 << 16).map(|v| v as i64));
        for &x in &xs {
            let got = lanes(unsafe { fold(vector([x as u64; 4])) });
            for (p, &q) in Q_VEC.iter().enumerate() {
                let g = got[p] as i64;
                assert!(g.unsigned_abs() <= FOLD, "fold({x}) = {g}");
                assert_eq!((g as i128 - x as i128).rem_euclid(q as i128), 0, "fold({x}) mod {q}");
            }
        }
    }

    /// Per prime, the r with r * 2^32 = (q - 1) / 2 + k mod q.
    fn q_half(k: u64) -> [u64; 4] {
        Q_VEC.map(|q| {
            let pow = |mut b: u64, mut e: u64| {
                let mut r = 1u64;
                while e > 0 {
                    if e & 1 == 1 {
                        r = r * b % q;
                    }
                    b = b * b % q;
                    e >>= 1;
                }
                r
            };
            (q / 2 + k) * pow((1 << 32) % q, q - 2) % q
        })
    }

    #[test]
    fn mul_to_signed_limit() {
        let limit = i64::MAX - (1 << 31);
        let inv = 4 * INVERSE as i64;
        let mut xs = vec![-limit, -inv, -(1 << 31), -1, 0, 1, (1 << 31) - 1, 1 << 31, inv, limit];
        xs.extend(random(1 << 12).map(|v| (v % limit as u64) as i64 * if v & 1 == 0 { 1 } else { -1 }));
        let words: Vec<[u64; 4]> = [0u64, 1, 2]
            .into_iter()
            .map(|k| Q_VEC.map(|q| [1, q / 2, q - 1][k as usize]))
            .chain([Q_VEC.map(|q| q / 2 + 1), Q_VEC.map(|q| q - 2)])
            // Roots whose high word, r * 2^32 mod q, is at either end of the centred range.
            .chain([q_half(0), q_half(1)])
            .chain(random(64).map(|v| Q_VEC.map(|q| (v >> 3) % q)))
            .collect();
        for r in &words {
            let w = vector(std::array::from_fn(|p| twiddle(r[p], Q_VEC[p])));
            for &x in &xs {
                let got = lanes(unsafe { mul(vector([x as u64; 4]), w) });
                for (p, &q) in Q_VEC.iter().enumerate() {
                    let g = got[p] as i64;
                    assert!(g.unsigned_abs() <= mul_bound(x.unsigned_abs()), "mul({x}, {}) = {g}", r[p]);
                    let want = x as i128 * r[p] as i128;
                    assert_eq!((g as i128 - want).rem_euclid(q as i128), 0, "mul({x}, {}) mod {q}", r[p]);
                }
            }
        }
    }
}

/// The split transform against the portable NTT at every degree it takes, on both rings: the forward residues, the
/// forward of an embedded input, and the coefficients the inverse reconstructs.
mod split_parity {
    use poulpy_cpu_portable::{
        NTT4x30Portable as P,
        kernels::ntt4x30::{
            NttDFTExecute, NttFromZnx64, NttToZnx128,
            ntt::{NttTable, NttTableInv},
            primes::Primes30,
        },
    };
    use poulpy_hal::layouts::{ConjugateInvariant, MAX_RING_DEGREE, Standard};

    use super::super::{arithmetic_avx::Q_VEC, split};

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    macro_rules! check {
        ($ring:ty) => {{
            let mut state = 0x2545_f491_4f6c_dd1d;
            // One table set serves every degree, as a module of the largest degree does.
            let tables = split::SplitTables::new(8, MAX_RING_DEGREE as usize);
            for log_n in 3..=MAX_RING_DEGREE.trailing_zeros() {
                let n = 1usize << log_n;
                let forward = NttTable::<Primes30, $ring>::new(n);
                let inverse = NttTableInv::<Primes30, $ring>::new(n);
                let mut src: Vec<i64> = (0..n).map(|_| next(&mut state) as i64).collect();
                src[0] = i64::MIN;
                src[n - 1] = i64::MAX;
                let reference = |src: &[i64]| {
                    let mut full = vec![0i64; n];
                    let gap = n / src.len();
                    for (i, &v) in src.iter().enumerate() {
                        full[i * gap] = v;
                    }
                    let mut want = vec![0u64; 4 * n];
                    P::ntt_from_znx64(&mut want, &full);
                    P::ntt_dft_execute(&forward, &mut want);
                    for (i, w) in want.iter_mut().enumerate() {
                        *w %= Q_VEC[i % 4];
                    }
                    want
                };
                let mut have = vec![0u64; 4 * n];
                for gap in [1usize, 2, 4, 16] {
                    if n / gap < 1 {
                        continue;
                    }
                    let small = &src[..n / gap];
                    let want = reference(small);
                    split::forward_ring::<$ring>(&tables, n, small, &mut have);
                    for (i, (&h, &w)) in have.iter().zip(&want).enumerate() {
                        assert_eq!(
                            (h as i64).rem_euclid(Q_VEC[i % 4] as i64) as u64,
                            w,
                            "forward n={n} gap={gap} at {i}"
                        );
                    }
                }
                let mut residues = reference(&src);
                let mut packed = vec![0u32; 4 * n];
                // SAFETY: `packed` holds 4 * n words, written at stride one.
                unsafe { split::pack(packed.as_mut_ptr(), &residues, n, 1) };
                let mut have_inv = vec![0i128; n];
                split::idft_limb::<$ring>(&tables, n, &mut have_inv, &packed, &mut have);
                P::ntt_dft_execute(&inverse, &mut residues);
                let mut want_inv = vec![0i128; n];
                P::ntt_to_znx128(&mut want_inv, n, &residues);
                assert!(have_inv == want_inv, "inverse n={n}");
            }
        }};
    }

    #[test]
    fn split_matches_portable_standard() {
        check!(Standard);
    }

    #[test]
    fn split_matches_portable_conjugate_invariant() {
        check!(ConjugateInvariant);
    }
}

/// Both AVX backends against `NTT4x30Portable` through the HAL on random shapes, compared after the inverse transform:
/// the three convolutions, sums of convolutions, and the gadget product.
mod portable_parity {
    use poulpy_core::oep::GGLWEProductDigitsStridedImpl;
    use poulpy_cpu_portable::NTT4x30Portable as P;
    use poulpy_hal::{api::*, layouts::*, test_suite::*};

    use crate::NTT4x30Avx as A;
    #[cfg(feature = "enable-rayon")]
    use crate::NTT4x30AvxRayon as R;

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
        /// Every third shape is a rank-one key the fast kernel takes.
        fn draw(max_rows: usize, max_limbs: usize, case: usize, state: &mut u64) -> Self {
            let fast = case.is_multiple_of(3);
            let (rows, dsize) = if fast {
                loop {
                    let rows = (1 + below(state, 7)).min(max_rows);
                    let dsize = 1 + below(state, (32 / rows).min(16));
                    if crate::ntt4x30::center::fast_shape(rows, dsize) {
                        break (rows, dsize);
                    }
                }
            } else {
                (1 + below(state, max_rows), 1 + below(state, 20))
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
