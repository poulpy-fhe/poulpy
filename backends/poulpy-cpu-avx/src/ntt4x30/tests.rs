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
    let metadata = 4 * dsize * std::mem::size_of::<u64>();
    let one_worker = crate::ntt4x30::vmp::vmp_apply_digits_strided_tmp_bytes_avx(1, 28, dsize, 7, 1, 1);
    let workers = poulpy_cpu_rayon::workers(<BE as poulpy_hal::execution::ScratchWorkers>::VMP);
    let actual = <BE as GGLWEProductDigitsStridedImpl<Standard>>::gglwe_product_digits_strided_tmp_bytes(
        &module, 28, 1, 28, dsize, 7, 1, 2, 28,
    );
    assert_eq!(actual, metadata + workers * (one_worker - metadata));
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

/// The fused one-limb dot product, on both executors, returns the stock per-term sum bit for bit, on right operands stored at every
/// degree from the floor to `n` and under several Galois elements, mixed across the terms of one sum.
#[cfg(feature = "enable-rayon")]
mod diagonal_parity {
    use poulpy_cpu_rayon::{RayonTaskExecutor, ntt4x30::PackedNtt4x30Base};
    use poulpy_hal::{execution::SerialTaskExecutor, layouts::*};

    use super::super::{arithmetic_avx::Q_VEC, dot};
    use crate::NTT4x30Avx;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Canonical residues, coefficient-major with the four primes adjacent, a fifth of them `q - 1`.
    fn fill(data: &mut [u32], state: &mut u64) {
        for (j, v) in data.iter_mut().enumerate() {
            let q = Q_VEC[j % 4];
            let r = next(state);
            *v = if r.is_multiple_of(5) { q - 1 } else { r % q } as u32;
        }
    }

    fn check<Rg: Ring>(n: usize, o: usize)
    where
        NTT4x30Avx: PackedNtt4x30Base<Rg>,
    {
        let module = Module::<NTT4x30Avx>::new(n as u64);
        let cols = 2;
        let mut state = 0x9e37_79b9_7f4a_7c15 ^ n as u64;
        let degrees: Vec<usize> = (0..)
            .map(|g| n >> g)
            .take_while(|&d| d >= <NTT4x30Avx as Backend>::MIN_DEGREE)
            .collect();
        let galois = [1i64, -1, 3, 5, 25, -77];
        let mut calls = 0;
        for (di, &d) in degrees.iter().enumerate() {
            for (pi, &p) in galois.iter().enumerate() {
                let count = 1 + (di + pi) % 4;
                // The first term sweeps (d, p); the others draw theirs.
                let shapes: Vec<(usize, i64)> = (0..count)
                    .map(|t| {
                        if t == 0 {
                            (d, p)
                        } else {
                            let r = next(&mut state) as usize;
                            (degrees[r % degrees.len()], galois[(r >> 8) % galois.len()])
                        }
                    })
                    .collect();
                let mut lefts: Vec<CnvPVecLOwned<NTT4x30Avx, Rg>> = Vec::new();
                let mut rights: Vec<CnvPVecROwned<NTT4x30Avx, Rg>> = Vec::new();
                for &(b_n, _) in &shapes {
                    let mut a = CnvPVecLOwned::<NTT4x30Avx, Rg>::alloc(n, cols, o, PrepareHint::Reuse);
                    let mut b = CnvPVecROwned::<NTT4x30Avx, Rg>::alloc(b_n, cols, 1, PrepareHint::Reuse);
                    fill(bytemuck::cast_slice_mut(a.data_mut()), &mut state);
                    fill(bytemuck::cast_slice_mut(b.data_mut()), &mut state);
                    lefts.push(a);
                    rights.push(b);
                }
                let terms: Vec<CnvDftAccTerm<'_, NTT4x30Avx, Rg>> = (0..count)
                    .map(|t| CnvDftAccTerm {
                        a: lefts[t].to_backend_ref(),
                        a_col: (next(&mut state) % cols as u64) as usize,
                        b: rights[t].to_backend_ref(),
                        b_col: (next(&mut state) % cols as u64) as usize,
                        b_galois: shapes[t].1,
                    })
                    .collect();
                let mut fused = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, o);
                fill(bytemuck::cast_slice_mut(fused.data_mut()), &mut state);
                let mut stock = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, o);
                stock.data_mut().copy_from_slice(fused.data());
                let mut serial = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, o);
                serial.data_mut().copy_from_slice(fused.data());
                assert!(
                    dot::cnv_apply_dft_sum::<Rg, NTT4x30Avx, RayonTaskExecutor>(0, &mut fused.to_backend_mut(), 1, &terms),
                    "fused path refused n={n} shapes={shapes:?}"
                );
                assert!(dot::cnv_apply_dft_sum::<Rg, NTT4x30Avx, SerialTaskExecutor>(
                    0,
                    &mut serial.to_backend_mut(),
                    1,
                    &terms
                ));
                <NTT4x30Avx as PackedNtt4x30Base<Rg>>::cnv_apply_dft_sum::<NTT4x30Avx, RayonTaskExecutor>(
                    &module,
                    &module,
                    0,
                    &mut stock.to_backend_mut(),
                    1,
                    &terms,
                    &mut [],
                );
                assert!(
                    fused.data()[..] == stock.data()[..],
                    "parity failed n={n} o={o} shapes={shapes:?}"
                );
                assert!(
                    serial.data()[..] == stock.data()[..],
                    "serial parity failed n={n} o={o} shapes={shapes:?}"
                );
                calls += 1;
            }
        }
        assert_eq!(calls, degrees.len() * galois.len());
    }

    #[test]
    fn diagonal_matches_stock_standard() {
        check::<Standard>(1 << 12, 3);
        check::<Standard>(1 << 16, 2);
    }

    #[test]
    fn diagonal_matches_stock_conjugate_invariant() {
        check::<ConjugateInvariant>(1 << 12, 3);
        check::<ConjugateInvariant>(1 << 16, 2);
    }
}

/// The split transform returns the stock transform's residues at every degree it takes, on both rings and at
/// every block size, forward, inverse and forward of an embedded input.
mod split_parity {
    use poulpy_hal::layouts::*;

    use super::super::{arithmetic_avx::Q_VEC, split, vec_znx_dft};
    use crate::NTT4x30Avx;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    macro_rules! check {
        ($ring:ty, $ci:expr) => {{
            let mut state = 0xd1b5_4a32_d192_ed03u64;
            for log in 3..=MAX_RING_DEGREE.trailing_zeros() {
                let n = 1usize << log;
                assert!(split::supported::<$ring>(n));
                let module = Module::<NTT4x30Avx>::new(n as u64);
                let mut src: Vec<i64> = (0..n).map(|_| (next(&mut state) as i64) >> 12).collect();
                src[0] = i64::MAX;
                src[1] = i64::MIN;
                src[n / 2] = 0;
                let raw: Vec<u32> = (0..4 * n)
                    .map(|j| {
                        let q = Q_VEC[j % 4];
                        let r = next(&mut state);
                        (if r % 5 == 0 { q - 1 } else { r % q }) as u32
                    })
                    .collect();
                let mut tmp = vec![0u64; 4 * n];
                let mut want_fwd = vec![0u32; 4 * n];
                vec_znx_dft::dft_limb_wide::<$ring>(&module, n, &mut tmp, &src);
                unsafe { vec_znx_dft::pack_limb_q120(n, &mut want_fwd, &tmp) };
                let mut want_inv = vec![0i128; n];
                vec_znx_dft::idft_limb::<$ring>(&module, n, &mut want_inv, &raw, &mut tmp);
                for gap in [2usize, 4, 16] {
                    if n / gap < 1 {
                        continue;
                    }
                    let small = &src[..n / gap];
                    vec_znx_dft::dft_limb_wide::<$ring>(&module, n, &mut tmp, small);
                    let mut want = vec![0u32; 4 * n];
                    unsafe { vec_znx_dft::pack_limb_q120(n, &mut want, &tmp) };
                    split::forward_ring_embedded::<$ring>(n, small, &mut tmp);
                    let mut have = vec![0u32; 4 * n];
                    unsafe { split::pack(have.as_mut_ptr(), &tmp, n, 1) };
                    assert!(have == want, "embedded forward n={n} gap={gap}");
                }
                for (i, block) in [64usize, 256, 1024, 4096, 65536].into_iter().enumerate() {
                    let mut have_fwd = vec![0u32; 4 * n];
                    match block {
                        64 => split::forward::<$ci, 64>(&src, &mut tmp),
                        256 => split::forward::<$ci, 256>(&src, &mut tmp),
                        1024 => split::forward::<$ci, 1024>(&src, &mut tmp),
                        4096 => split::forward::<$ci, 4096>(&src, &mut tmp),
                        _ => split::forward::<$ci, 65536>(&src, &mut tmp),
                    }
                    unsafe { split::pack(have_fwd.as_mut_ptr(), &tmp, n, 1) };
                    assert!(have_fwd == want_fwd, "forward n={n} block={block}");
                    let mut have_inv = vec![0i128; n];
                    match block {
                        64 => split::inverse::<$ci, 64>(&raw, &mut tmp),
                        256 => split::inverse::<$ci, 256>(&raw, &mut tmp),
                        1024 => split::inverse::<$ci, 1024>(&raw, &mut tmp),
                        4096 => split::inverse::<$ci, 4096>(&raw, &mut tmp),
                        _ => split::inverse::<$ci, 65536>(&raw, &mut tmp),
                    }
                    if i % 2 == 0 {
                        split::reconstruct::<true>(&tmp, &mut have_inv);
                    } else {
                        split::reconstruct::<false>(&tmp, &mut have_inv);
                    }
                    assert!(have_inv == want_inv, "inverse n={n} block={block}");
                }
            }
        }};
    }

    #[test]
    fn split_matches_stock_standard() {
        check!(Standard, false);
    }

    #[test]
    fn split_matches_stock_conjugate_invariant() {
        check!(ConjugateInvariant, true);
    }
}

/// The fused convolutions return the stock convolution's residues for every shape: `cnv_apply_dft`,
/// `cnv_apply_dft_add`, `cnv_pairwise_apply_dft` and sums of any number of terms, on both executors.
#[cfg(feature = "enable-rayon")]
mod convolution_parity {
    use poulpy_cpu_portable::kernels::ntt4x30::vec_znx_dft::NttMetaHandle;
    use poulpy_cpu_rayon::RayonTaskExecutor;
    use poulpy_hal::{
        execution::{SerialTaskExecutor, TaskExecutor},
        layouts::*,
    };

    use super::super::{arithmetic_avx::Q_VEC, convolution, dot};
    use crate::NTT4x30Avx;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn fill(data: &mut [u32], state: &mut u64) {
        for (j, v) in data.iter_mut().enumerate() {
            let q = Q_VEC[j % 4];
            let r = next(state);
            *v = if r.is_multiple_of(5) { q - 1 } else { r % q } as u32;
        }
    }

    struct Shape {
        a_size: usize,
        b_n: usize,
        b_size: usize,
        galois: i64,
    }

    fn shapes(n: usize, state: &mut u64, count: usize, max_limbs: usize) -> Vec<Shape> {
        let degrees: Vec<usize> = [n, n / 2, n / 8, 8].into_iter().filter(|&d| d >= 8 && d <= n).collect();
        (0..count)
            .map(|_| {
                let r = next(state) as usize;
                Shape {
                    a_size: r % (max_limbs + 1),
                    b_n: degrees[(r >> 8) % degrees.len()],
                    b_size: (r >> 16) % (max_limbs + 1),
                    galois: [1i64, -1, 3, 5][(r >> 24) % 4],
                }
            })
            .collect()
    }

    fn check<Rg: Ring, E: TaskExecutor>(n: usize, cases: usize, max_limbs: usize)
    where
        NTT4x30Avx: poulpy_cpu_rayon::ntt4x30::PackedNtt4x30Base<Rg>,
    {
        let module = Module::<NTT4x30Avx>::new(n as u64);
        let meta = module.get_bbc_meta();
        let cols = 2;
        let mut state = 0x2545_f491_4f6c_dd1d ^ n as u64;
        for case in 0..cases {
            let shape = &shapes(n, &mut state, 1, max_limbs)[0];
            let res_size = (next(&mut state) as usize) % (shape.a_size + shape.b_size + 3);
            let offset = (next(&mut state) as usize) % (shape.a_size + shape.b_size + 3);
            let mut a = CnvPVecLOwned::<NTT4x30Avx, Rg>::alloc(n, cols, shape.a_size, PrepareHint::Reuse);
            let mut b = CnvPVecROwned::<NTT4x30Avx, Rg>::alloc(shape.b_n, cols, shape.b_size, PrepareHint::Reuse);
            fill(bytemuck::cast_slice_mut(a.data_mut()), &mut state);
            fill(bytemuck::cast_slice_mut(b.data_mut()), &mut state);
            let mut start = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, res_size);
            fill(bytemuck::cast_slice_mut(start.data_mut()), &mut state);
            let label = format!(
                "n={n} case={case} a={} b={}x{} galois={} res={res_size} offset={offset}",
                shape.a_size, shape.b_n, shape.b_size, shape.galois
            );
            let run = |fused: bool, form: usize| {
                let mut res = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, res_size);
                res.data_mut().copy_from_slice(start.data());
                let (ar, br) = (a.to_backend_ref(), b.to_backend_ref());
                let mut rm = res.to_backend_mut();
                unsafe {
                    match (fused, form) {
                        (true, 0) => assert!(dot::convolve::<Rg, NTT4x30Avx, E, false, false>(
                            &module,
                            offset,
                            &mut rm,
                            1,
                            &ar,
                            0,
                            0,
                            &br,
                            1,
                            1,
                            shape.galois
                        )),
                        (true, 1) => assert!(dot::convolve::<Rg, NTT4x30Avx, E, false, true>(
                            &module,
                            offset,
                            &mut rm,
                            1,
                            &ar,
                            1,
                            1,
                            &br,
                            0,
                            0,
                            shape.galois
                        )),
                        (true, _) => assert!(dot::convolve::<Rg, NTT4x30Avx, E, true, false>(
                            &module, offset, &mut rm, 1, &ar, 0, 1, &br, 0, 1, 1
                        )),
                        (false, 0) => convolution::cnv_apply_dft::<NTT4x30Avx, E, Rg>(
                            &module,
                            meta,
                            offset,
                            &mut rm,
                            1,
                            &ar,
                            0,
                            &br,
                            1,
                            shape.galois,
                        ),
                        (false, 1) => convolution::cnv_apply_dft_add::<NTT4x30Avx, E, Rg>(
                            &module,
                            meta,
                            offset,
                            &mut rm,
                            1,
                            &ar,
                            1,
                            &br,
                            0,
                            shape.galois,
                        ),
                        (false, _) => convolution::cnv_pairwise_apply_dft::<NTT4x30Avx, E, Rg>(
                            &module, meta, offset, &mut rm, 1, &ar, &br, 0, 1,
                        ),
                    }
                }
                res.data().to_vec()
            };
            for (form, name) in ["apply", "add", "pairwise"].into_iter().enumerate() {
                assert!(run(true, form) == run(false, form), "{name} {label}");
            }
        }
        // Sums of 0 to 9 terms of mixed shapes.
        for count in 0..10 {
            let shapes = shapes(n, &mut state, count, max_limbs);
            let res_size = (next(&mut state) as usize) % (2 * max_limbs + 2);
            let offset = (next(&mut state) as usize) % 4;
            let mut lefts = Vec::new();
            let mut rights = Vec::new();
            for s in &shapes {
                let mut a = CnvPVecLOwned::<NTT4x30Avx, Rg>::alloc(n, cols, s.a_size, PrepareHint::Reuse);
                let mut b = CnvPVecROwned::<NTT4x30Avx, Rg>::alloc(s.b_n, cols, s.b_size, PrepareHint::Reuse);
                fill(bytemuck::cast_slice_mut(a.data_mut()), &mut state);
                fill(bytemuck::cast_slice_mut(b.data_mut()), &mut state);
                lefts.push(a);
                rights.push(b);
            }
            let terms: Vec<CnvDftAccTerm<'_, NTT4x30Avx, Rg>> = (0..count)
                .map(|t| CnvDftAccTerm {
                    a: lefts[t].to_backend_ref(),
                    a_col: (next(&mut state) % 2) as usize,
                    b: rights[t].to_backend_ref(),
                    b_col: (next(&mut state) % 2) as usize,
                    b_galois: shapes[t].galois,
                })
                .collect();
            let mut fused = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, res_size);
            fill(bytemuck::cast_slice_mut(fused.data_mut()), &mut state);
            let mut stock = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols, res_size);
            stock.data_mut().copy_from_slice(fused.data());
            assert!(dot::cnv_apply_dft_sum::<Rg, NTT4x30Avx, E>(
                offset,
                &mut fused.to_backend_mut(),
                1,
                &terms
            ));
            {
                let mut rm = stock.to_backend_mut();
                match terms.split_first() {
                    None => {
                        for limb in 0..res_size {
                            bytemuck::cast_slice_mut::<_, u32>(rm.at_mut(1, limb)).fill(0);
                        }
                    }
                    Some((first, rest)) => unsafe {
                        convolution::cnv_apply_dft::<NTT4x30Avx, E, Rg>(
                            &module,
                            meta,
                            offset,
                            &mut rm,
                            1,
                            &first.a,
                            first.a_col,
                            &first.b,
                            first.b_col,
                            first.b_galois,
                        );
                        for t in rest {
                            convolution::cnv_apply_dft_add::<NTT4x30Avx, E, Rg>(
                                &module, meta, offset, &mut rm, 1, &t.a, t.a_col, &t.b, t.b_col, t.b_galois,
                            );
                        }
                    },
                }
            }
            assert!(
                fused.data()[..] == stock.data()[..],
                "sum n={n} terms={count} res={res_size} offset={offset}"
            );
        }
    }

    fn all<Rg: Ring>()
    where
        NTT4x30Avx: poulpy_cpu_rayon::ntt4x30::PackedNtt4x30Base<Rg>,
    {
        check::<Rg, SerialTaskExecutor>(8, 60, 40);
        check::<Rg, RayonTaskExecutor>(64, 200, 40);
        check::<Rg, SerialTaskExecutor>(64, 100, 6);
        check::<Rg, RayonTaskExecutor>(1 << 12, 40, 34);
        check::<Rg, RayonTaskExecutor>(1 << 16, 6, 6);
    }

    #[test]
    fn convolutions_match_stock_standard() {
        all::<Standard>();
    }

    #[test]
    fn convolutions_match_stock_conjugate_invariant() {
        all::<ConjugateInvariant>();
    }
}

/// The fused gadget product returns the stock product's residues for every shape: rank, rows, `dsize`,
/// sizes and `product_limbs`, on both executors.
#[cfg(feature = "enable-rayon")]
mod gadget_parity {
    use poulpy_cpu_rayon::RayonTaskExecutor;
    use poulpy_hal::{
        execution::{SerialTaskExecutor, TaskExecutor},
        layouts::*,
    };

    use super::super::{arithmetic_avx::Q_VEC, center, vmp};
    use crate::NTT4x30Avx;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn residue(state: &mut u64, prime: usize) -> u32 {
        let q = Q_VEC[prime];
        let r = next(state);
        (if r.is_multiple_of(5) { q - 1 } else { r % q }) as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn case<Rg: Ring, E: TaskExecutor>(
        n: usize,
        cols_in: usize,
        cols_out: usize,
        rows: usize,
        dsize: usize,
        a_size: usize,
        k: usize,
        res_size: usize,
        product_limbs: usize,
        state: &mut u64,
    ) {
        let module = Module::<NTT4x30Avx>::new(n as u64);
        let mut a = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols_in, a_size);
        for (j, v) in bytemuck::cast_slice_mut::<_, u32>(a.data_mut()).iter_mut().enumerate() {
            *v = residue(state, j % 4);
        }
        let mut pmat = VmpPMatOwned::<NTT4x30Avx, Rg>::alloc(n, rows, cols_in, cols_out, k, PrepareHint::Reuse);
        // Plane p of the key packs primes 2p and 2p + 1 in the low and high half of each word.
        let pair_words = n / 4 * cols_out * k * cols_in * rows * 4;
        for (j, v) in bytemuck::cast_slice_mut::<_, u32>(pmat.data_mut()).iter_mut().enumerate() {
            *v = residue(state, 2 * (j / 2 / pair_words) + j % 2);
        }
        let mut start = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols_out, res_size);
        for (j, v) in bytemuck::cast_slice_mut::<_, u32>(start.data_mut()).iter_mut().enumerate() {
            *v = residue(state, j % 4);
        }
        let mut fused = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols_out, res_size);
        fused.data_mut().copy_from_slice(start.data());
        let mut stock = VecZnxDftOwned::<NTT4x30Avx, Rg>::alloc(n, cols_out, res_size);
        stock.data_mut().copy_from_slice(start.data());
        assert!(center::try_gadget_product::<E, Rg, NTT4x30Avx>(
            &mut fused.to_backend_mut(),
            &a.to_backend_ref(),
            dsize,
            product_limbs,
            &pmat.to_backend_ref(),
        ));
        let bytes = vmp::vmp_apply_digits_strided_tmp_bytes_avx(cols_in, a_size, dsize, rows, cols_in, 8);
        let mut tmp = vec![0u64; bytes / 8];
        vmp::vmp_apply_dft_to_dft_digits_strided_avx::<Rg, E>(
            &module,
            &mut stock.to_backend_mut(),
            &a.to_backend_ref(),
            dsize,
            product_limbs,
            &pmat.to_backend_ref(),
            &mut tmp,
        );
        assert!(
            fused.data()[..] == stock.data()[..],
            "n={n} cols {cols_in}->{cols_out} rows={rows} dsize={dsize} a={a_size} k={k} res={res_size} limbs={product_limbs}"
        );
    }

    fn sweep<Rg: Ring, E: TaskExecutor>(n: usize, cases: usize, max_limbs: usize) {
        let mut state = 0x9e37_79b9_7f4a_7c15 ^ (n as u64) << 7;
        for _ in 0..cases {
            let r = next(&mut state) as usize;
            let (cols_in, cols_out) = (1 + r % 3, 1 + (r >> 4) % 3);
            let rows = 1 + (r >> 8) % 12;
            let dsize = 1 + (r >> 12) % 20;
            let a_size = (r >> 20) % (max_limbs + 6);
            let k = 1 + (r >> 28) % max_limbs;
            let res_size = (r >> 36) % (k + 4);
            let product_limbs = (r >> 44) % (dsize + 2);
            case::<Rg, E>(
                n,
                cols_in,
                cols_out,
                rows,
                dsize,
                a_size,
                k,
                res_size,
                product_limbs,
                &mut state,
            );
        }
        // Rank-one shapes of the bootstrap kind, which the fast kernel takes.
        for rows in [1, 3, 5, 7] {
            for dsize in [1, 2, 4] {
                let a_size = (dsize * rows).min(max_limbs);
                let k = (a_size + 2).min(33);
                case::<Rg, E>(n, 1, 2, rows, dsize, a_size, k, k - dsize + 1, dsize, &mut state);
            }
        }
    }

    fn all<Rg: Ring>() {
        sweep::<Rg, SerialTaskExecutor>(8, 300, 40);
        sweep::<Rg, RayonTaskExecutor>(64, 300, 40);
        sweep::<Rg, RayonTaskExecutor>(1 << 12, 25, 30);
        sweep::<Rg, RayonTaskExecutor>(1 << 16, 2, 8);
    }

    #[test]
    fn gadget_product_matches_stock_standard() {
        all::<Standard>();
    }

    #[test]
    fn gadget_product_matches_stock_conjugate_invariant() {
        all::<ConjugateInvariant>();
    }
}

/// The instruction-level identities the build's bound checks rest on, at the ends of their input ranges:
/// `canonical` on any u64, `fold` on any i64 and `mul` up to its signed-lane limit, with extreme twiddles.
mod bound_extremes {
    use std::arch::x86_64::__m256i;

    use super::super::{
        arithmetic_avx::{BARRETT_MU, POW32, Q_VEC},
        center::canonical,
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
