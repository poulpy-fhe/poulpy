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
    },
    ring_free_tests = {
        test_vec_znx_mul_xp_minus_one_derived => poulpy_hal::test_suite::derived::test_vec_znx_mul_xp_minus_one_derived,
        test_vec_znx_mul_xp_minus_one_assign_derived => poulpy_hal::test_suite::derived::test_vec_znx_mul_xp_minus_one_assign_derived,
        test_scalar_znx_ci_embed_derived => poulpy_hal::test_suite::derived::test_scalar_znx_ci_embed_derived,
        test_ci_embed_columns => poulpy_hal::test_suite::columns::test_ci_embed_columns,
        test_vec_znx_monomial_columns => poulpy_hal::test_suite::columns::test_vec_znx_monomial_columns,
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

// The NEON transform runs each plane in blocks of `2^13` residues, after the levels that span more than a block have
// run over the whole plane: these degrees reach both, below and at the block size and one and two levels above it.

// n = 1024: one block.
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

// n = 8192: one block, the largest.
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

// n = 16384: one level over the plane, then two blocks.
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

// n = 32768: two levels over the plane, then four blocks.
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
    params = poulpy_cpu_portable::test_suite::bounded_emulation_params(TestParams { size: 1<<14, base2k: 50, n: 8 }, 256),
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

#[test]
fn gadget_product_rejects_shape_mismatch() {
    poulpy_cpu_portable::test_suite::fused::test_fused_gadget_product_rejects_shape_mismatch(&Module::<NTT4x30Neon>::new(64));
}

#[cfg(feature = "enable-rayon")]
#[test]
fn gadget_product_rejects_shape_mismatch_rayon() {
    poulpy_cpu_portable::test_suite::fused::test_fused_gadget_product_rejects_shape_mismatch(
        &Module::<crate::NTT4x30NeonRayon>::new(64),
    );
}

#[test]
fn gadget_product_rejects_zero_dsize() {
    poulpy_cpu_portable::test_suite::fused::test_fused_gadget_product_rejects_zero_dsize(&Module::<NTT4x30Neon>::new(64));
}

#[cfg(feature = "enable-rayon")]
#[test]
fn gadget_product_rejects_zero_dsize_rayon() {
    poulpy_cpu_portable::test_suite::fused::test_fused_gadget_product_rejects_zero_dsize(
        &Module::<crate::NTT4x30NeonRayon>::new(64),
    );
}
