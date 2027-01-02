use poulpy_hal::{
    DEFAULTALIGN, is_aligned,
    layouts::{Backend, Module, Standard},
    test_suite::convolution::{
        test_convolution, test_convolution_add, test_convolution_by_const, test_convolution_by_const_add,
        test_convolution_pairwise, test_convolution_sum,
    },
};

use crate::NTT3x42Ifma;

#[cfg(test)]
mod ntt3x42_ifma_tests {
    use crate::ntt3x42_ifma::{
        primes::Primes42, reference::arithmetic::b_ntt3x42_ifma_to_znx128_ref, vec_znx_dft::simd_b_ntt3x42_ifma_to_znx128,
    };
    use poulpy_hal::{
        backend_test_suite, cross_backend_test_suite,
        layouts::{Backend, PrepareHint, SvpPPolOwned, VecZnxDftOwned, ZnxView, ZnxViewMut, ZnxZero},
    };

    cross_backend_test_suite! {
        mod vec_znx,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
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

    cross_backend_test_suite! {
        mod vec_znx_dft,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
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
        mod vec_znx_dft_large,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = TestParams { size: 1<<12, base2k: 50, n: 8 },
        tests = {
            test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
        }
    }

    // Native Rayon fused DFT cases cross the parallel-work floor; emulated CI bounds the degree.
    #[cfg(feature = "enable-rayon")]
    cross_backend_test_suite! {
        mod vec_znx_dft_rayon,
        backend_ref =  crate::NTT3x42Ifma,
        backend_test = crate::NTT3x42IfmaRayon,
        params = crate::tests::bounded_emulation_params(TestParams { size: 1<<14, base2k: 50, n: 8 }, 256),
        tests = {
            test_vec_znx_dft_copy => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_copy,
            test_vec_znx_dft_automorphism_add => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_automorphism_add,
            test_vec_znx_idft_normalize => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_normalize,
            test_vec_znx_big_normalize_carry => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_normalize_carry,
            test_vec_znx_gadget_decompose => poulpy_hal::test_suite::vec_znx::test_vec_znx_gadget_decompose,
        }
    }

    cross_backend_test_suite! {
        mod svp,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
        tests = {
            test_svp_apply_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft,
            test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
            test_svp_apply_dft_to_dft_assign => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign,
        }
    }

    cross_backend_test_suite! {
        mod vmp,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
        tests = {
            test_vmp_apply_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft,
            test_vmp_apply_dft_to_dft => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft,
            test_vmp_extract_selected_rows => poulpy_hal::test_suite::vmp::test_vmp_extract_selected_rows,
            test_vmp_apply_dft_to_dft_add => poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add,
            test_vmp_zero => poulpy_hal::test_suite::vmp::test_vmp_zero,
        }
    }

    cross_backend_test_suite! {
        mod vec_znx_big,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 50, n: 8 }, 256),
        tests = {
            test_vec_znx_big_add => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add,
            test_vec_znx_big_add_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_assign,
            test_vec_znx_big_add_small => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_small,
            test_vec_znx_big_add_small_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_add_small_assign,
            test_vec_znx_big_sub => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub,
            test_vec_znx_big_sub_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_sub_assign,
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
            test_vec_znx_big_automorphism => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_automorphism,
            test_vec_znx_big_automorphism_assign => poulpy_hal::test_suite::vec_znx_big::test_vec_znx_big_automorphism_assign,
        }
    }

    backend_test_suite! {
        mod derived,
        backend = crate::NTT3x42Ifma,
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
        backend = crate::NTT3x42Ifma,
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
        backend_ref = crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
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
        backend = crate::NTT3x42Ifma,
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
        backend = crate::NTT3x42IfmaRayon,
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

    // NTT size-range coverage.
    //
    // The planar IFMA NTT runs breadth-first level loops with fused head/tail
    // stages. These sizes cover the scalar-only edges, the fused tail, and
    // larger mixed-width levels, confirming bit-exact agreement with the
    // oracle.

    // n = 1024: only block-local inner levels run.
    cross_backend_test_suite! {
        mod ntt_n1024,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = TestParams { size: 1<<10, base2k: 50, n: 8 },
        tests = {
            test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
            test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        }
    }

    // n = 8192: exercises multiple breadth-first outer levels.
    cross_backend_test_suite! {
        mod ntt_n8192,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = TestParams { size: 1<<13, base2k: 50, n: 8 },
        tests = {
            test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
            test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        }
    }

    // n = 16384: large size where the working set exceeds L1.
    cross_backend_test_suite! {
        mod ntt_n16384,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = TestParams { size: 1<<14, base2k: 50, n: 8 },
        tests = {
            test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
            test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        }
    }

    // n = 32768: large size where the working set exceeds L2 on typical cores.
    cross_backend_test_suite! {
        mod ntt_n32768,
        backend_ref =  crate::NTT4x30Avx512,
        backend_test = crate::NTT3x42Ifma,
        params = TestParams { size: 1<<15, base2k: 50, n: 8 },
        tests = {
            test_vec_znx_idft_apply => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_idft_apply,
            test_svp_apply_dft_to_dft => poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft,
        }
    }

    #[test]
    fn test_packed_layout_zero_and_display() {
        const N: usize = 64;
        const COLS: usize = 2;
        const SIZE: usize = 3;

        let mut dft = VecZnxDftOwned::<crate::NTT3x42Ifma>::alloc(N, COLS, SIZE);
        let block_bytes = <crate::NTT3x42Ifma as Backend>::vec_znx_dft_bytes_of(N, 1, 1);
        let byte_len = <crate::NTT3x42Ifma as Backend>::vec_znx_dft_bytes_of(N, COLS, SIZE);
        dft.data[..byte_len].fill(0xa5);

        dft.zero_at(1, 1);

        let offset = (COLS + 1) * block_bytes;
        assert!(dft.data[..offset].iter().all(|&byte| byte == 0xa5));
        assert!(dft.data[offset..offset + block_bytes].iter().all(|&byte| byte == 0));
        assert!(dft.data[offset + block_bytes..byte_len].iter().all(|&byte| byte == 0xa5));

        let display = format!("{dft}");
        assert!(display.contains("<backend-packed representation:"));

        dft.zero();
        assert!(dft.data[..byte_len].iter().all(|&byte| byte == 0));

        let mut svp = SvpPPolOwned::<crate::NTT3x42Ifma>::alloc(N, COLS, PrepareHint::Reuse);
        let display = format!("{svp}");
        assert!(display.contains("<backend-packed representation:"));
        assert!(
            std::panic::catch_unwind(|| {
                let _ = svp.at(1, 0);
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = svp.at_mut(1, 0);
            }))
            .is_err()
        );
    }

    #[test]
    fn test_b_to_znx128_ifma_asm_edges_vs_ref() {
        const Q: [u64; 3] = <Primes42 as poulpy_hal::layouts::PrimeSet>::Q;
        let big_q = Q[0] as u128 * Q[1] as u128 * Q[2] as u128;
        // Its lazy `v1 * Q0 mod Q2` lands above `Q2`, so the Garner partial exceeds `r2 + Q2`.
        let lazy_partial = big_q - 291_356_597_044_811_121_092_742_484;
        let values = [
            0u128,
            lazy_partial,
            1,
            Q[0] as u128 - 1,
            Q[1] as u128 - 1,
            Q[2] as u128 - 1,
            big_q / 2 - 1,
            big_q / 2,
            big_q / 2 + 1,
            big_q - 2,
            big_q - 1,
            123_456_789,
            (1u128 << 63) - 1,
            (1u128 << 64) + 17,
            (1u128 << 95) + 0x12345,
            (1u128 << 120) + 0x6789,
            big_q / 3,
            (2 * big_q) / 3,
            big_q - 123_456_789,
            42,
            lazy_partial,
        ];

        fn fill_b_format(dst: &mut [u64], values: &[u128], q: &[u64; 3]) {
            let n = values.len();
            for (i, &value) in values.iter().enumerate() {
                for k in 0..3 {
                    let residue = (value % q[k] as u128) as u64;
                    dst[k * n + i] = if (i + k).is_multiple_of(2) { residue } else { residue + q[k] };
                }
            }
        }

        fn assert_matches_ref(n: usize, b: &[u64]) {
            let mut got = vec![0i128; n];
            let mut expected = vec![0i128; n];
            unsafe { simd_b_ntt3x42_ifma_to_znx128(n, &mut got, b) };
            b_ntt3x42_ifma_to_znx128_ref(n, &mut expected, b);
            assert_eq!(got, expected);
        }

        let n = values.len();
        let mut b = vec![0u64; 3 * n];
        fill_b_format(&mut b, &values, &Q);
        assert_matches_ref(n, &b);

        let mut skewed = vec![0u64; 3 * n + 1];
        fill_b_format(&mut skewed[1..], &values, &Q);
        assert_matches_ref(n, &skewed[1..]);
    }
}

#[test]
fn test_convolution_by_const_ntt3x42_ifma() {
    let module: Module<NTT3x42Ifma> = Module::<NTT3x42Ifma>::new(16);
    test_convolution_by_const::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 12);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_by_const_ntt3x42_ifma_rayon() {
    let module = Module::<crate::NTT3x42IfmaRayon>::new(16);
    test_convolution_by_const::<_, _, Standard>(&module, module.n(), 12);
    test_convolution_by_const_add::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_convolution_ntt3x42_ifma() {
    let module: Module<NTT3x42Ifma> = Module::<NTT3x42Ifma>::new(16);
    test_convolution::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_convolution_pairwise_ntt3x42_ifma() {
    let module: Module<NTT3x42Ifma> = Module::<NTT3x42Ifma>::new(16);
    test_convolution_pairwise::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_gglwe_product_digits_strided_bit_identical() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(&Module::<NTT3x42Ifma>::new(64), 50);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_gglwe_product_digits_strided_bit_identical_rayon() {
    poulpy_core::test_suite::parity::test_gglwe_product_digits_strided::<_, Standard>(
        &Module::<crate::NTT3x42IfmaRayon>::new(64),
        50,
    );
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_gglwe_product_digits_strided_rayon_scratch_workers() {
    type BE = crate::NTT3x42IfmaRayon;
    let module = Module::<BE>::new(64);
    let dsize = 4;
    let metadata = 4 * dsize * std::mem::size_of::<u64>();
    let one_worker = crate::ntt3x42_ifma::vmp::vmp_apply_digits_strided_tmp_bytes_ifma(1, 28, dsize, 7, 1, 1);
    let workers = poulpy_cpu_rayon::workers(<BE as poulpy_hal::execution::ScratchWorkers>::VMP);
    let actual = <BE as poulpy_core::oep::GGLWEProductDigitsStridedImpl<Standard>>::gglwe_product_digits_strided_tmp_bytes(
        &module, 28, 1, 28, dsize, 7, 1, 2, 28,
    );
    assert_eq!(actual, metadata + workers * (one_worker - metadata));
}

#[test]
fn test_glwe_keyswitch_noise_ntt3x42_ifma() {
    let params = poulpy_hal::test_suite::TestParams {
        size: 1 << 8,
        base2k: 50,
        n: 1 << 8,
    };
    poulpy_core::test_suite::noise::keyswitch::test_glwe_keyswitch::<_, Standard>(
        &params,
        &Module::<NTT3x42Ifma>::new(params.size as u64),
    );
}

#[test]
fn test_convolution_add_ntt3x42_ifma() {
    let module: Module<NTT3x42Ifma> = Module::<NTT3x42Ifma>::new(16);
    test_convolution_add::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_convolution_sum_ntt3x42_ifma() {
    let module = Module::<NTT3x42Ifma>::new(1 << 8);
    test_convolution_sum::<_, _, Standard>(&module, <NTT3x42Ifma as poulpy_hal::layouts::Backend>::MIN_DEGREE, 12);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
fn test_convolution_sum_ntt3x42_ifma_streaming() {
    let module = Module::<NTT3x42Ifma>::new(1 << 16);
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 52);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_sum_ntt3x42_ifma_rayon_streaming() {
    let module = Module::<crate::NTT3x42IfmaRayon>::new(1 << 16);
    let pool = ::rayon::ThreadPoolBuilder::new().num_threads(16).build().unwrap();
    pool.install(|| test_convolution_sum::<_, _, Standard>(&module, module.n(), 52));
}

#[cfg(feature = "enable-rayon")]
#[test]
fn test_convolution_sum_ntt3x42_ifma_rayon() {
    let module = Module::<crate::NTT3x42IfmaRayon>::new(1 << 8);
    test_convolution_sum::<_, _, Standard>(
        &module,
        <crate::NTT3x42IfmaRayon as poulpy_hal::layouts::Backend>::MIN_DEGREE,
        12,
    );
    test_convolution_sum::<_, _, Standard>(&module, module.n(), 12);
}

#[test]
#[should_panic(expected = "NTT3x42Ifma requires n >= 8")]
fn test_ntt3x42_ifma_rejects_too_small_ring() {
    let _ = Module::<NTT3x42Ifma>::new(4);
}

#[test]
fn test_ntt3x42_ifma_zeroed_allocation_alignment_and_padding() {
    for len in [1usize, 63, 64, 65, 4_096, (1 << 20) + 1] {
        let bytes = <NTT3x42Ifma as Backend>::alloc_zeroed_bytes(len);
        assert_eq!(bytes.len(), len.next_multiple_of(DEFAULTALIGN));
        assert!(is_aligned(bytes.as_ptr()));
        assert!(bytes.iter().all(|&byte| byte == 0));
    }
}

#[test]
fn large_ring_ntt_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT3x42Ifma>(1 << 17);
}

#[cfg(feature = "enable-rayon")]
#[test]
fn large_ring_ntt_rayon_log17() {
    poulpy_cpu_portable::test_suite::ntt::test_ntt_ring_degree::<crate::NTT3x42IfmaRayon>(1 << 17);
}

poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation,
    backend = crate::NTT3x42Ifma,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_hal::backend_test_suite! {
    mod vec_znx_dft_operand_validation_rayon,
    backend = crate::NTT3x42IfmaRayon,
    params = TestParams { size: 16, base2k: 50, n: 8 },
    tests = {
        test_vec_znx_dft_rejects_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_rejects_invalid_operands,
        test_vec_znx_dft_transforms_reject_invalid_operands => poulpy_hal::test_suite::vec_znx_dft::test_vec_znx_dft_transforms_reject_invalid_operands,
    }
}
