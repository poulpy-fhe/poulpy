//! Shared test suites for `poulpy-core`, split by the question each answers.
//!
//! - [`noise`]: does this backend implement the scheme? Encrypt, operate,
//!   decrypt, compare the residual noise against the analytic bound. Judges one
//!   backend against a model, and is host-only because verification reads
//!   coefficients.
//! - [`parity`]: does this backend agree with the selected comparison backend?
//!   Run the same operation on both over identical inputs and compare integer
//!   outputs and metadata. Encryption parity also controls the sampled inputs.
//!   An already validated backend can bootstrap another through these tests.
//!
//! The two are complementary: a bound is a weak oracle (a gadget-product
//! accumulator one limb too narrow passes the key-switch noise sweep), and
//! parity alone cannot tell you the reference is right.

pub mod copy;
pub mod decryption;
pub mod encryption;
pub mod keys;
pub mod noise;
pub mod parity;
pub(crate) mod refusal;
pub mod serialization;
pub mod step_hooks;

pub use refusal::assert_refusal;

/// Registers the core noise suites for `backend`, at every swept degree.
///
/// A test generic over the ring is called as `<test>::<backend, ring>(&TestParams, &Module<backend>)`, `ring` being
/// optional and `::poulpy_hal::layouts::Standard` by default. A test without a ring parameter is called as
/// `<test>::<backend>(..)` by the form without `ring`, so that a type registering this suite on both rings runs it
/// once: `ring = ::poulpy_hal::layouts::ConjugateInvariant` registers only the ring-generic tests.
#[macro_export]
macro_rules! core_backend_test_suite {
    (
        mod $modname:ident,
        backend = $backend:ty,
        params = $params:expr $(,)?
    ) => {
        $crate::core_backend_test_suite!(
            @suite mod $modname,
            backend = $backend,
            ring = ::poulpy_hal::layouts::Standard,
            params = $params,
            ring_free_tests = {
                lwe_switching_key_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_lwe_switching_key_encrypt_sk_rejects_unset_secret,
                lwe_key_encryption_refuses_before_scratch =>
                    $crate::test_suite::noise::encryption::test_lwe_key_encryption_refuses_before_scratch,
                lwe_keyswitch => $crate::test_suite::noise::keyswitch::test_lwe_keyswitch,
                glwe_ci_embed_key_encrypt_sk_rejects_mismatched_secrets =>
                    $crate::test_suite::noise::encryption::test_glwe_ci_embed_key_encrypt_sk_rejects_mismatched_secrets,
                glwe_ci_trace_key_encrypt_sk_rejects_mismatched_secrets =>
                    $crate::test_suite::noise::encryption::test_glwe_ci_trace_key_encrypt_sk_rejects_mismatched_secrets,
                glwe_ci_key_encrypt_sk_wipes_scratch =>
                    $crate::test_suite::noise::encryption::test_glwe_ci_key_encrypt_sk_wipes_scratch,
                glwe_copy => $crate::test_suite::copy::test_glwe_copy,
                glwe_extract_int => $crate::test_suite::copy::test_glwe_extract_int,
                glwe_external_product => $crate::test_suite::noise::external_product::test_glwe_external_product,
                glwe_external_product_assign => $crate::test_suite::noise::external_product::test_glwe_external_product_assign,
                glwe_external_product_k_digit => $crate::test_suite::noise::test_glwe_external_product_k_digit,
                glwe_rotate => $crate::test_suite::noise::test_glwe_rotate,
                glwe_packing => $crate::test_suite::noise::test_glwe_packing,
                gglwe_switching_key_external_product =>
                    $crate::test_suite::noise::external_product::test_gglwe_switching_key_external_product,
                gglwe_switching_key_external_product_assign =>
                    $crate::test_suite::noise::external_product::test_gglwe_switching_key_external_product_assign,
                ggsw_external_product => $crate::test_suite::noise::external_product::test_ggsw_external_product,
                ggsw_external_product_assign => $crate::test_suite::noise::external_product::test_ggsw_external_product_assign,
                glwe_to_lwe => $crate::test_suite::noise::test_glwe_to_lwe,
                lwe_to_glwe => $crate::test_suite::noise::test_lwe_to_glwe,
                glwe_expand_lwe => $crate::test_suite::noise::test_glwe_expand_lwe,
                glwe_expand_lwe_matrix_decrypt => $crate::test_suite::noise::test_glwe_expand_lwe_matrix_decrypt,
                glwe_expand_lwe_rejects_incompatible_lwe_layout =>
                    $crate::test_suite::noise::test_glwe_expand_lwe_rejects_incompatible_lwe_layout,
                test_glwe_tensoring => $crate::test_suite::noise::glwe_tensor::test_glwe_tensoring,
                ggsw_keyswitch => $crate::test_suite::noise::keyswitch::test_ggsw_keyswitch,
                ggsw_keyswitch_assign => $crate::test_suite::noise::keyswitch::test_ggsw_keyswitch_assign,
                ggsw_keyswitch_own_layout => $crate::test_suite::noise::keyswitch::test_ggsw_keyswitch_own_layout,
                ggsw_automorphism => $crate::test_suite::noise::automorphism::test_ggsw_automorphism,
                ggsw_automorphism_assign => $crate::test_suite::noise::automorphism::test_ggsw_automorphism_assign,
            }
        );
    };
    (
        mod $modname:ident,
        backend = $backend:ty,
        ring = $ring:ty,
        params = $params:expr $(,)?
    ) => {
        $crate::core_backend_test_suite!(
            @suite mod $modname,
            backend = $backend,
            ring = $ring,
            params = $params,
            ring_free_tests = {}
        );
    };
    (
        @suite mod $modname:ident,
        backend = $backend:ty,
        ring = $ring:ty,
        params = $params:expr,
        ring_free_tests = { $($ring_free:tt)* }
    ) => {
        ::poulpy_hal::backend_test_suite!(
            mod $modname,
            backend = $backend,
            ring = $ring,
            params = $params,
            tests = {
                glwe_encrypt_sk => $crate::test_suite::noise::encryption::test_glwe_encrypt_sk,
                glwe_encrypt_sk_with_mask => $crate::test_suite::noise::encryption::test_glwe_encrypt_sk_with_mask,
                glwe_compressed_encrypt_sk => $crate::test_suite::noise::encryption::test_glwe_compressed_encrypt_sk,
                noise_refuses_before_scratch => $crate::test_suite::noise::encryption::test_noise_refuses_before_scratch,
                encryption_refuses_before_scratch => $crate::test_suite::noise::encryption::test_encryption_refuses_before_scratch,
                key_encryption_refuses_before_scratch =>
                    $crate::test_suite::noise::encryption::test_key_encryption_refuses_before_scratch,
                public_key_encryption_refuses_before_scratch =>
                    $crate::test_suite::noise::encryption::test_public_key_encryption_refuses_before_scratch,
                decryption_refuses_before_scratch => $crate::test_suite::noise::encryption::test_decryption_refuses_before_scratch,
                secret_conversion_refuses_before_scratch =>
                    $crate::test_suite::noise::encryption::test_secret_conversion_refuses_before_scratch,
                glwe_encrypt_zero_sk => $crate::test_suite::noise::encryption::test_glwe_encrypt_zero_sk,
                glwe_encrypt_pk => $crate::test_suite::noise::encryption::test_glwe_encrypt_pk,
                glwe_encrypt_pk_rejects_imprecise_key => $crate::test_suite::noise::encryption::test_glwe_encrypt_pk_rejects_imprecise_key,
                glwe_encrypt_pk_replay => $crate::test_suite::noise::encryption::test_glwe_encrypt_pk_replay,
                glwe_encrypt_zero_pk_rejects_zero_ephemeral => $crate::test_suite::noise::encryption::test_glwe_encrypt_zero_pk_rejects_zero_ephemeral,
                glwe_encrypt_zero_pk_rejects_nan_ephemeral => $crate::test_suite::noise::encryption::test_glwe_encrypt_zero_pk_rejects_nan_ephemeral,
                #[should_panic(expected = "invalid public key: rank must be at least 1")]
                glwe_public_key_alloc_rejects_rank_zero => $crate::test_suite::noise::encryption::test_glwe_public_key_alloc_rejects_rank_zero,
                lwe_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_lwe_encrypt_sk_rejects_unset_secret,
                glwe_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_glwe_encrypt_sk_rejects_unset_secret,
                glwe_compressed_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_glwe_compressed_encrypt_sk_rejects_unset_secret,
                gglwe_compressed_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_gglwe_compressed_encrypt_sk_rejects_unset_secret,
                ggsw_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_ggsw_encrypt_sk_rejects_unset_secret,
                glwe_switching_key_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_glwe_switching_key_encrypt_sk_rejects_unset_secret,
                glwe_automorphism_key_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_glwe_automorphism_key_encrypt_sk_rejects_unset_secret,
                glwe_tensor_key_encrypt_sk_rejects_unset_secret =>
                    $crate::test_suite::noise::encryption::test_glwe_tensor_key_encrypt_sk_rejects_unset_secret,
                glwe_base2k_conv => $crate::test_suite::noise::test_glwe_base2k_conversion,
                glwe_mul_relinearize_sum_rejects_no_pairs =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_relinearize_sum_rejects_no_pairs,
                glwe_mul_relinearize_sum_rejects_mismatched_layouts =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_relinearize_sum_rejects_mismatched_layouts,
                glwe_mul_relinearize_sum_rejects_unequal_lengths =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_relinearize_sum_rejects_unequal_lengths,
                glwe_mul_prepared_relinearize_sum_rejects_no_pairs =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_prepared_relinearize_sum_rejects_no_pairs,
                glwe_mul_prepared_relinearize_sum_rejects_mismatched_pairs =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_prepared_relinearize_sum_rejects_mismatched_pairs,
                glwe_mul_prepared_relinearize_sum_rejects_size_of_another_width =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_prepared_relinearize_sum_rejects_size_of_another_width,
                glwe_mul_prepared_relinearize_sum_rejects_unequal_lengths =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_mul_prepared_relinearize_sum_rejects_unequal_lengths,
                glwe_tensor_apply_prepared_rejects_mismatched_operands =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_tensor_apply_prepared_rejects_mismatched_operands,
                glwe_left_operand_prepare_rejects_size_of_another_width =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_left_operand_prepare_rejects_size_of_another_width,
                test_glwe_tensor_square => $crate::test_suite::noise::glwe_tensor::test_glwe_tensor_square,
                glwe_tensor_window_rounding => $crate::test_suite::noise::glwe_tensor::test_glwe_tensor_window_rounding,
                glwe_tensor_window_midpoint => $crate::test_suite::noise::glwe_tensor::test_glwe_tensor_window_midpoint,
                glwe_tensor_relinearize_coarsened => $crate::test_suite::parity::test_glwe_tensor_relinearize_coarsened,
                test_glwe_mul_plain => $crate::test_suite::noise::glwe_tensor::test_glwe_mul_plain,
                test_glwe_mul_plain_plaintext_degree => $crate::test_suite::noise::glwe_tensor::test_glwe_mul_plain_plaintext_degree,
                test_glwe_mul_plain_sum => $crate::test_suite::noise::glwe_tensor::test_glwe_mul_plain_sum,
                glwe_keyswitch => $crate::test_suite::noise::keyswitch::test_glwe_keyswitch,
                glwe_keyswitch_assign => $crate::test_suite::noise::keyswitch::test_glwe_keyswitch_assign,
                glwe_keyswitch_row_offset => $crate::test_suite::noise::keyswitch::test_glwe_keyswitch_row_offset,
                glwe_keyswitch_dft_add => $crate::test_suite::noise::keyswitch::test_glwe_keyswitch_dft_add,
                glwe_keyswitch_row_offset_refusals => $crate::test_suite::noise::keyswitch::test_glwe_keyswitch_row_offset_refusals,
                glwe_automorphism => $crate::test_suite::noise::automorphism::test_glwe_automorphism,
                glwe_automorphism_assign => $crate::test_suite::noise::automorphism::test_glwe_automorphism_assign,
                glwe_automorphism_accumulate => $crate::test_suite::noise::automorphism::test_glwe_automorphism_accumulate,
                glwe_automorphism_many => $crate::test_suite::noise::automorphism::test_glwe_automorphism_many,
                glwe_automorphism_coarsened => $crate::test_suite::parity::test_glwe_automorphism_coarsened,
                glwe_tensor_relinearize_cross_radix =>
                    $crate::test_suite::noise::glwe_tensor::test_glwe_tensor_relinearize_cross_radix,
                glwe_keyswitch_k_digit => $crate::test_suite::noise::test_glwe_keyswitch_k_digit,
                glwe_keyswitch_ignores_dirty_scratch =>
                    $crate::test_suite::noise::keyswitch::test_glwe_keyswitch_ignores_dirty_scratch,
                glwe_external_product_ignores_dirty_scratch =>
                    $crate::test_suite::noise::keyswitch::test_glwe_external_product_ignores_dirty_scratch,
                glwe_shift_saturates => $crate::test_suite::noise::test_glwe_shift_saturates,
                glwe_shift_exact_scratch => $crate::test_suite::noise::test_glwe_shift_exact_scratch,
                glwe_trace_assign => $crate::test_suite::noise::test_glwe_trace_assign,
                glwe_trace_sum => $crate::test_suite::noise::test_glwe_trace_sum,
                glwe_trace_coarsened => $crate::test_suite::parity::test_glwe_trace_coarsened,
                glwe_hoisted_baby_rotations_match_automorphism =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_hoisted_baby_rotations_match_automorphism,
                glwe_linear_transformation_rhs_prepare_rejects_wide_diagonal =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_rhs_prepare_rejects_wide_diagonal,
                glwe_linear_transformation_sum => $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum,
                glwe_linear_transformation_ciphertext_diagonals =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_ciphertext_diagonals,
                glwe_linear_transformation_powers_of_two =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_powers_of_two,
                glwe_linear_transformation_sum_rejects_mismatched_schedule =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_mismatched_schedule,
                glwe_linear_transformation_sum_rejects_mismatched_diagonal_width =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_mismatched_diagonal_width,
                glwe_linear_transformation_sum_rejects_mismatched_diagonal_scale =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_mismatched_diagonal_scale,
                glwe_linear_transformation_sum_rejects_mismatched_source =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_mismatched_source,
                glwe_linear_transformation_sum_rejects_no_terms =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_no_terms,
                glwe_linear_transformation_sum_rejects_unequal_lengths =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_unequal_lengths,
                glwe_linear_transformation_sum_rejects_first_term_without_giant_steps =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_first_term_without_giant_steps,
                glwe_linear_transformation_rejects_no_giant_steps =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_rejects_no_giant_steps,
                glwe_linear_transformation_rejects_empty_giant_step =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_rejects_empty_giant_step,
                glwe_linear_transformation_sum_rejects_empty_giant_step =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_empty_giant_step,
                glwe_linear_transformation_sum_rejects_missing_baby_step =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_missing_baby_step,
                glwe_linear_transformation_sum_rejects_empty_cache =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_empty_cache,
                glwe_linear_transformation_rejects_uneven_giant_step_width =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_rejects_uneven_giant_step_width,
                glwe_linear_transformation_sum_rejects_uneven_giant_step_width =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_sum_rejects_uneven_giant_step_width,
                glwe_linear_transformation_rejects_mixed_diagonal_degrees =>
                    $crate::test_suite::noise::linear_transformation::test_glwe_linear_transformation_rejects_mixed_diagonal_degrees,
                gglwe_switching_key_encrypt_sk => $crate::test_suite::noise::encryption::test_gglwe_switching_key_encrypt_sk,
                gglwe_switching_key_compressed_encrypt_sk =>
                    $crate::test_suite::noise::encryption::test_gglwe_switching_key_compressed_encrypt_sk,
                gglwe_compressed_encrypt_sk => $crate::test_suite::noise::encryption::test_gglwe_compressed_encrypt_sk,
                gglwe_encrypt_sk_rejects_unset_secret => $crate::test_suite::noise::encryption::test_gglwe_encrypt_sk_rejects_unset_secret,
                gglwe_automorphism_key_encrypt_sk => $crate::test_suite::noise::encryption::test_gglwe_automorphism_key_encrypt_sk,
                gglwe_automorphism_key_compressed_encrypt_sk =>
                    $crate::test_suite::noise::encryption::test_gglwe_automorphism_key_compressed_encrypt_sk,
                gglwe_tensor_key_encrypt_sk => $crate::test_suite::noise::encryption::test_gglwe_tensor_key_encrypt_sk,
                gglwe_tensor_key_compressed_encrypt_sk =>
                    $crate::test_suite::noise::encryption::test_gglwe_tensor_key_compressed_encrypt_sk,
                gglwe_switching_key_keyswitch => $crate::test_suite::noise::keyswitch::test_gglwe_switching_key_keyswitch,
                gglwe_switching_key_keyswitch_assign => $crate::test_suite::noise::keyswitch::test_gglwe_switching_key_keyswitch_assign,
                gglwe_switching_key_keyswitch_own_layout =>
                    $crate::test_suite::noise::keyswitch::test_gglwe_switching_key_keyswitch_own_layout,
                gglwe_copy => $crate::test_suite::noise::test_gglwe_copy,
                gglwe_automorphism_key_automorphism =>
                    $crate::test_suite::noise::automorphism::test_gglwe_automorphism_key_automorphism,
                gglwe_automorphism_key_automorphism_assign =>
                    $crate::test_suite::noise::automorphism::test_gglwe_automorphism_key_automorphism_assign,
                gglwe_automorphism_key_automorphism_own_layout =>
                    $crate::test_suite::noise::automorphism::test_gglwe_automorphism_key_automorphism_own_layout,
                gglwe_gadget_row_plaintext => $crate::test_suite::encryption::test_gglwe_gadget_row_plaintext,
                ggsw_encrypt_sk => $crate::test_suite::noise::encryption::test_ggsw_encrypt_sk,
                ggsw_encrypt_pk => $crate::test_suite::noise::encryption::test_ggsw_encrypt_pk,
                ggsw_encrypt_pk_unnormalized_plaintext =>
                    $crate::test_suite::noise::encryption::test_ggsw_encrypt_pk_unnormalized_plaintext,
                ggsw_compressed_encrypt_sk => $crate::test_suite::noise::encryption::test_ggsw_compressed_encrypt_sk,
                ggsw_copy => $crate::test_suite::noise::test_ggsw_copy,
                lwe_read_from_rejects_malformed_shape => $crate::test_suite::noise::test_lwe_read_from_rejects_malformed_shape,
                lwe_secret_from_glwe_secret_flattens_rank_and_preserves_metadata =>
                    $crate::test_suite::noise::test_lwe_secret_from_glwe_secret_flattens_rank_and_preserves_metadata,
                gglwe_product_fused_rejects_invalid_operands =>
                    $crate::test_suite::step_hooks::test_gglwe_product_fused_rejects_invalid_operands,
                gglwe_product_idft_normalize_rejects_invalid_operands =>
                    $crate::test_suite::step_hooks::test_gglwe_product_idft_normalize_rejects_invalid_operands,
                gglwe_product_idft_normalize_automorphism_rejects_invalid_operands =>
                    $crate::test_suite::step_hooks::test_gglwe_product_idft_normalize_automorphism_rejects_invalid_operands,
                gglwe_gadget_operands_from_dft_rejects_invalid_items =>
                    $crate::test_suite::step_hooks::test_gglwe_gadget_operands_from_dft_rejects_invalid_items,
                gglwe_products_idft_normalize_rejects_invalid_items =>
                    $crate::test_suite::step_hooks::test_gglwe_products_idft_normalize_rejects_invalid_items,
                gglwe_products_from_dft_rejects_invalid_items =>
                    $crate::test_suite::step_hooks::test_gglwe_products_from_dft_rejects_invalid_items,
                gglwe_gadget_dft_apply_from_dft_rejects_invalid_operands =>
                    $crate::test_suite::step_hooks::test_gglwe_gadget_dft_apply_from_dft_rejects_invalid_operands,
            },
            ring_free_tests = { $($ring_free)* }
        );
    };
}

pub use crate::core_backend_test_suite;

/// Builds precisely the advertised scratch capacity, poisoned before each operation.
/// No other operation or backend's budget can conceal an underestimate.
pub(crate) fn poisoned_scratch<BE: poulpy_hal::layouts::Backend>(bytes: usize) -> PoisonedScratch<BE> {
    PoisonedScratch {
        owned: poulpy_hal::layouts::ScratchOwned {
            data: BE::from_host_bytes(&vec![0xA5; bytes]),
            _phantom: std::marker::PhantomData,
        },
        bytes,
    }
}

/// The owner of a [`poisoned_scratch`] arena.
pub(crate) struct PoisonedScratch<BE: poulpy_hal::layouts::Backend> {
    owned: poulpy_hal::layouts::ScratchOwned<BE>,
    bytes: usize,
}

impl<BE: poulpy_hal::layouts::Backend> PoisonedScratch<BE> {
    /// The first `bytes` of the buffer: the allocation is padded to the backend's alignment, the arena is not.
    pub(crate) fn borrow(&mut self) -> poulpy_hal::layouts::ScratchArena<'_, BE> {
        self.owned.arena().split_at(self.bytes).0
    }

    /// Same as [`Self::borrow`].
    pub(crate) fn arena(&mut self) -> poulpy_hal::layouts::ScratchArena<'_, BE> {
        self.borrow()
    }
}

impl<BE: poulpy_hal::layouts::Backend> std::ops::Deref for PoisonedScratch<BE> {
    type Target = poulpy_hal::layouts::ScratchOwned<BE>;

    fn deref(&self) -> &Self::Target {
        &self.owned
    }
}

impl<BE: poulpy_hal::layouts::Backend> std::ops::DerefMut for PoisonedScratch<BE> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.owned
    }
}

/// Runs `op` on exactly `bytes` of poisoned scratch and asserts it left every
/// byte zero, as an operation that handles a secret must.
pub fn assert_wipes_scratch<BE: poulpy_hal::layouts::Backend>(
    bytes: usize,
    op: impl FnOnce(&mut poulpy_hal::layouts::ScratchArena<'_, BE>),
) {
    let mut scratch = poisoned_scratch::<BE>(bytes);
    op(&mut scratch.arena());
    assert!(
        BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0),
        "the operation left data in its scratch"
    );
}

/// Runs `op`, a call that an operation handling a secret must refuse, on exactly `bytes` of scratch poisoned
/// with `0xA5`, and returns how it ended once it asserted every scratch byte still poisoned: the refusal ran
/// before any write, so no secret outlives it unwiped. `bytes` is the operation's full query, so that only
/// the order of its checks keeps the scratch untouched.
pub fn refuse_before_scratch<BE: poulpy_hal::layouts::Backend, R>(
    bytes: usize,
    op: impl FnOnce(&mut poulpy_hal::layouts::ScratchArena<'_, BE>) -> R,
) -> std::thread::Result<R> {
    let mut scratch = poisoned_scratch::<BE>(bytes);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(&mut scratch.arena())));
    assert!(
        BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0xA5),
        "a refused call wrote into its scratch"
    );
    outcome
}

/// [`refuse_before_scratch`] for an operation refusing by a panic whose message contains `message`.
pub fn assert_refuses_before_scratch<BE: poulpy_hal::layouts::Backend>(
    bytes: usize,
    message: &str,
    op: impl FnOnce(&mut poulpy_hal::layouts::ScratchArena<'_, BE>),
) {
    let err = refuse_before_scratch::<BE, ()>(bytes, op).expect_err("the call was accepted");
    assert!(
        decryption::panic_message(&*err).contains(message),
        "the call refused with another message"
    );
}

/// Runs `call` on exactly `bytes` of scratch poisoned with `0xA5`, surrounded by guards it asserts untouched.
pub fn with_scratch<BE: poulpy_hal::layouts::Backend, R>(
    bytes: usize,
    call: impl FnOnce(&mut poulpy_hal::layouts::ScratchArena<'_, BE>) -> R,
) -> R {
    let guard = BE::scratch_aligned(64);
    let mut scratch = poulpy_hal::layouts::ScratchOwned::<BE> {
        data: BE::from_host_bytes(&vec![0xA5; guard + bytes + guard]),
        _phantom: std::marker::PhantomData,
    };
    let result = {
        let (_, rest) = scratch.arena().split_at(guard);
        let (mut exact, _) = rest.split_at(bytes);
        assert_eq!(exact.available(), bytes);
        call(&mut exact)
    };
    let host = BE::to_host_bytes(&scratch.data);
    assert!(host[..guard].iter().all(|v| *v == 0xA5), "scratch prefix overwritten");
    assert!(
        host[guard + bytes..guard + bytes + guard].iter().all(|v| *v == 0xA5),
        "scratch suffix overwritten"
    );
    result
}

/// The left and right hints of prepared pair `i`: they swap from one pair to the next, so that two pairs cover both
/// hints on each side.
pub(crate) fn prepare_hints(i: usize) -> (poulpy_hal::layouts::PrepareHint, poulpy_hal::layouts::PrepareHint) {
    use poulpy_hal::layouts::PrepareHint::{OneShot, Reuse};
    if i.is_multiple_of(2) {
        (OneShot, Reuse)
    } else {
        (Reuse, OneShot)
    }
}
