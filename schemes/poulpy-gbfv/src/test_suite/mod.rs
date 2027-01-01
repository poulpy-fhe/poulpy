//! Backend-generic conformance suites of `poulpy-gbfv`, split by the question each answers.
//!
//! - [`noise`]: does this backend implement the scheme? Each test runs one operation and checks it against its model
//!   on the host: the slots or the message the result decrypts to, its metadata, its noise budget and every refusal.
//!   It judges one backend against a model. A backend registers it with
//!   [`gbfv_backend_test_suite!`](crate::gbfv_backend_test_suite).
//! - [`parity`]: does this backend agree with a comparison backend? The same operation runs on both over identical
//!   inputs, and the outputs are compared digit for digit with their metadata. A backend registers it with
//!   [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite) and, for the randomized encryption,
//!   [`gbfv_encryption_parity_test_suite!`](crate::gbfv_encryption_parity_test_suite).
//!
//! The two are complementary: a model is a weak oracle for the digits a backend writes, and parity alone cannot tell
//! that the comparison backend is right. Both build on the fixtures of the crate-private `helpers` module. Re-exported
//! here: [`GBFVEncryptionTestModule`] and [`GBFVBootstrappingTestModule`], the bounds the suite functions place on a
//! backend's module, and the
//! bootstrapping runs and steps the bootstrapping benchmarks time ([`GBFVBootstrappingRun`], [`GBFVBootstrappingStep`],
//! [`GBFVBootstrappingStep::n14`]).

pub(crate) mod helpers;
pub mod noise;
pub mod parity;

pub use helpers::{
    bootstrapping::{GBFVBootstrappingRun, GBFVBootstrappingStep, GBFVBootstrappingTestModule},
    encryption::GBFVEncryptionTestModule,
};

/// Registers the functional suite for the backend `$backend` in a module `$name`. With
/// `base2k_47`, for a backend taking the 47-bit digits of
/// [`GBFVBootstrappingPreset::N14_BASE2K_47`](crate::presets::GBFVBootstrappingPreset::N14_BASE2K_47)
/// at degree `2^14`, the module also gets the ignored
/// `gbfv_bootstrapping_calibration_n14_base2k_47_ring`, `_field` and `_field_lifted`, the
/// calibrations of that set's presets, and `gbfv_bootstrap_arithmetic_n14_base2k_47`.
#[macro_export]
macro_rules! gbfv_backend_test_suite {
    (mod $name:ident, backend = $backend:ty, base2k_47 $(,)?) => {
        $crate::gbfv_backend_test_suite!(@suite $name, $backend, {
            #[test]
            #[ignore = "five bootstrappings at a ring of degree 2^14"]
            fn gbfv_bootstrap_arithmetic_n14_base2k_47() {
                noise::bootstrapping::test_gbfv_bootstrap_arithmetic_n14(
                    &Module::<$backend>::new(1 << 14),
                    &$crate::presets::GBFVBootstrappingPreset::N14_BASE2K_47,
                );
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_base2k_47_ring() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_ring_with(
                    &Module::<$backend>::new(1 << 14),
                    &$crate::presets::GBFVBootstrappingPreset::N14_BASE2K_47,
                );
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_base2k_47_field() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_field_with(
                    &Module::<$backend>::new(1 << 14),
                    &$crate::presets::GBFVBootstrappingPreset::N14_BASE2K_47,
                );
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_base2k_47_field_lifted() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_field_lifted_with(
                    &Module::<$backend>::new(1 << 14),
                    &$crate::presets::GBFVBootstrappingPreset::N14_BASE2K_47,
                );
            }
        });
    };
    (mod $name:ident, backend = $backend:ty $(,)?) => {
        $crate::gbfv_backend_test_suite!(@suite $name, $backend, {});
    };
    (@suite $name:ident, $backend:ty, { $($extra:tt)* }) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;
            use $crate::test_suite::noise;

            fn module() -> Module<$backend> {
                Module::<$backend>::new(512)
            }

            #[test]
            fn gbfv_encode_decode_slots_host_round_trip() {
                noise::encoding::test_gbfv_encode_decode_slots_host_round_trip(&module());
            }

            #[test]
            fn gbfv_encode_slots_host_takes_slot_values() {
                noise::encoding::test_gbfv_encode_slots_host_takes_slot_values(&module());
            }

            #[test]
            fn gbfv_encode_decode_slots_host_automorphisms() {
                noise::encoding::test_gbfv_encode_decode_slots_host_automorphisms(&module());
            }

            #[test]
            fn gbfv_encode_decode_slots_host_pointwise_product() {
                noise::encoding::test_gbfv_encode_decode_slots_host_pointwise_product(&module());
            }

            #[test]
            fn gbfv_encode_decode_slots_host_rejects_invalid_shapes() {
                noise::encoding::test_gbfv_encode_decode_slots_host_rejects_invalid_shapes(&module());
            }

            #[test]
            fn gbfv_batch_encoder_new_rejects_degree_above_module() {
                noise::encoding::test_gbfv_batch_encoder_new_rejects_degree_above_module(&module());
            }

            #[test]
            fn gbfv_bootstrapping_moduli() {
                noise::bootstrapping_moduli::test_gbfv_bootstrapping_moduli(&module());
            }

            #[test]
            fn gbfv_mod_up() {
                noise::mod_up::test_gbfv_mod_up(&module());
            }

            #[test]
            fn gbfv_mod_up_decrypts() {
                noise::mod_up::test_gbfv_mod_up_decrypts(&module());
            }

            #[test]
            fn gbfv_mod_up_rejects_invalid_operands() {
                noise::mod_up::test_gbfv_mod_up_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_mod_raise() {
                noise::mod_raise::test_gbfv_mod_raise(&module());
            }

            #[test]
            fn gbfv_mod_raise_lifted() {
                noise::mod_raise::test_gbfv_mod_raise_lifted(&module());
            }

            #[test]
            fn gbfv_mod_raise_rejects_invalid_operands() {
                noise::mod_raise::test_gbfv_mod_raise_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_scaled_trace() {
                noise::scaled_trace::test_gbfv_scaled_trace(&module());
            }

            #[test]
            fn gbfv_scaled_trace_rejects_invalid_operands() {
                noise::scaled_trace::test_gbfv_scaled_trace_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_moduli_with_t_square() {
                noise::bootstrapping_moduli::test_gbfv_bootstrapping_moduli_with_t_square(&module());
            }

            #[test]
            fn gbfv_switch_ptxt_mod() {
                noise::bootstrapping_moduli::test_gbfv_switch_ptxt_mod(&module());
            }

            #[test]
            fn gbfv_switch_ptxt_mod_rejects_invalid_operands() {
                noise::bootstrapping_moduli::test_gbfv_switch_ptxt_mod_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_context() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_context(&module());
            }

            #[test]
            fn gbfv_bootstrapping_context_one_slot() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_context_one_slot(&module());
            }

            #[test]
            fn gbfv_bootstrapping_context_rejects_invalid_parameters() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_context_rejects_invalid_parameters(&module());
            }

            #[test]
            fn gbfv_bootstrapping_keys() {
                noise::bootstrapping_keys::test_gbfv_bootstrapping_keys(&module());
            }

            #[test]
            fn gbfv_bootstrapping_keys_rejects_invalid_operands() {
                noise::bootstrapping_keys::test_gbfv_bootstrapping_keys_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_keys_serialization() {
                noise::bootstrapping_keys::test_gbfv_bootstrapping_keys_serialization(&module());
            }

            #[test]
            fn gbfv_bootstrap_one_slot() {
                noise::bootstrapping::test_gbfv_bootstrap_one_slot(&module());
            }

            #[test]
            fn gbfv_bootstrap_ring_t_square_generator() {
                noise::bootstrapping::test_gbfv_bootstrap_ring_t_square_generator(&module());
            }

            #[test]
            fn gbfv_bootstrap_field_lifted() {
                noise::bootstrapping::test_gbfv_bootstrap_field_lifted(&module());
            }

            #[test]
            fn gbfv_bootstrap_arithmetic() {
                noise::bootstrapping::test_gbfv_bootstrap_arithmetic(&module());
            }

            #[test]
            fn gbfv_bootstrap_levels() {
                noise::bootstrapping::test_gbfv_bootstrap_levels(&module());
            }

            #[test]
            fn gbfv_bootstrap_carved_width() {
                noise::bootstrapping::test_gbfv_bootstrap_carved_width(&module());
            }

            #[test]
            fn gbfv_bootstrap_steps() {
                noise::bootstrapping::test_gbfv_bootstrap_steps(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_one_seed() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_one_seed(&module());
            }

            #[test]
            fn gbfv_bootstrap_rejects_invalid_operands() {
                noise::bootstrapping::test_gbfv_bootstrap_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_rejects_invalid_parameters() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_rejects_invalid_parameters(&module());
            }

            #[test]
            fn gbfv_mod_switch() {
                noise::mod_switch::test_gbfv_mod_switch(&module());
            }

            #[test]
            fn gbfv_eval_poly_level_drop() {
                noise::polynomial_evaluation::test_gbfv_eval_poly_level_drop(&module());
            }

            #[test]
            fn gbfv_bootstrap_field_lut_symmetry() {
                noise::bootstrapping::test_gbfv_bootstrap_field_lut_symmetry(&module());
            }

            #[test]
            fn gbfv_bootstrap_defining_moduli_on_ciphertexts() {
                noise::bootstrapping::test_gbfv_bootstrap_defining_moduli_on_ciphertexts(&module());
            }

            #[test]
            #[ignore = "the bootstrapping preset, a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrap_ring() {
                noise::bootstrapping::test_gbfv_bootstrap_ring(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "the bootstrapping preset, a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrap_field() {
                noise::bootstrapping::test_gbfv_bootstrap_field(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "the bootstrapping preset, a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrap_field_lifted_n14() {
                noise::bootstrapping::test_gbfv_bootstrap_field_lifted_n14(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "five bootstrappings at a ring of degree 2^14"]
            fn gbfv_bootstrap_arithmetic_n14() {
                noise::bootstrapping::test_gbfv_bootstrap_arithmetic_n14(
                    &Module::<$backend>::new(1 << 14),
                    &$crate::presets::GBFVBootstrappingPreset::N14_BASE2K_17,
                );
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_ring() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_ring(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_field() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_field(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "two bootstrappings at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_field_lifted() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_n14_field_lifted(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            fn gbfv_bootstrapping_calibration_four_slots_ring() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_four_slots_ring(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_four_slots_field() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_four_slots_field(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_four_slots_field_lifted() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_four_slots_field_lifted(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_one_slot_ring() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_one_slot_ring(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_one_slot_field() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_one_slot_field(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_one_slot_field_lifted() {
                noise::bootstrapping_context::test_gbfv_bootstrapping_calibration_one_slot_field_lifted(&module());
            }

            #[test]
            fn gbfv_encode_slots() {
                noise::encoding::test_gbfv_encode_slots(&module());
            }

            #[test]
            fn gbfv_encode_slots_balance_point() {
                noise::encoding::test_gbfv_encode_slots_balance_point(&module());
            }

            #[test]
            fn gbfv_decode_slots() {
                noise::encoding::test_gbfv_decode_slots(&module());
            }

            #[test]
            fn gbfv_encode_slots_rejects_invalid_operands() {
                noise::encoding::test_gbfv_encode_slots_rejects_invalid_operands(
                    &module(),
                    &Module::<$backend>::new(<$backend as ::poulpy_hal::layouts::Backend>::MIN_DEGREE as u64),
                );
            }

            #[test]
            fn gbfv_decode_slots_rejects_invalid_operands() {
                noise::encoding::test_gbfv_decode_slots_rejects_invalid_operands(
                    &module(),
                    &Module::<$backend>::new(<$backend as ::poulpy_hal::layouts::Backend>::MIN_DEGREE as u64),
                );
            }

            #[test]
            fn gbfv_encode_slots_host_rejects_invalid_operands() {
                noise::encoding::test_gbfv_encode_slots_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_decode_slots_host_rejects_invalid_operands() {
                noise::encoding::test_gbfv_decode_slots_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_encode_slots_scratch_budget() {
                noise::encoding::test_gbfv_encode_slots_scratch_budget(&module());
            }

            #[test]
            fn gbfv_decode_slots_scratch_budget() {
                noise::encoding::test_gbfv_decode_slots_scratch_budget(&module());
            }

            #[test]
            fn gbfv_encode_slots_host_scratch_budget() {
                noise::encoding::test_gbfv_encode_slots_host_scratch_budget(&module());
            }

            #[test]
            fn gbfv_decode_slots_host_scratch_budget() {
                noise::encoding::test_gbfv_decode_slots_host_scratch_budget(&module());
            }

            #[test]
            fn gbfv_encrypt_sk() {
                noise::encryption::test_gbfv_encrypt_sk(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_wide_characteristic() {
                noise::encryption::test_gbfv_encrypt_sk_wide_characteristic(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_full_digit_t() {
                noise::encryption::test_gbfv_encrypt_sk_full_digit_t(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_slots() {
                noise::encryption::test_gbfv_encrypt_sk_slots(&module());
            }

            #[test]
            fn gbfv_plaintext_modulus_prepare_host() {
                noise::encryption::test_gbfv_plaintext_modulus_prepare_host(&module());
            }

            #[test]
            fn gbfv_plaintext_modulus_prepare_host_rejects_partial_digit_width() {
                noise::encryption::test_gbfv_plaintext_modulus_prepare_host_rejects_partial_digit_width(&module());
            }

            #[test]
            fn gbfv_plaintext_modulus_prepared_bytes_of_from_infos() {
                noise::encryption::test_gbfv_plaintext_modulus_prepared_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_rejects_invalid_operands() {
                noise::encryption::test_gbfv_encrypt_sk_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_decrypt_rejects_invalid_operands() {
                noise::encryption::test_gbfv_decrypt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_noise_budget_host() {
                noise::noise::test_gbfv_noise_budget_host(&module());
            }

            #[test]
            fn gbfv_noise_budget_host_rejects_invalid_operands() {
                noise::noise::test_gbfv_noise_budget_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_add() {
                noise::add::test_gbfv_add(&module());
            }

            #[test]
            fn gbfv_add_rejects_invalid_operands() {
                noise::add::test_gbfv_add_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_add_pt() {
                noise::add::test_gbfv_add_pt(&module());
            }

            #[test]
            fn gbfv_plaintext_scaled_bytes_of_from_infos() {
                noise::add::test_gbfv_plaintext_scaled_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_add_pt_rejects_invalid_operands() {
                noise::add::test_gbfv_add_pt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_mul_pt() {
                noise::mul::test_gbfv_mul_pt(&module());
            }

            #[test]
            fn gbfv_mul_pt_rejects_invalid_operands() {
                noise::mul::test_gbfv_mul_pt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_right_operand_prepare_scaled() {
                noise::mul::test_gbfv_right_operand_prepare_scaled(&module());
            }

            #[test]
            fn gbfv_mul() {
                noise::mul::test_gbfv_mul(&module());
            }

            #[test]
            fn gbfv_mul_rejects_invalid_operands() {
                noise::mul::test_gbfv_mul_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_mul_scale_by_t_paths() {
                noise::mul::test_gbfv_mul_scale_by_t_paths(&module());
            }

            #[test]
            fn gbfv_mul_prepared() {
                noise::mul::test_gbfv_mul_prepared(&module());
            }

            #[test]
            fn gbfv_square() {
                noise::mul::test_gbfv_square(&module());
            }

            #[test]
            fn gbfv_right_operand_prepared_bytes_of_from_infos() {
                noise::mul::test_gbfv_right_operand_prepared_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_left_operand_prepared_bytes_of_from_infos() {
                noise::mul::test_gbfv_left_operand_prepared_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_mul_prepared_rejects_invalid_operands() {
                noise::mul::test_gbfv_mul_prepared_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_automorphism() {
                noise::automorphism::test_gbfv_automorphism(&module());
            }

            #[test]
            fn gbfv_automorphism_identity_normalizes() {
                noise::automorphism::test_gbfv_automorphism_identity_normalizes(&module());
            }

            #[test]
            fn gbfv_automorphism_rejects_invalid_operands() {
                noise::automorphism::test_gbfv_automorphism_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_eval_poly_digit_removal() {
                noise::polynomial_evaluation::test_gbfv_eval_poly_digit_removal(&module());
            }

            #[test]
            fn gbfv_polynomial_prepared_bytes_of_from_infos() {
                noise::polynomial_evaluation::test_gbfv_polynomial_prepared_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_eval_poly_rejects_invalid_operands() {
                noise::polynomial_evaluation::test_gbfv_eval_poly_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_linear_transformation_encode_host() {
                noise::linear_transformation::test_gbfv_linear_transformation_encode_host(&module());
            }

            #[test]
            fn gbfv_linear_transformation_encode_host_slot_to_coeff() {
                noise::linear_transformation::test_gbfv_linear_transformation_encode_host_slot_to_coeff(&module());
            }

            #[test]
            fn gbfv_linear_transformation_encode_host_defining_modulus() {
                noise::linear_transformation::test_gbfv_linear_transformation_encode_host_defining_modulus(&module());
            }

            #[test]
            fn gbfv_linear_transformation_encode_host_rejects_invalid_operands() {
                noise::linear_transformation::test_gbfv_linear_transformation_encode_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_linear_transformation_eval() {
                noise::linear_transformation::test_gbfv_linear_transformation_eval(&module());
            }

            #[test]
            fn gbfv_linear_transformation_eval_rank_radix() {
                noise::linear_transformation::test_gbfv_linear_transformation_eval_rank_radix(&module());
            }

            #[test]
            fn gbfv_linear_transformation_eval_slot_to_coeff() {
                noise::linear_transformation::test_gbfv_linear_transformation_eval_slot_to_coeff(&module());
            }

            #[test]
            fn gbfv_linear_transformation_prepared_bytes_of_from_infos() {
                noise::linear_transformation::test_gbfv_linear_transformation_prepared_bytes_of_from_infos(&module());
            }

            #[test]
            fn gbfv_linear_transformation_eval_rejects_invalid_operands() {
                noise::linear_transformation::test_gbfv_linear_transformation_eval_rejects_invalid_operands(&module());
            }

            $($extra)*
        }
    };
}
