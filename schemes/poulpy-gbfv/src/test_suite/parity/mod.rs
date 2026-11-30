//! Cross-backend suite: each test runs one operation on a comparison backend and on the backend under test, over
//! identical inputs, built on each side from the same host values or transferred from the comparison backend, each
//! backend preparing its own operands, and compares the outputs digit for digit with their metadata.
//!
//! One module per family, re-exported here. A backend registers the suite with
//! [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite) and, for the randomized encryption,
//! [`gbfv_encryption_parity_test_suite!`](crate::gbfv_encryption_parity_test_suite). [`super::noise`] checks each
//! backend against the model.

mod add;
mod automorphism;
mod bootstrapping;
mod encoding;
mod encryption;
mod grid;
mod inner_product;
mod linear_transformation;
mod mod_switch;
mod mul;
mod polynomial_evaluation;
mod scaled_trace;

pub use add::*;
pub use automorphism::*;
pub use bootstrapping::*;
pub use encoding::*;
pub use encryption::*;
pub use grid::*;
pub use inner_product::*;
pub use linear_transformation::*;
pub use mod_switch::*;
pub use mul::*;
pub use polynomial_evaluation::*;
pub use scaled_trace::*;

/// Registers the parity suite of `$backend_test` against `$backend_ref` in a module `$name`.
#[macro_export]
macro_rules! gbfv_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn gbfv_encode_decode_slots() {
                $crate::test_suite::parity::test_gbfv_encode_decode_slots_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_round_to_grid() {
                $crate::test_suite::parity::test_gbfv_round_to_grid_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_mod_switch() {
                $crate::test_suite::parity::test_gbfv_mod_switch_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_add() {
                $crate::test_suite::parity::test_gbfv_add_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_mul_pt() {
                $crate::test_suite::parity::test_gbfv_mul_pt_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_mul() {
                $crate::test_suite::parity::test_gbfv_mul_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_automorphism() {
                $crate::test_suite::parity::test_gbfv_automorphism_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_linear_transformation_eval() {
                $crate::test_suite::parity::test_gbfv_linear_transformation_eval_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_polynomial_eval() {
                $crate::test_suite::parity::test_gbfv_polynomial_eval_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_scaled_trace() {
                $crate::test_suite::parity::test_gbfv_scaled_trace_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_inner_product() {
                $crate::test_suite::parity::test_gbfv_inner_product_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_bootstrap() {
                $crate::test_suite::parity::test_gbfv_bootstrap_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }
        }
    };
}

/// Registers the encryption parity suite of `$backend_test` against `$backend_ref` in a
/// module `$name`. The reference copies the draws of the tested backend, as
/// `poulpy_core::test_suite::parity::controlled_sampling` requires of it.
#[macro_export]
macro_rules! gbfv_encryption_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn gbfv_encryption() {
                ::poulpy_core::test_suite::parity::controlled_sampling::with_backend_samples(
                    Module::<$backend_test>::new(512),
                    |tested| {
                        $crate::test_suite::parity::test_gbfv_encrypt_sk_parity(&Module::<$backend_ref>::new(512), tested);
                    },
                );
            }

            #[test]
            fn gbfv_bootstrapping_setup_generate_keys() {
                ::poulpy_core::test_suite::parity::controlled_sampling::with_backend_samples(
                    Module::<$backend_test>::new(512),
                    |tested| {
                        $crate::test_suite::parity::test_gbfv_bootstrapping_setup_generate_keys_parity(
                            &Module::<$backend_ref>::new(512),
                            tested,
                        );
                    },
                );
            }
        }
    };
}
