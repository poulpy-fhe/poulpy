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
mod bootstrapping_setup;
mod encoding;
mod encryption;
mod linear_transformation;
mod mod_raise;
mod mod_switch;
mod mod_up;
mod mul;
mod polynomial_evaluation;
mod raise_ptxt_mod;
mod scaled_trace;

pub use add::*;
pub use automorphism::*;
pub use bootstrapping::*;
pub use bootstrapping_setup::*;
pub use encoding::*;
pub use encryption::*;
pub use linear_transformation::*;
pub use mod_raise::*;
pub use mod_switch::*;
pub use mod_up::*;
pub use mul::*;
pub use polynomial_evaluation::*;
pub use raise_ptxt_mod::*;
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
            fn gbfv_mod_up() {
                $crate::test_suite::parity::test_gbfv_mod_up_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_raise_ptxt_mod() {
                $crate::test_suite::parity::test_gbfv_raise_ptxt_mod_parity(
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
            fn gbfv_eval_poly() {
                $crate::test_suite::parity::test_gbfv_eval_poly_parity(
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
            fn gbfv_mod_raise() {
                $crate::test_suite::parity::test_gbfv_mod_raise_parity(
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
/// module `$name`. Both backends draw from equal seeds by the sampling laws of
/// [`poulpy_hal::api`].
#[macro_export]
macro_rules! gbfv_encryption_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn gbfv_encryption() {
                $crate::test_suite::parity::test_gbfv_encrypt_sk_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_bootstrapping_setup_generate_keys() {
                $crate::test_suite::parity::test_gbfv_bootstrapping_setup_generate_keys_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }
        }
    };
}
