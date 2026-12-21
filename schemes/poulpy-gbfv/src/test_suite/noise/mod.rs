//! Scheme-correctness suite: each test runs one operation on one backend and checks it against its model, computed
//! on the host with big integers: the slots or the message the result decrypts to, its metadata, the noise budget it
//! leaves, the scratch it takes and the refusal of every invalid operand.
//!
//! One module per family of the crate's API and per bootstrapping layout. A backend registers the suite with
//! [`gbfv_backend_test_suite!`](crate::gbfv_backend_test_suite). For the complementary check, that two backends agree
//! digit for digit, see [`super::parity`].

pub mod add;
pub mod automorphism;
pub mod bootstrapping;
pub mod bootstrapping_keys;
pub mod bootstrapping_moduli;
pub mod bootstrapping_setup;
pub mod encoding;
pub mod encryption;
pub mod linear_transformation;
pub mod mod_raise;
pub mod mod_switch;
pub mod mod_up;
pub mod mul;
#[expect(
    clippy::module_inception,
    reason = "the suite file of the noise family is named after its API family"
)]
pub mod noise;
pub mod polynomial_evaluation;
pub mod raise_ptxt_mod;
pub mod scaled_trace;
