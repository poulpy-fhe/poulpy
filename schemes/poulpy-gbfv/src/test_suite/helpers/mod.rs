//! Fixtures shared by the noise and parity suites, one file per family: the test encoders, moduli and keys, the host
//! models and each operation run on exactly its own query through core's scratch helpers.

pub(crate) mod add;
pub(crate) mod automorphism;
pub(crate) mod bootstrapping;
pub(crate) mod bootstrapping_n14;
pub(crate) mod encoding;
pub(crate) mod encryption;
pub(crate) mod grid;
pub(crate) mod inner_product;
pub(crate) mod linear_transformation;
pub(crate) mod mod_switch;
pub(crate) mod mul;
pub(crate) mod polynomial_evaluation;
pub(crate) mod scaled_trace;

/// Plaintext digit widths the tests run at.
pub(crate) const BASE2K: [usize; 2] = [17, 50];
