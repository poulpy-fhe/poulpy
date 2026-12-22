//! Fixtures shared by the noise and parity suites, one file per family: the test encoders, moduli and keys, the host
//! models and each operation run on exactly its own query through core's scratch helpers.

pub(crate) mod add;
pub(crate) mod automorphism;
pub(crate) mod bootstrapping;
pub(crate) mod encoding;
pub(crate) mod encryption;
pub(crate) mod linear_transformation;
pub(crate) mod mod_raise;
pub(crate) mod mod_switch;
pub(crate) mod mod_up;
pub(crate) mod mul;
pub(crate) mod noise_model;
pub(crate) mod polynomial_evaluation;
pub(crate) mod raise_ptxt_mod;
pub(crate) mod scaled_trace;

/// Plaintext digit widths the tests run at.
pub(crate) const BASE2K: [usize; 2] = [17, 50];

/// Host values and arithmetic of the tests: deterministic fixtures and the host models the operations are
/// checked against.
pub(crate) struct Host;

/// Host access to the digits of a ciphertext: reading, overwriting and dirtying them.
pub(crate) struct HostCiphertext;

/// Host access to the coefficients and digits of a plaintext.
pub(crate) struct HostPlaintext;

/// Residues staged from the host into scratch, and read back.
pub(crate) struct HostResidues;

/// Layouts of the tests: ciphertexts and the keys and precisions that serve them.
pub(crate) struct TestLayouts;

/// Plaintext moduli of the tests.
pub(crate) struct TestModuli;
