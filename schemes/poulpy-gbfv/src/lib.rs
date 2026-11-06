#![deny(rustdoc::broken_intra_doc_links)]
//! # poulpy-gbfv
//!
//! Backend-agnostic implementation of the GBFV (generalized BFV) homomorphic
//! encryption scheme.
//!
//! GBFV generalizes BFV by taking a plaintext modulus `t(X)` that is a non-zero
//! element of the ring `Z[X]/(X^N + 1)` instead of an integer.
//!
//! Ring elements are specified in the smallest subring that holds them and stand
//! for their embedding `X -> X^(N/n)` into the encryption ring, as degree-`n`
//! operands do in `poulpy-hal`.
//!
//! ## Modules
//!
//! | Module | Role |
//! |--------|------|
//! | [`api`] | The encoding, encryption and decryption operations on `Module` |
//! | [`layouts`] | The plaintext modulus, the batch encoder, the plaintext, the slot residues and the ciphertext |
//! | [`oep`] | The backend extension points |
//! | `test_suite` | Backend-generic conformance tests, behind the `test-utils` feature |
//!
//! The batch encoder runs a negacyclic transform over `Z/p^e` behind
//! [`GBFVEncodingImpl`](oep::GBFVEncodingImpl), so a backend picks its kernels and its
//! working format, and values stay on the backend between host transfers. Encryption
//! scales by `1/t` and decryption by `t` behind
//! [`GBFVEncryptionImpl`](oep::GBFVEncryptionImpl), around the core GLWE encryption, and
//! keys come from `poulpy-core`, as in CKKS. Fallible operations return
//! [`anyhow::Result`].

pub mod api;
mod delegates;
pub mod layouts;
pub mod oep;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_suite;
