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
//! | [`api`] | The encoding, encryption, decryption, addition, multiplication, automorphism, grid rounding, inner product, scaled trace, polynomial evaluation, modulus switch and bootstrapping operations on `Module`, and the precomputation and evaluation of linear maps |
//! | [`layouts`] | The plaintext modulus, the batch encoder, the bootstrapping moduli and the switch of a ciphertext between them, the bootstrapping setup, keys and the calibration of its precision schedule, the grid of an integer modulus, the plaintext, the scaled and prepared plaintexts, the slot residues and the ciphertext, the prepared ciphertext, the prepared polynomial, and the precomputed and prepared linear maps |
//! | [`bootstrapping_constants`] | The constants of bootstrapping, on the host: `beta = p / t`, its square and the multipliers folded into the linear maps and polynomials |
//! | [`eval_map`] | Sparse matrices over `Z / p^e`, the factorized SlotToCoeff and CoeffToSlot maps and the defining moduli of their stages, on the host |
//! | [`oep`] | The backend extension points |
//! | [`polynomial`] | Precomputed bootstrapping polynomials, on the host: the lowest digit removal polynomial and the lookup table polynomial |
//! | [`mod@reference`] | The reference encryption, decryption, addition, multiplication and automorphisms, composed of core operations |
//! | `test_suite` | Backend-generic conformance suites, behind the `test-utils` feature: `noise`, one backend against the model, and `parity`, two backends against each other |
//!
//! The batch encoder runs a negacyclic transform over `Z/p^e` behind
//! [`GBFVEncodingImpl`](oep::GBFVEncodingImpl), so a backend picks its kernels and its
//! working format, and values stay on the backend between host transfers. Encryption
//! adds a plaintext times the inverse of `t`, precomputed on the torus, to a zero
//! encryption, and decryption scales by `t` and rounds, both on the backend, behind
//! [`GBFVEncryptionImpl`](oep::GBFVEncryptionImpl), whose reference composes core operations; and
//! keys come from `poulpy-core`, as in CKKS. Fallible operations return
//! [`anyhow::Result`].

pub mod api;
pub mod bootstrapping_constants;
mod delegates;
pub mod eval_map;
pub mod layouts;
mod numerics;
pub mod oep;
pub mod polynomial;
pub mod reference;

/// Dependencies the exported macros reach; no stability promise.
#[doc(hidden)]
pub mod __private {
    pub use anyhow;
}
#[cfg(any(test, feature = "test-utils"))]
pub mod test_suite;
