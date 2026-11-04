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
//! | [`layouts`] | The plaintext modulus and the batch encoder |
//! | `test_suite` | Transform-generic conformance tests of the batch encoder, behind the `test-utils` feature |
//!
//! The batch encoder runs a negacyclic NTT over `Z/p^e` through the `poulpy-hal`
//! traits [`ZqNew`](poulpy_hal::api::ZqNew), [`ZqNTT`](poulpy_hal::api::ZqNTT) and
//! [`ZqINTT`](poulpy_hal::api::ZqINTT); the caller chooses the implementation.
//! Fallible operations return [`anyhow::Result`].

pub mod layouts;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_suite;
