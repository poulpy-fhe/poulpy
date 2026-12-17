#![allow(clippy::too_many_arguments)]

//! Independent scalar backends for correctness testing, not production execution.
//!
//! [`FFT64Oracle`] and [`NTT4x30Oracle`], over the standard or the
//! conjugate-invariant ring, implement the required HAL operations directly,
//! with plain loops, and inherit every optional one. They own their
//! transforms and tables and do not depend on any production CPU backend.
//! `enable-core` registers the generic Core compositions; `enable-ckks`,
//! `enable-bin-fhe` and `enable-mhe` each imply it and register the CKKS,
//! binary-FHE and multiparty ones, the multiparty ones on the standard ring only.
//! `enable-blas` implies `enable-ckks` and wires the oracle backends into `poulpy-blas`.
//! [`ZqOracle`] is the direct negacyclic NTT over `Z/q` behind `ZqNTT`, `ZqINTT` and `ZqNew`, and
//! [`ZqModulusOracle`] the exact modular arithmetic of `UBig` residues behind `ZqAdd`, `ZqSub`,
//! `ZqMul`, `ZqFromIBig`, `ZqToIBig` and `ZqModulusNew`.
//! `enable-gbfv` registers the `poulpy-gbfv` encoding hooks over [`ZqOracle`] and every reference family
//! (`impl_gbfv_reference_full!`), on both oracle types.
//!
//! The oracle instantiates the PRNGs HAL names: ChaCha8 from the official `rand_chacha`, and [`Poseidon2`], whose
//! streams it defines. It samples under both, and [`prng_parity`] checks a backend's draws under its PRNG against
//! these instances, which [`oracle_prng_test_suite!`] registers.

mod backend;
#[cfg(feature = "enable-bin-fhe")]
mod bin_fhe;
#[cfg(feature = "enable-blas")]
mod blas;
#[cfg(feature = "enable-ckks")]
mod ckks;
#[cfg(feature = "enable-ckks")]
mod ckks_fft;
#[cfg(feature = "enable-ckks")]
mod ckks_roots;
#[cfg(feature = "enable-ckks")]
mod ckks_round;
#[cfg(feature = "enable-core")]
mod core_impl;
mod embed;
mod family;
mod fft;
#[cfg(feature = "enable-gbfv")]
mod gbfv;
mod hal;
mod limbs;
#[cfg(feature = "enable-mhe")]
mod mhe;
mod normalize;
mod ntt;
mod poseidon2;
pub mod prng_parity;
mod ring;
mod sampling;
mod zq;

#[cfg(test)]
mod tests;

pub use backend::{FFT64Oracle, Handle, NTT4x30Oracle, Oracle};
pub use family::DFTFamily;
pub use fft::{ComplexFft, Fft64};
pub use ntt::{Ntt4x30, Primes30};
pub use poseidon2::Poseidon2;
pub use ring::OracleRing;
pub use sampling::gaussian_thresholds;
pub use zq::{ZqModulusOracle, ZqOracle};

#[cfg(feature = "enable-ckks")]
pub use ckks_fft::EncodingFft;
