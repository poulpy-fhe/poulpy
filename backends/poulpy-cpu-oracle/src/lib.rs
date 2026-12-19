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
//! The oracle uses `rand_chacha` for ChaCha8. With `enable-poseidon2` it defines the Poseidon2 stream using
//! Plonky3's width-12 Goldilocks permutation. [`oracle_prng_test_suite!`] registers [`prng_parity`] checks
//! against these streams.

mod backend;
#[cfg(feature = "enable-bin-fhe")]
mod bin_fhe;
#[cfg(feature = "enable-blas")]
mod blas;
mod chacha8;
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
#[cfg(feature = "enable-poseidon2")]
mod poseidon2;
pub mod prng_parity;
mod ring;
mod sampling;
mod zq;

#[cfg(test)]
mod tests;

pub use backend::{FFT64Oracle, Handle, NTT4x30Oracle, Oracle};
pub use chacha8::ChaCha8;
pub use family::DFTFamily;
pub use fft::{ComplexFft, Fft64};
pub use normalize::{centered_digits, round_ties_even};
pub use ntt::{Ntt4x30, Primes30};
#[cfg(feature = "enable-poseidon2")]
pub use poseidon2::Poseidon2;
pub use ring::OracleRing;
pub use sampling::gaussian_thresholds;
pub use zq::{ZqModulusOracle, ZqOracle};

#[cfg(feature = "enable-ckks")]
pub use ckks_fft::EncodingFft;
