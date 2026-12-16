//! AVX2-accelerated NTT4x30 CPU backend for the Poulpy lattice cryptography library.
//!
//! This module provides [`NTT4x30Avx`], an AVX2-accelerated backend implementation for
//! [`poulpy_hal`] that uses Q120 NTT arithmetic (CRT over four ~30-bit primes). It
//! mirrors the structure of the scalar [`poulpy_cpu_portable::NTT4x30Portable`] backend, with
//! AVX2-accelerated kernels substituted where available.
//!
//! # Current acceleration status
//!
//! | Domain | Status |
//! |-|-|
//! | Coefficient-domain (`Znx*`) | AVX2 (reuses `crate::znx_avx`) |
//! | Forward and inverse transforms (`split`) | AVX2, radix-4 on signed 32+32-bit lanes |
//! | Gadget product (`center`) | AVX2 |
//! | Convolutions and their sums (`dot`) | AVX2, one reduction per output |
//! | mat_vec BBC product (SVP/VMP hot path) | AVX2 (`mat_vec_avx` module) |
//! | VecZnxBig add/sub/negate | Scalar (future work) |
//! | VecZnxBig normalization | Scalar (future work) |
//!
//! # Scalar types
//!
//! - `DftWord = CrtWord<Primes30, u32>` — NTT-domain coefficients (4 × u32, 16 bytes/coeff).
//!   Their residues are canonical: every kernel that writes them leaves each below its prime,
//!   and the bounds of the kernels that read them, checked by the build, rest on it.
//! - `BigWord  = i128` — CRT-reconstructed large coefficients.

pub(crate) mod arithmetic_avx;
mod conjugate_invariant;
pub(crate) mod convolution;
pub(crate) mod mat_vec_avx;
mod module;
use module::split_tables;
mod prim;
#[cfg(feature = "enable-rayon")]
mod rayon;
mod standard;
pub(crate) mod svp;
mod vec_znx_big;
pub(crate) mod vec_znx_big_avx;
pub(crate) mod vec_znx_dft;
pub(crate) mod vmp;
mod znx;

/// AVX2-accelerated NTT4x30 CPU backend for Poulpy HAL.
///
/// `NTT4x30Avx` is a zero-sized marker type that selects the AVX2-accelerated NTT4x30 backend
/// when used as the type parameter `B` in [`poulpy_hal::layouts::Module<B>`](poulpy_hal::layouts::Module)
/// and related HAL types. It implements all open extension point (OEP) traits from
/// `poulpy_hal::oep`.
///
/// # Backend characteristics
///
/// - **DftWord**: `CrtWord<Primes30, u32>` — NTT-domain coefficients stored as 4 × u32 CRT residues.
/// - **BigWord**: `i128` — large-coefficient ring elements use 128-bit signed integers.
/// - **Prime set**: `Primes30` (four ~30-bit primes, Q ≈ 2^120).
///
/// # CPU feature requirements
///
/// **Runtime check**: [`Module::new()`](poulpy_hal::api::ModuleNew::new) verifies that
/// the CPU supports AVX2. If the feature is missing, the constructor panics.
///
/// # Thread safety
///
/// `NTT4x30Avx` is `Send + Sync` (derived from being a zero-sized, field-less struct).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NTT4x30Avx;

/// Rayon-scheduled AVX2 NTT4x30 backend.
///
/// Storage and AVX2 kernels are shared with [`NTT4x30Avx`], while task
/// scheduling is supplied by this crate's optional Rayon executor.
#[cfg(feature = "enable-rayon")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct NTT4x30AvxRayon;

#[cfg(test)]
mod tests;

pub(crate) mod center;

mod split;

pub(crate) mod dot;
