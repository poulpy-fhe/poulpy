//! # poulpy-bin-fhe
//!
//! Backend-agnostic implementation of binary / gate-level FHE, built on top
//! of the low-level primitives provided by `poulpy-core` and `poulpy-hal`.
//! This crate names no backend: pick one at the call site.
//!
//! ## Overview
//!
//! This crate provides three layered building blocks for constructing
//! gate-level and word-level FHE computation over encrypted binary data:
//!
//! - **Blind rotation** ([`blind_rotation`]): Evaluation of a
//!   programmable lookup table (LUT) under a GLWE ciphertext, driven by an LWE
//!   ciphertext acting as a rotation index.  This is the fundamental gate
//!   bootstrapping primitive used throughout the rest of the crate.
//!
//! - **Circuit bootstrapping** ([`circuit_bootstrapping`]): Conversion
//!   of a GLWE ciphertext encrypting a small plaintext into a GGSW ciphertext,
//!   enabling subsequent homomorphic selection (CMux) operations on ciphertexts.
//!   Circuit bootstrapping composes blind rotation, a trace/packing step, and a
//!   GGLWE-to-GGSW key-switch.
//!
//! - **BDD arithmetic** ([`bdd_arithmetic`]): Word-level FHE arithmetic
//!   on encrypted unsigned integers ([`bdd_arithmetic::FheUint`]) via
//!   statically compiled Binary Decision Diagram (BDD) circuits.  Operations
//!   such as addition, subtraction, bitwise logic, and shifts over `u32` are
//!   provided out of the box, evaluated bit-by-bit through GGSW-based CMux
//!   gates.
use poulpy_core::layouts::LWEInfos;
use poulpy_hal::sampling::valid_uniform_precision;

pub mod bdd_arithmetic;
pub mod blind_rotation;
pub mod circuit_bootstrapping;
pub mod test_suite;

pub mod api;
#[cfg(feature = "capture")]
pub mod capture;
mod delegates;
pub mod oep;
pub mod reference;
pub use api::*;

pub(crate) fn check_mask_precision(infos: &impl LWEInfos) {
    assert!(
        valid_uniform_precision(infos.base2k().as_usize(), infos.k().as_usize()),
        "invalid uniform mask radix or precision"
    );
}
