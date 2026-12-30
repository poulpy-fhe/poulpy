//! # poulpy-bin-fhe
//!
//! Backend-agnostic implementation of binary / gate-level FHE, built on top
//! of the low-level primitives provided by `poulpy-core` and `poulpy-hal`.
//! This crate names no backend: pick one at the call site.
//!
//! Import operations from [`api`], ciphertexts and keys from [`layouts`], and algorithm
//! markers from [`bootstrapping`]. [`encoding`] defines the packed word representation
//! and [`circuits`] describes the binary decision diagrams used by integer operations.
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
//!   of an LWE ciphertext encrypting a small plaintext into a GGSW ciphertext,
//!   enabling subsequent homomorphic selection (CMux) operations on ciphertexts.
//!   Circuit bootstrapping composes blind rotation, a trace/packing step, and a
//!   GGLWE-to-GGSW key-switch.
//!
//! - **BDD arithmetic** ([`bdd_arithmetic`]): Word-level FHE arithmetic
//!   on encrypted unsigned integers ([`layouts::FheUint`]) via
//!   Binary Decision Diagram (BDD) circuits and staged arithmetic. Operations
//!   include wrapping arithmetic, signed and unsigned division, comparisons, extrema, bitwise logic, shifts
//!   and rotations on `u8`, `u16`, `u32`, `u64` and `u128` words.
//!   [Conditional selection](api::FheUintSelect) acts directly on packed words.

pub mod bootstrapping;
pub mod circuits;
pub mod encoding;
pub mod layouts;

pub mod bdd_arithmetic;
pub mod blind_rotation;
pub mod circuit_bootstrapping;
pub mod test_suite;

pub mod api;
mod delegates;
pub mod oep;
pub mod reference;
pub use api::*;
