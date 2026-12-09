//! Secret-key and public-key encryption of ciphertexts and evaluation keys.
//!
//! This module provides traits and implementations for encrypting various
//! lattice-based cryptographic objects, including:
//!
//! - **Ciphertexts**: [`GLWEEncryptSk`], [`GLWEEncryptPk`](crate::api::GLWEEncryptPk), [`GGLWEEncryptSk`],
//!   [`GGSWEncryptSk`], [`LWEEncryptSk`](crate::api::LWEEncryptSk) for encrypting plaintexts under
//!   GLWE, GGLWE, GGSW, and LWE schemes.
//!
//! - **Key-switching keys**: [`GLWESwitchingKeyEncryptSk`], [`LWESwitchingKeyEncryptSk`](crate::api::LWESwitchingKeyEncryptSk),
//!   [`GLWEToLWEKeyEncryptSk`](crate::api::GLWEToLWEKeyEncryptSk), [`LWEToGLWEKeyEncryptSk`](crate::api::LWEToGLWEKeyEncryptSk) for
//!   generating keys that enable switching between different secret keys or
//!   between LWE and GLWE domains.
//!
//! - **Evaluation keys**: [`GLWEAutomorphismKeyEncryptSk`](crate::api::GLWEAutomorphismKeyEncryptSk) and
//!   [`GLWETensorKeyEncryptSk`](crate::api::GLWETensorKeyEncryptSk) for generating keys used in automorphism,
//!   tensor product and GGLWE-to-GGSW conversion operations.
//!
//! - **Public keys**: [`GLWEPublicKeyGenerate`](crate::api::GLWEPublicKeyGenerate) for generating GLWE public keys
//!   from secret keys.
//!
//! Secret-key encryption methods take the `noise` that makes their error, a law drawn or a rounding, as
//! [`GLWEEncryptSk`] states. Encryption methods follow a consistent pattern with PRNG sources:
//! - `source_xa`: source for mask/randomness sampling
//! - `source_xe`: source for error/noise sampling, unread under a rounding
//! - `source_xu`: source for the public-key encryption ephemerals, drawn under the key's distribution
//!
//! Scratch space requirements for each operation can be queried via companion
//! `*_tmp_bytes` methods.

#![allow(clippy::too_many_arguments)]

pub mod compressed;
pub mod gglwe;
pub mod ggsw;
pub mod glwe;
pub mod glwe_automorphism_key;
pub mod glwe_switching_key;
pub mod glwe_to_lwe_key;
pub mod lwe;
pub mod lwe_switching_key;
pub mod lwe_to_glwe_key;

use crate::Noise;
pub use crate::api::{GGSWEncryptSk, GLWEEncryptSk, GLWEFill, LWEFillMask};
pub use compressed::*;
pub use gglwe::*;
pub use ggsw::*;
pub use glwe::*;
pub use glwe_automorphism_key::*;
pub use glwe_switching_key::*;
pub use glwe_to_lwe_key::*;
pub use lwe::*;
pub use lwe_switching_key::*;
pub use lwe_to_glwe_key::*;

/// Standard deviation of the encryption error [`Noise::ENCRYPTION`], the centered binomial of `eta = 21`:
/// `sqrt(10.5)`.
pub const DEFAULT_SIGMA_XE: f64 = match Noise::ENCRYPTION {
    Noise::CenteredBinomial { eta: 21 } => 3.24037034920393,
    _ => unreachable!(),
};

/// Maximum absolute sample of the encryption error [`Noise::ENCRYPTION`].
pub const DEFAULT_BOUND_XE: f64 = match Noise::ENCRYPTION {
    Noise::CenteredBinomial { eta } => eta as f64,
    _ => unreachable!(),
};
