//! Backend-agnostic Module-LWE-based homomorphic encryption primitives.
//!
//! `poulpy-core` implements the cryptographic building blocks of a
//! Module-LWE (MLWE) fully homomorphic encryption (FHE) scheme on top
//! of the hardware-abstraction layer provided by [`poulpy_hal`].
//! The public operation traits live in [`api`], while their blanket
//! implementations on [`poulpy_hal::layouts::Module<BE>`] delegate to
//! backend extension points in [`oep`]. The crate depends only on generic
//! backend contracts. [`reference`](mod@crate::reference) contains reusable
//! algorithms built from HAL operations. Crate-private derived helpers
//! contain defaults built from other core operations, preserving their backend
//! dispatch. Backends explicitly implement `*Impl` traits to select or replace
//! these algorithms. Parity tests compare integer results and metadata between
//! caller-selected backends, so an already validated backend can bootstrap another.
//! Sampling has a distribution and reproducibility contract; randomized parity
//! uses identical sampled inputs.
//!
//! # Architecture
//!
//! ## Three-layer layout system
//!
//! Every ciphertext and key type exists in three representations,
//! defined in the [`layouts`] module:
//!
//! | Layer | Purpose | Generic params |
//! |---|---|---|
//! | **Unprepared** (`GLWE`, `GGSW`, ...) | Serializable, platform-independent | `D: Data, W: ZnxWord, Rg: Ring` |
//! | **Compressed** (`GLWECompressed`, ...) | Reduced storage: masks regenerated from seeds | `D: Data, W: ZnxWord, Rg: Ring` |
//! | **Prepared** (`GLWEPrepared`, ...) | DFT-domain, for fast polynomial arithmetic | `D: Data, B: Backend, Rg: Ring` |
//!
//! `D: Data` abstracts ownership: `AlignedBuf` (owned), `&[u8]` (borrowed),
//! or `&mut [u8]` (mutable borrow). `W: ZnxWord` is the coefficient word and
//! `Rg: Ring` the [ring](crate::layouts#rings) of the operand, `Standard` by default.
//!
//! ## Scratch-space allocation
//!
//! Arithmetic operations accept a [`poulpy_hal::layouts::ScratchArena`] for
//! their temporary backend storage, allocated via the per-object
//! `ScratchArenaTake*` traits ([`ScratchArenaTakeGLWE`], ...).
//! The corresponding `*_tmp_bytes` query advertises the required arena capacity.
//! Higher-level planning and polynomial-evaluation policies can own collections
//! and allocate separately; the arena contract does not prohibit those allocations.
//!
//! ## Parameter newtypes
//!
//! Domain quantities are wrapped in [`u32`]-backed newtypes with
//! saturating arithmetic: [`layouts::Degree`], [`layouts::Base2K`],
//! [`layouts::TorusPrecision`], [`layouts::Rank`], [`layouts::Dnum`],
//! [`layouts::Dsize`]. A gadget digit width is a [`layouts::TorusPrecision`]
//! in bits, `k_digit`, and need not be a multiple of `base2k`.
//!
//! # Ciphertext types
//!
//! * [`layouts::LWE`] -- Learning With Errors ciphertext (scalar ring element).
//! * [`layouts::GLWE`] -- Generalised LWE ciphertext (polynomial ring).
//! * [`layouts::GGLWE`] -- Gadget GLWE, a matrix of GLWE rows used for key-switching.
//! * [`layouts::GGSW`] -- Gadget GSW ciphertext, used as the left operand of external products.
//!
//! # Module overview
//!
//! | Module | Responsibility |
//! |---|---|
//! | [`api`] | Safe, user-facing operation traits |
//! | [`layouts`] | Type definitions for all ciphertext, key, plaintext, and secret layouts |
//! | [`gadget`] | Gadget operands, product windows and limb placement |
//! | encryption | Secret-key, public-key, and compressed encryption |
//! | decryption | Decryption of GLWE, LWE, and tensor ciphertexts |
//! | operations | Ciphertext arithmetic (add, sub, rotate, shift, normalize, mul) |
//! | external\_product | GGSW x GLWE external product (core HE multiplication) |
//! | keyswitching | Key-switching for GLWE, GGLWE, GGSW, and LWE |
//! | automorphism | Galois automorphisms on ciphertexts and keys |
//! | conversion | LWE / GLWE and GGLWE -> GGSW conversions |
//! | glwe\_packer | On-the-fly GLWE packing with O(log N) memory |
//! | glwe\_packing | HashMap-based GLWE slot packing |
//! | glwe\_trace | Normalized GLWE trace (average of automorphisms) |
//! | noise | Noise-variance estimation for parameter selection |
//! | dist | Secret-key distribution descriptors |
//! | [`security`] | Opt-in validation of layouts against tables of secure moduli |
//! | scratch | Arena-style scratch allocation for ciphertext temporaries |

pub mod api;
#[cfg(feature = "capture")]
pub mod capture;
mod component_noise;
mod delegates;
mod dist;
pub mod error;
mod fresh_noise_model;
pub mod gadget;
pub mod oep;
pub mod reference;
mod scratch;
pub mod security;
mod utils;
#[cfg(feature = "vhe")]
pub mod vhe;

pub mod layouts;
pub use api::*;
pub use component_noise::{ComponentNoise, FreshNoiseEstimate, SecretDistribution};
pub use dist::*;
pub use error::{CoreError, Result};
pub use fresh_noise_model::{PublicKeyBodyNoise, public_key_encryption_noise, public_key_sample_precision};
pub use gadget::*;
pub use layouts::GLWEDiagonalProd;
pub use poulpy_hal::sampling::Noise;
pub use reference::encryption::*;
pub use reference::linear_transformation::*;
pub(crate) use reference::noise::{log2_std_noise_glwe_tensor, log2_std_noise_glwe_tensor_relinearized};
pub use reference::operations::*;
pub use scratch::*;
#[doc(hidden)]
pub use utils::recycled;

pub(crate) mod decryption {
    pub(crate) use crate::reference::decryption::*;
}

pub(crate) mod encryption {
    pub(crate) mod gglwe {
        pub(crate) use crate::reference::encryption::gglwe::*;
    }

    pub(crate) mod glwe_switching_key {
        pub(crate) use crate::reference::encryption::glwe_switching_key::*;
    }

    pub(crate) use crate::reference::encryption::*;
}

pub(crate) mod noise {
    pub(crate) mod glwe {
        pub(crate) use crate::reference::noise::glwe::*;
    }

    pub(crate) use crate::reference::noise::*;
}

pub mod test_suite;

#[cfg(test)]
pub(crate) mod test_backend;
