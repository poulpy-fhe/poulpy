#![deny(rustdoc::broken_intra_doc_links)]
//! # poulpy-gbfv
//!
//! Backend-agnostic implementation of the GBFV (generalized BFV) homomorphic
//! encryption scheme of Geelen and Vercauteren, "Fully Homomorphic Encryption for
//! Cyclotomic Prime Moduli", and of its ring and field bootstrapping (eprint 2025/1104).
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
//! | [`api`] | The operations on `Module`: encoding, encryption, decryption, addition, multiplication, automorphism, modulus switch, mod up, mod raise, scaled trace, linear transformation, polynomial evaluation and bootstrapping, and the factories of the prepared operands |
//! | [`bootstrapping`] | The calibration of the precision schedule of bootstrapping, and the host generators of its context: the constants, the factorized SlotToCoeff and CoeffToSlot maps and the digit removal and lookup table polynomials the context holds |
//! | [`encoding`] | Host encodings of plaintext operands: sparse slot matrices and the linear transformations precomputed from them |
//! | [`layouts`] | The plaintext modulus and its prepared form, the batch encoder, the plaintext with its scaled and prepared forms, the slot residues, the ciphertext and its prepared form, the mod raise to an integer modulus, the linear transformation and the polynomial with their prepared forms, and the bootstrapping plan, context and keys |
//! | [`oep`] | The backend extension points |
//! | [`prelude`] | One-stop imports for the encode, encrypt, evaluate, decrypt, decode loop |
//! | [`presets`] | Ready-to-use parameter sets of bootstrapping |
//! | [`mod@reference`] | The reference bodies composed of core operations: encryption and decryption, addition, multiplication, automorphism, modulus switch, mod up, mod raise, scaled trace and linear transformation; and polynomial evaluation and bootstrapping, composed of the GBFV operations |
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
//!
//! The rules a backend implementing [`oep`] follows (the families, the plaintext modulus
//! ciphertexts record, the residue format and the encoding hooks) are in
//! `schemes/poulpy-gbfv/docs/gbfv-contracts.md`.

pub mod api;
pub mod bootstrapping;
mod delegates;
pub mod encoding;
pub mod layouts;
/// One-stop imports for the common GBFV path.
///
/// `use poulpy_gbfv::prelude::*;` brings in the op traits (encoding, encryption, decryption,
/// addition, multiplication, automorphisms, modulus switch, the noise budget), the factories of
/// the prepared operands, the ciphertext and plaintext containers with their allocators, the
/// plaintext modulus and the batch encoder: everything the
/// encode, encrypt, evaluate, decrypt, decode loop needs from this crate. Key material and the
/// `Module` and scratch machinery come from `poulpy-core` and `poulpy-hal`.
pub mod prelude {
    pub use crate::{
        api::{
            GBFVAddOps, GBFVAutomorphismOps, GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncodingOps, GBFVEncryptOps,
            GBFVLeftOperandPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVNoiseHostOps, GBFVPlaintextModulusPreparedFactory,
            GBFVRightOperandPreparedFactory,
        },
        layouts::{
            GBFVBatchEncoder, GBFVCiphertext, GBFVCiphertextAlloc, GBFVCiphertextBytesOf, GBFVCiphertextOwned, GBFVInfos,
            GBFVPlaintext, GBFVPlaintextAlloc, GBFVPlaintextBytesOf, GBFVPlaintextModulus, GBFVPlaintextModulusId,
            GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVPlaintextScaledAlloc,
            GBFVPlaintextScaledBytesOf, GBFVResiduesAlloc, GBFVResiduesBytesOf, GBFVResiduesOwned, SetGBFVInfos,
        },
    };
}
mod numerics;
pub mod oep;
pub mod presets;
pub mod reference;

/// Dependencies the exported macros reach; no stability promise.
#[doc(hidden)]
pub mod __private {
    pub use anyhow;
    pub use dashu_int;
}
#[cfg(any(test, feature = "test-utils"))]
pub mod test_suite;
