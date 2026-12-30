//! Word-level FHE arithmetic on encrypted unsigned integers.
//!
//! This module provides [`FheUint`], a packed-GLWE ciphertext encoding all bits
//! of an unsigned integer, together with its DFT-prepared counterpart
//! [`FheUintPrepared`], the key material ([`BDDKey`] / [`BDDKeyPrepared`]) needed
//! to operate on it, and a library of arithmetic and logical operations driven by
//! pre-compiled Binary Decision Diagram (BDD) circuits.
//!
//! ## Computation Model
//!
//! Homomorphic arithmetic proceeds in three stages:
//!
//! 1. [`FheUint::encrypt_sk`] encrypts one polynomial containing the interleaved bits
//!    of a word. [`FheUint::pack`] packs bits that are already encrypted separately.
//!
//! 2. **Circuit bootstrapping** ([`FheUintPrepared::prepare`]): Every bit is extracted from
//!    the packed form, converted to LWE, bootstrapped through the circuit
//!    bootstrapping pipeline, and stored as a DFT-domain GGSW ciphertext.  The
//!    output is a [`FheUintPrepared`] value, ready to act as a CMux selector.
//!
//! 3. **BDD evaluation**: A compiled BDD circuit ([`BitCircuit`] / [`Circuit`])
//!    that encodes the desired operation is evaluated bit-by-bit using CMux gates
//!    ([`GLWECmux`]).  The result is a fresh packed-GLWE [`FheUint`].
//!
//! ## Key Structures
//!
//! | Type | Role |
//! |---|---|
//! | [`FheUint<D,T>`] | Packed ciphertext; one polynomial per integer |
//! | [`FheUintPrepared<D,T,BE>`] | Per-bit GGSW representation; selector for CMux |
//! | [`BDDKey<D,BRA>`] | Raw key bundle (circuit bootstrapping + switching keys) |
//! | [`BDDKeyPrepared<D,BRA,BE>`] | DFT-prepared key bundle |
//!
//! ## Supported operations
//!
//! All operations accept `u8`, `u16`, `u32`, `u64` and `u128` with the same width
//! for inputs and output. The module degree must be a multiple of that width.
//! Addition and subtraction wrap. Shifts use the low `log2(T::BITS)` bits
//! of the shift amount. Arithmetic right shift and signed comparison interpret
//! words in two's complement. Comparisons return a packed word with value zero or one.
//!
//! Two-word to one-word operations: [`FheUintAdd`], [`FheUintSub`], [`FheUintSll`], [`FheUintSrl`], [`FheUintSra`],
//! [`FheUintSlt`], [`FheUintSltu`], [`FheUintOr`], [`FheUintAnd`], [`FheUintXor`].
//!
//! One-word to one-word operations: [`FheUintIdentity`].
//!
//! ## Threading
//!
//! Both `FheUintPrepared` construction and BDD circuit evaluation expose
//! `_multi_thread` variants that partition independent output bits through the
//! selected backend's task executor. Each worker receives its own scratch
//! slice; the key structures are `Sync`. Serial backends remain serial.
//!
//! ## Scratch-Space Allocation
//!
//! All evaluation and preparation routines accept a mutable `ScratchArena<'_, BE>`.
//! Use [`ScratchArenaTakeFheUint`] for temporary packed words.
//! Size the arena using the corresponding `*_tmp_bytes` query.
pub use crate::api::{
    BDDCircuitExecute, BDDCircuitExecute1WTo1W, BDDCircuitExecute2WTo1W, BDDKeyEncryptSk, BDDKeyPreparedFactory, FheUintAdd,
    FheUintAnd, FheUintIdentity, FheUintOr, FheUintPrepare, FheUintPreparedEncryptSk, FheUintSll, FheUintSlt, FheUintSltu,
    FheUintSra, FheUintSrl, FheUintSub, FheUintXor, GGSWBlindRotation, GLWEBlindRetrieval, GLWEBlindRotation, GLWEBlindSelection,
    GLWECmux, GLWECswap,
};
pub use crate::circuits::{BitCircuit, BitCircuitFamily, BitCircuitInfo, BitSize, Circuit, GetBitCircuitInfo, Node};
pub use crate::encoding::{FromBits, ToBits, UnsignedInteger, encode_word_host};
pub use crate::layouts::{
    BDDKey, BDDKeyHelper, BDDKeyInfos, BDDKeyLayout, BDDKeyPrepared, FheUint, FheUintPrepareDebug, FheUintPrepared,
    FheUintPreparedDebug, FheUintPreparedFactory, GLWEBlindRetriever, GetGGSWBit, GetGGSWBitMut, ScratchArenaTakeFheUint,
};
