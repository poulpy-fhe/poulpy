#![deny(rustdoc::broken_intra_doc_links)]
//! # poulpy-vhe
//!
//! Backend-agnostic verifiable homomorphic encryption, built on `poulpy-hal` alone.
//!
//! A computation is proven as the `poulpy-hal` operations it runs: a [`Circuit`] states them as
//! constraints over polynomials, a [`CircuitChain`] spreads a computation over circuits that follow one another,
//! and a proof system proves that the values the computation produced satisfy it. A prover is fed those values
//! through a [`ProverSession`], block by block, and never runs the computation: what lies between the operands of a
//! block follows from the [`Trace`] its run left, the sum or the carry of each of its products and the seeds of its
//! sampled values, which [`capture`] fills while the computation runs.
//! [`layouts`] holds the handles ([`Prover`], [`Verifier`]), the circuit, the chain, the session and
//! what a proof is made of.
//! [`api`] holds the operations, as traits on the handles; each dispatches, through the private `delegates`, to the
//! [`oep`] family its [`ProverBackend`] implements.
//! Use [`CircuitChain`] with the handle traits for proving and verification. [`MixedChain`]
//! supports experimental mixed-ring replay and bindings. It has no generic proof operation
//! and does not accept blocks with coins.
//!
//! For capture, build a [`capture::ReplayPlan`] using [`Circuit::product_slots`], check it
//! with [`capture::ReplayPlan::prepare`] and use [`capture::CheckedReplayPlan::allocate`].
//! Each [`Trace::replay`] refills the trace using its bound schedule.
//!
//! The crate root exports caller-facing types and operations. Backend implementors
//! use [`oep`] for the extension traits and shared validators, and the layout methods its Safety texts name, such as
//! [`ProverSession::from_data`] and [`ProofArena::assert_capacity`].
//! Enable `test-utils` for the `test_suite` module and registration macros.
//! Arithmetic backends use `vhe_capture_test_suite!`. Proof backends use
//! `vhe_backend_test_suite!` and two implementations of one proof system can
//! check opening transfer with `vhe_backend_transfer_test_suite!`.
pub mod api;
pub mod capture;
mod delegates;
mod derived;
pub mod error;
pub mod layouts;
pub mod oep;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_suite;

pub use api::{
    ProofArenaAlloc, ProverNew, VHEAnchorVerify, VHECommit, VHECommitSize, VHEProverCircuitPrepare, VHESession, VHESessionDerive,
    VHESessionFeed, VHEVerifierCircuitPrepare, VHEVerify, VerifierNew,
};
pub use error::{Result, VHEError};
pub use layouts::{
    Anchor, AnchorDisclosure, AnchorLaw, ByRing, ChainBindings, ChainCheckpoints, Circuit, CircuitChain, CircuitChainBlock,
    CircuitChainOperand, CircuitCoins, CircuitFactor, CircuitLimbs, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole,
    CircuitOutput, CircuitProduct, CircuitProof, CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout, CircuitWire,
    Claim, Digest, Instance, MixedChain, Opening, Proof, ProofArena, ProofKind, Prover, ProverBackend, ProverCircuitPrepared,
    ProverSession, RingCircuit, RingColumn, RingFeed, Rounding, Trace, Verifier, VerifierCircuitPrepared, VerifierKeys, Wipe,
};
