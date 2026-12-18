//! The transparent proof system of `poulpy-vhe`, for tests only.
//!
//! A proof holds the secret and internal values its session was fed in the clear, an anchor the columns it commits
//! to, and the verifier evaluates the circuit as [`Circuit`](poulpy_vhe::layouts::Circuit) defines it, in the exact
//! arithmetic of `poulpy-cpu-oracle`. It is the definition of what satisfying a circuit means that a proof system
//! is tested against. It gives no secrecy and its digests are not collision resistant: its openings and the state of its sessions are
//! erased when they are dropped, but its proofs and anchors, and the temporaries it keeps on the heap, hold the values
//! in the clear.
//!
//! It comes in three proof systems, by what a session is fed of a node that has a product. [`VHEOracle`] is fed the
//! values of a block. `VHEOracle<Sums>` also asks for the accumulator of every node that has one, holds them in
//! its proofs, and its verifier refuses one that is not the sum of its node, limb for limb: it is what a proving
//! operation that hands accumulators over is tested against. `VHEOracle<Carries>` asks for the carry of each such
//! node instead, its quotient and its remainder, and its verifier refuses one that is not the carry of the
//! rounding of the sum it computes.

mod eval;
mod vhe_impl;

pub use vhe_impl::mixed;

#[cfg(test)]
mod tests;

use std::{fmt::Debug, hash::Hash, marker::PhantomData};

use poulpy_vhe::layouts::Rounding;

/// What an oracle is fed of a node that has a product: [`Values`], [`Sums`] or [`Carries`].
pub trait OracleRounding: Copy + Debug + Default + Eq + Hash + Send + Sync + 'static {
    /// What a session of the oracle is fed.
    const ROUNDING: Rounding;
    /// The wire tag of the oracle.
    const WIRE_TAG: u32;
}

/// The oracle fed the values of a block alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Values;

/// The oracle fed the accumulator of each node that has one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Sums;

/// The oracle fed the carry of each node that has a product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Carries;

impl OracleRounding for Values {
    const ROUNDING: Rounding = Rounding::Values;
    const WIRE_TAG: u32 = u32::from_le_bytes(*b"ORCL");
}

impl OracleRounding for Sums {
    const ROUNDING: Rounding = Rounding::Sum;
    const WIRE_TAG: u32 = u32::from_le_bytes(*b"ORS2");
}

impl OracleRounding for Carries {
    const ROUNDING: Rounding = Rounding::Carry;
    const WIRE_TAG: u32 = u32::from_le_bytes(*b"ORCC");
}

/// The transparent proof system, fed what `W` names of a node that has a product. It has no parameter and no
/// state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VHEOracle<W: OracleRounding = Values>(PhantomData<W>);
