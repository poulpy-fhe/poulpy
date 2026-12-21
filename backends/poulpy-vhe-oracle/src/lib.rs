//! The transparent proof system of `poulpy-vhe`, for tests only.
//!
//! A proof holds, in the clear, the values its session was fed that the verifier does not have, an anchor the columns
//! it commits to, and the verifier evaluates the circuit as [`Circuit`](poulpy_vhe::layouts::Circuit) defines it, in
//! the exact arithmetic of `poulpy-cpu-oracle`. What it accepts is the definition of the statements that hold, which a
//! proof system is tested against. It gives no secrecy and its digests are not collision resistant: its openings and
//! the state of its sessions are erased when they are dropped, but its proofs, its anchors and the temporaries it keeps
//! on the heap hold the values in the clear.
//!
//! It comes in three proof systems, by what a session is fed of a node that has a product. [`VHEOracle`] is fed the
//! values of a block. `VHEOracle<Sums>` also asks for the accumulator of each such node, and its verifier refuses one
//! that is not the sum of its node, limb for limb. `VHEOracle<Carries>` asks for the carry instead, its quotient and
//! its remainder, and its verifier refuses one that is not the carry of the rounding of the sum it computes.

mod eval;
mod vhe_impl;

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
