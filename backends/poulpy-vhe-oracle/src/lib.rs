//! The transparent proof system of `poulpy-vhe`, for tests only.
//!
//! A proof reveals the values the verifier cannot reconstruct. An anchor reveals the columns it commits to.
//! The verifier evaluates each [`Circuit`](poulpy_vhe::layouts::Circuit) using the exact arithmetic of
//! `poulpy-cpu-oracle`. It runs the shared suite of `poulpy-vhe`, which
//! fixes the verdict every proof system must reach.
//!
//! The oracle provides no secrecy or collision resistance. It erases openings and session state on drop.
//! Proofs, anchors and verifier temporaries can retain cleartext.
//!
//! [`VHEOracle`] takes the values of a block. The other systems also take a witness for each node that rounds a
//! product, as listed by [`Circuit::products`](poulpy_vhe::layouts::Circuit::products). `VHEOracle<Sums>` checks the
//! accumulator against the sum of the node, limb for limb. `VHEOracle<Carries>` checks the quotient and any
//! remainder against the rounding of that sum.

mod eval;
mod vhe_impl;

pub use vhe_impl::mixed;

#[cfg(test)]
mod tests;

use std::{fmt::Debug, hash::Hash, marker::PhantomData};

use poulpy_vhe::layouts::Rounding;

mod sealed {
    pub trait Sealed {}

    impl Sealed for super::Values {}
    impl Sealed for super::Sums {}
    impl Sealed for super::Carries {}
}

/// The three oracle systems [`Values`], [`Sums`] and [`Carries`] each fix a rounding mode and its wire tag.
pub trait OracleRounding: sealed::Sealed + Copy + Debug + Default + Eq + Hash + Send + Sync + 'static {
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

/// The oracle fed the carry of each node that rounds a product.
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

/// A stateless transparent proof system. `W` selects the witness for nodes that round a product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VHEOracle<W: OracleRounding = Values>(PhantomData<W>);
