//! Operations on binary ciphertexts and encrypted words.
//!
//! Module operations dispatch through [`crate::oep`]. Allocation and sizing are direct
//! on the module. The arithmetic traits on [`FheUint`](crate::layouts::FheUint)
//! call the module's BDD executor or select between packed words with a CMux.
mod arithmetic;
mod bdd;
mod blind_rotation;
mod circuit_bootstrapping;
mod selection;
pub use arithmetic::*;
pub use bdd::*;
pub use blind_rotation::*;
pub use circuit_bootstrapping::*;
pub use selection::*;
