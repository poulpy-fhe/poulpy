//! Operations on binary ciphertexts and encrypted words.
//!
//! Module operations dispatch through [`crate::oep`]. Allocation and sizing are direct
//! on the module. The arithmetic traits on [`FheUint`](crate::layouts::FheUint)
//! compose BDD evaluation, staged arithmetic or direct CMux selection.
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
