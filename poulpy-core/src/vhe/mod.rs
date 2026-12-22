//! Circuit definitions and proof operands for core operations.
//!
//! The circuit follows from the operand layouts. The arithmetic runs once on the capturing backend
//! ([`crate::capture`]), which records the requested roundings and sampling seeds. The prover derives
//! intermediate values from that trace, then feeds the remaining columns through [`operands`].
//!
//! The circuits cover secret-key GLWE [`encryption`], GLWE key switching ([`keyswitching`]) and
//! switching, automorphism and tensor key generation ([`key_generation`]).

pub mod encryption;
pub mod key_generation;
pub mod keyswitching;
pub mod operands;
#[cfg(test)]
mod tests;

pub use encryption::*;
pub use key_generation::*;
pub use keyswitching::*;
pub use operands::*;
