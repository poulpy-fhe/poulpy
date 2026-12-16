//! Proofs of the operations of this crate, with `poulpy-vhe`.
//!
//! An operation of the crate is a fixed sequence of `poulpy-hal` operations, so its circuit is fixed too, and no
//! operation is written a second time to be proven. The operation runs once on the capturing backend
//! ([`crate::capture`]), under a tap of `poulpy-vhe` that keeps in a trace what a proof needs of its products and
//! of its samplings. A [`ProverSession`](poulpy_vhe::layouts::ProverSession) derives every value between the
//! operands from that trace, where the arithmetic backend holds it, and is fed the operands ([`operands`]).
//!
//! The circuit of an operation is the one the tracing backend of `poulpy-vhe-tracer` renders from its reference.
//! Some are also written here by hand, as functions of the layouts, each beside the reference it states: the
//! secret-key encryption of a `GLWE` ([`encryption`]), its key switch
//! ([`keyswitching`]), and the generation under secret keys of a switching key, of an automorphism key and of a
//! tensor key ([`key_generation`]). They state what the rendering is checked against.

pub mod encryption;
pub mod key_generation;
pub mod keyswitching;
pub mod operands;

pub use encryption::*;
pub use key_generation::*;
pub use keyswitching::*;
pub use operands::*;
