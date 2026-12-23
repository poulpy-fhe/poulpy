//! A backend that renders the circuit of a computation, for `poulpy-vhe`.
//!
//! [`Tracer`] implements the required operations of `poulpy-hal` on symbols. A computation written against any
//! backend runs on a module of it with operands that hold no data, and what it leaves is the
//! [`Circuit`](poulpy_vhe::layouts::Circuit) a proof of that computation states: a node per normalization, over
//! the operands the caller declares. [`Tracing`] holds the methods of a run on that module.

mod backend;
mod chain;
pub use chain::{SampledSecret, TracedChain};
mod hal;
mod limbs;
mod state;
#[cfg(feature = "enable-bin-fhe")]
mod tfhe;
mod trace;

#[cfg(feature = "enable-ckks")]
mod bootstrapping;
#[cfg(feature = "enable-ckks")]
mod ckks_impl;
#[cfg(any(test, feature = "enable-core"))]
mod core_impl;
#[cfg(test)]
mod tests;

pub use backend::{Handle, Tracer};
#[cfg(feature = "enable-ckks")]
pub use bootstrapping::CKKSTracing;
#[cfg(any(test, feature = "enable-core"))]
pub use core_impl::{AutomorphismKey, CoreTracing, EvaluationKey};
pub use state::Holder;
#[cfg(feature = "enable-bin-fhe")]
pub use tfhe::BinFheTracing;
pub use trace::{Output, Traced, Tracing};
