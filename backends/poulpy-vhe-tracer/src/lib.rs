#![allow(clippy::too_many_arguments)]

//! A backend that renders the circuit of a computation, for `poulpy-vhe`.
//!
//! [`Tracer`] implements the required operations of `poulpy-hal` on symbols. A computation written against any
//! backend runs on a module of it with operands that hold no data, and what it leaves is the
//! [`Circuit`](poulpy_vhe::layouts::Circuit) a proof of that computation states: a node per normalization, over
//! the operands the caller declares.

mod backend;
mod chain;
pub use chain::{TracedChain, end_chain};
mod hal;
mod limbs;
mod state;
#[cfg(feature = "enable-bin-fhe")]
pub mod tfhe;
mod trace;

#[cfg(feature = "enable-ckks")]
mod ckks_impl;
#[cfg(any(test, feature = "enable-core"))]
mod core_impl;
#[cfg(test)]
mod tests;

pub use backend::{Handle, Tracer};
pub use state::Holder;
pub use trace::{
    Output, Traced, begin, declare_mat_znx, declare_scalar_znx, declare_svp_ppol, declare_vec_znx, declare_vmp_pmat, end,
    end_with_replay, output_mat_znx, output_vec_znx,
};
