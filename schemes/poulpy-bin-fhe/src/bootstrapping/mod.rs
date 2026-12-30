//! Blind-rotation algorithms and bootstrapping setup.

mod cggi;
pub(crate) mod host_znx;
mod log_gap;
mod mod_switch;
mod monomials;

pub use cggi::CGGI;
pub(crate) use log_gap::{circuit_bootstrapping_log_gap_in, circuit_bootstrapping_lut_shape};
pub use mod_switch::mod_switch_from_limbs;
pub(crate) use monomials::prepare_monomials;
use poulpy_core::layouts::GGSWAlloc;
use poulpy_hal::{api::ModuleN, layouts::galois_element};

use crate::layouts::{BlindRotationKey, BlindRotationKeyInfos};

/// Marker trait for blind-rotation algorithm variants.
///
/// Implementors act as phantom types that bind a specific algorithm identity
/// to key and execution types.  This prevents accidental cross-algorithm key
/// usage at the type level.  Currently the only implementation is [`CGGI`].
pub trait BlindRotationAlgo: Sync {
    /// Allocates a zero-filled [`BlindRotationKey`] from a dimension descriptor.
    fn blind_rotation_key_alloc<M, A>(module: &M, infos: &A) -> BlindRotationKey<M::OwnedBuf, Self, M::ZnxWord>
    where
        M: GGSWAlloc + ModuleN,
        A: BlindRotationKeyInfos,
        Self: Sized;
}

pub(crate) fn trace_galois_elements(log_n: usize, cyclotomic_order: i64) -> Vec<i64> {
    (0..log_n)
        .map(|i| {
            if i == 0 {
                -1
            } else {
                galois_element(1 << (i - 1), cyclotomic_order)
            }
        })
        .collect()
}
