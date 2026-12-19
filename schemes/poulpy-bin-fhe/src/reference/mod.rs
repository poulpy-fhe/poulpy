//! Independently callable binary-FHE algorithms built on core and HAL.
//!
//! These bodies define the circuits reproduced by backend overrides. Same-layer
//! compositions are crate-private derived defaults on the OEP contracts.
use poulpy_core::layouts::LWEInfos;
use poulpy_hal::sampling::valid_uniform_precision;

pub mod bdd;
pub mod blind_rotation;
pub mod circuit_bootstrapping;

pub(crate) fn check_mask_precision(infos: &impl LWEInfos) {
    assert!(
        valid_uniform_precision(infos.base2k().as_usize(), infos.k().as_usize()),
        "invalid uniform mask radix or precision"
    );
}
