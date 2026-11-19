//! Public GBFV plaintext modulus switches.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut};

use crate::{
    layouts::{GBFVBootstrappingModuli, GBFVBootstrappingModulus, SetGBFVInfos},
    oep::{GBFVEncodingImpl, GBFVPtxtModSwitchImpl},
};

/// Switches of a GBFV ciphertext between the plaintext moduli of bootstrapping, Magma's
/// `SetPlaintextModulus`.
///
/// The switch reinterprets the ciphertext under another of the four moduli of
/// [`GBFVBootstrappingModuli`] (`t`, `t^2`, `p`, `p^2`): its phase, data and canonical flag are
/// unchanged, it records the new plaintext modulus and, as an evaluation output, no noise
/// estimate. A ciphertext of `m / M` under
/// the modulus `M` is then one of `(M' / M) m / M'` under the target `M'`: from `t` to `p` the
/// message becomes `beta m`, `beta = p / t` a ring element, and from `p` back to `t` a message
/// `beta m` becomes `m`. The message stays exact only when `(M' / M) m` is a ring element; the
/// switch itself does not check it, nor the noise budget, which is relative to `1 / M'`
/// afterwards.
///
/// The moduli share one batch encoder, so the switch keeps the slots aligned.
///
/// # Errors
///
/// Before writing, when the ciphertext exceeds the module degree, records no plaintext modulus,
/// or records none of the four moduli of `moduli`.
pub trait GBFVPtxtModSwitchOps<BE: GBFVPtxtModSwitchImpl> {
    /// Records the modulus `target` of `moduli` as the plaintext modulus of `dst`.
    fn gbfv_switch_ptxt_mod_assign<D>(
        &self,
        dst: &mut D,
        moduli: &GBFVBootstrappingModuli<BE>,
        target: GBFVBootstrappingModulus,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        BE: GBFVEncodingImpl;
}
