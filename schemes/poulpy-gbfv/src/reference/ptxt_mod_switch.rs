//! Reference GBFV plaintext modulus switches.
//!
//! A switch reinterprets a ciphertext under another plaintext modulus of bootstrapping: the
//! phase is unchanged, so no core operation runs, and only the recorded modulus changes.

use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::{api::ModuleN, layouts::Module};

use crate::{
    layouts::{GBFVBootstrappingModuli, GBFVBootstrappingModulus, SetGBFVInfos, validation::check_ptxt_mod_switch_operands},
    oep::GBFVEncodingImpl,
};

/// Reference bodies of [`GBFVPtxtModSwitchImpl`](crate::oep::GBFVPtxtModSwitchImpl), which
/// [`impl_gbfv_ptxt_mod_switch_reference_full!`](crate::impl_gbfv_ptxt_mod_switch_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVPtxtModSwitchReference<BE: GBFVEncodingImpl> {
    /// Records the modulus `target` of `moduli` in `dst`, sharing its instance, and leaves the
    /// data, the canonical flag and the noise estimate of `dst` as they are. Refuses, before
    /// writing, the ciphertexts
    /// [`GBFVPtxtModSwitchOps::gbfv_switch_ptxt_mod_assign`](crate::api::GBFVPtxtModSwitchOps::gbfv_switch_ptxt_mod_assign)
    /// documents.
    fn gbfv_switch_ptxt_mod_assign_reference<D>(
        &self,
        dst: &mut D,
        moduli: &GBFVBootstrappingModuli<BE>,
        target: GBFVBootstrappingModulus,
    ) -> Result<()>
    where
        D: GLWEInfos + SetGBFVInfos,
        Self: ModuleN,
    {
        check_ptxt_mod_switch_operands("gbfv_switch_ptxt_mod_assign", self.n(), &*dst, moduli)?;
        dst.set_ptxt_mod(moduli.get(target).clone());
        Ok(())
    }
}

impl<BE: GBFVEncodingImpl> GBFVPtxtModSwitchReference<BE> for Module<BE> {}
