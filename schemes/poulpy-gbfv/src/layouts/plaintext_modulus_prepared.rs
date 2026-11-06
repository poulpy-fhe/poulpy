//! The plaintext modulus prepared for a backend.

use std::sync::Arc;

use poulpy_hal::layouts::Module;

use super::GBFVPlaintextModulus;
use crate::oep::GBFVEncryptionImpl;

/// The plaintext modulus `t` and the backend's plans for scaling by `1/t` and multiplying by
/// `t`, built once.
///
/// Encryption records the shared `t` in the ciphertext, and decryption checks that it is the
/// `t` this object holds.
pub struct GBFVPlaintextModulusPrepared<BE: GBFVEncryptionImpl> {
    ptxt_mod: Arc<GBFVPlaintextModulus>,
    plans: BE::PtxtModPlans,
}

impl<BE: GBFVEncryptionImpl> GBFVPlaintextModulusPrepared<BE> {
    /// Prepares `ptxt_mod` for the backend of `module`.
    pub fn new(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus) -> Self {
        Self {
            plans: BE::gbfv_ptxt_mod_plans_create(module, ptxt_mod),
            ptxt_mod: Arc::new(ptxt_mod.clone()),
        }
    }

    /// The plaintext modulus.
    pub fn ptxt_mod(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.ptxt_mod
    }

    pub(crate) fn plans(&self) -> &BE::PtxtModPlans {
        &self.plans
    }
}
