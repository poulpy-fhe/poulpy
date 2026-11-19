//! The grid `(1 / M) Z` of an integer plaintext modulus `M`, with the backend's plan.

use std::{fmt, sync::Arc};

use anyhow::{Result, ensure};
use poulpy_hal::layouts::Module;

use super::GBFVPlaintextModulus;
use crate::oep::GBFVGridImpl;

/// The grid `(1 / M) Z` of an integer plaintext modulus `M`, such as the BFV modulus `p` or
/// `p^2` of bootstrapping, with the backend's plan of `M`, built once.
///
/// [`GBFVGridOps::gbfv_round_to_grid`](crate::api::GBFVGridOps::gbfv_round_to_grid) rounds
/// every coefficient of a ciphertext to it and records `M` as the plaintext modulus of the
/// result, which therefore shares the instance given here.
pub struct GBFVGrid<BE: GBFVGridImpl> {
    modulus: Arc<GBFVPlaintextModulus>,
    plan: BE::GridPlan,
}

impl<BE: GBFVGridImpl> fmt::Debug for GBFVGrid<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVGrid")
            .field("modulus", self.modulus.characteristic())
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVGridImpl> GBFVGrid<BE> {
    /// The grid of the integer plaintext modulus `modulus`, `M` its characteristic, and the
    /// backend's plan of `M`.
    ///
    /// Errors when `modulus` is not an integer.
    pub fn new(module: &Module<BE>, modulus: &Arc<GBFVPlaintextModulus>) -> Result<Self> {
        ensure!(modulus.n() == 1, "grid: the modulus must be an integer");
        Ok(Self {
            plan: BE::gbfv_grid_plan_create(module, modulus.characteristic()),
            modulus: modulus.clone(),
        })
    }

    /// The plaintext modulus `M`.
    pub fn modulus(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.modulus
    }

    pub(crate) fn plan(&self) -> &BE::GridPlan {
        &self.plan
    }
}
