//! Public rounding of GBFV ciphertexts to a grid.

use anyhow::Result;
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid},
    oep::GBFVGridImpl,
};

/// Rounding of a GBFV ciphertext to the grid `(1 / M) Z` of an integer modulus `M`: the core of
/// Magma's `InnerProduct`, its modulus switch to `M` followed by `ScaleAndRound` back to the
/// ciphertext modulus.
///
/// Every coefficient `x` of the ciphertext, on the torus, becomes `round(M x) / M`, rounded to
/// the precision of the destination. A ciphertext of phase `c_0 + c_1 s = m / p + e` becomes one
/// of phase `(p m + e') / M` modulo 1 under `M = p^2` (or `(m + e') / M` under `M = p`): the
/// rounding errors of the coefficients, times the secret, form `e'`, and the multiple of `M`
/// that `M (c_0 + c_1 s)` carries becomes an integer and disappears modulo 1, as the multiple of
/// `q` does in Magma. So `e'` is small when the secret is sparse, the reason for the
/// sparse-secret encapsulation around it. The result records `M`, canonical and with no noise
/// estimate.
///
/// The rounding runs on the backend through the hook of
/// [`GBFVGridImpl`](crate::oep::GBFVGridImpl), under the plan of the grid.
///
/// # Errors
///
/// Before writing, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank or exceed the module degree, or `scratch` is
/// below [`Self::gbfv_round_to_grid_tmp_bytes`]. As a coefficient-domain operation it serves
/// every degree from 1, the backend's minimum degree included.
pub trait GBFVGridOps<BE: GBFVGridImpl> {
    /// Scratch of [`Self::gbfv_round_to_grid`] at degree `n`.
    fn gbfv_round_to_grid_tmp_bytes(&self, n: usize, grid: &GBFVGrid<BE>) -> usize;

    /// Writes `a` rounded to the grid of `grid` into `res`.
    fn gbfv_round_to_grid<D, A>(&self, res: &mut D, a: &A, grid: &GBFVGrid<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;
}
