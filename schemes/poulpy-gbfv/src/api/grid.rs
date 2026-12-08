//! Public rounding of GBFV ciphertexts to a grid.

use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid};

/// Rounding of a GBFV ciphertext to the grid `(1 / M) Z` of an integer modulus `M`: the core of
/// the inner product of bootstrapping ([`GBFVInnerProductOps`](crate::api::GBFVInnerProductOps)),
/// a modulus switch to `M` followed by a scaling back to the ciphertext precision.
///
/// Every coefficient `x` of the ciphertext, on the torus, becomes `round(M x) / M`, rounded to
/// the precision of the destination. A ciphertext of phase `c_0 + c_1 s = m / p + e` becomes one
/// of phase `(p m + e') / M` modulo 1 under `M = p^2` (or `(m + e') / M` under `M = p`): the
/// rounding errors of the coefficients, times the secret, form `e'`, and the multiple of `M`
/// that `M (c_0 + c_1 s)` carries becomes an integer and disappears modulo 1. So `e'` is small when the secret is sparse, the reason for the
/// sparse-secret encapsulation around it. The result records `M`, canonical and with no noise
/// estimate.
///
/// The rounding is two core products by the constants of the grid, through
/// [`GBFVGridImpl`](crate::oep::GBFVGridImpl), whose reference derives the result: at a tie of
/// `M x`, `x` is its centred representative. The products accumulate digit products as every
/// GBFV product does, so the ciphertext's `base2k` keeps them exact on the backend
/// (`Module::max_base2k`).
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when the ciphertext records no plaintext modulus or is of another `base2k`
/// than the grid's, the destination and the ciphertext differ in degree, `base2k` or rank or
/// exceed the module degree, the destination is below the backend's minimum degree or more
/// precise than the grid's precision, or `scratch` is below
/// [`Self::gbfv_round_to_grid_tmp_bytes`].
pub trait GBFVGridOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_round_to_grid`] for a destination of the layout of `res_infos` and
    /// a ciphertext of the layout of `a_infos`.
    fn gbfv_round_to_grid_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, grid: &GBFVGrid<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Writes `a` rounded to the grid of `grid` into `res`.
    fn gbfv_round_to_grid<D, A>(&self, res: &mut D, a: &A, grid: &GBFVGrid<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;
}
