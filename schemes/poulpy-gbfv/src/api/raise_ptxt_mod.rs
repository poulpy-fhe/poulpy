//! Public GBFV plaintext modulus raise: from `t` to a multiple `t_sq`.

use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVRaisePtxtModPrepared};

/// The raise of the plaintext modulus of a ciphertext from `t` to a multiple `t_sq = u t`, such
/// as a generator of `(t^2)` that lifted field bootstrapping takes as input.
///
/// [`Self::gbfv_raise_ptxt_mod`] divides `a` by `u` and writes it, rounded to the precision of
/// `res`, into `res`. A ciphertext of phase `m / t + e + r`, `r` the ring element its
/// representatives on the torus carry, becomes one of phase `(m + t r) / t_sq + e / u`: it
/// encrypts `m + t r` under `t_sq`, which decrypts to `m` modulo `t`, with the noise `e / u` and
/// the rounding of the coefficients, about `2^-k` times the norm of the secret. The result
/// records `t_sq` and no noise estimate.
///
/// The division is two core products by the constants of [`GBFVRaisePtxtModPrepared`], `v` and
/// `round(2^K / d)`, `1 / u = v / d`: the product by `v` is exact, held at the width of `v` above
/// the precision of `a`. The products accumulate digit products as every GBFV product does, so
/// the ciphertext's `base2k` keeps them exact on the backend (`Module::max_base2k`).
///
/// The operation goes through the extension point
/// [`GBFVRaisePtxtModImpl`](crate::oep::GBFVRaisePtxtModImpl), whose reference
/// (`reference::raise_ptxt_mod`) is selected with
/// [`impl_gbfv_raise_ptxt_mod_reference_full!`](crate::impl_gbfv_raise_ptxt_mod_reference_full).
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when the ciphertext does not record the
/// raise's `t` or is of another `base2k` than the raise's; the destination and the ciphertext
/// differ in degree, `base2k` or rank or exceed the module degree; the destination is below the
/// backend's minimum degree or the degree of `t` and `t_sq`, or more precise than the raise
/// writes; or `scratch` is below [`Self::gbfv_raise_ptxt_mod_tmp_bytes`].
pub trait GBFVRaisePtxtModOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_raise_ptxt_mod`] for a destination of the layout of `res_infos`
    /// and a ciphertext of the layout of `a_infos`.
    fn gbfv_raise_ptxt_mod_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, raise: &GBFVRaisePtxtModPrepared<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Writes `a` divided by `u` into `res`, under `t_sq`.
    fn gbfv_raise_ptxt_mod<D, A>(
        &self,
        res: &mut D,
        a: &A,
        raise: &GBFVRaisePtxtModPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;
}
