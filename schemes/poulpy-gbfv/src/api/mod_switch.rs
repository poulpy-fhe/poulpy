//! Public GBFV modulus switch: the change of a ciphertext's torus precision.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, SetK, TorusPrecision};
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef};

/// The modulus switch of GBFV: with no ciphertext modulus to switch, a ciphertext is rounded to
/// a lower torus precision, the destination's.
///
/// [`Self::gbfv_mod_switch`] writes `a` at the precision `k` of `res`: rounded to it, ties
/// to even, when `res` is narrower, which adds a rounding error of about `2^-k` times the norm of
/// the secret to the phase, and copied exactly when it is wider. The message is kept while the
/// noise stays above that rounding, and every later operation on the narrower ciphertext costs
/// less: a key switch, an automorphism or a product reads fewer limbs and gadget digits with the
/// same keys. The result records the plaintext modulus of `a` and no noise estimate.
/// [`Self::gbfv_mod_switch_assign`] rounds a ciphertext to a precision `k` at most its own, in
/// place, and leaves it canonical.
///
/// The operation goes through the extension point [`GBFVModSwitchImpl`](crate::oep::GBFVModSwitchImpl), whose reference
/// (`reference::mod_switch`, selected with
/// [`impl_gbfv_mod_switch_reference_full!`](crate::impl_gbfv_mod_switch_reference_full)) is the
/// core copy, whose narrowing is the normalization at the destination's precision with which
/// the GBFV automorphism and inner product narrow their input, bit for bit.
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank or exceed the module degree, `k` is zero or
/// above the ciphertext's precision (`_assign`), or `scratch` is below
/// [`Self::gbfv_mod_switch_tmp_bytes`]. As a coefficient-domain operation it serves every degree
/// from 1, below the backend's minimum degree included.
pub trait GBFVModSwitchOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_mod_switch`] for a destination of the layout of `res_infos`
    /// and a ciphertext of the layout of `a_infos`, and of [`Self::gbfv_mod_switch_assign`] for
    /// `res_infos` the layout of `res` at the precision `k` and `a_infos` the layout of `res`.
    fn gbfv_mod_switch_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Writes `a` at the precision of `res` into `res`.
    fn gbfv_mod_switch<D, A>(&self, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;

    /// Rounds `res` to the precision `k` in place.
    fn gbfv_mod_switch_assign<D>(&self, res: &mut D, k: TorusPrecision, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE> + SetK;
}
