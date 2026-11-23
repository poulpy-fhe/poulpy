//! Public GBFV modulus switch: the change of a ciphertext's torus precision.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, SetK, TorusPrecision};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVModSwitchImpl,
};

/// The modulus switch of GBFV, Magma's `ModSwitch`: with no ciphertext modulus to switch, a
/// ciphertext is rounded to a lower torus precision, the destination's.
///
/// [`Self::gbfv_mod_switch_into`] writes `a` at the precision `k` of `dst`: rounded to it, ties
/// to even, when `dst` is narrower, which adds a rounding error of about `2^-k` times the norm of
/// the secret to the phase, and copied exactly when it is wider. The message is kept while the
/// noise stays above that rounding, and every later operation on the narrower ciphertext costs
/// less: a key switch, an automorphism or a product reads fewer limbs and gadget digits with the
/// same keys. The result records the plaintext modulus of `a` and no noise estimate.
/// [`Self::gbfv_mod_switch_assign`] rounds a ciphertext to a precision `k` at most its own, in
/// place, through a temporary at `k`.
///
/// The operation goes through the extension point [`GBFVModSwitchImpl`], whose reference
/// (`reference::mod_switch`, selected with
/// [`impl_gbfv_mod_switch_reference_full!`](crate::impl_gbfv_mod_switch_reference_full)) is the
/// core copy, whose narrowing is the normalization at the destination's precision with which
/// the GBFV key switch narrows its input, bit for bit.
///
/// # Errors
///
/// Before writing, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank or exceed the module degree, `k` is zero or
/// above the ciphertext's precision (`_assign`), or `scratch` is below
/// [`Self::gbfv_mod_switch_tmp_bytes`].
pub trait GBFVModSwitchOps<BE: GBFVModSwitchImpl> {
    /// Scratch of [`Self::gbfv_mod_switch_into`] for a destination of the layout of `res_infos`
    /// and a ciphertext of the layout of `a_infos`, and of [`Self::gbfv_mod_switch_assign`] for
    /// a ciphertext of the layout of `a_infos` and `res_infos` that layout at the precision `k`.
    fn gbfv_mod_switch_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Writes `a` at the precision of `dst` into `dst`.
    fn gbfv_mod_switch_into<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Rounds `dst` to the precision `k` in place.
    fn gbfv_mod_switch_assign<D>(&self, dst: &mut D, k: TorusPrecision, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos + SetK;
}
