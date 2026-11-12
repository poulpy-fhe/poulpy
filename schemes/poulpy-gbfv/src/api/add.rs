//! Public GBFV addition.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVAddImpl,
};

/// Ciphertext and plaintext addition.
///
/// A GBFV ciphertext holds `m / t + e` on the torus at every precision, so two ciphertexts
/// under the same plaintext modulus `t` add with no alignment: the sum encrypts `m_a + m_b`
/// modulo `t`, with the noise `e_a + e_b`. The operands and the destination may have
/// different precisions `k`; the sum is computed at the precision of the destination.
///
/// The sum is not normalized: the destination's canonical flag is cleared and the next
/// operation that reads it through a DFT normalizes it first. An operand the destination
/// cannot hold whole is normalized into it. The destination records `t`, and its noise
/// estimate is cleared.
///
/// A plaintext `pt`, an integer polynomial, is added as the message `pt / t`: the product
/// `round_k(pt tau)` by the inverse `tau` of `t` on the torus, which `ptxt_mod` holds for
/// the layout of the destination, exactly as encryption adds it to a zero encryption. As
/// `(pt + t q) / t = pt / t + q`, `pt` needs no reduction modulo `t`; it may be of a degree
/// dividing the ciphertext degree, and stands for its embedding `X -> X^(N/n)`.
///
/// # Errors
///
/// Before writing, when an operand records no plaintext modulus, the operands record
/// different ones, the destination and an operand differ in degree, `base2k` or rank, the
/// degree exceeds the module degree, or `scratch` is below the query. The plaintext variants
/// also refuse a plaintext modulus not prepared or prepared for another layout than the
/// destination's, a ciphertext under another plaintext modulus than it, and a plaintext it
/// is not prepared for: wider than its `pt_k`, of another `base2k` than the ciphertext, or of
/// a degree that does not divide the ciphertext degree or lies below the backend's minimum
/// degree.
pub trait GBFVAddOps<BE: GBFVAddImpl> {
    /// Scratch of [`Self::gbfv_add_into`] and [`Self::gbfv_add_assign`] on a destination of
    /// `res_size` limbs.
    fn gbfv_add_tmp_bytes(&self, res_size: usize) -> usize;

    /// Computes `dst = a + b`.
    fn gbfv_add_into<D, A, B>(&self, dst: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Computes `dst += a` in place; `dst` must record the plaintext modulus of `a`.
    fn gbfv_add_assign<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Scratch of [`Self::gbfv_add_pt_into`] and [`Self::gbfv_add_pt_assign`] for a
    /// destination of the layout of `ct_infos` and a plaintext of the layout of `pt_infos`.
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than `ptxt_mod`
    /// serves or a degree that does not embed into the ciphertext degree.
    fn gbfv_add_pt_tmp_bytes<C, P>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos;

    /// Computes `dst = a + pt`, with `ptxt_mod` prepared for the layout of `dst`.
    fn gbfv_add_pt_into<D, A, P>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>;

    /// Computes `dst += pt` in place, with `ptxt_mod` prepared for the layout of `dst`.
    fn gbfv_add_pt_assign<D, P>(
        &self,
        dst: &mut D,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>;
}
