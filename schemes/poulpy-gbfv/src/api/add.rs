//! Public GBFV addition.

use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextScaled, GBFVPlaintextScaledToBackendMut, GBFVPlaintextToBackendRef,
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
/// `round_k(pt tau)` by the inverse `tau` of `t` on the torus, exactly as encryption adds it
/// to a zero encryption. [`Self::gbfv_plaintext_scale`] computes it once, on the backend,
/// into a [`GBFVPlaintextScaled`] for one ciphertext layout, and each plaintext addition
/// adds that torus plaintext to the body of the ciphertext limb by limb. As
/// `(pt + t q) / t = pt / t + q`, `pt` needs no reduction modulo `t`; it may be of a degree
/// dividing the ciphertext degree, and stands for its embedding `X -> X^(N/n)`.
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when an operand records no plaintext modulus, the operands record
/// different ones, the destination and an operand differ in degree, `base2k` or rank, the
/// degree exceeds the module degree, or `scratch` is below the query. Additions act on
/// coefficients and serve every degree from 1, below the backend's minimum degree included. The plaintext additions
/// also refuse a plaintext not scaled, scaled for another ciphertext layout than the
/// destination's, or by the inverse of another plaintext modulus than the ciphertext
/// records. The scaling refuses a plaintext modulus not prepared, a plaintext it is not
/// prepared for (wider than its `pt_k`, of another `base2k` than its ciphertext layout, or of
/// a degree that does not divide its ciphertext degree), a scaled plaintext allocated for
/// another layout than it serves, and an arena below the query.
pub trait GBFVAddOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_add`], [`Self::gbfv_add_assign`],
    /// [`Self::gbfv_add_pt`] and [`Self::gbfv_add_pt_assign`] on a destination of the layout
    /// of `res_infos`.
    fn gbfv_add_tmp_bytes<R>(&self, res_infos: &R) -> usize
    where
        R: GLWEInfos;

    /// Computes `res = a + b`.
    fn gbfv_add<D, A, B>(&self, res: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>;

    /// Computes `res += a` in place; `res` must record the plaintext modulus of `a`.
    fn gbfv_add_assign<D, A>(&self, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;

    /// Computes `res = a + pt`, with `pt` scaled for the layout of `res`.
    fn gbfv_add_pt<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;

    /// Computes `res += pt` in place, with `pt` scaled for the layout of `res`.
    fn gbfv_add_pt_assign<D>(&self, res: &mut D, pt: &GBFVPlaintextScaled<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>;

    /// Scratch of [`Self::gbfv_plaintext_scale`] for a plaintext of the layout of `pt_infos`
    /// and a plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext
    /// modulus or its layout).
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than
    /// `ptxt_mod_infos` or a degree that does not embed into the ciphertext degree.
    fn gbfv_plaintext_scale_tmp_bytes<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Scales the plaintext `pt` into `res` as the addend of the ciphertexts of the layout
    /// `ptxt_mod` is prepared for: `round_k(pt tau)`, as encryption scales it. As in
    /// encryption, `pt` may be any representative at most `pt_k` bits wide, of a degree
    /// dividing the ciphertext degree, standing for its embedding `X -> X^(N/n)`. `res`, a
    /// [`GBFVPlaintextScaled`] or one carved from an arena
    /// ([`GBFVPlaintextScaledViewMut`](crate::layouts::GBFVPlaintextScaledViewMut)), records `t`.
    fn gbfv_plaintext_scale<R, P>(
        &self,
        res: &mut R,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextScaledToBackendMut<BE>,
        P: GBFVPlaintextToBackendRef<BE>;
}
