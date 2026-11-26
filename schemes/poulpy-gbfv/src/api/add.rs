//! Public GBFV addition.

use anyhow::Result;
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, ModuleCoreAlloc},
};
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::{
    layouts::{
        GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextScaled,
        GBFVPlaintextToBackendRef, SetGBFVInfos, plaintext_scaled_layout,
    },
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
/// `round_k(pt tau)` by the inverse `tau` of `t` on the torus, exactly as encryption adds it
/// to a zero encryption. [`GBFVPlaintextScaledFactory::gbfv_plaintext_scale`] computes it once, on the backend,
/// into a [`GBFVPlaintextScaled`] for one ciphertext layout, and each plaintext addition
/// adds that torus plaintext to the body of the ciphertext limb by limb. As
/// `(pt + t q) / t = pt / t + q`, `pt` needs no reduction modulo `t`; it may be of a degree
/// dividing the ciphertext degree, and stands for its embedding `X -> X^(N/n)`.
///
/// # Errors
///
/// Before writing, when an operand records no plaintext modulus, the operands record
/// different ones, the destination and an operand differ in degree, `base2k` or rank, the
/// degree exceeds the module degree, or `scratch` is below the query. The plaintext additions
/// also refuse a plaintext not scaled, scaled for another ciphertext layout than the
/// destination's, or by the inverse of another plaintext modulus than the ciphertext
/// records. The scaling refuses a plaintext modulus not prepared, a plaintext it is not
/// prepared for (wider than its `pt_k`, of another `base2k` than its ciphertext layout, or of
/// a degree that does not divide its ciphertext degree or lies below the backend's minimum
/// degree), a scaled plaintext allocated for another layout than it serves, and an arena
/// below the query.
pub trait GBFVAddOps<BE: GBFVAddImpl> {
    /// Scratch of [`Self::gbfv_add_into`], [`Self::gbfv_add_assign`],
    /// [`Self::gbfv_add_pt_into`] and [`Self::gbfv_add_pt_assign`] on a destination of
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

    /// Computes `dst = a + pt`, with `pt` scaled for the layout of `dst`.
    fn gbfv_add_pt_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Computes `dst += pt` in place, with `pt` scaled for the layout of `dst`.
    fn gbfv_add_pt_assign<D>(&self, dst: &mut D, pt: &GBFVPlaintextScaled<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos;
}

/// Allocates, sizes and scales [`GBFVPlaintextScaled`] on a module. The scaling goes through
/// the extension point [`GBFVAddImpl`](crate::oep::GBFVAddImpl).
pub trait GBFVPlaintextScaledFactory<BE: Backend>
where
    Self: Sized + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>,
{
    /// The scaled plaintext of the ciphertext layout of `infos`, a plaintext modulus prepared
    /// or its layout, holding none yet: the addition refuses it until it is scaled.
    fn gbfv_plaintext_scaled_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextScaled<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextScaled::alloc_from_infos(self, infos)
    }

    fn gbfv_plaintext_scaled_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        self.glwe_plaintext_bytes_of_from_infos(&plaintext_scaled_layout(infos))
    }

    /// Scratch of [`Self::gbfv_plaintext_scale`] for a plaintext of the layout of `pt_infos`.
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than `ptxt_mod`
    /// serves or a degree that does not embed into the ciphertext degree.
    fn gbfv_plaintext_scale_tmp_bytes<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos;

    /// Scales the plaintext `pt` into `res` as the addend of the ciphertexts of the layout
    /// `ptxt_mod` is prepared for: `round_k(pt tau)`, as encryption scales it. As in
    /// encryption, `pt` may be any representative at most `pt_k` bits wide, of a degree
    /// dividing the ciphertext degree, standing for its embedding `X -> X^(N/n)`. `res`
    /// records `t`.
    fn gbfv_plaintext_scale<P>(
        &self,
        res: &mut GBFVPlaintextScaled<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>;
}
