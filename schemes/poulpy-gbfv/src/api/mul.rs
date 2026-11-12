//! Public GBFV plaintext multiplication.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVMulImpl,
};

/// Ciphertext and plaintext multiplication.
///
/// A plaintext multiplies a ciphertext as an integer polynomial: a ciphertext holding
/// `m / t + e` times `r` holds `r m / t + r e`, and as `r m = (r m mod t) + t q` for an
/// integer polynomial `q`, which vanishes modulo 1, the product encrypts `r m` modulo `t`
/// with no scaling and no loss of precision. Its noise is `r e`, at most `|r|_1 |e|_inf`, so
/// a plaintext multiplies through its smallest representative.
///
/// [`Self::gbfv_plaintext_prepare`] therefore reduces the plaintext modulo `t` once, on the
/// backend: it scales the plaintext onto the torus as encryption does and multiplies by `t`
/// and rounds as decryption does, into a representative with coefficients at most
/// `|t|_1 (1/2 + 2^-base2k) + 1/2`, and prepares it as a convolution operand. Each
/// multiplication is then one product of the ciphertext by that prepared plaintext, which
/// costs about `log2(|t|_1 sqrt(n))` bits of noise budget whatever representative was given.
///
/// The product is normalized at the precision of the destination, records `t`, and has no
/// noise estimate.
///
/// # Errors
///
/// The preparation refuses, before writing, a plaintext modulus not prepared, a plaintext it
/// is not prepared for (wider than its `pt_k`, of another `base2k` than its ciphertext
/// layout, or of a degree that does not divide its ciphertext degree or lies below the
/// backend's minimum degree), a prepared plaintext allocated for another layout than it
/// serves, and an arena below the query. The multiplication refuses, before writing, a
/// ciphertext without a plaintext modulus, a destination of another degree, `base2k` or rank
/// than the ciphertext or a degree above the module degree, a plaintext not prepared, of
/// another degree or `base2k` than the ciphertext or reduced modulo another plaintext modulus
/// than the ciphertext records, and an arena below the query.
pub trait GBFVMulOps<BE: GBFVMulImpl> {
    /// Scratch of [`Self::gbfv_plaintext_prepare`] for a plaintext of the layout of
    /// `pt_infos`.
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than `ptxt_mod`
    /// serves or a degree that does not embed into the ciphertext degree.
    fn gbfv_plaintext_prepare_tmp_bytes<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos;

    /// Reduces the plaintext `pt` modulo the plaintext modulus `t` of `ptxt_mod` and prepares
    /// it into `res` as the multiplier of the ciphertexts under `t`, of the degree and
    /// `base2k` `ptxt_mod` serves and any precision. As in encryption, `pt` may be any
    /// representative at most `pt_k` bits wide, of a degree dividing the ciphertext degree,
    /// standing for its embedding `X -> X^(N/n)`. `res` records `t`.
    fn gbfv_plaintext_prepare<P>(
        &self,
        res: &mut GBFVPlaintextPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>;

    /// Scratch of [`Self::gbfv_mul_pt_into`] and [`Self::gbfv_mul_pt_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment) and the prepared plaintext of `pt_infos`.
    fn gbfv_mul_pt_tmp_bytes<R, A, P>(&self, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos;

    /// Computes `dst = a pt`.
    fn gbfv_mul_pt_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Computes `dst *= pt` in place.
    fn gbfv_mul_pt_assign<D>(
        &self,
        dst: &mut D,
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos;
}
