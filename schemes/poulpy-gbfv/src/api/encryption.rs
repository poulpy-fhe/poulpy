//! Public GBFV encryption and decryption operations.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::{layouts::ScratchArena, source::Source};

use crate::{
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVEncryptionImpl,
};

/// Secret-key encryption of a GBFV plaintext.
///
/// Encrypts the integer polynomial `pt`, which must be flattened modulo the plaintext
/// modulus `t`, under `ptxt_mod`, prepared for the layout of `ct`. The message `pt / t` is
/// added to a zero encryption on the torus: `pt` times the precomputed inverse
/// `tau = frac(numerator / characteristic)` of `t`, rounded to the ciphertext precision `k`,
/// as `ScaleAndRound` does with the ciphertext modulus `2^k`, up to an error below
/// `2^-(k + 10)`. A plaintext of a smaller degree stands for its embedding `X -> X^(N/n)`.
///
/// # Metadata
///
/// The destination ciphertext supplies the layout `(n, base2k, k, rank)`, and records `t`,
/// which decryption reads back.
///
/// # Errors
///
/// Before changing the ciphertext or drawing randomness, when the ciphertext and secret
/// degrees differ or exceed the module degree, their ranks differ, `ptxt_mod` is prepared
/// for another ciphertext layout, `pt` has another `base2k` than the ciphertext or a degree
/// that does not divide the ciphertext degree or lies below the backend's minimum degree,
/// `pt` is not flattened modulo `t`, or `scratch` is below [`Self::gbfv_encrypt_sk_tmp_bytes`].
pub trait GBFVEncryptOps<BE: GBFVEncryptionImpl> {
    /// Scratch of [`Self::gbfv_encrypt_sk`] for a ciphertext of the layout of `ct_infos` and a
    /// plaintext of the layout of `pt_infos`.
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than `ptxt_mod`
    /// serves or a degree that does not embed into the ciphertext degree.
    fn gbfv_encrypt_sk_tmp_bytes<C, P>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn gbfv_encrypt_sk<C, P, S>(
        &self,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        C: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}

/// Secret-key decryption of a GBFV ciphertext.
///
/// Recovers the message modulo the plaintext modulus `t` the ciphertext records, always
/// flattened: the phase `c_0 + c_1 s + ...` is read as an integer polynomial `y` at the
/// ciphertext's width `B`, scaled by `t` and rounded, `x = round(t y / 2^B)`, and `pt`
/// receives the representative of `x` modulo `t` that
/// [`GBFVPlaintextModulus::flatten`](crate::layouts::GBFVPlaintextModulus::flatten) returns.
/// It is the encrypted plaintext while the noise budget is positive. The scaling by `t` and
/// the rounding run on the backend; only the flattening runs on the host, on big integers.
///
/// `pt` has the ciphertext's degree and at least the width
/// [`GBFVPlaintextModulus::plaintext_min_k`](crate::layouts::GBFVPlaintextModulus::plaintext_min_k).
///
/// # Errors
///
/// Before changing the plaintext, when the ciphertext and secret degrees differ or exceed
/// the module degree, their ranks differ, the ciphertext records no plaintext modulus, `pt`
/// has another degree or is too narrow, or `scratch` is below
/// [`Self::gbfv_decrypt_tmp_bytes`].
pub trait GBFVDecryptOps<BE: GBFVEncryptionImpl> {
    /// Scratch of [`Self::gbfv_decrypt`] for a ciphertext of the layout of `ct_infos` and a
    /// plaintext of the layout of `pt_infos`.
    fn gbfv_decrypt_tmp_bytes<C, P>(&self, ct_infos: &C, pt_infos: &P) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos;

    fn gbfv_decrypt<P, C, S>(&self, pt: &mut P, ct: &C, sk: &S, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}
