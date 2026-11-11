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
/// Encrypts the integer polynomial `pt` modulo the plaintext modulus `t` of `ptxt_mod`,
/// prepared for the layout of `ct` and plaintexts at most
/// [`pt_k`](crate::layouts::GBFVPlaintextModulusPreparedInfos::pt_k) wide. The core
/// secret-key encryption encrypts the message `pt / t` on the torus: `pt` times the
/// precomputed inverse `tau = frac(numerator / characteristic)` of `t`, rounded once to the
/// ciphertext precision `k`, as `ScaleAndRound` does with the ciphertext modulus `2^k`, up
/// to an error below `2^-(k + 10)`. As `(pt + t q) / t = pt / t + q`, `pt` needs no reduction modulo `t`: every
/// representative encrypts the same message. A plaintext of a smaller degree stands for its
/// embedding `X -> X^(N/n)`. The arena is left zeroed, as it holds the scaled message.
///
/// # Metadata
///
/// The destination ciphertext supplies the layout `(n, base2k, k, rank)`, and records `t`,
/// which decryption reads back.
///
/// # Errors
///
/// Before changing the ciphertext or drawing randomness, when the ciphertext and secret
/// degrees differ or exceed the module degree, their ranks differ, `ptxt_mod` is not prepared
/// or prepared for another ciphertext layout, `pt` is wider than `ptxt_mod` serves, has another `base2k`
/// than the ciphertext or a degree that does not divide the ciphertext degree or lies below
/// the backend's minimum degree, or `scratch` is below [`Self::gbfv_encrypt_sk_tmp_bytes`].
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
/// Writes into `pt` the integer polynomial `x = round(t y)`, `y` the phase
/// `c_0 + c_1 s + ...` in its centered digits at the ciphertext precision and `t` the plaintext
/// modulus of `ptxt_mod`, which the ciphertext must record, all on the backend. While the
/// noise budget is positive, `x` is congruent to the encrypted message modulo `t`, and it is
/// the representative
/// [`GBFVPlaintextModulus::flatten`](crate::layouts::GBFVPlaintextModulus::flatten) returns
/// except at coefficients where the noise moves `flatten(m) / t` across `+-1/2`. Its
/// coefficients are at most `|t|_1 (1/2 + 2^-base2k) + 1/2` in absolute value, `base2k` the
/// ciphertext's. The arena is left zeroed, as it holds the phase.
///
/// `pt` has the ciphertext's degree and at least the width
/// [`GBFVPlaintextModulus::plaintext_min_k`](crate::layouts::GBFVPlaintextModulus::plaintext_min_k).
///
/// # Errors
///
/// Before changing the plaintext, when the ciphertext and secret degrees differ or exceed
/// the module degree, their ranks differ, `ptxt_mod` is not prepared or prepared for another
/// ciphertext layout, the ciphertext records no plaintext modulus or another one than `ptxt_mod`, `pt`
/// has another degree or is too narrow, or `scratch` is below
/// [`Self::gbfv_decrypt_tmp_bytes`].
pub trait GBFVDecryptOps<BE: GBFVEncryptionImpl> {
    /// Scratch of [`Self::gbfv_decrypt`] for a ciphertext of the layout of `ct_infos`.
    fn gbfv_decrypt_tmp_bytes<C>(&self, ct_infos: &C, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos;

    fn gbfv_decrypt<P, C, S>(
        &self,
        pt: &mut P,
        ct: &C,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}
