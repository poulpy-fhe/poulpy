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
/// Encrypts the integer polynomial `pt`, as the batch encoder writes it, under the plaintext
/// modulus `ptxt_mod`: the message is `pt` modulo `t`. The plaintext is scaled by
/// `1/t = numerator / characteristic` into the torus at the ciphertext's precision `k`,
/// `round(2^k pt numerator / characteristic) / 2^k`, as `ScaleAndRound` does with the
/// ciphertext modulus `2^k`, and that torus polynomial is encrypted under `sk`.
///
/// # Metadata
///
/// The destination ciphertext supplies the layout `(n, base2k, k, rank)`, and records
/// `ptxt_mod`, which decryption reads back.
///
/// # Errors
///
/// Before changing the ciphertext or drawing randomness, when the ciphertext and secret
/// degrees differ or exceed the module degree, their ranks differ, `t` does not live in the
/// ciphertext ring, the plaintext degree does not divide the ciphertext degree, or `scratch`
/// is below [`Self::gbfv_encrypt_sk_tmp_bytes`]. A plaintext of a smaller degree stands for
/// its embedding `X -> X^(N/n)`.
pub trait GBFVEncryptOps<BE: GBFVEncryptionImpl> {
    /// Scratch of [`Self::gbfv_encrypt_sk`] for a ciphertext of the layout of `ct_infos`.
    fn gbfv_encrypt_sk_tmp_bytes<A>(&self, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        A: GLWEInfos;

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
/// Recovers the message modulo the plaintext modulus `t` the ciphertext records: the phase
/// `c_0 + c_1 s + ...` is read as an integer polynomial `y` at the ciphertext's width `B`,
/// scaled by `t` and rounded, `x = round(t y / 2^B)`, as `ScaleAndRound` does, and flattened:
/// `pt` receives the unique representative of `x` modulo `t` that
/// [`GBFVPlaintextModulus::flatten`](crate::layouts::GBFVPlaintextModulus::flatten) returns.
/// It is congruent to the encrypted plaintext modulo `t` while the noise stays below the
/// rounding bound.
///
/// `ptxt_mod` must be the plaintext modulus the ciphertext records, prepared for the
/// backend; `pt` has the ciphertext's degree and at least the width
/// [`GBFVPlaintextModulus::plaintext_min_k`](crate::layouts::GBFVPlaintextModulus::plaintext_min_k).
///
/// # Errors
///
/// Before changing the plaintext, when the ciphertext and secret degrees differ or exceed
/// the module degree, their ranks differ, the ciphertext records no plaintext modulus or
/// another one than `ptxt_mod`, `pt` has another degree or is too narrow, or `scratch` is
/// below [`Self::gbfv_decrypt_tmp_bytes`].
pub trait GBFVDecryptOps<BE: GBFVEncryptionImpl> {
    /// Scratch of [`Self::gbfv_decrypt`] for a ciphertext of the layout of `ct_infos`.
    fn gbfv_decrypt_tmp_bytes<A>(&self, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        A: GLWEInfos;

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
