//! Public GBFV encryption and decryption operations.

use anyhow::Result;
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWEPlaintextAlloc, GLWESecretPreparedToBackendRef, LWEInfos, ModuleCoreAlloc},
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, ScratchArena},
    source::Source,
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
    GBFVPlaintextModulusPreparedInfos, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SPARSE_T_MAX_TERMS,
};

/// Secret-key encryption of a GBFV plaintext.
///
/// Encrypts the integer polynomial `pt` modulo the plaintext modulus `t` of `ptxt_mod`,
/// prepared for the layout of `ct` and plaintexts at most
/// [`pt_k`](crate::layouts::GBFVPlaintextModulusPreparedInfos::pt_k) wide. The core
/// secret-key encryption encrypts the message `pt / t` on the torus: `pt` times the
/// precomputed inverse `tau = frac(numerator / characteristic)` of `t`, rounded once to the
/// ciphertext precision `k`, the scaling and rounding of the message to the ciphertext modulus
/// `2^k`, up to an error below `2^-(k + 10)`. As `(pt + t q) / t = pt / t + q`, `pt` needs no
/// reduction modulo `t`: every representative encrypts the same message. A plaintext of a smaller degree stands for its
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
/// degrees differ, exceed the module degree or lie below the backend's minimum degree, their
/// ranks differ, the secret is not set (of
/// distribution `Distribution::NONE`), `ptxt_mod` is not prepared
/// or prepared for another ciphertext layout, `pt` is wider than `ptxt_mod` serves, has another `base2k`
/// than the ciphertext or a degree that does not divide the ciphertext degree, or `scratch` is
/// below [`Self::gbfv_encrypt_sk_tmp_bytes`].
pub trait GBFVEncryptOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_encrypt_sk`] for a ciphertext of the layout of `ct_infos`, a
    /// plaintext of the layout of `pt_infos` and a plaintext modulus prepared at the layout of
    /// `ptxt_mod_infos` (a prepared plaintext modulus or its layout).
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than
    /// `ptxt_mod_infos` or a degree that does not embed into the ciphertext degree.
    fn gbfv_encrypt_sk_tmp_bytes<C, P, M>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Encrypts `pt` under `sk` into `ct` modulo the plaintext modulus of `ptxt_mod`, which `ct`
    /// records: the core secret-key encryption of the scaled message, drawing its noise from
    /// `source_xe` and its mask from `source_xa` as core's `glwe_encrypt_sk` does.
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
        C: GBFVCiphertextToBackendMut<BE>,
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
/// Before changing the plaintext, when the ciphertext and secret degrees differ, exceed the
/// module degree or lie below the backend's minimum degree, their ranks differ, `ptxt_mod` is not prepared or prepared for another
/// ciphertext layout, the ciphertext records no plaintext modulus or another one than `ptxt_mod`, `pt`
/// has another degree or is too narrow, or `scratch` is below
/// [`Self::gbfv_decrypt_tmp_bytes`].
pub trait GBFVDecryptOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_decrypt`] for a ciphertext of the layout of `ct_infos` and a
    /// plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext modulus
    /// or its layout).
    fn gbfv_decrypt_tmp_bytes<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Decrypts `ct` under `sk` into `pt`, the integer polynomial `round(t y)` of the phase `y`,
    /// with the plaintext modulus `t` of `ptxt_mod`, which `ct` records.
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
        C: GBFVCiphertextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}

/// Allocates, sizes and prepares [`GBFVPlaintextModulusPrepared`] on a module.
///
/// The preparation is setup: it computes the inverse of `t` on the torus with big integers on
/// the host, uploads it and `t`, one transfer each, into the arena, and prepares both into a
/// context allocated once. It goes through the extension point
/// [`GBFVEncryptionImpl`](crate::oep::GBFVEncryptionImpl).
pub trait GBFVPlaintextModulusPreparedFactory<BE: Backend<ZnxWord = i64>>
where
    Self: Sized
        + CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + GLWEPlaintextBytesOf<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc,
{
    /// The context of the layout of `infos`, without a plaintext modulus: encryption and
    /// decryption refuse it until [`Self::gbfv_plaintext_modulus_prepare_host`] fills it.
    fn gbfv_plaintext_modulus_prepared_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextModulusPrepared<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextModulusPrepared::alloc_from_infos(self, infos)
    }

    /// Bytes of the context [`Self::gbfv_plaintext_modulus_prepared_alloc_from_infos`] allocates
    /// for the layout of `infos`: the prepared inverse of `t` and `t`, and the terms of a sparse
    /// `t`.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    fn gbfv_plaintext_modulus_prepared_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        const OVERFLOW: &str = "gbfv plaintext modulus: byte size overflows usize";
        let n: usize = infos.n().as_usize();
        let terms: usize = self
            .glwe_plaintext_bytes_of_from_infos(&infos.t_term_layout())
            .checked_mul(SPARSE_T_MAX_TERMS)
            .expect(OVERFLOW);
        [
            self.cnv_pvec_left_bytes_of(n, 1, infos.tau_layout().size(), PrepareHint::Reuse),
            self.cnv_pvec_right_bytes_of(n, 1, infos.t_layout().size(), PrepareHint::Reuse),
            terms,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .expect(OVERFLOW)
    }

    /// Scratch of [`Self::gbfv_plaintext_modulus_prepare_host`] into a context of the layout
    /// of `infos`.
    fn gbfv_plaintext_modulus_prepare_host_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos;

    /// Prepares `ptxt_mod` into `res`, overwriting the plaintext modulus, the inverse of `t`
    /// and `t` it holds.
    ///
    /// # Errors
    ///
    /// Before changing `res`, when the [`t_k`](GBFVPlaintextModulusPreparedInfos::t_k) of its
    /// layout is not a multiple of its `base2k`, `t` does not live in the ring of that layout or
    /// is wider than its `t_k`, or `scratch` is below
    /// [`Self::gbfv_plaintext_modulus_prepare_host_tmp_bytes`].
    fn gbfv_plaintext_modulus_prepare_host(
        &self,
        res: &mut GBFVPlaintextModulusPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}
