//! Host diagnostics of GBFV ciphertexts.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEDecrypt, ScratchArenaTakeGLWEPlaintext,
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendRef},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendRef,
    coeffs::download_coeffs,
    validation::{check_noise_budget_operands, check_scratch},
};

/// Noise budget of a GBFV ciphertext, a host diagnostic.
///
/// The phase is decrypted on the backend and downloaded once; the budget is computed on the
/// host by [`GBFVPlaintextModulus::noise_budget`](crate::layouts::GBFVPlaintextModulus::noise_budget).
pub trait GBFVNoiseHostOps<BE: Backend<ZnxWord = i64>>: ModuleN + GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE> {
    /// Standard-arena bytes of [`Self::gbfv_noise_budget_host`] for a ciphertext of the layout
    /// of `ct_infos`: a torus plaintext beside the core decryption.
    fn gbfv_noise_budget_host_tmp_bytes<A: GLWEInfos>(&self, ct_infos: &A) -> usize {
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(ct_infos))
            .checked_add(self.glwe_decrypt_tmp_bytes(ct_infos))
            .expect("gbfv noise budget: scratch size overflows usize")
    }

    /// Remaining noise budget of `ct` under `sk`, in bits: Magma's `NoiseBudget`, with the
    /// ciphertext modulus `q = 2^k` and the plaintext modulus `t` the ciphertext records,
    /// `log2(q / max(|2 e|_inf, |t|_inf))` for `e` the coefficients of `t` times the phase
    /// reduced centered modulo `q`, which is `t` times the noise. Decryption recovers the
    /// message while it is positive; a fresh encryption has about `log2(q / |t|_1)` less a few
    /// bits of noise. The arena is wiped.
    ///
    /// # Errors
    ///
    /// Before decrypting, when the ciphertext and secret degrees differ, exceed the module degree
    /// or lie below the backend's minimum degree, their ranks differ, the ciphertext records no plaintext modulus or one outside
    /// its ring, or `scratch` is below [`Self::gbfv_noise_budget_host_tmp_bytes`].
    fn gbfv_noise_budget_host<C, S>(&self, ct: &C, sk: &S, scratch: &mut ScratchArena<'_, BE>) -> Result<f64>
    where
        C: GBFVCiphertextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        let ptxt_mod = check_noise_budget_operands::<BE, _, _>(self.n(), ct, sk)?;
        let tmp_bytes: usize = self.gbfv_noise_budget_host_tmp_bytes(ct);
        check_scratch("gbfv noise budget", tmp_bytes, scratch.available())?;
        let (y, width): (Vec<IBig>, usize) = {
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(ct);
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest);
            download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&phase))
        };
        scratch.wipe(tmp_bytes);
        ptxt_mod.noise_budget(&y, width, ct.k().as_usize())
    }
}
