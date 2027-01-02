use crate::{
    bootstrapping::BlindRotationAlgo,
    layouts::{BDDKey, BDDKeyInfos},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{layouts::*, source::Source};
/// Backend-level factory for encrypting a [`BDDKey`] under a secret key.
///
/// Implemented for `Module<BE>` when the backend supports circuit-bootstrapping
/// and switching-key encryption.  Callers should prefer the convenience method
/// [`BDDKey::encrypt_sk`].
pub trait BDDKeyEncryptSk<BRA: BlindRotationAlgo, BE: Backend> {
    /// Returns the minimum scratch-space size in bytes required by
    /// [`bdd_key_encrypt_sk`][Self::bdd_key_encrypt_sk].
    fn bdd_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: BDDKeyInfos;

    /// Fills `res` with key material encrypted under `sk_lwe` / `sk_glwe`.
    ///
    /// `source_xa` supplies mask randomness and `source_xe` supplies error
    /// randomness.  The scratch arena must be at least
    /// [`bdd_key_encrypt_sk_tmp_bytes`][Self::bdd_key_encrypt_sk_tmp_bytes]
    /// bytes.
    ///
    /// When `res.ks_glwe` is `Some`, a fresh intermediate GLWE key is sampled
    /// from `source_xe` and used as the bridging secret for `ks_lwe`.
    ///
    /// # Panics
    ///
    /// Rejects inconsistent sub-key layouts, invalid mask precision, incompatible
    /// secrets and short scratch before drawing the bridge secret or writing a key.
    #[allow(clippy::too_many_arguments)]
    fn bdd_key_encrypt_sk<S0, S1>(
        &self,
        res: &mut BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
        S1: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos;
}
