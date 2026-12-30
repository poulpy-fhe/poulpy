use crate::{bootstrapping::BlindRotationAlgo, layouts::BlindRotationKeyCompressed};
use poulpy_core::{
    GetDistribution,
    layouts::{GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef},
};
use poulpy_hal::{
    layouts::{Backend, ScratchArena},
    source::{PublicSeed, Source},
};

/// Encrypts coefficient-domain key bodies with deterministic per-element mask seeds.
pub trait BlindRotationKeyCompressedEncryptSk<BRA: BlindRotationAlgo, BE: Backend> {
    /// Returns the minimum scratch-space size in bytes required by
    /// [`blind_rotation_key_compressed_encrypt_sk`][Self::blind_rotation_key_compressed_encrypt_sk].
    fn blind_rotation_key_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    /// Encrypts each bit of `sk_lwe` as a compressed GGSW ciphertext under
    /// `sk_glwe`, storing the result in `res`.
    ///
    /// The LWE secret distribution must be `BinaryBlock`, `BinaryFixed`, `BinaryProb`
    /// or `ZERO` (debugging only).
    /// ChaCha8 expands the public root `seed_xa` into per-element seeds and
    /// their masks on every module. `source_xe` supplies the error seeds.
    ///
    /// # Panics
    ///
    /// Before declaring a coefficient, writing scratch, changing `res` or drawing from
    /// the sources, rejects an empty or mismatched key, a secret of the wrong shape or
    /// distribution, invalid mask precision, an unset GLWE secret or a short arena.
    #[allow(clippy::too_many_arguments)]
    fn blind_rotation_key_compressed_encrypt_sk<S0, S1>(
        &self,
        res: &mut BlindRotationKeyCompressed<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}
