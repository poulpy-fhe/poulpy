use poulpy_core::{
    Noise,
    layouts::{GLWEInfos, GLWEMaskToBackendRef, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    layouts::{Backend, ScratchArena},
    source::{PublicSeed, Source},
};

use crate::layouts::{MHEGLWEEncToShareShareOwned, MHEGLWEShareToEncShareOwned};

/// Encryption to additive shares: every party keeps a random mask `M_i` as its
/// share and publishes the inner product of the ciphertext's mask with its
/// secret, minus `M_i`, plus its flood. The public shares are aggregated with
/// `mhe_glwe_enc_to_share_share_aggregate`, and one party adds them and the ciphertext's body to
/// its mask, so that the shares sum to the plaintext plus the input noise and
/// the floods.
///
/// A share is a torus value at the ciphertext's precision, and the shares add
/// up modulo 1. A mask is uniform over the torus at that precision, so it hides
/// the plaintext in the finalizing party's share perfectly, wrapping around as
/// any torus value does.
///
/// The public share is a rank-0 core `GLWE`. Its `flood`, drawn from
/// `source_smudge` at the share's precision, hides the party's secret and the
/// input noise once the shares are reconstructed; size it as the smudging
/// section of `docs/mhe-contracts.md` describes. Share generation reads the
/// ciphertext's mask alone, which must be canonical and the session's honest
/// ciphertext's, as for
/// [`MHEGLWEPrivateKeyswitchProtocol`](crate::api::MHEGLWEPrivateKeyswitchProtocol).
pub trait MHEGLWEEncToShareProtocol<BE: Backend> {
    /// `ct_infos` is the ciphertext layout.
    fn mhe_glwe_enc_to_share_share_gen_tmp_bytes<A>(&self, ct_infos: &A) -> usize
    where
        A: GLWEInfos;

    /// Draws this party's mask into `secret` from `source_xm` and writes into
    /// `public` the inner product of `mask` with `sk`, minus the mask, plus
    /// fresh noise drawn with `flood`. The flood is added only to `public`, so
    /// it survives the cancellation of the masks. `secret` and `public` have the
    /// precision of `mask`.
    #[allow(clippy::too_many_arguments)]
    fn mhe_glwe_enc_to_share_share_gen<P, C, S>(
        &self,
        public: &mut MHEGLWEEncToShareShareOwned<BE>,
        secret: &mut P,
        mask: &C,
        sk: &S,
        flood: Noise,
        source_xm: &mut Source,
        source_smudge: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendMut<BE> + GLWEInfos,
        C: GLWEMaskToBackendRef<BE> + GLWEInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;

    /// Adds share `a` into `res`, which starts as the first share. The shares
    /// must have the same layout.
    fn mhe_glwe_enc_to_share_share_aggregate(
        &self,
        res: &mut MHEGLWEEncToShareShareOwned<BE>,
        a: &MHEGLWEEncToShareShareOwned<BE>,
    );

    fn mhe_glwe_enc_to_share_share_finalize_tmp_bytes(&self) -> usize;

    /// Adds the body of `ct` and the aggregated public shares to `secret`, the
    /// finalizing party's share. The other parties keep their masks. Wipes the
    /// scratch used to normalize the private share before returning.
    fn mhe_glwe_enc_to_share_share_finalize<P, C>(
        &self,
        secret: &mut P,
        ct: &C,
        public: &MHEGLWEEncToShareShareOwned<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendMut<BE> + GLWEInfos,
        C: GLWEToBackendRef<BE> + GLWEInfos;
}

/// Additive shares to encryption: every party publishes the encryption of its
/// share under the common seed, and any party aggregates the shares and
/// finalizes the encryption of their sum under the ideal secret.
///
/// A share is a [`MHEGLWEPatCompressed`](crate::layouts::MHEGLWEPatCompressed), the
/// seeded encryption of the party's additive share, a torus value, at the
/// output's precision.
pub trait MHEGLWEShareToEncProtocol<BE: Backend> {
    /// `res_infos` is the output layout, `secret_infos` the share layout.
    fn mhe_glwe_share_to_enc_share_gen_tmp_bytes<A, B>(&self, res_infos: &A, secret_infos: &B) -> usize
    where
        A: GLWEInfos,
        B: GLWEInfos;

    /// Writes into `res` the encryption under `sk`, with its uniform components
    /// drawn from `seed`, of `secret` at the precision of `res`, which is at
    /// least the share's. `seed` must be fresh for every
    /// conversion: two encryptions under one secret and one seed reveal the
    /// difference of their plaintexts.
    ///
    /// The fixed encryption error is sampled at the destination precision `res.k()`.
    #[allow(clippy::too_many_arguments)]
    fn mhe_glwe_share_to_enc_share_gen<P, S>(
        &self,
        res: &mut MHEGLWEShareToEncShareOwned<BE>,
        secret: &P,
        sk: &S,
        seed: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE> + GLWEInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;

    /// Adds share `a` into `res`, which starts as the first share. The shares
    /// must have the same layout and seed.
    fn mhe_glwe_share_to_enc_share_aggregate(
        &self,
        res: &mut MHEGLWEShareToEncShareOwned<BE>,
        a: &MHEGLWEShareToEncShareOwned<BE>,
    );

    fn mhe_glwe_share_to_enc_share_finalize_tmp_bytes(&self) -> usize;

    /// Expands the aggregated shares into `res`, the canonical encryption of
    /// the sum of the parties' shares under the ideal secret.
    fn mhe_glwe_share_to_enc_share_finalize<R>(
        &self,
        res: &mut R,
        share: &MHEGLWEShareToEncShareOwned<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos;
}
