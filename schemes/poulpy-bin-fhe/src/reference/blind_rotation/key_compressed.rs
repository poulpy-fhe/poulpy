#![allow(clippy::too_many_arguments)]

use crate::{
    bootstrapping::{BlindRotationAlgo, CGGI},
    layouts::{BlindRotationKeyCompressed, assert_blind_rotation_key_encrypt_sk},
    oep::BlindRotationDeclare,
};
use poulpy_core::{
    GGSWCompressedEncryptSk, GetDistribution,
    layouts::{GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef},
};
use poulpy_hal::{
    api::VecZnxSwitchRing,
    layouts::{Backend, Module, ScratchArena},
    source::{PublicSeed, Source},
};

use super::key::project_secret;

/// Independently callable canonical implementation of
/// [`BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk_tmp_bytes`](crate::api::BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk_tmp_bytes), selected by
/// `impl_blind_rotation_key_compressed_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference<BE, A>(module: &Module<BE>, infos: &A) -> usize
where
    A: GGSWInfos,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWCompressedEncryptSk<BE>,
{
    BE::scratch_aligned(BE::scalar_znx_bytes_of(module.n(), 1)) + module.ggsw_compressed_encrypt_sk_tmp_bytes(infos)
}

/// Independently callable canonical implementation of
/// [`BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk`](crate::api::BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk), selected by
/// `impl_blind_rotation_key_compressed_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_compressed_encrypt_sk_reference<BE, S0, S1>(
    module: &Module<BE>,
    res: &mut BlindRotationKeyCompressed<BE::OwnedBuf, CGGI, BE::ZnxWord>,
    sk_lwe: &S0,
    sk_glwe: &S1,
    seed_xa: PublicSeed,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
    S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    BE: Backend<ZnxWord = i64> + BlindRotationDeclare,
    Module<BE>: GGSWCompressedEncryptSk<BE> + VecZnxSwitchRing<BE>,
{
    assert_blind_rotation_key_encrypt_sk(module.n(), &res.keys, sk_lwe, &sk_glwe.to_backend_ref());
    let bytes = blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference(module, &res.keys[0]);
    assert!(
        scratch.available() >= bytes,
        "blind_rotation_key_compressed_encrypt_sk: insufficient scratch"
    );
    let mut source_xa = module.public_mask_source(seed_xa);
    let secret = sk_lwe.to_backend_ref();
    project_secret(
        module,
        secret.data(),
        |i, pt, rest| {
            module.ggsw_compressed_encrypt_sk(&mut res.keys[i], pt, sk_glwe, source_xa.new_public_seed(), source_xe, rest);
        },
        scratch.borrow().split_at(bytes).0,
    );
    res.dist = *sk_lwe.dist();
}

/// Reference bodies of the
/// [`BlindRotationKeyCompressedEncryptSkImpl`](crate::oep::BlindRotationKeyCompressedEncryptSkImpl) methods for
/// [`CGGI`], which
/// [`impl_blind_rotation_key_compressed_encrypt_sk_reference_full!`](crate::impl_blind_rotation_key_compressed_encrypt_sk_reference_full)
/// forwards to.
pub trait BlindRotationKeyCompressedEncryptSkReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn blind_rotation_key_compressed_encrypt_sk_reference<S0, S1>(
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

impl<BE: Backend<ZnxWord = i64> + BlindRotationDeclare> BlindRotationKeyCompressedEncryptSkReference<CGGI, BE> for Module<BE>
where
    Module<BE>: GGSWCompressedEncryptSk<BE> + VecZnxSwitchRing<BE>,
{
    fn blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference(self, infos)
    }

    fn blind_rotation_key_compressed_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BlindRotationKeyCompressed<BE::OwnedBuf, CGGI, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        blind_rotation_key_compressed_encrypt_sk_reference(self, res, sk_lwe, sk_glwe, seed_xa, source_xe, scratch)
    }
}
