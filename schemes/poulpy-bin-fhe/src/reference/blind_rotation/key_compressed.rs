#![allow(clippy::too_many_arguments)]

use poulpy_core::{
    Distribution, GGSWCompressedEncryptSk, GetDistribution, Noise,
    layouts::{GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef},
};
use poulpy_hal::{
    layouts::{Backend, Module, ScalarZnx, ScratchArena},
    source::{PublicSeed, Source},
};

use crate::blind_rotation::{BlindRotationAlgo, BlindRotationKeyCompressed, CGGI};

/// Independently callable canonical implementation of
/// [`BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk_tmp_bytes`](crate::api::BlindRotationKeyCompressedEncryptSk::blind_rotation_key_compressed_encrypt_sk_tmp_bytes), selected by
/// `impl_blind_rotation_key_compressed_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference<BE, A>(module: &Module<BE>, infos: &A) -> usize
where
    A: GGSWInfos,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWCompressedEncryptSk<BE>,
{
    module.ggsw_compressed_encrypt_sk_tmp_bytes(infos)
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
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWCompressedEncryptSk<BE>,
{
    assert!(
        res.keys.len() as u32 == sk_lwe.n(),
        "the key count differs from the LWE secret dimension"
    );
    assert!(sk_glwe.n() <= module.n() as u32, "operand degree exceeds the module degree");
    assert!(
        sk_glwe.rank() == res.keys[0].rank(),
        "the GLWE secret rank differs from the key rank"
    );

    match sk_lwe.dist() {
        Distribution::BinaryBlock(_) | Distribution::BinaryFixed(_) | Distribution::BinaryProb(_) | Distribution::ZERO => {}
        _ => {
            panic!("invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)")
        }
    }

    {
        let sk_lwe = sk_lwe.to_backend_ref();

        let mut source_xa: Source = Source::new(*seed_xa.as_bytes());

        let mut pt: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
        let sk_ref = sk_lwe.data();
        let mut sk_host = vec![0u8; BE::scalar_znx_bytes_of(sk_ref.n(), sk_ref.cols())];
        BE::copy_view_to_host(&BE::region_ref(&sk_ref.data, 0, sk_host.len()), &mut sk_host);
        let mut pt_host = vec![0u8; BE::scalar_znx_bytes_of(pt.n(), pt.cols())];

        for (i, ggsw) in res.keys.iter_mut().enumerate() {
            let word_bytes = core::mem::size_of::<i64>();
            pt_host[..word_bytes].copy_from_slice(&sk_host[i * word_bytes..(i + 1) * word_bytes]);
            BE::copy_from_host(&mut pt.data, &pt_host);
            let mut scratch_iter = scratch.borrow();
            module.ggsw_compressed_encrypt_sk(
                ggsw,
                &pt,
                sk_glwe,
                Noise::ENCRYPTION,
                source_xa.new_public_seed(),
                source_xe,
                &mut scratch_iter,
            );
        }
    }
    res.dist = *sk_lwe.dist();

    scratch.wipe(blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference(
        module,
        &res.keys[0],
    ));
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

impl<BE: Backend<ZnxWord = i64>> BlindRotationKeyCompressedEncryptSkReference<CGGI, BE> for Module<BE>
where
    Module<BE>: GGSWCompressedEncryptSk<BE>,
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
