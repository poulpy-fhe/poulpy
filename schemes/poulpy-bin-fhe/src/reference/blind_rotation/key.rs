#![allow(clippy::too_many_arguments)]
use std::mem::size_of;

use poulpy_hal::{
    layouts::{Backend, Module, ScalarZnx, ScratchArena},
    source::Source,
};

use poulpy_core::{
    Distribution, GGSWEncryptSk, GetDistribution, Noise,
    layouts::{GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef},
};

use crate::blind_rotation::{BlindRotationAlgo, BlindRotationKey, CGGI};

/// Independently callable canonical implementation of
/// [`BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk_tmp_bytes`](crate::api::BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk_tmp_bytes), selected by
/// `impl_blind_rotation_key_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<BE, A: GGSWInfos>(module: &Module<BE>, infos: &A) -> usize
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWEncryptSk<BE>,
{
    module.ggsw_encrypt_sk_tmp_bytes(infos)
}

/// Independently callable canonical implementation of
/// [`BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk`](crate::api::BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk), selected by
/// `impl_blind_rotation_key_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_encrypt_sk_reference<BE, S0, S1>(
    module: &Module<BE>,
    res: &mut BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
    sk_lwe: &S0,
    sk_glwe: &S1,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
    S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWEncryptSk<BE>,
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

        let mut pt: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
        let sk_ref = sk_lwe.data();
        let mut sk_host = vec![0u8; BE::scalar_znx_bytes_of(sk_ref.n(), sk_ref.cols())];
        BE::copy_view_to_host(&BE::region_ref(&sk_ref.data, 0, sk_host.len()), &mut sk_host);
        let mut pt_host = vec![0u8; BE::scalar_znx_bytes_of(pt.n(), pt.cols())];

        for (i, ggsw) in res.keys.iter_mut().enumerate() {
            pt_host[..size_of::<i64>()].copy_from_slice(&sk_host[i * size_of::<i64>()..(i + 1) * size_of::<i64>()]);
            BE::copy_from_host(&mut pt.data, &pt_host);
            let mut scratch_iter = scratch.borrow();
            module.ggsw_encrypt_sk(ggsw, &pt, sk_glwe, Noise::ENCRYPTION, source_xe, source_xa, &mut scratch_iter);
        }
    }
    res.dist = *sk_lwe.dist();

    scratch.wipe(blind_rotation_key_encrypt_sk_tmp_bytes_reference(module, &res.keys[0]));
}

/// Reference bodies of the [`BlindRotationKeyEncryptSkImpl`](crate::oep::BlindRotationKeyEncryptSkImpl) methods for
/// [`CGGI`], which [`impl_blind_rotation_key_encrypt_sk_reference_full!`](crate::impl_blind_rotation_key_encrypt_sk_reference_full)
/// forwards to.
pub trait BlindRotationKeyEncryptSkReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize;

    fn blind_rotation_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BlindRotationKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}

impl<BE: Backend<ZnxWord = i64>> BlindRotationKeyEncryptSkReference<CGGI, BE> for Module<BE>
where
    Module<BE>: GGSWEncryptSk<BE>,
{
    fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize {
        blind_rotation_key_encrypt_sk_tmp_bytes_reference(self, infos)
    }

    fn blind_rotation_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        blind_rotation_key_encrypt_sk_reference(self, res, sk_lwe, sk_glwe, source_xe, source_xa, scratch)
    }
}
