#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    api::{ModuleN, VecZnxCopy, VecZnxDftApply},
    layouts::{Backend, Module, Ring, ScalarZnxToBackendRef, ScratchArena, Standard},
    oep::HalVecZnxImpl,
    source::{PublicSeed, Source},
};

use crate::layouts::operand_degree;
use crate::{
    ScratchArenaTakeGLWE,
    encryption::{GGSWEncryptSk, GLWEEncryptSkInternal, GLWEFill, ggsw::ggsw_encrypt_rows},
    layouts::{
        GGSWCompressedSeedMut, GGSWInfos, GLWEInfos, GLWEToBackendRef, LWEInfos, compressed::GGSWCompressedToBackendMut,
        prepared::GLWESecretPreparedToBackendRef,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GGSWCompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn ggsw_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn ggsw_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWCompressedToBackendMut<BE, Rg> + GGSWCompressedSeedMut + GGSWInfos,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

impl<BE: Backend + HalVecZnxImpl<Rg>, Rg: Ring> GGSWCompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + GLWEEncryptSkInternal<BE, Rg>
        + GGSWEncryptSk<BE, Rg>
        + GLWEFill<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxDftApply<BE, Rg>,
{
    fn ggsw_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        let n: usize = operand_degree(self.n(), &[infos.n()]);
        let full_ct = self.vec_znx_bytes_of(n, infos.rank().as_usize() + 1, infos.size());
        self.ggsw_encrypt_sk_tmp_bytes(infos)
            .checked_add(BE::scratch_aligned(full_ct))
            .expect("compressed GGSW encryption scratch overflow")
    }

    fn ggsw_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWCompressedToBackendMut<BE, Rg> + GGSWCompressedSeedMut + GGSWInfos,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref());
        {
            let base2k: usize = res.base2k().into();
            let rank: usize = res.rank().into();
            let cols: usize = rank + 1;

            let sk_ref = sk.to_backend_ref();
            let pt_backend = pt.to_backend_ref();

            assert!(
                res.rank() == sk_ref.rank(),
                "the ciphertext rank differs from the secret's rank"
            );
            operand_degree(self.n(), &[pt_backend.n().into(), res.n(), sk_ref.n()]);
            crate::layouts::assert_secret_set(&sk_ref.dist);
            assert!(
                scratch.available() >= self.ggsw_compressed_encrypt_sk_tmp_bytes_reference(res),
                "scratch.available() < GGSWCompressedEncryptSk::ggsw_compressed_encrypt_sk_tmp_bytes"
            );

            let layout = res.ggsw_layout();
            let mut source = self.public_mask_source(seed_xa);
            let mut dst = res.to_backend_mut();
            ggsw_encrypt_rows(self, &layout, &pt_backend, scratch, |row, col, message, work| {
                let seed = source.new_public_seed();
                dst.seed_mut()[row * cols + col] = seed;
                let (mut full_ct, mut rest) = work.borrow().take_glwe_scratch(&layout);
                self.glwe_fill_mask_from_seed(&mut full_ct, seed);
                self.glwe_encrypt_sk_internal(
                    base2k,
                    full_ct.k().as_usize(),
                    &mut full_ct.data,
                    message,
                    sk,
                    source_xe,
                    &mut rest,
                );
                self.vec_znx_copy(1, &mut dst.at_view_mut(row, col).data, 0, &full_ct.to_backend_ref().data, 0);
            });
            let seeds = dst.into_inner().seed;
            res.seed_mut().copy_from_slice(&seeds);
            scratch.wipe(self.ggsw_compressed_encrypt_sk_tmp_bytes_reference(res));
        }
        res.set_noise(metadata);
    }
}
