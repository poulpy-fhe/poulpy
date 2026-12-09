#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    api::{VecZnxCopy, VecZnxNormalize},
    layouts::{Backend, Module, Ring, ScratchArena, Standard},
    source::{PublicSeed, Source},
};

use crate::layouts::operand_degree;
use crate::{
    Noise, ScratchArenaTakeGLWE,
    encryption::{GLWEEncryptSk, GLWEEncryptSkInternal, GLWEFill},
    layouts::{
        GLWECompressedSeedMut, GLWEInfos, GLWEToBackendRef, LWEInfos, compressed::GLWECompressedToBackendMut,
        prepared::GLWESecretPreparedToBackendRef,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWECompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    fn glwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    fn glwe_compressed_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GLWECompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: GLWEEncryptSkInternal<BE, Rg> + GLWEEncryptSk<BE, Rg> + GLWEFill<BE, Rg> + VecZnxCopy<BE, Rg> + VecZnxNormalize<BE, Rg>,
{
    fn glwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        let n: usize = operand_degree(self.n(), &[infos.n()]);
        let full_ct = self.vec_znx_bytes_of(n, infos.rank().as_usize() + 1, infos.size());
        full_ct + self.glwe_encrypt_sk_tmp_bytes(infos)
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        {
            {
                let mut res_backend = res.to_backend_mut();
                let sk_ref = sk.to_backend_ref();
                assert!(
                    res_backend.rank() == sk_ref.rank(),
                    "the ciphertext rank differs from the secret's rank"
                );
                operand_degree(self.n(), &[res_backend.n(), sk_ref.n(), pt.to_backend_ref().n()]);
                crate::layouts::assert_secret_set(&sk_ref.dist);
                noise.check_encryption(res_backend.k().as_usize());
                assert!(
                    scratch.available() >= self.glwe_compressed_encrypt_sk_tmp_bytes_reference(&res_backend),
                    "scratch.available() < GLWECompressedEncryptSk::glwe_compressed_encrypt_sk_tmp_bytes"
                );

                let (mut full_ct, mut scratch_1) = scratch.borrow().take_glwe_scratch(&res_backend);
                self.glwe_fill_mask_from_seed(&mut full_ct, seed_xa);
                self.glwe_encrypt_sk_internal(
                    res_backend.base2k().into(),
                    full_ct.k().as_usize(),
                    &mut full_ct.data,
                    Some((pt.to_backend_ref(), 0)),
                    sk,
                    noise,
                    source_xe,
                    &mut scratch_1,
                );
                let full_ct_ref = full_ct.to_backend_ref();
                self.vec_znx_copy(&mut res_backend.data, 0, &full_ct_ref.data, 0);
            }
            scratch.wipe(self.glwe_compressed_encrypt_sk_tmp_bytes_reference(&res.to_backend_mut()));
        }
        *res.seed_mut() = seed_xa;
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref(), noise);
        res.set_noise(metadata);
    }

    fn glwe_compressed_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        {
            let mut res_backend = res.to_backend_mut();
            let sk_ref = sk.to_backend_ref();
            assert!(
                res_backend.rank() == sk_ref.rank(),
                "the ciphertext rank differs from the secret's rank"
            );
            operand_degree(self.n(), &[res_backend.n(), sk_ref.n()]);
            crate::layouts::assert_secret_set(&sk_ref.dist);
            noise.check_encryption(res_backend.k().as_usize());
            assert!(
                scratch.available() >= self.glwe_compressed_encrypt_sk_tmp_bytes_reference(&res_backend),
                "scratch.available() < GLWECompressedEncryptSk::glwe_compressed_encrypt_sk_tmp_bytes"
            );

            let tmp_bytes: usize = self.glwe_compressed_encrypt_sk_tmp_bytes_reference(&res_backend);
            {
                let (base2k, size): (usize, usize) = (res_backend.base2k().into(), res_backend.size());
                let (mut full_ct, mut scratch_1) = scratch.borrow().take_glwe_scratch(&res_backend);
                self.glwe_fill_mask_from_seed(&mut full_ct, seed_xa);
                self.glwe_encrypt_sk_internal(
                    base2k,
                    res_backend.k().as_usize(),
                    &mut full_ct.data,
                    None,
                    sk,
                    noise,
                    source_xe,
                    &mut scratch_1,
                );
                // Without a plaintext the internal leaves the body unnormalized.
                let full_ct_ref = full_ct.to_backend_ref();
                self.vec_znx_normalize(
                    &mut res_backend.data,
                    base2k,
                    size * base2k,
                    0,
                    0,
                    &full_ct_ref.data,
                    base2k,
                    0,
                    &mut scratch_1,
                );
            }
            scratch.wipe(tmp_bytes);
        }
        *res.seed_mut() = seed_xa;
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref(), noise);
        res.set_noise(metadata);
    }
}
