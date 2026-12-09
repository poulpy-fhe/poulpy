#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    api::{ModuleN, VecZnxAutomorphism},
    layouts::{
        Backend, GaloisElement, Module, Ring, ScratchArena, Standard, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    source::{PublicSeed, Source},
};

use crate::api::GLWESecretBytesOf;
use crate::layouts::operand_degree;
use crate::{
    GGLWECompressedEncryptSk, Noise, ScratchArenaTakeGLWESecret, ScratchArenaTakeGLWESecretPrepared,
    api::GLWESecretPreparedFactory,
    layouts::{
        GGLWECompressedSeedMut, GGLWECompressedToBackendMut, GGLWEInfos, GLWEInfos, GLWESecretToBackendRef, LWEInfos,
        SetGaloisElement,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWEAutomorphismKeyCompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_automorphism_key_compressed_encrypt_sk_reference<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + SetGaloisElement + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GLWEInfos;
}

impl<BE: Backend, Rg: Ring> GLWEAutomorphismKeyCompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + GaloisElement
        + VecZnxAutomorphism<BE, Rg>
        + GGLWECompressedEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>,
{
    fn glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        operand_degree(self.n(), &[infos.n()]);
        let lvl_0: usize = self.glwe_secret_prepared_bytes_of_from_infos(infos);
        let lvl_1: usize = self.glwe_secret_bytes_of_from_infos(infos);
        let lvl_2_encrypt: usize = self.gglwe_compressed_encrypt_sk_tmp_bytes(infos);

        lvl_0 + lvl_1 + lvl_2_encrypt
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_automorphism_key_compressed_encrypt_sk_reference<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + SetGaloisElement + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GLWEInfos,
    {
        let sk = sk.to_backend_ref();
        operand_degree(self.n(), &[res.n(), sk.n()]);
        assert!(res.rank_out() == res.rank_in(), "the key's input and output ranks differ");
        assert!(
            sk.rank() == res.rank_out(),
            "the secret's rank differs from the key's output rank"
        );
        crate::layouts::assert_secret_set(&sk.dist);
        noise.check_encryption(res.k().as_usize());
        assert!(
            scratch.available() >= self.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes_reference(res),
            "scratch.available() < GLWEAutomorphismKeyCompressedEncryptSk::glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes"
        );
        let tmp_bytes: usize = self.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes_reference(res);
        {
            let scratch = scratch.borrow();
            let (mut sk_out_prepared, scratch_1) = scratch.take_glwe_secret_prepared_scratch(res.n(), sk.rank());
            let (mut sk_out, scratch_2) = scratch_1.take_glwe_secret_scratch(res.n().as_usize().into(), sk.rank());
            sk_out.dist = sk.dist;
            {
                let sk_backend = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(sk.data());
                let mut sk_out_backend = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Rg>(sk_out.data_mut());
                for i in 0..sk.rank().into() {
                    self.vec_znx_automorphism(self.galois_element_inv::<Rg>(p), &mut sk_out_backend, i, &sk_backend, i);
                }
            }
            self.glwe_secret_prepare(&mut sk_out_prepared, &sk_out);

            let (mut enc_scratch, _scratch_3) = scratch_2.split_at(self.gglwe_compressed_encrypt_sk_tmp_bytes(res));
            let sk_data_ref = sk.data();
            self.gglwe_compressed_encrypt_sk(
                res,
                &sk_data_ref,
                &sk_out_prepared,
                noise,
                seed_xa,
                source_xe,
                &mut enc_scratch,
            );

            res.set_p(p);
        }
        scratch.wipe(tmp_bytes);
    }
}
