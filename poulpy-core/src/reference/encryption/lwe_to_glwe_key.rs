use poulpy_hal::{
    api::{ModuleN, VecZnxAutomorphism, VecZnxCopy, VecZnxZero},
    layouts::{
        Backend, Module, ScratchArena, Standard, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_mut_from_mut,
    },
    source::Source,
};

use crate::api::GLWESecretBytesOf;
use crate::layouts::operand_degree;
use crate::{
    GGLWEEncryptSk, Noise, ScratchArenaTakeGLWESecret,
    api::GLWESecretPreparedFactory,
    layouts::{GGLWEInfos, GGLWEToBackendMut, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef, Rank},
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait LWEToGLWEKeyEncryptSkReference<BE: Backend> {
    fn lwe_to_glwe_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn lwe_to_glwe_key_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe: &S1,
        sk_glwe: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S1: LWESecretToBackendRef<BE>,
        S2: GLWESecretPreparedToBackendRef<BE>,
        R: GGLWEToBackendMut<BE> + GGLWEInfos;
}

impl<BE: Backend> LWEToGLWEKeyEncryptSkReference<BE> for Module<BE>
where
    Self: ModuleN + GGLWEEncryptSk<BE> + GLWESecretPreparedFactory<BE> + VecZnxAutomorphism<BE> + VecZnxCopy<BE> + VecZnxZero<BE>,
{
    fn lwe_to_glwe_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        debug_assert_eq!(
            infos.rank_in(),
            Rank(1),
            "rank_in != 1 is not supported for LWEToGLWEKeyPrepared"
        );
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = self.glwe_secret_bytes_of(n.into(), Rank(1));
        let lvl_1: usize = self.glwe_secret_bytes_of(n.into(), Rank(1));
        let lvl_2_encrypt: usize = self.gglwe_encrypt_sk_tmp_bytes(infos);

        lvl_0 + lvl_1 + lvl_2_encrypt
    }

    #[allow(clippy::too_many_arguments)]
    fn lwe_to_glwe_key_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe: &S1,
        sk_glwe: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S1: LWESecretToBackendRef<BE>,
        S2: GLWESecretPreparedToBackendRef<BE>,
        R: GGLWEToBackendMut<BE> + GGLWEInfos,
    {
        let sk_lwe = sk_lwe.to_backend_ref();
        let sk_glwe_ref = sk_glwe.to_backend_ref();

        assert!(sk_lwe.n().0 <= res.n().0, "the LWE secret's degree exceeds the key's");
        assert!(
            res.rank_in() == Rank(1),
            "the plaintext's column count differs from the key's input rank"
        );
        assert!(
            res.rank_out() == sk_glwe_ref.rank(),
            "the secret's rank differs from the key's output rank"
        );
        operand_degree(self.n(), &[res.n(), sk_glwe_ref.n()]);
        crate::layouts::assert_secret_set(&sk_glwe_ref.dist);
        noise.check_encryption(res.k().as_usize());
        assert!(
            scratch.available() >= self.lwe_to_glwe_key_encrypt_sk_tmp_bytes_reference(res),
            "insufficient scratch for LWE-to-GLWE key encryption"
        );
        let tmp_bytes: usize = self.lwe_to_glwe_key_encrypt_sk_tmp_bytes_reference(res);
        {
            let scratch = scratch.borrow();
            let (mut sk_lwe_as_glwe_src, scratch_1) = scratch.take_glwe_secret_scratch(res.n().as_usize().into(), Rank(1));
            let (mut sk_lwe_as_glwe, scratch_2) = scratch_1.take_glwe_secret_scratch(res.n().as_usize().into(), Rank(1));

            sk_lwe_as_glwe_src.dist = sk_lwe.dist;
            sk_lwe_as_glwe.dist = sk_lwe.dist;
            {
                let mut sk_lwe_as_glwe_src_backend =
                    scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_lwe_as_glwe_src.data_mut());
                let sk_lwe_backend = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_lwe.data());
                self.vec_znx_zero(&mut sk_lwe_as_glwe_src_backend, 0);
                self.vec_znx_copy(
                    &mut vec_znx_backend_mut_from_mut::<BE, Standard>(&mut sk_lwe_as_glwe_src_backend)
                        .window_coeffs(0, sk_lwe.n().into()),
                    0,
                    &sk_lwe_backend,
                    0,
                );
            }
            {
                let sk_lwe_as_glwe_src_backend =
                    scalar_znx_as_vec_znx_backend_ref_from_mut::<BE, Standard>(sk_lwe_as_glwe_src.data());
                let mut sk_lwe_as_glwe_backend =
                    scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_lwe_as_glwe.data_mut());
                self.vec_znx_automorphism(-1, &mut sk_lwe_as_glwe_backend, 0, &sk_lwe_as_glwe_src_backend, 0);
            }

            let (mut enc_scratch, _scratch_3) = scratch_2.split_at(self.gglwe_encrypt_sk_tmp_bytes(res));
            let sk_lwe_as_glwe_data = sk_lwe_as_glwe.data_mut();
            self.gglwe_encrypt_sk(
                res,
                &sk_lwe_as_glwe_data,
                sk_glwe,
                noise,
                source_xe,
                source_xa,
                &mut enc_scratch,
            );
        }
        scratch.wipe(tmp_bytes);
    }
}
