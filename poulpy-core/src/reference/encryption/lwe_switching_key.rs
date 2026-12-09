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
    Noise, ScratchArenaTakeGLWESecret,
    encryption::glwe_switching_key::GLWESwitchingKeyEncryptSk,
    layouts::{GGLWEInfos, GGLWEToBackendMut, GLWESwitchingKeyDegreesMut, LWEInfos, LWESecretToBackendRef, Rank},
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait LWESwitchingKeyEncryptSkReference<BE: Backend> {
    fn lwe_switching_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn lwe_switching_key_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe_in: &S1,
        sk_lwe_out: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE> + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: LWESecretToBackendRef<BE>,
        S2: LWESecretToBackendRef<BE>;
}

impl<BE: Backend> LWESwitchingKeyEncryptSkReference<BE> for Module<BE>
where
    Self: ModuleN + GLWESwitchingKeyEncryptSk<BE> + VecZnxAutomorphism<BE> + VecZnxCopy<BE> + VecZnxZero<BE>,
{
    fn lwe_switching_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        assert!(
            infos.k_digit().0 == infos.base2k().0,
            "LWESwitchingKey uses one-limb digits: k_digit must equal base2k"
        );
        assert!(infos.rank_in().0 == 1, "rank_in > 1 is not supported for LWESwitchingKey");
        assert!(infos.rank_out().0 == 1, "rank_out > 1 is not supported for LWESwitchingKey");
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = self.glwe_secret_bytes_of(n.into(), Rank(1));
        let lvl_1: usize = self.glwe_secret_bytes_of(n.into(), Rank(1));
        let lvl_2: usize = self.glwe_secret_bytes_of(n.into(), Rank(1));
        let lvl_3: usize = self.glwe_switching_key_encrypt_sk_tmp_bytes(infos);

        lvl_0 + lvl_1 + lvl_2 + lvl_3
    }

    #[allow(clippy::too_many_arguments)]
    fn lwe_switching_key_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe_in: &S1,
        sk_lwe_out: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE> + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: LWESecretToBackendRef<BE>,
        S2: LWESecretToBackendRef<BE>,
    {
        let sk_lwe_in = sk_lwe_in.to_backend_ref();
        let sk_lwe_out = sk_lwe_out.to_backend_ref();

        assert!(sk_lwe_in.n().0 <= res.n().0, "the input secret's degree exceeds the key's");
        assert!(sk_lwe_out.n().0 <= res.n().0, "the output secret's degree exceeds the key's");
        operand_degree(self.n(), &[res.n()]);
        crate::layouts::assert_secret_set(&sk_lwe_out.dist);
        noise.check_encryption(res.k().as_usize());
        assert!(
            scratch.available() >= self.lwe_switching_key_encrypt_sk_tmp_bytes_reference(res),
            "insufficient scratch for LWE switching key encryption"
        );
        let tmp_bytes: usize = self.lwe_switching_key_encrypt_sk_tmp_bytes_reference(res);
        {
            let scratch = scratch.borrow();
            let (mut sk_glwe_src, scratch_1) = scratch.take_glwe_secret_scratch(res.n().as_usize().into(), Rank(1));
            let (mut sk_glwe_out, scratch_2) = scratch_1.take_glwe_secret_scratch(res.n().as_usize().into(), Rank(1));
            let (mut sk_glwe_in, mut enc_scratch) = scratch_2.take_glwe_secret_scratch(res.n().as_usize().into(), Rank(1));

            sk_glwe_out.dist = sk_lwe_out.dist;
            sk_glwe_src.dist = sk_lwe_out.dist;
            {
                let mut sk_glwe_src_backend = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_glwe_src.data_mut());
                let sk_lwe_out_backend = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_lwe_out.data());
                self.vec_znx_zero(&mut sk_glwe_src_backend, 0);
                self.vec_znx_copy(
                    &mut vec_znx_backend_mut_from_mut::<BE, Standard>(&mut sk_glwe_src_backend)
                        .window_coeffs(0, sk_lwe_out.n().into()),
                    0,
                    &sk_lwe_out_backend,
                    0,
                );
            }
            {
                let sk_glwe_src_backend = scalar_znx_as_vec_znx_backend_ref_from_mut::<BE, Standard>(sk_glwe_src.data());
                let mut sk_glwe_out_backend = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_glwe_out.data_mut());
                self.vec_znx_automorphism(-1, &mut sk_glwe_out_backend, 0, &sk_glwe_src_backend, 0);
            }

            sk_glwe_src.dist = sk_lwe_in.dist;
            sk_glwe_in.dist = sk_lwe_in.dist;
            {
                let mut sk_glwe_src_backend = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_glwe_src.data_mut());
                let sk_lwe_in_backend = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_lwe_in.data());
                self.vec_znx_zero(&mut sk_glwe_src_backend, 0);
                self.vec_znx_copy(
                    &mut vec_znx_backend_mut_from_mut::<BE, Standard>(&mut sk_glwe_src_backend)
                        .window_coeffs(0, sk_lwe_in.n().into()),
                    0,
                    &sk_lwe_in_backend,
                    0,
                );
            }
            {
                let sk_glwe_src_backend = scalar_znx_as_vec_znx_backend_ref_from_mut::<BE, Standard>(sk_glwe_src.data());
                let mut sk_glwe_in_backend = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_glwe_in.data_mut());
                self.vec_znx_automorphism(-1, &mut sk_glwe_in_backend, 0, &sk_glwe_src_backend, 0);
            }

            self.glwe_switching_key_encrypt_sk(res, &sk_glwe_in, &sk_glwe_out, noise, source_xe, source_xa, &mut enc_scratch);
        }
        scratch.wipe(tmp_bytes);
    }
}
