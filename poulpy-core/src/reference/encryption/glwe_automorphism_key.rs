use poulpy_hal::{
    api::{SvpPPolBytesOf, VecZnxAutomorphism},
    layouts::{
        Backend, GaloisElement, Module, Ring, ScratchArena, Standard, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    source::Source,
};

use crate::api::GLWESecretBytesOf;
use crate::layouts::operand_degree;
use crate::{
    GGLWEEncryptSk, Noise, ScratchArenaTakeGLWESecret, ScratchArenaTakeGLWESecretPrepared,
    api::GLWESecretPreparedFactory,
    layouts::{GGLWEInfos, GGLWEToBackendMut, GLWEInfos, GLWESecretToBackendRef, LWEInfos, SetGaloisElement},
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWEAutomorphismKeyEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_automorphism_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_automorphism_key_encrypt_sk_reference<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + SetGaloisElement + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GLWEInfos;
}

impl<BE: Backend, Rg: Ring> GLWEAutomorphismKeyEncryptSkReference<BE, Rg> for Module<BE>
where
    Self:
        GGLWEEncryptSk<BE, Rg> + VecZnxAutomorphism<BE, Rg> + GaloisElement + SvpPPolBytesOf + GLWESecretPreparedFactory<BE, Rg>,
{
    fn glwe_automorphism_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        assert!(
            infos.rank_in() == infos.rank_out(),
            "rank_in != rank_out is not supported for GLWEAutomorphismKey"
        );
        operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = self.glwe_secret_prepared_bytes_of_from_infos(infos);
        let lvl_1_sk: usize = self.glwe_secret_bytes_of_from_infos(infos);
        let lvl_1: usize = lvl_1_sk;
        let lvl_2_encrypt: usize = self.gglwe_encrypt_sk_tmp_bytes(infos);

        lvl_0 + lvl_1 + lvl_2_encrypt
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_automorphism_key_encrypt_sk_reference<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,

        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + SetGaloisElement + GGLWEInfos,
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
            scratch.available() >= self.glwe_automorphism_key_encrypt_sk_tmp_bytes_reference(res),
            "scratch.available() < GLWEAutomorphismKeyEncryptSk::glwe_automorphism_key_encrypt_sk_tmp_bytes"
        );
        let tmp_bytes: usize = self.glwe_automorphism_key_encrypt_sk_tmp_bytes_reference(res);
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

            let (mut enc_scratch, _scratch_3) = scratch_2.split_at(self.gglwe_encrypt_sk_tmp_bytes(res));
            let sk_data_ref = sk.data();
            self.gglwe_encrypt_sk(
                res,
                &sk_data_ref,
                &sk_out_prepared,
                noise,
                source_xe,
                source_xa,
                &mut enc_scratch,
            );

            res.set_p(p);
        }
        scratch.wipe(tmp_bytes);
    }
}
