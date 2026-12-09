use poulpy_hal::{
    api::{ModuleN, ScratchArenaTakeScalarZnx, VecZnxSwitchRing},
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    source::{PublicSeed, Source},
};

use crate::layouts::operand_degree;
use crate::{
    GGLWECompressedEncryptSk, GetDistribution, Noise, ScratchArenaTakeGLWESecret, ScratchArenaTakeGLWESecretPrepared,
    api::GLWESecretPreparedFactory,
    layouts::{
        GGLWECompressedSeedMut, GGLWECompressedToBackendMut, GGLWEInfos, GLWEInfos, GLWESecretToBackendRef,
        GLWESwitchingKeyDegreesMut, LWEInfos,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWESwitchingKeyCompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_switching_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_switching_key_compressed_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_in: &S1,
        sk_out: &S2,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: GLWESecretToBackendRef<BE, Rg> + GLWEInfos,
        S2: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos;
}

impl<BE: Backend, Rg: Ring> GLWESwitchingKeyCompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN + GGLWECompressedEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + VecZnxSwitchRing<BE, Rg>,
{
    fn glwe_switching_key_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = BE::scalar_znx_bytes_of(n, infos.rank_in().into());
        let lvl_1: usize = BE::scalar_znx_bytes_of(n, infos.rank_out().into());
        let lvl_2: usize = self.glwe_secret_prepared_bytes_of(infos.rank_out());
        let lvl_3_encrypt: usize = self.gglwe_compressed_encrypt_sk_tmp_bytes(infos);
        lvl_0 + lvl_1 + lvl_2 + lvl_3_encrypt
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_switching_key_compressed_encrypt_sk_reference<R, S1, S2>(
        &self,
        res: &mut R,
        sk_in: &S1,
        sk_out: &S2,
        noise: Noise,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: GLWESecretToBackendRef<BE, Rg> + GLWEInfos,
        S2: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos,
    {
        let sk_in = sk_in.to_backend_ref();
        let sk_out_ref = sk_out.to_backend_ref();

        assert!(sk_in.n().0 <= res.n().0, "the input secret's degree exceeds the key's");
        assert!(sk_out_ref.n().0 <= res.n().0, "the output secret's degree exceeds the key's");
        assert!(
            res.rank_in() == sk_in.rank(),
            "the plaintext's column count differs from the key's input rank"
        );
        assert!(
            res.rank_out() == sk_out_ref.rank(),
            "the secret's rank differs from the key's output rank"
        );
        crate::layouts::assert_secret_set(sk_out.dist());
        noise.check_encryption(res.k().as_usize());
        assert!(
            scratch.available() >= self.glwe_switching_key_compressed_encrypt_sk_tmp_bytes_reference(res),
            "scratch.available() < GLWESwitchingKeyCompressedEncryptSk::glwe_switching_key_compressed_encrypt_sk_tmp_bytes"
        );
        let tmp_bytes: usize = self.glwe_switching_key_compressed_encrypt_sk_tmp_bytes_reference(res);
        {
            let (mut sk_in_lifted, scratch_1) = scratch
                .borrow()
                .take_scalar_znx_scratch(res.n().as_usize(), sk_in.rank().into());
            let sk_in_backend_vec = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(sk_in.data());
            for i in 0..sk_in.rank().into() {
                let mut sk_in_lifted_backend_vec = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Rg>(&mut sk_in_lifted);
                self.vec_znx_switch_ring(&mut sk_in_lifted_backend_vec, i, &sk_in_backend_vec, i);
            }

            let (mut sk_out_lifted, scratch_2) = scratch_1.take_glwe_secret_scratch(res.n().as_usize().into(), sk_out_ref.rank());
            sk_out_lifted.dist = *sk_out.dist();
            let sk_out_backend_vec = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(sk_out_ref.data());
            for i in 0..sk_out_ref.rank().into() {
                let mut sk_out_lifted_backend_vec =
                    scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Rg>(sk_out_lifted.data_mut());
                self.vec_znx_switch_ring(&mut sk_out_lifted_backend_vec, i, &sk_out_backend_vec, i);
            }

            let (mut sk_out_prepared, scratch_3) = scratch_2.take_glwe_secret_prepared_scratch(res.n(), sk_out_ref.rank());
            self.glwe_secret_prepare(&mut sk_out_prepared, &sk_out_lifted);

            let (mut enc_scratch, _scratch_4) = scratch_3.split_at(self.gglwe_compressed_encrypt_sk_tmp_bytes(res));
            self.gglwe_compressed_encrypt_sk(
                res,
                &sk_in_lifted,
                &sk_out_prepared,
                noise,
                seed_xa,
                source_xe,
                &mut enc_scratch,
            );

            *res.input_degree() = sk_in.n();
            *res.output_degree() = sk_out_ref.n();
        }
        scratch.wipe(tmp_bytes);
    }
}
