#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    api::{ModuleN, VecZnxCopy, VecZnxDftBytesOf, VecZnxNormalizeTmpBytes},
    layouts::{Backend, Module, Ring, ScalarZnxToBackendRef, ScratchArena, Standard},
    oep::HalVecZnxImpl,
    source::{PublicSeed, Source},
};

use crate::api::GLWEPlaintextBytesOf;
use crate::layouts::operand_degree;
use crate::{
    Noise, ScratchArenaTakeGLWE, ScratchArenaTakeGLWEPlaintext,
    encryption::{GLWEEncryptSk, GLWEEncryptSkInternal, GLWEFill},
    layouts::{
        GGLWECompressedSeedMut, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        compressed::GGLWECompressedToBackendMut, prepared::GLWESecretPreparedToBackendRef,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GGLWECompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn gglwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        seed: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

impl<BE: Backend + HalVecZnxImpl<Rg>, Rg: Ring> GGLWECompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + GLWEEncryptSkInternal<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEFill<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxNormalizeTmpBytes,
{
    fn gglwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = self.glwe_plaintext_bytes_of_from_infos(infos);
        let full_ct = self.vec_znx_bytes_of(n, infos.rank_out().as_usize() + 1, infos.size());
        let lvl_1: usize = (full_ct + self.glwe_encrypt_sk_tmp_bytes(infos)).max(self.vec_znx_normalize_tmp_bytes());

        lvl_0 + lvl_1
    }

    #[allow(clippy::too_many_arguments)]
    fn gglwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        seed: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        {
            let mut seeds: Vec<PublicSeed> = vec![PublicSeed::from([0u8; 32]); res.seed_mut().len()];

            {
                let mut res = res.to_backend_mut();
                let pt_backend = pt.to_backend_ref();
                let sk_ref = sk.to_backend_ref();

                assert!(
                    res.rank_in() == pt_backend.cols() as u32,
                    "the plaintext's column count differs from the key's input rank"
                );
                assert!(
                    res.rank_out() == sk_ref.rank(),
                    "the secret's rank differs from the key's output rank"
                );
                operand_degree(self.n(), &[res.n(), sk_ref.n(), pt_backend.n().into()]);
                crate::layouts::assert_secret_set(&sk_ref.dist);
                noise.check_encryption(res.k().as_usize());
                assert!(
                    scratch.available() >= self.gglwe_compressed_encrypt_sk_tmp_bytes_reference(&res),
                    "scratch.available() < GGLWECompressedEncryptSk::gglwe_compressed_encrypt_sk_tmp_bytes"
                );
                assert!(
                    res.k_offset().0 + res.dnum().0 * res.k_digit().0 <= res.k().0,
                    "the gadget rows, with their offset, exceed the key precision"
                );

                let dnum: usize = res.dnum().into();
                let k_digit: usize = res.k_digit().as_usize();
                let k_offset: usize = res.k_offset().as_usize();
                let base2k: usize = res.base2k().into();
                let rank_in: usize = res.rank_in().into();

                let mut source_xa = Source::new(*seed.as_bytes());

                let scratch = scratch.borrow();
                let (mut tmp_pt, mut scratch_1) = scratch.take_glwe_plaintext_scratch(&res);
                let tmp_pt_k = tmp_pt.k().as_usize();

                for col_j in 0..rank_in {
                    for row_i in 0..dnum {
                        scratch_1 = scratch_1.apply_mut(|scratch| {
                            let mut tmp_pt_backend = tmp_pt.to_backend_mut();
                            crate::gadget::gglwe_gadget_row_plaintext(
                                self,
                                &mut tmp_pt_backend.data,
                                0,
                                base2k,
                                tmp_pt_k,
                                row_i,
                                k_digit,
                                k_offset,
                                &pt_backend,
                                col_j,
                                scratch,
                            )
                        });

                        let (seed, _) = source_xa.branch();
                        seeds[row_i * rank_in + col_j] = seed;

                        let tmp_pt_backend = tmp_pt.to_backend_ref();
                        let base2k = res.base2k().into();
                        let scratch_full = scratch_1.borrow();
                        let (mut full_ct, mut scratch_2) = scratch_full.take_glwe_scratch(&res);
                        self.glwe_fill_mask_from_seed(&mut full_ct, seed);
                        self.glwe_encrypt_sk_internal(
                            base2k,
                            full_ct.k().as_usize(),
                            &mut full_ct.data,
                            Some((tmp_pt_backend, 0)),
                            sk,
                            noise,
                            source_xe,
                            &mut scratch_2,
                        );
                        let full_ct_ref = full_ct.to_backend_ref();
                        let mut ct = res.at_view_mut(row_i, col_j);
                        self.vec_znx_copy(&mut ct.data, 0, &full_ct_ref.data, 0);
                    }
                }
            };

            res.seed_mut().copy_from_slice(&seeds);
            scratch.wipe(self.gglwe_compressed_encrypt_sk_tmp_bytes_reference(&res.to_backend_mut()));
        }
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref(), noise);
        res.set_noise(metadata);
    }
}
