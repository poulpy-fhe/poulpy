use poulpy_hal::{
    api::{
        ScratchArenaTakeVecZnxBig, VecZnxBigAddNoise, VecZnxBigBytesOf, VecZnxBigInnerSum, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxBigScalarProduct, VecZnxBigSubSmallNegateAssign, VecZnxFillUniformSource,
    },
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBigToBackendRef},
    source::Source,
};

use crate::{
    Distribution, LWEFillMask, Noise,
    layouts::{LWEInfos, LWEPlaintextToBackendRef, LWESecretToBackendRef, LWEToBackendMut},
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait LWEFillMaskReference<BE: Backend, Rg: Ring = Standard> {
    fn lwe_fill_mask_from_source_reference<R>(&self, base2k: usize, res: &mut R, source_xa: &mut Source)
    where
        R: LWEToBackendMut<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> LWEFillMaskReference<BE, Rg> for Module<BE>
where
    Self: VecZnxFillUniformSource<BE, Rg>,
{
    fn lwe_fill_mask_from_source_reference<R>(&self, base2k: usize, res: &mut R, source_xa: &mut Source)
    where
        R: LWEToBackendMut<BE, Rg>,
    {
        let mut res = res.to_backend_mut();
        assert!(res.mask.cols() == 1, "lwe_fill_mask_from_source: LWE mask cols must be 1");
        self.vec_znx_fill_uniform_source(base2k, res.k().as_usize(), &mut res.mask, 0, source_xa);
    }
}

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait LWEEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn lwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: LWEInfos;

    fn lwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: LWEToBackendMut<BE, Rg> + LWEInfos,
        P: LWEPlaintextToBackendRef<BE, Rg>,
        S: LWESecretToBackendRef<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> LWEEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: Sized
        + LWEFillMask<BE, Rg>
        + VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigInnerSum<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigScalarProduct<BE, Rg>
        + VecZnxBigSubSmallNegateAssign<BE, Rg>,
{
    fn lwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: LWEInfos,
    {
        let n: usize = infos.n().into();
        let size: usize = infos.size();
        let tmp_hadamard: usize = self.vec_znx_big_bytes_of(n, 1, size);
        let tmp_scalar: usize = self.vec_znx_big_bytes_of(1, 1, size);
        let normalize: usize = self.vec_znx_big_normalize_tmp_bytes();
        // Each take starts on a SCRATCH_ALIGN boundary.
        BE::scratch_aligned(tmp_hadamard) + BE::scratch_aligned(tmp_scalar) + normalize
    }

    #[allow(clippy::too_many_arguments)]
    fn lwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: LWEToBackendMut<BE, Rg> + LWEInfos,
        P: LWEPlaintextToBackendRef<BE, Rg>,
        S: LWESecretToBackendRef<BE, Rg>,
    {
        {
            let pt = pt.to_backend_ref();
            let sk = sk.to_backend_ref();

            assert!(
                sk.dist != Distribution::NONE,
                "lwe secret distribution is NONE (have you prepared the key?)"
            );
            assert!(
                res.n() == sk.n(),
                "the ciphertext dimension differs from the secret's dimension"
            );

            noise.check_encryption(res.k().as_usize());
            assert!(
                scratch.available() >= self.lwe_encrypt_sk_tmp_bytes_reference(res),
                "scratch.available() < LWEEncryptSk::lwe_encrypt_sk_tmp_bytes"
            );
            let tmp_bytes: usize = self.lwe_encrypt_sk_tmp_bytes_reference(res);
            {
                let base2k: usize = res.base2k().into();
                let res_n: usize = res.n().into();
                let res_size = res.size();
                self.lwe_fill_mask_from_source(base2k, res, source_xa);

                // tmp_hadamard[limb][k] = mask[limb][k] * sk[k]  (element-wise, BigScalar)
                let (mut tmp_hadamard, scratch_1) = scratch.borrow().take_vec_znx_big_scratch(res_n, 1, res_size);
                {
                    let res_ref = res.to_backend_ref();
                    self.vec_znx_big_scalar_product(&mut tmp_hadamard, 0, &res_ref.mask, 0, &sk.data, 0);
                }

                // tmp_scalar[limb][0] = sum_k tmp_hadamard[limb][k] = <mask, sk>
                let (mut tmp_scalar, mut scratch_2) = scratch_1.take_vec_znx_big_scratch(1, 1, res_size);
                self.vec_znx_big_inner_sum(&mut tmp_scalar, 0, 0, &tmp_hadamard.to_backend_ref(), 0);

                // tmp_scalar = m - <mask, sk>
                self.vec_znx_big_sub_small_negate_assign(&mut tmp_scalar, 0, &pt.data, 0);

                // A rounding leaves the error: res.body = rnd(m - <mask, sk>, k - bits).
                let body_k: usize = match noise {
                    Noise::Rounding { bits } => res.k().as_usize() - bits,
                    law => {
                        // tmp_scalar = m - <mask, sk> + e
                        self.vec_znx_big_add_noise(
                            base2k,
                            res.k().as_usize(),
                            &mut tmp_scalar,
                            0,
                            law,
                            &source_xe.new_private_seed(),
                        );
                        res.k().as_usize()
                    }
                };

                // Normalize into res.body.
                {
                    let mut res_mut = res.to_backend_mut();
                    self.vec_znx_big_normalize(
                        &mut res_mut.body,
                        base2k,
                        body_k,
                        0,
                        0,
                        &tmp_scalar.to_backend_ref(),
                        base2k,
                        0,
                        &mut scratch_2.borrow(),
                    )
                }
            }
            scratch.wipe(tmp_bytes);
        }
        let metadata = Some(crate::ComponentNoise::from_secret_noise_at(
            sk.to_backend_ref().dist,
            noise,
            crate::layouts::LWEInfos::k(&res.to_backend_ref()),
            crate::layouts::LWEInfos::n(&res.to_backend_ref()).as_usize(),
        ));
        res.set_noise(metadata);
    }
}
