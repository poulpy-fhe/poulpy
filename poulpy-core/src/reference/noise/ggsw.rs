use poulpy_hal::{
    api::{
        ScratchArenaTakeScalarZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, SvpApplyDftToDftAssign,
        VecZnxBigAddAssign, VecZnxBigBytesOf, VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftApply,
        VecZnxDftBytesOf, VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxNormalizeTmpBytes, VecZnxSubAssign,
    },
    layouts::{
        Backend, DataViewMut, HostBackend, HostDataMut, HostDataRef, Module, Ring, ScalarZnx, ScalarZnxToBackendRef,
        ScratchArena, Stats, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef, ZnxView,
    },
    oep::HalVecZnxImpl,
};

use crate::ScratchArenaTakeGLWEPlaintext;
use crate::api::GLWEPlaintextBytesOf;
use crate::layouts::operand_degree;
use crate::layouts::{GGSW, GGSWInfos, GGSWToBackendRef, GLWEToBackendMut, GLWEToBackendRef, GLWEViewRef, LWEInfos};
use crate::noise::glwe::{glwe_noise_backend_inner, glwe_noise_body_tmp_bytes, noise_checks};
use crate::{
    GLWENormalize,
    api::{GGSWNoise, GLWENoise},
    decryption::GLWEDecrypt,
    layouts::prepared::GLWESecretPreparedToBackendRef,
};

// Coefficient-word fence: noise measurement ends in `VecZnx::stats`, which is i64-only.
impl<D: HostDataRef, Rg: Ring> GGSW<D, i64, Rg> {
    pub fn noise_stats<M, BE, S>(
        &self,
        module: &M,
        row: usize,
        col: usize,
        pt_want: &ScalarZnx<&[u8], i64, Rg>,
        sk_prepared: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Stats
    where
        GGSW<D, BE::ZnxWord, Rg>: GGSWToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
        M: GGSWNoise<BE, Rg>,
        BE: HostBackend<ZnxWord = i64>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        module.ggsw_noise(self, row, col, pt_want, sk_prepared, scratch)
    }
}

impl<BE: Backend + HostBackend + HalVecZnxImpl<Rg>, Rg: Ring> GGSWNoise<BE, Rg> for Module<BE>
where
    Module<BE>: VecZnxNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigBytesOf
        + VecZnxDftBytesOf
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxSubAssign<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWENormalize<BE, Rg>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    fn ggsw_noise_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = BE::scratch_aligned(BE::scalar_znx_bytes_of(n, 1))
            + BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(infos));
        let lvl_1_glwe_noise: usize = glwe_noise_body_tmp_bytes(self, infos);
        let lvl_1_mul: usize = self.vec_znx_dft_bytes_of(n, 1, infos.size())
            + self.vec_znx_big_bytes_of(n, 1, infos.size())
            + self
                .vec_znx_idft_apply_tmp_bytes()
                .max(self.vec_znx_big_normalize_tmp_bytes());
        let lvl_1: usize = lvl_1_glwe_noise.max(lvl_1_mul).max(self.vec_znx_normalize_tmp_bytes());

        lvl_0 + lvl_1
    }

    fn ggsw_noise<R, S>(
        &self,
        res: &R,
        res_row: usize,
        res_col: usize,
        pt_want: &ScalarZnx<&[u8], i64, Rg>,
        sk_prepared: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Stats
    where
        R: GGSWToBackendRef<BE, Rg> + GGSWInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
        BE: HostBackend<ZnxWord = i64>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let res_backend = res.to_backend_ref();
        let sk_backend = sk_prepared.to_backend_ref();

        let base2k: usize = res_backend.base2k().into();
        let res_k = res_backend.k().as_usize();
        let k_digit: usize = res_backend.k_digit().as_usize();
        let res_at_backend: GLWEViewRef<'_, BE, Rg> = res_backend.at_view(res_row, res_col);
        noise_checks(self.n(), &res_at_backend, &sk_backend, pt_want.n());
        crate::gadget::gglwe_gadget_row_position(res_k, res_row, k_digit, 0);
        let tmp_bytes: usize = self.ggsw_noise_tmp_bytes(res);
        assert!(
            scratch.available() >= tmp_bytes,
            "scratch.available() < GGSWNoise::ggsw_noise_tmp_bytes"
        );

        let stats: Stats = {
            let (mut pt_want_backend, scratch_1) = scratch.borrow().take_scalar_znx_scratch::<Rg>(pt_want.n(), 1);
            BE::copy_host_to_view(pt_want_backend.data_mut(), bytemuck::cast_slice(pt_want.at(0, 0)));
            let (mut pt, mut scratch_1) = scratch_1.take_glwe_plaintext_scratch(&res_backend);
            let pt_k: usize = pt.k().as_usize();
            {
                let mut pt_backend = pt.to_backend_mut();
                crate::gadget::gglwe_gadget_row_plaintext(
                    self,
                    &mut pt_backend.data,
                    0,
                    base2k,
                    pt_k,
                    res_row,
                    k_digit,
                    0,
                    &pt_want_backend.to_backend_ref(),
                    0,
                    &mut scratch_1.borrow(),
                );
            }

            // mul with sk[col_j-1]
            if res_col > 0 {
                let scratch_mul = scratch_1.borrow();
                let (mut pt_dft, scratch_2) = scratch_mul.take_vec_znx_dft_scratch(res.n().as_usize(), 1, res_backend.size());
                self.vec_znx_dft_apply(1, 1, 0, &mut pt_dft, 0, &pt.to_backend_ref().data, 0);
                {
                    let mut pt_dft_backend = pt_dft.to_backend_mut();
                    self.svp_apply_dft_to_dft_assign(1, &mut pt_dft_backend, 0, &sk_backend.data, res_col - 1, 0);
                }
                let (mut pt_big, mut scratch_3) = scratch_2.take_vec_znx_big_scratch(res.n().as_usize(), 1, res_backend.size());
                self.vec_znx_idft_apply(1, &mut pt_big, 0, &pt_dft.to_backend_ref(), 0, &mut scratch_3.borrow());
                {
                    let mut pt_backend = pt.to_backend_mut();
                    self.vec_znx_big_normalize(
                        1,
                        &mut pt_backend.data,
                        base2k,
                        res_k,
                        0,
                        0,
                        &pt_big.to_backend_ref(),
                        base2k,
                        0,
                        &mut [],
                        &mut scratch_3,
                    );
                }
            }

            let pt_backend = pt.to_backend_ref();
            glwe_noise_backend_inner(self, &res_at_backend, &pt_backend, &sk_backend, &mut scratch_1)
        };
        scratch.wipe(tmp_bytes);
        stats
    }
}
