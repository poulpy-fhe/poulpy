use poulpy_hal::{
    api::{ModuleN, VecZnxDftBytesOf, VecZnxNormalizeTmpBytes},
    layouts::{Backend, Module, Ring, ScalarZnxToBackendRef, ScratchArena, Standard},
    oep::HalVecZnxImpl,
    source::Source,
};

pub use crate::api::GGLWEEncryptSk;
use crate::api::GLWEPlaintextBytesOf;
use crate::layouts::operand_degree;
use crate::{
    GLWEEncryptSk, GLWEEncryptSkInternal, Noise, ScratchArenaTakeGLWEPlaintext,
    api::GLWEFill,
    layouts::{GGLWEInfos, GGLWEToBackendMut, GLWEToBackendRef, LWEInfos, prepared::GLWESecretPreparedToBackendRef},
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GGLWEEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn gglwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

impl<BE: Backend + HalVecZnxImpl<Rg>, Rg: Ring> GGLWEEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + GLWEEncryptSkInternal<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEFill<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxDftBytesOf,
{
    fn gglwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        operand_degree(self.n(), &[infos.n()]);

        let lvl_0: usize = self.glwe_plaintext_bytes_of_from_infos(infos);
        let lvl_1: usize = self.glwe_encrypt_sk_tmp_bytes(infos).max(self.vec_znx_normalize_tmp_bytes());

        lvl_0 + lvl_1
    }

    #[allow(clippy::too_many_arguments)]
    fn gglwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        {
            let res = &mut res.to_backend_mut();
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
                scratch.available() >= GGLWEEncryptSkReference::gglwe_encrypt_sk_tmp_bytes_reference(self, res),
                "scratch.available() < GGLWEEncryptSk::gglwe_encrypt_sk_tmp_bytes"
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
            let (mut tmp_pt, mut scratch_1) = scratch.borrow().take_glwe_plaintext_scratch(res);
            let tmp_pt_k = tmp_pt.k().as_usize();

            // For each input column (i.e. rank) produces a GGLWE of rank_out+1 columns
            //
            // Example for ksk rank 2 to rank 3:
            //
            // (-(a0*s0 + a1*s1 + a2*s2) + s0', a0, a1, a2)
            // (-(b0*s0 + b1*s1 + b2*s2) + s1', b0, b1, b2)
            //
            // Example ksk rank 2 to rank 1
            //
            // (-(a*s) + s0, a)
            // (-(b*s) + s1, b)
            for col_i in 0..rank_in {
                for row_i in 0..dnum {
                    crate::gadget::gglwe_gadget_row_plaintext(
                        self,
                        &mut tmp_pt.data,
                        0,
                        base2k,
                        tmp_pt_k,
                        row_i,
                        k_digit,
                        k_offset,
                        &pt_backend,
                        col_i,
                        &mut scratch_1.borrow(),
                    );
                    let mut res_view = res.at_view_mut(row_i, col_i);
                    self.glwe_fill_mask_from_source(&mut res_view, source_xa);
                    self.glwe_encrypt_sk_internal(
                        base2k,
                        res_view.k().as_usize(),
                        &mut res_view.data,
                        Some((tmp_pt.to_backend_ref(), 0)),
                        sk,
                        noise,
                        source_xe,
                        &mut scratch_1.borrow(),
                    );
                }
            }
            drop(tmp_pt);
            scratch.wipe(GGLWEEncryptSkReference::gglwe_encrypt_sk_tmp_bytes_reference(self, res));
        }
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref(), noise);
        res.set_noise(metadata);
    }
}
