use poulpy_hal::{
    api::{ModuleN, ScratchArenaTakeVecZnxDft, VecZnxDftApply, VecZnxDftBytesOf, VecZnxNormalizeTmpBytes},
    layouts::{
        Backend, Module, Ring, ScalarZnxBackendRef, ScalarZnxToBackendRef, ScratchArena, Standard, VecZnxDftToBackendRef,
        ZnxInfos,
    },
    oep::HalVecZnxImpl,
    source::Source,
};

use crate::api::GLWEPlaintextBytesOf;
use crate::layouts::operand_degree;
use crate::{
    GLWEEncryptSk, GLWEEncryptSkInternal, GLWEEncryptSkPlaintext, ScratchArenaTakeGLWEPlaintext,
    api::GLWEFill,
    gadget::gglwe_gadget_row_plaintext,
    layouts::{
        GGSWAtViewMut, GGSWInfos, GGSWLayout, GGSWToBackendMut, GLWEInfos, GLWEToBackendRef, LWEInfos,
        prepared::GLWESecretPreparedToBackendRef,
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GGSWEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn ggsw_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn ggsw_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos + GGSWAtViewMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg> + ZnxInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg> + LWEInfos + GLWEInfos;
}

impl<BE: Backend + HalVecZnxImpl<Rg>, Rg: Ring> GGSWEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + GLWEEncryptSkInternal<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEFill<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxNormalizeTmpBytes,
{
    fn ggsw_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        let n = operand_degree(self.n(), &[infos.n()]);
        let row_dft = if infos.rank().as_usize() > 1 {
            BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, infos.size()))
        } else {
            0
        };
        let encrypt = row_dft
            .checked_add(self.glwe_encrypt_sk_tmp_bytes(infos))
            .expect("GGSW encryption scratch overflow");
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(infos))
            .checked_add(encrypt.max(self.vec_znx_normalize_tmp_bytes()))
            .expect("GGSW encryption scratch overflow")
    }

    #[allow(clippy::too_many_arguments)]
    fn ggsw_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos + GGSWAtViewMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg> + ZnxInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg> + LWEInfos + GLWEInfos,
    {
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res.to_backend_ref());
        {
            assert!(res.rank() == sk.rank(), "the ciphertext rank differs from the secret's rank");
            operand_degree(self.n(), &[res.n(), pt.n().into(), sk.n()]);
            crate::layouts::assert_secret_set(&sk.to_backend_ref().dist);
            assert!(
                scratch.available() >= self.ggsw_encrypt_sk_tmp_bytes_reference(res),
                "scratch.available() < GGSWEncryptSk::ggsw_encrypt_sk_tmp_bytes"
            );

            let layout = res.ggsw_layout();
            ggsw_encrypt_rows(self, &layout, &pt.to_backend_ref(), scratch, |row, col, message, work| {
                let mut ct = res.at_view_mut(row, col);
                self.glwe_fill_mask_from_source(&mut ct, source_xa);
                self.glwe_encrypt_sk_internal(
                    layout.base2k.as_usize(),
                    ct.k().as_usize(),
                    &mut ct.data,
                    message,
                    sk,
                    source_xe,
                    work,
                );
            });
            scratch.wipe(self.ggsw_encrypt_sk_tmp_bytes_reference(res));
        }
        res.set_noise(metadata);
    }
}

pub(super) fn ggsw_encrypt_rows<BE: Backend + HalVecZnxImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    layout: &GGSWLayout,
    pt: &ScalarZnxBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
    mut encrypt: impl FnMut(usize, usize, GLWEEncryptSkPlaintext<'_, BE, Rg>, &mut ScratchArena<'_, BE>),
) where
    Module<BE>: VecZnxDftApply<BE, Rg>,
{
    let (mut message, mut work) = scratch.borrow().take_glwe_plaintext_scratch(layout);
    let rank = layout.rank.as_usize();
    for row in 0..layout.dnum.as_usize() {
        gglwe_gadget_row_plaintext(
            module,
            &mut message.data,
            0,
            layout.base2k.as_usize(),
            layout.k().as_usize(),
            row,
            layout.k_digit.as_usize(),
            0,
            pt,
            0,
            &mut work.borrow(),
        );
        encrypt(
            row,
            0,
            GLWEEncryptSkPlaintext::Body(Some(message.to_backend_ref())),
            &mut work.borrow(),
        );
        if rank == 1 {
            encrypt(
                row,
                1,
                GLWEEncryptSkPlaintext::Mask(message.to_backend_ref()),
                &mut work.borrow(),
            );
        } else if rank > 1 {
            let (mut dft, mut rest) = work.borrow().take_vec_znx_dft_scratch(layout.n.as_usize(), 1, layout.size());
            module.vec_znx_dft_apply(1, 1, 0, &mut dft, 0, &message.to_backend_ref().data, 0);
            for i in 0..rank {
                encrypt(
                    row,
                    i + 1,
                    GLWEEncryptSkPlaintext::MaskDft(dft.to_backend_ref(), i),
                    &mut rest.borrow(),
                );
            }
        }
    }
}
