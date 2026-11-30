use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVAddOps,
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextScaled, GBFVPlaintextScaledToBackendMut, GBFVPlaintextToBackendRef,
    },
    oep::GBFVAddImpl,
};

impl<BE: GBFVAddImpl> GBFVAddOps<BE> for Module<BE> {
    fn gbfv_add_tmp_bytes<R>(&self, res_infos: &R) -> usize
    where
        R: GLWEInfos,
    {
        BE::gbfv_add_tmp_bytes(self, res_infos)
    }

    fn gbfv_add<D, A, B>(&self, res: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_add(self, res, a, b, scratch)
    }

    fn gbfv_add_assign<D, A>(&self, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_add_assign(self, res, a, scratch)
    }

    fn gbfv_add_pt<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_add_pt(self, res, a, pt, scratch)
    }

    fn gbfv_add_pt_assign<D>(&self, res: &mut D, pt: &GBFVPlaintextScaled<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
    {
        BE::gbfv_add_pt_assign(self, res, pt, scratch)
    }

    fn gbfv_plaintext_scale_tmp_bytes<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_plaintext_scale_tmp_bytes(self, pt_infos, ptxt_mod_infos)
    }

    fn gbfv_plaintext_scale<R, P>(
        &self,
        res: &mut R,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextScaledToBackendMut<BE>,
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_plaintext_scale(self, res, pt, ptxt_mod, scratch)
    }
}
