use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVAddOps,
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVAddImpl,
};

impl<BE: GBFVAddImpl> GBFVAddOps<BE> for Module<BE> {
    fn gbfv_add_tmp_bytes(&self, res_size: usize) -> usize {
        BE::gbfv_add_tmp_bytes(self, res_size)
    }

    fn gbfv_add_into<D, A, B>(&self, dst: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_add_into(self, dst, a, b, scratch)
    }

    fn gbfv_add_assign<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_add_assign(self, dst, a, scratch)
    }

    fn gbfv_add_pt_tmp_bytes<C, P>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
    {
        BE::gbfv_add_pt_tmp_bytes(self, ct_infos, pt_infos, ptxt_mod)
    }

    fn gbfv_add_pt_into<D, A, P>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_add_pt_into(self, dst, a, pt, ptxt_mod, scratch)
    }

    fn gbfv_add_pt_assign<D, P>(
        &self,
        dst: &mut D,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_add_pt_assign(self, dst, pt, ptxt_mod, scratch)
    }
}
