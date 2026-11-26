use anyhow::Result;
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, ModuleCoreAlloc},
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::{GBFVAddOps, GBFVPlaintextScaledFactory},
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextScaled, GBFVPlaintextToBackendRef, SetGBFVInfos},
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

    fn gbfv_add_pt_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_add_pt_into(self, dst, a, pt, scratch)
    }

    fn gbfv_add_pt_assign<D>(&self, dst: &mut D, pt: &GBFVPlaintextScaled<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    {
        BE::gbfv_add_pt_assign(self, dst, pt, scratch)
    }
}

impl<BE: GBFVAddImpl> GBFVPlaintextScaledFactory<BE> for Module<BE>
where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>,
{
    fn gbfv_plaintext_scale_tmp_bytes<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos,
    {
        BE::gbfv_plaintext_scale_tmp_bytes(self, pt_infos, ptxt_mod)
    }

    fn gbfv_plaintext_scale<P>(
        &self,
        res: &mut GBFVPlaintextScaled<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_plaintext_scale(self, res, pt, ptxt_mod, scratch)
    }
}
