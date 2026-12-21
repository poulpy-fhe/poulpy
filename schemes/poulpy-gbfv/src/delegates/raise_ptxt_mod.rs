use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVRaisePtxtModOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVRaisePtxtModPrepared},
    oep::GBFVRaisePtxtModImpl,
};

impl<BE: GBFVRaisePtxtModImpl> GBFVRaisePtxtModOps<BE> for Module<BE> {
    fn gbfv_raise_ptxt_mod_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, raise: &GBFVRaisePtxtModPrepared<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_raise_ptxt_mod_tmp_bytes(self, res_infos, a_infos, raise)
    }

    fn gbfv_raise_ptxt_mod<D, A>(
        &self,
        res: &mut D,
        a: &A,
        raise: &GBFVRaisePtxtModPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_raise_ptxt_mod(self, res, a, raise, scratch)
    }
}
