use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVModUpOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared},
    oep::GBFVModUpImpl,
};

impl<BE: GBFVModUpImpl> GBFVModUpOps<BE> for Module<BE> {
    fn gbfv_mod_up_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, mod_raise: &GBFVModRaisePrepared<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_mod_up_tmp_bytes(self, res_infos, a_infos, mod_raise)
    }

    fn gbfv_mod_up<D, A>(
        &self,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_mod_up(self, res, a, mod_raise, scratch)
    }
}
