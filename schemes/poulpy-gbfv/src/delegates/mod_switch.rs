use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, SetK, TorusPrecision};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVModSwitchOps,
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVModSwitchImpl,
};

impl<BE: GBFVModSwitchImpl> GBFVModSwitchOps<BE> for Module<BE> {
    fn gbfv_mod_switch_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_mod_switch_tmp_bytes(self, res_infos, a_infos)
    }

    fn gbfv_mod_switch_into<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_mod_switch_into(self, dst, a, scratch)
    }

    fn gbfv_mod_switch_assign<D>(&self, dst: &mut D, k: TorusPrecision, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos + SetK,
    {
        BE::gbfv_mod_switch_assign(self, dst, k, scratch)
    }
}
