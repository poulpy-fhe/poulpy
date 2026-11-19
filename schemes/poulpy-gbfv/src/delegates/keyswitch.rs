use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, prepared::GGLWEPreparedBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVKeyswitchOps,
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVKeyswitchImpl,
};

impl<BE: GBFVKeyswitchImpl> GBFVKeyswitchOps<BE> for Module<BE> {
    fn gbfv_keyswitch_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::gbfv_keyswitch_tmp_bytes(self, res_infos, a_infos, key_infos)
    }

    fn gbfv_keyswitch_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_keyswitch_into(self, dst, a, key, scratch)
    }

    fn gbfv_keyswitch_assign<D>(
        &self,
        dst: &mut D,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    {
        BE::gbfv_keyswitch_assign(self, dst, key, scratch)
    }
}
