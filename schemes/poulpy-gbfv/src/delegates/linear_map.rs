use anyhow::Result;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVLinearMapOps, GBFVLinearMapPreparedFactory},
    layouts::{GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, SetGBFVInfos},
    oep::GBFVLinearMapImpl,
};

impl<BE: GBFVLinearMapImpl> GBFVLinearMapOps<BE> for Module<BE> {
    fn gbfv_linear_map_apply_tmp_bytes<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearMapPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::gbfv_linear_map_apply_tmp_bytes(self, res_infos, a_infos, map, key_infos)
    }

    fn gbfv_linear_map_apply_into<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearMapPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>,
    {
        BE::gbfv_linear_map_apply_into(self, dst, a, map, keys, scratch)
    }
}

impl<BE: GBFVLinearMapImpl> GBFVLinearMapPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_linear_map_prepare_host_tmp_bytes(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize {
        BE::gbfv_linear_map_prepare_host_tmp_bytes(self, map, base2k)
    }

    fn gbfv_linear_map_prepare_host(
        &self,
        res: &mut GBFVLinearMapPrepared<BE>,
        map: &GBFVLinearMap,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        BE::gbfv_linear_map_prepare_host(self, res, map, scratch)
    }
}
