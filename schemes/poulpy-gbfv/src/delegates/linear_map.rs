use anyhow::Result;
use poulpy_core::{
    GLWEAdd, GLWEAutomorphism, GLWELinearTransformationOps, GLWENormalize,
    api::{GLWEBytesOf, GLWELinearTransformationBabyStepsBytesOf},
    layouts::{Base2K, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey},
};
use poulpy_hal::{
    api::CnvPVecAlloc,
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    api::GBFVLinearMapOps,
    layouts::{GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc, GBFVPlaintextOwned, SetGBFVInfos},
    reference::linear_map::{
        gbfv_linear_map_apply_into_reference, gbfv_linear_map_apply_tmp_bytes_reference, gbfv_linear_map_prepare_host_reference,
        gbfv_linear_map_prepare_host_tmp_bytes_reference,
    },
};

impl<BE: Backend<ZnxWord = i64>> GBFVLinearMapOps<BE> for Module<BE>
where
    Module<BE>: GLWELinearTransformationOps<BE>
        + GLWELinearTransformationBabyStepsBytesOf<BE>
        + GLWEAutomorphism<BE>
        + GLWEAdd<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GBFVPlaintextAlloc<BE>
        + CnvPVecAlloc<BE>,
    GBFVPlaintextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn gbfv_linear_map_prepare_host_tmp_bytes(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize {
        gbfv_linear_map_prepare_host_tmp_bytes_reference(self, map, base2k)
    }

    fn gbfv_linear_map_prepare_host(
        &self,
        map: &GBFVLinearMap,
        base2k: Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearMapPrepared<BE>> {
        gbfv_linear_map_prepare_host_reference(self, map, base2k, scratch)
    }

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
        gbfv_linear_map_apply_tmp_bytes_reference(self, res_infos, a_infos, map, key_infos)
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
        gbfv_linear_map_apply_into_reference(self, dst, a, map, keys, scratch)
    }
}
