use anyhow::Result;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEInfos, GetAutomorphismKey, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVLinearTransformationPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
        GBFVPlaintextAlloc,
    },
    oep::{GBFVEncodingImpl, GBFVLinearTransformationImpl},
};

impl<BE: GBFVLinearTransformationImpl> GBFVLinearTransformationOps<BE> for Module<BE> {
    fn gbfv_linear_transformation_eval_tmp_bytes<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::gbfv_linear_transformation_eval_tmp_bytes(self, res_infos, a_infos, map, key_infos)
    }

    fn gbfv_linear_transformation_eval<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>,
    {
        BE::gbfv_linear_transformation_eval(self, res, a, map, keys, scratch)
    }
}

impl<BE: GBFVLinearTransformationImpl> GBFVLinearTransformationPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_linear_transformation_prepare_host_tmp_bytes(&self, map: &GBFVLinearTransformation, base2k: Base2K) -> usize {
        BE::gbfv_linear_transformation_prepare_host_tmp_bytes(self, map, base2k)
    }

    fn gbfv_linear_transformation_prepare_host(
        &self,
        res: &mut GBFVLinearTransformationPrepared<BE>,
        map: &GBFVLinearTransformation,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        BE::gbfv_linear_transformation_prepare_host(self, res, map, scratch)
    }
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVLinearTransformationHostOps<BE> for Module<BE> where
    Module<BE>: GBFVPlaintextAlloc<BE>
{
}
