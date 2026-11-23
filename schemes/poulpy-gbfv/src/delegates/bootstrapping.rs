use anyhow::Result;
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::GLWEPolynomialEvaluation,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision},
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::{GBFVBootstrappingOps, GBFVCiphertextPreparedFactory},
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextAlloc,
        GBFVCiphertextOwned, GBFVInfos, SetGBFVInfos,
    },
    oep::GBFVBootstrappingImpl,
};

impl<BE: GBFVBootstrappingImpl> GBFVBootstrappingOps<BE> for Module<BE>
where
    Module<BE>:
        GBFVCiphertextAlloc<BE> + GBFVCiphertextPreparedFactory<BE> + GLWEZero<BE> + GLWEShift<BE> + GLWEPolynomialEvaluation<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn gbfv_ring_bootstrap_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        sparse_k: TorusPrecision,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_ring_bootstrap_tmp_bytes(self, res_infos, a_infos, setup, sparse_k, keys_layout)
    }

    fn gbfv_ring_bootstrap<D, A, K>(
        &self,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        dst: &mut D,
        a: &mut A,
        sparse_k: TorusPrecision,
        keys: &K,
        keys_layout: &GBFVBootstrappingKeysLayout,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        K: GBFVBootstrappingKeys<BE>,
    {
        BE::gbfv_ring_bootstrap(self, setup, dst, a, sparse_k, keys, keys_layout, scratch)
    }

    fn gbfv_field_bootstrap_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        sparse_k: TorusPrecision,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_field_bootstrap_tmp_bytes(self, res_infos, a_infos, setup, sparse_k, keys_layout)
    }

    fn gbfv_field_bootstrap<D, A, K>(
        &self,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        dst: &mut D,
        a: &mut A,
        sparse_k: TorusPrecision,
        keys: &K,
        keys_layout: &GBFVBootstrappingKeysLayout,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        K: GBFVBootstrappingKeys<BE>,
    {
        BE::gbfv_field_bootstrap(self, setup, dst, a, sparse_k, keys, keys_layout, scratch)
    }
}
