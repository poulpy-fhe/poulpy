use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVBootstrappingOps,
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextToBackendMut,
        GBFVCiphertextToBackendRef,
    },
    oep::GBFVBootstrappingImpl,
};

impl<BE: GBFVBootstrappingImpl> GBFVBootstrappingOps<BE> for Module<BE> {
    fn gbfv_bootstrap_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_bootstrap_tmp_bytes(self, res_infos, a_infos, setup, keys_layout)
    }

    fn gbfv_bootstrap<D, A, K>(
        &self,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        K: GBFVBootstrappingKeySource<BE>,
    {
        BE::gbfv_bootstrap(self, res, a, setup, keys, scratch)
    }

    fn gbfv_mod_raise_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::gbfv_mod_raise_tmp_bytes(self, res_infos, a_infos, setup, keys_layout)
    }

    fn gbfv_mod_raise<D, A, K>(
        &self,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        K: GBFVBootstrappingKeySource<BE>,
    {
        BE::gbfv_mod_raise(self, res, a, setup, keys, scratch)
    }
}
