use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, TorusPrecision, prepared::GGLWEPreparedBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVInnerProductOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared},
    oep::GBFVInnerProductImpl,
};

impl<BE: GBFVInnerProductImpl> GBFVInnerProductOps<BE> for Module<BE> {
    fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
        &self,
        sparse_k: TorusPrecision,
        res_infos: &R,
        a_infos: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dense_to_sparse_infos: &K1,
        sparse_to_dense_infos: &K2,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K1: GGLWEInfos,
        K2: GGLWEInfos,
    {
        BE::gbfv_inner_product_tmp_bytes(
            self,
            sparse_k,
            res_infos,
            a_infos,
            mod_raise,
            dense_to_sparse_infos,
            sparse_to_dense_infos,
        )
    }

    fn gbfv_inner_product<D, A>(
        &self,
        sparse_k: TorusPrecision,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, BE>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_inner_product(self, sparse_k, res, a, mod_raise, dense_to_sparse, sparse_to_dense, scratch)
    }
}
