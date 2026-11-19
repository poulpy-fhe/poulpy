use anyhow::Result;
use poulpy_core::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision, prepared::GGLWEPreparedBackendRef,
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVInnerProductOps,
    layouts::{GBFVGrid, GBFVInfos, SetGBFVInfos},
    oep::GBFVInnerProductImpl,
};

impl<BE: GBFVInnerProductImpl> GBFVInnerProductOps<BE> for Module<BE> {
    fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
        &self,
        res_infos: &R,
        a_infos: &A,
        grid: &GBFVGrid<BE>,
        sparse_k: TorusPrecision,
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
            res_infos,
            a_infos,
            grid,
            sparse_k,
            dense_to_sparse_infos,
            sparse_to_dense_infos,
        )
    }

    fn gbfv_inner_product<D, A>(
        &self,
        grid: &GBFVGrid<BE>,
        dst: &mut D,
        a: &A,
        sparse_k: TorusPrecision,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, BE>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_inner_product(self, grid, dst, a, sparse_k, dense_to_sparse, sparse_to_dense, scratch)
    }
}
