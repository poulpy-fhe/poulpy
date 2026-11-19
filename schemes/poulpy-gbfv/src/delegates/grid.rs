use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVGridOps,
    layouts::{GBFVGrid, GBFVInfos, SetGBFVInfos},
    oep::GBFVGridImpl,
};

impl<BE: GBFVGridImpl> GBFVGridOps<BE> for Module<BE> {
    fn gbfv_round_to_grid_tmp_bytes(&self, n: usize, grid: &GBFVGrid<BE>) -> usize {
        BE::gbfv_round_to_grid_tmp_bytes(self, n, grid)
    }

    fn gbfv_round_to_grid<D, A>(&self, grid: &GBFVGrid<BE>, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_round_to_grid(self, grid, dst, a, scratch)
    }
}
