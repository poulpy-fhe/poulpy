use anyhow::Result;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVGridOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid},
    oep::GBFVGridImpl,
};

impl<BE: GBFVGridImpl> GBFVGridOps<BE> for Module<BE> {
    fn gbfv_round_to_grid_tmp_bytes(&self, n: usize, grid: &GBFVGrid<BE>) -> usize {
        BE::gbfv_round_to_grid_tmp_bytes(self, n, grid)
    }

    fn gbfv_round_to_grid<D, A>(&self, res: &mut D, a: &A, grid: &GBFVGrid<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_round_to_grid(self, res, a, grid, scratch)
    }
}
