//! The rounding to a grid validates its operands, runs the selected hook under the grid's plan
//! and records the metadata of the destination.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    layouts::{
        GBFVGrid, GBFVInfos, SetGBFVInfos,
        validation::{check_grid_operands, check_scratch},
    },
    oep::GBFVGridImpl,
};

pub(crate) fn gbfv_round_to_grid_tmp_bytes_derived<BE: GBFVGridImpl>(
    module: &Module<BE>,
    n: usize,
    grid: &GBFVGrid<BE>,
) -> usize {
    BE::gbfv_round_to_grid_with_plan_tmp_bytes(module, n, grid.plan())
}

pub(crate) fn gbfv_round_to_grid_derived<BE, D, A>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut D,
    a: &A,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVGridImpl,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
{
    const OP: &str = "gbfv_round_to_grid";
    check_grid_operands(OP, module.n(), &*dst, a)?;
    check_scratch(
        OP,
        BE::gbfv_round_to_grid_tmp_bytes(module, dst.n().as_usize(), grid),
        scratch.available(),
    )?;
    {
        let a = GLWEToBackendRef::<BE>::to_backend_ref(a);
        let mut res = GLWEToBackendMut::<BE>::to_backend_mut(dst);
        BE::gbfv_round_to_grid_with_plan(module, grid.plan(), &mut res, &a, scratch);
    }
    GLWEToBackendMut::<BE>::set_canonical(dst, true);
    dst.set_noise(None);
    dst.set_ptxt_mod(grid.modulus().clone());
    Ok(())
}
