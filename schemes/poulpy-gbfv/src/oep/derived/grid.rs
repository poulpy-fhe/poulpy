//! The rounding to a grid validates its operands, runs the selected hook under the grid's plan
//! and records the metadata of the destination.

use anyhow::Result;
use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid,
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
    res: &mut D,
    a: &A,
    grid: &GBFVGrid<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVGridImpl,
    D: GBFVCiphertextToBackendMut<BE>,
    A: GBFVCiphertextToBackendRef<BE>,
{
    const OP: &str = "gbfv_round_to_grid";
    check_grid_operands::<BE, _, _>(OP, module.n(), &*res, a)?;
    check_scratch(
        OP,
        BE::gbfv_round_to_grid_tmp_bytes(module, res.n().as_usize(), grid),
        scratch.available(),
    )?;
    {
        let a = GLWEToBackendRef::<BE>::to_backend_ref(a);
        let mut res = GLWEToBackendMut::<BE>::to_backend_mut(res);
        BE::gbfv_round_to_grid_with_plan(module, grid.plan(), &mut res, &a, scratch);
    }
    GLWEToBackendMut::<BE>::set_canonical(res, true);
    res.set_noise(None);
    res.set_ptxt_mod(grid.modulus().clone());
    Ok(())
}
