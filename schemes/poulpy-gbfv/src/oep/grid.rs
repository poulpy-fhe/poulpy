use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid};

/// Backend contract of [`GBFVGridOps`](crate::api::GBFVGridOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVGridImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_round_to_grid`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_round_to_grid_tmp_bytes<R, A>(module: &Module<Self>, res_infos: &R, a_infos: &A, grid: &GBFVGrid<Self>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_round_to_grid_reference`](crate::reference::grid::GBFVGridReference::gbfv_round_to_grid_reference)
    /// bit for bit, within [`Self::gbfv_round_to_grid_tmp_bytes`].
    fn gbfv_round_to_grid<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        grid: &GBFVGrid<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVGridImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_grid_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVGridImpl for $be {
            fn gbfv_round_to_grid_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                grid: &$crate::layouts::GBFVGrid<Self>,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::grid::GBFVGridReference::gbfv_round_to_grid_tmp_bytes_reference(
                    module, res_infos, a_infos, grid,
                )
            }

            fn gbfv_round_to_grid<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                grid: &$crate::layouts::GBFVGrid<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::grid::GBFVGridReference::gbfv_round_to_grid_reference(module, res, a, grid, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_grid_reference_full;
