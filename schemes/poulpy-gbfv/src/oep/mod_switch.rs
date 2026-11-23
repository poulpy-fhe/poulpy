use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, SetK, TorusPrecision};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, SetGBFVInfos};

/// Backend contract of [`GBFVModSwitchOps`](crate::api::GBFVModSwitchOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVModSwitchImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_mod_switch_into`] and [`Self::gbfv_mod_switch_assign`];
    /// may report less than the reference, never less than the body takes.
    fn gbfv_mod_switch_tmp_bytes<R, A>(module: &Module<Self>, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_switch_into_reference`](crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_into_reference)
    /// bit for bit, within [`Self::gbfv_mod_switch_tmp_bytes`].
    fn gbfv_mod_switch_into<D, A>(module: &Module<Self>, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Reproduces
    /// [`gbfv_mod_switch_assign_reference`](crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_assign_reference)
    /// bit for bit, within [`Self::gbfv_mod_switch_tmp_bytes`].
    fn gbfv_mod_switch_assign<D>(
        module: &Module<Self>,
        dst: &mut D,
        k: TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + SetGBFVInfos + SetK;
}

/// Selects the reference implementation of `GBFVModSwitchImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_mod_switch_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVModSwitchImpl for $be {
            fn gbfv_mod_switch_tmp_bytes<R, A>(module: &::poulpy_hal::layouts::Module<Self>, res_infos: &R, a_infos: &A) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_tmp_bytes_reference(
                    module, res_infos, a_infos,
                )
            }

            fn gbfv_mod_switch_into<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
            {
                $crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_into_reference(module, dst, a, scratch)
            }

            fn gbfv_mod_switch_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                k: ::poulpy_core::layouts::TorusPrecision,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos
                    + ::poulpy_core::layouts::SetK,
            {
                $crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_assign_reference(module, dst, k, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mod_switch_reference_full;
