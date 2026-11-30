use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, SetK, TorusPrecision};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef};

/// Backend contract of [`GBFVModSwitchOps`](crate::api::GBFVModSwitchOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVModSwitchImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_mod_switch`] and [`Self::gbfv_mod_switch_assign`], the
    /// latter for `res_infos` the layout of `res` at the precision `k` and `a_infos` the layout of
    /// `res`; may report less than the reference, never less than the body takes.
    fn gbfv_mod_switch_tmp_bytes<R, A>(module: &Module<Self>, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_switch_reference`](crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_reference)
    /// bit for bit, within [`Self::gbfv_mod_switch_tmp_bytes`].
    fn gbfv_mod_switch<D, A>(module: &Module<Self>, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_mod_switch_assign_reference`](crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_assign_reference)
    /// bit for bit, within [`Self::gbfv_mod_switch_tmp_bytes`].
    fn gbfv_mod_switch_assign<D>(
        module: &Module<Self>,
        res: &mut D,
        k: TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self> + SetK;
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

            fn gbfv_mod_switch<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_reference(module, res, a, scratch)
            }

            fn gbfv_mod_switch_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                k: ::poulpy_core::layouts::TorusPrecision,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self> + ::poulpy_core::layouts::SetK,
            {
                $crate::reference::mod_switch::GBFVModSwitchReference::gbfv_mod_switch_assign_reference(module, res, k, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mod_switch_reference_full;
