use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared};

/// Backend contract of [`GBFVModRaiseOps`](crate::api::GBFVModRaiseOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVModRaiseImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_mod_raise`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_mod_raise_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_raise_reference`](crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_reference)
    /// bit for bit, within [`Self::gbfv_mod_raise_tmp_bytes`].
    fn gbfv_mod_raise<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVModRaiseImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_mod_raise_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVModRaiseImpl for $be {
            fn gbfv_mod_raise_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_tmp_bytes_reference(
                    module, res_infos, a_infos, mod_raise,
                )
            }

            fn gbfv_mod_raise<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_reference(module, res, a, mod_raise, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mod_raise_reference_full;
