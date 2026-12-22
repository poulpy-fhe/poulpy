use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVRaisePtxtModPrepared};

/// Backend contract of [`GBFVRaisePtxtModOps`](crate::api::GBFVRaisePtxtModOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVRaisePtxtModImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_raise_ptxt_mod`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_raise_ptxt_mod_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        raise: &GBFVRaisePtxtModPrepared<Self>,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_raise_ptxt_mod_reference`](crate::reference::raise_ptxt_mod::GBFVRaisePtxtModReference::gbfv_raise_ptxt_mod_reference)
    /// bit for bit, within [`Self::gbfv_raise_ptxt_mod_tmp_bytes`].
    fn gbfv_raise_ptxt_mod<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        raise: &GBFVRaisePtxtModPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVRaisePtxtModImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_raise_ptxt_mod_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVRaisePtxtModImpl for $be {
            fn gbfv_raise_ptxt_mod_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                raise: &$crate::layouts::GBFVRaisePtxtModPrepared<Self>,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::raise_ptxt_mod::GBFVRaisePtxtModReference::gbfv_raise_ptxt_mod_tmp_bytes_reference(
                    module, res_infos, a_infos, raise,
                )
            }

            fn gbfv_raise_ptxt_mod<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                raise: &$crate::layouts::GBFVRaisePtxtModPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::raise_ptxt_mod::GBFVRaisePtxtModReference::gbfv_raise_ptxt_mod_reference(
                    module, res, a, raise, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_raise_ptxt_mod_reference_full;
