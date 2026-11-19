use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, prepared::GGLWEPreparedBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, SetGBFVInfos};

/// Backend contract of [`GBFVKeyswitchOps`](crate::api::GBFVKeyswitchOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVKeyswitchImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_keyswitch_into`] and [`Self::gbfv_keyswitch_assign`]; may
    /// report less than the reference, never less than the body takes.
    fn gbfv_keyswitch_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_keyswitch_into_reference`](crate::reference::keyswitch::GBFVKeyswitchReference::gbfv_keyswitch_into_reference)
    /// bit for bit, within [`Self::gbfv_keyswitch_tmp_bytes`].
    fn gbfv_keyswitch_into<D, A>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Reproduces
    /// [`gbfv_keyswitch_assign_reference`](crate::reference::keyswitch::GBFVKeyswitchReference::gbfv_keyswitch_assign_reference)
    /// bit for bit, within [`Self::gbfv_keyswitch_tmp_bytes`].
    fn gbfv_keyswitch_assign<D>(
        module: &Module<Self>,
        dst: &mut D,
        key: &GGLWEPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos;
}

/// Selects the reference implementation of `GBFVKeyswitchImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_keyswitch_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVKeyswitchImpl for $be {
            fn gbfv_keyswitch_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::keyswitch::GBFVKeyswitchReference::gbfv_keyswitch_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn gbfv_keyswitch_into<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self>,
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
                $crate::reference::keyswitch::GBFVKeyswitchReference::gbfv_keyswitch_into_reference(module, dst, a, key, scratch)
            }

            fn gbfv_keyswitch_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                key: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
            {
                $crate::reference::keyswitch::GBFVKeyswitchReference::gbfv_keyswitch_assign_reference(module, dst, key, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_keyswitch_reference_full;
