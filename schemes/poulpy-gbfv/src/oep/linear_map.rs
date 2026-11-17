use anyhow::Result;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, SetGBFVInfos};

/// Backend contract of [`GBFVLinearMapOps`](crate::api::GBFVLinearMapOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVLinearMapImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_linear_map_prepare_host`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_linear_map_prepare_host_tmp_bytes(module: &Module<Self>, map: &GBFVLinearMap, base2k: Base2K) -> usize;

    /// Reproduces
    /// [`gbfv_linear_map_prepare_host_reference`](crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_prepare_host_reference)
    /// bit for bit, within [`Self::gbfv_linear_map_prepare_host_tmp_bytes`].
    fn gbfv_linear_map_prepare_host(
        module: &Module<Self>,
        map: &GBFVLinearMap,
        base2k: Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<GBFVLinearMapPrepared<Self>>;

    /// Scratch bound of [`Self::gbfv_linear_map_apply_into`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_linear_map_apply_tmp_bytes<R, A, K>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearMapPrepared<Self>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_linear_map_apply_into_reference`](crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_apply_into_reference)
    /// bit for bit, within [`Self::gbfv_linear_map_apply_tmp_bytes`].
    fn gbfv_linear_map_apply_into<D, A, H>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearMapPrepared<Self>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<Self> + GetTensorKey<Self>;
}

/// Selects the reference implementation of `GBFVLinearMapImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_linear_map_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVLinearMapImpl for $be {
            fn gbfv_linear_map_prepare_host_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                map: &$crate::layouts::GBFVLinearMap,
                base2k: ::poulpy_core::layouts::Base2K,
            ) -> usize {
                $crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_prepare_host_tmp_bytes_reference(
                    module, map, base2k,
                )
            }

            fn gbfv_linear_map_prepare_host(
                module: &::poulpy_hal::layouts::Module<Self>,
                map: &$crate::layouts::GBFVLinearMap,
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<$crate::layouts::GBFVLinearMapPrepared<Self>> {
                $crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_prepare_host_reference(
                    module, map, base2k, scratch,
                )
            }

            fn gbfv_linear_map_apply_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                map: &$crate::layouts::GBFVLinearMapPrepared<Self>,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_apply_tmp_bytes_reference(
                    module, res_infos, a_infos, map, key_infos,
                )
            }

            fn gbfv_linear_map_apply_into<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                map: &$crate::layouts::GBFVLinearMapPrepared<Self>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self> + ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::linear_map::GBFVLinearMapReference::gbfv_linear_map_apply_into_reference(
                    module, dst, a, map, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_linear_map_reference_full;
