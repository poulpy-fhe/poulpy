use anyhow::Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, SetGBFVInfos};

/// Backend contract of [`GBFVScaledTraceOps`](crate::api::GBFVScaledTraceOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVScaledTraceImpl: Backend<ZnxWord = i64> {
    /// Reproduces
    /// [`gbfv_scaled_trace_galois_elements_reference`](crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_galois_elements_reference).
    fn gbfv_scaled_trace_galois_elements(module: &Module<Self>, n: Degree, subring_n: Degree) -> Vec<i64>;

    /// Scratch bound of [`Self::gbfv_scaled_trace`] and [`Self::gbfv_scaled_trace_assign`]; may
    /// report less than the reference, never less than the body takes.
    fn gbfv_scaled_trace_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_scaled_trace_reference`](crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_reference)
    /// bit for bit, within [`Self::gbfv_scaled_trace_tmp_bytes`].
    fn gbfv_scaled_trace<D, A, H>(
        module: &Module<Self>,
        subring_n: Degree,
        dst: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<Self>;

    /// Reproduces
    /// [`gbfv_scaled_trace_assign_reference`](crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_assign_reference)
    /// bit for bit, within [`Self::gbfv_scaled_trace_tmp_bytes`].
    fn gbfv_scaled_trace_assign<D, H>(
        module: &Module<Self>,
        subring_n: Degree,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<Self>;
}

/// Selects the reference implementation of `GBFVScaledTraceImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_scaled_trace_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVScaledTraceImpl for $be {
            fn gbfv_scaled_trace_galois_elements(
                module: &::poulpy_hal::layouts::Module<Self>,
                n: ::poulpy_core::layouts::Degree,
                subring_n: ::poulpy_core::layouts::Degree,
            ) -> Vec<i64> {
                $crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_galois_elements_reference(
                    module, n, subring_n,
                )
            }

            fn gbfv_scaled_trace_tmp_bytes<R, A, K>(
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
                $crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn gbfv_scaled_trace<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                subring_n: ::poulpy_core::layouts::Degree,
                dst: &mut D,
                a: &A,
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
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self>,
            {
                $crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_reference(
                    module, subring_n, dst, a, keys, scratch,
                )
            }

            fn gbfv_scaled_trace_assign<D, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                subring_n: ::poulpy_core::layouts::Degree,
                dst: &mut D,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self>,
            {
                $crate::reference::scaled_trace::GBFVScaledTraceReference::gbfv_scaled_trace_assign_reference(
                    module, subring_n, dst, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_scaled_trace_reference_full;
