use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, SetGBFVInfos};

/// Backend contract of [`GBFVAutomorphismOps`](crate::api::GBFVAutomorphismOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVAutomorphismImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_automorphism_into`] and [`Self::gbfv_automorphism_assign`];
    /// may report less than the reference, never less than the body takes.
    fn gbfv_automorphism_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_automorphism_into_reference`](crate::reference::automorphism::GBFVAutomorphismReference::gbfv_automorphism_into_reference)
    /// bit for bit, within [`Self::gbfv_automorphism_tmp_bytes`].
    fn gbfv_automorphism_into<D, A, H>(
        module: &Module<Self>,
        galois: i64,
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
    /// [`gbfv_automorphism_assign_reference`](crate::reference::automorphism::GBFVAutomorphismReference::gbfv_automorphism_assign_reference)
    /// bit for bit, within [`Self::gbfv_automorphism_tmp_bytes`].
    fn gbfv_automorphism_assign<D, H>(
        module: &Module<Self>,
        galois: i64,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<Self>;
}

/// Selects the reference implementation of `GBFVAutomorphismImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_automorphism_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVAutomorphismImpl for $be {
            fn gbfv_automorphism_tmp_bytes<R, A, K>(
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
                $crate::reference::automorphism::GBFVAutomorphismReference::gbfv_automorphism_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn gbfv_automorphism_into<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                galois: i64,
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
                $crate::reference::automorphism::GBFVAutomorphismReference::gbfv_automorphism_into_reference(
                    module, galois, dst, a, keys, scratch,
                )
            }

            fn gbfv_automorphism_assign<D, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                galois: i64,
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
                $crate::reference::automorphism::GBFVAutomorphismReference::gbfv_automorphism_assign_reference(
                    module, galois, dst, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_automorphism_reference_full;
