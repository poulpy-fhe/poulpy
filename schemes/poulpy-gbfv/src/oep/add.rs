use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos};

/// Backend contract of [`GBFVAddOps`](crate::api::GBFVAddOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVAddImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_add_into`] and [`Self::gbfv_add_assign`] on a
    /// destination of `res_size` limbs; may report less than the reference, never less than
    /// the body takes.
    fn gbfv_add_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize;

    /// Reproduces
    /// [`gbfv_add_into_reference`](crate::reference::add::GBFVAddReference::gbfv_add_into_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_into<D, A, B>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        b: &B,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Reproduces
    /// [`gbfv_add_assign_reference`](crate::reference::add::GBFVAddReference::gbfv_add_assign_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_assign<D, A>(module: &Module<Self>, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Scratch bound of [`Self::gbfv_add_pt_into`] and [`Self::gbfv_add_pt_assign`]; may
    /// report less than the reference, never less than the body takes.
    fn gbfv_add_pt_tmp_bytes<C, P>(
        module: &Module<Self>,
        ct_infos: &C,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
    ) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_add_pt_into_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_into_reference)
    /// bit for bit, within [`Self::gbfv_add_pt_tmp_bytes`].
    fn gbfv_add_pt_into<D, A, P>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        P: GBFVPlaintextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_add_pt_assign_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference)
    /// bit for bit, within [`Self::gbfv_add_pt_tmp_bytes`].
    fn gbfv_add_pt_assign<D, P>(
        module: &Module<Self>,
        dst: &mut D,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVAddImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_add_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVAddImpl for $be {
            fn gbfv_add_tmp_bytes(module: &::poulpy_hal::layouts::Module<Self>, res_size: usize) -> usize {
                $crate::reference::add::GBFVAddReference::gbfv_add_tmp_bytes_reference(module, res_size)
            }

            fn gbfv_add_into<D, A, B>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                b: &B,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_into_reference(module, dst, a, b, scratch)
            }

            fn gbfv_add_assign<D, A>(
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
                $crate::reference::add::GBFVAddReference::gbfv_add_assign_reference(module, dst, a, scratch)
            }

            fn gbfv_add_pt_tmp_bytes<C, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct_infos: &C,
                pt_infos: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
            ) -> usize
            where
                C: ::poulpy_core::layouts::GLWEInfos,
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_tmp_bytes_reference(module, ct_infos, pt_infos, ptxt_mod)
            }

            fn gbfv_add_pt_into<D, A, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_into_reference(module, dst, a, pt, ptxt_mod, scratch)
            }

            fn gbfv_add_pt_assign<D, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference(module, dst, pt, ptxt_mod, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_add_reference_full;
