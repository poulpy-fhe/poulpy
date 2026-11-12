use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextScaled, GBFVPlaintextToBackendRef, SetGBFVInfos};

/// Backend contract of [`GBFVAddOps`](crate::api::GBFVAddOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVAddImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_add_into`], [`Self::gbfv_add_assign`],
    /// [`Self::gbfv_add_pt_into`] and [`Self::gbfv_add_pt_assign`] on a destination of
    /// `res_size` limbs; may report less than the reference, never less than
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

    /// Scratch bound of [`Self::gbfv_plaintext_scale`]; may report less than the reference,
    /// never less than the body takes.
    fn gbfv_plaintext_scale_tmp_bytes<P>(
        module: &Module<Self>,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
    ) -> usize
    where
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_plaintext_scale_reference`](crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_reference)
    /// bit for bit, within [`Self::gbfv_plaintext_scale_tmp_bytes`].
    fn gbfv_plaintext_scale<P>(
        module: &Module<Self>,
        res: &mut GBFVPlaintextScaled<Self>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_add_pt_into_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_into_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_pt_into<D, A>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Reproduces
    /// [`gbfv_add_pt_assign_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_pt_assign<D>(
        module: &Module<Self>,
        dst: &mut D,
        pt: &GBFVPlaintextScaled<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos;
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

            fn gbfv_plaintext_scale_tmp_bytes<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
            ) -> usize
            where
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_tmp_bytes_reference(module, pt_infos, ptxt_mod)
            }

            fn gbfv_plaintext_scale<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVPlaintextScaled<Self>,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_reference(module, res, pt, ptxt_mod, scratch)
            }

            fn gbfv_add_pt_into<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                pt: &$crate::layouts::GBFVPlaintextScaled<Self>,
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
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_into_reference(module, dst, a, pt, scratch)
            }

            fn gbfv_add_pt_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                pt: &$crate::layouts::GBFVPlaintextScaled<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference(module, dst, pt, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_add_reference_full;
