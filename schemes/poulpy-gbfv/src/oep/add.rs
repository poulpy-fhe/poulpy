use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextScaled, GBFVPlaintextScaledToBackendMut, GBFVPlaintextToBackendRef,
};

/// Backend contract of [`GBFVAddOps`](crate::api::GBFVAddOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVAddImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_add`], [`Self::gbfv_add_assign`],
    /// [`Self::gbfv_add_pt`] and [`Self::gbfv_add_pt_assign`] on a destination of the layout
    /// of `res_infos`; may report less than the reference, never less than the body takes.
    fn gbfv_add_tmp_bytes<R>(module: &Module<Self>, res_infos: &R) -> usize
    where
        R: GLWEInfos;

    /// Reproduces
    /// [`gbfv_add_reference`](crate::reference::add::GBFVAddReference::gbfv_add_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add<D, A, B>(module: &Module<Self>, res: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        B: GBFVCiphertextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_add_assign_reference`](crate::reference::add::GBFVAddReference::gbfv_add_assign_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_assign<D, A>(module: &Module<Self>, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_plaintext_scale`]; may report less than the reference,
    /// never less than the body takes.
    fn gbfv_plaintext_scale_tmp_bytes<P, M>(module: &Module<Self>, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reproduces
    /// [`gbfv_plaintext_scale_reference`](crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_reference)
    /// bit for bit, within [`Self::gbfv_plaintext_scale_tmp_bytes`].
    fn gbfv_plaintext_scale<R, P>(
        module: &Module<Self>,
        res: &mut R,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GBFVPlaintextScaledToBackendMut<Self>,
        P: GBFVPlaintextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_add_pt_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_pt<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_add_pt_assign_reference`](crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference)
    /// bit for bit, within [`Self::gbfv_add_tmp_bytes`].
    fn gbfv_add_pt_assign<D>(
        module: &Module<Self>,
        res: &mut D,
        pt: &GBFVPlaintextScaled<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>;
}

/// Selects the reference implementation of `GBFVAddImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_add_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVAddImpl for $be {
            fn gbfv_add_tmp_bytes<R>(module: &::poulpy_hal::layouts::Module<Self>, res_infos: &R) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_tmp_bytes_reference(module, res_infos)
            }

            fn gbfv_add<D, A, B>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                b: &B,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                B: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_reference(module, res, a, b, scratch)
            }

            fn gbfv_add_assign<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_assign_reference(module, res, a, scratch)
            }

            fn gbfv_plaintext_scale_tmp_bytes<P, M>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
                ptxt_mod_infos: &M,
            ) -> usize
            where
                P: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
            {
                $crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_tmp_bytes_reference(
                    module,
                    pt_infos,
                    ptxt_mod_infos,
                )
            }

            fn gbfv_plaintext_scale<R, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                R: $crate::layouts::GBFVPlaintextScaledToBackendMut<Self>,
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_plaintext_scale_reference(module, res, pt, ptxt_mod, scratch)
            }

            fn gbfv_add_pt<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                pt: &$crate::layouts::GBFVPlaintextScaled<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_reference(module, res, a, pt, scratch)
            }

            fn gbfv_add_pt_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                pt: &$crate::layouts::GBFVPlaintextScaled<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
            {
                $crate::reference::add::GBFVAddReference::gbfv_add_pt_assign_reference(module, res, pt, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_add_reference_full;
