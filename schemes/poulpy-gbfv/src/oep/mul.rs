use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos};

/// Backend contract of [`GBFVMulOps`](crate::api::GBFVMulOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVMulImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_plaintext_prepare`]; may report less than the reference,
    /// never less than the body takes.
    fn gbfv_plaintext_prepare_tmp_bytes<P>(
        module: &Module<Self>,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
    ) -> usize
    where
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_plaintext_prepare_reference`](crate::reference::mul::GBFVMulReference::gbfv_plaintext_prepare_reference)
    /// bit for bit, within [`Self::gbfv_plaintext_prepare_tmp_bytes`].
    fn gbfv_plaintext_prepare<P>(
        module: &Module<Self>,
        res: &mut GBFVPlaintextPrepared<Self>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_mul_pt_into`] and [`Self::gbfv_mul_pt_assign`]; may
    /// report less than the reference, never less than the body takes.
    fn gbfv_mul_pt_tmp_bytes<R, A, P>(module: &Module<Self>, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mul_pt_into_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_pt_into_reference)
    /// bit for bit, within [`Self::gbfv_mul_pt_tmp_bytes`].
    fn gbfv_mul_pt_into<D, A>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos;

    /// Reproduces
    /// [`gbfv_mul_pt_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_pt_assign_reference)
    /// bit for bit, within [`Self::gbfv_mul_pt_tmp_bytes`].
    fn gbfv_mul_pt_assign<D>(
        module: &Module<Self>,
        dst: &mut D,
        pt: &GBFVPlaintextPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos;

    /// Scratch bound of [`Self::gbfv_mul_into`] and [`Self::gbfv_mul_assign`]; may report less
    /// than the reference, never less than the body takes.
    fn gbfv_mul_tmp_bytes<R, A, B, T>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_mul_into_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_into_reference)
    /// bit for bit, within [`Self::gbfv_mul_tmp_bytes`].
    fn gbfv_mul_into<D, A, B, H>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<Self>;

    /// Reproduces
    /// [`gbfv_mul_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_assign_reference)
    /// bit for bit, within [`Self::gbfv_mul_tmp_bytes`].
    fn gbfv_mul_assign<D, A, H>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<Self>;
}

/// Selects the reference implementation of `GBFVMulImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_mul_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVMulImpl for $be {
            fn gbfv_plaintext_prepare_tmp_bytes<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
            ) -> usize
            where
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_plaintext_prepare_tmp_bytes_reference(module, pt_infos, ptxt_mod)
            }

            fn gbfv_plaintext_prepare<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVPlaintextPrepared<Self>,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_plaintext_prepare_reference(module, res, pt, ptxt_mod, scratch)
            }

            fn gbfv_mul_pt_tmp_bytes<R, A, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                pt_infos: &P,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_pt_tmp_bytes_reference(module, res_infos, a_infos, pt_infos)
            }

            fn gbfv_mul_pt_into<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                pt: &$crate::layouts::GBFVPlaintextPrepared<Self>,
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
                $crate::reference::mul::GBFVMulReference::gbfv_mul_pt_into_reference(module, dst, a, pt, scratch)
            }

            fn gbfv_mul_pt_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                pt: &$crate::layouts::GBFVPlaintextPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_pt_assign_reference(module, dst, pt, scratch)
            }

            fn gbfv_mul_tmp_bytes<R, A, B, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                b_infos: &B,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &T,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_tmp_bytes_reference(
                    module, res_infos, a_infos, b_infos, ptxt_mod, tsk,
                )
            }

            fn gbfv_mul_into<D, A, B, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                b: &B,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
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
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_into_reference(module, dst, a, b, ptxt_mod, tsk, scratch)
            }

            fn gbfv_mul_assign<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_assign_reference(module, dst, a, ptxt_mod, tsk, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mul_reference_full;
