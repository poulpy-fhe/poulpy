use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetTensorKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLeftOperandPreparedToBackendMut,
    GBFVLeftOperandPreparedToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextScaledToBackendRef, GBFVPlaintextToBackendRef, GBFVRightOperandPrepared,
};

/// Backend contract of [`GBFVMulOps`](crate::api::GBFVMulOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVMulImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_right_operand_prepare`]; may report less than the reference,
    /// never less than the body takes.
    fn gbfv_right_operand_prepare_tmp_bytes<P, M>(module: &Module<Self>, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reproduces
    /// [`gbfv_right_operand_prepare_reference`](crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_reference)
    /// bit for bit, within [`Self::gbfv_right_operand_prepare_tmp_bytes`].
    fn gbfv_right_operand_prepare<P>(
        module: &Module<Self>,
        res: &mut GBFVRightOperandPrepared<Self>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_right_operand_prepare_scaled`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_right_operand_prepare_scaled_tmp_bytes<M>(module: &Module<Self>, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reproduces
    /// [`gbfv_right_operand_prepare_scaled_reference`](crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_scaled_reference)
    /// bit for bit, within [`Self::gbfv_right_operand_prepare_scaled_tmp_bytes`].
    fn gbfv_right_operand_prepare_scaled<P>(
        module: &Module<Self>,
        res: &mut GBFVRightOperandPrepared<Self>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextScaledToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_mul_pt`] and [`Self::gbfv_mul_pt_assign`]; may
    /// report less than the reference, never less than the body takes.
    fn gbfv_mul_pt_tmp_bytes<R, A, P>(module: &Module<Self>, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mul_pt_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_pt_reference)
    /// bit for bit, within [`Self::gbfv_mul_pt_tmp_bytes`].
    fn gbfv_mul_pt<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        pt: &GBFVRightOperandPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;

    /// Reproduces
    /// [`gbfv_mul_pt_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_pt_assign_reference)
    /// bit for bit, within [`Self::gbfv_mul_pt_tmp_bytes`].
    fn gbfv_mul_pt_assign<D>(
        module: &Module<Self>,
        res: &mut D,
        pt: &GBFVRightOperandPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>;

    /// Scratch bound of [`Self::gbfv_mul`] and [`Self::gbfv_mul_assign`]; may report less
    /// than the reference, never less than the body takes.
    fn gbfv_mul_tmp_bytes<R, A, B, M, T>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_mul_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_reference)
    /// bit for bit, within [`Self::gbfv_mul_tmp_bytes`].
    fn gbfv_mul<D, A, B, H>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        B: GBFVCiphertextToBackendRef<Self>,
        H: GetTensorKey<Self>;

    /// Reproduces
    /// [`gbfv_mul_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_assign_reference)
    /// bit for bit, within [`Self::gbfv_mul_tmp_bytes`].
    fn gbfv_mul_assign<D, A, H>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        H: GetTensorKey<Self>;

    /// Scratch bound of [`Self::gbfv_square`] and [`Self::gbfv_square_assign`]; may report less than
    /// the reference, never less than the body takes.
    fn gbfv_square_tmp_bytes<R, A, M, T>(module: &Module<Self>, res_infos: &R, a_infos: &A, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_square_reference`](crate::reference::mul::GBFVMulReference::gbfv_square_reference)
    /// bit for bit, within its scratch query.
    fn gbfv_square<D, A, H>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        H: GetTensorKey<Self>;

    /// Reproduces
    /// [`gbfv_square_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_square_assign_reference)
    /// bit for bit, within its scratch query.
    fn gbfv_square_assign<D, H>(
        module: &Module<Self>,
        res: &mut D,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        H: GetTensorKey<Self>;

    /// Scratch bound of [`Self::gbfv_left_operand_prepare`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_left_operand_prepare_tmp_bytes<C, M>(module: &Module<Self>, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reproduces
    /// [`gbfv_left_operand_prepare_reference`](crate::reference::mul::GBFVMulReference::gbfv_left_operand_prepare_reference)
    /// bit for bit, within its scratch query.
    fn gbfv_left_operand_prepare<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GBFVLeftOperandPreparedToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_mul_prepared`] and [`Self::gbfv_mul_prepared_assign`]; may report less than
    /// the reference, never less than the body takes.
    fn gbfv_mul_prepared_tmp_bytes<R, A, B, M, T>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_mul_prepared_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_prepared_reference)
    /// bit for bit, within its scratch query.
    fn gbfv_mul_prepared<D, A, B, H>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        B: GBFVLeftOperandPreparedToBackendRef<Self>,
        H: GetTensorKey<Self>;

    /// Reproduces
    /// [`gbfv_mul_prepared_assign_reference`](crate::reference::mul::GBFVMulReference::gbfv_mul_prepared_assign_reference)
    /// bit for bit, within its scratch query.
    fn gbfv_mul_prepared_assign<D, B, H>(
        module: &Module<Self>,
        res: &mut D,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        B: GBFVLeftOperandPreparedToBackendRef<Self>,
        H: GetTensorKey<Self>;
}

/// Selects the reference implementation of `GBFVMulImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_mul_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVMulImpl for $be {
            fn gbfv_right_operand_prepare_tmp_bytes<P, M>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
                ptxt_mod_infos: &M,
            ) -> usize
            where
                P: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_tmp_bytes_reference(
                    module,
                    pt_infos,
                    ptxt_mod_infos,
                )
            }

            fn gbfv_right_operand_prepare<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVRightOperandPrepared<Self>,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_reference(module, res, pt, ptxt_mod, scratch)
            }

            fn gbfv_right_operand_prepare_scaled_tmp_bytes<M>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ptxt_mod_infos: &M,
            ) -> usize
            where
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_scaled_tmp_bytes_reference(
                    module,
                    ptxt_mod_infos,
                )
            }

            fn gbfv_right_operand_prepare_scaled<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVRightOperandPrepared<Self>,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextScaledToBackendRef<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_right_operand_prepare_scaled_reference(
                    module, res, pt, ptxt_mod, scratch,
                )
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

            fn gbfv_mul_pt<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                pt: &$crate::layouts::GBFVRightOperandPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_pt_reference(module, res, a, pt, scratch)
            }

            fn gbfv_mul_pt_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                pt: &$crate::layouts::GBFVRightOperandPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_pt_assign_reference(module, res, pt, scratch)
            }

            fn gbfv_mul_tmp_bytes<R, A, B, M, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                b_infos: &B,
                ptxt_mod_infos: &M,
                tsk: &T,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    b_infos,
                    ptxt_mod_infos,
                    tsk,
                )
            }

            fn gbfv_mul<D, A, B, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                b: &B,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                B: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_reference(module, res, a, b, ptxt_mod, tsk, scratch)
            }

            fn gbfv_mul_assign<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_assign_reference(module, res, a, ptxt_mod, tsk, scratch)
            }

            fn gbfv_square_tmp_bytes<R, A, M, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                ptxt_mod_infos: &M,
                tsk: &T,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_square_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    ptxt_mod_infos,
                    tsk,
                )
            }

            fn gbfv_square<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_square_reference(module, res, a, ptxt_mod, tsk, scratch)
            }

            fn gbfv_square_assign<D, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_square_assign_reference(module, res, ptxt_mod, tsk, scratch)
            }

            fn gbfv_left_operand_prepare_tmp_bytes<C, M>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct_infos: &C,
                ptxt_mod_infos: &M,
            ) -> usize
            where
                C: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_left_operand_prepare_tmp_bytes_reference(
                    module,
                    ct_infos,
                    ptxt_mod_infos,
                )
            }

            fn gbfv_left_operand_prepare<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                a: &A,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                R: $crate::layouts::GBFVLeftOperandPreparedToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_left_operand_prepare_reference(module, res, a, ptxt_mod, scratch)
            }

            fn gbfv_mul_prepared_tmp_bytes<R, A, B, M, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                b_infos: &B,
                ptxt_mod_infos: &M,
                tsk: &T,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_prepared_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    b_infos,
                    ptxt_mod_infos,
                    tsk,
                )
            }

            fn gbfv_mul_prepared<D, A, B, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                b: &B,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                B: $crate::layouts::GBFVLeftOperandPreparedToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_prepared_reference(module, res, a, b, tsk, scratch)
            }

            fn gbfv_mul_prepared_assign<D, B, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                b: &B,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                B: $crate::layouts::GBFVLeftOperandPreparedToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::mul::GBFVMulReference::gbfv_mul_prepared_assign_reference(module, res, b, tsk, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mul_reference_full;
