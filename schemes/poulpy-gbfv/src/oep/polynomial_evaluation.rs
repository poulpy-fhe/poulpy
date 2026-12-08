use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetTensorKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextToBackendRef, GBFVPolynomialPrepared,
};

/// Backend contract of [`GBFVPolynomialEvaluationOps`](crate::api::GBFVPolynomialEvaluationOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVPolynomialEvaluationImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_polynomial_prepare_host`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(module: &Module<Self>, coeffs: &[IBig], ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reproduces
    /// [`gbfv_polynomial_prepare_host_reference`](crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_prepare_host_reference)
    /// bit for bit, within [`Self::gbfv_polynomial_prepare_host_tmp_bytes`].
    fn gbfv_polynomial_prepare_host<P>(
        module: &Module<Self>,
        res: &mut GBFVPolynomialPrepared<Self>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<Self>;

    /// Scratch bound of [`Self::gbfv_polynomial_eval`]; may report less than the reference,
    /// never less than the body takes.
    fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_polynomial_eval_reference`](crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_eval_reference)
    /// bit for bit, within [`Self::gbfv_polynomial_eval_tmp_bytes`].
    fn gbfv_polynomial_eval<D, A, H>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        H: GetTensorKey<Self> + GGLWEInfos;
}

/// Selects the reference implementation of `GBFVPolynomialEvaluationImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_polynomial_evaluation_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVPolynomialEvaluationImpl for $be {
            fn gbfv_polynomial_prepare_host_tmp_bytes<M>(
                module: &::poulpy_hal::layouts::Module<Self>,
                coeffs: &[$crate::__private::dashu_int::IBig],
                ptxt_mod_infos: &M,
            ) -> usize
            where
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
            {
                $crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_prepare_host_tmp_bytes_reference(
                    module,
                    coeffs,
                    ptxt_mod_infos,
                )
            }

            fn gbfv_polynomial_prepare_host<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVPolynomialPrepared<Self>,
                coeffs: &[$crate::__private::dashu_int::IBig],
                el: Option<&P>,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
            {
                $crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_prepare_host_reference(
                    module, res, coeffs, el, ptxt_mod, scratch,
                )
            }

            fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                poly: &$crate::layouts::GBFVPolynomialPrepared<Self>,
                ptxt_mod_infos: &M,
                tsk: &T,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                M: $crate::layouts::GBFVPlaintextModulusPreparedInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_eval_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    poly,
                    ptxt_mod_infos,
                    tsk,
                )
            }

            fn gbfv_polynomial_eval<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                poly: &$crate::layouts::GBFVPolynomialPrepared<Self>,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetTensorKey<Self> + ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::polynomial_evaluation::GBFVPolynomialEvaluationReference::gbfv_polynomial_eval_reference(
                    module, res, a, poly, ptxt_mod, tsk, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_polynomial_evaluation_reference_full;
