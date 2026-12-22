use crate::CKKSResult as Result;
use poulpy_core::layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos, SetBSGSMeta};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{CKKSCtBounds, SetCKKSInfos, layouts::eval_mod::EvalMod};

/// Backend override hook for [`CKKSEvalModOps`](crate::api::CKKSEvalModOps).
///
/// Evaluation and scratch sizing are independently selected backend methods.
/// [`impl_ckks_eval_mod_reference_full`] wires both to the callable reference circuit.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSEvalModImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::ckks_eval_mod`]; may report less than the reference, never less than the body takes.
    /// Pass the `res`, `ct`, `params` and `tsk` the evaluation uses: EvalMod raises the input to the plan's
    /// `f_mod_log_delta` internally.
    fn ckks_eval_mod_tmp_bytes<R, C, P, F, T>(module: &Module<Self>, res: &R, ct: &C, params: &EvalMod<F, P>, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        C: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos;

    /// Reproduces
    /// [`ckks_eval_mod_reference`](crate::reference::eval_mod::CKKSEvalModReference::ckks_eval_mod_reference) bit
    /// for bit, within [`Self::ckks_eval_mod_tmp_bytes`]; free in kernels and scratch use.
    fn ckks_eval_mod<R, C, P, F, H>(
        module: &Module<Self>,
        res: &mut R,
        ct: &mut C,
        params: &EvalMod<F, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<Self, Rg> + GLWEToBackendRef<Self, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        C: GLWEToBackendMut<Self, Rg> + GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: IntPolyInfos + CKKSCtBounds + BSGSMeta + GLWEToBackendRef<Self, Rg>,
        H: GetTensorKey<Self, Rg>;
}

poulpy_core::reference_family! {
    /// Selects the reference implementation of `CKKSEvalModImpl` for `$be`.
    crate::impl_ckks_eval_mod_reference_full<Rg>
    [
        <ZnxWord = i64> + crate::oep::CKKSPolynomialEvaluationImpl<Rg> + crate::oep::CKKSAddImpl<Rg>
        + crate::oep::CKKSRoundImpl<Rg> + poulpy_core::oep::GLWECopyImpl<Rg> + poulpy_core::oep::GLWEMulPlainImpl<Rg>
        + poulpy_core::oep::GLWETensoringImpl<Rg> + poulpy_hal::oep::HalCnvImpl<Rg>
        + poulpy_hal::oep::HalVecZnxDftImpl + poulpy_hal::oep::HalVecZnxImpl
    ]
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSEvalModImpl<$ring> for $be {
            fn ckks_eval_mod_tmp_bytes<R, C, P, F, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &R,
                ct: &C,
                params: &$crate::layouts::eval_mod::EvalMod<F, P>,
                tsk: &T,
            ) -> usize
            where
                R: $crate::CKKSCtBounds,
                C: $crate::CKKSCtBounds,
                P: $crate::CKKSCtBounds + ::poulpy_core::layouts::BSGSMeta + ::poulpy_core::layouts::IntPolyInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::eval_mod::CKKSEvalModReference::<Self, $ring>::ckks_eval_mod_tmp_bytes_reference(
                    module, res, ct, params, tsk,
                )
            }
            fn ckks_eval_mod<R, C, P, F, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                ct: &mut C,
                params: &$crate::layouts::eval_mod::EvalMod<F, P>,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring>
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring>
                    + $crate::CKKSCtBounds
                    + $crate::SetCKKSInfos
                    + ::poulpy_core::layouts::SetBSGSMeta,
                C: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring>
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring>
                    + $crate::CKKSCtBounds,
                P: ::poulpy_core::layouts::IntPolyInfos
                    + $crate::CKKSCtBounds
                    + ::poulpy_core::layouts::BSGSMeta
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring>,
                H: ::poulpy_core::layouts::GetTensorKey<Self, $ring>,
            {
                $crate::reference::eval_mod::CKKSEvalModReference::<Self, $ring>::ckks_eval_mod_reference(
                    module, res, ct, params, tsk, scratch,
                )
            }
        }
    };
}
