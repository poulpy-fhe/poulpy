use crate::{CKKSCtBounds, CKKSResult, SetCKKSInfos, polynomial::EncodedFactoredPolynomial};
use poulpy_core::layouts::{GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};
/// Backend contract for [`CKKSFactoredPolynomialEvaluationOps`](crate::api::CKKSFactoredPolynomialEvaluationOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSFactoredPolynomialEvaluationImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::ckks_eval_poly_factored`]: `ckks_eval_poly_factored_tmp_bytes_reference`, the
    /// simultaneously live intermediate ciphertexts and the largest selected operation, for the reference body; an
    /// override reports any bound that covers its own body.
    fn ckks_eval_poly_factored_tmp_bytes<R, A, P, T>(
        module: &Module<Self>,
        res: &R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &T,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSCtBounds + IntPolyInfos,
        T: GGLWEInfos;
    /// Reproduces `ckks_eval_poly_factored_reference` bit for bit: evaluates the program on its ordered inputs after the
    /// refusals the API documents, the arena checked against [`Self::ckks_eval_poly_factored_tmp_bytes`], its scratch
    /// bound. Coefficient plaintexts stay on the backend. An override keeps the values, metadata and refusals.
    fn ckks_eval_poly_factored<R, A, P, H>(
        module: &Module<Self>,
        res: &mut R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        R: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<Self, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<Self, Rg>;
}

poulpy_core::reference_family! {
    /// Selects the reference factored polynomial evaluator on one or both rings.
    crate::impl_ckks_factored_polynomial_evaluation_reference_full<Rg>
    [
        <ZnxWord = i64> + crate::oep::CKKSPow2Impl<Rg> + crate::oep::CKKSCopyImpl<Rg>
        + poulpy_core::oep::GLWENormalizeImpl<Rg> + poulpy_core::oep::GLWEZeroImpl<Rg> + crate::oep::CKKSSubImpl<Rg>
        + crate::oep::CKKSAddImpl<Rg> + crate::oep::CKKSMulImpl<Rg> + crate::oep::CKKSRoundImpl<Rg>
        + poulpy_core::oep::GLWEMulPlainImpl<Rg> + poulpy_hal::oep::HalCnvImpl<Rg> + crate::oep::CKKSDotProductImpl<Rg>
    ]
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        const _: () = {
            use $crate::{CKKSCtBounds, CKKSResult, SetCKKSInfos, polynomial::EncodedFactoredPolynomial};
            use ::poulpy_core::layouts::{GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos};
            use ::poulpy_hal::layouts::{Module, ScratchArena};

            unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSFactoredPolynomialEvaluationImpl<$ring> for $be {
                fn ckks_eval_poly_factored_tmp_bytes<R, A, P, T>(
                    module: &Module<Self>,
                    res: &R,
                    a: &[&A],
                    poly: &EncodedFactoredPolynomial<'_, P>,
                    tsk: &T,
                ) -> usize
                where
                    R: CKKSCtBounds,
                    A: CKKSCtBounds,
                    P: CKKSCtBounds + IntPolyInfos,
                    T: GGLWEInfos,
                {
                    $crate::reference::CKKSFactoredPolynomialEvaluationReference::<Self, $ring>::ckks_eval_poly_factored_tmp_bytes_reference(module, res, a, poly, tsk)
                }

                fn ckks_eval_poly_factored<R, A, P, H>(
                    module: &Module<Self>,
                    res: &mut R,
                    a: &[&A],
                    poly: &EncodedFactoredPolynomial<'_, P>,
                    tsk: &H,
                    scratch: &mut ScratchArena<'_, Self>,
                ) -> CKKSResult<()>
                where
                    R: GLWEToBackendMut<Self, $ring> + CKKSCtBounds + SetCKKSInfos,
                    A: GLWEToBackendRef<Self, $ring> + CKKSCtBounds,
                    P: GLWEToBackendRef<Self, $ring> + CKKSCtBounds + IntPolyInfos,
                    H: GetTensorKey<Self, $ring>,
                {
                    $crate::reference::CKKSFactoredPolynomialEvaluationReference::<Self, $ring>::ckks_eval_poly_factored_reference(module, res, a, poly, tsk, scratch)
                }
            }
        };
    };
}
