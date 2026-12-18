use crate::CKKSResult as Result;
use poulpy_core::layouts::{GGLWEInfos, GetTensorKey};
use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef, SetBSGSMeta};

use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds, SetCKKSInfos,
    api::{BSGSPolynomialInfos, PowerBasisHelper},
};

/// Backend contract of [`CKKSPolynomialEvaluationOps`](crate::api::CKKSPolynomialEvaluationOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSPolynomialEvaluationImpl<Rg: Ring = Standard>:
    Backend
    + super::CKKSFactoredPolynomialEvaluationImpl<Rg>
    + super::CKKSCopyImpl<Rg>
    + super::CKKSMulImpl<Rg>
    + super::CKKSPow2Impl<Rg>
    + super::CKKSSubImpl<Rg>
    + poulpy_core::oep::GLWENormalizeImpl<Rg>
{
    /// Default body: `ckks_eval_poly_from_power_basis_tmp_bytes_derived`, the larger, over the
    /// unfolded and folded programs `poly` carries, of `ckks_eval_poly_factored_tmp_bytes` of the program bound to the
    /// baby steps with `x` as its one input. An override reports any bound that covers its body.
    fn ckks_eval_poly_from_power_basis_tmp_bytes<R, A, B, T>(module: &Module<Self>, res: &R, x: &A, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: BSGSPolynomialInfos<Self, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos,
    {
        crate::oep::derived::polynomial_evaluation::ckks_eval_poly_from_power_basis_tmp_bytes_derived(module, res, x, poly, tsk)
    }

    /// Default body: `ckks_eval_poly_tmp_bytes_derived`: the transformed input and every power the basis computes, each
    /// at the carve width of `src`, beside the larger, at a power as wide as `src`, of the selected query of the input
    /// transform (`ckks_copy`, `ckks_square_into`, or `ckks_square_into`, `ckks_mul_pow2_assign` and
    /// `ckks_sub_one_assign`), of one power product for a degree of two or more, of
    /// [`Self::ckks_eval_poly_from_power_basis_tmp_bytes`] and, for a transform times the input, of
    /// `ckks_mul_assign` of `dst` by `src`. An override reports any bound that covers its body.
    fn ckks_eval_poly_tmp_bytes<R, S, B, T>(module: &Module<Self>, dst: &R, src: &S, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        S: CKKSCtBounds,
        B: BSGSPolynomialInfos<Self, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos,
    {
        crate::oep::derived::polynomial_evaluation::ckks_eval_poly_tmp_bytes_derived(module, dst, src, poly, tsk)
    }

    /// Default body: `ckks_eval_poly_from_power_basis_derived`, the program `poly` carries, folded
    /// when the basis holds the power of its degree, bound to its baby steps and run by the selected
    /// `ckks_eval_poly_factored` on the powers it reads, after the refusals the API documents, the arena checked
    /// against the selected `ckks_eval_poly_factored_tmp_bytes` of that program with the first power as its input. An
    /// override replaces this composition and keeps the values, metadata and refusals.
    fn ckks_eval_poly_from_power_basis<R, B, A, G, H>(
        module: &Module<Self>,
        res: &mut R,
        power_basis: &G,
        poly: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        B: BSGSPolynomialInfos<Self, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg> + CKKSCtBounds + poulpy_core::layouts::BSGSMeta,
        G: PowerBasisHelper<Self, A, Rg>,
        H: GetTensorKey<Self, Rg>,
    {
        crate::oep::derived::polynomial_evaluation::ckks_eval_poly_from_power_basis_derived(
            module,
            res,
            power_basis,
            poly,
            tsk,
            scratch,
        )
    }

    /// Default body: `ckks_eval_poly_derived`, after the refusals the API documents, the arena checked against
    /// [`Self::ckks_eval_poly_tmp_bytes`]: the folded input of the polynomial's input transform, carved from `scratch`
    /// with the powers (a copy through `ckks_copy` for the identity, `ckks_square_into` for the square forms,
    /// `ckks_square_into`, `ckks_mul_pow2_assign` and `ckks_sub_one_assign` for the Chebyshev `T2` forms), a power basis of
    /// it populated to the polynomial's degree, log split and parity through the selected operations, then
    /// [`Self::ckks_eval_poly_from_power_basis`]. The two times-input transforms end with
    /// `ckks_mul_assign` of `dst` by `src`. An override replaces this composition and keeps the values, metadata and
    /// refusals.
    fn ckks_eval_poly<R, S, B, H>(
        module: &Module<Self>,
        dst: &mut R,
        src: &S,
        bsgs: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        S: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        B: BSGSPolynomialInfos<Self, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<Self, Rg>,
        H: GetTensorKey<Self, Rg>,
    {
        crate::oep::derived::polynomial_evaluation::ckks_eval_poly_derived(module, dst, src, bsgs, tsk, scratch)
    }
}

poulpy_core::reference_family! {
    /// Selects the derived BSGS operations on one or both rings.
    crate::impl_ckks_polynomial_evaluation_derived_full<Rg>
    [
        + crate::oep::CKKSCopyImpl<Rg> + crate::oep::CKKSFactoredPolynomialEvaluationImpl<Rg>
        + crate::oep::CKKSPow2Impl<Rg> + crate::oep::CKKSMulImpl<Rg> + crate::oep::CKKSSubImpl<Rg>
        + poulpy_core::oep::GLWENormalizeImpl<Rg>
    ]
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSPolynomialEvaluationImpl<$ring> for $be {}
    };
}
