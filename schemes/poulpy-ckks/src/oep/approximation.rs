//! Polynomial approximations: a derived family over the interval map and the selected polynomial evaluation.
use crate::CKKSResult as Result;
use poulpy_core::layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos, SetBSGSMeta};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds, SetCKKSInfos,
    api::CKKSAllOpsTmpBytes,
    layouts::PolynomialApproximation,
    oep::{
        CKKSAddImpl, CKKSAffineImpl, CKKSCopyImpl, CKKSPolynomialEvaluationImpl, CKKSPow2Impl,
        derived::approximation::{
            ckks_polynomial_approximation_eval_derived, ckks_polynomial_approximation_eval_tmp_bytes_derived,
        },
    },
};

/// Backend contract of [`CKKSApproximationOps`](crate::api::CKKSApproximationOps).
///
/// Every method defaults to the interval map through the selected power-of-two,
/// copy, constant addition or affine operations, then the selected real
/// polynomial evaluation; an override reproduces it bit for bit within its own
/// query.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSApproximationImpl<Rg: Ring = Standard>:
    Backend + CKKSAddImpl<Rg> + CKKSAffineImpl<Rg> + CKKSCopyImpl<Rg> + CKKSPow2Impl<Rg> + CKKSPolynomialEvaluationImpl<Rg>
{
    /// Default body: `ckks_polynomial_approximation_eval_tmp_bytes_derived`, the larger of the selected `ckks_all_ops_tmp_bytes` at
    /// `res` and at `input`, both against the first baby-step coefficient layout and `tsk`, and of the selected
    /// `ckks_eval_poly_tmp_bytes` of the polynomial from `input` into `res`. An approximation with an
    /// affine map adds the aligned bytes of an `input`-shaped temporary and, unless it has a power-of-two scale, folds in the
    /// larger of that bound and the selected `ckks_affine_pt_tmp_bytes`. Scratch bound of
    /// [`Self::ckks_polynomial_approximation_eval`]; may report less than the reference, never less than the body takes.
    fn ckks_polynomial_approximation_eval_tmp_bytes<R, I, T, P>(
        module: &Module<Self>,
        res: &R,
        input: &I,
        approximation: &PolynomialApproximation<P>,
        tsk: &T,
    ) -> usize
    where
        Module<Self>: CKKSAllOpsTmpBytes<Self>,
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        T: GGLWEInfos,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
    {
        ckks_polynomial_approximation_eval_tmp_bytes_derived(module, res, input, approximation, tsk)
    }

    /// Default body: `ckks_polynomial_approximation_eval_derived`. A `log_budget` below the bits the approximation consumes at the
    /// input's `log_delta` is `InsufficientHomomorphicCapacity`, then, with an affine map, an arena below the
    /// temporary plus its map step's selected queries a refusal. An approximation with an affine map first fills an
    /// `input`-shaped scratch
    /// temporary: with a positive power-of-two scale `ckks_mul_pow2_into`, with a non-positive one `ckks_copy` (slot
    /// kind joined with real) then `ckks_div_pow2_assign`, either then `ckks_add_assign` of the affine offset;
    /// without a power-of-two scale `ckks_affine_pt_into` of the affine scale and offset.
    /// Then `ckks_eval_poly` of the temporary, or of `input` itself when there is no map.
    fn ckks_polynomial_approximation_eval<R, I, P, H>(
        module: &Module<Self>,
        res: &mut R,
        input: &I,
        approximation: &PolynomialApproximation<P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        I: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<Self, Rg> + CKKSCtBounds + BSGSMeta + IntPolyInfos,
        H: GetTensorKey<Self, Rg>,
    {
        ckks_polynomial_approximation_eval_derived(module, res, input, approximation, tsk, scratch)
    }
}

/// Selects the derived defaults of `CKKSApproximationImpl` for `$be`.
#[macro_export]
macro_rules! impl_ckks_approximation_derived_full {
    ($be:ty) => {
        $crate::impl_ckks_approximation_derived_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_ckks_approximation_derived_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::CKKSApproximationImpl<$ring> for $be {}
    };
}

pub use crate::impl_ckks_approximation_derived_full;
