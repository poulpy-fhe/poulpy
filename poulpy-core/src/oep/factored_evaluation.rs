use anyhow::Result;

use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    api::{GLWEFactoredOps, GLWEFactoredPrepare},
    layouts::{EncodedFactoredPolynomial, GLWEToBackendRef, GetTensorKey},
};

/// Backend-provided factored polynomial evaluation.
///
/// The default is the derived schedule over the caller's [`GLWEFactoredOps`] policy. It preserves that policy's
/// dispatch and calls no HAL kernel.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, calling the policy's operations in the same
/// order on the same operands, and refuse as the body does. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEFactoredEvaluationImpl<Rg: Ring = Standard>: Backend {
    /// Default body: `glwe_eval_factored_derived`, the schedule of
    /// [`GLWEFactoredEvaluation::glwe_eval_factored`](crate::api::GLWEFactoredEvaluation::glwe_eval_factored) over the
    /// caller's [`GLWEFactoredOps`], into the caller's temporaries and prepared slots.
    #[allow(clippy::too_many_arguments)]
    fn glwe_eval_factored<Ops, R, A, V, P, H>(
        module: &Module<Self>,
        res: &mut R,
        inputs: &[&A],
        temporaries: &mut [V],
        prepared: &mut [<Ops as GLWEFactoredPrepare<Self, Rg>>::Prepared],
        program: &EncodedFactoredPolynomial<'_, P>,
        ops: &Ops,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Ops: GLWEFactoredOps<Self, V, P, Rg> + GLWEFactoredOps<Self, R, P, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
        V: GLWEToBackendRef<Self, Rg>,
        H: GetTensorKey<Self, Rg>,
    {
        crate::oep::derived::factored_evaluation::glwe_eval_factored_derived::<Self, Ops, R, A, V, P, H, Rg>(
            module,
            res,
            inputs,
            temporaries,
            prepared,
            program,
            ops,
            tsk,
            scratch,
        )
    }
}

/// Selects the derived factored evaluation schedule while preserving the caller's arithmetic policy.
///
/// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
#[macro_export]
macro_rules! impl_glwe_factored_evaluation_derived_full {
    ($be:ty) => {
        $crate::impl_glwe_factored_evaluation_derived_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_glwe_factored_evaluation_derived_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::GLWEFactoredEvaluationImpl<$ring> for $be {}
    };
}
