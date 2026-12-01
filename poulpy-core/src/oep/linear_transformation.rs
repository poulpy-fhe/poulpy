#![allow(clippy::too_many_arguments)]

use crate::layouts::BabyStepOperand;
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxDftBackendMut};

use crate::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LinearTransformation,
    LinearTransformationGiantStep, LinearTransformationPlan,
    prepared::{LinearTransformationBabySteps, PreparedDiagonal},
};

/// Backend hook for the linear-transformation family.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWELinearTransformationImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_linear_transformation_eval_into`]; may report less than the reference, never
    /// less than the body takes.
    fn glwe_linear_transformation_eval_tmp_bytes<R, A, B, K, T>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_linear_transformation_eval_into`] when the right-hand side is streamed, an
    /// unprepared plaintext diagonal; may report less than the reference, never less than the body takes.
    fn glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_linear_transformation_eval_sum_into`]; may report less than the reference, never
    /// less than the body takes.
    fn glwe_linear_transformation_eval_sum_tmp_bytes<R, A, B, K, T>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_linear_transformation_eval_sum_into`] over streamed transforms, unprepared
    /// plaintext diagonals; may report less than the reference, never less than the body takes.
    fn glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_linear_transformation_baby_steps_prepare`]; may report less than the reference,
    /// never less than the body takes.
    fn glwe_linear_transformation_baby_steps_prepare_tmp_bytes<A, K>(
        module: &Module<Self>,
        a: &A,
        plan: &LinearTransformationPlan,
        key: &K,
    ) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_linear_transformation_rhs_prepare`] and
    /// [`Self::glwe_linear_transformation_rhs_prepare_diagonal`]; may report less than the reference, never less than
    /// either body takes.
    fn glwe_linear_transformation_rhs_prepare_tmp_bytes<P>(module: &Module<Self>, pt_infos: &P) -> usize
    where
        P: GLWEInfos;

    /// Reproduces
    /// [`glwe_linear_transformation_rhs_prepare_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_rhs_prepare_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_linear_transformation_rhs_prepare_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_linear_transformation_rhs_prepare<P>(
        module: &Module<Self>,
        prepared: &mut LinearTransformation<PreparedDiagonal<Self::OwnedBuf, Self, Rg>>,
        lt: &LinearTransformation<P>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        P: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Reproduces
    /// [`glwe_linear_transformation_rhs_prepare_diagonal_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_rhs_prepare_diagonal_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_linear_transformation_rhs_prepare_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_linear_transformation_rhs_prepare_diagonal<P>(
        module: &Module<Self>,
        prepared: &mut LinearTransformation<PreparedDiagonal<Self::OwnedBuf, Self, Rg>>,
        giant: i64,
        baby: i64,
        pt: &P,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        P: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Reproduces
    /// [`glwe_linear_transformation_baby_steps_prepare_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_baby_steps_prepare_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_linear_transformation_baby_steps_prepare_tmp_bytes`]; free in kernels and scratch use. The cache
    /// records `a`'s width ([`LinearTransformationBabySteps::set_k`]).
    fn glwe_linear_transformation_baby_steps_prepare<A, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        cache: &mut LinearTransformationBabySteps<Self, Rg, L>,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetAutomorphismKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_linear_transformation_eval_into_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_eval_into_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_linear_transformation_eval_tmp_bytes`], or
    /// [`Self::glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes`] for a streamed right-hand side; free in
    /// kernels and scratch use.
    fn glwe_linear_transformation_eval_into<R, P, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        lhs: &LinearTransformationBabySteps<Self, Rg, L>,
        rhs: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        P: crate::layouts::GLWEDiagonalProd<Self, Rg>,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_linear_transformation_eval_sum_into_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_eval_sum_into_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_linear_transformation_eval_sum_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_linear_transformation_eval_sum_into<R, P, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        babies: &[&LinearTransformationBabySteps<Self, Rg, L>],
        lts: &[&LinearTransformation<P>],
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        P: crate::layouts::GLWEDiagonalProd<Self, Rg>,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>;

    /// Most giant steps [`Self::glwe_accumulate_giant_steps`] takes per call, at least 1: the
    /// evaluation holds that many products at once. The reference,
    /// [`glwe_giant_step_batch_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_giant_step_batch_reference),
    /// is 1, a giant step at a time.
    fn glwe_giant_step_batch(module: &Module<Self>) -> usize;

    /// The products of several giant steps of a prepared transformation:
    /// `prods[g] = sum_i baby(steps[g].diagonals[i].baby) * steps[g].diagonals[i].plaintext`,
    /// every limb of every column of each product being written.
    ///
    /// `prods` and `steps` have the same length, at most [`Self::glwe_giant_step_batch`]. The
    /// reference, [`glwe_accumulate_giant_steps_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_accumulate_giant_steps_reference),
    /// accumulates each step with `cnv_apply_dft_sum`. Overrides must reproduce it bit for bit.
    /// Scratch is the per-step product scratch of [`Self::glwe_linear_transformation_eval_tmp_bytes`],
    /// which reserves the `prods` of a full batch; an internal hook, it records no metadata.
    fn glwe_accumulate_giant_steps<L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        cnv_offset_hi: usize,
        prods: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        lhs: &LinearTransformationBabySteps<Self, Rg, L>,
        steps: &[LinearTransformationGiantStep<PreparedDiagonal<Self::OwnedBuf, Self, Rg>>],
        scratch: &mut ScratchArena<'_, Self>,
    );
}

/// Implements the linear-transformation backend hooks with HAL-based algorithms.
///
/// Each method can instead be implemented directly by the backend. The reference
/// functions remain callable independently for methods whose algorithms are reused.
///
/// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
#[macro_export]
macro_rules! impl_glwe_linear_transformation_reference_full {
    ($be:ty) => {
        $crate::impl_glwe_linear_transformation_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_glwe_linear_transformation_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::GLWELinearTransformationImpl<$ring> for $be {
            fn glwe_linear_transformation_eval_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &$crate::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
                T: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &$crate::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
                T: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_eval_sum_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &$crate::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
                T: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &$crate::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
                T: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_baby_steps_prepare_tmp_bytes<A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                a: &A,
                plan: &$crate::layouts::LinearTransformationPlan,
                key: &K,
            ) -> usize
            where
                A: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_baby_steps_prepare_tmp_bytes_reference(
                    module, a, plan, key,
                )
            }

            fn glwe_linear_transformation_rhs_prepare_tmp_bytes<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                pt_infos: &P,
            ) -> usize
            where
                P: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_rhs_prepare_tmp_bytes_reference(
                    module, pt_infos,
                )
            }

            fn glwe_linear_transformation_rhs_prepare<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                prepared: &mut $crate::layouts::LinearTransformation<
                    $crate::layouts::prepared::PreparedDiagonal<<$be as ::poulpy_hal::layouts::Backend>::OwnedBuf, $be, $ring>,
                >,
                lt: &$crate::layouts::LinearTransformation<P>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                P: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_rhs_prepare_reference(
                    module, prepared, lt, scratch,
                )
            }

            fn glwe_linear_transformation_rhs_prepare_diagonal<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                prepared: &mut $crate::layouts::LinearTransformation<
                    $crate::layouts::prepared::PreparedDiagonal<<$be as ::poulpy_hal::layouts::Backend>::OwnedBuf, $be, $ring>,
                >,
                giant: i64,
                baby: i64,
                pt: &P,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                P: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_rhs_prepare_diagonal_reference(
                    module, prepared, giant, baby, pt, scratch,
                )
            }

            fn glwe_linear_transformation_baby_steps_prepare<A, H, L: $crate::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cache: &mut $crate::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                a: &A,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetAutomorphismKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_baby_steps_prepare_reference(
                    module, cache, a, keys, scratch,
                )
            }

            fn glwe_linear_transformation_eval_into<R, P, H, L: $crate::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                lhs: &$crate::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                rhs: &$crate::layouts::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                P: $crate::GLWEDiagonalProd<$be, $ring>,
                H: $crate::layouts::GetAutomorphismKey<$be, $ring> + $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_into_reference(
                    module, cnv_offset, res, lhs, rhs, keys, scratch,
                )
            }

            fn glwe_linear_transformation_eval_sum_into<R, P, H, L: $crate::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                babies: &[&$crate::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>],
                lts: &[&$crate::layouts::LinearTransformation<P>],
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                P: $crate::layouts::GLWEDiagonalProd<$be, $ring>,
                H: $crate::layouts::GetAutomorphismKey<$be, $ring> + $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_into_reference(
                    module, cnv_offset, res, babies, lts, keys, scratch,
                )
            }

            fn glwe_giant_step_batch(module: &::poulpy_hal::layouts::Module<$be>) -> usize {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_giant_step_batch_reference(module)
            }

            fn glwe_accumulate_giant_steps<L: $crate::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                prods: &mut [::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>],
                lhs: &$crate::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                steps: &[$crate::layouts::LinearTransformationGiantStep<
                    $crate::layouts::prepared::PreparedDiagonal<<$be as ::poulpy_hal::layouts::Backend>::OwnedBuf, $be, $ring>,
                >],
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_accumulate_giant_steps_reference(
                    module,
                    cnv_offset_hi,
                    prods,
                    lhs,
                    steps,
                    scratch,
                )
            }
        }
    };
}
