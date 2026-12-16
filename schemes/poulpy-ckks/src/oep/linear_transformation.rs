use crate::CKKSResult as Result;
use poulpy_core::layouts::BabyStepOperand;
use poulpy_core::{
    GLWEDiagonalProd, LinearTransformation, LinearTransformationBabySteps, LinearTransformationPrepared,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LinearTransformationPlan,
    },
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds, SetCKKSInfos,
    api::LtDiagonalMeta,
    oep::derived::linear_transformation::{
        ckks_linear_transformation_eval_assign_derived, ckks_linear_transformation_eval_self_assign_derived,
        ckks_linear_transformation_eval_self_into_derived, ckks_linear_transformation_eval_self_tmp_bytes_derived,
    },
};

/// Backend contract of [`CKKSLinearTransformationOps`](crate::api::CKKSLinearTransformationOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSLinearTransformationImpl<Rg: Ring = Standard>:
    Backend + super::CKKSCopyImpl<Rg> + super::CKKSRoundImpl<Rg>
{
    /// Scratch bound of [`Self::ckks_linear_transformation_rhs_prepare`]; may report less than the reference, never
    /// less than the body takes.
    fn ckks_linear_transformation_rhs_prepare_tmp_bytes<P: GLWEInfos>(module: &Module<Self>, pt_infos: &P) -> usize;

    /// Scratch bound of [`Self::ckks_linear_transformation_baby_steps_prepare`]; may report less than the reference,
    /// never less than the body takes.
    fn ckks_linear_transformation_baby_steps_prepare_tmp_bytes<C: CKKSCtBounds, K: GGLWEInfos>(
        module: &Module<Self>,
        ct: &C,
        plan: &LinearTransformationPlan,
        key: &K,
    ) -> usize;

    /// Scratch bound of [`Self::ckks_linear_transformation_eval_into`] with a prepared (resident) right side, and of
    /// [`Self::ckks_linear_transformation_eval_assign`], whose `dst`-shaped working copy and copy back it counts; may
    /// report less than the reference, never less than the body takes.
    fn ckks_linear_transformation_eval_tmp_bytes<C: CKKSCtBounds, D: GLWEInfos, K: GGLWEInfos, T: GGLWEInfos>(
        module: &Module<Self>,
        ct: &C,
        diagonal: &D,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize;

    /// Scratch bound of [`Self::ckks_linear_transformation_eval_into`] with a streamed (unprepared) right side, which
    /// additionally holds one resident diagonal slot, and of [`Self::ckks_linear_transformation_eval_assign`] on it,
    /// whose working copy it counts; may report less than the reference, never less than the body takes.
    fn ckks_linear_transformation_eval_streamed_tmp_bytes<C: CKKSCtBounds, D: GLWEInfos, K: GGLWEInfos, T: GGLWEInfos>(
        module: &Module<Self>,
        ct: &C,
        diagonal: &D,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize;

    /// Scratch bound of [`Self::ckks_linear_transformation_eval_sum_into`] over resident transforms; may report less
    /// than the reference, never less than the body takes.
    fn ckks_linear_transformation_eval_sum_tmp_bytes<C: CKKSCtBounds, D: GLWEInfos, K: GGLWEInfos, T: GGLWEInfos>(
        module: &Module<Self>,
        ct: &C,
        diagonal: &D,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize;

    /// Scratch bound of [`Self::ckks_linear_transformation_eval_sum_into`] over streamed transforms, plaintext
    /// diagonals; may report less than the reference, never less than the body takes.
    fn ckks_linear_transformation_eval_sum_streamed_tmp_bytes<C: CKKSCtBounds, D: GLWEInfos, K: GGLWEInfos, T: GGLWEInfos>(
        module: &Module<Self>,
        ct: &C,
        diagonal: &D,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize;

    /// Reproduces
    /// [`ckks_linear_transformation_rhs_prepare_reference`](crate::reference::CKKSLinearTransformationReference::ckks_linear_transformation_rhs_prepare_reference)
    /// bit for bit, within [`Self::ckks_linear_transformation_rhs_prepare_tmp_bytes`]; free in kernels, prepared form
    /// and scratch use. A `prepared` allocated for another layout than `lt`'s, or diagonals not sharing one scale,
    /// width and slot kind, are `InvalidOperand`, before any write.
    fn ckks_linear_transformation_rhs_prepare<P>(
        module: &Module<Self>,
        prepared: &mut LinearTransformationPrepared<Self, Rg>,
        lt: &LinearTransformation<P>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GLWEToBackendRef<Self, Rg> + CKKSCtBounds;

    /// Reproduces
    /// [`ckks_linear_transformation_baby_steps_prepare_reference`](crate::reference::CKKSLinearTransformationReference::ckks_linear_transformation_baby_steps_prepare_reference)
    /// bit for bit, within [`Self::ckks_linear_transformation_baby_steps_prepare_tmp_bytes`]; free in kernels and
    /// scratch use.
    fn ckks_linear_transformation_baby_steps_prepare<Src, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        babies: &mut LinearTransformationBabySteps<Self, Rg, L>,
        src: &Src,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Src: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        H: GetAutomorphismKey<Self, Rg>;

    /// Reproduces
    /// [`ckks_linear_transformation_eval_into_reference`](crate::reference::CKKSLinearTransformationReference::ckks_linear_transformation_eval_into_reference)
    /// bit for bit, within [`Self::ckks_linear_transformation_eval_tmp_bytes`] for a prepared right side and
    /// [`Self::ckks_linear_transformation_eval_streamed_tmp_bytes`] for a streamed one; free in kernels and scratch
    /// use.
    fn ckks_linear_transformation_eval_into<Dst, Src, P, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        babies: &LinearTransformationBabySteps<Self, Rg, L>,
        lt: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: GLWEDiagonalProd<Self, Rg> + LtDiagonalMeta,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>;

    /// Default body: `ckks_linear_transformation_eval_assign_derived`, [`Self::ckks_linear_transformation_eval_into`]
    /// from `dst` into a `dst`-shaped working copy carved from scratch, then the selected `ckks_copy` of the copy back
    /// into `dst`, which moves the metadata the evaluation stamped.
    fn ckks_linear_transformation_eval_assign<Dst, P, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        dst: &mut Dst,
        babies: &LinearTransformationBabySteps<Self, Rg, L>,
        lt: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + GLWEToBackendRef<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        P: GLWEDiagonalProd<Self, Rg> + LtDiagonalMeta,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>,
    {
        ckks_linear_transformation_eval_assign_derived(module, dst, babies, lt, keys, scratch)
    }

    /// Reproduces
    /// [`ckks_linear_transformation_eval_sum_into_reference`](crate::reference::CKKSLinearTransformationReference::ckks_linear_transformation_eval_sum_into_reference)
    /// bit for bit, within [`Self::ckks_linear_transformation_eval_sum_tmp_bytes`] for resident transforms and
    /// [`Self::ckks_linear_transformation_eval_sum_streamed_tmp_bytes`] for streamed ones; free in kernels and scratch
    /// use.
    fn ckks_linear_transformation_eval_sum_into<Dst, Src, P, H, L: BabyStepOperand<Self, Rg>>(
        module: &Module<Self>,
        dst: &mut Dst,
        srcs: &[&Src],
        babies: &[&LinearTransformationBabySteps<Self, Rg, L>],
        lts: &[&LinearTransformation<P>],
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: GLWEDiagonalProd<Self, Rg> + LtDiagonalMeta,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>;

    /// Default body: `ckks_linear_transformation_eval_self_tmp_bytes_derived`, the scratch bound of
    /// [`Self::ckks_linear_transformation_eval_self_into`] and of
    /// [`Self::ckks_linear_transformation_eval_self_assign`], whose working copy of `ct` it counts: that copy and the
    /// baby-step cache of `plan` for `ct`
    /// ([`GLWELinearTransformationBabyStepsBytesOf::glwe_linear_transformation_baby_steps_bytes_of`](poulpy_core::GLWELinearTransformationBabyStepsBytesOf::glwe_linear_transformation_baby_steps_bytes_of))
    /// beside the larger of [`Self::ckks_linear_transformation_baby_steps_prepare_tmp_bytes`] and the evaluation
    /// query of the right side, [`Self::ckks_linear_transformation_eval_streamed_tmp_bytes`] when `streamed`, else
    /// [`Self::ckks_linear_transformation_eval_tmp_bytes`], or the copy back of the `_assign` form if larger. On a replicated `ct`, the working copy beside the copy of
    /// `ct` the shaping depth wider and the larger of this query on that copy relabelled on the full layout and of its
    /// rounding into the result. May report less than the derived body, never less than the bodies take.
    #[allow(clippy::too_many_arguments)]
    fn ckks_linear_transformation_eval_self_tmp_bytes<C, D, K, T>(
        module: &Module<Self>,
        streamed: bool,
        ct: &C,
        diagonal: &D,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        C: CKKSCtBounds,
        D: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos,
    {
        ckks_linear_transformation_eval_self_tmp_bytes_derived(module, streamed, ct, diagonal, plan, tsk, key)
    }

    /// Default body: `ckks_linear_transformation_eval_self_into_derived`, a baby cache for `src` carved from
    /// `scratch`, [`Self::ckks_linear_transformation_baby_steps_prepare`] into it, then
    /// [`Self::ckks_linear_transformation_eval_into`] over it. An unprepared `lt` streams its diagonals inside the
    /// evaluation. On a replicated `src`, a copy of `src` the shaping depth wider carved from `scratch`, relabelled on
    /// the full layout, [`Self::ckks_linear_transformation_eval_self_assign`] on it, then the selected `ckks_round` of
    /// it into `dst`, through a modulus drop for a narrower `dst`. Bounded by
    /// [`Self::ckks_linear_transformation_eval_self_tmp_bytes`].
    fn ckks_linear_transformation_eval_self_into<Dst, Src, P, H>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        lt: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
        P: GLWEDiagonalProd<Self, Rg> + LtDiagonalMeta,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>,
    {
        ckks_linear_transformation_eval_self_into_derived(module, dst, src, lt, keys, scratch)
    }

    /// Default body: `ckks_linear_transformation_eval_self_assign_derived`,
    /// [`Self::ckks_linear_transformation_eval_self_into`] from `dst` into a `dst`-shaped working copy carved from
    /// scratch, then the selected `ckks_copy` of the copy back into `dst`. Bounded by
    /// [`Self::ckks_linear_transformation_eval_self_tmp_bytes`] at `dst`.
    fn ckks_linear_transformation_eval_self_assign<Dst, P, H>(
        module: &Module<Self>,
        dst: &mut Dst,
        lt: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + GLWEToBackendRef<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        P: GLWEDiagonalProd<Self, Rg> + LtDiagonalMeta,
        H: GetAutomorphismKey<Self, Rg> + GetTensorKey<Self, Rg>,
    {
        ckks_linear_transformation_eval_self_assign_derived(module, dst, lt, keys, scratch)
    }
}

/// Selects the reference implementation of `CKKSLinearTransformationImpl` for `$be`.
#[macro_export]
macro_rules! impl_ckks_linear_transformation_reference_full {
    ($be:ty) => {
        $crate::impl_ckks_linear_transformation_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_ckks_linear_transformation_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::CKKSLinearTransformationImpl<$ring> for $be {
            fn ckks_linear_transformation_rhs_prepare_tmp_bytes<P: ::poulpy_core::layouts::GLWEInfos>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_rhs_prepare_tmp_bytes_reference(
                    module, pt_infos,
                )
            }

            fn ckks_linear_transformation_baby_steps_prepare_tmp_bytes<
                C: $crate::CKKSCtBounds,
                K: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                key: &K,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_baby_steps_prepare_tmp_bytes_reference(
                    module, ct, plan, key,
                )
            }

            fn ckks_linear_transformation_eval_tmp_bytes<C: $crate::CKKSCtBounds, D: ::poulpy_core::layouts::GLWEInfos, K: ::poulpy_core::layouts::GGLWEInfos, T: ::poulpy_core::layouts::GGLWEInfos>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_streamed_tmp_bytes<
                C: $crate::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_streamed_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_sum_tmp_bytes<
                C: $crate::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_sum_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_sum_streamed_tmp_bytes<
                C: $crate::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_sum_streamed_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_rhs_prepare<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                prepared: &mut ::poulpy_core::LinearTransformationPrepared<Self, $ring>,
                lt: &::poulpy_core::LinearTransformation<P>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                P: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring> + $crate::CKKSCtBounds,
            {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_rhs_prepare_reference(
                    module, prepared, lt, scratch,
                )
            }

            fn ckks_linear_transformation_baby_steps_prepare<Src, H, L: ::poulpy_core::layouts::BabyStepOperand<Self, $ring>>(
                module: &::poulpy_hal::layouts::Module<Self>,
                babies: &mut ::poulpy_core::LinearTransformationBabySteps<Self, $ring, L>,
                src: &Src,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring> + $crate::CKKSCtBounds,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, $ring>,
            {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_baby_steps_prepare_reference(
                    module, babies, src, keys, scratch,
                )
            }

            fn ckks_linear_transformation_eval_into<Dst, Src, P, H, L: ::poulpy_core::layouts::BabyStepOperand<Self, $ring>>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                src: &Src,
                babies: &::poulpy_core::LinearTransformationBabySteps<Self, $ring, L>,
                lt: &::poulpy_core::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring> + $crate::CKKSCtBounds + $crate::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring> + $crate::CKKSCtBounds,
                P: ::poulpy_core::GLWEDiagonalProd<Self, $ring> + $crate::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, $ring> + ::poulpy_core::layouts::GetTensorKey<Self, $ring>,
            {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_into_reference(
                    module, dst, src, babies, lt, keys, scratch,
                )
            }

            fn ckks_linear_transformation_eval_sum_into<Dst, Src, P, H, L: ::poulpy_core::layouts::BabyStepOperand<Self, $ring>>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                srcs: &[&Src],
                babies: &[&::poulpy_core::LinearTransformationBabySteps<Self, $ring, L>],
                lts: &[&::poulpy_core::LinearTransformation<P>],
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring> + $crate::CKKSCtBounds + $crate::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring> + $crate::CKKSCtBounds,
                P: ::poulpy_core::GLWEDiagonalProd<Self, $ring> + $crate::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, $ring> + ::poulpy_core::layouts::GetTensorKey<Self, $ring>,
            {
                $crate::reference::CKKSLinearTransformationReference::<Self, $ring>::ckks_linear_transformation_eval_sum_into_reference(
                    module, dst, srcs, babies, lts, keys, scratch,
                )
            }

        }
    };
}
pub use crate::impl_ckks_linear_transformation_reference_full;
