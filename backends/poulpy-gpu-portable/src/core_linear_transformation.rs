//! The giant-step products of a linear transformation, a batch per launch.
//!
//! Where the plaintext diagonals of a prepared transformation have one limb, a
//! giant-step product is a sum of baby steps scaled slot by slot. The products of
//! several giant steps read the same baby steps: one launch reads each baby step
//! once and writes every column of every product of the batch. The diagonals
//! it reads are first gathered side by side in the scratch. A batch no such launch
//! takes sums the terms of each giant step in launches over every column.

use poulpy_core::layouts::BabyStepOperand;
use poulpy_core::{
    layouts::{
        GLWEInfos, LinearTransformationGiantStep, LinearTransformationPlan,
        prepared::{LinearTransformationBabySteps, PreparedDiagonal},
    },
    prod_dft_size,
};
use poulpy_hal::{
    api::ScratchArenaTakeVecZnxDft,
    layouts::{Backend, CnvPVecRToBackendRef, Module, Ring, ScratchArena, VecZnxDftBackendMut, check_cnv_dft_term, check_degree},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{all_dft_blocks, cnv_left_column, cnv_right_column, dft_column_mut, right_plan},
    module::handle,
    ntt4x30::{DftColumn, MANY_LEFTS, MANY_PRODUCTS, MANY_TERMS, Schedule, convolution_sum, gather, scale_many},
    runtime::{GpuBuf, GpuRuntime},
};

/// Giant steps whose products one launch writes: the most [`scale_many`] takes.
///
/// Measured on an Apple M5 Pro (Metal through wgpu, CubeCL 0.11.3) with the replayed bootstrap
/// of the former CI preset with power-of-two keys: 202.3 to 202.5 ms, the same as with 4 giant steps,
/// against 212.0 to 212.3 ms one step at a time.
pub(crate) const GIANT_BATCH: usize = MANY_PRODUCTS;

/// Scratch of the gathered diagonals of [`accumulate_giant_steps`] for `diagonals` diagonals.
fn gathered_bytes<RT: GpuRuntime>(n: usize, diagonals: usize) -> usize {
    NTT4x30Gpu::<RT>::scratch_aligned(NTT4x30Gpu::<RT>::vec_znx_dft_bytes_of(n, 1, diagonals))
}

/// Scratch [`accumulate_giant_steps`] takes beside the reference's in an
/// evaluation by `plan`: a batch of its widest giant steps gathered. A wider
/// batch of another transformation finds too little and takes its steps one at a time.
pub(crate) fn giant_steps_tmp_bytes<RT: GpuRuntime, P: GLWEInfos>(
    module: &Module<NTT4x30Gpu<RT>>,
    pt: &P,
    plan: &LinearTransformationPlan,
) -> usize {
    // Ciphertext diagonals take their products a giant step at a time.
    if pt.rank().as_usize() != 0 {
        return 0;
    }
    let batch = GIANT_BATCH.min(plan.index.len());
    let widest = plan
        .index
        .iter()
        .map(Vec::len)
        .filter(|&count| count <= MANY_TERMS)
        .max()
        .unwrap_or(0);
    if batch < 2 {
        return 0;
    }
    gathered_bytes::<RT>(module.n(), batch * widest)
}

/// `prods[g] = sum_i baby(steps[g].diagonals[i]) * diagonal_i` over diagonals of
/// one limb, the columns of the dense operands being the limbs of one: the steps
/// in one launch where [`accumulate_batch`] takes them, else each step in its own
/// launches. Returns `false`, having done nothing, for other shapes: the caller
/// then takes the reference, which sums each column on its own.
#[allow(clippy::type_complexity)]
pub(crate) fn accumulate_giant_steps<RT: GpuRuntime, R: Ring, L: BabyStepOperand<NTT4x30Gpu<RT>, R>>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset_hi: usize,
    prods: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    lhs: &LinearTransformationBabySteps<NTT4x30Gpu<RT>, R, L>,
    steps: &[LinearTransformationGiantStep<PreparedDiagonal<GpuBuf<RT>, NTT4x30Gpu<RT>, R>>],
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool {
    // A call the reference refuses takes the reference, which refuses it.
    let cols = lhs.cols();
    if prods.len() != steps.len() || cols == 0 {
        return false;
    }
    let taken = prods.iter().zip(steps).all(|(prod, step)| {
        !step.diagonals.is_empty()
            && prod.cols() == cols
            && prod.size() != 0
            && step.diagonals.iter().all(|diagonal| {
                let baby = lhs.baby(diagonal.baby_galois);
                diagonal.plaintext.cnv().size() == 1
                    && baby.cols() == cols
                    && prod.size() == prod_dft_size(baby.size(), 1, cnv_offset_hi)
            })
    });
    if !taken {
        return false;
    }
    // The checks of the reference's sums, on every term before the first launch.
    for (prod, step) in prods.iter().zip(steps) {
        check_degree::<NTT4x30Gpu<RT>>(module.n(), prod.n());
        for diagonal in &step.diagonals {
            let (a, b) = (
                lhs.baby(diagonal.baby_galois).to_backend_ref(),
                diagonal.plaintext.cnv().to_backend_ref(),
            );
            for col in 0..cols {
                check_cnv_dft_term::<NTT4x30Gpu<RT>, R>(prod.n(), &a, col, &b, 0, 1);
            }
        }
    }
    if accumulate_batch(cnv_offset_hi, prods, lhs, steps, scratch) {
        return true;
    }
    for (prod, step) in prods.iter().zip(steps) {
        let res = dft_column_mut(prod, 0).expect("a nonempty product holds storage");
        let terms = step.diagonals.iter().map(|diagonal| {
            let b = diagonal.plaintext.cnv().to_backend_ref();
            let baby = baby_blocks(lhs, diagonal.baby_galois);
            let right = cnv_right_column(&b, 0).expect("a prepared diagonal holds storage");
            (baby, right, right_plan(module, &b, 1))
        });
        convolution_sum::<RT>(
            &all_dft_blocks(&res, res.size),
            terms,
            cnv_offset_hi * cols,
            false,
            handle(module).convolution_capacity_step(),
        );
    }
    true
}

/// Every column of a baby step, as the limbs of one.
fn baby_blocks<RT: GpuRuntime, R: Ring, L: BabyStepOperand<NTT4x30Gpu<RT>, R>>(
    lhs: &LinearTransformationBabySteps<NTT4x30Gpu<RT>, R, L>,
    galois: i64,
) -> DftColumn {
    let column = cnv_left_column(&lhs.baby(galois).to_backend_ref(), 0).expect("a prepared baby step holds storage");
    all_dft_blocks(&column, column.size)
}

/// The steps of one batch, checked by [`accumulate_giant_steps`], in one launch
/// that reads each baby step once. Returns `false`, having done nothing, for
/// shapes the batched kernel does not take or a `scratch` that cannot hold the
/// gathered diagonals.
#[allow(clippy::type_complexity)]
fn accumulate_batch<RT: GpuRuntime, R: Ring, L: BabyStepOperand<NTT4x30Gpu<RT>, R>>(
    cnv_offset_hi: usize,
    prods: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    lhs: &LinearTransformationBabySteps<NTT4x30Gpu<RT>, R, L>,
    steps: &[LinearTransformationGiantStep<PreparedDiagonal<GpuBuf<RT>, NTT4x30Gpu<RT>, R>>],
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool {
    if steps.len() < 2 || steps.len() > MANY_PRODUCTS {
        return false;
    }
    let cols = lhs.cols();
    let mut schedule = Schedule {
        products: steps.len() as u32,
        lefts: 0,
        counts: [0; MANY_PRODUCTS],
        left: [[0; MANY_TERMS]; MANY_PRODUCTS],
        right: [[0; MANY_TERMS]; MANY_PRODUCTS],
    };
    let mut babies: Vec<i64> = Vec::new();
    let mut diagonals = Vec::new();
    for (g, step) in steps.iter().enumerate() {
        if step.diagonals.len() > MANY_TERMS {
            return false;
        }
        schedule.counts[g] = step.diagonals.len() as u32;
        for (t, diagonal) in step.diagonals.iter().enumerate() {
            let left = babies
                .iter()
                .position(|&baby| baby == diagonal.baby_galois)
                .unwrap_or_else(|| {
                    babies.push(diagonal.baby_galois);
                    babies.len() - 1
                });
            schedule.left[g][t] = left as u32;
            schedule.right[g][t] = diagonals.len() as u32;
            diagonals.push(diagonal.plaintext.cnv());
        }
    }
    if babies.len() > MANY_LEFTS {
        return false;
    }
    schedule.lefts = babies.len() as u32;
    let first = diagonals[0];
    if diagonals.iter().any(|diagonal| diagonal.n() != first.n()) {
        return false;
    }
    let baby = lhs.baby(babies[0]);
    if babies
        .iter()
        .any(|&galois| lhs.baby(galois).size() != baby.size() || lhs.baby(galois).n() != baby.n())
    {
        return false;
    }

    // The products are one vector after the other in one allocation.
    let columns: Option<Vec<DftColumn>> = prods.iter().map(|prod| dft_column_mut(prod, 0)).collect();
    let Some(columns) = columns else { return false };
    let res = &columns[0];
    if columns[1].base <= res.base {
        return false;
    }
    let gap = columns[1].base - res.base;
    let evenly = columns.iter().enumerate().all(|(g, column)| {
        column.binding.id == res.binding.id
            && column.base as u64 == res.base as u64 + g as u64 * gap as u64
            && column.stride == res.stride
            && column.size == res.size
            && column.n == res.n
    });
    if !evenly {
        return false;
    }

    let n = first.n();
    if scratch.available() < gathered_bytes::<RT>(n, diagonals.len()) {
        return false;
    }
    // The diagonals one after the other, as the limbs of a one-column vector.
    let (gathered, _) = scratch.borrow().take_vec_znx_dft_scratch::<R>(n, 1, diagonals.len());
    let rights = dft_column_mut(&gathered, 0).expect("the gathered diagonals hold storage");
    let sources: Vec<DftColumn> = diagonals
        .iter()
        .map(|diagonal| cnv_right_column(*diagonal, 0).expect("a prepared diagonal holds storage"))
        .collect();
    gather::<RT>(&rights, &sources);
    let lefts: Vec<DftColumn> = babies.iter().map(|&galois| baby_blocks(lhs, galois)).collect();
    let res = all_dft_blocks(res, res.size);
    scale_many::<RT>(&res, gap, &lefts, &rights, schedule, cnv_offset_hi * cols);
    true
}

/// `GLWELinearTransformationImpl` as `poulpy_core::impl_glwe_linear_transformation_reference_full!`
/// registers it, every method forwarding to its reference body, with the
/// giant steps accumulated in batches by [`accumulate_giant_steps`].
macro_rules! impl_linear_transformation {
    ($be:ty) => {
        $crate::core_linear_transformation::impl_linear_transformation!($be, ::poulpy_hal::layouts::Standard);
        $crate::core_linear_transformation::impl_linear_transformation!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_core::oep::GLWELinearTransformationImpl<$ring> for $be {
            fn glwe_linear_transformation_eval_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                ) + $crate::core_linear_transformation::giant_steps_tmp_bytes(module, pt, plan)
            }

            fn glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_eval_sum_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                ) + $crate::core_linear_transformation::giant_steps_tmp_bytes(module, pt, plan)
            }

            fn glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                pt: &B,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes_reference(
                    module, res, a, pt, plan, tsk, key,
                )
            }

            fn glwe_linear_transformation_baby_steps_prepare_tmp_bytes<A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                a: &A,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                key: &K,
            ) -> usize
            where
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_baby_steps_prepare_tmp_bytes_reference(
                    module, a, plan, key,
                )
            }

            fn glwe_linear_transformation_rhs_prepare_tmp_bytes<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                pt_infos: &P,
            ) -> usize
            where
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_rhs_prepare_tmp_bytes_reference(
                    module, pt_infos,
                )
            }

            fn glwe_linear_transformation_rhs_prepare<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                prepared: &mut ::poulpy_core::layouts::LinearTransformation<
                    ::poulpy_core::layouts::prepared::PreparedDiagonal<
                        <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                        $be,
                        $ring,
                    >,
                >,
                lt: &::poulpy_core::layouts::LinearTransformation<P>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                P: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_rhs_prepare_reference(
                    module, prepared, lt, scratch,
                )
            }

            fn glwe_linear_transformation_baby_steps_prepare<A, H, L: ::poulpy_core::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cache: &mut ::poulpy_core::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                a: &A,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetAutomorphismKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_baby_steps_prepare_reference(
                    module, cache, a, keys, scratch,
                )
            }

            fn glwe_linear_transformation_eval_into<R, P, H, L: ::poulpy_core::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                lhs: &::poulpy_core::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                rhs: &::poulpy_core::layouts::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                P: ::poulpy_core::GLWEDiagonalProd<$be, $ring>,
                H: ::poulpy_core::layouts::GetAutomorphismKey<$be, $ring> + ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_into_reference(
                    module, cnv_offset, res, lhs, rhs, keys, scratch,
                )
            }

            fn glwe_linear_transformation_eval_sum_into<R, P, H, L: ::poulpy_core::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                babies: &[&::poulpy_core::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>],
                lts: &[&::poulpy_core::layouts::LinearTransformation<P>],
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                P: ::poulpy_core::layouts::GLWEDiagonalProd<$be, $ring>,
                H: ::poulpy_core::layouts::GetAutomorphismKey<$be, $ring> + ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_linear_transformation_eval_sum_into_reference(
                    module, cnv_offset, res, babies, lts, keys, scratch,
                )
            }

            fn glwe_giant_step_batch(_module: &::poulpy_hal::layouts::Module<$be>) -> usize {
                $crate::core_linear_transformation::GIANT_BATCH
            }

            fn glwe_accumulate_giant_steps<L: ::poulpy_core::layouts::BabyStepOperand<$be, $ring>>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                prods: &mut [::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>],
                lhs: &::poulpy_core::layouts::prepared::LinearTransformationBabySteps<$be, $ring, L>,
                steps: &[::poulpy_core::layouts::LinearTransformationGiantStep<
                    ::poulpy_core::layouts::prepared::PreparedDiagonal<
                        <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                        $be,
                        $ring,
                    >,
                >],
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                if !$crate::core_linear_transformation::accumulate_giant_steps(module, cnv_offset_hi, prods, lhs, steps, scratch) {
                    <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::linear_transformation::GLWELinearTransformationReference<$be, $ring>>::glwe_accumulate_giant_steps_reference(
                        module, cnv_offset_hi, prods, lhs, steps, scratch,
                    )
                }
            }
        }
    };
}
pub(crate) use impl_linear_transformation;
