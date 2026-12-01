use crate::NTT3x42IfmaRayon as BE;
use poulpy_core::layouts::{BabyStepOperand, galois_at, galois_is_identity};
use poulpy_cpu_rayon::RayonTaskExecutor as E;
use poulpy_hal::execution::TaskExecutor;

use poulpy_core::{
    gglwe_gadget_dft_apply, gglwe_gadget_input_size, gglwe_product_accumulation_output_size,
    layouts::*,
    reference::{keyswitching::glwe::GGLWEProductReference, linear_transformation::GLWELinearTransformationReference},
};
use poulpy_hal::{api::*, layouts::*};
unsafe impl poulpy_core::oep::GLWELinearTransformationImpl<Standard> for BE {
    fn glwe_linear_transformation_eval_tmp_bytes<R, A, B, K, T>(
        module: &Module<BE>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &poulpy_core::layouts::LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: poulpy_core::layouts::GLWEInfos,
        A: poulpy_core::layouts::GLWEInfos,
        B: poulpy_core::layouts::GLWEInfos,
        K: poulpy_core::layouts::GGLWEInfos,
        T: poulpy_core::layouts::GGLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_tmp_bytes_reference(
            module, res, a, pt, plan, tsk, key,
        )
    }

    fn glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        module: &Module<BE>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &poulpy_core::layouts::LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: poulpy_core::layouts::GLWEInfos,
        A: poulpy_core::layouts::GLWEInfos,
        B: poulpy_core::layouts::GLWEInfos,
        K: poulpy_core::layouts::GGLWEInfos,
        T: poulpy_core::layouts::GGLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes_reference(
            module, res, a, pt, plan, tsk, key,
        )
    }

    fn glwe_linear_transformation_eval_sum_tmp_bytes<R, A, B, K, T>(
        module: &Module<BE>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &poulpy_core::layouts::LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: poulpy_core::layouts::GLWEInfos,
        A: poulpy_core::layouts::GLWEInfos,
        B: poulpy_core::layouts::GLWEInfos,
        K: poulpy_core::layouts::GGLWEInfos,
        T: poulpy_core::layouts::GGLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_sum_tmp_bytes_reference(
            module, res, a, pt, plan, tsk, key,
        )
    }

    fn glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        module: &Module<BE>,
        res: &R,
        a: &A,
        pt: &B,
        plan: &poulpy_core::layouts::LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: poulpy_core::layouts::GLWEInfos,
        A: poulpy_core::layouts::GLWEInfos,
        B: poulpy_core::layouts::GLWEInfos,
        K: poulpy_core::layouts::GGLWEInfos,
        T: poulpy_core::layouts::GGLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes_reference(
            module, res, a, pt, plan, tsk, key,
        )
    }

    fn glwe_linear_transformation_baby_steps_prepare_tmp_bytes<A, K>(
        module: &Module<BE>,
        a: &A,
        plan: &poulpy_core::layouts::LinearTransformationPlan,
        key: &K,
    ) -> usize
    where
        A: poulpy_core::layouts::GLWEInfos,
        K: poulpy_core::layouts::GGLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_baby_steps_prepare_tmp_bytes_reference(
            module, a, plan, key,
        )
    }

    fn glwe_linear_transformation_rhs_prepare_tmp_bytes<P>(module: &Module<BE>, pt_infos: &P) -> usize
    where
        P: poulpy_core::layouts::GLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_rhs_prepare_tmp_bytes_reference(
            module, pt_infos,
        )
    }

    fn glwe_linear_transformation_rhs_prepare<P>(
        module: &Module<BE>,
        prepared: &mut poulpy_core::layouts::LinearTransformation<
            poulpy_core::layouts::prepared::PreparedDiagonal<<BE as ::poulpy_hal::layouts::Backend>::OwnedBuf, BE>,
        >,
        lt: &poulpy_core::layouts::LinearTransformation<P>,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<BE>,
    ) where
        P: poulpy_core::layouts::GLWEToBackendRef<BE> + poulpy_core::layouts::GLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_rhs_prepare_reference(
            module, prepared, lt, scratch,
        )
    }

    fn glwe_linear_transformation_rhs_prepare_diagonal<P>(
        module: &Module<BE>,
        prepared: &mut poulpy_core::layouts::LinearTransformation<
            poulpy_core::layouts::prepared::PreparedDiagonal<<BE as ::poulpy_hal::layouts::Backend>::OwnedBuf, BE>,
        >,
        giant: i64,
        baby: i64,
        pt: &P,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<BE>,
    ) where
        P: poulpy_core::layouts::GLWEToBackendRef<BE> + poulpy_core::layouts::GLWEInfos,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_rhs_prepare_diagonal_reference(
            module, prepared, giant, baby, pt, scratch,
        )
    }

    fn glwe_linear_transformation_baby_steps_prepare<A, H, L: BabyStepOperand<BE, Standard>>(
        module: &Module<BE>,
        cache: &mut poulpy_core::layouts::prepared::LinearTransformationBabySteps<BE, Standard, L>,
        a: &A,
        keys: &H,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<BE>,
    ) where
        A: poulpy_core::layouts::GLWEToBackendRef<BE> + poulpy_core::layouts::GLWEInfos,
        H: poulpy_core::layouts::GetAutomorphismKey<BE>,
    {
        GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_baby_steps_prepare_reference(
            module, cache, a, keys, scratch,
        )
    }

    fn glwe_linear_transformation_eval_into<R, P, H, L: BabyStepOperand<BE, Standard>>(
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut R,
        lhs: &poulpy_core::layouts::prepared::LinearTransformationBabySteps<BE, Standard, L>,
        rhs: &poulpy_core::layouts::LinearTransformation<P>,
        keys: &H,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<BE>,
    ) where
        R: poulpy_core::layouts::GLWEToBackendMut<BE> + poulpy_core::layouts::GLWEInfos,
        P: poulpy_core::GLWEDiagonalProd<BE>,
        H: poulpy_core::layouts::GetAutomorphismKey<BE> + poulpy_core::layouts::GetTensorKey<BE>,
    {
        assert_linear_transformation_into(lhs, rhs);
        if !eval(module, cnv_offset, res, &[lhs], &[rhs], keys, scratch) {
            GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_into_reference(
                module, cnv_offset, res, lhs, rhs, keys, scratch,
            )
        }
    }

    fn glwe_linear_transformation_eval_sum_into<R, P, H, L: BabyStepOperand<BE, Standard>>(
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut R,
        babies: &[&poulpy_core::layouts::prepared::LinearTransformationBabySteps<BE, Standard, L>],
        lts: &[&poulpy_core::layouts::LinearTransformation<P>],
        keys: &H,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<BE>,
    ) where
        R: poulpy_core::layouts::GLWEToBackendMut<BE> + poulpy_core::layouts::GLWEInfos,
        P: poulpy_core::GLWEDiagonalProd<BE>,
        H: poulpy_core::layouts::GetAutomorphismKey<BE> + poulpy_core::layouts::GetTensorKey<BE>,
    {
        assert_linear_transformation_sum(babies, lts);
        if !eval(module, cnv_offset, res, babies, lts, keys, scratch) {
            GLWELinearTransformationReference::<BE, Standard>::glwe_linear_transformation_eval_sum_into_reference(
                module, cnv_offset, res, babies, lts, keys, scratch,
            )
        }
    }

    fn glwe_giant_step_batch(module: &Module<BE>) -> usize {
        GLWELinearTransformationReference::<BE, Standard>::glwe_giant_step_batch_reference(module)
    }

    fn glwe_accumulate_giant_steps<L: BabyStepOperand<BE, Standard>>(
        module: &Module<BE>,
        cnv_offset_hi: usize,
        prods: &mut [VecZnxDftBackendMut<'_, BE, Standard>],
        lhs: &poulpy_core::layouts::prepared::LinearTransformationBabySteps<BE, Standard, L>,
        steps: &[poulpy_core::layouts::LinearTransformationGiantStep<
            poulpy_core::layouts::prepared::PreparedDiagonal<<BE as Backend>::OwnedBuf, BE, Standard>,
        >],
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        GLWELinearTransformationReference::<BE, Standard>::glwe_accumulate_giant_steps_reference(
            module,
            cnv_offset_hi,
            prods,
            lhs,
            steps,
            scratch,
        )
    }
}

/// Lowered under test so that the parity suites, whose destinations hold a few limbs, take the parallel path.
const PARALLEL_EVAL_MIN_SIZE: usize = if cfg!(test) { 2 } else { 16 };

/// The parallel evaluation of `Σ_t M_t(a_t)` over checked terms of plaintext diagonals, each giant step's PROD summed
/// over the terms as the reference sums it. Returns `false`, with `res` untouched, where it does not apply.
fn eval<R, P, H, L: BabyStepOperand<BE, Standard>>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    babies: &[&LinearTransformationBabySteps<BE, Standard, L>],
    lts: &[&LinearTransformation<P>],
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> bool
where
    R: GLWEToBackendMut<BE> + GLWEInfos,
    P: GLWEDiagonalProd<BE>,
    H: GetAutomorphismKey<BE>,
{
    let (lhs, rhs) = (babies[0], lts[0]);
    // The fused evaluator uses one key per giant step.
    // Power-of-two schedules require the reference rotation tree.
    if rhs.rotations != BsgsRotations::PerRotation
        || rhs.first_diagonal_plaintext().unwrap().rank().as_usize() != 0
        || !E::is_parallel()
        || res.size() < PARALLEL_EVAL_MIN_SIZE
        || res.rank().as_usize() != 1
        || module.n() < 8
        || res.n().as_usize() != module.n()
    {
        return false;
    }
    let base = rhs.first_diagonal_plaintext().unwrap().base2k().as_usize();
    let cols = res.rank().as_usize() + 1;
    let (offset_hi, offset_lo) = poulpy_core::cnv_offset_to_limb_offset(cnv_offset, base);
    let prod_size = poulpy_core::prod_dft_size(lhs.size(), rhs.first_diagonal_plaintext().unwrap().size(), offset_hi);
    let term_count = rhs.giant_steps.iter().filter(|g| !galois_is_identity(g.galois)).count();
    let giant_keys: Vec<_> = rhs
        .giant_steps
        .iter()
        .map(|gs| {
            (!galois_is_identity(gs.galois)).then(|| {
                keys.get_automorphism_key(galois_at(gs.galois, 2 * module.n() as i64), res.k())
                    .unwrap_or_else(|e| panic!("giant step of Galois element {}: {e}", gs.galois))
            })
        })
        .collect();
    if giant_keys.iter().flatten().any(|key| {
        key.base2k().as_usize() != base
            || key.base2k() != res.base2k()
            || key.stride() != 1
            || key.k_offset().0 != 0
            || key.dsize().as_usize() < 2
            || key.n().as_usize() != module.n()
            || key.rank_in().as_usize() != 1
            || key.rank_out().as_usize() != 1
    }) {
        return false;
    }
    // Preserve the extra live product limb without widening the key input window.
    let output_size = giant_keys
        .iter()
        .flatten()
        .map(|key| gglwe_product_accumulation_output_size(res, res, key, term_count, prod_size.saturating_sub(res.size())))
        .max()
        .unwrap_or(res.size());
    let lazy_size = output_size.max(prod_size);
    if lazy_size * cols > 128 {
        return false;
    }
    let (mut prod0, arena) = scratch.borrow().take_vec_znx_dft_scratch(module.n(), cols, prod_size);
    let (mut acc0, mut work0) = arena.take_vec_znx_dft_scratch(module.n(), cols, lazy_size);
    for col in 0..cols {
        module.vec_znx_dft_zero(&mut acc0, col);
    }
    for (g, key) in giant_keys.iter().enumerate() {
        P::accumulate_giant_prod(module, offset_hi, &mut prod0, lhs, &rhs.giant_steps[g], &mut work0);
        for (&lhs, &rhs) in babies[1..].iter().zip(&lts[1..]) {
            let (mut bucket, mut bucket_work) = work0.borrow().take_vec_znx_dft_scratch(module.n(), cols, prod_size);
            P::accumulate_giant_prod(module, offset_hi, &mut bucket, lhs, &rhs.giant_steps[g], &mut bucket_work);
            for col in 0..cols {
                module.vec_znx_dft_add_assign(&mut prod0, col, &bucket.to_backend_ref(), col);
            }
        }
        finish_giant(
            module,
            &mut acc0,
            &mut prod0,
            base,
            rhs.giant_steps[g].galois,
            key.as_ref(),
            output_size,
            term_count,
            &mut work0,
        );
    }
    let res_base = res.base2k().as_usize();
    let res_k = res.k().as_usize();
    res.set_canonical(true);
    let mut result = res.to_backend_mut();
    for col in 0..cols {
        consume(
            module,
            result.data_mut(),
            res_base,
            res_k,
            offset_lo,
            col,
            &mut acc0,
            col,
            base,
            &mut work0,
        );
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn finish_giant(
    module: &Module<BE>,
    acc: &mut VecZnxDftBackendMut<'_, BE, Standard>,
    prod: &mut VecZnxDftBackendMut<'_, BE, Standard>,
    base: usize,
    galois: i64,
    key: Option<&GLWEAutomorphismKeyPreparedBackendRef<'_, BE>>,
    output_size: usize,
    term_count: usize,
    scratch: &mut ScratchArena<'_, BE>,
) {
    let Some(key) = key else {
        let prod = VecZnxDft::from_shape(&**prod.data(), prod.shape());
        for col in 0..acc.cols() {
            module.vec_znx_dft_add_assign(acc, col, &prod, col);
        }
        return;
    };
    let output_size = output_size.min(key.size());
    let mask_size = prod.size().min(output_size);
    // Each normalized mask column is the gadget operand, at most `mask_size` full limbs.
    let (k_digit, dnum) = (key.k_digit(), key.dnum());
    let mask_k = TorusPrecision((mask_size * base) as u32);
    let operand_size = gglwe_gadget_input_size(key.base2k(), k_digit, dnum, mask_k, mask_size);
    let (mut a_dft, mut arena) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(module.n(), acc.cols() - 1, operand_size);
    {
        let (mut small, mut work) = arena.borrow().take_vec_znx_scratch(module.n(), 1, mask_size);
        for col in 1..acc.cols() {
            module.vec_znx_idft_normalize(&mut small, base, mask_size * base, 0, 0, prod, col, base, None, &mut work);
            gglwe_gadget_dft_apply(
                module,
                &mut a_dft,
                col - 1,
                &small.to_backend_ref(),
                0,
                key.base2k(),
                k_digit,
                dnum,
                mask_k,
                &mut work.borrow(),
            );
        }
    }

    let key = GGLWEPreparedToBackendRef::<BE>::to_backend_ref(&key);
    let plan = <Module<BE> as VecZnxDftAutomorphismPlan<BE, Standard>>::vec_znx_dft_automorphism_plan(
        module,
        module.n(),
        galois_at(galois, 2 * module.n() as i64),
    );
    let product_terms = module
        .n()
        .saturating_mul(key.dnum().as_usize())
        .saturating_mul(key.dsize().as_usize())
        .saturating_mul(term_count.max(1));
    let growth = if product_terms <= 1 {
        0
    } else {
        (usize::BITS - (product_terms - 1).leading_zeros()) as usize
    };
    let product_limbs = (2 * base + growth).div_ceil(base);
    let a_shape = a_dft.shape();
    let acc_shape = acc.shape();
    let body_shape = prod.shape();
    let a = VecZnxDft::<_, _, crate::NTT3x42Ifma, Standard>::from_shape(&**a_dft.data(), a_shape);
    let mut acc = VecZnxDft::<_, _, crate::NTT3x42Ifma, Standard>::from_shape(&mut **acc.data_mut(), acc_shape);
    let body = VecZnxDft::<_, _, crate::NTT3x42Ifma, Standard>::from_shape(&**prod.data(), body_shape);
    let data = key.data();
    let pmat = VmpPMat::<_, _, crate::NTT3x42Ifma, Standard>::from_data(
        &**data.data(),
        data.n(),
        data.rows(),
        data.cols_in(),
        data.cols_out(),
        data.size(),
        data.hint(),
    );
    let bytes = <Module<BE> as GGLWEProductReference<BE, Standard>>::gglwe_product_dft_tmp_bytes_reference(
        module,
        output_size,
        operand_size,
        &key,
    );
    let (tmp, _) = crate::hal_impl::take_host_typed::<BE, u64>(arena, bytes / 8);
    super::vmp::vmp_rotate_add::<_, E>(
        &mut acc,
        &a,
        key.dsize().as_usize(),
        product_limbs,
        &pmat,
        tmp,
        &super::vmp::RotatedOutput {
            plan: &plan,
            body,
            output_size,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn consume(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Standard>,
    res_base: usize,
    res_k: usize,
    offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, BE, Standard>,
    a_col: usize,
    base: usize,
    scratch: &mut ScratchArena<'_, BE>,
) {
    let n = a.n();
    let workers =
        poulpy_hal::execution::scratch_workers_within::<E>(a.size().min(8), 3 * n * size_of::<u64>(), scratch.available());
    let (tmp, _) = crate::hal_impl::take_host_typed::<BE, u64>(scratch.borrow(), workers * 3 * n);
    let shape = a.shape();
    let mut a = VecZnxDft::<_, _, crate::NTT3x42Ifma, Standard>::from_shape(&mut **a.data_mut(), shape);
    let shape = res.shape();
    let mut res = VecZnx::from_shape(&mut **res.data_mut(), shape);
    super::vec_znx_dft::idft_normalize_ifma::<_, E>(
        module.reinterpret(),
        &mut res,
        res_base,
        res_k,
        offset,
        res_col,
        &mut a,
        a_col,
        base,
        None,
        tmp,
    );
}
