use poulpy_hal::{
    layouts::{
        Module, Ring, RoundingWitness, ScalarZnxBackendRef, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxBigBackendRef,
    },
    oep::{
        HalVecZnxBigImpl, check_big_normalize, check_big_normalize_witnesses, check_columns, vec_znx_big_normalize_each,
        vec_znx_big_sum_columns_add_assign_derived,
    },
    prng::{PRNGId, refuse_prng},
    sampling::Noise,
    source::Source,
};

use super::operand::{
    TakenColumns, automorphism_map, big_column_mut, big_column_range, big_column_ref, check_embedding, column_mut, column_range,
    column_ref, empty_like, or_empty, permute_assign, scalar_column, scalar_column_range,
};
use super::sampling::big_add_noise_columns;
use crate::{
    NTT4x30Gpu,
    runtime::GpuRuntime,
    znx::{
        Column, KERNEL_RADIX, Term, col_weighted_sum, inner_sum, lincomb, normalize, normalize_columns, normalize_columns_taking,
        normalize_taking, permute, scalar_product, sum_columns,
    },
};

/// [`HalVecZnxBigImpl::vec_znx_big_normalize`] of one column, at every radix and with any witness.
#[allow(clippy::too_many_arguments)]
fn normalize_column<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, NTT4x30Gpu<RT>, R>,
    a_base2k: usize,
    a_col: usize,
    witness: Option<RoundingWitness<'_, NTT4x30Gpu<RT>, R>>,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) {
    // One shared check, with or without a witness, so that every backend refuses an invalid call alike before any write.
    check_big_normalize::<NTT4x30Gpu<RT>, R>(
        module,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_base2k,
        a_col,
        witness.as_ref(),
        <NTT4x30Gpu<RT> as HalVecZnxBigImpl<R>>::vec_znx_big_normalize_carry_tmp_bytes,
        scratch,
    );
    let taken = witness.map(|witness| TakenColumns::of(&witness));
    let a_column = big_column_ref(a, a_col);
    let source = |like: &Column| {
        a_column.unwrap_or_else(|| {
            let mut empty = empty_like(like);
            empty.words = 2;
            empty
        })
    };
    // The same walk of each coefficient writes the quotient and the remainder of a carry, or the source
    // limbs of a sum.
    match taken.flatten() {
        Some(columns) => {
            let res = column_mut(res, res_col).unwrap_or_else(|| columns.no_destination());
            normalize_taking::<RT>(&res, res_base2k, res_k, res_offset, columns.taken(), &source(&res), a_base2k);
        }
        None => {
            let Some(res) = column_mut(res, res_col) else { return };
            normalize::<RT>(&res, res_base2k, res_k, res_offset, &source(&res), a_base2k);
        }
    }
}

unsafe impl<RT: GpuRuntime, R: Ring> HalVecZnxBigImpl<R> for NTT4x30Gpu<RT> {
    fn vec_znx_big_from_small(
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::zero(&res));
    }

    fn vec_znx_big_add(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let a_columns = big_column_range(a, a_col, cols);
        let b_columns = big_column_range(b, b_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        let b = or_empty(b_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::plus(&b));
    }

    fn vec_znx_big_add_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        lincomb::<RT>(&res, res.first.size.min(a.first.size), Term::plus(&res), Term::plus(&a));
    }

    fn vec_znx_big_add_small_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        lincomb::<RT>(&res, res.first.size.min(a.first.size), Term::plus(&res), Term::plus(&a));
    }

    fn vec_znx_big_sub(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let a_columns = big_column_range(a, a_col, cols);
        let b_columns = big_column_range(b, b_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        let b = or_empty(b_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::minus(&b));
    }

    fn vec_znx_big_sub_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        lincomb::<RT>(&res, res.first.size.min(a.first.size), Term::plus(&res), Term::minus(&a));
    }

    fn vec_znx_big_sub_negate_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::minus(&res));
    }

    fn vec_znx_big_sub_small_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        lincomb::<RT>(&res, res.first.size.min(a.first.size), Term::plus(&res), Term::minus(&a));
    }

    fn vec_znx_big_sub_small_negate_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::minus(&res));
    }

    fn vec_znx_big_inner_sum(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_big_inner_sum");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_big_inner_sum");
        assert!(
            res_coeff < res.n() && res.size() <= a.size(),
            "vec_znx_big_inner_sum: operand shapes"
        );
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.expect("a supplies every result limb");
        inner_sum::<RT>(&res, res_coeff, &a);
    }

    fn vec_znx_big_col_weighted_sum(
        _module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        weights: &ScalarZnxBackendRef<'_, Self, R>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_big_col_weighted_sum");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_big_col_weighted_sum");
        assert!(
            cols <= a.cols().min(weights.n()),
            "vec_znx_big_col_weighted_sum: cols out of range"
        );
        assert!(
            weights_col < weights.cols(),
            "vec_znx_big_col_weighted_sum: weights_col out of range"
        );
        assert!(
            coeffs <= a.n().min(res.n()) && res.size() <= a.size(),
            "vec_znx_big_col_weighted_sum: operand shapes"
        );
        if cols == 0 {
            // The empty sum is zero even when `a` has no column 0.
            if let Some(res) = big_column_mut(res, res_col) {
                lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
            }
            return;
        }
        let a_column = column_ref(a, 0);
        let weights = scalar_column(weights, weights_col).expect("a nonempty sum has weights");
        // The kernel reads columns `0..cols`: the last one is checked against the storage as column 0 is.
        if cols > 1 {
            let _ = column_ref(a, cols - 1);
        }
        let Some(res) = big_column_mut(res, res_col) else { return };
        let a_col_stride = a.shape().n_full() as u32;
        let a0 = a_column.expect("a supplies every result limb");
        col_weighted_sum::<RT>(&res, &a0, a_col_stride, &weights.binding, weights.base, cols, coeffs);
    }

    fn vec_znx_big_scalar_product(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_big_scalar_product");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_big_scalar_product");
        assert!(b.n() == a.n(), "operand degree differs from the result degree");
        assert!(
            res.n() >= a.n() && res.size() <= a.size(),
            "vec_znx_big_scalar_product: operand shapes"
        );
        let a_columns = column_range(a, a_col, cols);
        let b_columns = scalar_column_range(b, b_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        let Some(b) = b_columns else { return };
        scalar_product::<RT>(&res, &a, &b);
    }

    fn vec_znx_big_negate(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(a.n() == res.n(), "operand degree differs from the result degree");
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::minus(&a), Term::zero(&a));
    }

    fn vec_znx_big_negate_assign(_module: &Module<Self>, cols: usize, a: &mut VecZnxBigBackendMut<'_, Self, R>, a_col: usize) {
        check_columns(cols, &[(a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        let Some(a) = big_column_range(a, a_col, cols) else { return };
        lincomb::<RT>(&a, a.first.size, Term::minus(&a), Term::zero(&a));
    }

    fn vec_znx_big_normalize_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_big_normalize(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_base2k: usize,
        a_col: usize,
        witnesses: &mut [RoundingWitness<'_, Self, R>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        check_big_normalize_witnesses::<Self, R>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witnesses, scratch,
        );
        if cols == 0 {
            return;
        }
        // One launch takes the radices of a kernel, and witnesses that are evenly spaced.
        let served = res.size() != 0 && res_base2k <= KERNEL_RADIX && a_base2k <= KERNEL_RADIX;
        let taken = TakenColumns::of_columns(witnesses);
        if !served || witnesses.is_empty() != taken.is_none() {
            return vec_znx_big_normalize_each(
                module,
                cols,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                a,
                a_base2k,
                a_col,
                witnesses,
                scratch,
                |res, res_col, a_col, witness, scratch| {
                    normalize_column(
                        module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witness, scratch,
                    )
                },
            );
        }
        check_big_normalize::<Self, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_base2k,
            a_col,
            None,
            <Self as HalVecZnxBigImpl<R>>::vec_znx_big_normalize_carry_tmp_bytes,
            scratch,
        );
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        let a = a_columns.unwrap_or_else(|| {
            let mut empty = or_empty(None, &res);
            empty.first.words = 2;
            empty
        });
        match taken {
            None => normalize_columns::<RT>(&res, res_base2k, res_k, res_offset, &a, a_base2k),
            Some(taken) => normalize_columns_taking::<RT>(&res, res_base2k, res_k, res_offset, taken.taken(), &a, a_base2k),
        }
    }

    fn vec_znx_big_add_small(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let (a, b) = (big_column_range(a, a_col, cols), column_range(b, b_col, cols));
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let (a, b) = (or_empty(a, &res), or_empty(b, &res));
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::plus(&b));
    }

    fn vec_znx_big_sub_small_a(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let (a, b) = (column_range(a, a_col, cols), big_column_range(b, b_col, cols));
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let (a, b) = (or_empty(a, &res), or_empty(b, &res));
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::minus(&b));
    }

    fn vec_znx_big_sub_small_b(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let (a, b) = (big_column_range(a, a_col, cols), column_range(b, b_col, cols));
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let (a, b) = (or_empty(a, &res), or_empty(b, &res));
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::minus(&b));
    }

    fn vec_znx_big_sum_columns_add_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        if cols <= 1 || a.n() != res.n() {
            return vec_znx_big_sum_columns_add_assign_derived::<Self, R>(module, cols, res, res_col, a, a_col);
        }
        check_columns(cols, &[(res_col, 0, res.cols()), (a_col, 1, a.cols())]);
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_mut(res, res_col) else { return };
        let Some(a) = a_columns else { return };
        sum_columns::<RT>(&res, &a);
    }

    fn vec_znx_big_normalize_carry_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        _quotient_size: usize,
        _remainder_size: usize,
    ) -> usize {
        0
    }

    fn vec_znx_big_automorphism(
        _module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_big_automorphism");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_big_automorphism");
        assert!(a.n() == res.n(), "operand degree differs from the result degree");
        let map = automorphism_map::<R>(k);
        let a_columns = big_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let a = or_empty(a_columns, &res);
        permute::<RT>(&res, &a, map);
    }

    fn vec_znx_big_automorphism_assign_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        a: &mut VecZnxBigBackendMut<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(a, "vec_znx_big_automorphism_assign");
        let map = automorphism_map::<R>(k);
        let Some(a) = big_column_range(a, a_col, cols) else { return };
        permute_assign(module, &a, map, false);
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        noise: Noise,
        source: &mut Source,
    ) {
        noise.check_add(module.n(), cols, base2k, k, res, res_col);
        if cols == 0 {
            return;
        }
        match module.sampling_prngs().noise {
            PRNGId::ChaCha8 => big_add_noise_columns(module, cols, base2k, k, res, res_col, noise, source),
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }
}
