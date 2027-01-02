//! Default bodies of the operations on several consecutive columns: the operation on each column, in increasing order.
//! Every column is checked before the first is written.

use std::ops::Range;

use crate::{
    layouts::*,
    oep::{
        HalCnvImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxCIImpl, HalVecZnxDftImpl,
        HalVecZnxImpl, check_big_normalize, check_idft_normalize,
    },
    sampling::{Distribution, Noise},
    source::Source,
};

/// Checks that the `cols` columns `first, first + step, ..` of every `(first, step, count)` operand lie below its `count`.
///
/// # Panics
///
/// On a column out of range.
#[doc(hidden)]
pub fn check_columns(cols: usize, operands: &[(usize, usize, usize)]) {
    assert!(
        operands.iter().all(|&operand| columns_in_range(cols, operand)),
        "operand column out of range"
    );
}

/// Whether the `cols` columns `first, first + step, ..` lie below `count`.
fn columns_in_range(cols: usize, (first, step, count): (usize, usize, usize)) -> bool {
    let Some(last) = cols.checked_sub(1) else { return true };
    let last = last.checked_mul(step).and_then(|last| last.checked_add(first));
    last.is_some_and(|last| last < count)
}

/// [`check_columns`] of a convolution, in its words: the `res_cols` columns of the result from `first` on, `res` being
/// `(res_cols, first, count)`, and the `cols` columns of the left and the right operand.
///
/// # Panics
///
/// On a column out of range.
#[doc(hidden)]
pub fn check_cnv_columns(res: (usize, usize, usize), cols: usize, a: (usize, usize, usize), b: (usize, usize, usize)) {
    assert!(columns_in_range(cols, a), "convolution: left operand column out of range");
    assert!(columns_in_range(cols, b), "convolution: right operand column out of range");
    let (res_cols, first, count) = res;
    assert!(
        columns_in_range(res_cols, (first, 1, count)),
        "convolution: result column out of range"
    );
}

/// [`vec_znx_zero`](crate::oep::HalVecZnxImpl::vec_znx_zero) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_zero_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::vec_znx_zero(module, res, res_col + col);
    }
}

/// [`vec_znx_copy`](crate::oep::HalVecZnxImpl::vec_znx_copy) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_copy_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_copy(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_copy`](crate::oep::HalVecZnxImpl::vec_znx_copy) of consecutive columns, each into column 0 of a vector of its own,
/// one call per column.
#[doc(hidden)]
pub fn vec_znx_copy_columns_to_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut [VecZnxBackendMut<'_, BE, Rg>],
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_copy_columns_to::<BE, Rg>(res, a, a_col);
    for (col, res) in res.iter_mut().enumerate() {
        BE::vec_znx_copy(module, res, 0, a, a_col + col);
    }
}

/// Checks the operands of [`vec_znx_copy_columns_to_derived`], whose destinations differ in shape.
///
/// # Panics
///
/// On a column out of range, or a destination of another degree than `a`.
#[doc(hidden)]
pub fn check_copy_columns_to<BE: Backend, Rg: Ring>(
    res: &[VecZnxBackendMut<'_, BE, Rg>],
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) {
    check_columns(res.len(), &[(a_col, 1, a.cols())]);
    for res in res {
        check_columns(1, &[(0, 1, res.cols())]);
        assert!(res.n() == a.n(), "operand degree differs from the result degree");
    }
}

/// [`vec_znx_add_assign`](crate::oep::HalVecZnxImpl::vec_znx_add_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_add_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_add_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_normalize`](crate::oep::HalVecZnxImpl::vec_znx_normalize) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_normalize_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + col,
            a,
            a_base2k,
            a_col + col,
            &mut scratch.borrow(),
        );
    }
}

/// [`vec_znx_normalize_assign`](crate::oep::HalVecZnxImpl::vec_znx_normalize_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_normalize_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    a_offset: i64,
    a: &mut VecZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_normalize_assign(module, base2k, k, a_offset, a, a_col + col, &mut scratch.borrow());
    }
}

/// [`vec_znx_rsh`](crate::oep::HalVecZnxImpl::vec_znx_rsh) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_rsh_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_rsh(module, base2k, k, res, res_col + col, a, a_col + col, &mut scratch.borrow());
    }
}

/// [`vec_znx_gadget_decompose`](crate::oep::HalVecZnxImpl::vec_znx_gadget_decompose) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_gadget_decompose_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    base2k: usize,
    k_digit: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_gadget_decompose(
            module,
            res,
            res_col + col,
            a,
            a_col + col,
            base2k,
            k_digit,
            &mut scratch.borrow(),
        );
    }
}

/// [`vec_znx_automorphism`](crate::oep::HalVecZnxImpl::vec_znx_automorphism) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_automorphism_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    k: i64,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_automorphism(module, k, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_automorphism_assign`](crate::oep::HalVecZnxImpl::vec_znx_automorphism_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_automorphism_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    k: i64,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::vec_znx_automorphism_assign(module, k, res, res_col + col, &mut scratch.borrow());
    }
}

/// [`vec_znx_switch_ring`](crate::oep::HalVecZnxImpl::vec_znx_switch_ring) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_switch_ring_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_switch_ring(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_ci_embed`](crate::oep::HalVecZnxCIImpl::vec_znx_ci_embed) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_ci_embed_columns_derived<BE>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, ConjugateInvariant>,
    a_col: usize,
) where
    BE: HalVecZnxCIImpl,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_ci_embed(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_big_add_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_add_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_add_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_add_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_big_add_small`](crate::oep::HalVecZnxBigImpl::vec_znx_big_add_small) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_add_small_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_add_small(module, res, res_col + col, a, a_col + col, b, b_col + col);
    }
}

/// [`vec_znx_big_add_small_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_add_small_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_add_small_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_add_small_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_big_sub_small_a`](crate::oep::HalVecZnxBigImpl::vec_znx_big_sub_small_a) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_sub_small_a_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBigBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_sub_small_a(module, res, res_col + col, a, a_col + col, b, b_col + col);
    }
}

/// [`vec_znx_big_sub_small_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_sub_small_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_sub_small_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_sub_small_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_big_sub_small_negate_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_sub_small_negate_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_sub_small_negate_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_sub_small_negate_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// Checks that `witnesses` has one element per column, or none at all.
///
/// # Panics
///
/// On another count.
#[doc(hidden)]
pub fn check_witnesses<BE: Backend, Rg: Ring>(cols: usize, witnesses: &[RoundingWitness<'_, BE, Rg>]) {
    assert!(
        witnesses.is_empty() || witnesses.len() == cols,
        "a rounding of several columns takes one witness per column, or none"
    );
}

/// [`vec_znx_big_normalize`](crate::oep::HalVecZnxBigImpl::vec_znx_big_normalize) on `cols` consecutive columns, one call
/// per column, each with its witness.
#[doc(hidden)]
pub fn vec_znx_big_normalize_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    witnesses: &mut [RoundingWitness<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    check_witnesses(cols, witnesses);
    // The witnesses differ from a column to the next, so the checks of the first call do not cover the others.
    for (col, witness) in witnesses.iter().enumerate() {
        check_big_normalize::<BE, Rg>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + col,
            a,
            a_base2k,
            a_col + col,
            Some(witness),
            BE::vec_znx_big_normalize_carry_tmp_bytes,
            scratch,
        );
    }
    for col in 0..cols {
        BE::vec_znx_big_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + col,
            a,
            a_base2k,
            a_col + col,
            witnesses.get_mut(col).map(RoundingWitness::reborrow),
            &mut scratch.borrow(),
        );
    }
}

/// [`vec_znx_big_automorphism_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_automorphism_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_big_automorphism_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    k: i64,
    a: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_automorphism_assign(module, k, a, a_col + col, &mut scratch.borrow());
    }
}

/// [`vec_znx_dft_apply`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_apply) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_apply_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    step: usize,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_apply(module, step, offset, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_apply`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_apply) of the columns from `a_col` on, taken in the order
/// `order`, into consecutive ones, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_apply_columns_ordered_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    step: usize,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    order: &[usize],
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns_ordered((res_col, res.cols()), (a_col, a.cols()), order);
    for (col, &from) in order.iter().enumerate() {
        BE::vec_znx_dft_apply(module, step, offset, res, res_col + col, a, a_col + from);
    }
}

/// [`check_columns`] of a form that reads the columns `a_col + order[c]`: `res` and `a` are `(first, count)`.
///
/// # Panics
///
/// On a column out of range.
#[doc(hidden)]
pub fn check_columns_ordered((res_col, res_cols): (usize, usize), (a_col, a_cols): (usize, usize), order: &[usize]) {
    check_columns(order.len(), &[(res_col, 1, res_cols)]);
    let last = order.iter().max().map_or(0, |&last| last.saturating_add(1));
    check_columns(last, &[(a_col, 1, a_cols)]);
}

/// [`vec_znx_idft_apply`](crate::oep::HalVecZnxDftImpl::vec_znx_idft_apply) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_idft_apply_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_idft_apply(module, res, res_col + col, a, a_col + col, &mut scratch.borrow());
    }
}

/// [`vec_znx_dft_add_assign`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_add_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_add_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_add_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_sub_assign`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_sub_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_sub_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_sub_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_sub_negate_assign`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_sub_negate_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_sub_negate_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_sub_negate_assign(module, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_copy`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_copy) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_copy_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    step: usize,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_copy(module, step, offset, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_zero`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_zero) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_zero_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_zero(module, res, res_col + col);
    }
}

/// [`vec_znx_dft_automorphism_with_plan`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_automorphism_with_plan) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_columns_with_plan_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    plan: &BE::AutomorphismPlan,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_automorphism_with_plan(module, plan, res, res_col + col, a, a_col + col);
    }
}

/// [`vec_znx_dft_automorphism_add_with_plan`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_automorphism_add_with_plan) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_columns_add_with_plan_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    plan: &BE::AutomorphismPlan,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_automorphism_add_with_plan(module, plan, res, res_col + col, a, a_col + col, &mut scratch.borrow());
    }
}

/// [`svp_ppol_prepare`](crate::oep::HalSvpImpl::svp_ppol_prepare) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn svp_ppol_prepare_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut SvpPPolBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalSvpImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::svp_ppol_prepare(module, res, res_col + col, a, a_col + col);
    }
}

/// [`svp_ppol_copy`](crate::oep::HalSvpImpl::svp_ppol_copy) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn svp_ppol_copy_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut SvpPPolBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &SvpPPolBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalSvpImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::svp_ppol_copy(module, res, res_col + col, a, a_col + col);
    }
}

/// [`svp_apply_dft_to_dft`](crate::oep::HalSvpImpl::svp_apply_dft_to_dft) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn svp_apply_dft_to_dft_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &SvpPPolBackendRef<'_, BE, Rg>,
    a_col: usize,
    a_step: usize,
    b: &VecZnxDftBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalSvpImpl<Rg>,
{
    check_columns(
        cols,
        &[(res_col, 1, res.cols()), (a_col, a_step, a.cols()), (b_col, 1, b.cols())],
    );
    for col in 0..cols {
        BE::svp_apply_dft_to_dft(module, res, res_col + col, a, a_col + col * a_step, b, b_col + col);
    }
}

/// [`svp_apply_dft_to_dft_assign`](crate::oep::HalSvpImpl::svp_apply_dft_to_dft_assign) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn svp_apply_dft_to_dft_columns_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &SvpPPolBackendRef<'_, BE, Rg>,
    a_col: usize,
    a_step: usize,
) where
    BE: HalSvpImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, a_step, a.cols())]);
    for col in 0..cols {
        BE::svp_apply_dft_to_dft_assign(module, res, res_col + col, a, a_col + col * a_step);
    }
}

/// [`cnv_apply_dft`](crate::oep::HalCnvImpl::cnv_apply_dft) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn cnv_apply_dft_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_step: usize,
    b_galois: i64,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    check_cnv_columns(
        (cols, res_col, res.cols()),
        cols,
        (a_col, 1, a.cols()),
        (b_col, b_step, b.cols()),
    );
    for col in 0..cols {
        BE::cnv_apply_dft(
            module,
            cnv_offset,
            res,
            res_col + col,
            a,
            a_col + col,
            b,
            b_col + col * b_step,
            b_galois,
            &mut scratch.borrow(),
        );
    }
}

/// [`cnv_apply_dft_add`](crate::oep::HalCnvImpl::cnv_apply_dft_add) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn cnv_apply_dft_columns_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_step: usize,
    b_galois: i64,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    check_cnv_columns(
        (cols, res_col, res.cols()),
        cols,
        (a_col, 1, a.cols()),
        (b_col, b_step, b.cols()),
    );
    for col in 0..cols {
        BE::cnv_apply_dft_add(
            module,
            cnv_offset,
            res,
            res_col + col,
            a,
            a_col + col,
            b,
            b_col + col * b_step,
            b_galois,
            &mut scratch.borrow(),
        );
    }
}

/// [`cnv_by_const_apply`](crate::oep::HalCnvImpl::cnv_by_const_apply) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn cnv_by_const_apply_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::cnv_by_const_apply(
            module,
            cnv_offset,
            res,
            res_col + col,
            a,
            a_col + col,
            b,
            b_col,
            &mut scratch.borrow(),
        );
    }
}

/// [`cnv_by_const_apply_add`](crate::oep::HalCnvImpl::cnv_by_const_apply_add) on `cols` consecutive columns, one call per column.
#[doc(hidden)]
pub fn cnv_by_const_apply_columns_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::cnv_by_const_apply_add(
            module,
            cnv_offset,
            res,
            res_col + col,
            a,
            a_col + col,
            b,
            b_col,
            &mut scratch.borrow(),
        );
    }
}

/// [`vec_znx_idft_normalize`](crate::oep::HalVecZnxDftImpl::vec_znx_idft_normalize) on `cols` consecutive columns, one
/// call per column, the first ones plus the columns `addend` names, each with its witness.
#[doc(hidden)]
pub fn vec_znx_idft_normalize_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, BE, Rg>, Range<usize>)>,
    witnesses: &mut [RoundingWitness<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    check_addend_columns::<BE, Rg>(cols, &addend);
    check_idft_normalize_witnesses::<BE, Rg>(
        module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, &addend, witnesses, scratch,
    );
    for col in 0..cols {
        BE::vec_znx_idft_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + col,
            a,
            a_col + col,
            a_base2k,
            addend_of::<BE, Rg>(&addend, col),
            witnesses.get_mut(col).map(RoundingWitness::reborrow),
            &mut scratch.borrow(),
        );
    }
}

/// The column of an addend of [`vec_znx_idft_normalize_columns_derived`] that joins column `col` of the range.
#[doc(hidden)]
pub fn addend_of<'a, 'b, BE: Backend, Rg: Ring>(
    addend: &Option<(&'a VecZnxBackendRef<'b, BE, Rg>, Range<usize>)>,
    col: usize,
) -> Option<(&'a VecZnxBackendRef<'b, BE, Rg>, usize)> {
    let (addend, range) = addend.as_ref()?;
    Some((*addend, range.clone().nth(col)?))
}

/// Checks every witness of [`vec_znx_idft_normalize_columns_derived`] before the first column is written: they differ from a
/// column to the next, so the checks of the first call do not cover the others.
///
/// # Panics
///
/// On neither one witness per column nor none, and as [`check_idft_normalize`] on each column with its witness.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn check_idft_normalize_witnesses<BE: HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxDftBackendMut<'_, BE, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: &Option<(&VecZnxBackendRef<'_, BE, Rg>, Range<usize>)>,
    witnesses: &[RoundingWitness<'_, BE, Rg>],
    scratch: &ScratchArena<'_, BE>,
) {
    check_witnesses(cols, witnesses);
    for (col, witness) in witnesses.iter().enumerate() {
        check_idft_normalize::<BE, Rg>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + col,
            a,
            a_col + col,
            a_base2k,
            addend_of::<BE, Rg>(addend, col),
            Some(witness),
            BE::vec_znx_idft_normalize_tmp_bytes,
            BE::vec_znx_idft_normalize_carry_tmp_bytes,
            scratch,
        );
    }
}

/// Where [`vec_znx_idft_normalize_pairs_derived`] reads the product of each pair `i <= j` of `cols` columns, in row order: the
/// column of `diag`, or of `cross`, from the first one it reads there.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairSource {
    Diag(usize),
    Cross(usize),
}

impl PairSource {
    pub fn all(cols: usize) -> impl Iterator<Item = Self> {
        let mut crossed = 0..;
        // A pair `i <= j` is the pair `i < j + 1` of one more column.
        pairs(cols + 1).map(move |(i, j)| match j - 1 == i {
            true => Self::Diag(i),
            false => Self::Cross(crossed.next().expect("an unbounded range")),
        })
    }
}

/// [`vec_znx_idft_normalize`](crate::oep::HalVecZnxDftImpl::vec_znx_idft_normalize) on the products of every pair of `cols`
/// columns, one call per pair, each with its witness.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_idft_normalize_pairs_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    diag: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    diag_col: usize,
    cross: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    cross_col: usize,
    a_base2k: usize,
    witnesses: &mut [RoundingWitness<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_idft_normalize_pairs::<BE, Rg>(
        module, cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses, scratch,
    );
    let mut normalize = |c: usize, a: &mut VecZnxDftBackendMut<'_, BE, Rg>, a_col: usize| {
        BE::vec_znx_idft_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + c,
            a,
            a_col,
            a_base2k,
            None,
            witnesses.get_mut(c).map(RoundingWitness::reborrow),
            &mut scratch.borrow(),
        )
    };
    for (c, source) in PairSource::all(cols).enumerate() {
        match source {
            PairSource::Diag(i) => normalize(c, diag, diag_col + i),
            PairSource::Cross(r) => normalize(c, cross, cross_col + r),
        }
    }
}

/// Checks a call of [`vec_znx_idft_normalize_pairs_derived`] before its first column is written.
///
/// # Panics
///
/// On a column out of range, sources of different limb counts, neither one witness per pair nor none, and as
/// [`check_idft_normalize`] at every pair.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn check_idft_normalize_pairs<BE: HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    diag: &VecZnxDftBackendMut<'_, BE, Rg>,
    diag_col: usize,
    cross: &VecZnxDftBackendMut<'_, BE, Rg>,
    cross_col: usize,
    a_base2k: usize,
    witnesses: &[RoundingWitness<'_, BE, Rg>],
    scratch: &ScratchArena<'_, BE>,
) {
    let count = cols * (cols + 1) / 2;
    check_columns(cols, &[(diag_col, 1, diag.cols())]);
    check_columns(count - cols, &[(cross_col, 1, cross.cols())]);
    check_columns(count, &[(res_col, 1, res.cols())]);
    assert!(
        diag.size() == cross.size(),
        "vec_znx_idft_normalize_pairs: the products differ in limbs"
    );
    check_witnesses(count, witnesses);
    let check = |c: usize, a: &VecZnxDftBackendMut<'_, BE, Rg>, a_col: usize| {
        check_idft_normalize::<BE, Rg>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col + c,
            a,
            a_col,
            a_base2k,
            None,
            witnesses.get(c),
            BE::vec_znx_idft_normalize_tmp_bytes,
            BE::vec_znx_idft_normalize_carry_tmp_bytes,
            scratch,
        )
    };
    for (c, source) in PairSource::all(cols).enumerate() {
        match source {
            PairSource::Diag(i) => check(c, diag, diag_col + i),
            PairSource::Cross(r) => check(c, cross, cross_col + r),
        }
    }
}

/// Checks the columns an addend of [`vec_znx_idft_normalize_columns_derived`] names.
///
/// # Panics
///
/// On more columns than `cols`, or one out of range.
#[doc(hidden)]
pub fn check_addend_columns<BE: Backend, Rg: Ring>(cols: usize, addend: &Option<(&VecZnxBackendRef<'_, BE, Rg>, Range<usize>)>) {
    if let Some((addend, range)) = addend {
        assert!(
            range.len() <= cols && range.end <= addend.cols(),
            "vec_znx_idft_normalize: addend column out of range"
        );
    }
}

/// `res[res_col]` += the sum of `cols` consecutive columns of `a`, one `vec_znx_big_add_assign` per column.
#[doc(hidden)]
pub fn vec_znx_big_sum_columns_add_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 0, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_add_assign(module, res, res_col, a, a_col + col);
    }
}

/// `res[res_col]` -= the sum of `cols` consecutive columns of `a`, one `vec_znx_dft_sub_assign` per column.
#[doc(hidden)]
pub fn vec_znx_dft_sum_columns_sub_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols, &[(res_col, 0, res.cols()), (a_col, 1, a.cols())]);
    for col in 0..cols {
        BE::vec_znx_dft_sub_assign(module, res, res_col, a, a_col + col);
    }
}

/// [`cnv_apply_dft_sum`](crate::oep::HalCnvImpl::cnv_apply_dft_sum) on `cols` consecutive columns, one call per column,
/// the columns of the left operands advanced in `terms`.
#[doc(hidden)]
pub fn cnv_apply_dft_sum_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    terms: &mut [CnvDftAccTerm<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for term in terms.iter() {
        check_columns(cols, &[(term.a_col, 1, term.a.cols())]);
    }
    for col in 0..cols {
        BE::cnv_apply_dft_sum(module, cnv_offset, res, res_col + col, terms, &mut scratch.borrow());
        terms.iter_mut().for_each(|term| term.a_col += 1);
    }
    terms.iter_mut().for_each(|term| term.a_col -= cols);
}

/// [`scalar_znx_automorphism`](crate::oep::HalScalarZnxImpl::scalar_znx_automorphism) on `cols` consecutive columns:
/// `vec_znx_automorphism_columns` with `res` and `a` read as one-limb `VecZnx`.
#[doc(hidden)]
pub fn scalar_znx_automorphism_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    k: i64,
    res: &mut ScalarZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalScalarZnxImpl<Rg>,
{
    BE::vec_znx_automorphism_columns(
        module,
        cols,
        k,
        &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Rg>(res),
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(a),
        a_col,
    );
}

/// [`scalar_znx_ci_embed`](crate::oep::HalScalarZnxCIImpl::scalar_znx_ci_embed) on `cols` consecutive columns:
/// `vec_znx_ci_embed_columns` with `res` and `a` read as one-limb `VecZnx`.
#[doc(hidden)]
pub fn scalar_znx_ci_embed_columns_derived<BE>(
    module: &Module<BE>,
    cols: usize,
    res: &mut ScalarZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, ConjugateInvariant>,
    a_col: usize,
) where
    BE: HalScalarZnxCIImpl,
{
    BE::vec_znx_ci_embed_columns(
        module,
        cols,
        &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(res),
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, ConjugateInvariant>(a),
        a_col,
    );
}

/// The pairs `(i, j)`, `i < j`, of `cols` columns in row order: `(0,1), (0,2), .., (1,2), ..`.
fn pairs(cols: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..cols).flat_map(move |i| (i + 1..cols).map(move |j| (i, j)))
}

/// Subtracts both columns of every pair of `cols` consecutive columns of `a`, two
/// [`vec_znx_dft_sub_assign`](crate::oep::HalVecZnxDftImpl::vec_znx_dft_sub_assign) per pair.
#[doc(hidden)]
pub fn vec_znx_dft_sub_pairs_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    check_columns(cols * cols.saturating_sub(1) / 2, &[(res_col, 1, res.cols())]);
    check_columns(cols, &[(a_col, 1, a.cols())]);
    for (c, (i, j)) in pairs(cols).enumerate() {
        BE::vec_znx_dft_sub_assign(module, res, res_col + c, a, a_col + i);
        BE::vec_znx_dft_sub_assign(module, res, res_col + c, a, a_col + j);
    }
}

/// [`svp_apply_dft_to_dft`](crate::oep::HalSvpImpl::svp_apply_dft_to_dft) of every pair `i <= j` of `cols` consecutive
/// columns, one call per pair.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn svp_apply_dft_to_dft_pairs_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &SvpPPolBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxDftBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalSvpImpl<Rg>,
{
    check_columns(cols * (cols + 1) / 2, &[(res_col, 1, res.cols())]);
    check_columns(cols, &[(a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    // A pair `i <= j` is the pair `i < j + 1` of one more column.
    for (c, (i, j)) in pairs(cols + 1).enumerate() {
        BE::svp_apply_dft_to_dft(module, res, res_col + c, a, a_col + j - 1, b, b_col + i);
    }
}

/// [`cnv_pairwise_apply_dft`](crate::oep::HalCnvImpl::cnv_pairwise_apply_dft) of every pair of `cols` consecutive
/// columns, one call per pair.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cnv_pairwise_apply_dft_pairs_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    let count = cols * cols.saturating_sub(1) / 2;
    check_cnv_columns((count, res_col, res.cols()), cols, (col, 1, a.cols()), (col, 1, b.cols()));
    for (c, (i, j)) in pairs(cols).enumerate() {
        BE::cnv_pairwise_apply_dft(module, cnv_offset, res, res_col + c, a, b, col + i, col + j, scratch);
    }
}

/// [`vec_znx_fill_uniform_source`](crate::oep::HalVecZnxImpl::vec_znx_fill_uniform_source) on `cols` consecutive columns,
/// one call per column.
#[doc(hidden)]
pub fn vec_znx_fill_uniform_source_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    source: &mut Source,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::vec_znx_fill_uniform_source(module, base2k, k, res, res_col + col, source);
    }
}

/// [`vec_znx_big_add_noise`](crate::oep::HalVecZnxBigImpl::vec_znx_big_add_noise) on `cols` consecutive columns, one
/// seed and one call per column.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_add_noise_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    noise: Noise,
    source: &mut Source,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::vec_znx_big_add_noise(module, base2k, k, res, res_col + col, noise, &source.new_private_seed());
    }
}

/// [`scalar_znx_fill_distribution`](crate::oep::HalScalarZnxImpl::scalar_znx_fill_distribution) on `cols` consecutive
/// columns, one seed and one call per column.
#[doc(hidden)]
pub fn scalar_znx_fill_distribution_columns_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut ScalarZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    dist: Distribution,
    source: &mut Source,
) where
    BE: HalScalarZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for col in 0..cols {
        BE::scalar_znx_fill_distribution(module, res, res_col + col, dist, &source.new_private_seed());
    }
}
