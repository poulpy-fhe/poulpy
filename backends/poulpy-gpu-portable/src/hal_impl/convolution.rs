use poulpy_hal::{
    layouts::{
        CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, Module, Ring,
        ScratchArena, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxDftBackendMut, assert_dense, check_cnv_dft_term,
        check_cnv_dft_terms, check_degree, check_embedded_degree,
    },
    oep::{HalCnvImpl, check_cnv_columns, check_columns},
};

use super::operand::{
    all_blocks, all_dft_blocks, big_column_range, cnv_left_column, cnv_left_column_range, cnv_left_overwritten, cnv_right_column,
    cnv_right_overwritten, column_range, column_ref, dft_column_mut, dft_column_range, empty_dft_like,
};
use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{
        DftColumn, DftTerm, Substitution, TensorPair, combine, convolution, convolution_pairwise, convolution_sum,
        convolution_tensor, convolution_tensor_sum, convolution_tensor_sum_fits, forward,
    },
    runtime::GpuRuntime,
    znx::{Term, convolution_by_const, lincomb},
};

/// The checks of the reference composition of [`glwe_mul_columns`], two
/// `cnv_apply_dft` into `diag` and one `cnv_pairwise_apply_dft` into `cross`,
/// in its order.
fn check_mul_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    diag: &VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    cross: &VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a: &CnvPVecLBackendRef<'_, NTT4x30Gpu<RT>, R>,
    b: &CnvPVecRBackendRef<'_, NTT4x30Gpu<RT>, R>,
) {
    type BE<RT> = NTT4x30Gpu<RT>;
    for col in [0, 1] {
        check_degree::<BE<RT>>(module.n(), diag.n());
        check_cnv_dft_term::<BE<RT>, R>(diag.n(), a, col, b, col, 1);
        assert!(col < diag.cols(), "convolution: result column out of range");
    }
    check_degree::<BE<RT>>(module.n(), cross.n());
    for col in [0, 1] {
        check_cnv_dft_term::<BE<RT>, R>(cross.n(), a, col, b, col, 1);
    }
    assert!(cross.cols() > 0, "operand column out of range");
}

/// The three product columns of a rank-1 tensor in one launch: columns 0 and 1
/// of `diag` receive `a0 * b0` and `a1 * b1`, column 0 of `cross` receives
/// `(a0 + a1) * (b0 + b1) - diag0 - diag1`. A square reads the left prepared
/// form on both sides: `a` and `b` then prepare one operand
/// (`GLWETensoringImpl::glwe_square_operand_prepare`), and `b` is only checked.
// The body of the core hooks `GLWETensoringImpl::glwe_mul_columns` and `glwe_square_columns`.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) fn glwe_mul_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset: usize,
    diag: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    cross: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a: &CnvPVecLBackendRef<'_, NTT4x30Gpu<RT>, R>,
    b: &CnvPVecRBackendRef<'_, NTT4x30Gpu<RT>, R>,
    square: bool,
) {
    check_mul_columns(module, diag, cross, a, b);
    let column = |column: Option<DftColumn>| column.expect("glwe_mul_columns: an operand holds no storage");
    let (b0, b1) = if square {
        (column(cnv_left_column(a, 0)), column(cnv_left_column(a, 1)))
    } else {
        (column(cnv_right_column(b, 0)), column(cnv_right_column(b, 1)))
    };
    convolution_tensor::<RT>(
        &column(dft_column_mut(diag, 0)),
        &column(dft_column_mut(diag, 1)),
        &column(dft_column_mut(cross, 0)),
        &column(cnv_left_column(a, 0)),
        &column(cnv_left_column(a, 1)),
        &b0,
        &b1,
        cnv_offset,
    );
}

/// [`glwe_mul_columns`] of `first` and of every pair of `rest`, summed into
/// `diag` and `cross` in launches of several pairs, which share the shape of
/// `first`: `false`, with nothing written and `rest` unread, when `first` has
/// no such form.
// The body of the core hook `GLWETensoringImpl::glwe_mul_columns_sum`.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
#[allow(clippy::type_complexity)]
pub(crate) fn glwe_mul_columns_sum<'p, RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset: usize,
    diag: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    cross: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    first: (
        CnvPVecLBackendRef<'p, NTT4x30Gpu<RT>, R>,
        CnvPVecRBackendRef<'p, NTT4x30Gpu<RT>, R>,
    ),
    rest: &mut dyn Iterator<
        Item = (
            CnvPVecLBackendRef<'p, NTT4x30Gpu<RT>, R>,
            CnvPVecRBackendRef<'p, NTT4x30Gpu<RT>, R>,
        ),
    >,
) -> bool {
    let column = |column: Option<DftColumn>| column.expect("glwe_mul_columns_sum: an operand holds no storage");
    let columns_of = |(a, b): (
        CnvPVecLBackendRef<'p, NTT4x30Gpu<RT>, R>,
        CnvPVecRBackendRef<'p, NTT4x30Gpu<RT>, R>,
    )| {
        check_mul_columns(module, diag, cross, &a, &b);
        [
            column(cnv_left_column(&a, 0)),
            column(cnv_left_column(&a, 1)),
            column(cnv_right_column(&b, 0)),
            column(cnv_right_column(&b, 1)),
        ]
    };
    let mut columns: Vec<TensorPair> = vec![columns_of(first)];
    if !convolution_tensor_sum_fits(&columns) {
        return false;
    }
    columns.extend(rest.map(columns_of));
    convolution_tensor_sum::<RT>(
        &column(dft_column_mut(diag, 0)),
        &column(dft_column_mut(diag, 1)),
        &column(dft_column_mut(cross, 0)),
        &columns,
        cnv_offset,
    );
    true
}

/// The sums of the `terms` into the `cols` columns of `res` from `res_col` on, or added to them with `accumulate`, each
/// term reading the next column of its left operand for each column.
pub(crate) fn sum_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    terms: &[CnvDftAccTerm<'_, NTT4x30Gpu<RT>, R>],
    accumulate: bool,
) {
    check_columns(cols, &[(res_col, 1, res.cols())]);
    for term in terms {
        check_columns(cols, &[(term.a_col, 1, term.a.cols())]);
    }
    if cols == 0 {
        return;
    }
    check_degree::<NTT4x30Gpu<RT>>(module.n(), res.n());
    check_cnv_dft_terms::<NTT4x30Gpu<RT>, R>(res.n(), terms);
    // Every operand is looked up, and checked, before an empty one returns.
    let columns: Vec<_> = terms
        .iter()
        .filter_map(|term| {
            let (a, b) = (
                cnv_left_column_range(&term.a, term.a_col, cols),
                cnv_right_column(&term.b, term.b_col),
            );
            Some((a?, b?, right_plan(module, &term.b, term.b_galois)))
        })
        .collect();
    let Some(res) = dft_column_range(res, res_col, cols) else {
        return;
    };
    let step = handle(module).convolution_capacity_step();
    if !convolution_sum::<RT>(&res, columns, cnv_offset, accumulate, step) && !accumulate {
        combine::<RT>(&res, res.size, DftTerm::zero(&res), DftTerm::zero(&res));
    }
}

/// The checks of `cnv_pvec_self_prepare`, then its left form alone, `None` when
/// `left` holds no storage: the first half of `cnv_pvec_self_prepare`, and the
/// preparation of a square (`GLWETensoringImpl::glwe_square_operand_prepare`), which
/// reads the left form on both sides and leaves `right` unwritten.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) fn cnv_pvec_self_prepare_left<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    left: &mut CnvPVecLBackendMut<'_, NTT4x30Gpu<RT>, R>,
    right: &CnvPVecRBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
) -> Option<DftColumn> {
    assert!(
        right.size() == left.size(),
        "cnv_pvec_self_prepare: right.size() != left.size()"
    );
    assert!(
        right.cols() == left.cols(),
        "cnv_pvec_self_prepare: right.cols() != left.cols()"
    );
    assert!(right.n() == left.n(), "cnv_pvec_self_prepare: right.n() != left.n()");
    assert!(a.cols() == left.cols(), "cnv_pvec_self_prepare: left.cols() != a.cols()");
    check_prepare(module, left.n(), a, false);
    let left0 = cnv_left_overwritten(left)?;
    prepare(module, &left0, left.cols(), a);
    Some(left0)
}

/// The checks of `cnv_prepare_*` into a prepared vector of degree `res_n`,
/// made before its view is taken: a view that overwrites a zeroed buffer
/// drops the fill it owes. `embeds`, set by the right prepare, admits `a` of
/// any power-of-two degree dividing `res_n`, through [`check_embedded_degree`].
fn check_prepare<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res_n: usize,
    a: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
    embeds: bool,
) {
    assert_dense(a, "cnv_prepare");
    check_degree::<NTT4x30Gpu<RT>>(module.n(), res_n);
    if embeds {
        check_embedded_degree(res_n, a.n());
    } else {
        assert!(a.n() == res_n, "cnv_prepare: a.n() != res.n()");
    }
}

/// Transforms every column of `a`, checked by [`check_prepare`], into the
/// prepared vector whose column 0 is `res0`, truncating or zero-extending to
/// its limbs; a degree of `a` below the one of `res0` prepares its image at
/// that degree.
fn prepare<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res0: &DftColumn,
    cols: usize,
    a: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
) {
    let limbs = res0.size.min(a.size());
    let all = all_dft_blocks(res0, res0.size);
    if let Some(a0) = column_ref(a, 0).filter(|_| limbs != 0) {
        // Both vectors order their blocks alike: one batched transform.
        forward::<RT>(
            handle(module).tables::<R>(),
            &all,
            &all_blocks(&a0, cols, limbs),
            limbs * cols,
        );
    }
    let tail = all.limbs(limbs * cols, 1, all.size - limbs * cols);
    combine::<RT>(&tail, tail.size, DftTerm::zero(&tail), DftTerm::zero(&tail));
}

/// The read of a right operand through `sigma_{b_galois}`, at its own degree,
/// `b_galois` being checked by `check_cnv_dft_term`.
pub(crate) fn right_plan<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    b: &CnvPVecRBackendRef<'_, NTT4x30Gpu<RT>, R>,
    b_galois: i64,
) -> Substitution {
    Substitution::new(b.n(), b_galois, handle(module).tables::<R>().invariant())
}

/// Column `col` of a left operand of a product into `res`, without limbs when it holds no storage.
fn left_or_empty<RT: GpuRuntime, R: Ring>(
    a: &CnvPVecLBackendRef<'_, NTT4x30Gpu<RT>, R>,
    col: usize,
    res: &DftColumn,
) -> DftColumn {
    cnv_left_column(a, col).unwrap_or_else(|| empty_dft_like(res))
}

/// Column `col` of a right operand of a product into `res`, without limbs when it holds no storage: it still has the
/// embedded degree of its substitution.
fn right_or_empty<RT: GpuRuntime, R: Ring>(
    b: &CnvPVecRBackendRef<'_, NTT4x30Gpu<RT>, R>,
    col: usize,
    res: &DftColumn,
) -> DftColumn {
    cnv_right_column(b, col).unwrap_or_else(|| DftColumn {
        n: b.n(),
        ..empty_dft_like(res)
    })
}

unsafe impl<RT: GpuRuntime, R: Ring> HalCnvImpl<R> for NTT4x30Gpu<RT> {
    fn cnv_pvec_left_prepare_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecLBackendMut<'_, Self, R>,
        a: &VecZnxBackendRef<'_, Self, R>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(a.cols() == res.cols(), "cnv_pvec_left_prepare: res.cols() != a.cols()");
        check_prepare(module, res.n(), a, false);
        let Some(res0) = cnv_left_overwritten(res) else { return };
        prepare(module, &res0, res.cols(), a);
    }

    fn cnv_pvec_right_prepare_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecRBackendMut<'_, Self, R>,
        a: &VecZnxBackendRef<'_, Self, R>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(a.cols() == res.cols(), "cnv_pvec_right_prepare: res.cols() != a.cols()");
        check_prepare(module, res.n(), a, true);
        let Some(res0) = cnv_right_overwritten(res) else { return };
        prepare(module, &res0, res.cols(), a);
    }

    fn cnv_pvec_self_prepare_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    fn cnv_pvec_self_prepare(
        module: &Module<Self>,
        left: &mut CnvPVecLBackendMut<'_, Self, R>,
        right: &mut CnvPVecRBackendMut<'_, Self, R>,
        a: &VecZnxBackendRef<'_, Self, R>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let Some(left0) = cnv_pvec_self_prepare_left(module, left, right, a) else {
            return;
        };
        // Both prepared forms are the transform: the right one is a copy.
        let Some(right0) = cnv_right_overwritten(right) else { return };
        let (from, to) = (all_dft_blocks(&left0, left0.size), all_dft_blocks(&right0, right0.size));
        combine::<RT>(&to, to.size, DftTerm::plus(&from), DftTerm::zero(&from));
    }

    fn cnv_apply_dft_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::cnv_apply_dft_columns(module, 1, cnv_offset, res, res_col, a, a_col, b, b_col, 0, b_galois, scratch)
    }

    fn cnv_apply_dft_columns(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_cnv_columns(
            (cols, res_col, res.cols()),
            cols,
            (a_col, 1, a.cols()),
            (b_col, b_step, b.cols()),
        );
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        check_cnv_dft_term::<Self, R>(res.n(), a, a_col, b, b_col, b_galois);
        let a_columns = cnv_left_column_range(a, a_col, cols);
        let b_column = cnv_right_column(b, b_col);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.unwrap_or_else(|| empty_dft_like(&res));
        let plan = right_plan(module, b, b_galois);
        let b = b_column.unwrap_or_else(|| empty_dft_like(&res));
        let step = handle(module).convolution_capacity_step();
        convolution::<RT>(&res, &a, &b, b_step, &plan, cnv_offset, false, step);
    }

    fn cnv_apply_dft_add_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_apply_dft_add(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::cnv_apply_dft_columns_add(module, 1, cnv_offset, res, res_col, a, a_col, b, b_col, 0, b_galois, scratch)
    }

    fn cnv_apply_dft_columns_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_cnv_columns(
            (cols, res_col, res.cols()),
            cols,
            (a_col, 1, a.cols()),
            (b_col, b_step, b.cols()),
        );
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        check_cnv_dft_term::<Self, R>(res.n(), a, a_col, b, b_col, b_galois);
        let a_columns = cnv_left_column_range(a, a_col, cols);
        let b_column = cnv_right_column(b, b_col);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let plan = right_plan(module, b, b_galois);
        let (Some(a), Some(b)) = (a_columns, b_column) else {
            return;
        };
        let step = handle(module).convolution_capacity_step();
        convolution::<RT>(&res, &a, &b, b_step, &plan, cnv_offset, true, step);
    }

    fn cnv_apply_dft_sum_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_apply_dft_sum(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        terms: &[CnvDftAccTerm<'_, Self, R>],
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        sum_columns(module, 1, cnv_offset, res, res_col, terms, false);
    }

    fn cnv_apply_dft_sum_columns(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        terms: &mut [CnvDftAccTerm<'_, Self, R>],
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        sum_columns(module, cols, cnv_offset, res, res_col, terms, false);
    }

    fn cnv_pairwise_apply_dft_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_pairwise_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        i: usize,
        j: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_degree::<Self>(module.n(), res.n());
        check_cnv_dft_term::<Self, R>(res.n(), a, i, b, i, 1);
        check_cnv_dft_term::<Self, R>(res.n(), a, j, b, j, 1);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let step = handle(module).convolution_capacity_step();
        let (left, right) = (left_or_empty(a, i, &res), right_or_empty(b, i, &res));
        if i == j {
            let plan = Substitution::new(b.n(), 1, false);
            convolution::<RT>(&res, &left, &right, 0, &plan, cnv_offset, false, step);
        } else {
            let (left2, right2) = (left_or_empty(a, j, &res), right_or_empty(b, j, &res));
            convolution_pairwise::<RT>(&res, 2, &left, &left2, &right, &right2, cnv_offset, step);
        }
    }

    fn cnv_pairwise_apply_dft_pairs(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, R>,
        b: &CnvPVecRBackendRef<'_, Self, R>,
        col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let pairs = cols * cols.saturating_sub(1) / 2;
        check_cnv_columns((pairs, res_col, res.cols()), cols, (col, 1, a.cols()), (col, 1, b.cols()));
        if pairs == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        check_cnv_dft_term::<Self, R>(res.n(), a, col, b, col, 1);
        let Some(res) = dft_column_range(res, res_col, pairs) else {
            return;
        };
        convolution_pairwise::<RT>(
            &res,
            cols,
            &left_or_empty(a, col, &res),
            &left_or_empty(a, col + 1, &res),
            &right_or_empty(b, col, &res),
            &right_or_empty(b, col + 1, &res),
            cnv_offset,
            handle(module).convolution_capacity_step(),
        );
    }

    fn cnv_by_const_apply_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_by_const_apply(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::cnv_by_const_apply_columns(module, 1, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    }

    fn cnv_by_const_apply_columns(
        _module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        by_const::<RT, R>(cols, cnv_offset, res, res_col, a, a_col, b, b_col, false);
    }

    fn cnv_by_const_apply_add_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_by_const_apply_add(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::cnv_by_const_apply_columns_add(module, 1, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    }

    fn cnv_by_const_apply_columns_add(
        _module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        by_const::<RT, R>(cols, cnv_offset, res, res_col, a, a_col, b, b_col, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn by_const<RT: GpuRuntime, R: Ring>(
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxBigBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
    b_col: usize,
    accumulate: bool,
) {
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    if cols == 0 {
        return;
    }
    assert_dense(res, "cnv_by_const_apply");
    assert_dense(a, "cnv_by_const_apply");
    assert_dense(b, "cnv_by_const_apply");
    assert!(a.n() == res.n(), "cnv_by_const_apply: a.n() != res.n()");
    assert!(b.n() == 1, "cnv_by_const_apply: b is not a constant");
    // Every operand is looked up, and checked, before an empty one returns.
    let a_columns = column_range(a, a_col, cols);
    let b_column = column_ref(b, b_col);
    let Some(res) = big_column_range(res, res_col, cols) else {
        return;
    };
    let (Some(a), Some(b)) = (a_columns, b_column) else {
        if !accumulate {
            lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res));
        }
        return;
    };
    convolution_by_const::<RT>(&res, &a, &b, cnv_offset, accumulate);
}
