use poulpy_hal::{
    layouts::{
        Module, Ring, ScalarZnxBackendRef, ScratchArena, SvpPPolBackendMut, SvpPPolBackendRef, VecZnxBackendRef,
        VecZnxDftBackendMut, VecZnxDftBackendRef, check_degree,
    },
    oep::{HalSvpImpl, HalVecZnxDftImpl, check_columns},
};

use super::operand::{dft_column_range, empty_dft_like, scalar_column_range, svp_column, svp_column_range};
use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{DftColumn, DftTerm, combine, forward, scale, scale_pairs},
    runtime::GpuRuntime,
};

unsafe impl<RT: GpuRuntime, R: Ring> HalSvpImpl<R> for NTT4x30Gpu<RT> {
    fn svp_ppol_prepare(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, R>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::svp_ppol_prepare_columns(module, 1, res, res_col, a, a_col)
    }

    fn svp_ppol_prepare_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, R>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "svp_ppol_prepare: operand degrees differ");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_columns = scalar_column_range(a, a_col, cols);
        let Some(res) = svp_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.expect("svp_ppol_prepare: a holds no storage");
        forward::<RT>(handle(module).tables::<R>(), &res, &a, 1);
    }

    fn svp_ppol_copy(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::svp_ppol_copy_columns(module, 1, res, res_col, a, a_col)
    }

    fn svp_ppol_copy_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(a.n() == res.n(), "svp_ppol_copy: operand degrees differ");
        assert!(a.hint() == res.hint(), "svp_ppol_copy: operand hints differ");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_columns = svp_column_range(a, a_col, cols);
        let Some(res) = svp_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.expect("svp_ppol_copy: a holds no storage");
        combine::<RT>(&res, 1, DftTerm::plus(&a), DftTerm::zero(&a));
    }

    fn svp_apply_dft_tmp_bytes(_module: &Module<Self>, _b_size: usize) -> usize {
        0
    }

    fn svp_apply_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        // `a` is checked before the transform of `b` lands in `res`, which is then scaled in place.
        assert!(a.n() == res.n(), "svp_apply_dft: operand degrees differ");
        svp_column(a, a_col);
        Self::vec_znx_dft_apply(module, 1, 0, res, res_col, b, b_col);
        Self::svp_apply_dft_to_dft_assign(module, res, res_col, a, a_col);
    }

    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        Self::svp_apply_dft_to_dft_columns(module, 1, res, res_col, a, a_col, 0, b, b_col)
    }

    fn svp_apply_dft_to_dft_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
        a_step: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_columns(
            cols,
            &[(res_col, 1, res.cols()), (a_col, a_step, a.cols()), (b_col, 1, b.cols())],
        );
        if cols == 0 {
            return;
        }
        assert!(
            a.n() == res.n() && b.n() == res.n(),
            "svp_apply_dft_to_dft: operand degrees differ"
        );
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = svp_column(a, a_col);
        let b_columns = dft_column_range(b, b_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_column.expect("svp_apply_dft_to_dft: a holds no storage");
        let b = b_columns.unwrap_or_else(|| empty_dft_like(&res));
        scale::<RT>(&res, &a, a_step, &b);
    }

    fn svp_apply_dft_to_dft_pairs(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        let pairs = cols * (cols + 1) / 2;
        check_columns(pairs, &[(res_col, 1, res.cols())]);
        check_columns(cols, &[(a_col, 1, a.cols()), (b_col, 1, b.cols())]);
        if cols == 0 {
            return;
        }
        assert!(
            a.n() == res.n() && b.n() == res.n(),
            "svp_apply_dft_to_dft: operand degrees differ"
        );
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = svp_column(a, a_col);
        let b_columns = dft_column_range(b, b_col, cols);
        let Some(res) = dft_column_range(res, res_col, pairs) else {
            return;
        };
        let a = a_column.expect("svp_apply_dft_to_dft: a holds no storage");
        let b = b_columns.unwrap_or_else(|| DftColumn {
            cols,
            ..empty_dft_like(&res)
        });
        scale_pairs::<RT>(&res, &a, &b);
    }

    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::svp_apply_dft_to_dft_columns_assign(module, 1, res, res_col, a, a_col, 0)
    }

    fn svp_apply_dft_to_dft_columns_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, R>,
        a_col: usize,
        a_step: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, a_step, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(a.n() == res.n(), "svp_apply_dft_to_dft_assign: operand degrees differ");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = svp_column(a, a_col);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_column.expect("svp_apply_dft_to_dft_assign: a holds no storage");
        scale::<RT>(&res, &a, a_step, &res);
    }
}
