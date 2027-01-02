use poulpy_cpu_portable::ChaCha8;
use poulpy_hal::{
    layouts::{ConjugateInvariant, Module, Ring, ScalarZnxBackendMut, ScratchArena, VecZnxBackendMut, VecZnxBackendRef},
    oep::{
        HalMatZnxImpl, HalSamplingImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalVecZnxCIImpl, HalVecZnxImpl,
        HalVecZnxMonomialImpl, check_columns, check_copy_columns_to, lsh_normalization, rsh_normalization,
    },
    prng::{PRNGId, refuse_prng},
    sampling::{Distribution, Noise, check_fill_uniform},
    source::{PrivateSeed, Source},
};

use super::operand::{
    automorphism_map, check_embedding, column_mut, column_range, column_ref, empty_like, or_empty, permute_assign, vector_runs,
};
#[cfg(feature = "enable-core")]
use super::operand::{columns_mut, columns_ref};
use super::sampling::{fill_distribution_columns, fill_uniform_columns};
use crate::{
    NTT4x30Gpu,
    runtime::GpuRuntime,
    znx::{
        Columns, Map, Term, check_normalize, ci_embed, ci_trace, gadget_decompose, gaps, lift_limbs, lincomb, lincomb_decimating,
        normalize_columns, permute,
    },
};

/// Every column of `a` into the first limbs of `res`, in one launch: `res` has the columns of `a` and at least its limbs.
#[cfg(feature = "enable-core")]
pub(crate) fn copy_columns<RT: GpuRuntime, R: Ring>(
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
) {
    assert!(
        res.n() == a.n() && res.cols() == a.cols() && res.size() >= a.size(),
        "copy between different shapes"
    );
    let (Some(res), Some(a)) = (columns_mut(res), columns_ref(a)) else {
        return;
    };
    lincomb::<RT>(&res, a.first.size, Term::plus(&a), Term::zero(&a));
}

/// Zeroes every column of `res`, in one launch.
#[cfg(feature = "enable-core")]
pub(crate) fn zero_columns<RT: GpuRuntime, R: Ring>(res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>) {
    let Some(res) = columns_mut(res) else { return };
    lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res));
}

/// `a *= 2^k` at precision `a_k`, in place on every column and without a temporary: whole digits are moved up first,
/// and a shift within a digit normalizes each limb after reading it.
pub(crate) fn shift_up<RT: GpuRuntime>(a: &Columns, base2k: usize, a_k: usize, k: usize) {
    let (steps, bits) = (k / base2k, k % base2k);
    lift_limbs::<RT>(a, steps);
    if steps < a.first.size {
        normalize_columns::<RT>(a, base2k, a_k, bits as i64, a, base2k);
    }
}

unsafe impl<RT: GpuRuntime, R: Ring> HalVecZnxImpl<R> for NTT4x30Gpu<RT> {
    fn vec_znx_zero(module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, R>, res_col: usize) {
        Self::vec_znx_zero_columns(module, 1, res, res_col)
    }

    fn vec_znx_zero_columns(_module: &Module<Self>, cols: usize, res: &mut VecZnxBackendMut<'_, Self, R>, res_col: usize) {
        check_columns(cols, &[(res_col, 1, res.cols())]);
        if cols == 0 {
            return;
        }
        let Some(res) = column_range(res, res_col, cols) else { return };
        lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res));
    }

    fn vec_znx_normalize_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_normalize_columns(
            module, 1, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch,
        )
    }

    fn vec_znx_normalize_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_base2k: usize,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_normalize(res.n(), res.size(), res_base2k, res_k, a.n(), a_base2k, false);
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        normalize_columns::<RT>(&res, res_base2k, res_k, res_offset, &or_empty(a_columns, &res), a_base2k);
    }

    fn vec_znx_gadget_decompose_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_gadget_decompose(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_gadget_decompose_columns(module, 1, res, res_col, a, a_col, base2k, k_digit, scratch)
    }

    fn vec_znx_gadget_decompose_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!((1..=62).contains(&base2k), "base2k outside 1..=62");
        assert!(k_digit > 0, "k_digit must be positive");
        assert!(res.n() == a.n(), "gadget layout between different degrees");
        let r = k_digit.div_ceil(base2k);
        assert!(
            res.size() > 0 && res.size().is_multiple_of(r),
            "res.size() is not a nonzero multiple of the digit's sub-limbs"
        );
        let a_columns = column_range(a, a_col, cols);
        let res = column_range(res, res_col, cols).expect("a decomposition has a nonzero limb count");
        gadget_decompose::<RT>(&res, &or_empty(a_columns, &res), base2k, k_digit, r);
    }

    fn vec_znx_normalize_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, R>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_normalize_columns_assign(module, 1, base2k, k, a_offset, a, a_col, scratch)
    }

    fn vec_znx_normalize_columns_assign(
        _module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(a_offset <= 0, "vec_znx_normalize_assign: a_offset must be <= 0");
        assert!(
            a_offset == 0 || a.size().checked_mul(base2k) == Some(k),
            "vec_znx_normalize_assign: a shifting offset needs the full destination precision"
        );
        check_normalize(a.n(), a.size(), base2k, k, a.n(), base2k, false);
        let Some(a) = column_range(a, a_col, cols) else { return };
        normalize_columns::<RT>(&a, base2k, k, a_offset, &a, base2k);
    }

    // In place, without the temporary of the default body.
    fn vec_znx_lsh_assign(
        _module: &Module<Self>,
        base2k: usize,
        k: usize,
        a: &mut VecZnxBackendMut<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let (a_k, _) = lsh_normalization(base2k, k, a.size(), a.size());
        check_normalize(a.n(), a.size(), base2k, a_k, a.n(), base2k, false);
        let Some(first) = column_mut(a, a_col) else { return };
        shift_up::<RT>(
            &Columns {
                first,
                count: 1,
                step: 0,
            },
            base2k,
            a_k,
            k,
        );
    }

    fn vec_znx_add(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let a_column = column_ref(a, a_col);
        let b_column = column_ref(b, b_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        let b = b_column.unwrap_or_else(|| empty_like(&res));
        lincomb::<RT>(&res, res.size, Term::plus(&a), Term::plus(&b));
    }

    fn vec_znx_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_add_columns_assign(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_add_columns_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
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
        let Some(res) = column_range(res, res_col, cols) else { return };
        let Some(a) = a_columns else { return };
        lincomb::<RT>(&res, res.first.size.min(a.first.size), Term::plus(&res), Term::plus(&a));
    }

    fn vec_znx_sub(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_embedding(res.shape(), a.shape());
        check_embedding(res.shape(), b.shape());
        let a_column = column_ref(a, a_col);
        let b_column = column_ref(b, b_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        let b = b_column.unwrap_or_else(|| empty_like(&res));
        lincomb::<RT>(&res, res.size, Term::plus(&a), Term::minus(&b));
    }

    fn vec_znx_sub_assign(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_embedding(res.shape(), a.shape());
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let Some(a) = a_column else { return };
        lincomb::<RT>(&res, res.size.min(a.size), Term::plus(&res), Term::minus(&a));
    }

    fn vec_znx_sub_negate_assign(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_embedding(res.shape(), a.shape());
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        lincomb::<RT>(&res, res.size, Term::plus(&a), Term::minus(&res));
    }

    fn vec_znx_negate(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        assert!(a.n() == res.n(), "operand degree differs from the result degree");
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        lincomb::<RT>(&res, res.size, Term::minus(&a), Term::zero(&a));
    }

    fn vec_znx_negate_assign(_module: &Module<Self>, a: &mut VecZnxBackendMut<'_, Self, R>, a_col: usize) {
        let Some(a) = column_mut(a, a_col) else { return };
        lincomb::<RT>(&a, a.size, Term::minus(&a), Term::zero(&a));
    }

    fn vec_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_automorphism_columns(module, 1, k, res, res_col, a, a_col)
    }

    fn vec_znx_automorphism_columns(
        _module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_automorphism");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_automorphism");
        assert!(a.n() == res.n(), "operand degree differs from the result degree");
        let map = automorphism_map::<R>(k);
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        permute::<RT>(&res, &or_empty(a_columns, &res), map);
    }

    fn vec_znx_automorphism_assign_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_automorphism_columns_assign(module, 1, k, res, res_col, scratch)
    }

    fn vec_znx_automorphism_columns_assign(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_automorphism_assign");
        let map = automorphism_map::<R>(k);
        let Some(res) = column_range(res, res_col, cols) else { return };
        permute_assign(module, &res, map, false);
    }

    fn vec_znx_switch_ring(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_switch_ring_columns(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_switch_ring_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_switch_ring");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_switch_ring");
        if res.size() == 0 || a.size() == 0 {
            gaps(res.n(), a.n(), true);
        }
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        let a = or_empty(a_columns, &res);
        lincomb_decimating::<RT>(&res, res.first.size, Term::plus(&a), Term::zero(&res));
    }

    fn vec_znx_copy(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_copy_columns(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_copy_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(res.n() == a.n(), "operand degree differs from the result degree");
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        let a = or_empty(a_columns, &res);
        lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::zero(&a));
    }

    fn vec_znx_copy_columns_to(
        _module: &Module<Self>,
        res: &mut [VecZnxBackendMut<'_, Self, R>],
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_copy_columns_to::<Self, R>(res, a, a_col);
        for (start, res) in vector_runs(res) {
            let a = or_empty(column_range(a, a_col + start, res.count), &res);
            lincomb::<RT>(&res, res.first.size, Term::plus(&a), Term::zero(&a));
        }
    }

    fn vec_znx_rsh_columns(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if cols == 0 {
            return;
        }
        let (res_k, offset) = rsh_normalization::<Self>(base2k, k, res.size());
        Self::vec_znx_normalize_columns(module, cols, res, base2k, res_k, offset, res_col, a, base2k, a_col, scratch);
    }

    fn vec_znx_fill_uniform_source(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        source: &mut Source,
    ) {
        check_fill_uniform(base2k, k, res, res_col);
        Self::vec_znx_fill_uniform_source_columns(module, 1, base2k, k, res, res_col, source)
    }

    fn vec_znx_fill_uniform_source_columns(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        source: &mut Source,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols())]);
        if cols == 0 {
            return;
        }
        check_fill_uniform(base2k, k, res, res_col);
        match module.uniform_prng(source) {
            PRNGId::ChaCha8 => fill_uniform_columns(cols, base2k, k, res, res_col, source),
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }

    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        match module.sampling_prngs().noise {
            PRNGId::ChaCha8 => {
                <Self as HalSamplingImpl<ChaCha8, R>>::vec_znx_add_noise(module, base2k, k, res, res_col, noise, seed)
            }
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }
}

unsafe impl<RT: GpuRuntime> HalVecZnxMonomialImpl for NTT4x30Gpu<RT> {
    fn vec_znx_rotate(
        _module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_rotate");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_rotate");
        assert!(res.n() == a.n(), "operand degree differs from the result degree");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        permute::<RT>(&res, &a, Map::Rotation { p: k });
    }

    fn vec_znx_rotate_assign_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_rotate_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBackendMut<'_, Self>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::layouts::assert_dense(a, "vec_znx_rotate_assign");
        let Some(a) = column_mut(a, a_col) else { return };
        permute_assign(module, &a, Map::Rotation { p: k }, false);
    }
}

unsafe impl<RT: GpuRuntime> HalVecZnxCIImpl for NTT4x30Gpu<RT> {
    fn vec_znx_ci_embed(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        Self::vec_znx_ci_embed_columns(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_ci_embed_columns(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        poulpy_hal::layouts::assert_dense(res, "vec_znx_ci_embed");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_ci_embed");
        assert!(
            a.n().checked_mul(2) == Some(res.n()),
            "vec_znx_ci_embed: res degree must be twice the degree of a"
        );
        let a_columns = column_range(a, a_col, cols);
        let Some(res) = column_range(res, res_col, cols) else { return };
        let Some(a) = a_columns else {
            lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res));
            return;
        };
        ci_embed::<RT>(&res, &a);
    }

    fn vec_znx_ci_trace(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, ConjugateInvariant>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_ci_trace");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_ci_trace");
        assert!(
            res.n().checked_mul(2) == Some(a.n()),
            "vec_znx_ci_trace: a degree must be twice the degree of res"
        );
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let Some(a) = a_column else {
            lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
            return;
        };
        ci_trace::<RT>(&res, &a);
    }
}

// The matrix family and the derived methods of the scalar family compose the vector kernels; the scalar family
// samples through the device samplers.
unsafe impl<RT: GpuRuntime> HalScalarZnxCIImpl for NTT4x30Gpu<RT> {}
unsafe impl<RT: GpuRuntime, R: Ring> HalScalarZnxImpl<R> for NTT4x30Gpu<RT> {
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, R>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        match module.sampling_prngs().secret {
            PRNGId::ChaCha8 => {
                <Self as HalSamplingImpl<ChaCha8, R>>::scalar_znx_fill_distribution(module, res, res_col, dist, seed)
            }
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }

    fn scalar_znx_fill_distribution_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut ScalarZnxBackendMut<'_, Self, R>,
        res_col: usize,
        dist: Distribution,
        source: &mut Source,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols())]);
        if cols == 0 {
            return;
        }
        match module.sampling_prngs().secret {
            PRNGId::ChaCha8 => fill_distribution_columns(module, cols, res, res_col, dist, source),
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }
}
unsafe impl<RT: GpuRuntime, R: Ring> HalMatZnxImpl<R> for NTT4x30Gpu<RT> {}
