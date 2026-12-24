use poulpy_cpu_portable::ChaCha8;
use poulpy_hal::{
    layouts::{ConjugateInvariant, Module, Ring, ScalarZnxBackendMut, ScratchArena, VecZnxBackendMut, VecZnxBackendRef},
    oep::{
        HalMatZnxImpl, HalSamplingImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalVecZnxCIImpl, HalVecZnxImpl,
        HalVecZnxMonomialImpl,
    },
    prng::{PRNGId, refuse_prng},
    sampling::{Distribution, Noise, check_fill_uniform},
    source::{PrivateSeed, Source},
};

#[cfg(feature = "enable-core")]
use super::operand::all_blocks;
use super::operand::{automorphism_map, check_embedding, column_mut, column_ref, empty_like, permute_assign};
use crate::{
    NTT4x30Gpu,
    runtime::GpuRuntime,
    znx::{
        Column, Map, Term, check_normalize, ci_embed, ci_trace, gadget_decompose, gaps, lincomb, lincomb_decimating, normalize,
        permute, sample::fill_mask,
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
    poulpy_hal::layouts::assert_dense(res, "copy_columns");
    poulpy_hal::layouts::assert_dense(a, "copy_columns");
    let (cols, limbs) = (a.cols(), a.size());
    let Some(a) = column_ref(a, 0) else { return };
    let res = column_mut(res, 0).expect("the copy holds storage");
    let (res, a) = (all_blocks(&res, cols, limbs), all_blocks(&a, cols, limbs));
    lincomb::<RT>(&res, res.size, Term::plus(&a), Term::zero(&a));
}

/// Zeroes every column of `res`, in one launch.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn zero_columns<RT: GpuRuntime, R: Ring>(res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>) {
    poulpy_hal::layouts::assert_dense(res, "zero_columns");
    let (cols, limbs) = (res.cols(), res.size());
    let Some(res) = column_mut(res, 0) else { return };
    let res = all_blocks(&res, cols, limbs);
    lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
}

unsafe impl<RT: GpuRuntime, R: Ring> HalVecZnxImpl<R> for NTT4x30Gpu<RT> {
    fn vec_znx_zero(_module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, R>, res_col: usize) {
        let Some(res) = column_mut(res, res_col) else { return };
        lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
    }

    fn vec_znx_normalize_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_normalize(
        _module: &Module<Self>,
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
        check_normalize(res.n(), res.size(), res_base2k, res_k, a.n(), a_base2k, false);
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        normalize::<RT>(&res, res_base2k, res_k, res_offset, &a, a_base2k);
    }

    fn vec_znx_gadget_decompose_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_gadget_decompose(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!((1..=62).contains(&base2k), "base2k outside 1..=62");
        assert!(k_digit > 0, "k_digit must be positive");
        assert!(res.n() == a.n(), "gadget layout between different degrees");
        let r = k_digit.div_ceil(base2k);
        assert!(
            res.size() > 0 && res.size().is_multiple_of(r),
            "res.size() is not a nonzero multiple of the digit's sub-limbs"
        );
        let a_column = column_ref(a, a_col);
        let res = column_mut(res, res_col).expect("a decomposition has a nonzero limb count");
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        gadget_decompose::<RT>(&res, &a, base2k, k_digit, r);
    }

    fn vec_znx_normalize_assign(
        _module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(a_offset <= 0, "vec_znx_normalize_assign: a_offset must be <= 0");
        assert!(
            a_offset == 0 || a.size().checked_mul(base2k) == Some(k),
            "vec_znx_normalize_assign: a shifting offset needs the full destination precision"
        );
        check_normalize(a.n(), a.size(), base2k, k, a.n(), base2k, false);
        let Some(a) = column_mut(a, a_col) else { return };
        normalize::<RT>(&a, base2k, k, a_offset, &a, base2k);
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
        lincomb::<RT>(&res, res.size.min(a.size), Term::plus(&res), Term::plus(&a));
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
        _module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_automorphism");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_automorphism");
        assert!(a.n() == res.n(), "operand degree differs from the result degree");
        let map = automorphism_map::<R>(k);
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        permute::<RT>(&res, &a, map);
    }

    fn vec_znx_automorphism_assign_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_automorphism_assign");
        let map = automorphism_map::<R>(k);
        let Some(res) = column_mut(res, res_col) else { return };
        permute_assign(module, &res, map);
    }

    fn vec_znx_switch_ring(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_switch_ring");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_switch_ring");
        if res.size() == 0 || a.size() == 0 {
            gaps(res.n(), a.n(), true);
        }
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        lincomb_decimating::<RT>(&res, res.size, Term::plus(&a), Term::zero(&res));
    }

    fn vec_znx_copy(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        assert!(res.n() == a.n(), "operand degree differs from the result degree");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_like(&res));
        lincomb::<RT>(&res, res.size, Term::plus(&a), Term::zero(&a));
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
        match module.uniform_prng(source) {
            PRNGId::ChaCha8 => {}
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
        let live = k.div_ceil(base2k);
        let Some(res) = column_mut(res, res_col) else { return };
        fill_mask::<RT>(
            &res,
            live,
            base2k,
            (base2k - k % base2k) % base2k,
            source.new_private_seed().as_bytes(),
        );
        if live < res.size {
            let tail = Column {
                base: res.base + live as u32 * res.stride,
                size: res.size - live,
                ..res
            };
            lincomb::<RT>(&tail, tail.size, Term::zero(&tail), Term::zero(&tail));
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
        permute_assign(module, &a, Map::Rotation { p: k });
    }
}

unsafe impl<RT: GpuRuntime> HalVecZnxCIImpl for NTT4x30Gpu<RT> {
    fn vec_znx_ci_embed(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        poulpy_hal::layouts::assert_dense(res, "vec_znx_ci_embed");
        poulpy_hal::layouts::assert_dense(a, "vec_znx_ci_embed");
        assert!(
            a.n().checked_mul(2) == Some(res.n()),
            "vec_znx_ci_embed: res degree must be twice the degree of a"
        );
        let a_column = column_ref(a, a_col);
        let Some(res) = column_mut(res, res_col) else { return };
        let Some(a) = a_column else {
            lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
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
}
unsafe impl<RT: GpuRuntime, R: Ring> HalMatZnxImpl<R> for NTT4x30Gpu<RT> {}
