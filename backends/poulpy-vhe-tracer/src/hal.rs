//! The required operations of `poulpy-hal` on symbols, each the definition its contract gives with the limbs read
//! as symbolic integer polynomials. An optional operation keeps the body `poulpy-hal` derives. Nothing is computed,
//! so every scratch size is zero.
//!
//! An operation the tracer has no symbolic definition for yet panics and names itself.

#![allow(unused_variables)]

use std::marker::PhantomData;

use poulpy_hal::{
    layouts::{
        CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, ConjugateInvariant, MatZnxBackendRef,
        Module, Ring, RoundingCarry, RoundingWitness, ScalarZnxBackendMut, ScalarZnxBackendRef, ScratchArena, SvpPPolBackendMut,
        SvpPPolBackendRef, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxDftBackendMut,
        VecZnxDftBackendRef, VmpPMatBackendMut, VmpPMatBackendRef, ZnxView, ZnxViewMut, assert_normalize_witness,
    },
    oep::{
        HalCnvImpl, HalMatZnxImpl, HalSamplingImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalSvpImpl, HalVecZnxBigImpl,
        HalVecZnxCIImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVecZnxMonomialImpl, HalVmpImpl, vec_znx_big_sum_witness_derived,
        vec_znx_idft_normalize_derived,
    },
    prng::PRNG,
    sampling::{Distribution, Noise, check_fill_uniform},
    source::{PrivateSeed, Source},
};
use poulpy_vhe::capture::ColumnEvent;
use poulpy_vhe::layouts::CircuitValueLayout;

use crate::{
    backend::{Tracer, state},
    limbs,
    state::{Handle, State},
};

fn unsupported(op: &str) -> ! {
    panic!("the tracer has no symbolic definition of {op}")
}

/// `res[res_col] = canon(2^res_offset * [[a[a_col]]], res_base2k, res_k, res.size())`: a node of the run, of a
/// sum on wide words when `wide` holds.
fn normalize<Rg: Ring, R, A>(
    module: &Module<Tracer>,
    res: &mut R,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &A,
    a_base2k: usize,
    a_col: usize,
    wide: bool,
) where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert_eq!(res.n(), a.n(), "the tracer does not embed an operand of another degree");
    let column: Vec<Handle> = limbs::column(a, a_col);
    let out = CircuitValueLayout {
        n: res.n(),
        base2k: res_base2k,
        size: res.size(),
    };
    let mut state = state(module);
    let value: Option<usize> = state.normalize::<Rg>(&column, a_base2k, res_offset, res_k, out, wide);
    limbs::write(&mut state, res, res_col, value);
}

/// `res[res_col] += noise`: the noise is a sampled value of the run, of the limbs of `res`.
fn add_noise<Rg: Ring, R>(module: &Module<Tracer>, base2k: usize, k: usize, res: &mut R, res_col: usize, noise: Noise)
where
    R: ZnxViewMut<Scalar = i64>,
{
    let Noise::CenteredBinomial { eta } = noise else {
        panic!("the tracer states the noise of a centered binomial only")
    };
    let layout = CircuitValueLayout {
        n: res.n(),
        base2k,
        size: res.size(),
    };
    let mut state = state(module);
    let value: usize = state.sampled::<Rg>(layout, module.sampling_prngs().noise, eta, k);
    for j in 0..res.size() {
        let drawn: Handle = state.leaf(value, j);
        let handle: Handle = state.add(limbs::get(res.at(res_col, j)), drawn, 1);
        limbs::put(res.at_mut(res_col, j), handle);
    }
}

fn map_column<Src: Ring, Dst: Ring>(
    module: &Module<Tracer>,
    res: &mut VecZnxBackendMut<'_, Tracer, Dst>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, Tracer, Src>,
    a_col: usize,
    map: poulpy_vhe::capture::ColumnMap,
) {
    let mut state = state(module);
    let dest = state.map::<Src, Dst>(map, &limbs::column(a, a_col), a.n(), res.n(), res.size());
    limbs::write(&mut state, res, res_col, dest);
}

/// `res[c, j] = a[c, j]` for every column, zero past the limbs of `a`: a prepared operand of a convolution holds the
/// limbs it reads.
fn prepare<R, A>(res: &mut R, a: &A)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert_eq!(
        res.cols(),
        a.cols(),
        "a prepared operand of a convolution has the columns of its source"
    );
    for col in 0..res.cols() {
        limbs::copy(res, col, a, col);
    }
}

/// Limb `k` of the convolution of the limbs `a` and `b`: `sum_{u + v = k} a[u] * b[v]` over the limbs they have.
fn convolution(state: &mut State, a: &[Handle], b: &[Handle], k: usize) -> Handle {
    state.sum_products(
        a.iter()
            .take(k + 1)
            .enumerate()
            .filter_map(|(u, &x)| b.get(k - u).map(|&y| (x, y))),
    )
}

/// An automorphism of the transformed domain: the exponent is all it needs.
pub struct DftAutomorphismPlan<Rg: Ring> {
    p: i64,
    ring: PhantomData<Rg>,
}

unsafe impl<Rg: Ring> HalScalarZnxImpl<Rg> for Tracer {
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        // Only the ternary support is certified. The private seed never enters the graph.
        if !matches!(dist, Distribution::TernaryProb(_)) {
            unsupported("fresh secret sampling");
        }
        let h = state(module).ternary::<Rg>(res.n());
        limbs::put(res.at_mut(res_col, 0), h);
    }
}

unsafe impl<Rg: Ring> HalMatZnxImpl<Rg> for Tracer {}

unsafe impl<Rg: Ring> HalVecZnxImpl<Rg> for Tracer {
    fn vec_znx_zero(module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize) {
        limbs::write(&mut state(module), res, res_col, None);
    }

    fn vec_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        normalize::<Rg, _, _>(module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, false);
    }

    fn vec_znx_gadget_decompose_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_gadget_decompose(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_eq!(res.n(), a.n(), "the tracer does not embed degrees");
        let column: Vec<Handle> = limbs::column(a, a_col);
        let out = CircuitValueLayout {
            n: res.n(),
            base2k,
            size: res.size(),
        };
        let mut state = state(module);
        let value: Option<usize> = state.digits::<Rg>(&column, k_digit, out);
        limbs::write(&mut state, res, res_col, value);
    }

    fn vec_znx_normalize_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let column: Vec<Handle> = limbs::column(a, a_col);
        let out = CircuitValueLayout {
            n: a.n(),
            base2k,
            size: a.size(),
        };
        let mut state = state(module);
        let value: Option<usize> = state.normalize::<Rg>(&column, base2k, a_offset, k, out, false);
        limbs::write(&mut state, a, a_col, value);
    }

    fn vec_znx_add(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, 1);
    }

    fn vec_znx_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, 1),
            |_, r| r,
        );
    }

    fn vec_znx_sub(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, -1);
    }

    fn vec_znx_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, -1),
            |_, r| r,
        );
    }

    fn vec_znx_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(x, r, -1),
            |state, r| state.neg(r),
        );
    }

    fn vec_znx_negate(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| state.neg(x));
    }

    fn vec_znx_negate_assign(module: &Module<Self>, a: &mut VecZnxBackendMut<'_, Self, Rg>, a_col: usize) {
        limbs::apply(&mut state(module), a, a_col, |state, x| state.neg(x));
    }

    fn vec_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| {
            state.automorphism::<Rg>(x, k)
        });
    }

    fn vec_znx_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        limbs::apply(&mut state(module), res, res_col, |state, x| state.automorphism::<Rg>(x, k));
    }

    fn vec_znx_switch_ring(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let map = poulpy_vhe::capture::ColumnMap::SwitchDegree;
        if !res.n().is_multiple_of(a.n()) {
            return map_column::<Rg, Rg>(module, res, res_col, a, a_col, map);
        }
        // An embedding in one ring is the inclusion of the source, which the circuit states in place: the run
        // reports the boundaries a captured run reports, and retains no column at them.
        let mut state = state(module);
        let layout = |n: usize, size: usize| CircuitValueLayout { n, base2k: 1, size };
        state.report::<Rg>(ColumnEvent::MapInput(map), layout(a.n(), a.size()), None, None);
        limbs::include(res, res_col, a, a_col);
        state.report::<Rg>(ColumnEvent::MapOutput(map), layout(res.n(), res.size()), None, None);
    }

    fn vec_znx_copy(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::copy(res, res_col, a, a_col);
    }

    fn vec_znx_fill_uniform_source(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        source: &mut Source,
    ) {
        check_fill_uniform(base2k, k, res, res_col);
        let layout = CircuitValueLayout {
            n: res.n(),
            base2k,
            size: res.size(),
        };
        let mut state = state(module);
        let value: usize = state.uniform::<Rg>(layout, k);
        limbs::write(&mut state, res, res_col, Some(value));
    }

    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        add_noise::<Rg, _>(module, base2k, k, res, res_col, noise);
    }
}

unsafe impl HalVecZnxMonomialImpl for Tracer {
    fn vec_znx_rotate(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        let n = res.n();
        #[cfg(feature = "enable-bin-fhe")]
        if state(module).rotations.is_some() {
            let words = crate::tfhe::rotate(&mut state(module), k, limbs::column(a, a_col), crate::tfhe::Action::Initial);
            for j in 0..res.size() {
                limbs::put(res.at_mut(res_col, j), words.get(j).copied().unwrap_or(0));
            }
            return;
        }
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| state.rotate(x, k, n));
    }

    fn vec_znx_rotate_assign_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_rotate_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBackendMut<'_, Self>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let n = a.n();
        limbs::apply(&mut state(module), a, a_col, |state, x| state.rotate(x, k, n));
    }

    fn vec_znx_mul_xp_minus_one_assign_tmp_bytes(module: &Module<Self>, size: usize) -> usize {
        0
    }

    fn vec_znx_mul_xp_minus_one_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let n = res.n();
        #[cfg(feature = "enable-bin-fhe")]
        if state(module).rotations.is_some() {
            let words = crate::tfhe::rotate(&mut state(module), k, limbs::column(res, res_col), crate::tfhe::Action::Delta);
            for (j, h) in words.into_iter().enumerate() {
                limbs::put(res.at_mut(res_col, j), h);
            }
            return;
        }
        limbs::apply(&mut state(module), res, res_col, |state, x| {
            let rotated: Handle = state.rotate(x, k, n);
            state.add(rotated, x, -1)
        });
    }
}

unsafe impl<Rg: Ring> HalVecZnxBigImpl<Rg> for Tracer {
    fn vec_znx_big_from_small(
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::include(res, res_col, a, a_col);
    }

    fn vec_znx_big_add(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, 1);
    }

    fn vec_znx_big_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, 1),
            |_, r| r,
        );
    }

    fn vec_znx_big_add_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, 1),
            |_, r| r,
        );
    }

    fn vec_znx_big_sub(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, -1);
    }

    fn vec_znx_big_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, -1),
            |_, r| r,
        );
    }

    fn vec_znx_big_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(x, r, -1),
            |state, r| state.neg(r),
        );
    }

    fn vec_znx_big_sub_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, -1),
            |_, r| r,
        );
    }

    fn vec_znx_big_sub_small_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(x, r, -1),
            |state, r| state.neg(r),
        );
    }

    fn vec_znx_big_inner_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        unsupported("vec_znx_big_inner_sum")
    }

    fn vec_znx_big_col_weighted_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        weights: &ScalarZnxBackendRef<'_, Self, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    ) {
        unsupported("vec_znx_big_col_weighted_sum")
    }

    fn vec_znx_big_scalar_product(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        unsupported("vec_znx_big_scalar_product")
    }

    fn vec_znx_big_negate(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| state.neg(x));
    }

    fn vec_znx_big_negate_assign(module: &Module<Self>, a: &mut VecZnxBigBackendMut<'_, Self, Rg>, a_col: usize) {
        limbs::apply(&mut state(module), a, a_col, |state, x| state.neg(x));
    }

    fn vec_znx_big_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_big_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        witness: Option<RoundingWitness<'_, Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if let Some(witness) = &witness {
            assert_normalize_witness(witness, a.n(), a.size());
        }
        normalize::<Rg, _, _>(module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, true);
        match witness {
            // The carry of a rounding is no value of a circuit: its columns are left without symbolic content, and
            // a traced kernel that reads one panics.
            Some(RoundingWitness::Carry(carry)) => {
                let RoundingCarry {
                    quotient: (mut quotient, quotient_col),
                    remainder,
                } = carry;
                limbs::void(&mut quotient, quotient_col);
                if let Some((mut remainder, remainder_col)) = remainder {
                    limbs::void(&mut remainder, remainder_col);
                }
            }
            // The sum is the source.
            Some(RoundingWitness::Sum(mut sum, sum_col)) => {
                vec_znx_big_sum_witness_derived::<Self, Rg>(module, &mut sum, sum_col, a, a_col)
            }
            None => {}
        }
    }

    fn vec_znx_big_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        0
    }

    fn vec_znx_big_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| {
            state.automorphism::<Rg>(x, k)
        });
    }

    fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        limbs::apply(&mut state(module), a, a_col, |state, x| state.automorphism::<Rg>(x, k));
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        add_noise::<Rg, _>(module, base2k, k, res, res_col, noise);
    }
}

unsafe impl HalVecZnxCIImpl for Tracer {
    fn vec_znx_ci_embed(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        map_column::<ConjugateInvariant, poulpy_hal::layouts::Standard>(
            module,
            res,
            res_col,
            a,
            a_col,
            poulpy_vhe::capture::ColumnMap::EmbedCI,
        )
    }

    fn vec_znx_ci_trace(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, ConjugateInvariant>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        map_column::<poulpy_hal::layouts::Standard, ConjugateInvariant>(
            module,
            res,
            res_col,
            a,
            a_col,
            poulpy_vhe::capture::ColumnMap::RelativeTrace,
        )
    }
}

unsafe impl HalScalarZnxCIImpl for Tracer {}

unsafe impl<Rg: Ring> HalVecZnxDftImpl<Rg> for Tracer {
    type AutomorphismPlan = DftAutomorphismPlan<Rg>;

    fn vec_znx_dft_apply(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::stride(res, res_col, a, a_col, step, offset);
    }

    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, Rg>, usize)>,
        witness: Option<RoundingWitness<'_, Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        // The rounding the derivation runs is the one of this kernel, as a capturing run reports it.
        state(module).idft = true;
        vec_znx_idft_normalize_derived::<Self, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, scratch,
        );
        state(module).idft = false;
    }

    fn vec_znx_idft_apply(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        limbs::copy(res, res_col, a, a_col);
    }

    fn vec_znx_dft_add(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        assert_eq!(res.n(), a.n());
        assert_eq!(res.n(), b.n());
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, 1);
    }

    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        assert_eq!(res.n(), a.n());
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, 1),
            |_, r| r,
        );
    }

    fn vec_znx_dft_sub(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        assert_eq!(res.n(), a.n());
        assert_eq!(res.n(), b.n());
        limbs::zip(&mut state(module), res, res_col, a, a_col, b, b_col, -1);
    }

    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        assert_eq!(res.n(), a.n());
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(r, x, -1),
            |_, r| r,
        );
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        assert_eq!(res.n(), a.n());
        limbs::update(
            &mut state(module),
            res,
            res_col,
            a,
            a_col,
            |state, r, x| state.add(x, r, -1),
            |state, r| state.neg(r),
        );
    }

    fn vec_znx_dft_copy(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::stride(res, res_col, a, a_col, step, offset);
    }

    fn vec_znx_dft_zero(module: &Module<Self>, res: &mut VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize) {
        limbs::write(&mut state(module), res, res_col, None);
    }

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> DftAutomorphismPlan<Rg> {
        DftAutomorphismPlan { p, ring: PhantomData }
    }

    #[deny(unused_variables)]
    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        plan: &DftAutomorphismPlan<Rg>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::map(&mut state(module), res, res_col, a, a_col, |state, x| {
            state.automorphism::<Rg>(x, plan.p)
        });
    }
}

unsafe impl<Rg: Ring> HalSvpImpl<Rg> for Tracer {
    fn svp_ppol_prepare(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::put(res.at_mut(res_col, 0), limbs::get(a.at(a_col, 0)));
    }

    fn svp_ppol_copy(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        limbs::put(res.at_mut(res_col, 0), limbs::get(a.at(a_col, 0)));
    }

    #[deny(unused_variables)]
    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        let scalar = limbs::get(a.at(a_col, 0));
        let mut state = state(module);
        #[cfg(feature = "enable-bin-fhe")]
        if let Some(power) = state.power(scalar, res.n()) {
            assert_eq!(Rg::WIRE_TAG, poulpy_hal::layouts::Standard::WIRE_TAG);
            let n = res.n();
            if state.rotations.is_some() {
                let shifted = crate::tfhe::rotate(&mut state, power, limbs::column(b, b_col), crate::tfhe::Action::Block);
                for (j, h) in shifted.into_iter().enumerate() {
                    limbs::put(res.at_mut(res_col, j), h);
                }
                return;
            }
            return limbs::map(&mut state, res, res_col, b, b_col, |s, x| s.rotate(x, power, n));
        }
        limbs::map(&mut state, res, res_col, b, b_col, |s, x| s.mul(x, scalar));
    }

    #[deny(unused_variables)]
    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let scalar: Handle = limbs::get(a.at(a_col, 0));
        limbs::apply(&mut state(module), res, res_col, |state, x| state.mul(x, scalar));
    }
}

unsafe impl<Rg: Ring> HalVmpImpl<Rg> for Tracer {
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        0
    }

    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_eq!(
            (res.n(), res.rows(), res.cols_in(), res.cols_out(), res.size()),
            (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size())
        );
        let n: usize = res.n();
        for (out, x) in res.raw_mut().chunks_exact_mut(n).zip(a.raw().chunks_exact(n)) {
            limbs::put(out, limbs::get(x));
        }
    }

    fn vmp_apply_dft_to_dft_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        0
    }

    fn vmp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(res.n() == a.n() && res.n() == b.n());
        assert!(a.cols() == b.cols_in() && res.cols() == b.cols_out());
        let n: usize = res.n();
        let mut state = state(module);
        for j in 0..res.size() {
            for col in 0..res.cols() {
                let sum = j.checked_add(limb_offset).filter(|&k| k < b.size()).map_or(0, |k| {
                    let pairs = (0..a.size().min(b.rows())).flat_map(|row| {
                        (0..a.cols()).map(move |input| {
                            let at = ((row * b.cols_in() + input) * b.size() * b.cols_out() + k * b.cols_out() + col) * n;
                            (limbs::get(a.at(input, row)), limbs::get(&b.raw()[at..at + n]))
                        })
                    });
                    state.sum_products(pairs)
                });
                limbs::put(res.at_mut(col, j), sum);
            }
        }
    }

    fn vmp_extract_selected_rows(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    ) {
        assert!(row_step > 0, "row_step must be positive");
        assert_eq!(
            res.hint(),
            a.hint(),
            "vmp_extract_selected_rows: res and a must carry the same PrepareHint"
        );
        assert!(res.n() == a.n() && res.cols_in() == a.cols_in() && res.cols_out() == a.cols_out());
        assert!(res.size() <= a.size(), "res.size(): {} > a.size(): {}", res.size(), a.size());
        let width: usize = res.n() * res.cols_out() * res.size();
        let a_width: usize = a.n() * a.cols_out() * a.size();
        for row in 0..res.rows() {
            for input in 0..res.cols_in() {
                let dst: usize = (row * res.cols_in() + input) * width;
                let src: usize = ((first_row + row * row_step) * a.cols_in() + input) * a_width;
                res.raw_mut()[dst..dst + width].copy_from_slice(&a.raw()[src..src + width]);
            }
        }
    }

    fn vmp_zero(module: &Module<Self>, res: &mut VmpPMatBackendMut<'_, Self, Rg>) {
        res.raw_mut().fill(0);
    }
}

unsafe impl<Rg: Ring> HalCnvImpl<Rg> for Tracer {
    fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        0
    }

    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        prepare(res, a);
    }

    fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        0
    }

    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_eq!(res.cols(), a.cols());
        for col in 0..res.cols() {
            limbs::include(res, col, a, col);
        }
    }

    fn cnv_apply_dft_tmp_bytes(module: &Module<Self>, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        0
    }

    fn cnv_by_const_apply_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        0
    }

    fn cnv_by_const_apply(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_eq!(b.n(), 1, "the constant of a convolution by a constant is of degree 1");
        let constant: Vec<Handle> = limbs::column(b, b_col);
        let mut state = state(module);
        assert_eq!(a.n(), res.n());
        let column: Vec<Handle> = limbs::column(a, a_col);
        for j in 0..res.size() {
            let handle: Handle = convolution(&mut state, &column, &constant, j + cnv_offset);
            limbs::put(res.at_mut(res_col, j), handle);
        }
    }

    fn cnv_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_eq!(
            res.n(),
            a.n(),
            "the left operand of a convolution is of the degree of its result"
        );
        assert!(
            res.n().is_multiple_of(b.n()),
            "the right operand degree must divide the result degree"
        );
        let mut state = state(module);
        let left: Vec<Handle> = limbs::column(a, a_col);
        let right: Vec<Handle> = limbs::column(b, b_col)
            .into_iter()
            .map(|x| match b_galois {
                1 => x,
                galois => state.automorphism::<Rg>(x, galois),
            })
            .collect();
        for j in 0..res.size() {
            let handle: Handle = convolution(&mut state, &left, &right, j + cnv_offset);
            limbs::put(res.at_mut(res_col, j), handle);
        }
    }
}

unsafe impl<P: PRNG, Rg: Ring> HalSamplingImpl<P, Rg> for Tracer {
    // Tracer::source draws from the portable backend even for a symbolic run.
    const MODULE_SUPPORTED: bool = <poulpy_cpu_portable::FFT64Portable as HalSamplingImpl<P, Rg>>::MODULE_SUPPORTED;

    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        <Self as HalScalarZnxImpl<Rg>>::scalar_znx_fill_distribution(module, res, res_col, dist, seed);
    }

    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        add_noise::<Rg, _>(module, base2k, k, res, res_col, noise);
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        add_noise::<Rg, _>(module, base2k, k, res, res_col, noise);
    }
}
