// One forwarding per method of the extension points: a change to an OEP signature changes it here too.

use super::{Capturing, retag, tapped};
use poulpy_hal::layouts::{
    Backend, CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, ConjugateInvariant,
    MatZnxBackendMut, MatZnxBackendRef, Module, Ring, RoundingWitness, ScalarZnxBackendMut, ScalarZnxBackendRef, ScratchArena,
    SvpPPolBackendMut, SvpPPolBackendRef, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxBigBackendRef,
    VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftToBackendMut, VecZnxToBackendMut, VmpPMatBackendMut, VmpPMatBackendRef,
    check_embedded_degree, vec_znx_backend_ref_from_mut,
};
use poulpy_hal::oep::*;
use poulpy_hal::prng::{PRNG, PRNGId};
use poulpy_hal::sampling::{Distribution, Noise};
use poulpy_hal::source::{PrivateSeed, Source};

// The offsets of the normalizations the shifts run, `(k, a_size, base2k, res_k)`, as HAL's derived shifts compute them.
fn lsh_normalize_offset(k: usize, a_size: usize, base2k: usize, _res_k: usize) -> i64 {
    lsh_offset(k, a_size.checked_mul(base2k).expect("shift width overflows usize"))
}

fn rsh_normalize_offset<B: Backend>(k: usize, _a_size: usize, _base2k: usize, res_k: usize) -> i64 {
    rsh_offset::<B>(k, res_k)
}

// A plain or in-place shift leaves its normalized column available for reporting.
macro_rules! shift {
    ($shift:ident, $assign:ident, $offset:expr) => {
        fn $shift(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut VecZnxBackendMut<'_, Self, Rg>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, Self, Rg>,
            a_col: usize,
            scratch: &mut ScratchArena<'_, Self>,
        ) {
            let base = module.reinterpret::<B>();
            let res_k = res.size().checked_mul(base2k).expect("shift precision overflows usize");
            let offset = ($offset)(k, a.size(), base2k, res_k);
            B::$shift(
                base,
                base2k,
                k,
                res,
                res_col,
                a,
                a_col,
                &mut scratch.borrow().into_backend::<B>(),
            );
            tapped::report_normalized::<B, Rg>(
                base,
                &vec_znx_backend_ref_from_mut::<B, Rg>(res),
                res_col,
                (base2k, res_k, offset),
                (a.size(), base2k),
            );
        }

        fn $assign(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            a: &mut VecZnxBackendMut<'_, Self, Rg>,
            a_col: usize,
            scratch: &mut ScratchArena<'_, Self>,
        ) {
            let base = module.reinterpret::<B>();
            let size = a.size();
            let res_k = size.checked_mul(base2k).expect("shift precision overflows usize");
            let offset = ($offset)(k, size, base2k, res_k);
            B::$assign(base, base2k, k, a, a_col, &mut scratch.borrow().into_backend::<B>());
            tapped::report_normalized::<B, Rg>(
                base,
                &vec_znx_backend_ref_from_mut::<B, Rg>(a),
                a_col,
                (base2k, res_k, offset),
                (size, base2k),
            );
        }
    };
}

// A fused accumulation hides the shifted column. When observing, run the derived accumulation of `B`, step by step,
// so that it refuses what `B` refuses, in its order, and report the shifted column before accumulating it.
macro_rules! shift_accumulate {
    ($name:ident, $shift:ident, $accumulate:ident, $offset:expr) => {
        fn $name(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut VecZnxBackendMut<'_, Self, Rg>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, Self, Rg>,
            a_col: usize,
            scratch: &mut ScratchArena<'_, Self>,
        ) {
            let base = module.reinterpret::<B>();
            let mut scratch = scratch.borrow().into_backend::<B>();
            if super::installed::<B, Rg>().is_none() {
                return B::$name(base, base2k, k, res, res_col, a, a_col, &mut scratch);
            }
            vec_znx_shift_accumulate::<B, Rg>(
                a.n(),
                res.size(),
                &mut scratch,
                |tmp, rest| $shift::<B, Rg>(base, base2k, k, tmp, 0, a, a_col, rest),
                |tmp| {
                    // The accumulation would refuse after the report: check what it refuses first.
                    check_embedded_degree(res.n(), tmp.n());
                    assert!(res_col < res.cols(), "column index out of bounds");
                    B::check_znx_column::<B::ZnxWord>(&B::view_ref_mut(res.data()), res.shape(), res_col);
                    let res_k = tmp.size().checked_mul(base2k).expect("shift precision overflows usize");
                    let offset = ($offset)(k, a.size(), base2k, res_k);
                    tapped::report_normalized::<B, Rg>(base, tmp, 0, (base2k, res_k, offset), (a.size(), base2k));
                    <B as HalVecZnxImpl<Rg>>::$accumulate(base, res, res_col, tmp, 0);
                },
            );
        }
    };
}

unsafe impl<B: HalVecZnxImpl<Rg> + 'static, Rg: Ring> HalVecZnxImpl<Rg> for Capturing<B> {
    fn vec_znx_zero(module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_zero(module.reinterpret::<B>(), res, res_col)
    }
    fn vec_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxImpl<Rg>>::vec_znx_normalize_tmp_bytes(module.reinterpret::<B>())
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
        tapped::vec_znx_normalize::<B, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch,
        )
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
        tapped::vec_znx_normalize_assign::<B, Rg>(module, base2k, k, a_offset, a, a_col, scratch)
    }
    fn vec_znx_gadget_decompose_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxImpl<Rg>>::vec_znx_gadget_decompose_tmp_bytes(module.reinterpret::<B>())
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
        tapped::vec_znx_gadget_decompose::<B, Rg>(module, res, res_col, a, a_col, base2k, k_digit, scratch)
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
        <B as HalVecZnxImpl<Rg>>::vec_znx_add(module.reinterpret::<B>(), res, res_col, a, a_col, b, b_col)
    }
    fn vec_znx_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_add_assign(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn vec_znx_add_scalar_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_limb: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_add_scalar_assign(module.reinterpret::<B>(), res, res_col, res_limb, a, a_col)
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
        <B as HalVecZnxImpl<Rg>>::vec_znx_sub(module.reinterpret::<B>(), res, res_col, a, a_col, b, b_col)
    }
    fn vec_znx_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_sub_assign(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn vec_znx_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_sub_negate_assign(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn vec_znx_negate(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_negate(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn vec_znx_negate_assign(module: &Module<Self>, a: &mut VecZnxBackendMut<'_, Self, Rg>, a_col: usize) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_negate_assign(module.reinterpret::<B>(), a, a_col)
    }
    fn vec_znx_lsh_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        B::vec_znx_lsh_tmp_bytes(module.reinterpret(), res_size).max(vec_znx_lsh_tmp_bytes_derived::<Self, Rg>(module, res_size))
    }
    fn vec_znx_rsh_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        B::vec_znx_rsh_tmp_bytes(module.reinterpret(), res_size).max(vec_znx_rsh_tmp_bytes_derived::<Self, Rg>(module, res_size))
    }
    shift!(vec_znx_lsh, vec_znx_lsh_assign, lsh_normalize_offset);
    shift!(vec_znx_rsh, vec_znx_rsh_assign, rsh_normalize_offset::<B>);
    shift_accumulate!(vec_znx_lsh_add, vec_znx_lsh_derived, vec_znx_add_assign, lsh_normalize_offset);
    shift_accumulate!(vec_znx_lsh_sub, vec_znx_lsh_derived, vec_znx_sub_assign, lsh_normalize_offset);
    shift_accumulate!(
        vec_znx_rsh_add,
        vec_znx_rsh_derived,
        vec_znx_add_assign,
        rsh_normalize_offset::<B>
    );
    shift_accumulate!(
        vec_znx_rsh_sub,
        vec_znx_rsh_derived,
        vec_znx_sub_assign,
        rsh_normalize_offset::<B>
    );
    fn vec_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_automorphism(module.reinterpret::<B>(), k, res, res_col, a, a_col)
    }
    fn vec_znx_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxImpl<Rg>>::vec_znx_automorphism_assign_tmp_bytes(module.reinterpret::<B>())
    }
    fn vec_znx_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_automorphism_assign(
            module.reinterpret::<B>(),
            k,
            res,
            res_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vec_znx_switch_ring(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        tapped::vec_znx_switch_ring::<B, Rg>(module, res, res_col, a, a_col)
    }
    fn vec_znx_copy(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_copy(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn vec_znx_fill_uniform_source(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        source: &mut Source,
    ) {
        <B as HalVecZnxImpl<Rg>>::vec_znx_fill_uniform_source(module.reinterpret::<B>(), base2k, k, res, res_col, source);
        tapped::vec_znx_fill_uniform_source::<B, Rg>(module.reinterpret(), res, res_col, base2k, k);
    }
    fn vec_znx_fill_uniform_source_all<R: VecZnxToBackendMut<Self, Rg>>(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut R,
        source: &mut Source,
    ) {
        if super::installed::<B, Rg>().is_some() {
            vec_znx_fill_uniform_source_all_derived::<Self, _, Rg>(module, base2k, k, res, source);
        } else {
            B::vec_znx_fill_uniform_source_all(module.reinterpret(), base2k, k, &mut &mut res.to_backend_mut(), source);
        }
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
        <B as HalVecZnxImpl<Rg>>::vec_znx_add_noise(module.reinterpret::<B>(), base2k, k, res, res_col, noise, seed);
        tapped::vec_znx_add_noise::<B, Rg>(module.reinterpret(), res, res_col, base2k, k, noise, seed);
    }
}

impl<B: HalSamplingPrngs + 'static> HalSamplingPrngs for Capturing<B> {
    fn prepare_prng_id(id: PRNGId) {
        B::prepare_prng_id(id)
    }
}

// A tap receives the seed and the module, so only a draw using the corresponding module generator
// can be reconstructed from its report. An untapped typed call retains the base backend's semantics.
fn check_generator<B: Backend + 'static, P: PRNG, Rg: Ring>(expected: PRNGId) {
    if super::installed::<B, Rg>().is_some() {
        assert!(P::ID == expected, "typed sampling PRNG differs from the module");
    }
}

unsafe impl<B: HalSamplingImpl<P, Rg> + 'static, P: PRNG, Rg: Ring> HalSamplingImpl<P, Rg> for Capturing<B> {
    const MODULE_SUPPORTED: bool = B::MODULE_SUPPORTED;

    fn prepare_prng() {
        <B as HalSamplingImpl<P, Rg>>::prepare_prng()
    }

    fn prepare_module_prng() {
        <B as HalSamplingImpl<P, Rg>>::prepare_module_prng()
    }

    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        check_generator::<B, P, Rg>(module.sampling_prngs().secret);
        <B as HalSamplingImpl<P, Rg>>::scalar_znx_fill_distribution(module.reinterpret::<B>(), res, res_col, dist, seed);
        tapped::scalar_znx_fill_distribution::<B, Rg>(module.reinterpret(), res, res_col, dist);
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
        check_generator::<B, P, Rg>(module.sampling_prngs().noise);
        <B as HalSamplingImpl<P, Rg>>::vec_znx_add_noise(module.reinterpret::<B>(), base2k, k, res, res_col, noise, seed);
        tapped::vec_znx_add_noise::<B, Rg>(module.reinterpret(), res, res_col, base2k, k, noise, seed);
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
        check_generator::<B, P, Rg>(module.sampling_prngs().noise);
        <B as HalSamplingImpl<P, Rg>>::vec_znx_big_add_noise(
            module.reinterpret::<B>(),
            base2k,
            k,
            &mut retag::big_mut(res),
            res_col,
            noise,
            seed,
        );
        super::report::<B, Rg, _>(|tap| tap.sampled(module.reinterpret::<B>(), (res.n(), res.size()), base2k, k, noise, seed));
    }
}

unsafe impl<B: HalScalarZnxImpl<Rg> + 'static, Rg: Ring> HalScalarZnxImpl<Rg> for Capturing<B> {
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        <B as HalScalarZnxImpl<Rg>>::scalar_znx_fill_distribution(module.reinterpret::<B>(), res, res_col, dist, seed);
        tapped::scalar_znx_fill_distribution::<B, Rg>(module.reinterpret(), res, res_col, dist);
    }
    fn scalar_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalScalarZnxImpl<Rg>>::scalar_znx_automorphism(module.reinterpret::<B>(), k, res, res_col, a, a_col)
    }
}

unsafe impl<B: HalMatZnxImpl<Rg> + 'static, Rg: Ring> HalMatZnxImpl<Rg> for Capturing<B> {
    fn mat_znx_add_assign(module: &Module<Self>, res: &mut MatZnxBackendMut<'_, Self, Rg>, a: &MatZnxBackendRef<'_, Self, Rg>) {
        <B as HalMatZnxImpl<Rg>>::mat_znx_add_assign(module.reinterpret::<B>(), res, a)
    }
    fn mat_znx_copy(
        module: &Module<Self>,
        res: &mut MatZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalMatZnxImpl<Rg>>::mat_znx_copy(module.reinterpret::<B>(), res, res_col, a, a_col)
    }
    fn mat_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        B::mat_znx_normalize_tmp_bytes(module.reinterpret())
    }
    fn mat_znx_normalize(
        module: &Module<Self>,
        res: &mut MatZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base = module.reinterpret::<B>();
        B::mat_znx_normalize(
            base,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_base2k,
            a_col,
            &mut scratch.borrow().into_backend::<B>(),
        );
        tapped::report_matrix::<B, Rg>(
            base,
            res,
            res_col,
            (res_base2k, res_k, res_offset),
            (a.rows(), a.size(), a_base2k),
        );
    }
    fn mat_znx_normalize_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut MatZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base = module.reinterpret::<B>();
        B::mat_znx_normalize_assign(base, base2k, k, a_offset, a, a_col, &mut scratch.borrow().into_backend::<B>());
        tapped::report_matrix::<B, Rg>(base, a, a_col, (base2k, k, a_offset), (a.rows(), a.size(), base2k));
    }
}

unsafe impl<B: HalVecZnxMonomialImpl + 'static> HalVecZnxMonomialImpl for Capturing<B> {
    fn vec_znx_rotate(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        <B as HalVecZnxMonomialImpl>::vec_znx_rotate(module.reinterpret::<B>(), k, res, res_col, a, a_col)
    }
    fn vec_znx_rotate_assign_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxMonomialImpl>::vec_znx_rotate_assign_tmp_bytes(module.reinterpret::<B>())
    }
    fn vec_znx_rotate_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBackendMut<'_, Self>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxMonomialImpl>::vec_znx_rotate_assign(
            module.reinterpret::<B>(),
            k,
            a,
            a_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vec_znx_mul_xp_minus_one(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        <B as HalVecZnxMonomialImpl>::vec_znx_mul_xp_minus_one(module.reinterpret::<B>(), k, res, res_col, a, a_col)
    }
    fn vec_znx_mul_xp_minus_one_assign_tmp_bytes(module: &Module<Self>, size: usize) -> usize {
        <B as HalVecZnxMonomialImpl>::vec_znx_mul_xp_minus_one_assign_tmp_bytes(module.reinterpret::<B>(), size)
    }
    fn vec_znx_mul_xp_minus_one_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxMonomialImpl>::vec_znx_mul_xp_minus_one_assign(
            module.reinterpret::<B>(),
            k,
            res,
            res_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
}

unsafe impl<B: HalVecZnxCIImpl + 'static> HalVecZnxCIImpl for Capturing<B> {
    fn vec_znx_ci_embed(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        tapped::vec_znx_ci_embed::<B>(module, res, res_col, a, a_col)
    }
    fn vec_znx_ci_trace(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, ConjugateInvariant>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        tapped::vec_znx_ci_trace::<B>(module, res, res_col, a, a_col)
    }
}

unsafe impl<B: HalScalarZnxCIImpl + 'static> HalScalarZnxCIImpl for Capturing<B> {
    fn scalar_znx_ci_embed(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        tapped::scalar_znx_ci_embed::<B>(module, res, res_col, a, a_col)
    }
}

unsafe impl<B: HalVecZnxBigImpl<Rg> + 'static, Rg: Ring> HalVecZnxBigImpl<Rg> for Capturing<B> {
    fn vec_znx_big_from_small(
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_from_small(&mut retag::big_mut(res), res_col, a, a_col)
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
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_add(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
            &retag::big_ref(b),
            b_col,
        )
    }
    fn vec_znx_big_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
        )
    }
    fn vec_znx_big_add_small(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_small(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
            b,
            b_col,
        )
    }
    fn vec_znx_big_add_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_small_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
        )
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
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
            &retag::big_ref(b),
            b_col,
        )
    }
    fn vec_znx_big_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
        )
    }
    fn vec_znx_big_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_negate_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
        )
    }
    fn vec_znx_big_sub_small_a(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_a(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
            &retag::big_ref(b),
            b_col,
        )
    }
    fn vec_znx_big_sub_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
        )
    }
    fn vec_znx_big_sub_small_b(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_b(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
            b,
            b_col,
        )
    }
    fn vec_znx_big_sub_small_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_negate_assign(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
        )
    }
    fn vec_znx_big_inner_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_inner_sum(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            res_coeff,
            &retag::big_ref(a),
            a_col,
        )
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
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_col_weighted_sum(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            weights,
            weights_col,
            cols,
            coeffs,
        )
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
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_scalar_product(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
            b,
            b_col,
        )
    }
    fn vec_znx_big_negate(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_negate(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
        )
    }
    fn vec_znx_big_negate_assign(module: &Module<Self>, a: &mut VecZnxBigBackendMut<'_, Self, Rg>, a_col: usize) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_negate_assign(module.reinterpret::<B>(), &mut retag::big_mut(a), a_col)
    }
    fn vec_znx_big_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module.reinterpret::<B>())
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
        tapped::vec_znx_big_normalize::<B, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witness, scratch,
        )
    }
    fn vec_znx_big_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            quotient_size,
            remainder_size,
        )
    }
    fn vec_znx_big_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism(
            module.reinterpret::<B>(),
            k,
            &mut retag::big_mut(res),
            res_col,
            &retag::big_ref(a),
            a_col,
        )
    }
    fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism_assign_tmp_bytes(module.reinterpret::<B>())
    }
    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism_assign(
            module.reinterpret::<B>(),
            k,
            &mut retag::big_mut(a),
            a_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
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
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_noise(
            module.reinterpret::<B>(),
            base2k,
            k,
            &mut retag::big_mut(res),
            res_col,
            noise,
            seed,
        );
        super::report::<B, Rg, _>(|tap| tap.sampled(module.reinterpret::<B>(), (res.n(), res.size()), base2k, k, noise, seed));
    }
}

unsafe impl<B: HalVecZnxDftImpl<Rg> + 'static, Rg: Ring> HalVecZnxDftImpl<Rg> for Capturing<B> {
    fn vec_znx_dft_apply(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_apply(
            module.reinterpret::<B>(),
            step,
            offset,
            &mut retag::dft_mut(res),
            res_col,
            a,
            a_col,
        )
    }
    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply_tmp_bytes(module.reinterpret::<B>())
    }
    fn vec_znx_idft_apply(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply(
            module.reinterpret::<B>(),
            &mut retag::big_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vec_znx_idft_normalize_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module.reinterpret::<B>(), res_size, a_size)
    }
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_carry_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            a_size,
            quotient_size,
            remainder_size,
        )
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
        tapped::vec_znx_idft_normalize::<B, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, scratch,
        )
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
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_add(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
            &retag::dft_ref(b),
            b_col,
        )
    }
    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_add_assign(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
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
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
            &retag::dft_ref(b),
            b_col,
        )
    }
    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub_assign(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
    }
    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub_negate_assign(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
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
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_copy(
            module.reinterpret::<B>(),
            step,
            offset,
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
    }
    fn vec_znx_dft_zero(module: &Module<Self>, res: &mut VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_zero(module.reinterpret::<B>(), &mut retag::dft_mut(res), res_col)
    }
    type AutomorphismPlan = <B as HalVecZnxDftImpl<Rg>>::AutomorphismPlan;
    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_plan(module.reinterpret::<B>(), n, p)
    }
    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_with_plan(
            module.reinterpret::<B>(),
            plan,
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
    }
    fn vec_znx_dft_automorphism(
        module: &Module<Self>,
        p: i64,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism(
            module.reinterpret::<B>(),
            p,
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
        )
    }
    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_add_with_plan_tmp_bytes(module.reinterpret::<B>(), res_size, a_size)
    }
    fn vec_znx_dft_automorphism_add_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_add_with_plan(
            module.reinterpret::<B>(),
            plan,
            &mut retag::dft_mut(res),
            res_col,
            &retag::dft_ref(a),
            a_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
}

unsafe impl<B: HalSvpImpl<Rg> + 'static, Rg: Ring> HalSvpImpl<Rg> for Capturing<B> {
    fn svp_ppol_prepare(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalSvpImpl<Rg>>::svp_ppol_prepare(module.reinterpret::<B>(), &mut retag::svp_mut(res), res_col, a, a_col)
    }
    fn svp_ppol_copy(
        module: &Module<Self>,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalSvpImpl<Rg>>::svp_ppol_copy(
            module.reinterpret::<B>(),
            &mut retag::svp_mut(res),
            res_col,
            &retag::svp_ref(a),
            a_col,
        )
    }
    fn svp_apply_dft_tmp_bytes(module: &Module<Self>, b_size: usize) -> usize {
        <B as HalSvpImpl<Rg>>::svp_apply_dft_tmp_bytes(module.reinterpret::<B>(), b_size)
    }
    fn svp_apply_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalSvpImpl<Rg>>::svp_apply_dft(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::svp_ref(a),
            a_col,
            b,
            b_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <B as HalSvpImpl<Rg>>::svp_apply_dft_to_dft(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::svp_ref(a),
            a_col,
            &retag::dft_ref(b),
            b_col,
        )
    }
    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <B as HalSvpImpl<Rg>>::svp_apply_dft_to_dft_assign(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            res_col,
            &retag::svp_ref(a),
            a_col,
        )
    }
}

unsafe impl<B: HalVmpImpl<Rg> + 'static, Rg: Ring> HalVmpImpl<Rg> for Capturing<B> {
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        <B as HalVmpImpl<Rg>>::vmp_pmat_prepare_tmp_bytes(module.reinterpret::<B>(), rows, cols_in, cols_out, size)
    }
    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVmpImpl<Rg>>::vmp_pmat_prepare(
            module.reinterpret::<B>(),
            &mut retag::vmp_mut(res),
            a,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vmp_apply_dft_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        <B as HalVmpImpl<Rg>>::vmp_apply_dft_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            a_size,
            b_rows,
            b_cols_in,
            b_cols_out,
            b_size,
        )
    }
    fn vmp_apply_dft<R: VecZnxDftToBackendMut<Self, Rg>>(
        module: &Module<Self>,
        res: &mut R,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        B::vmp_apply_dft(
            module.reinterpret::<B>(),
            &mut &mut retag::dft_mut(&mut res.to_backend_mut()),
            a,
            &retag::vmp_ref(b),
            &mut scratch.borrow().into_backend::<B>(),
        )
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
        <B as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            a_size,
            b_rows,
            b_cols_in,
            b_cols_out,
            b_size,
        )
    }
    fn vmp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            &retag::dft_ref(a),
            &retag::vmp_ref(b),
            limb_offset,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vmp_apply_dft_to_dft_add_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        <B as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_add_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            a_size,
            b_rows,
            b_cols_in,
            b_cols_out,
            b_size,
        )
    }
    fn vmp_apply_dft_to_dft_add(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_add(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            &retag::dft_ref(a),
            &retag::vmp_ref(b),
            limb_offset,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn vmp_extract_selected_rows(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    ) {
        <B as HalVmpImpl<Rg>>::vmp_extract_selected_rows(
            module.reinterpret::<B>(),
            &mut retag::vmp_mut(res),
            &retag::vmp_ref(a),
            first_row,
            row_step,
        )
    }
    fn vmp_zero(module: &Module<Self>, res: &mut VmpPMatBackendMut<'_, Self, Rg>) {
        <B as HalVmpImpl<Rg>>::vmp_zero(module.reinterpret::<B>(), &mut retag::vmp_mut(res))
    }
}

unsafe impl<B: HalCnvImpl<Rg> + 'static, Rg: Ring> HalCnvImpl<Rg> for Capturing<B> {
    fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_pvec_left_prepare_tmp_bytes(module.reinterpret::<B>(), res_size, a_size)
    }
    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalCnvImpl<Rg>>::cnv_pvec_left_prepare(
            module.reinterpret::<B>(),
            &mut retag::cnv_left_mut(res),
            a,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_pvec_right_prepare_tmp_bytes(module.reinterpret::<B>(), res_size, a_size)
    }
    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalCnvImpl<Rg>>::cnv_pvec_right_prepare(
            module.reinterpret::<B>(),
            &mut retag::cnv_right_mut(res),
            a,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_apply_dft_tmp_bytes(module: &Module<Self>, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_apply_dft_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
    }
    fn cnv_by_const_apply_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_by_const_apply_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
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
        <B as HalCnvImpl<Rg>>::cnv_by_const_apply(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
            b,
            b_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_by_const_apply_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_by_const_apply_add_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
    }
    fn cnv_by_const_apply_add(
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
        <B as HalCnvImpl<Rg>>::cnv_by_const_apply_add(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::big_mut(res),
            res_col,
            a,
            a_col,
            b,
            b_col,
            &mut scratch.borrow().into_backend::<B>(),
        )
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
        <B as HalCnvImpl<Rg>>::cnv_apply_dft(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::dft_mut(res),
            res_col,
            &retag::cnv_left_ref(a),
            a_col,
            &retag::cnv_right_ref(b),
            b_col,
            b_galois,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_apply_dft_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_apply_dft_add_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
    }
    fn cnv_apply_dft_add(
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
        <B as HalCnvImpl<Rg>>::cnv_apply_dft_add(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::dft_mut(res),
            res_col,
            &retag::cnv_left_ref(a),
            a_col,
            &retag::cnv_right_ref(b),
            b_col,
            b_galois,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_apply_dft_sum_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_apply_dft_sum_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
    }
    fn cnv_apply_dft_sum(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        terms: &[CnvDftAccTerm<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalCnvImpl<Rg>>::cnv_apply_dft_sum(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::dft_mut(res),
            res_col,
            retag::cnv_terms(terms),
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_pairwise_apply_dft_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_pairwise_apply_dft_tmp_bytes(module.reinterpret::<B>(), cnv_offset, res_size, a_size, b_size)
    }
    fn cnv_pairwise_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalCnvImpl<Rg>>::cnv_pairwise_apply_dft(
            module.reinterpret::<B>(),
            cnv_offset,
            &mut retag::dft_mut(res),
            res_col,
            &retag::cnv_left_ref(a),
            &retag::cnv_right_ref(b),
            i,
            j,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
    fn cnv_pvec_self_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        <B as HalCnvImpl<Rg>>::cnv_pvec_self_prepare_tmp_bytes(module.reinterpret::<B>(), res_size, a_size)
    }
    fn cnv_pvec_self_prepare(
        module: &Module<Self>,
        left: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        right: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <B as HalCnvImpl<Rg>>::cnv_pvec_self_prepare(
            module.reinterpret::<B>(),
            &mut retag::cnv_left_mut(left),
            &mut retag::cnv_right_mut(right),
            a,
            &mut scratch.borrow().into_backend::<B>(),
        )
    }
}
