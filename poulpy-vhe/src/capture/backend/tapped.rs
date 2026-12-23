//! The kernels of [`Capturing<B>`] that report to the installed [`Tap`](super::Tap): each runs the kernel of `B`,
//! then reports what it wrote.

use std::{cell::Cell, marker::PhantomData};

use super::{Capturing, ColumnEvent, ColumnMap, RoundingShape, Tap, TapWitness, report, retag};
use poulpy_hal::{
    layouts::{
        Backend, ConjugateInvariant, MatZnxBackendMut, Module, Ring, RoundingWitness, ScalarZnxBackendMut, ScalarZnxBackendRef,
        ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendRef, VecZnxDftBackendMut,
        mat_znx_at_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_ref_from_mut,
    },
    oep::{
        HalScalarZnxCIImpl, HalVecZnxBigImpl, HalVecZnxCIImpl, HalVecZnxDftImpl, HalVecZnxImpl, check_big_normalize,
        check_idft_normalize,
    },
    sampling::{Distribution, Noise},
    source::PrivateSeed,
};

pub(super) fn report_normalized<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    res: &VecZnxBackendRef<'_, B, Rg>,
    col: usize,
    (res_base2k, res_k, res_offset): (usize, usize, i64),
    (a_size, a_base2k): (usize, usize),
) {
    report::<B, Rg, _>(|tap| {
        let shape = RoundingShape {
            n: res.n(),
            res_size: res.size(),
            res_base2k,
            res_k,
            res_offset,
            a_size,
            a_base2k,
            idft: false,
        };
        tap.column(module, ColumnEvent::Normalize(shape), res, col);
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn vec_znx_normalize<B: HalVecZnxImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Rg>,
    a_base2k: usize,
    a_col: usize,
    scratch: &mut ScratchArena<'_, Capturing<B>>,
) {
    let module: &Module<B> = module.reinterpret::<B>();
    B::vec_znx_normalize(
        module,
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
    report_normalized::<B, Rg>(
        module,
        &vec_znx_backend_ref_from_mut::<B, Rg>(res),
        res_col,
        (res_base2k, res_k, res_offset),
        (a.size(), a_base2k),
    );
}

pub(super) fn vec_znx_normalize_assign<B: HalVecZnxImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    base2k: usize,
    k: usize,
    a_offset: i64,
    a: &mut VecZnxBackendMut<'_, B, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, Capturing<B>>,
) {
    let module = module.reinterpret::<B>();
    B::vec_znx_normalize_assign(
        module,
        base2k,
        k,
        a_offset,
        a,
        a_col,
        &mut scratch.borrow().into_backend::<B>(),
    );
    let size = a.size();
    report_normalized::<B, Rg>(
        module,
        &vec_znx_backend_ref_from_mut::<B, Rg>(a),
        a_col,
        (base2k, k, a_offset),
        (size, base2k),
    );
}

/// Visit entries in the order of the derived loop. Rows past the source
/// are zero-filled and do not correspond to normalizations.
pub(super) fn report_matrix<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    res: &mut MatZnxBackendMut<'_, B, Rg>,
    col: usize,
    output: (usize, usize, i64),
    (rows, size, base2k): (usize, usize, usize),
) {
    if super::installed::<B, Rg>().is_some() {
        for row in 0..rows.min(res.rows()) {
            for input in 0..res.cols_in() {
                let entry = mat_znx_at_backend_mut_from_mut::<B, Rg>(res, row, input);
                report_normalized::<B, Rg>(
                    module,
                    &vec_znx_backend_ref_from_mut::<B, Rg>(&entry),
                    col,
                    output,
                    (size, base2k),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn vec_znx_gadget_decompose<B: HalVecZnxImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Rg>,
    a_col: usize,
    base2k: usize,
    k_digit: usize,
    scratch: &mut ScratchArena<'_, Capturing<B>>,
) {
    let module: &Module<B> = module.reinterpret::<B>();
    B::vec_znx_gadget_decompose(
        module,
        res,
        res_col,
        a,
        a_col,
        base2k,
        k_digit,
        &mut scratch.borrow().into_backend::<B>(),
    );
    report::<B, Rg, _>(|tap| tap.column(module, ColumnEvent::DecomposeInput { base2k, k: k_digit }, a, a_col));
    report::<B, Rg, _>(|tap| {
        tap.column(
            module,
            ColumnEvent::Digits { base2k, k: k_digit },
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            res_col,
        )
    });
}

pub(super) fn vec_znx_add_noise<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    res: &VecZnxBackendMut<'_, B, Rg>,
    res_col: usize,
    base2k: usize,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) {
    report::<B, Rg, _>(|tap| {
        tap.noised(
            module,
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            res_col,
            base2k,
            k,
            noise,
            seed,
        )
    });
}

pub(super) fn scalar_znx_fill_distribution<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    res: &ScalarZnxBackendMut<'_, B, Rg>,
    col: usize,
    dist: Distribution,
) {
    let event = match dist {
        // Its law states the support alone, which the bound of a private value does too.
        Distribution::TernaryProb(_) => ColumnEvent::Ternary,
        dist => ColumnEvent::Secret(dist),
    };
    report::<B, Rg, _>(|tap| {
        tap.column(module, event, &scalar_znx_as_vec_znx_backend_ref_from_mut::<B, Rg>(res), col);
    });
}

pub(super) fn vec_znx_fill_uniform_source<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    res: &VecZnxBackendMut<'_, B, Rg>,
    col: usize,
    base2k: usize,
    k: usize,
) {
    report::<B, Rg, _>(|tap| {
        tap.column(
            module,
            ColumnEvent::Uniform { base2k, k },
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            col,
        );
    });
}

/// What a rounding hands over, what the tap takes of it or what its caller does, and the arena of the tap that
/// the normalization runs on in place of the scratch of its caller when the tap takes the carry.
///
/// # Panics
///
/// When both take a witness: a rounding hands over one. When the tap takes one without announcing it through
/// [`Tap::witnesses`].
fn taken<'a, B: Backend, Rg: Ring>(
    tap: &'a mut dyn Tap<B, Rg>,
    module: &Module<B>,
    rounding: &RoundingShape,
    caller: Option<RoundingWitness<'a, B, Rg>>,
) -> (Option<RoundingWitness<'a, B, Rg>>, Option<ScratchArena<'a, B>>) {
    let announced: bool = tap.witnesses();
    let taken: Option<TapWitness<'a, B, Rg>> = tap.witness(module, rounding);
    assert!(
        taken.is_none() || announced,
        "a tap takes the witness of a rounding it does not announce"
    );
    assert!(
        taken.is_none() || caller.is_none(),
        "a rounding hands over one witness: its caller takes one, and so does the tap of the capture"
    );
    match taken {
        Some(TapWitness::Sum(sum, col)) => (Some(RoundingWitness::Sum(sum, col)), None),
        Some(TapWitness::Carry(carry, arena)) => (Some(RoundingWitness::Carry(carry)), Some(arena)),
        None => (caller, None),
    }
}

/// Tells the installed tap that the rounding it was asked about was refused, when a refusal unwinds between the
/// request and the return of the kernel of `B`. It acts once the report has restored the tap, so a caller that
/// catches the refusal can retry the rounding.
struct Request<'a, B: Backend + 'static, Rg: Ring> {
    module: &'a Module<B>,
    rounding: &'a RoundingShape,
    pending: Cell<bool>,
    _ring: PhantomData<fn() -> Rg>,
}

impl<'a, B: Backend + 'static, Rg: Ring> Request<'a, B, Rg> {
    fn new(module: &'a Module<B>, rounding: &'a RoundingShape) -> Self {
        Self {
            module,
            rounding,
            pending: Cell::new(false),
            _ring: PhantomData,
        }
    }
}

impl<B: Backend + 'static, Rg: Ring> Drop for Request<'_, B, Rg> {
    fn drop(&mut self) {
        if self.pending.get() {
            report::<B, Rg, _>(|tap| tap.refused(self.module, self.rounding));
        }
    }
}

/// Runs `run`, one rounding of a fused step of `B`, into column `col` of `res` under the installed tap, as a kernel
/// of [`Capturing<B>`] runs its own: with the witness the tap takes of `rounding` and the arena it hands over with a
/// carry, then reports the column. A refusal that unwinds out of `run` reports [`Tap::refused`]. Without a tap,
/// `run` is handed nothing.
///
/// The step passes the checks of its whole call before its first rounding, so that an invalid call asks nothing of
/// the tap.
///
/// # Panics
///
/// When the tap takes a witness without announcing it through [`Tap::witnesses`].
#[allow(clippy::type_complexity)]
pub fn report_rounding<B: Backend + 'static, Rg: Ring>(
    module: &Module<B>,
    rounding: &RoundingShape,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    col: usize,
    run: &mut dyn FnMut(&mut VecZnxBackendMut<'_, B, Rg>, Option<RoundingWitness<'_, B, Rg>>, Option<ScratchArena<'_, B>>),
) {
    let request: Request<'_, B, Rg> = Request::new(module, rounding);
    let reported: Option<()> = report::<B, Rg, _>(|tap| {
        request.pending.set(true);
        let (witness, arena) = taken(tap, module, rounding, None);
        run(res, witness, arena);
        request.pending.set(false);
        tap.column(
            module,
            ColumnEvent::Round(*rounding),
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            col,
        );
    });
    if reported.is_none() {
        run(res, None, None);
    }
}

/// The kernel of `B`, with the witness the tap takes of the rounding, or the one of its caller: the operand,
/// copied to the column of a sum, or the carry of the rounding.
#[allow(clippy::too_many_arguments)]
pub(super) fn vec_znx_big_normalize<B: HalVecZnxBigImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, Capturing<B>, Rg>,
    a_base2k: usize,
    a_col: usize,
    witness: Option<RoundingWitness<'_, Capturing<B>, Rg>>,
    scratch: &mut ScratchArena<'_, Capturing<B>>,
) {
    let module: &Module<B> = module.reinterpret::<B>();
    let a: VecZnxBigBackendRef<'_, B, Rg> = retag::big_ref(a);
    let mut scratch: ScratchArena<'_, B> = scratch.borrow().into_backend::<B>();
    let mut witness: Option<RoundingWitness<'_, B, Rg>> = witness.map(retag::witness);
    let rounding = RoundingShape {
        n: a.n(),
        res_size: res.size(),
        res_base2k,
        res_k,
        res_offset,
        a_size: a.size(),
        a_base2k,
        idft: false,
    };
    let request: Request<'_, B, Rg> = Request::new(module, &rounding);
    let reported: Option<()> = report::<B, Rg, _>(|tap| {
        {
            // The call as its caller gives it, checked as `B` checks it, before the tap is asked.
            check_big_normalize::<B, Rg>(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &a,
                a_base2k,
                a_col,
                witness.as_ref(),
                B::vec_znx_big_normalize_carry_tmp_bytes,
                &scratch,
            );
            request.pending.set(true);
            let (witness, mut arena) = taken(tap, module, &rounding, witness.as_mut().map(RoundingWitness::reborrow));
            if let (Some(witness), Some(arena)) = (&witness, &arena) {
                // The kernel runs on the arena of the tap: check the call as `B` does, then the plain budget of its caller.
                check_big_normalize::<B, Rg>(
                    module,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a,
                    a_base2k,
                    a_col,
                    Some(witness),
                    B::vec_znx_big_normalize_carry_tmp_bytes,
                    arena,
                );
                assert!(
                    scratch.available() >= B::vec_znx_big_normalize_tmp_bytes(module),
                    "vec_znx_big_normalize: insufficient scratch"
                );
            }
            B::vec_znx_big_normalize(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &a,
                a_base2k,
                a_col,
                witness,
                &mut arena.as_mut().map_or_else(|| scratch.borrow(), ScratchArena::borrow),
            );
            request.pending.set(false);
        }
        tap.column(
            module,
            ColumnEvent::Round(rounding),
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            res_col,
        );
    });
    if reported.is_none() {
        B::vec_znx_big_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            &a,
            a_base2k,
            a_col,
            witness,
            &mut scratch,
        );
    }
}

/// The kernel of `B`, with the witness the tap takes of the rounding, or the one of its caller.
#[allow(clippy::too_many_arguments)]
pub(super) fn vec_znx_idft_normalize<B: HalVecZnxDftImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, Capturing<B>, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, B, Rg>, usize)>,
    witness: Option<RoundingWitness<'_, Capturing<B>, Rg>>,
    scratch: &mut ScratchArena<'_, Capturing<B>>,
) {
    let module: &Module<B> = module.reinterpret::<B>();
    let mut a: VecZnxDftBackendMut<'_, B, Rg> = retag::dft_mut(a);
    let mut scratch: ScratchArena<'_, B> = scratch.borrow().into_backend::<B>();
    let mut witness: Option<RoundingWitness<'_, B, Rg>> = witness.map(retag::witness);
    let rounding = RoundingShape {
        n: a.n(),
        res_size: res.size(),
        res_base2k,
        res_k,
        res_offset,
        a_size: a.size(),
        a_base2k,
        idft: true,
    };
    let request: Request<'_, B, Rg> = Request::new(module, &rounding);
    let reported: Option<()> = report::<B, Rg, _>(|tap| {
        {
            // The operands, as `B` checks them first, before the tap is asked.
            check_idft_normalize::<B, Rg>(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &a,
                a_col,
                a_base2k,
                addend,
                witness.as_ref(),
                B::vec_znx_idft_normalize_tmp_bytes,
                B::vec_znx_idft_normalize_carry_tmp_bytes,
                &scratch,
            );
            request.pending.set(true);
            let (witness, mut arena) = taken(tap, module, &rounding, witness.as_mut().map(RoundingWitness::reborrow));
            if let (Some(witness), Some(arena)) = (&witness, &arena) {
                // The kernel runs on the arena of the tap: check the call as `B` does, then the plain budget of its caller.
                check_idft_normalize::<B, Rg>(
                    module,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a,
                    a_col,
                    a_base2k,
                    addend,
                    Some(witness),
                    B::vec_znx_idft_normalize_tmp_bytes,
                    B::vec_znx_idft_normalize_carry_tmp_bytes,
                    arena,
                );
                assert!(
                    scratch.available() >= B::vec_znx_idft_normalize_tmp_bytes(module, res.size(), a.size()),
                    "vec_znx_idft_normalize: insufficient scratch"
                );
            }
            B::vec_znx_idft_normalize(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &mut a,
                a_col,
                a_base2k,
                addend,
                witness,
                &mut arena.as_mut().map_or_else(|| scratch.borrow(), ScratchArena::borrow),
            );
            request.pending.set(false);
        }
        tap.column(
            module,
            ColumnEvent::Round(rounding),
            &vec_znx_backend_ref_from_mut::<B, Rg>(res),
            res_col,
        );
    });
    if reported.is_none() {
        B::vec_znx_idft_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            &mut a,
            a_col,
            a_base2k,
            addend,
            witness,
            &mut scratch,
        );
    }
}

/// Reports both endpoints while their views are live.
fn mapped<B: Backend + 'static, Src: Ring, Dst: Ring>(
    module: &Module<B>,
    res: &VecZnxBackendMut<'_, B, Dst>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Src>,
    a_col: usize,
    map: ColumnMap,
) {
    report::<B, Src, _>(|tap| tap.column(module, ColumnEvent::MapInput(map), a, a_col));
    report::<B, Dst, _>(|tap| {
        tap.column(
            module,
            ColumnEvent::MapOutput(map),
            &vec_znx_backend_ref_from_mut::<B, Dst>(res),
            res_col,
        )
    });
}

pub(super) fn vec_znx_switch_ring<B: HalVecZnxImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<Capturing<B>>,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Rg>,
    a_col: usize,
) {
    let module = module.reinterpret::<B>();
    B::vec_znx_switch_ring(module, res, res_col, a, a_col);
    let map = if a.n() == res.n() {
        ColumnMap::Identity
    } else {
        ColumnMap::SwitchDegree
    };
    mapped::<B, Rg, Rg>(module, res, res_col, a, a_col, map);
}

macro_rules! ci_map {
    ($name:ident, $map:ident, $src:ident, $dst:ident) => {
        pub(super) fn $name<B: HalVecZnxCIImpl + 'static>(
            module: &Module<Capturing<B>>,
            res: &mut VecZnxBackendMut<'_, B, $dst>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, B, $src>,
            a_col: usize,
        ) {
            let module = module.reinterpret::<B>();
            B::$name(module, res, res_col, a, a_col);
            mapped::<B, $src, $dst>(module, res, res_col, a, a_col, ColumnMap::$map);
        }
    };
}
ci_map!(vec_znx_ci_embed, EmbedCI, ConjugateInvariant, Standard);
ci_map!(vec_znx_ci_trace, RelativeTrace, Standard, ConjugateInvariant);

pub(super) fn scalar_znx_ci_embed<B: HalScalarZnxCIImpl + 'static>(
    module: &Module<Capturing<B>>,
    res: &mut ScalarZnxBackendMut<'_, B>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, B, ConjugateInvariant>,
    a_col: usize,
) {
    let module = module.reinterpret::<B>();
    B::scalar_znx_ci_embed(module, res, res_col, a, a_col);
    mapped::<B, ConjugateInvariant, Standard>(
        module,
        &scalar_znx_as_vec_znx_backend_mut_from_mut::<B, _>(res),
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<B, _>(a),
        a_col,
        ColumnMap::EmbedCI,
    );
}
