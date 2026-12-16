use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_hal::{
    layouts::{
        MaxBase2k, Module, PrimeSet, Ring, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxDftBackendMut, VecZnxDftBackendRef, assert_dense, assert_rounding_witness, check_degree,
    },
    oep::HalVecZnxDftImpl,
};

use super::operand::{
    TakenColumns, all_dft_blocks, big_column_mut, column_mut, column_ref, dft_column_mut, dft_column_ref, empty_dft_like,
};
use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{
        AutomorphismPlan, DftColumn, DftTerm, Substitution, automorphism, combine, forward, inverse, inverse_tail, to_big,
        to_big_clearing,
    },
    runtime::GpuRuntime,
    znx::{Column, KERNEL_RADIX, Taken, Term, lincomb, normalize, normalize_residues, normalize_taking},
};

impl<RT: GpuRuntime> MaxBase2k for NTT4x30Gpu<RT> {
    fn max_base2k<R: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        poulpy_hal::layouts::max_base2k_ntt::<Self, R>(<Primes30 as PrimeSet>::LOG_Q_PRODUCT, n, products, failure_bits, squaring)
    }

    fn max_base2k_squares<R: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
        poulpy_hal::layouts::max_base2k_ntt_squares::<Self, R>(
            <Primes30 as PrimeSet>::LOG_Q_PRODUCT,
            n,
            products,
            squares,
            failure_bits,
        )
    }
}

/// How many of the first `res_size` selected limbs `offset, offset + step, ..` exist in a vector of `a_size` limbs.
fn selected_limbs(res_size: usize, a_size: usize, step: usize, offset: usize) -> usize {
    if offset >= a_size {
        0
    } else {
        res_size.min((a_size - offset).div_ceil(step))
    }
}

/// Zeroes the limbs of `res` from `first` on.
fn zero_from<RT: GpuRuntime>(res: &DftColumn, first: usize) {
    let tail = res.limbs(first, 1, res.size - first);
    combine::<RT>(&tail, tail.size, DftTerm::zero(&tail), DftTerm::zero(&tail));
}

/// `vec_znx_idft_normalize`, with what `witness` takes of its rounding written by the launch that normalizes:
/// the inverse transform of column `a_col` of `a` in place, unless `inverse_done`, then the normalization.
#[allow(clippy::too_many_arguments)]
fn idft_normalize_with<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, usize)>,
    witness: Option<RoundingWitness<'_, NTT4x30Gpu<RT>, R>>,
    inverse_done: bool,
) {
    check_degree::<NTT4x30Gpu<RT>>(module.n(), a.n());
    assert!(res.n() == a.n(), "vec_znx_idft_normalize: res.n() != a.n()");
    let columns = match &witness {
        Some(witness) => {
            assert_rounding_witness(witness, a.n(), a.size());
            assert!(res_col < res.cols(), "vec_znx_idft_normalize: res_col out of range");
            let Some(columns) = TakenColumns::of(witness) else { return };
            Some(columns)
        }
        None => None,
    };
    // What a witness takes is written whatever the limbs of the destination.
    let res = match (column_mut(res, res_col), &columns) {
        (Some(res), _) => res,
        (None, Some(columns)) => columns.no_destination(),
        (None, None) => return,
    };
    let a = dft_column_mut(a, a_col).expect("vec_znx_idft_normalize: a holds no storage");
    let addend = addend.and_then(|(addend, col)| {
        assert!(addend.n() == a.n, "vec_znx_idft_normalize: addend.n() != a.n()");
        column_ref(addend, col)
    });
    if !inverse_done {
        inverse::<RT>(handle(module).tables::<R>(), &a, &a, a.size);
    }
    normalize_inverse::<RT, R>(
        module,
        &res,
        res_base2k,
        res_k,
        res_offset,
        &a,
        addend.as_ref(),
        a_base2k,
        columns.as_ref().map(TakenColumns::taken),
    );
}

/// The launches after the first of the inverse transform of every column of
/// `a`, in place, whose first launch has already run
/// (`gglwe_product(s)_digits_strided_inverse`): one launch for all the
/// columns, which are adjacent blocks of four planes, each transformed alone.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
pub(crate) fn idft_tail<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
) {
    check_degree::<NTT4x30Gpu<RT>>(module.n(), a.n());
    let Some(column0) = dft_column_mut(a, 0) else { return };
    let blocks = all_dft_blocks(&column0, column0.size);
    inverse_tail::<RT>(handle(module).tables::<R>(), &blocks, blocks.size);
}

/// `vec_znx_idft_normalize` of a column whose inverse transform has run, its
/// first launch in the product that wrote it and the others in [`idft_tail`]:
/// the normalization alone, which writes what `witness` takes of its rounding
/// in the same launch.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn idft_normalize_after_tail<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, usize)>,
    witness: Option<RoundingWitness<'_, NTT4x30Gpu<RT>, R>>,
) {
    idft_normalize_with(
        module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, true,
    );
}

/// Normalizes the inverse transform held in `a`, plus `addend`, into `res`:
/// in one kernel up to [`KERNEL_RADIX`], through the host stage of
/// `normalize` above it. With `taken`, the same kernel writes what it names,
/// the carry of the rounding or the sum that is rounded. At the radices of
/// the host stage the carry comes from that stage, and the sum is
/// reconstructed on its column, which the stage then reads.
#[allow(clippy::too_many_arguments)]
fn normalize_inverse<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &Column,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    a: &DftColumn,
    addend: Option<&Column>,
    a_base2k: usize,
    taken: Option<Taken<'_>>,
) {
    let handle = handle(module);
    let tables = handle.tables::<R>();
    if res_base2k <= KERNEL_RADIX && a_base2k <= KERNEL_RADIX {
        normalize_residues::<RT>(tables, res, res_base2k, res_k, res_offset, a, addend, a_base2k, taken);
        return;
    }
    // The radices the kernel does not handle: the reconstructed `i128`
    // values take the host stage of `normalize`.
    if let Some(Taken::Sum(sum)) = taken {
        to_big::<RT>(tables, sum, a);
        if let Some(addend) = addend {
            lincomb::<RT>(sum, sum.size.min(addend.size), Term::plus(sum), Term::plus(addend));
        }
        normalize::<RT>(res, res_base2k, res_k, res_offset, sum, a_base2k);
        return;
    }
    handle.with_temp(a.size * a.n * size_of::<i128>(), |temp| {
        let big = Column {
            binding: temp.view().binding().expect("temporary holds storage"),
            base: 0,
            stride: 2 * a.n as u32,
            words: 2,
            n: a.n,
            size: a.size,
        };
        to_big::<RT>(tables, &big, a);
        if let Some(addend) = addend {
            lincomb::<RT>(&big, big.size.min(addend.size), Term::plus(&big), Term::plus(addend));
        }
        match taken {
            Some(taken) => normalize_taking::<RT>(res, res_base2k, res_k, res_offset, taken, &big, a_base2k),
            None => normalize::<RT>(res, res_base2k, res_k, res_offset, &big, a_base2k),
        }
        // A host stage, at radices no kernel serves: a zeroing launch of its own.
        temp.wipe();
    });
}

unsafe impl<RT: GpuRuntime, R: Ring> HalVecZnxDftImpl<R> for NTT4x30Gpu<RT> {
    fn vec_znx_dft_apply(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        assert_dense(a, "vec_znx_dft_apply");
        assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_apply: a.n() != res.n()");
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = column_ref(a, a_col);
        let limbs = a.as_ref().map_or(0, |a| selected_limbs(res.size, a.size, step, offset));
        if let Some(a) = a.filter(|_| limbs != 0) {
            let narrow = |words: usize| u32::try_from(words).expect("source beyond the 32-bit word range");
            let selected = Column {
                base: narrow(a.base as usize + offset * a.stride as usize),
                stride: narrow(step * a.stride as usize),
                size: limbs,
                ..a
            };
            forward::<RT>(handle(module).tables::<R>(), &res, &selected, limbs);
        }
        zero_from::<RT>(&res, limbs);
    }

    fn vec_znx_idft_apply_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn vec_znx_idft_apply(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_dense(res, "vec_znx_idft_apply");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_idft_apply: a.n() != res.n()");
        let Some(res) = big_column_mut(res, res_col) else { return };
        let limbs = res.size.min(a.size());
        let Some(a) = dft_column_ref(a, a_col).filter(|_| limbs != 0) else {
            lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
            return;
        };
        // `a` is left unchanged: the transform lands in the module's temporary.
        let handle = handle(module);
        let block = 4 * a.n;
        handle.with_temp(limbs * block * size_of::<u32>(), |temp| {
            let tmp = DftColumn {
                binding: temp.view().binding().expect("temporary holds storage"),
                base: 0,
                stride: block as u32,
                n: a.n,
                size: limbs,
            };
            inverse::<RT>(handle.tables::<R>(), &tmp, &a, limbs);
            to_big_clearing::<RT>(handle.tables::<R>(), &res, &tmp);
        });
    }

    fn vec_znx_idft_normalize_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, R>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, R>, usize)>,
        witness: Option<RoundingWitness<'_, Self, R>>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        // The kernel that normalizes the residues writes what a witness takes, its carry or the sum it rounds
        // and holds on no buffer, in the same launch.
        idft_normalize_with(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, false,
        );
    }

    fn vec_znx_dft_add(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = dft_column_ref(a, a_col).unwrap_or_else(|| empty_dft_like(&res));
        let b = dft_column_ref(b, b_col).unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::plus(&b));
    }

    fn vec_znx_dft_add_assign(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = dft_column_ref(a, a_col) else { return };
        combine::<RT>(&res, res.size.min(a.size), DftTerm::plus(&res), DftTerm::plus(&a));
    }

    fn vec_znx_dft_sub(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = dft_column_ref(a, a_col).unwrap_or_else(|| empty_dft_like(&res));
        let b = dft_column_ref(b, b_col).unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::minus(&b));
    }

    fn vec_znx_dft_sub_assign(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = dft_column_ref(a, a_col) else { return };
        combine::<RT>(&res, res.size.min(a.size), DftTerm::plus(&res), DftTerm::minus(&a));
    }

    fn vec_znx_dft_sub_negate_assign(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = dft_column_ref(a, a_col).unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::minus(&res));
    }

    fn vec_znx_dft_copy(
        _module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        assert!(res.n() == a.n(), "vec_znx_dft_copy: res.n() != a.n()");
        assert!(step >= 1, "vec_znx_dft_copy: step must be >= 1");
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = dft_column_ref(a, a_col).unwrap_or_else(|| empty_dft_like(&res));
        let selected = a.limbs(offset, step, selected_limbs(res.size, a.size, step, offset));
        combine::<RT>(&res, res.size, DftTerm::plus(&selected), DftTerm::zero(&selected));
    }

    fn vec_znx_dft_zero(_module: &Module<Self>, res: &mut VecZnxDftBackendMut<'_, Self, R>, res_col: usize) {
        let Some(res) = dft_column_mut(res, res_col) else { return };
        zero_from::<RT>(&res, 0);
    }

    type AutomorphismPlan = AutomorphismPlan<R>;

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan {
        check_degree::<Self>(module.n(), n);
        AutomorphismPlan::new(Substitution::new(n, p, handle(module).tables::<R>().invariant()))
    }

    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_automorphism: a.n() != res.n()");
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = dft_column_ref(a, a_col).unwrap_or_else(|| empty_dft_like(&res));
        automorphism::<RT>(plan.substitution(), &res, &a, false);
    }

    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    fn vec_znx_dft_automorphism_add_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_automorphism_add: a.n() != res.n()");
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = dft_column_ref(a, a_col) else { return };
        automorphism::<RT>(plan.substitution(), &res, &a, true);
    }
}
