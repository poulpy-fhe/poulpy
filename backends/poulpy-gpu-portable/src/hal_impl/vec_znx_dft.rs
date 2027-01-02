use std::ops::Range;

use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_hal::{
    api::ScratchArenaTakeVecZnxBig,
    layouts::{
        MaxBase2k, Module, PrimeSet, Ring, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxDftBackendMut, VecZnxDftBackendRef, assert_dense, check_degree,
        vec_znx_big_backend_ref_from_mut,
    },
    oep::{
        HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, addend_of, check_addend_columns, check_columns, check_columns_ordered,
        check_idft_normalize, check_idft_normalize_pairs, check_idft_normalize_witnesses,
        vec_znx_dft_apply_columns_ordered_derived, vec_znx_idft_normalize_columns_derived, vec_znx_idft_normalize_pairs_derived,
    },
};

use super::operand::{
    TakenColumns, all_dft_blocks, big_column_mut, big_column_range, column_mut, column_range, column_ref, columns_mut,
    dft_column_mut, dft_column_range, dft_column_ref, empty_dft_like,
};
#[cfg(feature = "enable-core")]
use crate::znx::{Grid, normalize_residues_grid};
use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{
        AutomorphismPlan, DftColumn, DftTerm, Substitution, automorphism, combine, forward, inverse, inverse_tail,
        subtract_columns, subtract_pairs, to_big, to_big_clearing,
    },
    runtime::GpuRuntime,
    znx::{
        Addend, Column, Columns, KERNEL_RADIX, TENSOR_COLUMNS, Term, lincomb, normalize, normalize_residues,
        normalize_residues_columns, normalize_tensor,
    },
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

/// `res = dft(a)` on the limbs of `a` that `step` and `offset` select, zero past them.
fn forward_selected<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    step: usize,
    offset: usize,
    res: &DftColumn,
    a: Option<Columns>,
) {
    let limbs = a.as_ref().map_or(0, |a| selected_limbs(res.size, a.first.size, step, offset));
    if let Some(a) = a.filter(|_| limbs != 0) {
        let narrow = |words: usize| u32::try_from(words).expect("source beyond the 32-bit word range");
        let selected = Columns {
            first: Column {
                base: narrow(a.first.base as usize + offset * a.first.stride as usize),
                stride: narrow(step * a.first.stride as usize),
                size: limbs,
                ..a.first
            },
            ..a
        };
        forward::<RT>(handle(module).tables::<R>(), res, &selected, limbs);
    }
    zero_from::<RT>(res, limbs);
}

/// Zeroes the limbs of `res` from `first` on.
fn zero_from<RT: GpuRuntime>(res: &DftColumn, first: usize) {
    let tail = res.limbs(first, 1, res.size - first);
    combine::<RT>(&tail, tail.size, DftTerm::zero(&tail), DftTerm::zero(&tail));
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
/// the normalization alone, with what `witness` takes of its rounding, a carry
/// above the kernel radices on `scratch`.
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
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) {
    check_idft_normalize::<NTT4x30Gpu<RT>, R>(
        module,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_col,
        a_base2k,
        addend,
        witness.as_ref(),
        <NTT4x30Gpu<RT> as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_tmp_bytes,
        <NTT4x30Gpu<RT> as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_carry_tmp_bytes,
        scratch,
    );
    let a = dft_column_mut(a, a_col).expect("vec_znx_idft_normalize: a holds no storage");
    let addend = addend.and_then(|(addend, col)| column_ref(addend, col));
    match witness {
        None => {
            let Some(res) = column_mut(res, res_col) else { return };
            normalize_inverse::<RT, R>(module, &res, res_base2k, res_k, res_offset, &a, addend.as_ref(), a_base2k);
        }
        Some(witness) => idft_normalize_witnessed::<RT, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            &a,
            addend.as_ref(),
            a_base2k,
            witness,
            true,
            scratch,
        ),
    }
}

/// [`idft_normalize_after_tail`] of the columns `cols`, each into the column of `res` of its rank with its witness, if any:
/// in one launch at the kernel radices, where the witnesses are evenly spaced.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn idft_normalize_columns_after_tail<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cols: Range<usize>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, Range<usize>)>,
    witnesses: &mut [RoundingWitness<'_, NTT4x30Gpu<RT>, R>],
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) {
    let count = cols.len();
    check_columns(count, &[(cols.start, 1, res.cols()), (cols.start, 1, a.cols())]);
    check_addend_columns::<NTT4x30Gpu<RT>, R>(count, &addend);
    check_idft_normalize_witnesses::<NTT4x30Gpu<RT>, R>(
        module, count, res, res_base2k, res_k, res_offset, cols.start, a, cols.start, a_base2k, &addend, witnesses, scratch,
    );
    let taken = TakenColumns::of_columns(witnesses);
    let fits = res.size() != 0 && res_base2k <= KERNEL_RADIX && a_base2k <= KERNEL_RADIX;
    if !fits || witnesses.is_empty() != taken.is_none() {
        for (rank, col) in cols.enumerate() {
            idft_normalize_after_tail(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                col,
                a,
                col,
                a_base2k,
                addend_of::<NTT4x30Gpu<RT>, R>(&addend, rank),
                witnesses.get_mut(rank).map(RoundingWitness::reborrow),
                scratch,
            );
        }
        return;
    }
    let Some(res) = column_range(res, cols.start, count) else {
        return;
    };
    let a = dft_column_range(a, cols.start, count).expect("the inverse transform holds storage");
    let addend = addend.and_then(|(addend, range)| column_range(addend, range.start, range.len()));
    normalize_residues_columns::<RT>(
        handle(module).tables::<R>(),
        &res,
        res_base2k,
        res_k,
        res_offset,
        &a,
        4 * a.n as u32,
        addend.map(Addend::Every).as_ref(),
        a_base2k,
        None,
        taken.as_ref().map(TakenColumns::taken),
    );
}

/// The same column of several vectors `step` words apart, as the limbs of one: `None` for one vector or fewer, for
/// vectors of different shapes, and for vectors that do not follow each other limb after limb.
#[cfg(feature = "enable-core")]
fn chained<RT: GpuRuntime, R: Ring>(vectors: &[VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>], col: usize) -> Option<DftColumn> {
    let columns: Vec<DftColumn> = vectors
        .iter()
        .map(|vector| dft_column_mut(vector, col))
        .collect::<Option<_>>()?;
    let first = columns.first().filter(|_| columns.len() > 1)?;
    let gap = first.size as u64 * first.stride as u64;
    let chained = columns.iter().enumerate().all(|(i, column)| {
        column.binding.id == first.binding.id
            && column.base as u64 == first.base as u64 + i as u64 * gap
            && column.stride == first.stride
            && column.size == first.size
            && column.n == first.n
    });
    chained.then(|| DftColumn {
        binding: first.binding.clone(),
        size: columns.len() * first.size,
        ..*first
    })
}

/// Column `c` of every `res[i]` = the transform of the normalization of `idft(a[i][c + 1])` at radix `base2k`, its own,
/// on the limbs of `res[i]`, in the launches of one source whatever their number. Returns false, nothing launched, for
/// operands that do not follow each other in one allocation, narrower sources and a radix past [`KERNEL_RADIX`]. Takes
/// from `scratch` the normalized limbs of every source.
#[cfg(feature = "enable-core")]
pub(crate) fn idft_normalize_dft_chained<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    a: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    base2k: usize,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool {
    let Some((first, source)) = chained(res, 0).zip(chained(a, 1)) else {
        return false;
    };
    let (count, n, cols, digits, limbs) = (res.len(), res[0].n(), res[0].cols(), res[0].size(), a[0].size());
    if digits > limbs || a[0].cols() != cols + 1 || !(1..=KERNEL_RADIX).contains(&base2k) {
        return false;
    }
    check_degree::<NTT4x30Gpu<RT>>(module.n(), n);
    let tables = handle(module).tables::<R>();
    let (normalized, _) =
        poulpy_hal::api::ScratchArenaTakeVecZnx::take_vec_znx_scratch::<R>(scratch.borrow(), n, cols, count * digits);
    let normalized = columns_mut(&normalized).expect("the normalized limbs hold storage");
    let (res, a) = (DftColumn { cols, ..first }, DftColumn { cols, ..source });
    inverse::<RT>(tables, &a, &a, a.size);
    // The columns of a source, then the sources.
    let digits_of_each = Grid {
        first: Column {
            binding: normalized.first.binding.clone(),
            size: digits,
            ..normalized.first
        },
        counts: [cols, count, 1],
        steps: [normalized.step, digits as u32 * normalized.first.stride, 0],
    };
    normalize_residues_grid::<RT>(
        tables,
        &digits_of_each,
        base2k,
        digits * base2k,
        0,
        &DftColumn {
            binding: a.binding.clone(),
            size: limbs,
            ..a
        },
        [4 * n as u32, limbs as u32 * a.stride],
        None,
        base2k,
    );
    forward::<RT>(tables, &res, &normalized, res.size);
    true
}

/// The inverse transform of every column of `a`, in place, in the launches of one column.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn idft_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
) {
    check_degree::<NTT4x30Gpu<RT>>(module.n(), a.n());
    let Some(column0) = dft_column_mut(a, 0) else { return };
    let blocks = all_dft_blocks(&column0, column0.size);
    inverse::<RT>(handle(module).tables::<R>(), &blocks, &blocks, blocks.size);
}

/// `vec_znx_idft_normalize` of every column of a nonempty vector whose inverse transform has run, at radices up to
/// [`KERNEL_RADIX`]: one launch normalizes the columns into the first ones of `res`, each with what `addend` joins to it,
/// and over the standard ring writes their images under `automorphism`.
#[cfg_attr(not(feature = "enable-core"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn idft_normalize_columns_after_inverse<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a_base2k: usize,
    addend: Option<Addend>,
    automorphism: Option<i64>,
) {
    let cols = a.cols();
    let a = dft_column_mut(a, 0).expect("the inverse transform holds storage");
    let Some(res) = columns_mut(res) else { return };
    assert!(
        cols <= res.count && a.stride as usize == cols * 4 * a.n,
        "normalization into fewer columns than its source"
    );
    let res = crate::znx::Columns { count: cols, ..res };
    normalize_residues_columns::<RT>(
        handle(module).tables::<R>(),
        &res,
        res_base2k,
        res_k,
        res_offset,
        &a,
        4 * a.n as u32,
        addend.as_ref(),
        a_base2k,
        automorphism,
        None,
    );
}

/// `vec_znx_idft_normalize` of column `a`, plus `addend`, into column `res_col` of `res`, with what `witness`
/// takes of its rounding: the inverse transform runs first unless `inverse_done`. At the kernel radices the launch
/// that normalizes writes it; above them the inverse lands in the sum, or for a carry in a column of `scratch`.
#[allow(clippy::too_many_arguments)]
fn idft_normalize_witnessed<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &DftColumn,
    addend: Option<&Column>,
    a_base2k: usize,
    witness: RoundingWitness<'_, NTT4x30Gpu<RT>, R>,
    inverse_done: bool,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) {
    let tables = handle(module).tables::<R>();
    if res_base2k <= KERNEL_RADIX && a_base2k <= KERNEL_RADIX {
        // The kernel writes the carry or the sum as it normalizes the residues, without a separate sum buffer.
        let columns = TakenColumns::of(&witness).expect("the witness of a nonempty inverse has limbs");
        let res = column_mut(res, res_col).unwrap_or_else(|| columns.no_destination());
        if !inverse_done {
            inverse::<RT>(tables, a, a, a.size);
        }
        normalize_residues::<RT>(
            tables,
            &res,
            res_base2k,
            res_k,
            res_offset,
            a,
            addend,
            a_base2k,
            Some(columns.taken()),
        );
        return;
    }

    // At radices no kernel serves, the inverse lands in the caller's sum, or for a carry in a column carved
    // from scratch, which the carry query counts, and the normalization writes the carry from its host stage.
    let inverse_into = |big: &VecZnxBigBackendMut<'_, NTT4x30Gpu<RT>, R>, col| {
        let dst = big_column_mut(big, col).expect("vec_znx_idft_normalize: sum holds no storage");
        if !inverse_done {
            inverse::<RT>(tables, a, a, a.size);
        }
        to_big::<RT>(tables, &dst, a);
        if let Some(add) = addend {
            lincomb::<RT>(&dst, dst.size.min(add.size), Term::plus(&dst), Term::plus(add));
        }
    };
    match witness {
        RoundingWitness::Sum(sum, col) => {
            inverse_into(&sum, col);
            NTT4x30Gpu::<RT>::vec_znx_big_normalize(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &vec_znx_big_backend_ref_from_mut(&sum),
                a_base2k,
                col,
                None,
                scratch,
            );
        }
        RoundingWitness::Carry(carry) => {
            let (big, mut rest) = scratch.borrow().take_vec_znx_big_scratch::<R>(a.n, 1, a.size);
            inverse_into(&big, 0);
            NTT4x30Gpu::<RT>::vec_znx_big_normalize(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &vec_znx_big_backend_ref_from_mut(&big),
                a_base2k,
                0,
                Some(RoundingWitness::Carry(carry)),
                &mut rest,
            );
        }
    }
}

/// Normalizes the inverse transform held in `a`, plus `addend`, into `res`:
/// in one kernel up to [`KERNEL_RADIX`], through the host stage of
/// `normalize` above it.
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
) {
    let handle = handle(module);
    let tables = handle.tables::<R>();
    if res_base2k <= KERNEL_RADIX && a_base2k <= KERNEL_RADIX {
        normalize_residues::<RT>(tables, res, res_base2k, res_k, res_offset, a, addend, a_base2k, None);
        return;
    }
    // The radices the kernel does not handle: the reconstructed `i128`
    // values take the host stage of `normalize`.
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
        normalize::<RT>(res, res_base2k, res_k, res_offset, &big, a_base2k);
        // A host stage, at radices no kernel serves: a zeroing launch of its own.
        temp.wipe();
    });
}

/// `res = idft(a)` in every column, zero past the limbs of `a`, which is left unchanged: the
/// transform lands in the module's temporary.
fn inverse_into_big<RT: GpuRuntime, R: Ring>(module: &Module<NTT4x30Gpu<RT>>, res: &Columns, a: &DftColumn) {
    let handle = handle(module);
    let block = 4 * a.n;
    handle.with_temp(a.cols * a.size * block * size_of::<u32>(), |temp| {
        let tmp = DftColumn {
            binding: temp.view().binding().expect("temporary holds storage"),
            base: 0,
            stride: (a.cols * block) as u32,
            n: a.n,
            size: a.size,
            cols: a.cols,
        };
        inverse::<RT>(handle.tables::<R>(), &tmp, a, a.size);
        to_big_clearing::<RT>(handle.tables::<R>(), res, &tmp);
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
        Self::vec_znx_dft_apply_columns(module, 1, step, offset, res, res_col, a, a_col)
    }

    fn vec_znx_dft_apply_columns(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert_dense(a, "vec_znx_dft_apply");
        assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_apply: a.n() != res.n()");
        // Every operand is looked up, and checked, before an empty one returns.
        let a = column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        forward_selected::<RT, R>(module, step, offset, &res, a);
    }

    fn vec_znx_dft_apply_columns_ordered(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_col: usize,
        order: &[usize],
    ) {
        check_columns_ordered((res_col, res.cols()), (a_col, a.cols()), order);
        // The launch steps from a column of the source to the next, forwards or backwards.
        let step_to = |next: usize, from: usize| (next as u32).wrapping_sub(from as u32);
        let gap = order.get(1).map_or(0, |&next| step_to(next, order[0]));
        if order.windows(2).any(|pair| step_to(pair[1], pair[0]) != gap) {
            return vec_znx_dft_apply_columns_ordered_derived::<Self, R>(module, step, offset, res, res_col, a, a_col, order);
        }
        let Some(&first) = order.first() else { return };
        assert_dense(a, "vec_znx_dft_apply");
        assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_apply: a.n() != res.n()");
        let read = order.iter().max().map_or(0, |&last| last + 1);
        let a = column_range(a, a_col, read).map(|a| Columns {
            first: Column {
                base: a.first.base + first as u32 * a.step,
                ..a.first
            },
            count: order.len(),
            step: gap.wrapping_mul(a.step),
        });
        let Some(res) = dft_column_range(res, res_col, order.len()) else {
            return;
        };
        forward_selected::<RT, R>(module, step, offset, &res, a);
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
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_idft_apply_columns(module, 1, res, res_col, a, a_col, scratch)
    }

    fn vec_znx_idft_apply_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert_dense(res, "vec_znx_idft_apply");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_idft_apply: a.n() != res.n()");
        // Looked up first: an empty result returns before it would be, and its column must be refused anyway.
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = big_column_range(res, res_col, cols) else {
            return;
        };
        let limbs = res.first.size.min(a.size());
        let Some(a) = a_columns.filter(|_| limbs != 0) else {
            lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res));
            return;
        };
        inverse_into_big::<RT, R>(module, &res, &a.limbs(0, 1, limbs));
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
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_idft_normalize::<Self, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_col,
            a_base2k,
            addend,
            witness.as_ref(),
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_tmp_bytes,
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_carry_tmp_bytes,
            scratch,
        );
        // The addend is truncated to the input length, so an empty inverse
        // has neither a sum to store nor a contribution from the addend.
        if a.size() == 0 {
            Self::vec_znx_zero(module, res, res_col);
            if let Some(RoundingWitness::Carry(mut carry)) = witness {
                Self::vec_znx_zero(module, &mut carry.quotient.0, carry.quotient.1);
                if let Some((mut remainder, col)) = carry.remainder {
                    Self::vec_znx_zero(module, &mut remainder, col);
                }
            }
            return;
        }
        let a = dft_column_mut(a, a_col).expect("vec_znx_idft_normalize: a holds no storage");
        let tables = handle(module).tables::<R>();
        let addend = addend.and_then(|(addend, col)| column_ref(addend, col));
        let Some(witness) = witness else {
            let Some(res) = column_mut(res, res_col) else { return };
            inverse::<RT>(tables, &a, &a, a.size);
            normalize_inverse::<RT, R>(module, &res, res_base2k, res_k, res_offset, &a, addend.as_ref(), a_base2k);
            return;
        };
        idft_normalize_witnessed::<RT, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            &a,
            addend.as_ref(),
            a_base2k,
            witness,
            false,
            scratch,
        );
    }

    fn vec_znx_idft_normalize_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, R>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, R>, Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, Self, R>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        // The radices no kernel serves take a host stage per column.
        if cols <= 1 || a.size() == 0 || res.size() == 0 || res_base2k > KERNEL_RADIX || a_base2k > KERNEL_RADIX {
            return vec_znx_idft_normalize_columns_derived::<Self, R>(
                module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch,
            );
        }
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        check_addend_columns::<Self, R>(cols, &addend);
        check_idft_normalize_witnesses::<Self, R>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, &addend, witnesses, scratch,
        );
        // Witnesses that are not evenly spaced take a launch each.
        let taken = TakenColumns::of_columns(witnesses);
        if witnesses.is_empty() != taken.is_none() {
            return vec_znx_idft_normalize_columns_derived::<Self, R>(
                module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch,
            );
        }
        let addend = addend.filter(|(_, range)| !range.is_empty());
        check_idft_normalize::<Self, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_col,
            a_base2k,
            addend.as_ref().map(|(addend, range)| (*addend, range.start)),
            None,
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_tmp_bytes,
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_carry_tmp_bytes,
            scratch,
        );
        let a = dft_column_range(a, a_col, cols).expect("vec_znx_idft_normalize: a holds no storage");
        let res = column_range(res, res_col, cols).expect("the result has limbs");
        let addend = addend.and_then(|(addend, range)| column_range(addend, range.start, range.len()));
        let tables = handle(module).tables::<R>();
        inverse::<RT>(tables, &a, &a, a.size);
        normalize_residues_columns::<RT>(
            tables,
            &res,
            res_base2k,
            res_k,
            res_offset,
            &a,
            4 * a.n as u32,
            addend.map(Addend::Every).as_ref(),
            a_base2k,
            None,
            taken.as_ref().map(TakenColumns::taken),
        );
    }

    // The transforms take the launches of one column where `cross` follows `diag` in its buffer.
    fn vec_znx_idft_normalize_pairs(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        diag: &mut VecZnxDftBackendMut<'_, Self, R>,
        diag_col: usize,
        cross: &mut VecZnxDftBackendMut<'_, Self, R>,
        cross_col: usize,
        a_base2k: usize,
        witnesses: &mut [RoundingWitness<'_, Self, R>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_idft_normalize_pairs::<Self, R>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses,
            scratch,
        );
        let count = cols * (cols + 1) / 2;
        let taken = TakenColumns::of_columns(witnesses);
        // One launch reads one buffer, at the radices of the kernel, and fills limbs.
        let served = (2..=TENSOR_COLUMNS).contains(&count)
            && res_base2k <= KERNEL_RADIX
            && a_base2k <= KERNEL_RADIX
            && witnesses.is_empty() == taken.is_none();
        let operands = || {
            let columns = column_range(res, res_col, count)?;
            let first = dft_column_range(diag, diag_col, cols)?;
            let other = dft_column_range(cross, cross_col, count - cols)?;
            (first.binding.id == other.binding.id).then_some((columns, first, other))
        };
        let Some((columns, first, other)) = served.then(operands).flatten() else {
            return vec_znx_idft_normalize_pairs_derived::<Self, R>(
                module, cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses,
                scratch,
            );
        };
        let tables = handle(module).tables::<R>();
        let whole = cols == diag.cols() && count - cols == cross.cols();
        let (blocks, others) = (all_dft_blocks(&first, first.size), all_dft_blocks(&other, other.size));
        if whole && others.base as usize == blocks.base as usize + blocks.size * blocks.stride as usize {
            let all = DftColumn {
                binding: blocks.binding.clone(),
                size: blocks.size + others.size,
                ..blocks
            };
            inverse::<RT>(tables, &all, &all, all.size);
        } else {
            for columns in [&first, &other] {
                inverse::<RT>(tables, columns, columns, columns.size);
            }
        }
        normalize_tensor::<RT>(
            tables,
            &columns,
            res_base2k,
            res_k,
            res_offset,
            &first,
            &other,
            a_base2k,
            taken.as_ref().map(TakenColumns::taken),
        );
    }

    fn vec_znx_dft_sum_columns_sub_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 0, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = a_columns else { return };
        subtract_columns::<RT>(&res, &a);
    }

    fn vec_znx_dft_sub_pairs_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        let pairs = cols * cols.saturating_sub(1) / 2;
        check_columns(pairs, &[(res_col, 1, res.cols())]);
        check_columns(cols, &[(a_col, 1, a.cols())]);
        if pairs == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, pairs) else {
            return;
        };
        let Some(a) = a_columns else { return };
        subtract_pairs::<RT>(&res, &a);
    }

    fn vec_znx_dft_add(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_degree::<Self>(module.n(), res.n());
        assert!(
            a.n() == res.n() && b.n() == res.n(),
            "DFT-domain operands of different degrees"
        );
        let a_column = dft_column_ref(a, a_col);
        let b_column = dft_column_ref(b, b_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_dft_like(&res));
        let b = b_column.unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::plus(&b));
    }

    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_dft_add_columns_assign(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_dft_add_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        combine::<RT>(&res, res.size.min(a.size), DftTerm::plus(&res), DftTerm::plus(&a));
    }

    fn vec_znx_dft_sub(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, R>,
        b_col: usize,
    ) {
        check_degree::<Self>(module.n(), res.n());
        assert!(
            a.n() == res.n() && b.n() == res.n(),
            "DFT-domain operands of different degrees"
        );
        let a_column = dft_column_ref(a, a_col);
        let b_column = dft_column_ref(b, b_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_dft_like(&res));
        let b = b_column.unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::minus(&b));
    }

    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_dft_sub_columns_assign(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sub_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        combine::<RT>(&res, res.size.min(a.size), DftTerm::plus(&res), DftTerm::minus(&a));
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_dft_sub_negate_columns_assign(module, 1, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sub_negate_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.unwrap_or_else(|| empty_dft_like(&res));
        combine::<RT>(&res, res.size, DftTerm::plus(&a), DftTerm::minus(&res));
    }

    fn vec_znx_dft_copy(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        Self::vec_znx_dft_copy_columns(module, 1, step, offset, res, res_col, a, a_col)
    }

    fn vec_znx_dft_copy_columns(
        _module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        assert!(res.n() == a.n(), "vec_znx_dft_copy: res.n() != a.n()");
        assert!(step >= 1, "vec_znx_dft_copy: step must be >= 1");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.unwrap_or_else(|| empty_dft_like(&res));
        let selected = a.limbs(offset, step, selected_limbs(res.size, a.size, step, offset));
        combine::<RT>(&res, res.size, DftTerm::plus(&selected), DftTerm::zero(&selected));
    }

    fn vec_znx_dft_zero(module: &Module<Self>, res: &mut VecZnxDftBackendMut<'_, Self, R>, res_col: usize) {
        Self::vec_znx_dft_zero_columns(module, 1, res, res_col)
    }

    fn vec_znx_dft_zero_columns(_module: &Module<Self>, cols: usize, res: &mut VecZnxDftBackendMut<'_, Self, R>, res_col: usize) {
        check_columns(cols, &[(res_col, 1, res.cols())]);
        if cols == 0 {
            return;
        }
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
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
        Self::vec_znx_dft_automorphism_columns_with_plan(module, 1, plan, res, res_col, a, a_col)
    }

    fn vec_znx_dft_automorphism_columns_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_automorphism: a.n() != res.n()");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let a = a_columns.unwrap_or_else(|| empty_dft_like(&res));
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
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Self::vec_znx_dft_automorphism_columns_add_with_plan(module, 1, plan, res, res_col, a, a_col, scratch)
    }

    fn vec_znx_dft_automorphism_columns_add_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
        if cols == 0 {
            return;
        }
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_automorphism_add: a.n() != res.n()");
        // Every operand is looked up, and checked, before an empty one returns.
        let a_columns = dft_column_range(a, a_col, cols);
        let Some(res) = dft_column_range(res, res_col, cols) else {
            return;
        };
        let Some(a) = a_columns else { return };
        automorphism::<RT>(plan.substitution(), &res, &a, true);
    }
}
