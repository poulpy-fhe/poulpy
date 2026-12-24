use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_hal::{
    api::ScratchArenaTakeVecZnxBig,
    layouts::{
        MaxBase2k, Module, PrimeSet, Ring, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxDftBackendMut, VecZnxDftBackendRef, assert_dense, check_degree,
        vec_znx_big_backend_ref_from_mut,
    },
    oep::{
        HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, check_all_columns, check_idft_normalize,
        vec_znx_idft_apply_all_derived, vec_znx_idft_normalize_all_derived,
    },
};

use super::operand::{
    TakenColumns, all_blocks, all_dft_blocks, big_column_mut, column_mut, column_ref, columns_mut, dft_column_mut,
    dft_column_ref, empty_dft_like,
};
use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{
        AutomorphismPlan, DftColumn, DftTerm, Substitution, automorphism, combine, forward, inverse, inverse_tail, to_big,
        to_big_clearing,
    },
    runtime::GpuRuntime,
    znx::{Column, KERNEL_RADIX, Term, lincomb, normalize, normalize_residues, normalize_residues_columns},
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
/// from `scratch` the normalized limbs of a column of every source.
#[cfg(feature = "enable-core")]
pub(crate) fn idft_normalize_dft_chained<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    a: &mut [VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>],
    base2k: usize,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool {
    let columns: Option<Vec<(DftColumn, DftColumn)>> = (0..res.first().map_or(0, |res| res.cols()))
        .map(|col| Some((chained(res, col)?, chained(a, col + 1)?)))
        .collect();
    let Some(columns) = columns.filter(|columns| !columns.is_empty()) else {
        return false;
    };
    let (count, n, digits, limbs) = (res.len(), res[0].n(), res[0].size(), a[0].size());
    if digits > limbs || !(1..=KERNEL_RADIX).contains(&base2k) {
        return false;
    }
    check_degree::<NTT4x30Gpu<RT>>(module.n(), n);
    let tables = handle(module).tables::<R>();
    let (normalized, _) =
        poulpy_hal::api::ScratchArenaTakeVecZnx::take_vec_znx_scratch::<R>(scratch.borrow(), n, 1, count * digits);
    let normalized = column_mut(&normalized, 0).expect("the normalized limbs hold storage");
    for (res, a) in &columns {
        inverse::<RT>(tables, a, a, a.size);
        let limbs_of_each = crate::znx::Columns {
            first: Column {
                binding: normalized.binding.clone(),
                size: digits,
                ..normalized
            },
            count,
            step: digits as u32 * normalized.stride,
        };
        let step = limbs as u32 * a.stride;
        let first = a.limbs(0, 1, limbs);
        normalize_residues_columns::<RT>(
            tables,
            &limbs_of_each,
            base2k,
            digits * base2k,
            0,
            &first,
            step,
            None,
            base2k,
            None,
        );
        forward::<RT>(tables, res, &normalized, res.size);
    }
    true
}

/// `vec_znx_idft_normalize_all` of a nonempty vector whose inverse transform
/// has run, at radices up to [`KERNEL_RADIX`]: one launch normalizes every column, and writes its image under
/// `automorphism` over the standard ring.
#[allow(clippy::too_many_arguments)]
pub(crate) fn idft_normalize_all_after_inverse<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    a: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a_base2k: usize,
    body: Option<(&VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, usize)>,
    automorphism: Option<i64>,
) {
    let a = dft_column_mut(a, 0).expect("vec_znx_idft_normalize_all: a holds no storage");
    let body = body.and_then(|(body, col)| column_ref(body, col));
    let Some(res) = columns_mut(res) else { return };
    assert!(
        a.stride as usize == res.count * 4 * a.n,
        "normalization between different column counts"
    );
    let tables = handle(module).tables::<R>();
    normalize_residues_columns::<RT>(
        tables,
        &res,
        res_base2k,
        res_k,
        res_offset,
        &a,
        4 * a.n as u32,
        body.as_ref(),
        a_base2k,
        automorphism,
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

/// `res = idft(a)`, zero past the limbs of `a`, which is left unchanged: the
/// transform lands in the module's temporary.
fn inverse_into_big<RT: GpuRuntime, R: Ring>(module: &Module<NTT4x30Gpu<RT>>, res: &Column, a: &DftColumn) {
    let handle = handle(module);
    let block = 4 * a.n;
    handle.with_temp(a.size * block * size_of::<u32>(), |temp| {
        let tmp = DftColumn {
            binding: temp.view().binding().expect("temporary holds storage"),
            base: 0,
            stride: block as u32,
            n: a.n,
            size: a.size,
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
        assert_dense(a, "vec_znx_dft_apply");
        assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_dft_apply: a.n() != res.n()");
        // Every operand is looked up, and checked, before an empty one returns.
        let a = column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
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
        // Looked up first: an empty result returns before it would be, and its column must be refused anyway.
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = big_column_mut(res, res_col) else { return };
        let limbs = res.size.min(a.size());
        let Some(a) = a_column.filter(|_| limbs != 0) else {
            lincomb::<RT>(&res, res.size, Term::zero(&res), Term::zero(&res));
            return;
        };
        inverse_into_big::<RT, R>(module, &res, &a.limbs(0, 1, limbs));
    }

    // The columns of dense vectors are the limbs of one column.
    fn vec_znx_idft_apply_all(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let cols = check_all_columns(res, a);
        let limbs = res.size().min(a.size());
        if cols == 0 || limbs == 0 {
            return vec_znx_idft_apply_all_derived(module, res, a, scratch);
        }
        assert_dense(res, "vec_znx_idft_apply_all");
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "vec_znx_idft_apply_all: a.n() != res.n()");
        let a = dft_column_ref(a, 0).expect("a nonempty source has columns");
        let res = big_column_mut(res, 0).expect("a nonempty destination has columns");
        let (a, res) = (all_dft_blocks(&a, limbs), all_blocks(&res, cols, res.size));
        inverse_into_big::<RT, R>(module, &res, &a);
    }

    fn vec_znx_idft_normalize_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    // Radices past the kernel's go through the host stage a column at a time.
    fn vec_znx_idft_normalize_all(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        a: &mut VecZnxDftBackendMut<'_, Self, R>,
        a_base2k: usize,
        body: Option<(&VecZnxBackendRef<'_, Self, R>, usize)>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let cols = check_all_columns(res, a);
        if cols == 0 || a.size() == 0 || res_base2k > KERNEL_RADIX || a_base2k > KERNEL_RADIX {
            return vec_znx_idft_normalize_all_derived(module, res, res_base2k, res_k, res_offset, a, a_base2k, body, scratch);
        }
        check_idft_normalize::<Self, R>(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            0,
            a,
            0,
            a_base2k,
            body,
            None,
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_tmp_bytes,
            <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize_carry_tmp_bytes,
            scratch,
        );
        if res.size() == 0 {
            return;
        }
        let column0 = dft_column_mut(a, 0).expect("a nonempty source has columns");
        let blocks = all_dft_blocks(&column0, column0.size);
        inverse::<RT>(handle(module).tables::<R>(), &blocks, &blocks, blocks.size);
        idft_normalize_all_after_inverse(module, res, res_base2k, res_k, res_offset, a, a_base2k, body, None);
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
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = a_column else { return };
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
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = a_column else { return };
        combine::<RT>(&res, res.size.min(a.size), DftTerm::plus(&res), DftTerm::minus(&a));
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        a_col: usize,
    ) {
        check_degree::<Self>(module.n(), res.n());
        assert!(a.n() == res.n(), "DFT-domain operands of different degrees");
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_dft_like(&res));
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
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_dft_like(&res));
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
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let a = a_column.unwrap_or_else(|| empty_dft_like(&res));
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
        // Every operand is looked up, and checked, before an empty one returns.
        let a_column = dft_column_ref(a, a_col);
        let Some(res) = dft_column_mut(res, res_col) else { return };
        let Some(a) = a_column else { return };
        automorphism::<RT>(plan.substitution(), &res, &a, true);
    }
}
