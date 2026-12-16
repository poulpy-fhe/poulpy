//! BIG normalization over [`ZnxNormalize::znx_normalize_big`], for either big word.

use crate::{
    kernels::znx_normalize::{Limbs, LimbsMut, ZnxNormalize},
    layouts::{
        Backend, BigWord, HostDataMut, HostDataRef, Ring, RoundingCarry, RoundingWitness, VecZnxBackendMut, VecZnxBig,
        VecZnxBigBackendRef, VecZnxShape, ZnxView, ZnxViewMut, assert_rounding_carry,
    },
};

/// The sum a fused inverse transform and normalization hands over: copies column `sum_col` of `sum`, the limbs
/// the kernel normalizes, into column `witness_col` of `witness`, which
/// [`assert_rounding_witness`](poulpy_hal::layouts::assert_rounding_witness) accepted.
pub fn vec_znx_idft_normalize_witness_portable<DW, DS, W, BW, BS, Rg: Ring>(
    witness: &mut VecZnxBig<DW, W, BW, Rg>,
    witness_col: usize,
    sum: &VecZnxBig<DS, W, BS, Rg>,
    sum_col: usize,
) where
    W: BigWord,
    BW: Backend<BigWord = W>,
    BS: Backend<BigWord = W>,
    DW: HostDataMut,
    DS: HostDataRef,
{
    for limb in 0..sum.size() {
        witness.at_mut(witness_col, limb).copy_from_slice(sum.at(sum_col, limb));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_portable<'r, 'a, BE, Rg: Ring>(
    res: &mut VecZnxBackendMut<'r, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'a, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
) where
    BE: ZnxNormalize,
    BE::BufMut<'r>: HostDataMut,
    BE::BufRef<'a>: HostDataRef,
{
    assert!(res_col < res.cols(), "operand column out of range");
    if res.size() > 0 {
        let _ = res.at_ptr(res_col, res.size() - 1);
    }
    let (n, shape) = (res.n(), res.shape());
    let ptr = res.base_mut_ptr();
    // SAFETY: `ptr` and `shape` come from `res`, bounds-checked above, and `&mut res` is exclusive.
    unsafe {
        vec_znx_big_normalize_range_raw_portable::<BE, Rg>(
            ptr, shape, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, 0, n,
        )
    }
}

/// [`crate::kernels::vec_znx::vec_znx_normalize_range_raw_portable`] from a big source.
///
/// # Safety
///
/// As [`crate::kernels::vec_znx::vec_znx_normalize_range_raw_portable`].
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub unsafe fn vec_znx_big_normalize_range_raw_portable<'a, BE, Rg: Ring>(
    res_ptr: *mut i64,
    res_shape: VecZnxShape,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'a, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    coeff_start: usize,
    coeff_len: usize,
) where
    BE: ZnxNormalize,
    BE::BufRef<'a>: HostDataRef,
{
    assert_eq!(res_shape.n(), a.n(), "big normalize: degree mismatch");
    assert!(res_col < res_shape.cols() && a_col < a.cols(), "operand column out of range");
    assert!(
        coeff_start + coeff_len <= res_shape.n(),
        "big normalize: coefficient range out of bounds"
    );
    if a.size() > 0 {
        let _ = a.at_ptr(a_col, a.size() - 1);
    }
    // SAFETY: the caller's contract covers `res`; `a` is a checked view, bounds-checked above.
    unsafe {
        BE::znx_normalize_big(
            LimbsMut::new(res_ptr, res_shape, res_col, coeff_start),
            res_base2k,
            res_k,
            res_offset,
            Limbs::new(a.base_ptr(), a.shape(), a_col, coeff_start),
            a_base2k,
            coeff_len,
        )
    }
}

/// The columns a carrying normalization writes, as raw limbs from coefficient zero: its output, the quotient, and
/// the remainder when one is taken.
#[derive(Clone, Copy)]
pub struct CarryLimbs {
    res: LimbsMut<i64>,
    quotient: LimbsMut<i64>,
    remainder: Option<LimbsMut<i64>>,
}

// SAFETY: addresses of columns their views hold exclusively, apart from one another: whoever writes through
// them from several threads writes disjoint coefficient ranges, as
// [`vec_znx_big_normalize_carry_range_raw_portable`] requires.
unsafe impl Send for CarryLimbs {}
unsafe impl Sync for CarryLimbs {}

impl CarryLimbs {
    /// Column `res_col` of `res` and the columns of `carry`, for a source of degree `n`.
    ///
    /// # Panics
    ///
    /// On a column out of range, a destination of another degree than `n`, and a carry
    /// [`assert_rounding_carry`] refuses.
    pub fn new<BE, Rg: Ring>(
        res: &mut VecZnxBackendMut<'_, BE, Rg>,
        res_col: usize,
        carry: RoundingCarry<'_, BE, Rg>,
        n: usize,
    ) -> Self
    where
        BE: Backend<ZnxWord = i64>,
        for<'x> BE::BufMut<'x>: HostDataMut,
    {
        fn column<BE, Rg: Ring>(v: &mut VecZnxBackendMut<'_, BE, Rg>, col: usize) -> LimbsMut<i64>
        where
            BE: Backend<ZnxWord = i64>,
            for<'x> BE::BufMut<'x>: HostDataMut,
        {
            assert!(col < v.cols(), "operand column out of range");
            if v.size() > 0 {
                let _ = v.at_ptr(col, v.size() - 1);
            }
            let shape = v.shape();
            LimbsMut::new(v.base_mut_ptr(), shape, col, 0)
        }

        assert_eq!(res.n(), n, "big normalize: degree mismatch");
        assert_rounding_carry("vec_znx_big_normalize", &carry, n);
        let RoundingCarry {
            quotient: (mut quotient, quotient_col),
            remainder,
        } = carry;
        Self {
            res: column::<BE, Rg>(res, res_col),
            quotient: column::<BE, Rg>(&mut quotient, quotient_col),
            remainder: remainder.map(|(mut remainder, remainder_col)| column::<BE, Rg>(&mut remainder, remainder_col)),
        }
    }
}

/// [`vec_znx_big_normalize_portable`], and the carry of its rounding into the columns of `carry`, as
/// [`VecZnxBigNormalize`](poulpy_hal::api::VecZnxBigNormalize) defines it.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_carry_portable<BE, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    carry: RoundingCarry<'_, BE, Rg>,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
) where
    BE: ZnxNormalize,
    for<'x> BE::BufMut<'x>: HostDataMut,
    for<'x> BE::BufRef<'x>: HostDataRef,
{
    let n = a.n();
    let limbs = CarryLimbs::new(res, res_col, carry, n);
    // SAFETY: `limbs` are the columns of `res` and `carry`, bounds-checked and held exclusively for the call.
    unsafe {
        vec_znx_big_normalize_carry_range_raw_portable::<BE, Rg>(limbs, res_base2k, res_k, res_offset, a, a_base2k, a_col, 0, n)
    }
}

/// [`vec_znx_big_normalize_carry_portable`] over `coeff_len` coefficients from `coeff_start`.
///
/// # Safety
///
/// `limbs` are columns of degree `a.n()` valid for writes over the range, which no other thread writes.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub unsafe fn vec_znx_big_normalize_carry_range_raw_portable<'a, BE, Rg: Ring>(
    limbs: CarryLimbs,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    a: &VecZnxBigBackendRef<'a, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    coeff_start: usize,
    coeff_len: usize,
) where
    BE: ZnxNormalize,
    BE::BufRef<'a>: HostDataRef,
{
    assert!(a_col < a.cols(), "operand column out of range");
    assert!(
        coeff_start + coeff_len <= a.n(),
        "big normalize: coefficient range out of bounds"
    );
    if a.size() > 0 {
        let _ = a.at_ptr(a_col, a.size() - 1);
    }
    // SAFETY: the caller's contract covers `limbs`; `a` is a checked view, bounds-checked above.
    unsafe {
        BE::znx_normalize_big_carry(
            limbs.res.at_coeff(coeff_start),
            res_base2k,
            res_k,
            res_offset,
            Limbs::new(a.base_ptr(), a.shape(), a_col, coeff_start),
            a_base2k,
            coeff_len,
            limbs.quotient.at_coeff(coeff_start),
            limbs.remainder.map(|remainder| remainder.at_coeff(coeff_start)),
        )
    }
}

/// The normalization that ends a fused inverse transform: `res = normalize(sum)`, and what `witness` takes of
/// that rounding, the column of the sum or its carry. `witness` is one
/// [`assert_rounding_witness`](poulpy_hal::layouts::assert_rounding_witness) accepted.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_witness_portable<BE, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    sum: &VecZnxBigBackendRef<'_, BE, Rg>,
    sum_base2k: usize,
    sum_col: usize,
    witness: Option<RoundingWitness<'_, BE, Rg>>,
) where
    BE: ZnxNormalize,
    for<'x> BE::BufMut<'x>: HostDataMut,
    for<'x> BE::BufRef<'x>: HostDataRef,
{
    match witness {
        Some(RoundingWitness::Carry(carry)) => vec_znx_big_normalize_carry_portable::<BE, Rg>(
            res, res_base2k, res_k, res_offset, res_col, carry, sum, sum_base2k, sum_col,
        ),
        witness => {
            vec_znx_big_normalize_portable::<BE, Rg>(res, res_base2k, res_k, res_offset, res_col, sum, sum_base2k, sum_col);
            if let Some(RoundingWitness::Sum(mut witness, witness_col)) = witness {
                vec_znx_idft_normalize_witness_portable(&mut witness, witness_col, sum, sum_col);
            }
        }
    }
}
