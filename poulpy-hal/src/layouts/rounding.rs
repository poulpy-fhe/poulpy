//! What the normalization of a sum on wide words hands over beside its output: the sum itself, or the carry of
//! its rounding.

use crate::layouts::{
    Backend, Ring, Standard, VecZnxBackendMut, VecZnxBigBackendMut, VecZnxBigReborrowBackendMut, VecZnxInfos,
    vec_znx_reborrow_backend_mut,
};

/// The carry of the rounding of a sum, as the columns a normalization writes it into.
///
/// With `v` the value a normalization rounds at precision `res_k`, on the limbs of its source that weigh less than
/// one, and `out` the value of its output,
///
/// ```text
/// v = out + quotient + error      quotient = rnd(v, res_k) - out      error = v - rnd(v, res_k)
/// ```
///
/// where the quotient is an integer coefficient-wise and `abs(error) <= 2^-(res_k + 1)`. The quotient is laid out
/// as the limbs above the output, and the remainder, which holds the error, as the limbs of the sum below the
/// precision: [`VecZnxBigNormalize`](crate::api::VecZnxBigNormalize) defines both.
pub struct RoundingCarry<'a, B: Backend + 'a, Rg: Ring = Standard> {
    /// `(vector, column)` of the quotient, on the limbs of the vector.
    pub quotient: (VecZnxBackendMut<'a, B, Rg>, usize),
    /// `(vector, column)` of the remainder, on the limbs of the vector: `None` leaves it out.
    pub remainder: Option<(VecZnxBackendMut<'a, B, Rg>, usize)>,
}

impl<B: Backend, Rg: Ring> RoundingCarry<'_, B, Rg> {
    /// The same columns, for a shorter borrow.
    pub fn reborrow(&mut self) -> RoundingCarry<'_, B, Rg> {
        RoundingCarry {
            quotient: (vec_znx_reborrow_backend_mut::<B, Rg>(&mut self.quotient.0), self.quotient.1),
            remainder: self
                .remainder
                .as_mut()
                .map(|(remainder, col)| (vec_znx_reborrow_backend_mut::<B, Rg>(remainder), *col)),
        }
    }
}

/// What a normalization of a sum on wide words hands over beside its output.
pub enum RoundingWitness<'a, B: Backend + 'a, Rg: Ring = Standard> {
    /// The sum it rounds, into that column `(vector, column)`.
    Sum(VecZnxBigBackendMut<'a, B, Rg>, usize),
    /// The carry of its rounding.
    Carry(RoundingCarry<'a, B, Rg>),
}

impl<B: Backend, Rg: Ring> RoundingWitness<'_, B, Rg> {
    /// The same columns, for a shorter borrow.
    pub fn reborrow(&mut self) -> RoundingWitness<'_, B, Rg> {
        match self {
            Self::Sum(sum, col) => RoundingWitness::Sum(sum.reborrow_backend_mut(), *col),
            Self::Carry(carry) => RoundingWitness::Carry(carry.reborrow()),
        }
    }
}

/// The limbs of the remainder of the rounding at precision `res_k` of a sum of `a_size` limbs at radix `a_base2k`
/// scaled by `2^res_offset`: `ceil(B / a_base2k) - ceil(res_k / a_base2k) + 1` with
/// `B = a_base2k * a_size - res_offset` the bits of the scaled sum, and zero when `B <= res_k`, a rounding that
/// drops no bit.
///
/// # Panics
///
/// If `a_base2k` is zero, or the count overflows a word.
pub fn rounding_remainder_size(res_k: usize, res_offset: i64, a_size: usize, a_base2k: usize) -> usize {
    assert!(a_base2k >= 1, "a radix width of zero");
    let bits: i128 = a_size as i128 * a_base2k as i128 - res_offset as i128;
    if bits <= res_k as i128 {
        return 0;
    }
    let limbs: i128 = a_size as i128 - res_offset.div_euclid(a_base2k as i64) as i128;
    usize::try_from(limbs - res_k.div_ceil(a_base2k) as i128 + 1).expect("the limbs of a remainder overflow a word")
}

/// Asserts that `carry` can receive the carry of a rounding of a sum of degree `n`, for the operation `op`.
///
/// # Panics
///
/// On a quotient or a remainder of another degree, a quotient without a limb, or a column one does not have.
pub fn assert_rounding_carry<B: Backend, Rg: Ring>(op: &str, carry: &RoundingCarry<'_, B, Rg>, n: usize) {
    let (quotient, quotient_col) = &carry.quotient;
    assert_eq!(quotient.n(), n, "{op}: the quotient has another degree than the source");
    assert!(quotient.size() >= 1, "{op}: the quotient has no limb");
    assert!(*quotient_col < quotient.cols(), "{op}: the quotient has no such column");
    if let Some((remainder, remainder_col)) = &carry.remainder {
        assert_eq!(remainder.n(), n, "{op}: the remainder has another degree than the source");
        assert!(*remainder_col < remainder.cols(), "{op}: the remainder has no such column");
    }
}

/// Asserts that `witness` can receive what `vec_znx_big_normalize` hands over for a source of degree `n`.
///
/// # Panics
///
/// On a sum of another degree, a windowed one, or a column it does not have, and on a carry
/// [`assert_rounding_carry`] refuses.
pub fn assert_normalize_witness<B: Backend, Rg: Ring>(witness: &RoundingWitness<'_, B, Rg>, n: usize) {
    const OP: &str = "vec_znx_big_normalize";
    match witness {
        RoundingWitness::Sum(sum, col) => {
            assert!(sum.is_dense(), "{OP}: the witness is a windowed view");
            assert_eq!(sum.n(), n, "{OP}: the witness has another degree than the source");
            assert!(*col < sum.cols(), "{OP}: the witness has no such column");
        }
        RoundingWitness::Carry(carry) => assert_rounding_carry(OP, carry, n),
    }
}

/// Asserts that `witness` can receive what `vec_znx_idft_normalize` hands over for a source of degree `n` and
/// `size` limbs.
///
/// # Panics
///
/// On a sum of another degree or limb count, a windowed one, or a column it does not have, and on a carry
/// [`assert_rounding_carry`] refuses.
pub fn assert_rounding_witness<B: Backend, Rg: Ring>(witness: &RoundingWitness<'_, B, Rg>, n: usize, size: usize) {
    const OP: &str = "vec_znx_idft_normalize";
    match witness {
        RoundingWitness::Sum(sum, col) => {
            assert!(sum.is_dense(), "{OP}: the witness is a windowed view");
            assert_eq!(sum.n(), n, "{OP}: the witness has another degree than the source");
            assert_eq!(sum.size(), size, "{OP}: the witness has another limb count than the source");
            assert!(*col < sum.cols(), "{OP}: the witness has no such column");
        }
        RoundingWitness::Carry(carry) => assert_rounding_carry(OP, carry, n),
    }
}
