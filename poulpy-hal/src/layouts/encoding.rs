use dashu_float::{Context, FBig, round::mode::HalfEven};
use itertools::izip;

use crate::layouts::{HostDataMut, HostDataRef, Ring, VecZnx, ZnxView, ZnxViewMut};

// i64-only: the encode/decode routines below use i64/i128 limb arithmetic and
// `u64::BITS` carry extraction. A narrower `ZnxWord` needs its own implementation.
impl<D: HostDataMut, Rg: Ring> VecZnx<D, i64, Rg> {
    /// Encodes an `i64` slice into the limb-decomposed (base-2^k) representation.
    ///
    /// The input `data` (length `N`) is placed at the appropriate limb position
    /// determined by `k` and `base2k`, then normalized across all limbs.
    ///
    /// # Panics
    ///
    /// - `k.div_ceil(base2k) > self.size()()`
    /// - `col >= self.cols()()`
    /// - `data.len() != N`
    pub fn encode_vec_i64(&mut self, base2k: usize, col: usize, k: usize, data: &[i64]) {
        let size: usize = k.div_ceil(base2k);

        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(
                size <= a.size(),
                "invalid argument k.div_ceil(base2k)={} > a.size()={}",
                size,
                a.size()
            );
            assert!(col < a.cols());
            assert!(data.len() == a.n(), "data length must equal the ring degree");
        }

        let shape = self.shape();
        let mut a = VecZnx::<_, i64, Rg>::from_shape(self.data_mut().as_mut(), shape);
        let a_size: usize = a.size();

        // Zeroes coefficients of the col-th column
        for i in 0..a_size {
            znx_zero_ref(a.at_mut(col, i));
        }

        // Places the data on the correct limb.
        a.at_mut(col, size - 1).copy_from_slice(data);

        let mut carry: Vec<i64> = vec![0i64; a.n()];
        let k_rem: usize = (base2k - (k % base2k)) % base2k;

        // Normalizes and shift if necessary.
        for j in (0..size).rev() {
            if j == size - 1 {
                znx_normalize_first_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            } else if j == 0 {
                znx_normalize_final_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            } else {
                znx_normalize_middle_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            }
        }
    }

    /// Encodes an `i128` slice into the limb-decomposed (base-2^k) representation.
    ///
    /// Analogous to [`encode_vec_i64`](VecZnx::encode_vec_i64) but accepts wider
    /// input values.
    pub fn encode_vec_i128(&mut self, base2k: usize, col: usize, k: usize, data: &[i128]) {
        let size: usize = k.div_ceil(base2k);

        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(
                size <= a.size(),
                "invalid argument k.div_ceil(base2k)={} > a.size()={}",
                size,
                a.size()
            );
            assert!(col < a.cols());
            assert!(data.len() == a.n(), "data length must equal the ring degree");
        }

        let shape = self.shape();
        let mut a = VecZnx::<_, i64, Rg>::from_shape(self.data_mut().as_mut(), shape);
        let a_size: usize = a.size();

        {
            let mut carry_i128: Vec<i128> = vec![0i128; a.n()];
            carry_i128.copy_from_slice(data);

            for j in (0..size).rev() {
                for (x, a) in izip!(a.at_mut(col, j).iter_mut(), carry_i128.iter_mut()) {
                    let digit: i128 = get_digit_i128(base2k, *a);
                    let carry: i128 = get_carry_i128(base2k, *a, digit);
                    *x = digit as i64;
                    *a = carry;
                }
            }
        }

        for j in size..a_size {
            znx_zero_ref(a.at_mut(col, j));
        }

        let mut carry: Vec<i64> = vec![0i64; a.n()];
        let k_rem: usize = (base2k - (k % base2k)) % base2k;

        for j in (0..size).rev() {
            if j == size - 1 {
                znx_normalize_first_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            } else if j == 0 {
                znx_normalize_final_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            } else {
                znx_normalize_middle_step_assign(base2k, k_rem, a.at_mut(col, j), &mut carry);
            }
        }
    }

    /// Encodes a single coefficient at index `idx` into the limb-decomposed
    /// representation, zeroing all other coefficients of column `col`.
    pub fn encode_coeff_i64(&mut self, base2k: usize, col: usize, k: usize, idx: usize, data: i64) {
        let size: usize = k.div_ceil(base2k);

        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(idx < a.n());
            assert!(
                size <= a.size(),
                "invalid argument k.div_ceil(base2k)={} > a.size()={}",
                size,
                a.size()
            );
            assert!(col < a.cols());
        }

        let shape = self.shape();
        let mut a = VecZnx::<_, i64, Rg>::from_shape(self.data_mut().as_mut(), shape);
        let a_size = a.size();

        for j in 0..a_size {
            a.at_mut(col, j)[idx] = 0
        }

        a.at_mut(col, size - 1)[idx] = data;

        let mut carry: Vec<i64> = vec![0i64; 1];
        let k_rem: usize = (base2k - (k % base2k)) % base2k;

        for j in (0..size).rev() {
            let slice = &mut a.at_mut(col, j)[idx..idx + 1];

            if j == size - 1 {
                znx_normalize_first_step_assign(base2k, k_rem, slice, &mut carry);
            } else if j == 0 {
                znx_normalize_final_step_assign(base2k, k_rem, slice, &mut carry);
            } else {
                znx_normalize_middle_step_assign(base2k, k_rem, slice, &mut carry);
            }
        }
    }
}

// i64-only: see the note on the encode impl above.
impl<D: HostDataRef, Rg: Ring> VecZnx<D, i64, Rg> {
    /// Decodes column `col` from the limb-decomposed representation back into
    /// an `i64` slice, reconstructing values up to `k` bits of precision.
    pub fn decode_vec_i64(&self, base2k: usize, col: usize, k: usize, data: &mut [i64]) {
        let size: usize = k.div_ceil(base2k);
        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(data.len() == a.n(), "data length must equal the ring degree");
            assert!(col < a.cols());
        }

        let shape = self.shape();
        let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
        let limb0 = a.at(col, 0);
        for (j, d) in data.iter_mut().enumerate() {
            *d = limb0[j];
        }
        let rem: usize = base2k - (k % base2k);
        if k < base2k {
            let scale = 1 << rem as i64;
            data.iter_mut().for_each(|x| *x = div_round_i64(*x, scale));
        } else {
            (1..size).for_each(|i| {
                let limb = a.at(col, i);
                if i == size - 1 && rem != base2k {
                    let k_rem: usize = (base2k - rem) % base2k;
                    let scale: i64 = 1 << rem as i64;
                    for (j, y) in data.iter_mut().enumerate() {
                        *y = (*y << k_rem) + div_round_i64(limb[j], scale);
                    }
                } else {
                    for (j, y) in data.iter_mut().enumerate() {
                        *y = (*y << base2k) + limb[j];
                    }
                }
            })
        }
    }

    pub fn decode_vec_i128(&self, base2k: usize, col: usize, k: usize, data: &mut [i128]) {
        let size: usize = k.div_ceil(base2k);
        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(data.len() == a.n(), "data length must equal the ring degree");
            assert!(col < a.cols());
        }

        let shape = self.shape();
        let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
        let limb0 = a.at(col, 0);
        for (j, d) in data.iter_mut().enumerate() {
            *d = limb0[j] as i128;
        }

        let rem: usize = base2k - (k % base2k);
        if k < base2k {
            let scale = 1 << rem as i128;
            data.iter_mut().for_each(|x| *x = div_round_i128(*x, scale));
        } else {
            (1..size).for_each(|i| {
                let limb = a.at(col, i);
                if i == size - 1 && rem != base2k {
                    let k_rem: usize = (base2k - rem) % base2k;
                    let scale: i128 = 1 << rem as i128;
                    for (j, y) in data.iter_mut().enumerate() {
                        *y = (*y << k_rem) + div_round_i128(limb[j] as i128, scale);
                    }
                } else {
                    for (j, y) in data.iter_mut().enumerate() {
                        *y = (*y << base2k) + limb[j] as i128;
                    }
                }
            })
        }
    }

    /// Decodes a single coefficient at index `idx` from the limb-decomposed
    /// representation back into an `i64`.
    pub fn decode_coeff_i64(&self, base2k: usize, col: usize, k: usize, idx: usize) -> i64 {
        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(idx < a.n());
            assert!(col < a.cols())
        }

        let shape = self.shape();
        let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
        let size: usize = k.div_ceil(base2k);
        let mut res: i64 = 0;
        let rem: usize = base2k - (k % base2k);
        (0..size).for_each(|j| {
            let x: i64 = a.at(col, j)[idx];
            if j == size - 1 && rem != base2k {
                let k_rem: usize = (base2k - rem) % base2k;
                let scale: i64 = 1 << rem as i64;
                res = (res << k_rem) + div_round_i64(x, scale);
            } else {
                res = (res << base2k) + x;
            }
        });
        res
    }

    /// Decodes column `col` into arbitrary-precision [`FBig`] values by
    /// evaluating `sum_j coeff[j] * 2^{-base2k * j}` using all limbs (Horner's method).
    pub fn decode_vec_float(&self, base2k: usize, col: usize, data: &mut [FBig<HalfEven>]) {
        {
            let shape = self.shape();
            let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
            assert!(
                data.len() >= a.n(),
                "invalid data: data.len()={} < a.n()={}",
                data.len(),
                a.n()
            );
            assert!(col < a.cols());
        }

        let shape = self.shape();
        let a = VecZnx::<_, i64, Rg>::from_shape(self.data().as_ref(), shape);
        let size: usize = a.size();
        // Extra 256 guard bits absorb cancellation in downstream reduce(x * 2^offset)
        // operations (offset up to 128 bits) without affecting the public f64 API.
        let prec = size * base2k + 256;
        let ctx = Context::<HalfEven>::new(prec);

        // 2^{base2k}
        let scale: FBig<HalfEven> = FBig::from(1u64 << base2k.min(63));

        // y[i] = sum x[j][i] * 2^{-base2k*j}  (Horner: inner-first)
        (0..size).for_each(|i| {
            if i == 0 {
                izip!(a.at(col, size - i - 1).iter(), data.iter_mut()).for_each(|(x, y)| {
                    *y = ctx.div(FBig::<HalfEven>::from(*x).repr(), scale.repr()).unwrap().value();
                });
            } else {
                izip!(a.at(col, size - i - 1).iter(), data.iter_mut()).for_each(|(x, y)| {
                    *y = ctx
                        .div((y.clone() + FBig::<HalfEven>::from(*x)).repr(), scale.repr())
                        .unwrap()
                        .value();
                });
            }
        });
    }
}

/// [`VecZnx::encode_vec_i64`] of one column without allocation. Consumes
/// `data` as the limb buffer and emits the same digits, least significant
/// limb first. Overwrites `carry` without reading its initial contents.
///
/// # Panics
///
/// Panics before writing if `base2k` is outside `1..=63` or `carry` and
/// `data` differ in length.
pub fn encode_i64_by_limb(base2k: usize, k: usize, data: &mut [i64], carry: &mut [i64], mut emit: impl FnMut(usize, &[i64])) {
    assert!((1..=63).contains(&base2k));
    assert_eq!(carry.len(), data.len());
    let size = k.div_ceil(base2k);
    let k_rem = (base2k - (k % base2k)) % base2k;
    for j in (0..size).rev() {
        if j != size - 1 {
            data.fill(0);
        }
        normalize_limb(base2k, k_rem, size, j, data, carry);
        emit(j, data);
    }
}

/// [`VecZnx::encode_vec_i128`] of one column without allocation: the digits
/// of the `size = k.div_ceil(base2k)` limbs are handed to `emit(j, digits)`
/// from the least significant limb `j = size - 1` to `j = 0`, bit for bit those
/// `encode_vec_i128` writes. `data` is consumed as the carry; `carry` and `limb`
/// are buffers as long as `data`.
pub fn encode_i128_by_limb(
    base2k: usize,
    k: usize,
    data: &mut [i128],
    carry: &mut [i64],
    limb: &mut [i64],
    mut emit: impl FnMut(usize, &[i64]),
) {
    assert!(
        carry.len() == data.len() && limb.len() == data.len(),
        "encode_i128_by_limb: carry and limb buffers must be as long as data, got {} and {} for {}",
        carry.len(),
        limb.len(),
        data.len()
    );
    let size: usize = k.div_ceil(base2k);
    let k_rem: usize = (base2k - (k % base2k)) % base2k;
    carry.fill(0);
    for j in (0..size).rev() {
        for (x, a) in izip!(limb.iter_mut(), data.iter_mut()) {
            let digit: i128 = get_digit_i128(base2k, *a);
            *a = get_carry_i128(base2k, *a, digit);
            *x = digit as i64;
        }
        normalize_limb(base2k, k_rem, size, j, limb, carry);
        emit(j, limb);
    }
}

#[inline]
fn normalize_limb(base2k: usize, k_rem: usize, size: usize, j: usize, limb: &mut [i64], carry: &mut [i64]) {
    if j == size - 1 {
        znx_normalize_first_step_assign(base2k, k_rem, limb, carry);
    } else if j == 0 {
        znx_normalize_final_step_assign(base2k, k_rem, limb, carry);
    } else {
        znx_normalize_middle_step_assign(base2k, k_rem, limb, carry);
    }
}

/// Integer division with rounding to nearest (ties away from zero).
///
/// # Panics
///
/// Panics if `b == 0` (integer division by zero).
#[inline]
pub fn div_round_i64(a: i64, b: i64) -> i64 {
    let div = a / b;
    let rem = a % b;
    if (2 * rem.abs()) >= b.abs() {
        div + a.signum() * b.signum()
    } else {
        div
    }
}

/// # Panics
///
/// Panics if `b == 0` (integer division by zero).
#[inline]
pub fn div_round_i128(a: i128, b: i128) -> i128 {
    let div = a / b;
    let rem = a % b;
    if (2 * rem.abs()) >= b.abs() {
        div + a.signum() * b.signum()
    } else {
        div
    }
}

fn znx_zero_ref(res: &mut [i64]) {
    res.fill(0);
}

#[inline(always)]
fn get_digit_i64(base2k: usize, x: i64) -> i64 {
    (x << (u64::BITS - base2k as u32)) >> (u64::BITS - base2k as u32)
}

#[inline(always)]
fn get_carry_i64(base2k: usize, x: i64, digit: i64) -> i64 {
    (x.wrapping_sub(digit)) >> base2k
}

#[inline(always)]
fn get_digit_i128(base2k: usize, x: i128) -> i128 {
    (x << (u128::BITS - base2k as u32)) >> (u128::BITS - base2k as u32)
}

#[inline(always)]
fn get_carry_i128(base2k: usize, x: i128, digit: i128) -> i128 {
    (x.wrapping_sub(digit)) >> base2k
}

#[inline(always)]
fn znx_normalize_first_step_assign(base2k: usize, lsh: usize, x: &mut [i64], carry: &mut [i64]) {
    {
        assert!(x.len() <= carry.len());
        assert!(lsh < base2k);
    }

    if lsh == 0 {
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            let digit: i64 = get_digit_i64(base2k, *x);
            *c = get_carry_i64(base2k, *x, digit);
            *x = digit;
        });
    } else {
        let base2k_lsh: usize = base2k - lsh;
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            let digit: i64 = get_digit_i64(base2k_lsh, *x);
            *c = get_carry_i64(base2k_lsh, *x, digit);
            *x = digit << lsh;
        });
    }
}

#[inline(always)]
fn znx_normalize_middle_step_assign(base2k: usize, lsh: usize, x: &mut [i64], carry: &mut [i64]) {
    {
        assert!(x.len() <= carry.len());
        assert!(lsh < base2k);
    }

    if lsh == 0 {
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            let digit: i64 = get_digit_i64(base2k, *x);
            let carry: i64 = get_carry_i64(base2k, *x, digit);
            let digit_plus_c: i64 = digit + *c;
            *x = get_digit_i64(base2k, digit_plus_c);
            *c = carry + get_carry_i64(base2k, digit_plus_c, *x);
        });
    } else {
        let base2k_lsh: usize = base2k - lsh;
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            let digit: i64 = get_digit_i64(base2k_lsh, *x);
            let carry: i64 = get_carry_i64(base2k_lsh, *x, digit);
            let digit_plus_c: i64 = (digit << lsh) + *c;
            *x = get_digit_i64(base2k, digit_plus_c);
            *c = carry + get_carry_i64(base2k, digit_plus_c, *x);
        });
    }
}

#[inline(always)]
fn znx_normalize_final_step_assign(base2k: usize, lsh: usize, x: &mut [i64], carry: &mut [i64]) {
    {
        assert!(x.len() <= carry.len());
        assert!(lsh < base2k);
    }

    if lsh == 0 {
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            *x = get_digit_i64(base2k, get_digit_i64(base2k, *x) + *c);
        });
    } else {
        let base2k_lsh: usize = base2k - lsh;
        x.iter_mut().zip(carry.iter_mut()).for_each(|(x, c)| {
            *x = get_digit_i64(base2k, (get_digit_i64(base2k_lsh, *x) << lsh) + *c);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AlignedBuf,
        layouts::{VecZnx, VecZnxOwned, ZnxViewMut},
    };

    #[test]
    fn encode_by_limb_matches_encode_vec_i64() {
        let data = [1, -2, 0, 3, 1048575, -524289, 4096, -4097];
        let mut carry = [99; 8];
        for (base2k, k) in [(12usize, 50usize), (19, 57), (30, 7), (17, 17), (52, 104)] {
            let size = k.div_ceil(base2k);
            let mut expected = VecZnx::<AlignedBuf, i64>::alloc(data.len(), 1, size);
            expected.encode_vec_i64(base2k, 0, k, &data);
            let mut next = size;
            let mut consumed = data;
            encode_i64_by_limb(base2k, k, &mut consumed, &mut carry, |j, digits| {
                next -= 1;
                assert_eq!(j, next);
                assert_eq!(expected.at(0, j), digits);
            });
            assert_eq!(next, 0);
        }
    }

    #[test]
    fn encode_by_limb_matches_encode_vec_i128() {
        let n = 8;
        for (base2k, k) in [(12usize, 50usize), (19, 57), (52, 104), (52, 126), (17, 17), (30, 7)] {
            let data: Vec<i128> = (0..n as i128)
                .map(|i| (0x5DEE_CE66_D1CE_4E5B_7A3F_19C2_8B04_u128 as i128).wrapping_mul(i + 1) >> (128 - k.min(126)))
                .collect();
            let size = k.div_ceil(base2k);
            // An aligned buffer: the view's pointer accessors require the scalar alignment.
            let mut expected = VecZnx::<AlignedBuf, i64>::alloc(n, 1, size);
            expected.encode_vec_i128(base2k, 0, k, &data);
            let mut got = vec![vec![0i64; n]; size];
            let (mut consumed, mut carry, mut limb) = (data.clone(), vec![0; n], vec![0; n]);
            encode_i128_by_limb(base2k, k, &mut consumed, &mut carry, &mut limb, |j, digits| {
                got[j].copy_from_slice(digits)
            });
            for (j, limb) in got.iter().enumerate() {
                assert_eq!(expected.at(0, j), &limb[..], "base2k {base2k}, k {k}, limb {j}");
            }
        }
    }

    #[test]
    fn encode_vec_i64_round_trips_through_decode() {
        let n: usize = 32;
        let base2k: usize = 17;
        let size: usize = 5;
        for k in [1, base2k / 2, size * base2k - 5] {
            let mut a = VecZnxOwned::<i64>::alloc(n, 2, size);
            let mut source = crate::prng::testing::source([0u8; 32]);
            let raw: &mut [i64] = a.raw_mut();
            raw.iter_mut().enumerate().for_each(|(i, x)| *x = i as i64);
            (0..a.cols()).for_each(|col_i| {
                let mut have: Vec<i64> = vec![i64::default(); n];
                have.iter_mut().for_each(|x| {
                    if k < 64 {
                        *x = source.next_u64n(1 << k, (1 << k) - 1) as i64 - (1 << (k - 1));
                    } else {
                        *x = source.next_i64();
                    }
                });
                a.encode_vec_i64(base2k, col_i, k, &have);
                let mut want: Vec<i64> = vec![i64::default(); n];
                a.decode_vec_i64(base2k, col_i, k, &mut want);
                assert_eq!(have, want);
            })
        }
    }
}
