use crate::layouts::LookUpTableRotationDirection;
use poulpy_core::layouts::LWEInfos;

/// Switches the body (column zero) and mask from normalized signed limbs to the rotation modulus.
/// The caller supplies coefficients in most-significant-limb-first order.
pub fn mod_switch_from_limbs(
    modulus: usize,
    direction: LookUpTableRotationDirection,
    res: &mut [i64],
    lwe: &impl LWEInfos,
    word: impl Fn(usize, usize) -> i64,
) {
    assert!(
        modulus >= 2 && modulus.is_power_of_two() && modulus <= i64::MAX as usize,
        "the modulus is not a power of two in [2, 2^63)"
    );
    assert!(
        res.len() == lwe.n().as_usize() + 1,
        "the output length differs from the LWE dimension plus one"
    );
    let base2k = lwe.base2k().as_usize();
    assert!((1..=63).contains(&base2k), "the LWE radix is outside [1, 63]");
    let size = lwe.size();
    for (col, output) in res.iter_mut().enumerate() {
        *output = switch_coefficient(modulus, base2k, size, direction, |limb| word(col, limb));
    }
}

fn switch_coefficient(
    modulus: usize,
    base2k: usize,
    size: usize,
    direction: LookUpTableRotationDirection,
    limb: impl Fn(usize) -> i64,
) -> i64 {
    let bits = modulus.ilog2() as usize;
    let take = size.min((bits + 1).div_ceil(base2k));
    let sign = match direction {
        LookUpTableRotationDirection::Left => -1i128,
        LookUpTableRotationDirection::Right => 1,
    };
    let mut value = 0i128;
    for i in 0..take {
        value = (value << base2k) + sign * i128::from(limb(i));
    }
    let precision = take * base2k;
    let rounded = if precision <= bits {
        value << (bits - precision)
    } else {
        let shift = precision - bits;
        let half = 1i128 << (shift - 1);
        let tail_negative = (take..size)
            .map(|i| sign * i128::from(limb(i)))
            .find(|&x| x != 0)
            .is_some_and(|x| x < 0);
        // Signed lower limbs decide which side of an exact midpoint the
        // complete coefficient lies on, even when the prefix is identical.
        let below_tie = value.rem_euclid(1i128 << shift) == half && tail_negative;
        ((value + half) >> shift) - i128::from(below_tie)
    };
    (rounded & (modulus as i128 - 1)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modulus_switch_rounds_complete_signed_coefficients() {
        for direction in [LookUpTableRotationDirection::Left, LookUpTableRotationDirection::Right] {
            let sign = if matches!(direction, LookUpTableRotationDirection::Left) {
                -1i128
            } else {
                1
            };
            for first in -8..8i64 {
                for second in -8..8i64 {
                    for third in -8..8i64 {
                        let limbs = [first, second, third];
                        let value = sign * i128::from(first * 256 + second * 16 + third);
                        for modulus in [2usize, 8, 32, 128, 1024, 4096] {
                            let expected = ((value * modulus as i128 + 2048) >> 12) & (modulus as i128 - 1);
                            assert_eq!(switch_coefficient(modulus, 4, 3, direction, |i| limbs[i]), expected as i64);
                        }
                    }
                }
            }
        }
    }
}
