//! IEEE 754 binary arithmetic on integers, bit for bit that of the CPU.
//!
//! Metal has no 64-bit float, and a device compiler may contract or reassociate the operations of a native one, so
//! every runtime computes with these. Operations round to nearest, ties to even, with gradual underflow and signed
//! zeros. Between two operations a value stays unpacked, its significand normalized.
//!
//! Infinities and NaNs have no representation: they load as values past the largest finite one, and a result past it
//! is stored as an infinity.

use cubecl::prelude::*;

/// A binary interchange format of `width` bits, with a significand of `precision` bits.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Format {
    width: u32,
    precision: u32,
}

impl Format {
    pub(crate) const F32: Self = Self {
        width: 32,
        precision: 24,
    };
    pub(crate) const F64: Self = Self {
        width: 64,
        precision: 53,
    };
    pub(crate) const F128: Self = Self {
        width: 128,
        precision: 113,
    };

    /// Whether a significand takes two words, and an encoding two 64-bit words, low word first.
    pub(crate) const fn wide(self) -> bool {
        self.precision > 64
    }

    /// The storage words of an encoding, of 32 bits for the narrowest format and 64 for the others.
    pub(crate) const fn words(self) -> usize {
        if self.wide() { 2 } else { 1 }
    }

    pub(crate) const fn bytes(self) -> usize {
        self.width as usize / 8
    }

    /// The exponent of the largest finite value, which is also the bias.
    pub(crate) const fn bias(self) -> i32 {
        (1 << (self.width - self.precision - 1)) - 1
    }

    /// The exponent of the smallest normal value.
    const fn min_exp(self) -> i32 {
        1 - self.bias()
    }

    /// The bits the words of a significand hold past the precision.
    const fn spare(self) -> u32 {
        64 * self.words() as u32 - self.precision
    }
}

pub(crate) const TOP: u64 = 1 << 63;

/// Exponent of a zero, below that of every product.
const ZERO_EXP: i32 = -(1 << 20);

/// The value `(-1)^sign * (mant + low * 2^-64) * 2^(exp - 63)`. The top bit of `mant` is set, except for a zero, whose
/// exponent is [`ZERO_EXP`]. Only a wide format has a non-zero `low`.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct Soft {
    pub(crate) sign: u32,
    pub(crate) exp: i32,
    pub(crate) mant: u64,
    pub(crate) low: u64,
}

/// `2^exp`.
#[cube]
pub(crate) fn power_of_two(exp: i32) -> Soft {
    Soft {
        sign: 0u32,
        exp,
        mant: TOP,
        low: 0u64,
    }
}

#[cube]
pub(crate) fn zero() -> Soft {
    Soft {
        sign: 0u32,
        exp: ZERO_EXP,
        mant: 0u64,
        low: 0u64,
    }
}

#[cube]
pub(crate) fn choose(first: bool, x: &Soft, y: &Soft) -> Soft {
    Soft {
        sign: select(first, x.sign, y.sign),
        exp: select(first, x.exp, y.exp),
        mant: select(first, x.mant, y.mant),
        low: select(first, x.low, y.low),
    }
}

#[cube]
fn leading_zeros(x: u64) -> u32 {
    let high = u32::cast_from(x >> 32u64);
    let mut zeros = high.leading_zeros();
    if high == 0u32 {
        zeros = 32u32 + u32::cast_from(x & 0xFFFF_FFFFu64).leading_zeros();
    }
    zeros
}

/// `x >> by`, its lowest bit set when a bit is lost.
#[cube]
fn shift_right_sticky(x: u64, by: u32) -> u64 {
    let mut out = 0u64;
    let mut lost = x;
    if by < 64u32 {
        let by = u64::cast_from(by);
        out = x >> by;
        lost = x - (out << by);
    }
    if lost != 0u64 {
        out |= 1u64;
    }
    out
}

/// The 128-bit product, high word first.
#[cube]
fn mul_wide(x: u64, y: u64) -> (u64, u64) {
    let mask = 0xFFFF_FFFFu64;
    let x0 = x & mask;
    let x1 = x >> 32u64;
    let y0 = y & mask;
    let y1 = y >> 32u64;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let middle = (p00 >> 32u64) + (p01 & mask) + (p10 & mask);
    (
        p11 + (p01 >> 32u64) + (p10 >> 32u64) + (middle >> 32u64),
        (middle << 32u64) | (p00 & mask),
    )
}

// CubeCL folds shifts even on branches skipped for a zero with exponent ZERO_EXP.
#[cube]
pub(crate) fn word_shift(by: i32) -> u64 {
    u64::cast_from(by) & 63u64
}

/// The nearest value to a normalized or zero significand, `sticky` telling that bits below it are set.
#[cube]
fn round_narrow(sign: u32, exp: i32, mant: u64, sticky: bool, #[comptime] format: Format) -> Soft {
    let mut drop = comptime!(format.spare() as i32).runtime();
    let min_exp = comptime!(format.min_exp());
    if exp < min_exp {
        drop += min_exp - exp;
    }
    let mut out = 0u64;
    let mut out_exp = exp;
    if mant != 0u64 {
        if drop < 64i32 {
            let unit = 1u64 << word_shift(drop);
            let rest = mant & (unit - 1u64);
            let half = unit >> 1u64;
            out = mant - rest;
            if rest > half || (rest == half && (sticky || (mant & unit) != 0u64)) {
                out += unit;
                if out == 0u64 {
                    out = TOP;
                    out_exp += 1i32;
                }
            }
        } else if drop == 64i32 && (mant > TOP || sticky) {
            // Above half of the smallest value.
            out = TOP;
            out_exp += 1i32;
        }
    }
    if out == 0u64 {
        out_exp = ZERO_EXP;
    }
    Soft {
        sign,
        exp: out_exp,
        mant: out,
        low: 0u64,
    }
}

/// The value of the encoding `bits` of a narrow format.
#[cube]
pub(crate) fn unpack(bits: u64, #[comptime] format: Format) -> Soft {
    let fraction_bits = comptime!((format.precision - 1) as u64);
    let sign = u32::cast_from(bits >> comptime!((format.width - 1) as u64));
    let field =
        i32::cast_from(u32::cast_from(bits >> fraction_bits) & comptime!((1u32 << (format.width - format.precision)) - 1));
    let fraction = bits & comptime!((1u64 << (format.precision - 1)) - 1);
    let mut exp = field - comptime!(format.bias());
    let mut mant = TOP | (fraction << comptime!(format.spare() as u64));
    if field == 0i32 {
        exp = ZERO_EXP;
        mant = 0u64;
        if fraction != 0u64 {
            let zeros = leading_zeros(fraction);
            mant = fraction << u64::cast_from(zeros);
            exp = comptime!(format.min_exp() + format.spare() as i32) - i32::cast_from(zeros);
        }
    }
    Soft {
        sign,
        exp,
        mant,
        low: 0u64,
    }
}

/// The encoding of `x`, a rounded value of a narrow format.
#[cube]
pub(crate) fn pack(x: &Soft, #[comptime] format: Format) -> u64 {
    let fraction_bits = comptime!((format.precision - 1) as u64);
    let min_exp = comptime!(format.min_exp());
    let mut bits = 0u64;
    if x.mant != 0u64 {
        if x.exp < min_exp {
            bits = x.mant >> word_shift(comptime!(format.spare() as i32) + min_exp - x.exp);
        } else if x.exp > comptime!(format.bias()) {
            bits = comptime!((1u64 << (format.width - format.precision)) - 1) << fraction_bits;
        } else {
            bits = (u64::cast_from(x.exp + comptime!(format.bias())) << fraction_bits)
                | ((x.mant - TOP) >> comptime!(format.spare() as u64));
        }
    }
    bits | (u64::cast_from(x.sign) << comptime!((format.width - 1) as u64))
}

/// The value of the encoding of words `low` and `high`, the latter read by a wide format only.
#[cube]
pub(crate) fn decode(low: u64, high: u64, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        wide::unpack(low, high, format)
    } else {
        unpack(low, format)
    }
}

/// The value of encoding `at` of those that start at word `base` of `src`.
#[cube]
pub(crate) fn load<W: Int>(src: &[W], base: u32, at: u32, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        let word = base + 2u32 * at;
        wide::unpack(
            u64::cast_from(src[word as usize]),
            u64::cast_from(src[(word + 1u32) as usize]),
            format,
        )
    } else {
        unpack(u64::cast_from(src[(base + at) as usize]), format)
    }
}

/// [`load`] from an output.
#[cube]
pub(crate) fn load_mut<W: Int>(src: &mut [W], base: u32, at: u32, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        let word = base + 2u32 * at;
        wide::unpack(
            u64::cast_from(src[word as usize]),
            u64::cast_from(src[(word + 1u32) as usize]),
            format,
        )
    } else {
        unpack(u64::cast_from(src[(base + at) as usize]), format)
    }
}

/// Writes the encoding of `x`, a rounded value, where [`load`] reads it.
#[cube]
pub(crate) fn store<W: Int>(dst: &mut [W], base: u32, at: u32, x: &Soft, #[comptime] format: Format) {
    if comptime!(format.wide()) {
        let word = base + 2u32 * at;
        let (low, high) = wide::pack(x, format);
        dst[word as usize] = W::cast_from(low);
        dst[(word + 1u32) as usize] = W::cast_from(high);
    } else {
        dst[(base + at) as usize] = W::cast_from(pack(x, format));
    }
}

#[cube]
pub(crate) fn negate_if(x: &Soft, negate: u32) -> Soft {
    Soft {
        sign: x.sign ^ negate,
        exp: x.exp,
        mant: x.mant,
        low: x.low,
    }
}

/// `x * y`.
#[cube]
pub(crate) fn mul(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        wide::mul(x, y, format)
    } else {
        mul_narrow(x, y, format)
    }
}

#[cube]
fn mul_narrow(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
    let (high, low) = mul_wide(x.mant, y.mant);
    let mut mant = high;
    let mut rest = low;
    let mut exp = x.exp + y.exp + 1i32;
    if (high >> 63u64) == 0u64 {
        mant = (high << 1u64) | (low >> 63u64);
        rest = low << 1u64;
        exp -= 1i32;
    }
    round_narrow(x.sign ^ y.sign, exp, mant, rest != 0u64, format)
}

/// `x + y`.
#[cube]
pub(crate) fn add(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        wide::add(x, y, format)
    } else {
        add_narrow(x, y, format)
    }
}

#[cube]
fn add_narrow(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
    let first = x.exp > y.exp || (x.exp == y.exp && x.mant >= y.mant);
    let exp = select(first, x.exp, y.exp);
    let sign = select(first, x.sign, y.sign);
    // One bit of headroom for the carry. The spare bits keep the difference exact enough to round.
    let big = select(first, x.mant, y.mant) >> 1u64;
    let gap = select(first, x.exp - y.exp, y.exp - x.exp);
    let small = shift_right_sticky(select(first, y.mant, x.mant), u32::cast_from(gap) + 1u32);
    let mut sum = big + small;
    if x.sign != y.sign {
        sum = big - small;
    }
    normalize_round_narrow(sign, x.sign & y.sign, exp + 1i32, sum, 0u64, format)
}

/// `x * y + z`, rounded once.
#[cube]
pub(crate) fn mul_add(x: &Soft, y: &Soft, z: &Soft, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        wide::mul_add(x, y, z, format)
    } else {
        mul_add_narrow(x, y, z, format)
    }
}

#[cube]
fn mul_add_narrow(x: &Soft, y: &Soft, z: &Soft, #[comptime] format: Format) -> Soft {
    let (product_high, product_low) = mul_wide(x.mant, y.mant);
    let mut high = product_high;
    let mut low = product_low;
    let mut product_exp = x.exp + y.exp + 1i32;
    if (high >> 63u64) == 0u64 {
        high = (high << 1u64) | (low >> 63u64);
        low <<= 1u64;
        product_exp -= 1i32;
    }
    let product_sign = x.sign ^ y.sign;
    let first = product_exp > z.exp || (product_exp == z.exp && high >= z.mant);
    let exp = select(first, product_exp, z.exp);
    let sign = select(first, product_sign, z.sign);
    let gap = u32::cast_from(select(first, product_exp - z.exp, z.exp - product_exp)) + 1u32;
    let big_high = select(first, high, z.mant);
    let big_low = select(first, low, 0u64);
    let small_high = select(first, z.mant, high);
    let small_low = select(first, 0u64, low);
    // One bit of headroom for the carry: neither operand fills its low word.
    let a_low = (big_low >> 1u64) | (big_high << 63u64);
    let a_high = big_high >> 1u64;
    // `gap` is at least one.
    let mut b_low = shift_right_sticky(small_low, gap);
    let mut b_high = 0u64;
    if gap < 64u32 {
        let by = u64::cast_from(gap);
        b_low |= small_high << (64u64 - by);
        b_high = small_high >> by;
    } else {
        b_low |= shift_right_sticky(small_high, gap - 64u32);
    }
    let mut sum_low = a_low + b_low;
    let mut sum_high = a_high + b_high;
    if product_sign == z.sign {
        if sum_low < a_low {
            sum_high += 1u64;
        }
    } else {
        sum_low = a_low - b_low;
        sum_high = a_high - b_high;
        if a_low < b_low {
            sum_high -= 1u64;
        }
    }
    normalize_round_narrow(sign, product_sign & z.sign, exp + 1i32, sum_high, sum_low, format)
}

/// The nearest value to `(-1)^sign * (high, low) * 2^(exp - 127)`, and `zero_sign` the sign of a zero.
#[cube]
pub(crate) fn normalize_round(sign: u32, zero_sign: u32, exp: i32, high: u64, low: u64, #[comptime] format: Format) -> Soft {
    if comptime!(format.wide()) {
        let words = wide::Words {
            w3: high,
            w2: low,
            w1: 0u64,
            w0: 0u64,
        };
        wide::normalize_round(sign, zero_sign, exp, &words, format)
    } else {
        normalize_round_narrow(sign, zero_sign, exp, high, low, format)
    }
}

#[cube]
fn normalize_round_narrow(sign: u32, zero_sign: u32, exp: i32, high: u64, low: u64, #[comptime] format: Format) -> Soft {
    let mut mant = high;
    let mut rest = low;
    let mut top = exp;
    if mant == 0u64 {
        mant = low;
        rest = 0u64;
        top -= 64i32;
    }
    let mut out_sign = sign;
    if mant == 0u64 {
        out_sign = zero_sign;
    } else {
        let zeros = leading_zeros(mant);
        if zeros != 0u32 {
            let by = u64::cast_from(zeros);
            mant = (mant << by) | (rest >> (64u64 - by));
            rest <<= by;
            top -= i32::cast_from(zeros);
        }
    }
    round_narrow(out_sign, top, mant, rest != 0u64, format)
}

/// The operations of a format whose significand takes two words.
mod wide {
    use super::*;

    /// A 256-bit integer, `w0` its low word.
    #[derive(CubeType, Clone, Copy)]
    pub(crate) struct Words {
        pub(crate) w3: u64,
        pub(crate) w2: u64,
        pub(crate) w1: u64,
        pub(crate) w0: u64,
    }

    /// `x + y + carry` and its carry, for a carry of at most one.
    #[cube]
    fn add_carry(x: u64, y: u64, carry: u64) -> (u64, u64) {
        let partial = x + y;
        let sum = partial + carry;
        (sum, u64::cast_from(partial < x) + u64::cast_from(sum < partial))
    }

    /// The product of two significands.
    #[cube]
    fn product(x: &Soft, y: &Soft) -> Words {
        let (a1, w0) = mul_wide(x.low, y.low);
        let (b2, b1) = mul_wide(x.low, y.mant);
        let (c2, c1) = mul_wide(x.mant, y.low);
        let (d3, d2) = mul_wide(x.mant, y.mant);
        let (partial1, carry1) = add_carry(a1, b1, 0u64);
        let (w1, carry2) = add_carry(partial1, c1, 0u64);
        let (partial2, carry3) = add_carry(d2, b2, carry1);
        let (w2, carry4) = add_carry(partial2, c2, carry2);
        Words {
            w3: d3 + carry3 + carry4,
            w2,
            w1,
            w0,
        }
    }

    /// `x << by`, for `by < 64`.
    #[cube]
    fn shift_left(x: &Words, by: u32) -> Words {
        let by = u64::cast_from(by);
        // Two shifts: none reaches the width of a word.
        let back = 63u64 - by;
        Words {
            w3: (x.w3 << by) | ((x.w2 >> 1u64) >> back),
            w2: (x.w2 << by) | ((x.w1 >> 1u64) >> back),
            w1: (x.w1 << by) | ((x.w0 >> 1u64) >> back),
            w0: x.w0 << by,
        }
    }

    /// `x >> by`, its lowest bit set when a bit is lost.
    #[cube]
    fn shift_right_sticky(x: &Words, by: u32) -> Words {
        let mut w3 = x.w3;
        let mut w2 = x.w2;
        let mut w1 = x.w1;
        let mut w0 = x.w0;
        let mut lost = 0u64;
        let mut left = by;
        for _ in 0..4u32 {
            if left >= 64u32 {
                lost |= w0;
                w0 = w1;
                w1 = w2;
                w2 = w3;
                w3 = 0u64;
                left -= 64u32;
            }
        }
        // Past four words nothing is left.
        let bits = u64::cast_from(left & 63u32);
        let up = 63u64 - bits;
        lost |= (w0 << 1u64) << up;
        w0 = (w0 >> bits) | ((w1 << 1u64) << up);
        w1 = (w1 >> bits) | ((w2 << 1u64) << up);
        w2 = (w2 >> bits) | ((w3 << 1u64) << up);
        w3 >>= bits;
        if lost != 0u64 {
            w0 |= 1u64;
        }
        Words { w3, w2, w1, w0 }
    }

    /// The nearest value to a normalized or zero significand, `sticky` telling that bits below it are set.
    #[cube]
    fn round(sign: u32, exp: i32, high: u64, low: u64, sticky: bool, #[comptime] format: Format) -> Soft {
        let mut drop = comptime!(format.spare() as i32).runtime();
        let min_exp = comptime!(format.min_exp());
        if exp < min_exp {
            drop += min_exp - exp;
        }
        let mut out_high = 0u64;
        let mut out_low = 0u64;
        let mut out_exp = exp;
        if high != 0u64 {
            if drop < 64i32 {
                let unit = 1u64 << u64::cast_from(drop);
                let rest = low & (unit - 1u64);
                let half = unit >> 1u64;
                out_high = high;
                out_low = low - rest;
                if rest > half || (rest == half && (sticky || (low & unit) != 0u64)) {
                    out_low += unit;
                    if out_low == 0u64 {
                        out_high += 1u64;
                    }
                }
            } else if drop < 128i32 {
                let unit = 1u64 << u64::cast_from(drop - 64i32);
                let rest = high & (unit - 1u64);
                // The bit below the unit is the top one of the low word when the unit is one.
                let whole = drop == 64i32;
                let half = select(whole, TOP, unit >> 1u64);
                let top = select(whole, low, rest);
                let tail = !whole && low != 0u64;
                out_high = high - rest;
                if top > half || (top == half && (sticky || tail || (high & unit) != 0u64)) {
                    out_high += unit;
                }
            } else if drop == 128i32 && (high > TOP || low != 0u64 || sticky) {
                // Above half of the smallest value.
                out_high = TOP;
                out_exp += 1i32;
            }
            if out_high == 0u64 && drop < 128i32 {
                out_high = TOP;
                out_exp += 1i32;
            }
        }
        if out_high == 0u64 {
            out_exp = ZERO_EXP;
        }
        Soft {
            sign,
            exp: out_exp,
            mant: out_high,
            low: out_low,
        }
    }

    /// The nearest value to `(-1)^sign * x * 2^(exp - 255)`, and `zero_sign` the sign of a zero.
    #[cube]
    pub(crate) fn normalize_round(sign: u32, zero_sign: u32, exp: i32, x: &Words, #[comptime] format: Format) -> Soft {
        let mut w3 = x.w3;
        let mut w2 = x.w2;
        let mut w1 = x.w1;
        let mut w0 = x.w0;
        let mut top = exp;
        for _ in 0..3u32 {
            if w3 == 0u64 {
                w3 = w2;
                w2 = w1;
                w1 = w0;
                w0 = 0u64;
                top -= 64i32;
            }
        }
        let zeros = leading_zeros(w3);
        // A zero stays one whatever the shift.
        let by = zeros & 63u32;
        let words = shift_left(&Words { w3, w2, w1, w0 }, by);
        round(
            select(w3 == 0u64, zero_sign, sign),
            top - i32::cast_from(by),
            words.w3,
            words.w2,
            (words.w1 | words.w0) != 0u64,
            format,
        )
    }

    /// The value of the encoding of words `low` and `high`.
    #[cube]
    pub(super) fn unpack(low: u64, high: u64, #[comptime] format: Format) -> Soft {
        let fraction_bits = comptime!((format.precision - 65) as u64);
        let spare = comptime!(format.spare() as u64);
        let field =
            i32::cast_from(u32::cast_from(high >> fraction_bits) & comptime!((1u32 << (format.width - format.precision)) - 1));
        let fraction = high & comptime!((1u64 << (format.precision - 65)) - 1);
        let mut exp = field - comptime!(format.bias());
        let mut mant = TOP | (fraction << spare) | (low >> comptime!(64 - format.spare() as u64));
        let mut rest = low << spare;
        if field == 0i32 {
            exp = ZERO_EXP;
            mant = 0u64;
            rest = 0u64;
            if (fraction | low) != 0u64 {
                let small = fraction == 0u64;
                let first = select(small, low, fraction);
                let zeros = leading_zeros(first);
                let by = u64::cast_from(zeros);
                let second = select(small, 0u64, low);
                mant = (first << by) | ((second >> 1u64) >> (63u64 - by));
                rest = second << by;
                exp = comptime!(format.min_exp() + format.spare() as i32) - i32::cast_from(zeros + select(small, 64u32, 0u32));
            }
        }
        Soft {
            sign: u32::cast_from(high >> 63u64),
            exp,
            mant,
            low: rest,
        }
    }

    /// The encoding of `x`, a rounded value, low word first.
    #[cube]
    pub(super) fn pack(x: &Soft, #[comptime] format: Format) -> (u64, u64) {
        let fraction_bits = comptime!((format.precision - 65) as u64);
        let min_exp = comptime!(format.min_exp());
        let mut high = 0u64;
        let mut low = 0u64;
        if x.mant != 0u64 {
            if x.exp > comptime!(format.bias()) {
                high = comptime!((1u64 << (format.width - format.precision)) - 1) << fraction_bits;
            } else {
                let mut mant = x.mant - TOP;
                let mut drop = comptime!(format.spare()).runtime();
                let mut field = x.exp + comptime!(format.bias());
                if x.exp < min_exp {
                    mant = x.mant;
                    drop += u32::cast_from(min_exp - x.exp);
                    field = 0i32;
                }
                let by = u64::cast_from(drop & 63u32);
                if drop < 64u32 {
                    high = mant >> by;
                    low = (x.low >> by) | ((mant << 1u64) << (63u64 - by));
                } else {
                    low = mant >> by;
                }
                high |= u64::cast_from(field) << fraction_bits;
            }
        }
        (low, high | (u64::cast_from(x.sign) << 63u64))
    }

    #[cube]
    pub(super) fn mul(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
        let words = product(x, y);
        let up = 1u32 - u32::cast_from(words.w3 >> 63u64);
        let words = shift_left(&words, up);
        round(
            x.sign ^ y.sign,
            x.exp + y.exp + 1i32 - i32::cast_from(up),
            words.w3,
            words.w2,
            (words.w1 | words.w0) != 0u64,
            format,
        )
    }

    /// Whether `x`, of exponent `x_exp`, has a magnitude of at least that of `y`, by the two top words of each.
    #[cube]
    fn at_least(x_exp: i32, x: &Words, y_exp: i32, y: &Words) -> bool {
        x_exp > y_exp || (x_exp == y_exp && (x.w3 > y.w3 || (x.w3 == y.w3 && x.w2 >= y.w2)))
    }

    /// The sum of the values of signs, exponents and significands `x` and `y`, whose low bits are zero past the
    /// precision of a product.
    #[cube]
    fn sum(x_sign: u32, x_exp: i32, x: &Words, y_sign: u32, y_exp: i32, y: &Words, #[comptime] format: Format) -> Soft {
        let first = at_least(x_exp, x, y_exp, y);
        let big = Words {
            w3: select(first, x.w3, y.w3),
            w2: select(first, x.w2, y.w2),
            w1: select(first, x.w1, y.w1),
            w0: select(first, x.w0, y.w0),
        };
        let small = Words {
            w3: select(first, y.w3, x.w3),
            w2: select(first, y.w2, x.w2),
            w1: select(first, y.w1, x.w1),
            w0: select(first, y.w0, x.w0),
        };
        let gap = u32::cast_from(select(first, x_exp - y_exp, y_exp - x_exp));
        // One bit of headroom for the carry.
        let a = shift_right_sticky(&big, 1u32);
        let b = shift_right_sticky(&small, gap + 1u32);
        // A difference adds the two's complement.
        let flip = u64::cast_from(x_sign ^ y_sign);
        let mask = 0u64 - flip;
        let (out0, carry0) = add_carry(a.w0, b.w0 ^ mask, flip);
        let (out1, carry1) = add_carry(a.w1, b.w1 ^ mask, carry0);
        let (out2, carry2) = add_carry(a.w2, b.w2 ^ mask, carry1);
        let out3 = a.w3 + (b.w3 ^ mask) + carry2;
        normalize_round(
            select(first, x_sign, y_sign),
            x_sign & y_sign,
            select(first, x_exp, y_exp) + 1i32,
            &Words {
                w3: out3,
                w2: out2,
                w1: out1,
                w0: out0,
            },
            format,
        )
    }

    #[cube]
    fn significand(x: &Soft) -> Words {
        Words {
            w3: x.mant,
            w2: x.low,
            w1: 0u64,
            w0: 0u64,
        }
    }

    #[cube]
    pub(super) fn add(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
        sum(x.sign, x.exp, &significand(x), y.sign, y.exp, &significand(y), format)
    }

    #[cube]
    pub(super) fn mul_add(x: &Soft, y: &Soft, z: &Soft, #[comptime] format: Format) -> Soft {
        let words = product(x, y);
        let up = 1u32 - u32::cast_from(words.w3 >> 63u64);
        let words = shift_left(&words, up);
        sum(
            x.sign ^ y.sign,
            x.exp + y.exp + 1i32 - i32::cast_from(up),
            &words,
            z.sign,
            z.exp,
            &significand(z),
            format,
        )
    }
}

#[cfg(all(
    test,
    any(
        feature = "enable-cuda",
        feature = "enable-hip",
        feature = "enable-metal",
        feature = "enable-vulkan",
        feature = "enable-wgpu"
    )
))]
mod tests {
    use poulpy_ckks::{Quad, api::CKKSEncodingScalar};

    use super::*;
    use crate::{
        runtime::{GpuBuf, GpuRuntime, Label, launch},
        tests::Runtime,
    };

    #[cube(launch_unchecked)]
    fn operations(out: &mut [u64], input: &[u64], count: u32, #[comptime] format: Format) {
        let i = ABSOLUTE_POS as u32;
        if i < count {
            let x = load(input, 0u32, 3u32 * i, format);
            let y = load(input, 0u32, 3u32 * i + 1u32, format);
            let z = load(input, 0u32, 3u32 * i + 2u32, format);
            store(out, 0u32, 4u32 * i, &x, format);
            store(out, 0u32, 4u32 * i + 1u32, &mul(&x, &y, format), format);
            store(out, 0u32, 4u32 * i + 2u32, &add(&x, &y, format), format);
            store(out, 0u32, 4u32 * i + 3u32, &mul_add(&x, &y, &z, format), format);
        }
    }

    fn run<RT: GpuRuntime>(input: &[u128], format: Format) -> Vec<u128> {
        let count = input.len() / 3;
        let words = format.words();
        let split = |x: &u128| [*x as u64, (*x >> 64) as u64].into_iter().take(words);
        let input: Vec<u64> = input.iter().flat_map(split).collect();
        let source = GpuBuf::<RT>::from_host(bytemuck::cast_slice(&input));
        let out = GpuBuf::<RT>::uninit(count * words * 32);
        let (source, target) = (source.view().binding().unwrap(), out.view().binding().unwrap());
        launch!(
            RT, Label::BufferFill, count * words * 56, operations, (count, RT::GROUP, RT::GROUP);
            [target => u64, source => u64]; [count as u32]; [format]
        );
        bytemuck::cast_slice::<u8, u64>(&out.to_host())[..4 * count * words]
            .chunks_exact(words)
            .map(|x| x.iter().rev().fold(0, |value, &word| value << 64 | u128::from(word)))
            .collect()
    }

    /// Finite triples: every pair of edge values, then random ones whose exponents meet, whose sums cancel, or which
    /// underflow.
    fn triples(format: Format) -> Vec<u128> {
        let fraction = format.precision - 1;
        let exponents = format.width - format.precision;
        let max_field = (1u128 << exponents) - 1;
        let sign = 1u128 << (format.width - 1);
        let one = (format.bias() as u128) << fraction;
        let mut edges = vec![
            0,
            1,
            2,
            3,
            (1 << fraction) - 1,
            1 << fraction,
            (1 << fraction) + 1,
            one - 1,
            one,
            one + 1,
            one + (1 << fraction),
            (max_field << fraction) - 1,
        ];
        if format.wide() {
            // Around the bound between the words of a significand.
            edges.extend([1 << 63, (1 << 64) - 1, 1 << 64, one + (1 << 64) - 1, one + (1 << 64)]);
        }
        edges.extend(edges.clone().iter().map(|e| e | sign));
        let mut triples = Vec::new();
        for &x in &edges {
            for &y in &edges {
                for &z in &edges {
                    triples.extend([x, y, z]);
                }
            }
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut word = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut next = || u128::from(word()) << 64 | u128::from(word());
        let bias = format.bias() as u128;
        let precision = u128::from(format.precision);
        for round in 0..60_000 {
            let (center, spread) = match round % 4 {
                0 => (bias, 4),
                1 => (bias, 2 * precision + 8),
                2 => (bias / 2, precision + 8),
                _ => (bias, bias / 2),
            };
            let mut value = |center: u128| {
                let field = (center + next() % (2 * spread + 1)).saturating_sub(spread).min(max_field - 1);
                // Short significands make ties.
                let short = next() % 3 == 0;
                let keep = if short { !0 << (fraction / 2 + 1) } else { !0 };
                (next() & sign) | (field << fraction) | (next() & ((1 << fraction) - 1) & keep)
            };
            let (x, y) = (value(center), value(center));
            triples.extend([x, y, value((2 * center).saturating_sub(bias))]);
            // The third operand cancels the product but for its last bits.
            if round % 8 == 0 {
                let flip = next() % 4;
                triples.extend([x, one, x ^ sign ^ flip]);
            }
        }
        triples
    }

    fn fused<F: CKKSEncodingScalar>(x: F, y: F, z: F) -> F {
        x.mul_add(y, z)
    }

    #[test]
    fn operations_match_the_cpu_bit_for_bit() {
        fn check(format: Format, expected: impl Fn(u128, u128, u128) -> [u128; 4]) {
            let input = triples(format);
            let out = run::<Runtime>(&input, format);
            for (i, (inputs, outputs)) in input.chunks_exact(3).zip(out.chunks_exact(4)).enumerate() {
                let [x, y, z] = std::array::from_fn(|j| inputs[j]);
                assert_eq!(outputs, expected(x, y, z), "{format:?}, case {i}: {x:#x} {y:#x} {z:#x}");
            }
        }
        check(Format::F64, |x, y, z| {
            let [x, y, z] = [x, y, z].map(|bits| f64::from_bits(bits as u64));
            [x, x * y, x + y, x.mul_add(y, z)].map(|v| u128::from(v.to_bits()))
        });
        check(Format::F32, |x, y, z| {
            let [x, y, z] = [x, y, z].map(|bits| f32::from_bits(bits as u32));
            [x, x * y, x + y, x.mul_add(y, z)].map(|v| u128::from(v.to_bits()))
        });
        check(Format::F128, |x, y, z| {
            let [x, y, z] = [x, y, z].map(Quad::from_bits);
            [x, x * y, x + y, fused(x, y, z)].map(Quad::to_bits)
        });
    }
}
