//! IEEE 754 binary arithmetic on integers, bit for bit that of the CPU.
//!
//! Metal has no 64-bit float, and a device compiler may contract or reassociate the operations of a native one, so
//! every runtime computes with these. Operations round to nearest, ties to even, with gradual underflow and signed
//! zeros. Between two operations a value stays unpacked, its significand normalized.
//!
//! Infinities and NaNs have no representation: they load as values past the largest finite one, and a result past it
//! is stored as an infinity.

use cubecl::prelude::*;

use crate::runtime::{Cell, Pair, Word};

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

/// What a buffer of floats holds: the encodings of 32 bits, or the words of the wider ones.
#[cube]
pub(crate) trait FloatCell: Cell {
    /// The low and high halves of `x`, the latter zero for a 32-bit integer.
    fn parts(x: Self) -> (u32, u32);
    /// Writes the element of rank `at` from its halves.
    fn put(buffer: &mut [Self], at: usize, low: u32, high: u32);
}

#[cube]
impl FloatCell for u32 {
    fn parts(x: Self) -> (u32, u32) {
        (x, 0u32)
    }

    fn put(buffer: &mut [Self], at: usize, low: u32, _high: u32) {
        buffer[at] = low;
    }
}

#[cube]
impl FloatCell for u64 {
    fn parts(x: Self) -> (u32, u32) {
        (<u64 as Word>::low(x), <u64 as Word>::high(x))
    }

    fn put(buffer: &mut [Self], at: usize, low: u32, high: u32) {
        buffer[at] = <u64 as Word>::join(low, high);
    }
}

#[cube]
impl FloatCell for Pair {
    fn parts(x: Self) -> (u32, u32) {
        (<Pair as Word>::low(x), <Pair as Word>::high(x))
    }

    fn put(buffer: &mut [Self], at: usize, low: u32, high: u32) {
        buffer[at] = <Pair as Word>::join(low, high);
    }
}

/// The word `value`.
#[cube]
pub(crate) fn literal<W: Word>(#[comptime] value: u64) -> W {
    W::join(comptime!(value as u32).runtime(), comptime!((value >> 32) as u32).runtime())
}

/// `2^63`.
#[cube]
pub(crate) fn high_bit<W: Word>() -> W {
    W::join(0u32, 0x8000_0000u32)
}

/// Exponent of a zero, below that of every product.
const ZERO_EXP: i32 = -(1 << 20);

/// The value `(-1)^sign * (mant + low * 2^-64) * 2^(exp - 63)`. The top bit of `mant` is set, except for a zero, whose
/// exponent is [`ZERO_EXP`]. Only a wide format has a non-zero `low`.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct Soft<W: Word> {
    pub(crate) sign: u32,
    pub(crate) exp: i32,
    pub(crate) mant: W,
    pub(crate) low: W,
}

/// `2^exp`.
#[cube]
pub(crate) fn power_of_two<W: Word>(exp: i32) -> Soft<W> {
    Soft::<W> {
        sign: 0u32,
        exp,
        mant: high_bit::<W>(),
        low: W::of(0u32),
    }
}

#[cube]
pub(crate) fn zero<W: Word>() -> Soft<W> {
    Soft::<W> {
        sign: 0u32,
        exp: ZERO_EXP,
        mant: W::of(0u32),
        low: W::of(0u32),
    }
}

#[cube]
pub(crate) fn choose<W: Word>(first: bool, x: &Soft<W>, y: &Soft<W>) -> Soft<W> {
    Soft::<W> {
        sign: select(first, x.sign, y.sign),
        exp: select(first, x.exp, y.exp),
        mant: W::pick(first, x.mant, y.mant),
        low: W::pick(first, x.low, y.low),
    }
}

#[cube]
fn leading_zeros<W: Word>(x: W) -> u32 {
    let high = W::high(x);
    let mut zeros = high.leading_zeros();
    if high == 0u32 {
        zeros = 32u32 + W::low(x).leading_zeros();
    }
    zeros
}

/// `x >> by`, its lowest bit set when a bit is lost.
#[cube]
fn shift_right_sticky<W: Word>(x: W, by: u32) -> W {
    let mut out = W::of(0u32);
    let mut lost = x;
    if by < 64u32 {
        out = W::right(x, by);
        lost = x - W::left(out, by);
    }
    if lost != W::of(0u32) {
        out |= W::of(1u32);
    }
    out
}

/// The nearest value to a normalized or zero significand, `sticky` telling that bits below it are set.
#[cube]
fn round_narrow<W: Word>(sign: u32, exp: i32, mant: W, sticky: bool, #[comptime] format: Format) -> Soft<W> {
    let mut drop = comptime!(format.spare() as i32).runtime();
    let min_exp = comptime!(format.min_exp());
    if exp < min_exp {
        drop += min_exp - exp;
    }
    let mut out = W::of(0u32);
    let mut out_exp = exp;
    if mant != W::of(0u32) {
        if drop < 64i32 {
            let unit = W::left(W::of(1u32), u32::cast_from(drop) & 63u32);
            let rest = mant & (unit - W::of(1u32));
            let half = W::right(unit, 1u32);
            out = mant - rest;
            if rest > half || (rest == half && (sticky || (mant & unit) != W::of(0u32))) {
                out += unit;
                if out == W::of(0u32) {
                    out = high_bit::<W>();
                    out_exp += 1i32;
                }
            }
        } else if drop == 64i32 && (mant > high_bit::<W>() || sticky) {
            // Above half of the smallest value.
            out = high_bit::<W>();
            out_exp += 1i32;
        }
    }
    if out == W::of(0u32) {
        out_exp = ZERO_EXP;
    }
    Soft::<W> {
        sign,
        exp: out_exp,
        mant: out,
        low: W::of(0u32),
    }
}

/// The value of the encoding `bits` of a narrow format.
#[cube]
pub(crate) fn unpack<W: Word>(bits: W, #[comptime] format: Format) -> Soft<W> {
    let fraction_bits = comptime!(format.precision - 1);
    let sign = W::low(W::right(bits, comptime!(format.width - 1)));
    let field =
        i32::cast_from(W::low(W::right(bits, fraction_bits)) & comptime!((1u32 << (format.width - format.precision)) - 1));
    let fraction = bits & literal::<W>(comptime!((1u64 << (format.precision - 1)) - 1));
    let mut exp = field - comptime!(format.bias());
    let mut mant = high_bit::<W>() | W::left(fraction, comptime!(format.spare()));
    if field == 0i32 {
        exp = ZERO_EXP;
        mant = W::of(0u32);
        if fraction != W::of(0u32) {
            let zeros = leading_zeros::<W>(fraction);
            mant = W::left(fraction, zeros);
            exp = comptime!(format.min_exp() + format.spare() as i32) - i32::cast_from(zeros);
        }
    }
    Soft::<W> {
        sign,
        exp,
        mant,
        low: W::of(0u32),
    }
}

/// The encoding of `x`, a rounded value of a narrow format.
#[cube]
pub(crate) fn pack<W: Word>(x: &Soft<W>, #[comptime] format: Format) -> W {
    let fraction_bits = comptime!(format.precision - 1);
    let min_exp = comptime!(format.min_exp());
    let mut bits = W::of(0u32);
    if x.mant != W::of(0u32) {
        if x.exp < min_exp {
            bits = W::right(
                x.mant,
                u32::cast_from(comptime!(format.spare() as i32) + min_exp - x.exp) & 63u32,
            );
        } else if x.exp > comptime!(format.bias()) {
            bits = literal::<W>(comptime!(
                ((1u64 << (format.width - format.precision)) - 1) << (format.precision - 1)
            ));
        } else {
            bits = W::left(W::of(u32::cast_from(x.exp + comptime!(format.bias()))), fraction_bits)
                | W::right(x.mant - high_bit::<W>(), comptime!(format.spare()));
        }
    }
    bits | W::left(W::of(x.sign), comptime!(format.width - 1))
}

/// The value of the encoding of words `low` and `high`, the latter read by a wide format only.
#[cube]
pub(crate) fn decode<W: Word>(low: W, high: W, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        wide::unpack::<W>(low, high, format)
    } else {
        unpack::<W>(low, format)
    }
}

/// The value of encoding `at` of those that start at word `base` of `src`.
#[cube]
pub(crate) fn load<C: FloatCell, W: Word>(src: &[C], base: u32, at: u32, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        let word = (base + 2u32 * at) as usize;
        wide::unpack::<W>(widen::<C, W>(src[word]), widen::<C, W>(src[word + 1]), format)
    } else {
        unpack::<W>(widen::<C, W>(src[(base + at) as usize]), format)
    }
}

/// [`load`] from an output.
#[cube]
pub(crate) fn load_mut<C: FloatCell, W: Word>(src: &mut [C], base: u32, at: u32, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        let word = (base + 2u32 * at) as usize;
        wide::unpack::<W>(widen::<C, W>(src[word]), widen::<C, W>(src[word + 1]), format)
    } else {
        unpack::<W>(widen::<C, W>(src[(base + at) as usize]), format)
    }
}

/// The word of the bits of `x`.
#[cube]
fn widen<C: FloatCell, W: Word>(x: C) -> W {
    let (low, high) = C::parts(x);
    W::join(low, high)
}

/// Writes the encoding of `x`, a rounded value, where [`load`] reads it.
#[cube]
pub(crate) fn store<C: FloatCell, W: Word>(dst: &mut [C], base: u32, at: u32, x: &Soft<W>, #[comptime] format: Format) {
    if comptime!(format.wide()) {
        let word = (base + 2u32 * at) as usize;
        let (low, high) = wide::pack(x, format);
        C::put(dst, word, W::low(low), W::high(low));
        C::put(dst, word + 1, W::low(high), W::high(high));
    } else {
        let bits = pack(x, format);
        C::put(dst, (base + at) as usize, W::low(bits), W::high(bits));
    }
}

/// The opposite of the 128-bit integer of words `low` and `high`.
#[cube]
pub(crate) fn negate<W: Word>(low: W, high: W) -> (W, W) {
    (
        W::of(0u32) - low,
        W::of(0u32) - high - W::of(u32::cast_from(low != W::of(0u32))),
    )
}

#[cube]
pub(crate) fn negate_if<W: Word>(x: &Soft<W>, negate: u32) -> Soft<W> {
    Soft::<W> {
        sign: x.sign ^ negate,
        exp: x.exp,
        mant: x.mant,
        low: x.low,
    }
}

/// `x * y`.
#[cube]
pub(crate) fn mul<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        wide::mul(x, y, format)
    } else {
        mul_narrow(x, y, format)
    }
}

#[cube]
fn mul_narrow<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    let (high, low) = (W::times_high(x.mant, y.mant), W::times(x.mant, y.mant));
    let mut mant = high;
    let mut rest = low;
    let mut exp = x.exp + y.exp + 1i32;
    if W::high(high) >> 31u32 == 0u32 {
        mant = W::left(high, 1u32) | W::right(low, 63u32);
        rest = W::left(low, 1u32);
        exp -= 1i32;
    }
    round_narrow(x.sign ^ y.sign, exp, mant, rest != W::of(0u32), format)
}

/// `x + y`.
#[cube]
pub(crate) fn add<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        wide::add(x, y, format)
    } else {
        add_narrow(x, y, format)
    }
}

#[cube]
fn add_narrow<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    let first = x.exp > y.exp || (x.exp == y.exp && x.mant >= y.mant);
    let exp = select(first, x.exp, y.exp);
    let sign = select(first, x.sign, y.sign);
    // One bit of headroom for the carry. The spare bits keep the difference exact enough to round.
    let big = W::right(W::pick(first, x.mant, y.mant), 1u32);
    let gap = select(first, x.exp - y.exp, y.exp - x.exp);
    let small = shift_right_sticky::<W>(W::pick(first, y.mant, x.mant), u32::cast_from(gap) + 1u32);
    let mut sum = big + small;
    if x.sign != y.sign {
        sum = big - small;
    }
    normalize_round_narrow::<W>(sign, x.sign & y.sign, exp + 1i32, sum, W::of(0u32), format)
}

/// `x * y + z`, rounded once.
#[cube]
pub(crate) fn mul_add<W: Word>(x: &Soft<W>, y: &Soft<W>, z: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    if comptime!(format.wide()) {
        wide::mul_add(x, y, z, format)
    } else {
        mul_add_narrow(x, y, z, format)
    }
}

#[cube]
fn mul_add_narrow<W: Word>(x: &Soft<W>, y: &Soft<W>, z: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
    let (product_high, product_low) = (W::times_high(x.mant, y.mant), W::times(x.mant, y.mant));
    let mut high = product_high;
    let mut low = product_low;
    let mut product_exp = x.exp + y.exp + 1i32;
    if W::high(high) >> 31u32 == 0u32 {
        high = W::left(high, 1u32) | W::right(low, 63u32);
        low = W::left(low, 1u32);
        product_exp -= 1i32;
    }
    let product_sign = x.sign ^ y.sign;
    let first = product_exp > z.exp || (product_exp == z.exp && high >= z.mant);
    let exp = select(first, product_exp, z.exp);
    let sign = select(first, product_sign, z.sign);
    let gap = u32::cast_from(select(first, product_exp - z.exp, z.exp - product_exp)) + 1u32;
    let big_high = W::pick(first, high, z.mant);
    let big_low = W::pick(first, low, W::of(0u32));
    let small_high = W::pick(first, z.mant, high);
    let small_low = W::pick(first, W::of(0u32), low);
    // One bit of headroom for the carry: neither operand fills its low word.
    let a_low = W::right(big_low, 1u32) | W::left(big_high, 63u32);
    let a_high = W::right(big_high, 1u32);
    // `gap` is at least one.
    let mut b_low = shift_right_sticky::<W>(small_low, gap);
    let mut b_high = W::of(0u32);
    if gap < 64u32 {
        b_low |= W::left(small_high, 64u32 - gap);
        b_high = W::right(small_high, gap);
    } else {
        b_low |= shift_right_sticky::<W>(small_high, gap - 64u32);
    }
    let mut sum_low = a_low + b_low;
    let mut sum_high = a_high + b_high;
    if product_sign == z.sign {
        if sum_low < a_low {
            sum_high += W::of(1u32);
        }
    } else {
        sum_low = a_low - b_low;
        sum_high = a_high - b_high;
        if a_low < b_low {
            sum_high -= W::of(1u32);
        }
    }
    normalize_round_narrow::<W>(sign, product_sign & z.sign, exp + 1i32, sum_high, sum_low, format)
}

/// The nearest value to `(-1)^sign * (high, low) * 2^(exp - 127)`, and `zero_sign` the sign of a zero.
#[cube]
pub(crate) fn normalize_round<W: Word>(
    sign: u32,
    zero_sign: u32,
    exp: i32,
    high: W,
    low: W,
    #[comptime] format: Format,
) -> Soft<W> {
    if comptime!(format.wide()) {
        let words = wide::Words::<W> {
            w3: high,
            w2: low,
            w1: W::of(0u32),
            w0: W::of(0u32),
        };
        wide::normalize_round::<W>(sign, zero_sign, exp, &words, format)
    } else {
        normalize_round_narrow::<W>(sign, zero_sign, exp, high, low, format)
    }
}

#[cube]
fn normalize_round_narrow<W: Word>(sign: u32, zero_sign: u32, exp: i32, high: W, low: W, #[comptime] format: Format) -> Soft<W> {
    let mut mant = high;
    let mut rest = low;
    let mut top = exp;
    if mant == W::of(0u32) {
        mant = low;
        rest = W::of(0u32);
        top -= 64i32;
    }
    let mut out_sign = sign;
    if mant == W::of(0u32) {
        out_sign = zero_sign;
    } else {
        let zeros = leading_zeros::<W>(mant);
        if zeros != 0u32 {
            mant = W::left(mant, zeros) | W::right(rest, 64u32 - zeros);
            rest = W::left(rest, zeros);
            top -= i32::cast_from(zeros);
        }
    }
    round_narrow(out_sign, top, mant, rest != W::of(0u32), format)
}

/// The operations of a format whose significand takes two words.
mod wide {
    use super::*;

    /// A 256-bit integer, `w0` its low word.
    #[derive(CubeType, Clone, Copy)]
    pub(crate) struct Words<W: Word> {
        pub(crate) w3: W,
        pub(crate) w2: W,
        pub(crate) w1: W,
        pub(crate) w0: W,
    }

    /// `x + y + carry` and its carry, for a carry of at most one.
    #[cube]
    fn add_carry<W: Word>(x: W, y: W, carry: W) -> (W, W) {
        let partial = x + y;
        let sum = partial + carry;
        (sum, W::of(u32::cast_from(partial < x) + u32::cast_from(sum < partial)))
    }

    /// The product of two significands.
    #[cube]
    fn product<W: Word>(x: &Soft<W>, y: &Soft<W>) -> Words<W> {
        let (a1, w0) = (W::times_high(x.low, y.low), W::times(x.low, y.low));
        let (b2, b1) = (W::times_high(x.low, y.mant), W::times(x.low, y.mant));
        let (c2, c1) = (W::times_high(x.mant, y.low), W::times(x.mant, y.low));
        let (d3, d2) = (W::times_high(x.mant, y.mant), W::times(x.mant, y.mant));
        let (partial1, carry1) = add_carry::<W>(a1, b1, W::of(0u32));
        let (w1, carry2) = add_carry::<W>(partial1, c1, W::of(0u32));
        let (partial2, carry3) = add_carry::<W>(d2, b2, carry1);
        let (w2, carry4) = add_carry::<W>(partial2, c2, carry2);
        Words::<W> {
            w3: d3 + carry3 + carry4,
            w2,
            w1,
            w0,
        }
    }

    /// `x << by`, for `by < 64`.
    #[cube]
    fn shift_left<W: Word>(x: &Words<W>, by: u32) -> Words<W> {
        // Two shifts: none reaches the width of a word.
        let back = 63u32 - by;
        Words::<W> {
            w3: W::left(x.w3, by) | W::right(W::right(x.w2, 1u32), back),
            w2: W::left(x.w2, by) | W::right(W::right(x.w1, 1u32), back),
            w1: W::left(x.w1, by) | W::right(W::right(x.w0, 1u32), back),
            w0: W::left(x.w0, by),
        }
    }

    /// `x >> by`, its lowest bit set when a bit is lost.
    #[cube]
    fn shift_right_sticky<W: Word>(x: &Words<W>, by: u32) -> Words<W> {
        let mut w3 = x.w3;
        let mut w2 = x.w2;
        let mut w1 = x.w1;
        let mut w0 = x.w0;
        let mut lost = W::of(0u32);
        let mut left = by;
        for _ in 0..4u32 {
            if left >= 64u32 {
                lost |= w0;
                w0 = w1;
                w1 = w2;
                w2 = w3;
                w3 = W::of(0u32);
                left -= 64u32;
            }
        }
        // Past four words nothing is left.
        let bits = left & 63u32;
        let up = 63u32 - bits;
        lost |= W::left(W::left(w0, 1u32), up);
        w0 = W::right(w0, bits) | W::left(W::left(w1, 1u32), up);
        w1 = W::right(w1, bits) | W::left(W::left(w2, 1u32), up);
        w2 = W::right(w2, bits) | W::left(W::left(w3, 1u32), up);
        w3 = W::right(w3, bits);
        if lost != W::of(0u32) {
            w0 |= W::of(1u32);
        }
        Words::<W> { w3, w2, w1, w0 }
    }

    /// The nearest value to a normalized or zero significand, `sticky` telling that bits below it are set.
    #[cube]
    fn round<W: Word>(sign: u32, exp: i32, high: W, low: W, sticky: bool, #[comptime] format: Format) -> Soft<W> {
        let mut drop = comptime!(format.spare() as i32).runtime();
        let min_exp = comptime!(format.min_exp());
        if exp < min_exp {
            drop += min_exp - exp;
        }
        let mut out_high = W::of(0u32);
        let mut out_low = W::of(0u32);
        let mut out_exp = exp;
        if high != W::of(0u32) {
            if drop < 64i32 {
                let unit = W::left(W::of(1u32), u32::cast_from(drop));
                let rest = low & (unit - W::of(1u32));
                let half = W::right(unit, 1u32);
                out_high = high;
                out_low = low - rest;
                if rest > half || (rest == half && (sticky || (low & unit) != W::of(0u32))) {
                    out_low += unit;
                    if out_low == W::of(0u32) {
                        out_high += W::of(1u32);
                    }
                }
            } else if drop < 128i32 {
                let unit = W::left(W::of(1u32), u32::cast_from(drop - 64i32));
                let rest = high & (unit - W::of(1u32));
                // The bit below the unit is the top one of the low word when the unit is one.
                let whole = drop == 64i32;
                let half = W::pick(whole, high_bit::<W>(), W::right(unit, 1u32));
                let top = W::pick(whole, low, rest);
                let tail = !whole && low != W::of(0u32);
                out_high = high - rest;
                if top > half || (top == half && (sticky || tail || (high & unit) != W::of(0u32))) {
                    out_high += unit;
                }
            } else if drop == 128i32 && (high > high_bit::<W>() || low != W::of(0u32) || sticky) {
                // Above half of the smallest value.
                out_high = high_bit::<W>();
                out_exp += 1i32;
            }
            if out_high == W::of(0u32) && drop < 128i32 {
                out_high = high_bit::<W>();
                out_exp += 1i32;
            }
        }
        if out_high == W::of(0u32) {
            out_exp = ZERO_EXP;
        }
        Soft::<W> {
            sign,
            exp: out_exp,
            mant: out_high,
            low: out_low,
        }
    }

    /// The nearest value to `(-1)^sign * x * 2^(exp - 255)`, and `zero_sign` the sign of a zero.
    #[cube]
    pub(crate) fn normalize_round<W: Word>(
        sign: u32,
        zero_sign: u32,
        exp: i32,
        x: &Words<W>,
        #[comptime] format: Format,
    ) -> Soft<W> {
        let mut w3 = x.w3;
        let mut w2 = x.w2;
        let mut w1 = x.w1;
        let mut w0 = x.w0;
        let mut top = exp;
        for _ in 0..3u32 {
            if w3 == W::of(0u32) {
                w3 = w2;
                w2 = w1;
                w1 = w0;
                w0 = W::of(0u32);
                top -= 64i32;
            }
        }
        let zeros = leading_zeros::<W>(w3);
        // A zero stays one whatever the shift.
        let by = zeros & 63u32;
        let words = shift_left(&Words::<W> { w3, w2, w1, w0 }, by);
        round::<W>(
            select(w3 == W::of(0u32), zero_sign, sign),
            top - i32::cast_from(by),
            words.w3,
            words.w2,
            (words.w1 | words.w0) != W::of(0u32),
            format,
        )
    }

    /// The value of the encoding of words `low` and `high`.
    #[cube]
    pub(super) fn unpack<W: Word>(low: W, high: W, #[comptime] format: Format) -> Soft<W> {
        let fraction_bits = comptime!(format.precision - 65);
        let spare = comptime!(format.spare());
        let field =
            i32::cast_from(W::low(W::right(high, fraction_bits)) & comptime!((1u32 << (format.width - format.precision)) - 1));
        let fraction = high & literal::<W>(comptime!((1u64 << (format.precision - 65)) - 1));
        let mut exp = field - comptime!(format.bias());
        let mut mant = high_bit::<W>() | W::left(fraction, spare) | W::right(low, comptime!(64 - format.spare()));
        let mut rest = W::left(low, spare);
        if field == 0i32 {
            exp = ZERO_EXP;
            mant = W::of(0u32);
            rest = W::of(0u32);
            if (fraction | low) != W::of(0u32) {
                let small = fraction == W::of(0u32);
                let first = W::pick(small, low, fraction);
                let zeros = leading_zeros::<W>(first);
                let second = W::pick(small, W::of(0u32), low);
                mant = W::left(first, zeros) | W::right(W::right(second, 1u32), 63u32 - zeros);
                rest = W::left(second, zeros);
                exp = comptime!(format.min_exp() + format.spare() as i32) - i32::cast_from(zeros + select(small, 64u32, 0u32));
            }
        }
        Soft::<W> {
            sign: W::high(high) >> 31u32,
            exp,
            mant,
            low: rest,
        }
    }

    /// The encoding of `x`, a rounded value, low word first.
    #[cube]
    pub(super) fn pack<W: Word>(x: &Soft<W>, #[comptime] format: Format) -> (W, W) {
        let fraction_bits = comptime!(format.precision - 65);
        let min_exp = comptime!(format.min_exp());
        let mut high = W::of(0u32);
        let mut low = W::of(0u32);
        if x.mant != W::of(0u32) {
            if x.exp > comptime!(format.bias()) {
                high = literal::<W>(comptime!(
                    ((1u64 << (format.width - format.precision)) - 1) << (format.precision - 65)
                ));
            } else {
                let mut mant = x.mant - high_bit::<W>();
                let mut drop = comptime!(format.spare()).runtime();
                let mut field = x.exp + comptime!(format.bias());
                if x.exp < min_exp {
                    mant = x.mant;
                    drop += u32::cast_from(min_exp - x.exp);
                    field = 0i32;
                }
                let by = drop & 63u32;
                if drop < 64u32 {
                    high = W::right(mant, by);
                    low = W::right(x.low, by) | W::left(W::left(mant, 1u32), 63u32 - by);
                } else {
                    low = W::right(mant, by);
                }
                high |= W::left(W::of(u32::cast_from(field)), fraction_bits);
            }
        }
        (low, high | W::left(W::of(x.sign), 63u32))
    }

    #[cube]
    pub(super) fn mul<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
        let words = product(x, y);
        let up = 1u32 - (W::high(words.w3) >> 31u32);
        let words = shift_left(&words, up);
        round::<W>(
            x.sign ^ y.sign,
            x.exp + y.exp + 1i32 - i32::cast_from(up),
            words.w3,
            words.w2,
            (words.w1 | words.w0) != W::of(0u32),
            format,
        )
    }

    /// Whether `x`, of exponent `x_exp`, has a magnitude of at least that of `y`, by the two top words of each.
    #[cube]
    fn at_least<W: Word>(x_exp: i32, x: &Words<W>, y_exp: i32, y: &Words<W>) -> bool {
        x_exp > y_exp || (x_exp == y_exp && (x.w3 > y.w3 || (x.w3 == y.w3 && x.w2 >= y.w2)))
    }

    /// The sum of the values of signs, exponents and significands `x` and `y`, whose low bits are zero past the
    /// precision of a product.
    #[cube]
    fn sum<W: Word>(
        x_sign: u32,
        x_exp: i32,
        x: &Words<W>,
        y_sign: u32,
        y_exp: i32,
        y: &Words<W>,
        #[comptime] format: Format,
    ) -> Soft<W> {
        let first = at_least(x_exp, x, y_exp, y);
        let big = Words::<W> {
            w3: W::pick(first, x.w3, y.w3),
            w2: W::pick(first, x.w2, y.w2),
            w1: W::pick(first, x.w1, y.w1),
            w0: W::pick(first, x.w0, y.w0),
        };
        let small = Words::<W> {
            w3: W::pick(first, y.w3, x.w3),
            w2: W::pick(first, y.w2, x.w2),
            w1: W::pick(first, y.w1, x.w1),
            w0: W::pick(first, y.w0, x.w0),
        };
        let gap = u32::cast_from(select(first, x_exp - y_exp, y_exp - x_exp));
        // One bit of headroom for the carry.
        let a = shift_right_sticky::<W>(&big, 1u32);
        let b = shift_right_sticky::<W>(&small, gap + 1u32);
        // A difference adds the two's complement.
        let flip = W::of(x_sign ^ y_sign);
        let mask = W::of(0u32) - flip;
        let (out0, carry0) = add_carry::<W>(a.w0, b.w0 ^ mask, flip);
        let (out1, carry1) = add_carry::<W>(a.w1, b.w1 ^ mask, carry0);
        let (out2, carry2) = add_carry::<W>(a.w2, b.w2 ^ mask, carry1);
        let out3 = a.w3 + (b.w3 ^ mask) + carry2;
        normalize_round::<W>(
            select(first, x_sign, y_sign),
            x_sign & y_sign,
            select(first, x_exp, y_exp) + 1i32,
            &Words::<W> {
                w3: out3,
                w2: out2,
                w1: out1,
                w0: out0,
            },
            format,
        )
    }

    #[cube]
    fn significand<W: Word>(x: &Soft<W>) -> Words<W> {
        Words::<W> {
            w3: x.mant,
            w2: x.low,
            w1: W::of(0u32),
            w0: W::of(0u32),
        }
    }

    #[cube]
    pub(super) fn add<W: Word>(x: &Soft<W>, y: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
        sum(x.sign, x.exp, &significand(x), y.sign, y.exp, &significand(y), format)
    }

    #[cube]
    pub(super) fn mul_add<W: Word>(x: &Soft<W>, y: &Soft<W>, z: &Soft<W>, #[comptime] format: Format) -> Soft<W> {
        let words = product(x, y);
        let up = 1u32 - (W::high(words.w3) >> 31u32);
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
    not(target_family = "wasm"),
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
        runtime::{GpuBuf, GpuRuntime, Label, RuntimeDevice, launch},
        tests::Runtime,
    };

    #[cube(launch_unchecked)]
    fn operations<C: FloatCell, W: Word>(out: &mut [C], input: &[C], count: u32, #[comptime] format: Format) {
        let i = ABSOLUTE_POS as u32;
        if i < count {
            let x = load::<C, W>(input, 0u32, 3u32 * i, format);
            let y = load::<C, W>(input, 0u32, 3u32 * i + 1u32, format);
            let z = load::<C, W>(input, 0u32, 3u32 * i + 2u32, format);
            store(out, 0u32, 4u32 * i, &x, format);
            store(out, 0u32, 4u32 * i + 1u32, &mul(&x, &y, format), format);
            store(out, 0u32, 4u32 * i + 2u32, &add(&x, &y, format), format);
            store(out, 0u32, 4u32 * i + 3u32, &mul_add(&x, &y, &z, format), format);
        }
    }

    fn run<RT: GpuRuntime, C: FloatCell, W: Word>(input: &[u128], format: Format) -> Vec<u128> {
        let count = input.len() / 3;
        let bytes = format.bytes();
        let input: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes().into_iter().take(bytes)).collect();
        let source = GpuBuf::<RT>::from_host(&input);
        let out = GpuBuf::<RT>::uninit(4 * count * bytes);
        let (source, target) = (source.view().binding().unwrap(), out.view().binding().unwrap());
        launch!(
            RT, Label::BufferFill, 7 * count * bytes, operations::<C, W>, (count, RT::GROUP, RT::GROUP);
            [target => C, source => C]; [count as u32]; [format]
        );
        out.to_host()[..4 * count * bytes]
            .chunks_exact(bytes)
            .map(|x| x.iter().rev().fold(0, |value, &byte| value << 8 | u128::from(byte)))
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

    /// The operations of every format on words `W`.
    fn matches_the_cpu<W: Word + FloatCell>(name: &str) {
        fn check<C: FloatCell, W: Word>(name: &str, format: Format, expected: impl Fn(u128, u128, u128) -> [u128; 4]) {
            let input = triples(format);
            let out = run::<Runtime, C, W>(&input, format);
            for (i, (inputs, outputs)) in input.chunks_exact(3).zip(out.chunks_exact(4)).enumerate() {
                let [x, y, z] = std::array::from_fn(|j| inputs[j]);
                assert_eq!(
                    outputs,
                    expected(x, y, z),
                    "{name}, {format:?}, case {i}: {x:#x} {y:#x} {z:#x}"
                );
            }
        }
        check::<W, W>(name, Format::F64, |x, y, z| {
            let [x, y, z] = [x, y, z].map(|bits| f64::from_bits(bits as u64));
            [x, x * y, x + y, x.mul_add(y, z)].map(|v| u128::from(v.to_bits()))
        });
        check::<u32, W>(name, Format::F32, |x, y, z| {
            let [x, y, z] = [x, y, z].map(|bits| f32::from_bits(bits as u32));
            [x, x * y, x + y, x.mul_add(y, z)].map(|v| u128::from(v.to_bits()))
        });
        check::<W, W>(name, Format::F128, |x, y, z| {
            let [x, y, z] = [x, y, z].map(Quad::from_bits);
            [x, x * y, x + y, fused(x, y, z)].map(Quad::to_bits)
        });
    }

    #[test]
    fn operations_match_the_cpu_bit_for_bit() {
        matches_the_cpu::<Pair>("Pair");
        if Runtime::native_words() {
            matches_the_cpu::<u64>("u64");
        }
    }
}
