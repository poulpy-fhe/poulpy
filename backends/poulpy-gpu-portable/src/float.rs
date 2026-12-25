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

    /// The exponent of the largest finite value, which is also the bias.
    pub(crate) const fn bias(self) -> i32 {
        (1 << (self.width - self.precision - 1)) - 1
    }

    /// The exponent of the smallest normal value.
    const fn min_exp(self) -> i32 {
        1 - self.bias()
    }

    /// The bits a 64-bit significand holds past the precision.
    const fn spare(self) -> u32 {
        64 - self.precision
    }
}

pub(crate) const TOP: u64 = 1 << 63;

/// Exponent of a zero, below that of every product.
const ZERO_EXP: i32 = -(1 << 20);

/// The value `(-1)^sign * mant * 2^(exp - 63)`. The top bit of `mant` is set, except for a zero, whose exponent is
/// [`ZERO_EXP`].
#[derive(CubeType, Clone, Copy)]
pub(crate) struct Soft {
    pub(crate) sign: u32,
    pub(crate) exp: i32,
    pub(crate) mant: u64,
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

/// The nearest value to a normalized or zero significand, `sticky` telling that bits below it are set.
#[cube]
fn round(sign: u32, exp: i32, mant: u64, sticky: bool, #[comptime] format: Format) -> Soft {
    let mut drop = comptime!(format.spare() as i32).runtime();
    let min_exp = comptime!(format.min_exp());
    if exp < min_exp {
        drop += min_exp - exp;
    }
    let mut out = 0u64;
    let mut out_exp = exp;
    if mant != 0u64 {
        if drop < 64i32 {
            let unit = 1u64 << u64::cast_from(drop);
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
    }
}

/// The value of the encoding `bits`.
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
    Soft { sign, exp, mant }
}

/// The encoding of `x`, a rounded value.
#[cube]
pub(crate) fn pack(x: &Soft, #[comptime] format: Format) -> u64 {
    let fraction_bits = comptime!((format.precision - 1) as u64);
    let min_exp = comptime!(format.min_exp());
    let mut bits = 0u64;
    if x.mant != 0u64 {
        if x.exp < min_exp {
            bits = x.mant >> u64::cast_from(comptime!(format.spare() as i32) + min_exp - x.exp);
        } else if x.exp > comptime!(format.bias()) {
            bits = comptime!((1u64 << (format.width - format.precision)) - 1) << fraction_bits;
        } else {
            bits = (u64::cast_from(x.exp + comptime!(format.bias())) << fraction_bits)
                | ((x.mant - TOP) >> comptime!(format.spare() as u64));
        }
    }
    bits | (u64::cast_from(x.sign) << comptime!((format.width - 1) as u64))
}

#[cube]
pub(crate) fn negate_if(x: &Soft, negate: u32) -> Soft {
    Soft {
        sign: x.sign ^ negate,
        exp: x.exp,
        mant: x.mant,
    }
}

/// `x * y`.
#[cube]
pub(crate) fn mul(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
    let (high, low) = mul_wide(x.mant, y.mant);
    let mut mant = high;
    let mut rest = low;
    let mut exp = x.exp + y.exp + 1i32;
    if (high >> 63u64) == 0u64 {
        mant = (high << 1u64) | (low >> 63u64);
        rest = low << 1u64;
        exp -= 1i32;
    }
    round(x.sign ^ y.sign, exp, mant, rest != 0u64, format)
}

/// `x + y`.
#[cube]
pub(crate) fn add(x: &Soft, y: &Soft, #[comptime] format: Format) -> Soft {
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
    normalize_round(sign, x.sign & y.sign, exp + 1i32, sum, 0u64, format)
}

/// `x * y + z`, rounded once.
#[cube]
pub(crate) fn mul_add(x: &Soft, y: &Soft, z: &Soft, #[comptime] format: Format) -> Soft {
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
    normalize_round(sign, product_sign & z.sign, exp + 1i32, sum_high, sum_low, format)
}

/// The nearest value to `(-1)^sign * (high, low) * 2^(exp - 127)`, and `zero_sign` the sign of a zero.
#[cube]
pub(crate) fn normalize_round(sign: u32, zero_sign: u32, exp: i32, high: u64, low: u64, #[comptime] format: Format) -> Soft {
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
    round(out_sign, top, mant, rest != 0u64, format)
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
    use super::*;
    use crate::{
        runtime::{GpuBuf, GpuRuntime, Label, launch},
        tests::Runtime,
    };

    #[cube(launch_unchecked)]
    fn operations(out: &mut [u64], input: &[u64], count: u32, #[comptime] format: Format) {
        let i = ABSOLUTE_POS;
        if i < count as usize {
            let x = unpack(input[3 * i], format);
            let y = unpack(input[3 * i + 1], format);
            let z = unpack(input[3 * i + 2], format);
            out[4 * i] = pack(&x, format);
            out[4 * i + 1] = pack(&mul(&x, &y, format), format);
            out[4 * i + 2] = pack(&add(&x, &y, format), format);
            out[4 * i + 3] = pack(&mul_add(&x, &y, &z, format), format);
        }
    }

    fn run<RT: GpuRuntime>(input: &[u64], format: Format) -> Vec<u64> {
        let count = input.len() / 3;
        let source = GpuBuf::<RT>::from_host(bytemuck::cast_slice(input));
        let out = GpuBuf::<RT>::uninit(count * 32);
        let (source, target) = (source.view().binding().unwrap(), out.view().binding().unwrap());
        launch!(
            RT, Label::BufferFill, count * 56, operations, (count, RT::GROUP, RT::GROUP);
            [target => u64, source => u64]; [count as u32]; [format]
        );
        bytemuck::cast_slice::<u8, u64>(&out.to_host())[..4 * count].to_vec()
    }

    /// Finite triples: every pair of edge values, then random ones whose exponents meet, whose sums cancel, or which
    /// underflow.
    fn triples(format: Format) -> Vec<u64> {
        let fraction = format.precision - 1;
        let exponents = format.width - format.precision;
        let max_field = (1u64 << exponents) - 1;
        let sign = 1u64 << (format.width - 1);
        let one = (format.bias() as u64) << fraction;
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
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let bias = format.bias() as u64;
        for round in 0..60_000u64 {
            let (center, spread) = match round % 4 {
                0 => (bias, 4),
                1 => (bias, 2 * format.precision as u64 + 8),
                2 => (bias / 2, format.precision as u64 + 8),
                _ => (bias, bias / 2),
            };
            let mut value = |center: u64| {
                let field = (center + next() % (2 * spread + 1)).saturating_sub(spread).min(max_field - 1);
                // Short significands make ties.
                let short = next() % 3 == 0;
                let keep = if short { !0 << (fraction / 2 + 1) } else { !0 };
                (next() & sign) | (field << fraction) | (next() & ((1 << fraction) - 1) & keep)
            };
            let (x, y) = (value(center), value(center));
            triples.extend([x, y, value((2 * center).saturating_sub(bias))]);
        }
        triples
    }

    #[test]
    fn operations_match_the_cpu_bit_for_bit() {
        let input = triples(Format::F64);
        let out = run::<Runtime>(&input, Format::F64);
        for (i, (inputs, outputs)) in input.chunks_exact(3).zip(out.chunks_exact(4)).enumerate() {
            let [x, y, z] = std::array::from_fn(|j| f64::from_bits(inputs[j]));
            let expected = [x, x * y, x + y, x.mul_add(y, z)].map(f64::to_bits);
            assert_eq!(outputs, expected, "case {i}: {x:e} {y:e} {z:e}");
        }
        let input = triples(Format::F32);
        let out = run::<Runtime>(&input, Format::F32);
        for (i, (inputs, outputs)) in input.chunks_exact(3).zip(out.chunks_exact(4)).enumerate() {
            let [x, y, z] = std::array::from_fn(|j| f32::from_bits(inputs[j] as u32));
            let expected = [x, x * y, x + y, x.mul_add(y, z)].map(|v| u64::from(v.to_bits()));
            assert_eq!(outputs, expected, "case {i}: {x:e} {y:e} {z:e}");
        }
    }
}
