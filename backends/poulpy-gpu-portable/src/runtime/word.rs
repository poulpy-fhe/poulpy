//! The 64-bit word of the kernels: `u64`, or [`Pair`] on a device without
//! 64-bit integers, which WebGPU does not have.
//!
//! A kernel generic over [`Word`] is written once and launched with the word
//! of its device by [`launch_words!`](crate::runtime::launch_words). Both
//! words have the same bytes in a buffer.

use cubecl::prelude::*;

/// What a buffer of 32-bit or 64-bit integers holds.
#[cube]
pub(crate) trait Cell:
    SliceElement + CubeType<ExpandType: Copy + DerefExpand<Target = <Self as CubeType>::ExpandType>> + Copy + Send + Sync + 'static
{
    /// The 32-bit integer of rank `at` in `buffer`.
    fn half(buffer: &[Self], at: usize) -> u32;
    /// The low and high halves of the 64-bit integer of rank `at` in `buffer`, two 32-bit integers or one word.
    fn halves(buffer: &[Self], at: usize) -> (u32, u32);
}

#[cube]
impl Cell for u32 {
    fn half(buffer: &[Self], at: usize) -> u32 {
        buffer[at]
    }

    fn halves(buffer: &[Self], at: usize) -> (u32, u32) {
        (buffer[2 * at], buffer[2 * at + 1])
    }
}

#[cube]
impl Cell for u64 {
    fn half(buffer: &[Self], at: usize) -> u32 {
        let x = buffer[at / 2];
        select(at % 2 == 1, u64::high(x), u64::low(x))
    }

    fn halves(buffer: &[Self], at: usize) -> (u32, u32) {
        let x = buffer[at];
        (u64::low(x), u64::high(x))
    }
}

#[cube]
impl Cell for Pair {
    fn half(buffer: &[Self], at: usize) -> u32 {
        let x = buffer[at / 2];
        select(at % 2 == 1, x.high, x.low)
    }

    fn halves(buffer: &[Self], at: usize) -> (u32, u32) {
        let x = buffer[at];
        (x.low, x.high)
    }
}

/// A 64-bit unsigned word with wrapping arithmetic.
#[cube]
pub(crate) trait Word:
    Cell
    + CubeType<
        ExpandType: Copy
                        + AddExpand
                        + SubExpand
                        + BitAndExpand
                        + BitOrExpand
                        + BitXorExpand
                        + AddAssignExpand
                        + SubAssignExpand
                        + BitAndAssignExpand
                        + BitOrAssignExpand
                        + PartialEqExpand
                        + PartialOrdExpand
                        + DerefExpand<Target = <Self as CubeType>::ExpandType>
                        + IntoExpand<Expand = <Self as CubeType>::ExpandType>
                        + RuntimeAssign
                        + Assign,
    > + Copy
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::BitAnd<Output = Self>
    + core::ops::BitOr<Output = Self>
    + core::ops::BitXor<Output = Self>
    + core::ops::AddAssign
    + core::ops::SubAssign
    + core::ops::BitAndAssign
    + core::ops::BitOrAssign
    + PartialEq
    + PartialOrd
{
    /// The low 32 bits of `x`.
    fn low(x: Self) -> u32;
    /// The high 32 bits of `x`.
    fn high(x: Self) -> u32;
    /// The word `x`.
    fn of(x: u32) -> Self;
    /// The word `low + 2^32 high`.
    fn join(low: u32, high: u32) -> Self;
    /// The product of two 32-bit integers.
    fn product(x: u32, y: u32) -> Self;
    /// `x << bits`, for `bits < 64`.
    fn left(x: Self, bits: u32) -> Self;
    /// `x >> bits`, for `bits < 64`.
    fn right(x: Self, bits: u32) -> Self;
    /// The low word of `x * y`.
    fn times(x: Self, y: Self) -> Self;
    /// The high word of the unsigned product `x * y`.
    fn times_high(x: Self, y: Self) -> Self;
    /// `x` when `condition` holds, `y` otherwise.
    fn pick(condition: bool, x: Self, y: Self) -> Self;
}

#[cube]
impl Word for u64 {
    fn low(x: Self) -> u32 {
        u32::cast_from(x)
    }

    fn high(x: Self) -> u32 {
        u32::cast_from(x >> 32u64)
    }

    fn of(x: u32) -> Self {
        u64::cast_from(x)
    }

    fn join(low: u32, high: u32) -> Self {
        u64::cast_from(low) | (u64::cast_from(high) << 32u64)
    }

    fn product(x: u32, y: u32) -> Self {
        u64::cast_from(x) * u64::cast_from(y)
    }

    fn left(x: Self, bits: u32) -> Self {
        x << u64::cast_from(bits)
    }

    fn right(x: Self, bits: u32) -> Self {
        x >> u64::cast_from(bits)
    }

    fn times(x: Self, y: Self) -> Self {
        x * y
    }

    fn times_high(x: Self, y: Self) -> Self {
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
        p11 + (p01 >> 32u64) + (p10 >> 32u64) + (middle >> 32u64)
    }

    fn pick(condition: bool, x: Self, y: Self) -> Self {
        select(condition, x, y)
    }
}

/// A 64-bit word as two 32-bit ones.
#[derive(CubeType, CubeTypeMut, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[expand(derive(Clone, Copy))]
#[repr(C)]
pub(crate) struct Pair {
    low: u32,
    high: u32,
}

#[cube]
fn add(x: Pair, y: Pair) -> Pair {
    let low = x.low + y.low;
    let carry = u32::cast_from(low < x.low);
    Pair {
        low,
        high: x.high + y.high + carry,
    }
}

#[cube]
fn sub(x: Pair, y: Pair) -> Pair {
    let borrow = u32::cast_from(x.low < y.low);
    Pair {
        low: x.low - y.low,
        high: x.high - y.high - borrow,
    }
}

#[cube]
fn bitand(x: Pair, y: Pair) -> Pair {
    Pair {
        low: x.low & y.low,
        high: x.high & y.high,
    }
}

#[cube]
fn bitor(x: Pair, y: Pair) -> Pair {
    Pair {
        low: x.low | y.low,
        high: x.high | y.high,
    }
}

#[cube]
fn bitxor(x: Pair, y: Pair) -> Pair {
    Pair {
        low: x.low ^ y.low,
        high: x.high ^ y.high,
    }
}

#[cube]
fn eq(x: Pair, y: Pair) -> bool {
    x.low == y.low && x.high == y.high
}

#[cube]
fn lt(x: Pair, y: Pair) -> bool {
    x.high < y.high || (x.high == y.high && x.low < y.low)
}

#[cube]
impl Word for Pair {
    fn low(x: Self) -> u32 {
        x.low
    }

    fn high(x: Self) -> u32 {
        x.high
    }

    fn of(x: u32) -> Self {
        Pair { low: x, high: 0u32 }
    }

    fn join(low: u32, high: u32) -> Self {
        Pair { low, high }
    }

    fn product(x: u32, y: u32) -> Self {
        Pair {
            low: x * y,
            high: x.mul_hi(y),
        }
    }

    fn left(x: Self, bits: u32) -> Self {
        let within = bits & 31u32;
        let shifted = x.low << within;
        // In two shifts: the bits `low` hands to `high` are none when `within` is zero.
        let spilled = (x.low >> 1u32) >> (31u32 - within);
        let short = bits < 32u32;
        Pair {
            low: select(short, shifted, 0u32),
            high: select(short, (x.high << within) | spilled, shifted),
        }
    }

    fn right(x: Self, bits: u32) -> Self {
        let within = bits & 31u32;
        let shifted = x.high >> within;
        let spilled = (x.high << 1u32) << (31u32 - within);
        let short = bits < 32u32;
        Pair {
            low: select(short, (x.low >> within) | spilled, shifted),
            high: select(short, shifted, 0u32),
        }
    }

    fn times(x: Self, y: Self) -> Self {
        Pair {
            low: x.low * y.low,
            high: x.low.mul_hi(y.low) + x.low * y.high + x.high * y.low,
        }
    }

    fn times_high(x: Self, y: Self) -> Self {
        let cross = Self::product(x.low, y.high) + Self::of(x.low.mul_hi(y.low));
        // Below `2^64`: `cross` is at most `(2^32 - 1)^2 + 2^32 - 2`.
        let middle = Self::product(x.high, y.low) + Self::of(cross.low);
        Self::product(x.high, y.high) + Self::of(cross.high) + Self::of(middle.high)
    }

    fn pick(condition: bool, x: Self, y: Self) -> Self {
        Pair {
            low: select(condition, x.low, y.low),
            high: select(condition, x.high, y.high),
        }
    }
}

/// The operators of [`Pair`] in a kernel, and on the host, where nothing calls them.
macro_rules! operator {
    ($trait:ident, $expand:ident, $function:ident, $method:ident; $assign:ident, $assign_expand:ident, $assign_function:ident, $assign_method:ident) => {
        impl core::ops::$trait for Pair {
            type Output = Self;

            fn $function(self, _: Self) -> Self {
                unreachable!("an operator of a kernel")
            }
        }

        impl $expand for PairExpand {
            fn $method(self, scope: &Scope, rhs: Self) -> Self {
                $function::expand(scope, self, rhs)
            }
        }

        impl core::ops::$assign for Pair {
            fn $assign_function(&mut self, _: Self) {
                unreachable!("an operator of a kernel")
            }
        }

        impl $assign_expand for PairExpand {
            fn $assign_method(&mut self, scope: &Scope, rhs: Self) {
                let value = $function::expand(scope, *self, rhs);
                self.__expand_assign_method(scope, value);
            }
        }
    };
}

operator!(Add, AddExpand, add, __expand_add_method; AddAssign, AddAssignExpand, add_assign, __expand_add_assign_method);
operator!(Sub, SubExpand, sub, __expand_sub_method; SubAssign, SubAssignExpand, sub_assign, __expand_sub_assign_method);
operator!(BitAnd, BitAndExpand, bitand, __expand_bitand_method; BitAndAssign, BitAndAssignExpand, bitand_assign, __expand_bitand_assign_method);
operator!(BitOr, BitOrExpand, bitor, __expand_bitor_method; BitOrAssign, BitOrAssignExpand, bitor_assign, __expand_bitor_assign_method);
operator!(BitXor, BitXorExpand, bitxor, __expand_bitxor_method; BitXorAssign, BitXorAssignExpand, bitxor_assign, __expand_bitxor_assign_method);

impl PartialEqExpand for PairExpand {
    fn __expand_eq_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        eq::expand(scope, *self, *rhs)
    }

    fn __expand_ne_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        eq::expand(scope, *self, *rhs).__expand_not_method(scope)
    }
}

impl PartialOrdExpand for PairExpand {
    fn __expand_partial_cmp_method(&self, _: &Scope, _: &Self) -> OptionExpand<core::cmp::Ordering> {
        unreachable!("no kernel orders words but through `<`, `<=`, `>` and `>=`")
    }

    fn __expand_lt_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        lt::expand(scope, *self, *rhs)
    }

    fn __expand_le_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        lt::expand(scope, *rhs, *self).__expand_not_method(scope)
    }

    fn __expand_gt_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        lt::expand(scope, *rhs, *self)
    }

    fn __expand_ge_method(&self, scope: &Scope, rhs: &Self) -> NativeExpand<bool> {
        lt::expand(scope, *self, *rhs).__expand_not_method(scope)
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
    use cubecl::prelude::*;

    use super::{Pair, Word};
    use crate::{
        runtime::{GpuBuf, GpuRuntime, Label, RuntimeDevice, launch},
        tests::Runtime,
    };

    /// Words the kernel writes per case.
    const RESULTS: usize = 19;

    /// Every operation on `x`, `y` and the shift `bits`, one thread per case.
    #[cube(launch_unchecked)]
    fn operations_kernel<W: Word>(out: &mut [W], input: &[W], cases: u32) {
        let case = ABSOLUTE_POS as u32;
        if case < cases {
            let x = input[(3u32 * case) as usize];
            let y = input[(3u32 * case + 1u32) as usize];
            let bits = W::low(input[(3u32 * case + 2u32) as usize]);
            let at = case as usize * RESULTS;
            out[at] = x + y;
            out[at + 1] = x - y;
            out[at + 2] = x & y;
            out[at + 3] = x | y;
            out[at + 4] = x ^ y;
            out[at + 5] = W::left(x, bits);
            out[at + 6] = W::right(x, bits);
            out[at + 7] = W::times(x, y);
            out[at + 8] = W::times_high(x, y);
            out[at + 9] = W::product(W::low(x), W::low(y));
            out[at + 10] = W::join(W::high(x), W::low(x));
            out[at + 11] = W::of(W::high(y));
            out[at + 12] = W::pick(x < y, x, y);
            out[at + 13] = W::of(u32::cast_from(x < y) + 2u32 * u32::cast_from(x <= y) + 4u32 * u32::cast_from(x > y));
            out[at + 14] = W::of(u32::cast_from(x >= y) + 2u32 * u32::cast_from(x == y) + 4u32 * u32::cast_from(x != y));
            let mut value = x;
            value += y;
            out[at + 15] = value;
            value -= x;
            value |= x;
            out[at + 16] = value;
            value &= y;
            out[at + 17] = value;
            // A copy taken before an assignment keeps its value.
            out[at + 18] = x;
        }
    }

    fn expected(x: u64, y: u64, bits: u32) -> [u64; RESULTS] {
        let product = u128::from(x) * u128::from(y);
        [
            x.wrapping_add(y),
            x.wrapping_sub(y),
            x & y,
            x | y,
            x ^ y,
            x << bits,
            x >> bits,
            product as u64,
            (product >> 64) as u64,
            (x & 0xFFFF_FFFF) * (y & 0xFFFF_FFFF),
            x.rotate_left(32),
            y >> 32,
            x.min(y),
            u64::from(x < y) + 2 * u64::from(x <= y) + 4 * u64::from(x > y),
            u64::from(x >= y) + 2 * u64::from(x == y) + 4 * u64::from(x != y),
            x.wrapping_add(y),
            y | x,
            y,
            x,
        ]
    }

    fn check<RT: GpuRuntime, W: Word>(name: &str) {
        let edges = [
            0,
            1,
            2,
            (1 << 31) - 1,
            1 << 31,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            (1 << 63) - 1,
            1 << 63,
            u64::MAX - 1,
            u64::MAX,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
        ];
        let mut input = Vec::new();
        for x in edges {
            for y in edges {
                input.extend((0..64).flat_map(|bits| [x, y, bits]));
            }
        }
        let cases = input.len() / 3;
        let source = GpuBuf::<RT>::from_host(bytemuck::cast_slice(&input));
        let out = GpuBuf::<RT>::zeroed(cases * RESULTS * 8);
        let (source, target) = (
            source.view().binding().expect("the input holds storage"),
            out.view().binding().expect("the output holds storage"),
        );
        launch!(
            RT, Label::ZnxCopy, 0, operations_kernel::<W>, (cases, RT::GROUP, RT::GROUP);
            [target => W, source => W];
            [cases as u32];
            []
        );
        let bytes = out.to_host();
        let results: &[u64] = bytemuck::cast_slice(&bytes);
        for (input, results) in input.chunks_exact(3).zip(results.chunks_exact(RESULTS)) {
            let [x, y, bits] = [input[0], input[1], input[2]];
            assert_eq!(results, expected(x, y, bits as u32), "{name}: {x:#x} {y:#x} {bits}");
        }
    }

    #[test]
    fn words_compute_modulo_two_to_the_64() {
        check::<Runtime, Pair>("Pair");
        if Runtime::native_words() {
            check::<Runtime, u64>("u64");
        }
    }
}
