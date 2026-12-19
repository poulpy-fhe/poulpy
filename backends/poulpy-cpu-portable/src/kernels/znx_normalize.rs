//! One normalization kernel per backend: `res = canon(a * 2^offset, res_base2k, res_k, res.size)`
//! with ties to even. The driver walks blocks of coefficients through every limb with the
//! carry, sticky and half bits in lanes, so rounding sees the exact dropped part.
//!
//! [`normalize_carry_portable`] writes the quotient above the output as it normalizes. When the
//! radix changes or the source lies far below the destination, a separate walk computes the
//! requested remainder from the source limbs below the precision.

use std::{
    hint::Locality,
    marker::PhantomData,
    simd::{
        Simd, Swizzle,
        cmp::{SimdPartialEq, SimdPartialOrd},
        num::{SimdInt, SimdUint},
    },
};

use crate::layouts::{Backend, VecZnxShape};

/// Limb `j` of one column, over a coefficient range, starts at `ptr + j * stride`.
#[derive(Clone, Copy)]
pub struct Limbs<T> {
    pub ptr: *const T,
    pub stride: usize,
    pub size: usize,
}

#[derive(Clone, Copy)]
pub struct LimbsMut<T> {
    pub ptr: *mut T,
    pub stride: usize,
    pub size: usize,
}

fn column_stride(shape: VecZnxShape, col: usize) -> usize {
    if shape.size() < 2 {
        0
    } else {
        shape.scalar_offset(col, 1) - shape.scalar_offset(col, 0)
    }
}

impl<T> Limbs<T> {
    /// Column `col` of `shape` from coefficient `start`, `base` being the buffer base.
    pub fn new(base: *const T, shape: VecZnxShape, col: usize, start: usize) -> Self {
        Self {
            ptr: base.wrapping_add(shape.scalar_offset(col, 0) + start),
            stride: column_stride(shape, col),
            size: shape.size(),
        }
    }
}

impl<T> LimbsMut<T> {
    /// Column `col` of `shape` from coefficient `start`, `base` being the buffer base.
    pub fn new(base: *mut T, shape: VecZnxShape, col: usize, start: usize) -> Self {
        Self {
            ptr: base.wrapping_add(shape.scalar_offset(col, 0) + start),
            stride: column_stride(shape, col),
            size: shape.size(),
        }
    }

    /// No limb.
    const fn none() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            stride: 0,
            size: 0,
        }
    }

    /// The same limbs from coefficient `start`.
    pub(crate) fn at_coeff(self, start: usize) -> Self {
        Self {
            ptr: self.ptr.wrapping_add(start),
            ..self
        }
    }
}

impl<T> Limbs<T> {
    /// The same limbs from coefficient `start`.
    pub(crate) fn at_coeff(self, start: usize) -> Self {
        Self {
            ptr: self.ptr.wrapping_add(start),
            ..self
        }
    }
}

/// Limb `d` of the column `head` then `res` make, `head` above; of `res` without `HEAD`.
///
/// # Safety
/// `d` is a limb of that column.
#[inline(always)]
unsafe fn limb<const HEAD: bool>(head: LimbsMut<i64>, res: LimbsMut<i64>, d: usize) -> *mut i64 {
    unsafe {
        if HEAD {
            if d < head.size {
                head.ptr.add(d * head.stride)
            } else {
                res.ptr.add((d - head.size) * res.stride)
            }
        } else {
            res.ptr.add(d * res.stride)
        }
    }
}

/// A source or carry word of the normalization kernel.
pub trait NormalizeWord: Copy + Send + Sync + 'static {
    const ZERO: Self;
    /// Portable lanes of the tiled walk, the [`ZnxNormalize`] default.
    type Lanes: NormalizeLanes<Word = Self>;
    /// Portable lanes of the blocked walk, the [`ZnxNormalize`] default.
    type WideLanes: NormalizeLanes<Word = Self>;
    /// Low 64 bits.
    fn low(self) -> i64;
    fn sra(self, k: u32) -> Self;
    fn wrapping_add(self, other: Self) -> Self;
    /// `self + x` with `x` sign-extended.
    fn add_i64(self, x: i64) -> Self;
    fn to_i128(self) -> i128;
}

impl NormalizeWord for i64 {
    const ZERO: Self = 0;
    type Lanes = SimdLanes<8>;
    // Sixteen lanes spill SSE2's sixteen registers: the cross walk loses 6-8% (Zen 4 bench).
    type WideLanes = SimdLanes<8>;
    #[inline(always)]
    fn low(self) -> i64 {
        self
    }
    #[inline(always)]
    fn sra(self, k: u32) -> Self {
        self >> k
    }
    #[inline(always)]
    fn wrapping_add(self, other: Self) -> Self {
        i64::wrapping_add(self, other)
    }
    #[inline(always)]
    fn add_i64(self, x: i64) -> Self {
        i64::wrapping_add(self, x)
    }
    #[inline(always)]
    fn to_i128(self) -> i128 {
        self as i128
    }
}

impl NormalizeWord for i128 {
    const ZERO: Self = 0;
    type Lanes = SimdI128Lanes<4>;
    type WideLanes = SimdI128Lanes<8>;
    #[inline(always)]
    fn low(self) -> i64 {
        self as i64
    }
    #[inline(always)]
    fn sra(self, k: u32) -> Self {
        // The driver shifts by less than 64, so the k >= 64 select drops out.
        self >> (k & 63)
    }
    #[inline(always)]
    fn wrapping_add(self, other: Self) -> Self {
        i128::wrapping_add(self, other)
    }
    #[inline(always)]
    fn add_i64(self, x: i64) -> Self {
        i128::wrapping_add(self, x as i128)
    }
    #[inline(always)]
    fn to_i128(self) -> i128 {
        self
    }
}

/// `WIDTH` coefficients in registers: `N` holds i64 lanes, `W` holds source words and
/// carries. Every shift amount is uniform across lanes and below 64.
pub trait NormalizeLanes {
    const WIDTH: usize;
    type Word: NormalizeWord;
    type N: Copy;
    type W: Copy;

    /// # Safety
    /// `p` is valid for `WIDTH` reads.
    unsafe fn load(p: *const Self::Word) -> Self::W;
    /// # Safety
    /// `p` is valid for `WIDTH` writes.
    unsafe fn store(p: *mut i64, x: Self::N);
    fn zero() -> Self::W;
    fn splat(x: i64) -> Self::N;
    fn add(x: Self::N, y: Self::N) -> Self::N;
    fn sub(x: Self::N, y: Self::N) -> Self::N;
    fn and(x: Self::N, y: Self::N) -> Self::N;
    fn or(x: Self::N, y: Self::N) -> Self::N;
    fn shl(x: Self::N, k: u32) -> Self::N;
    fn srl(x: Self::N, k: u32) -> Self::N;
    /// 1 in every lane where `x != 0`, else 0.
    fn ne_zero(x: Self::N) -> Self::N;
    fn wide_add(x: Self::W, y: Self::W) -> Self::W;
    /// `x + y` with `y` sign-extended.
    fn wide_add_n(x: Self::W, y: Self::N) -> Self::W;
    /// Arithmetic shift right by `1 <= k <= 63`.
    fn wide_sra(x: Self::W, k: u32) -> Self::W;
    /// Low 64 bits of every lane.
    fn wide_low(x: Self::W) -> Self::N;
}

/// Portable lanes: `W` words in arrays.
pub struct PortableLanes<S, const W: usize>(PhantomData<S>);

impl<S: NormalizeWord, const W: usize> NormalizeLanes for PortableLanes<S, W> {
    const WIDTH: usize = W;
    type Word = S;
    type N = [i64; W];
    type W = [S; W];

    #[inline(always)]
    unsafe fn load(p: *const S) -> [S; W] {
        unsafe { p.cast::<[S; W]>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i64, x: [i64; W]) {
        unsafe { p.cast::<[i64; W]>().write_unaligned(x) }
    }
    #[inline(always)]
    fn zero() -> [S; W] {
        [S::ZERO; W]
    }
    #[inline(always)]
    fn splat(x: i64) -> [i64; W] {
        [x; W]
    }
    #[inline(always)]
    fn add(x: [i64; W], y: [i64; W]) -> [i64; W] {
        std::array::from_fn(|i| x[i].wrapping_add(y[i]))
    }
    #[inline(always)]
    fn sub(x: [i64; W], y: [i64; W]) -> [i64; W] {
        std::array::from_fn(|i| x[i].wrapping_sub(y[i]))
    }
    #[inline(always)]
    fn and(x: [i64; W], y: [i64; W]) -> [i64; W] {
        std::array::from_fn(|i| x[i] & y[i])
    }
    #[inline(always)]
    fn or(x: [i64; W], y: [i64; W]) -> [i64; W] {
        std::array::from_fn(|i| x[i] | y[i])
    }
    #[inline(always)]
    fn shl(x: [i64; W], k: u32) -> [i64; W] {
        std::array::from_fn(|i| x[i] << k)
    }
    #[inline(always)]
    fn srl(x: [i64; W], k: u32) -> [i64; W] {
        std::array::from_fn(|i| ((x[i] as u64) >> k) as i64)
    }
    #[inline(always)]
    fn ne_zero(x: [i64; W]) -> [i64; W] {
        std::array::from_fn(|i| (x[i] != 0) as i64)
    }
    #[inline(always)]
    fn wide_add(x: [S; W], y: [S; W]) -> [S; W] {
        std::array::from_fn(|i| x[i].wrapping_add(y[i]))
    }
    #[inline(always)]
    fn wide_add_n(x: [S; W], y: [i64; W]) -> [S; W] {
        std::array::from_fn(|i| x[i].add_i64(y[i]))
    }
    #[inline(always)]
    fn wide_sra(x: [S; W], k: u32) -> [S; W] {
        std::array::from_fn(|i| x[i].sra(k))
    }
    #[inline(always)]
    fn wide_low(x: [S; W]) -> [i64; W] {
        std::array::from_fn(|i| x[i].low())
    }
}

/// i64 words in `std::simd` vectors of `W` lanes.
pub struct SimdLanes<const W: usize>;

impl<const W: usize> NormalizeLanes for SimdLanes<W> {
    const WIDTH: usize = W;
    type Word = i64;
    type N = Simd<i64, W>;
    type W = Simd<i64, W>;

    #[inline(always)]
    unsafe fn load(p: *const i64) -> Self::W {
        // SAFETY: the caller guarantees `W` readable i64 at `p`; the read is unaligned.
        Simd::from_array(unsafe { p.cast::<[i64; W]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn store(p: *mut i64, x: Self::N) {
        // SAFETY: the caller guarantees `W` writable i64 at `p`; the write is unaligned.
        unsafe { p.cast::<[i64; W]>().write_unaligned(x.to_array()) }
    }
    #[inline(always)]
    fn zero() -> Self::W {
        Simd::splat(0)
    }
    #[inline(always)]
    fn splat(x: i64) -> Self::N {
        Simd::splat(x)
    }
    #[inline(always)]
    fn add(x: Self::N, y: Self::N) -> Self::N {
        x + y
    }
    #[inline(always)]
    fn sub(x: Self::N, y: Self::N) -> Self::N {
        x - y
    }
    #[inline(always)]
    fn and(x: Self::N, y: Self::N) -> Self::N {
        x & y
    }
    #[inline(always)]
    fn or(x: Self::N, y: Self::N) -> Self::N {
        x | y
    }
    #[inline(always)]
    fn shl(x: Self::N, k: u32) -> Self::N {
        x << k as i64
    }
    #[inline(always)]
    fn srl(x: Self::N, k: u32) -> Self::N {
        (x.cast::<u64>() >> k as u64).cast::<i64>()
    }
    #[inline(always)]
    fn ne_zero(x: Self::N) -> Self::N {
        -x.simd_ne(Simd::splat(0)).to_simd()
    }
    #[inline(always)]
    fn wide_add(x: Self::W, y: Self::W) -> Self::W {
        x + y
    }
    #[inline(always)]
    fn wide_add_n(x: Self::W, y: Self::N) -> Self::W {
        x + y
    }
    #[inline(always)]
    fn wide_sra(x: Self::W, k: u32) -> Self::W {
        x >> k as i64
    }
    #[inline(always)]
    fn wide_low(x: Self::W) -> Self::N {
        x
    }
}

/// i128 words as `(lo, hi)` halves in `std::simd` vectors of `W` lanes, each 4-coefficient chunk
/// in lane order [0, 2, 1, 3] if `UNPACK`, else in coefficient order.
///
/// In-lane unpacks yield [0, 2, 1, 3] on 256-bit registers; 512-bit registers permute across
/// lanes and store coefficient order unpermuted.
pub struct SimdI128Lanes<const W: usize, const UNPACK: bool = true>;

/// The source half holding the low 64 bits of an i128.
const LO: usize = cfg!(target_endian = "big") as usize;

/// Lane `j` reads element `scale * c + half`, `c` the coefficient lane `j` holds.
const fn chunked<const W: usize>(scale: usize, half: usize, unpack: bool) -> [usize; W] {
    let order = if unpack { [0, 2, 1, 3] } else { [0, 1, 2, 3] };
    let mut idx = [0; W];
    let mut j = 0;
    while j < W {
        idx[j] = scale * (4 * (j / 4) + order[j % 4]) + half;
        j += 1;
    }
    idx
}

struct Chunked<const SCALE: usize, const HALF: usize, const UNPACK: bool>;

impl<const W: usize, const SCALE: usize, const HALF: usize, const UNPACK: bool> Swizzle<W> for Chunked<SCALE, HALF, UNPACK> {
    const INDEX: [usize; W] = chunked::<W>(SCALE, HALF, UNPACK);
}

impl<const W: usize, const UNPACK: bool> NormalizeLanes for SimdI128Lanes<W, UNPACK> {
    const WIDTH: usize = W;
    type Word = i128;
    type N = Simd<i64, W>;
    type W = (Simd<u64, W>, Simd<i64, W>);

    #[inline(always)]
    unsafe fn load(p: *const i128) -> Self::W {
        let p = p.cast::<[u64; W]>();
        // SAFETY: the caller guarantees `W` readable i128 at `p`, two `[u64; W]`; the reads are unaligned.
        let (a, b) = unsafe {
            (
                Simd::from_array(p.read_unaligned()),
                Simd::from_array(p.add(1).read_unaligned()),
            )
        };
        (
            Chunked::<2, LO, UNPACK>::concat_swizzle(a, b),
            Chunked::<2, { 1 - LO }, UNPACK>::concat_swizzle(a, b).cast::<i64>(),
        )
    }
    #[inline(always)]
    unsafe fn store(p: *mut i64, x: Self::N) {
        // Both orders are their own inverse.
        let x = Chunked::<1, 0, UNPACK>::swizzle(x);
        // SAFETY: the caller guarantees `W` writable i64 at `p`.
        unsafe { SimdLanes::<W>::store(p, x) }
    }
    #[inline(always)]
    fn zero() -> Self::W {
        (Simd::splat(0), Simd::splat(0))
    }
    #[inline(always)]
    fn splat(x: i64) -> Self::N {
        Simd::splat(x)
    }
    #[inline(always)]
    fn add(x: Self::N, y: Self::N) -> Self::N {
        SimdLanes::<W>::add(x, y)
    }
    #[inline(always)]
    fn sub(x: Self::N, y: Self::N) -> Self::N {
        SimdLanes::<W>::sub(x, y)
    }
    #[inline(always)]
    fn and(x: Self::N, y: Self::N) -> Self::N {
        SimdLanes::<W>::and(x, y)
    }
    #[inline(always)]
    fn or(x: Self::N, y: Self::N) -> Self::N {
        SimdLanes::<W>::or(x, y)
    }
    #[inline(always)]
    fn shl(x: Self::N, k: u32) -> Self::N {
        SimdLanes::<W>::shl(x, k)
    }
    #[inline(always)]
    fn srl(x: Self::N, k: u32) -> Self::N {
        SimdLanes::<W>::srl(x, k)
    }
    #[inline(always)]
    fn ne_zero(x: Self::N) -> Self::N {
        SimdLanes::<W>::ne_zero(x)
    }
    #[inline(always)]
    fn wide_add(x: Self::W, y: Self::W) -> Self::W {
        let lo = x.0 + y.0;
        // The low half wrapped iff it carries; a true mask lane is -1.
        (lo, x.1 + y.1 - lo.simd_lt(x.0).to_simd())
    }
    #[inline(always)]
    fn wide_add_n(x: Self::W, y: Self::N) -> Self::W {
        let lo = x.0 + y.cast::<u64>();
        (lo, x.1 + y.simd_lt(Simd::splat(0)).to_simd() - lo.simd_lt(x.0).to_simd())
    }
    #[inline(always)]
    fn wide_sra(x: Self::W, k: u32) -> Self::W {
        let k = k as u64;
        ((x.0 >> k) | (x.1.cast::<u64>() << (64 - k)), x.1 >> k as i64)
    }
    #[inline(always)]
    fn wide_low(x: Self::W) -> Self::N {
        x.0.cast::<i64>()
    }
}

/// The normalization kernel of a backend. Every CPU backend word is `i64`; its big word is
/// `i64` or `i128`.
pub trait ZnxNormalize: Backend<ZnxWord = i64, BigWord: NormalizeWord> {
    /// Lanes of [`Self::znx_normalize`] on the tiled walk, past `TILE_MIN_LINES` lines per block.
    type Lanes: NormalizeLanes<Word = i64> = <i64 as NormalizeWord>::Lanes;
    /// Lanes of [`Self::znx_normalize`] on the blocked walk, wide to amortize its per-block driver work.
    type WideLanes: NormalizeLanes<Word = i64> = <i64 as NormalizeWord>::WideLanes;
    /// [`Self::Lanes`] of [`Self::znx_normalize_big`].
    type BigLanes: NormalizeLanes<Word = Self::BigWord> = <Self::BigWord as NormalizeWord>::Lanes;
    /// [`Self::WideLanes`] of [`Self::znx_normalize_big`].
    type BigWideLanes: NormalizeLanes<Word = Self::BigWord> = <Self::BigWord as NormalizeWord>::WideLanes;

    /// `res = canon(a * 2^offset, res_base2k, res_k, res.size)` over `len` coefficients.
    ///
    /// # Safety
    /// See [`normalize_blocked_portable`].
    unsafe fn znx_normalize(
        res: LimbsMut<Self::ZnxWord>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<Self::ZnxWord>,
        a_base2k: usize,
        len: usize,
    ) {
        unsafe { normalize_portable::<Self::Lanes, Self::WideLanes>(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }

    /// [`Self::znx_normalize`] from big-word limbs.
    ///
    /// # Safety
    /// See [`normalize_blocked_portable`].
    unsafe fn znx_normalize_big(
        res: LimbsMut<Self::ZnxWord>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<Self::BigWord>,
        a_base2k: usize,
        len: usize,
    ) {
        unsafe { normalize_portable::<Self::BigLanes, Self::BigWideLanes>(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }

    /// [`Self::znx_normalize_big`], and the carry of its rounding: `quotient`, the limbs above `res`, and
    /// `remainder`, the limbs of the source below the precision, as [`normalize_carry_portable`] defines them.
    ///
    /// # Safety
    /// See [`normalize_carry_portable`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn znx_normalize_big_carry(
        res: LimbsMut<Self::ZnxWord>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<Self::BigWord>,
        a_base2k: usize,
        len: usize,
        quotient: LimbsMut<Self::ZnxWord>,
        remainder: Option<LimbsMut<Self::ZnxWord>>,
    ) {
        unsafe {
            normalize_carry_portable::<Self::BigLanes, Self::BigWideLanes>(
                res, res_base2k, res_k, offset, a, a_base2k, len, quotient, remainder,
            )
        }
    }
}

/// [`normalize_blocked_portable`] on `WL` lanes where the walk is blocked (cross radix, or at most
/// `TILE_MIN_LINES` lines per block), else on `L` lanes.
///
/// # Safety
/// See [`normalize_blocked_portable`].
pub unsafe fn normalize_portable<L, WL>(
    res: LimbsMut<i64>,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: Limbs<L::Word>,
    a_base2k: usize,
    len: usize,
) where
    L: NormalizeLanes,
    WL: NormalizeLanes<Word = L::Word>,
{
    unsafe {
        if a_base2k != res_base2k || a.size + res.size <= TILE_MIN_LINES {
            normalize_blocked_portable::<WL, PortableLanes<L::Word, 1>>(res, res_base2k, res_k, offset, a, a_base2k, len)
        } else {
            normalize_blocked_portable::<L, PortableLanes<L::Word, 1>>(res, res_base2k, res_k, offset, a, a_base2k, len)
        }
    }
}

/// Source limbs a plan may walk past the source; any farther and the source is below half a
/// destination unit, so the result is zero.
const MAX_EXTRA_LIMBS: i128 = 128;

#[derive(Clone, Copy)]
struct SameBase {
    base: u32,
    lsh: u32,
    padding: u32,
    active: usize,
    /// Destination limb `d` reads source limb `d + limb_offset`.
    limb_offset: i64,
    /// Source position of the limb holding `res_k`.
    boundary: i64,
    /// Lowest walked source position.
    low: i64,
}

impl SameBase {
    /// With `|a| <= 2^62` and `2 <= b <= 62`, `t = a + carry` plus the rounding increment (at most
    /// `2^(b-2)`) and `2^(b-1)` stays at most `1.75 * 2^62 + 2`: `|carry| <= 2^62/(2^b - 1) + 1`.
    fn whole(&self) -> bool {
        self.lsh == 0 && (2..=62).contains(&self.base)
    }

    /// The limbs of the remainder the walk writes, from the limb that holds the precision down to the lowest it
    /// reads: none when nothing lies below the precision, which the `WHOLE` walk rounds nothing for.
    #[inline(always)]
    fn remainder_limbs<const WHOLE: bool>(&self) -> usize {
        if WHOLE && self.padding == 0 && self.low == self.boundary {
            0
        } else {
            (self.low - self.boundary) as usize + 1
        }
    }
}

#[derive(Clone, Copy)]
struct Cross {
    a_base: u32,
    res_base: u32,
    padding: u32,
    active: usize,
    /// Dropped low bits of the source integer; a negative value enters zero bits below it.
    drop: i64,
}

enum Plan {
    Zero,
    Same(SameBase),
    Cross(Cross),
    Exact,
}

fn plan(res_base2k: usize, res_k: usize, offset: i64, a_size: usize, a_base2k: usize) -> Plan {
    if res_k == 0 {
        return Plan::Zero;
    }
    if !(1..=63).contains(&res_base2k) || !(1..=63).contains(&a_base2k) {
        return Plan::Exact;
    }
    let active = res_k.div_ceil(res_base2k);
    let padding = (active * res_base2k - res_k) as u32;
    if a_base2k == res_base2k {
        let b = res_base2k as i64;
        let limb_offset = offset.div_euclid(b);
        let Some(boundary) = (active as i64 - 1).checked_add(limb_offset) else {
            return Plan::Zero;
        };
        let low = boundary.max(a_size as i64 - 1);
        if low as i128 - boundary as i128 > a_size as i128 + MAX_EXTRA_LIMBS {
            return Plan::Zero;
        }
        return Plan::Same(SameBase {
            base: b as u32,
            lsh: offset.rem_euclid(b) as u32,
            padding,
            active,
            limb_offset,
            boundary,
            low,
        });
    }
    let drop = (a_size * a_base2k) as i128 - res_k as i128 - offset as i128;
    if -drop >= res_k as i128 {
        return Plan::Zero;
    }
    if drop > (a_size as i128 + MAX_EXTRA_LIMBS) * a_base2k as i128 {
        return Plan::Zero;
    }
    Plan::Cross(Cross {
        a_base: a_base2k as u32,
        res_base: res_base2k as u32,
        padding,
        active,
        drop: drop as i64,
    })
}

#[inline(always)]
fn low_mask(bits: u32) -> i64 {
    ((1u64 << bits) - 1) as i64
}

/// `(t mod 2^b, floor(t / 2^b))` of `t = a * 2^lsh + carry`; only `WHOLE` (`lsh == 0`, `t` fits) forms `t`.
#[inline(always)]
fn split<L: NormalizeLanes, const WHOLE: bool>(a: L::W, carry: L::W, b: u32, lsh: u32) -> (L::N, L::W) {
    if WHOLE {
        let t = L::wide_add(a, carry);
        return (L::and(L::wide_low(t), L::splat(low_mask(b))), L::wide_sra(t, b));
    }
    let low = L::add(
        L::shl(L::and(L::wide_low(a), L::splat(low_mask(b - lsh))), lsh),
        L::and(L::wide_low(carry), L::splat(low_mask(b))),
    );
    let high = L::wide_add_n(L::wide_add(L::wide_sra(a, b - lsh), L::wide_sra(carry, b)), L::srl(low, b));
    (L::and(low, L::splat(low_mask(b))), high)
}

/// Centered digit of `x` on `w` bits and the unit it carries; `0 <= x <= 2^w`.
#[inline(always)]
fn center<L: NormalizeLanes>(x: L::N, w: u32) -> (L::N, L::N) {
    let half = L::splat(1i64 << (w - 1));
    let digit = L::sub(L::and(L::add(x, half), L::splat(low_mask(w))), half);
    (digit, L::srl(L::sub(x, digit), w))
}

/// `kept` plus the tie-to-even increment of its dropped part `half`, `sticky`.
#[inline(always)]
fn round_even<L: NormalizeLanes>(kept: L::N, half: L::N, sticky: L::N) -> L::N {
    L::add(kept, L::and(half, L::or(sticky, L::and(kept, L::splat(1)))))
}

#[inline(always)]
unsafe fn load_limb<L: NormalizeLanes>(a: Limbs<L::Word>, s: i64, i: usize) -> L::W {
    if (0..a.size as i64).contains(&s) {
        unsafe { L::load(a.ptr.add(s as usize * a.stride + i)) }
    } else {
        L::zero()
    }
}

/// Blocks a tile walks limb by limb: 32 keeps the tile state within about 6 KiB and runs long per limb (Zen 4 bench).
const TILE: usize = 32;

/// Source plus destination lines per block past which the walk tiles: the 8 ways of an L1 set (crossover between 7 and 16 on Zen 4).
const TILE_MIN_LINES: usize = 8;

/// What a walk at one radix does with the limbs below the precision of `K` blocks, beside rounding from them. The
/// walk hands them over from the lowest up.
trait Below<L: NormalizeLanes, const K: usize> {
    /// The digit `low` of the limb `t` below the one that holds the precision, of block `k`, at coefficient `j`.
    unsafe fn limb(&mut self, k: usize, t: usize, low: L::N, j: usize);

    /// The limb that holds the precision, of block `k`, at coefficient `j`: its bits `below` the precision, and
    /// the unit `round` the rounding adds where it rounds up.
    unsafe fn first(&mut self, k: usize, below: L::N, round: L::N, j: usize);

    /// The walk handed over `written` limbs, for the blocks from coefficient `i`.
    unsafe fn rest(&mut self, written: usize, i: usize);
}

/// Nothing: a plain rounding drops them.
struct Discard;

impl<L: NormalizeLanes, const K: usize> Below<L, K> for Discard {
    #[inline(always)]
    unsafe fn limb(&mut self, _k: usize, _t: usize, _low: L::N, _j: usize) {}

    #[inline(always)]
    unsafe fn first(&mut self, _k: usize, _below: L::N, _round: L::N, _j: usize) {}

    #[inline(always)]
    unsafe fn rest(&mut self, _written: usize, _i: usize) {}
}

/// The remainder of the rounding, into `rem`: limb `t` of it is the limb `t` below the one that holds the
/// precision, centered from the lowest, and its first the bits of that limb below the precision, less the unit
/// the rounding adds where it rounds up. A `rem` of fewer limbs holds the first of them, and one of more is zero
/// past them.
struct Remainder<L: NormalizeLanes, const K: usize> {
    rem: LimbsMut<i64>,
    base: u32,
    padding: u32,
    /// The unit a limb takes from the one below it, per block.
    unit: [L::N; K],
}

impl<L: NormalizeLanes, const K: usize> Remainder<L, K> {
    #[inline(always)]
    fn new(g: &SameBase, rem: LimbsMut<i64>) -> Self {
        Self {
            rem,
            base: g.base,
            padding: g.padding,
            unit: [L::splat(0); K],
        }
    }
}

impl<L: NormalizeLanes, const K: usize> Below<L, K> for Remainder<L, K> {
    #[inline(always)]
    unsafe fn limb(&mut self, k: usize, t: usize, low: L::N, j: usize) {
        let (digit, unit) = center::<L>(L::add(low, self.unit[k]), self.base);
        self.unit[k] = unit;
        if t < self.rem.size {
            unsafe { L::store(self.rem.ptr.add(t * self.rem.stride + j), digit) };
        }
    }

    /// Within its digit from a radix width of 2 on, and centered modulo the radix as a first limb is.
    #[inline(always)]
    unsafe fn first(&mut self, k: usize, below: L::N, round: L::N, j: usize) {
        if self.rem.size > 0 {
            let half = L::splat(1i64 << (self.base - 1));
            let top = L::add(L::sub(L::add(below, self.unit[k]), L::shl(round, self.padding)), half);
            unsafe { L::store(self.rem.ptr.add(j), L::sub(L::and(top, L::splat(low_mask(self.base))), half)) };
        }
    }

    #[inline(always)]
    unsafe fn rest(&mut self, written: usize, i: usize) {
        for t in written..self.rem.size {
            for k in 0..K {
                unsafe { L::store(self.rem.ptr.add(t * self.rem.stride + i + k * L::WIDTH), L::splat(0)) };
            }
        }
    }
}

/// `K` blocks from coefficient `i`, limb by limb; `K > 1` prefetches the limb it reads next.
///
/// With `HEAD` the destination is the column `head` then `res` make, which `g` is the plan of. The limbs below
/// the precision go to `below` as the walk passes them.
#[inline(always)]
unsafe fn same_base_tile<L: NormalizeLanes, B: Below<L, K>, const WHOLE: bool, const HEAD: bool, const K: usize>(
    g: &SameBase,
    res: LimbsMut<i64>,
    head: LimbsMut<i64>,
    below: &mut B,
    a: Limbs<L::Word>,
    i: usize,
) {
    let b = g.base;
    let size = res.size + if HEAD { head.size } else { 0 };
    let at = |k: usize| i + k * L::WIDTH;
    let load = |s: i64, j: usize| {
        if K > 1 && (1..=a.size as i64).contains(&s) {
            std::hint::prefetch_read(a.ptr.wrapping_add((s as usize - 1) * a.stride + j), Locality::L1);
        }
        unsafe { load_limb::<L>(a, s, j) }
    };
    let mut carry = [L::zero(); K];
    // Nothing below the boundary: nothing to round, it is a kept limb.
    let top = if WHOLE && g.padding == 0 && g.low == g.boundary {
        g.active
    } else {
        let mut sticky = [L::splat(0); K];
        let mut half = [L::splat(0); K];
        let mut s = g.low;
        while s > g.boundary {
            for k in 0..K {
                let (low, high) = split::<L, WHOLE>(load(s, at(k)), carry[k], b, g.lsh);
                carry[k] = high;
                if g.padding == 0 && s == g.boundary + 1 {
                    if WHOLE {
                        // The whole dropped limb; rounded at the boundary below.
                        half[k] = low;
                    } else {
                        half[k] = L::srl(low, b - 1);
                        sticky[k] = L::or(sticky[k], L::ne_zero(L::and(low, L::splat(low_mask(b - 1)))));
                    }
                } else {
                    sticky[k] = L::or(sticky[k], L::ne_zero(low));
                }
                unsafe { below.limb(k, (s - g.boundary) as usize, low, at(k)) };
            }
            s -= 1;
        }
        for k in 0..K {
            let (half, sticky) = (half[k], sticky[k]);
            if WHOLE {
                let p = g.padding;
                let mut t = L::wide_add(load(s, at(k)), carry[k]);
                // The `e` dropped bits (`p`, else `b`) plus `2^(e-1) - 1 + (odd | sticky)` carry out iff ties to even rounds up.
                if p > 0 {
                    let odd = L::and(L::srl(L::wide_low(t), p), L::splat(1));
                    let rounding = L::add(L::or(odd, sticky), L::splat(low_mask(p - 1)));
                    // That carry out of the bits under the precision is the unit the rounding adds.
                    let under = L::and(L::wide_low(t), L::splat(low_mask(p)));
                    unsafe { below.first(k, under, L::srl(L::add(under, rounding), p), at(k)) };
                    t = L::wide_add_n(t, rounding);
                } else {
                    let odd = L::and(L::wide_low(t), L::splat(1));
                    let up = L::srl(L::add(half, L::add(L::or(odd, sticky), L::splat(low_mask(b - 1)))), b);
                    unsafe { below.first(k, L::splat(0), up, at(k)) };
                    t = L::wide_add_n(t, up);
                }
                let u = L::wide_add_n(t, L::splat(1 << (b - 1)));
                carry[k] = L::wide_sra(u, b);
                let digit = L::sub(
                    L::and(L::wide_low(u), L::splat(low_mask(b) & !low_mask(p))),
                    L::splat(1 << (b - 1)),
                );
                unsafe { L::store(limb::<HEAD>(head, res, g.active - 1).add(at(k)), digit) };
            } else {
                let (low, high) = split::<L, false>(load(s, at(k)), carry[k], b, g.lsh);
                let (kept, half, sticky) = if g.padding > 0 {
                    let p = g.padding;
                    (
                        L::srl(low, p),
                        L::and(L::srl(low, p - 1), L::splat(1)),
                        L::or(sticky, L::ne_zero(L::and(low, L::splat(low_mask(p - 1))))),
                    )
                } else {
                    (low, half, sticky)
                };
                let under = L::and(low, L::splat(low_mask(g.padding)));
                unsafe { below.first(k, under, L::and(half, L::or(sticky, L::and(kept, L::splat(1)))), at(k)) };
                let (digit, up) = center::<L>(round_even::<L>(kept, half, sticky), b - g.padding);
                carry[k] = L::wide_add_n(high, up);
                unsafe { L::store(limb::<HEAD>(head, res, g.active - 1).add(at(k)), L::shl(digit, g.padding)) };
            }
        }
        g.active - 1
    };
    for d in (0..top).rev() {
        for (k, carry) in carry.iter_mut().enumerate() {
            let x = load(d as i64 + g.limb_offset, at(k));
            let digit = if WHOLE {
                let u = L::wide_add_n(L::wide_add(x, *carry), L::splat(1 << (b - 1)));
                *carry = L::wide_sra(u, b);
                L::sub(L::and(L::wide_low(u), L::splat(low_mask(b))), L::splat(1 << (b - 1)))
            } else {
                let (low, high) = split::<L, false>(x, *carry, b, g.lsh);
                let (digit, up) = center::<L>(low, b);
                *carry = L::wide_add_n(high, up);
                digit
            };
            unsafe { L::store(limb::<HEAD>(head, res, d).add(at(k)), digit) };
        }
    }
    for d in g.active..size {
        for k in 0..K {
            unsafe { L::store(limb::<HEAD>(head, res, d).add(at(k)), L::splat(0)) };
        }
    }
    unsafe { below.rest(g.remainder_limbs::<WHOLE>(), i) };
}

// Inlined, the tile bodies cost the cross walk beside them 1-3%.
#[inline(never)]
unsafe fn same_base<L, T, const WHOLE: bool, const HEAD: bool>(
    g: &SameBase,
    res: LimbsMut<i64>,
    head: LimbsMut<i64>,
    a: Limbs<L::Word>,
    len: usize,
) where
    L: NormalizeLanes,
    T: NormalizeLanes<Word = L::Word>,
{
    let full = len - len % L::WIDTH;
    let lines = a.size + res.size + if HEAD { head.size } else { 0 };
    // A block's limb lines, a power-of-two stride apart, share one L1 set: past its 8 ways, walk tiles.
    let tiled = if lines > TILE_MIN_LINES {
        full - full % (TILE * L::WIDTH)
    } else {
        0
    };
    for i in (0..tiled).step_by(TILE * L::WIDTH) {
        unsafe { same_base_tile::<L, Discard, WHOLE, HEAD, TILE>(g, res, head, &mut Discard, a, i) };
    }
    for i in (tiled..full).step_by(L::WIDTH) {
        unsafe { same_base_tile::<L, Discard, WHOLE, HEAD, 1>(g, res, head, &mut Discard, a, i) };
    }
    for i in full..len {
        unsafe { same_base_tile::<T, Discard, WHOLE, HEAD, 1>(g, res, head, &mut Discard, a, i) };
    }
}

/// [`same_base`] into the column `head` then `res` make, and the remainder of its rounding into `rem`, which the
/// walk writes as it goes: the limbs of `rem` it writes count among the lines of a block.
#[inline(never)]
unsafe fn same_base_carry<L, T, const WHOLE: bool>(
    g: &SameBase,
    res: LimbsMut<i64>,
    head: LimbsMut<i64>,
    rem: LimbsMut<i64>,
    a: Limbs<L::Word>,
    len: usize,
) where
    L: NormalizeLanes,
    T: NormalizeLanes<Word = L::Word>,
{
    let full = len - len % L::WIDTH;
    let lines = a.size + res.size + head.size + rem.size.min(g.remainder_limbs::<WHOLE>());
    let tiled = if lines > TILE_MIN_LINES {
        full - full % (TILE * L::WIDTH)
    } else {
        0
    };
    for i in (0..tiled).step_by(TILE * L::WIDTH) {
        unsafe { same_base_tile::<L, _, WHOLE, true, TILE>(g, res, head, &mut Remainder::<L, TILE>::new(g, rem), a, i) };
    }
    for i in (tiled..full).step_by(L::WIDTH) {
        unsafe { same_base_tile::<L, _, WHOLE, true, 1>(g, res, head, &mut Remainder::<L, 1>::new(g, rem), a, i) };
    }
    for i in full..len {
        unsafe { same_base_tile::<T, _, WHOLE, true, 1>(g, res, head, &mut Remainder::<T, 1>::new(g, rem), a, i) };
    }
}

/// The source integer read as unsigned `base`-bit digits, lowest first.
struct Bits<L: NormalizeLanes> {
    a: Limbs<L::Word>,
    i: usize,
    base: u32,
    carry: L::W,
    buf: L::N,
    avail: u32,
    next: usize,
}

impl<L: NormalizeLanes> Bits<L> {
    #[inline(always)]
    unsafe fn refill(&mut self) {
        let s = self.a.size as i64 - 1 - self.next as i64;
        let (digit, carry) = split::<L, false>(unsafe { load_limb::<L>(self.a, s, self.i) }, self.carry, self.base, 0);
        self.carry = carry;
        self.buf = digit;
        self.avail = self.base;
        self.next += 1;
    }

    /// The next `n` bits, `1 <= n <= 63`.
    #[inline(always)]
    unsafe fn take(&mut self, n: u32) -> L::N {
        let mut value = L::splat(0);
        let mut got = 0;
        while got < n {
            if self.avail == 0 {
                unsafe { self.refill() };
            }
            let t = (n - got).min(self.avail);
            value = L::or(value, L::shl(L::and(self.buf, L::splat(low_mask(t))), got));
            self.buf = L::srl(self.buf, t);
            self.avail -= t;
            got += t;
        }
        value
    }

    /// Drops `n` bits; 1 in every lane where one of them was set.
    #[inline(always)]
    unsafe fn skip(&mut self, mut n: u64) -> L::N {
        let mut sticky = L::splat(0);
        while n > 0 {
            if self.avail == 0 {
                unsafe { self.refill() };
            }
            let t = n.min(self.avail as u64) as u32;
            sticky = L::or(sticky, L::ne_zero(L::and(self.buf, L::splat(low_mask(t)))));
            self.buf = L::srl(self.buf, t);
            self.avail -= t;
            n -= t as u64;
        }
        sticky
    }
}

/// The next `width` output bits: zero bits entering below the source first, then source bits.
#[inline(always)]
unsafe fn window<L: NormalizeLanes>(zeros: &mut u64, width: u32, bits: &mut Bits<L>) -> L::N {
    let z = (*zeros).min(width as u64) as u32;
    *zeros -= z as u64;
    if z < width {
        L::shl(unsafe { bits.take(width - z) }, z)
    } else {
        L::splat(0)
    }
}

/// With `HEAD` the destination is the column `head` then `res` make, which `g` is the plan of.
#[inline(always)]
unsafe fn cross_block<L: NormalizeLanes, const HEAD: bool>(
    g: &Cross,
    res: LimbsMut<i64>,
    head: LimbsMut<i64>,
    a: Limbs<L::Word>,
    i: usize,
) {
    let size = res.size + if HEAD { head.size } else { 0 };
    let mut bits = Bits::<L> {
        a,
        i,
        base: g.a_base,
        carry: L::zero(),
        buf: L::splat(0),
        avail: 0,
        next: 0,
    };
    let (mut sticky, mut half, mut zeros) = (L::splat(0), L::splat(0), 0u64);
    if g.drop > 0 {
        sticky = unsafe { bits.skip(g.drop as u64 - 1) };
        half = unsafe { bits.take(1) };
    } else {
        zeros = g.drop.unsigned_abs();
    }
    let w = g.res_base - g.padding;
    let kept = unsafe { window(&mut zeros, w, &mut bits) };
    let (digit, mut up) = center::<L>(round_even::<L>(kept, half, sticky), w);
    unsafe { L::store(limb::<HEAD>(head, res, g.active - 1).add(i), L::shl(digit, g.padding)) };
    for d in (0..g.active - 1).rev() {
        let x = L::add(unsafe { window(&mut zeros, g.res_base, &mut bits) }, up);
        let (digit, carry) = center::<L>(x, g.res_base);
        up = carry;
        unsafe { L::store(limb::<HEAD>(head, res, d).add(i), digit) };
    }
    for d in g.active..size {
        unsafe { L::store(limb::<HEAD>(head, res, d).add(i), L::splat(0)) };
    }
}

/// Writes `canon(a * 2^offset, res_base2k, res_k, res.size)` over `len` coefficients, ties
/// to even, with lanes `L` and the last `len % L::WIDTH` coefficients with `T`.
/// Every source coefficient is bounded by `|a| <= 2^62` on i64 words and `|a| <= 2^126` on i128 words.
///
/// # Safety
/// Every limb of `res` and `a` is valid for `len` coefficients. `res` overlaps `a` only as the
/// same column (same `ptr`, `stride` and `size`) with `a_base2k == res_base2k` and
/// `offset < res_base2k`.
pub unsafe fn normalize_blocked_portable<L, T>(
    res: LimbsMut<i64>,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: Limbs<L::Word>,
    a_base2k: usize,
    len: usize,
) where
    L: NormalizeLanes,
    T: NormalizeLanes<Word = L::Word>,
{
    unsafe { normalize_blocked::<L, T, false>(res, LimbsMut::none(), res_base2k, res_k, offset, a, a_base2k, len) }
}

/// [`normalize_blocked_portable`], and with `HEAD` into the column `head` then `res` make, at the precision
/// `res_k` reaches below the limbs of `head`:
/// `(head, res) = canon(a * 2^(offset - res_base2k * head.size), res_base2k, res_base2k * head.size + res_k, head.size + res.size)`.
///
///
/// # Safety
/// As [`normalize_blocked_portable`], and with `HEAD` every limb of `head` is valid for `len` coefficients and
/// overlaps neither `res` nor `a`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn normalize_blocked<L, T, const HEAD: bool>(
    res: LimbsMut<i64>,
    head: LimbsMut<i64>,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: Limbs<L::Word>,
    a_base2k: usize,
    len: usize,
) where
    L: NormalizeLanes,
    T: NormalizeLanes<Word = L::Word>,
{
    const { assert!(T::WIDTH == 1) };
    assert!((1..=64).contains(&res_base2k), "normalize: destination radix out of range");
    assert!((1..=127).contains(&a_base2k), "normalize: source radix out of range");
    assert!(res_k <= res.size * res_base2k, "normalize: precision exceeds the destination");
    // The limbs of `head` are above those of `res`: the precision and the offset count from its first.
    let lift = if HEAD { head.size * res_base2k } else { 0 };
    let size = res.size + if HEAD { head.size } else { 0 };
    let (res_k, offset) = (res_k + lift, offset.checked_sub(lift as i64));
    let full = len - len % L::WIDTH;
    // An offset below every word is a source below every limb.
    let plan = offset.map_or(Plan::Zero, |offset| plan(res_base2k, res_k, offset, a.size, a_base2k));
    match plan {
        Plan::Zero => {
            for j in 0..size {
                unsafe { std::ptr::write_bytes(limb::<HEAD>(head, res, j), 0, len) };
            }
        }
        Plan::Same(g) if g.whole() => unsafe { same_base::<L, T, true, HEAD>(&g, res, head, a, len) },
        Plan::Same(g) => unsafe { same_base::<L, T, false, HEAD>(&g, res, head, a, len) },
        Plan::Cross(g) => {
            for i in (0..full).step_by(L::WIDTH) {
                unsafe { cross_block::<L, HEAD>(&g, res, head, a, i) };
            }
            for i in full..len {
                unsafe { cross_block::<T, HEAD>(&g, res, head, a, i) };
            }
        }
        Plan::Exact => {
            for i in 0..len {
                let source = |j: usize| unsafe { a.ptr.add(j * a.stride + i).read() }.to_i128();
                let output = |j: usize, digit: i64| unsafe { limb::<HEAD>(head, res, j).add(i).write(digit) };
                let offset = offset.expect("a plan has an offset");
                normalize_exact(source, a.size, a_base2k, size, res_base2k, res_k, offset, output);
            }
        }
    }
}

/// The limbs of the source a rounding at precision `res_k` leaves below it, on the grid of the value it rounds:
/// limb `t` of the remainder is the limb `t` below the one that holds `res_k`.
#[derive(Clone, Copy)]
struct Dropped {
    base: u32,
    lsh: u32,
    /// Bits the limb that holds `res_k` has below it.
    padding: u32,
    /// Source position of the lowest limb, the last of the source.
    low: i64,
    /// Remainder limb the lowest limb is.
    span: usize,
    /// Remainder limbs above those the walk reads: the source is too far below them, and each is the last one
    /// the walk writes again, which is zero from a radix width of 2 on.
    zeros: usize,
}

impl Dropped {
    /// As [`SameBase::whole`].
    fn whole(&self) -> bool {
        self.lsh == 0 && (2..=62).contains(&self.base)
    }
}

/// The walk of the remainder on `limbs` limbs, `None` when all of them are zero: a rounding that drops no bit, or
/// limbs the source is too far below at a radix width of 2 or more. At a radix width of 1 a limb is 0 or -1, and
/// those above a positive value are -1 however far.
fn dropped(res_k: usize, offset: i64, a_size: usize, a_base2k: usize, limbs: usize) -> Option<Dropped> {
    let b = a_base2k as i64;
    let kept = res_k.div_ceil(a_base2k);
    // The limb that holds `res_k`, as a source position, and the limbs from it down to the last of the source.
    let boundary: i128 = kept as i128 - 1 + offset.div_euclid(b) as i128;
    let span: i128 = a_size as i128 - 1 - boundary;
    if span < 0 {
        return None;
    }
    let walked: i128 = a_size as i128 + MAX_EXTRA_LIMBS;
    let zeros: i128 = (span - walked).max(0);
    if zeros >= limbs as i128 && a_base2k >= 2 {
        return None;
    }
    Some(Dropped {
        base: a_base2k as u32,
        lsh: offset.rem_euclid(b) as u32,
        padding: (kept * a_base2k - res_k) as u32,
        low: a_size as i64 - 1,
        span: span as usize,
        zeros: zeros as usize,
    })
}

/// The remainder of one block from coefficient `i`: the limbs of the source below the precision, centered from
/// the lowest, less the unit the rounding adds where it rounds up.
#[inline(always)]
unsafe fn remainder_block<L: NormalizeLanes, const WHOLE: bool>(g: &Dropped, rem: LimbsMut<i64>, a: Limbs<L::Word>, i: usize) {
    let (b, p) = (g.base, g.padding);
    let store = |t: usize, x: L::N| {
        if t < rem.size {
            unsafe { L::store(rem.ptr.add(t * rem.stride + i), x) }
        }
    };
    let load = |t: usize| unsafe { load_limb::<L>(a, g.low - (g.span - t) as i64, i) };
    let (mut carry, mut up) = (L::zero(), L::splat(0));
    let (mut sticky, mut half) = (L::splat(0), L::splat(0));
    let mut last = L::splat(0);
    for t in (g.zeros.max(1)..=g.span).rev() {
        let (low, high) = split::<L, WHOLE>(load(t), carry, b, g.lsh);
        carry = high;
        if p == 0 && t == 1 {
            half = L::srl(low, b - 1);
            sticky = L::or(sticky, L::ne_zero(L::and(low, L::splat(low_mask(b - 1)))));
        } else {
            sticky = L::or(sticky, L::ne_zero(low));
        }
        let (digit, unit) = center::<L>(L::add(low, up), b);
        up = unit;
        last = digit;
        store(t, digit);
    }
    if g.zeros == 0 {
        // The limb that holds the precision: its bits below it, less the unit where ties to even rounds up.
        let (low, _) = split::<L, WHOLE>(load(0), carry, b, g.lsh);
        let (odd, below) = if p > 0 {
            half = L::and(L::srl(low, p - 1), L::splat(1));
            sticky = L::or(sticky, L::ne_zero(L::and(low, L::splat(low_mask(p - 1)))));
            (L::and(L::srl(low, p), L::splat(1)), L::and(low, L::splat(low_mask(p))))
        } else {
            (L::and(low, L::splat(1)), L::splat(0))
        };
        let round = L::and(half, L::or(sticky, odd));
        // Within its digit from a radix width of 2 on, and centered modulo the radix as a first limb is.
        let top = L::add(L::sub(L::add(below, up), L::shl(round, p)), L::splat(1i64 << (b - 1)));
        store(0, L::sub(L::and(top, L::splat(low_mask(b))), L::splat(1i64 << (b - 1))));
    }
    // The limbs above those walked read sign extension alone, as the last ones walked did, the first limb less a
    // rounding that goes up under a negative value alone: each is the last one walked again.
    for t in 0..g.zeros.min(rem.size) {
        store(t, last);
    }
    for t in g.span + 1..rem.size {
        store(t, L::splat(0));
    }
}

#[inline(never)]
unsafe fn remainder_blocks<L, T, const WHOLE: bool>(g: &Dropped, rem: LimbsMut<i64>, a: Limbs<L::Word>, len: usize)
where
    L: NormalizeLanes,
    T: NormalizeLanes<Word = L::Word>,
{
    let full = len - len % L::WIDTH;
    for i in (0..full).step_by(L::WIDTH) {
        unsafe { remainder_block::<L, WHOLE>(g, rem, a, i) };
    }
    for i in full..len {
        unsafe { remainder_block::<T, WHOLE>(g, rem, a, i) };
    }
}

/// Coefficients a carry is taken over at a time where its remainder is a walk of its own: whole tiles of every
/// lane width, so the limbs of the source that walk reads are those the rounding before it left in cache.
const CARRY_CHUNK: usize = TILE * 16;

/// [`normalize_portable`], and the carry of its rounding. With `v` the value of the limbs of `a` that weigh less
/// than one once scaled by `2^offset`, those from limb `max(0, floor(offset / a_base2k))`, `b = res_base2k` and
/// `m = quotient.size`:
///
/// - `(quotient, res) = canon(v * 2^(-b * m), b, b * m + res_k, m + res.size)`: `res` is what
///   [`normalize_portable`] writes, which the limbs above those of `v` do not reach, and `quotient` the limbs
///   above it, `rnd(v, res_k)` less the value of `res`, modulo `2^(b * m)`: what the limbs of `v` carry out of
///   the output;
/// - `remainder`, when one is given, holds `canon((v - rnd(v, res_k)) * 2^(a_base2k * (l - 1)), a_base2k, a_base2k * r, r)`
///   with `l = ceil(res_k / a_base2k)` and `r` its limbs ([`rounding_remainder_size`](poulpy_hal::layouts::rounding_remainder_size)): on the limbs of `v` at
///   the radix of the source, from the one that holds `res_k` down. A `remainder` of fewer limbs holds the first
///   of them, and one of more is zero past them.
///
/// At one radix the walk that rounds writes the remainder as it goes. Across two radixes, and for a source too
/// far below the destination for the rounding to read it, the remainder is a second walk, over the limbs below
/// the precision.
///
/// # Safety
/// As [`normalize_blocked_portable`], with `res` apart from `a`. Every limb of `quotient` and of `remainder` is
/// valid for `len` coefficients, and overlaps no other operand.
#[allow(clippy::too_many_arguments)]
pub unsafe fn normalize_carry_portable<L, WL>(
    res: LimbsMut<i64>,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: Limbs<L::Word>,
    a_base2k: usize,
    len: usize,
    quotient: LimbsMut<i64>,
    remainder: Option<LimbsMut<i64>>,
) where
    L: NormalizeLanes,
    WL: NormalizeLanes<Word = L::Word>,
{
    assert!(quotient.size >= 1, "normalize: the quotient has no limb");
    assert!(
        (1..=63).contains(&a_base2k),
        "normalize: source radix out of range for a carry"
    );
    // A limb of the source that weighs an integer is above the output and no part of what is carried out of it:
    // the walk reads the source from the first limb that weighs less than one.
    let integer = offset.div_euclid(a_base2k as i64).clamp(0, a.size as i64) as usize;
    let (a, offset) = (
        Limbs {
            ptr: a.ptr.wrapping_add(integer * a.stride),
            stride: a.stride,
            size: a.size - integer,
        },
        offset - (integer * a_base2k) as i64,
    );
    if a.size == 0 {
        for limbs in [Some(res), Some(quotient), remainder].into_iter().flatten() {
            for t in 0..limbs.size {
                unsafe { std::ptr::write_bytes(limbs.ptr.add(t * limbs.stride), 0, len) };
            }
        }
        return;
    }
    let taken = remainder.map_or(0, |rem| {
        rem.size
            .min(poulpy_hal::layouts::rounding_remainder_size(res_k, offset, a.size, a_base2k))
    });
    let blocked = a_base2k != res_base2k || a.size + res.size + quotient.size + taken <= TILE_MIN_LINES;
    // The plan of the rounding with the quotient above its output, as `normalize_blocked` makes it: at one radix
    // its walk writes the remainder as it goes.
    let lift = quotient.size * res_base2k;
    let fused = remainder.and_then(|rem| {
        assert!(res_k <= res.size * res_base2k, "normalize: precision exceeds the destination");
        match plan(res_base2k, res_k + lift, offset.checked_sub(lift as i64)?, a.size, a_base2k) {
            Plan::Same(g) => Some((rem, g)),
            _ => None,
        }
    });
    if let Some((rem, g)) = &fused {
        unsafe {
            match (blocked, g.whole()) {
                (true, true) => same_base_carry::<WL, PortableLanes<L::Word, 1>, true>(g, res, quotient, *rem, a, len),
                (true, false) => same_base_carry::<WL, PortableLanes<L::Word, 1>, false>(g, res, quotient, *rem, a, len),
                (false, true) => same_base_carry::<L, PortableLanes<L::Word, 1>, true>(g, res, quotient, *rem, a, len),
                (false, false) => same_base_carry::<L, PortableLanes<L::Word, 1>, false>(g, res, quotient, *rem, a, len),
            }
        }
        return;
    }
    // The walk of the remainder on its own, for a rounding across two radixes or of a source too far below.
    let walk = remainder.and_then(|rem| Some((rem, dropped(res_k, offset, a.size, a_base2k, rem.size)?)));
    if let (Some(rem), None) = (remainder, &walk) {
        for t in 0..rem.size {
            unsafe { std::ptr::write_bytes(rem.ptr.add(t * rem.stride), 0, len) };
        }
    }
    for start in (0..len).step_by(CARRY_CHUNK) {
        let count = CARRY_CHUNK.min(len - start);
        let (res, head, a) = (res.at_coeff(start), quotient.at_coeff(start), a.at_coeff(start));
        unsafe {
            if blocked {
                normalize_blocked::<WL, PortableLanes<L::Word, 1>, true>(res, head, res_base2k, res_k, offset, a, a_base2k, count)
            } else {
                normalize_blocked::<L, PortableLanes<L::Word, 1>, true>(res, head, res_base2k, res_k, offset, a, a_base2k, count)
            }
            if let Some((rem, g)) = &walk {
                let rem = rem.at_coeff(start);
                if g.whole() {
                    remainder_blocks::<WL, PortableLanes<L::Word, 1>, true>(g, rem, a, count)
                } else {
                    remainder_blocks::<WL, PortableLanes<L::Word, 1>, false>(g, rem, a, count)
                }
            }
        }
    }
}

/// Scalar path for radixes past 63: quantizes once at `res_k`, then emits centered digits with
/// zero precision padding.
#[allow(clippy::too_many_arguments)]
fn normalize_exact<F: FnMut(usize) -> i128, G: FnMut(usize, i64)>(
    mut source: F,
    a_size: usize,
    a_base2k: usize,
    res_size: usize,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    mut output: G,
) {
    let (active_size, precision_padding) = if res_k == res_size * res_base2k {
        (res_size, 0)
    } else {
        let active_size = res_k.div_ceil(res_base2k);
        (active_size, active_size * res_base2k - res_k)
    };
    let mask = (1u128 << a_base2k) - 1;
    let mut left = a_size;
    let mut carry = 0i128;
    let mut pending = 0u128;
    let mut available = 0usize;
    // A discarding read returns 1 when one of the dropped bits was set.
    let mut read = |mut count: i128, discard: bool| {
        let mut result = 0u128;
        let mut written = 0usize;
        while count != 0 {
            if available == 0 {
                if discard && left == 0 && (carry == 0 || carry == -1) {
                    result |= (carry == -1) as u128;
                    break;
                }
                if left != 0 {
                    left -= 1;
                    let a = source(left);
                    let low = (a as u128 & mask) + (carry as u128 & mask);
                    carry = (a >> a_base2k) + (carry >> a_base2k) + (low >> a_base2k) as i128;
                    pending = low & mask;
                } else {
                    pending = carry as u128 & mask;
                    carry >>= a_base2k;
                }
                available = a_base2k;
            }
            let take = count.min(available as i128) as usize;
            if discard {
                result |= (pending & ((1u128 << take) - 1) != 0) as u128;
            } else {
                result |= (pending & ((1u128 << take) - 1)) << written;
                written += take;
            }
            pending >>= take;
            available -= take;
            count -= take as i128;
        }
        result
    };
    let drop = a_size as i128 * a_base2k as i128 - res_k as i128 - offset as i128;
    let (mut half, mut sticky) = (0u128, 0u128);
    let mut padding = 0i128;
    if drop > 0 {
        sticky = read(drop - 1, true);
        half = read(1, false);
    } else {
        padding = -drop;
    }
    let mut rounding = 0u128;
    let mut first = true;
    let mut add_round = |raw: u128, rounding: u128| -> u128 {
        if std::mem::take(&mut first) {
            raw + (half & (sticky | (raw & 1)))
        } else {
            raw + rounding
        }
    };
    let mut full_size = active_size;
    if precision_padding != 0 {
        full_size -= 1;
        let width = res_base2k - precision_padding;
        let zeroes = padding.min(width as i128) as usize;
        padding -= zeroes as i128;
        let value = add_round(read((width - zeroes) as i128, false) << zeroes, rounding);
        rounding = (value + (1u128 << (width - 1))) >> width;
        output(
            full_size,
            ((value as i128 - ((rounding as i128) << width)) << precision_padding) as i64,
        );
    }
    let half = 1u128 << (res_base2k - 1);
    for j in (0..full_size).rev() {
        let zeroes = padding.min(res_base2k as i128) as usize;
        padding -= zeroes as i128;
        let value = add_round(read((res_base2k - zeroes) as i128, false) << zeroes, rounding);
        rounding = (value + half) >> res_base2k;
        output(j, (value as i128 - ((rounding as i128) << res_base2k)) as i64);
    }
    for j in active_size..res_size {
        output(j, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `f(res, a, n)` on `a` laid out limb by limb; returns the `size` output limbs per coefficient.
    fn layout<S: NormalizeWord>(a: &[Vec<S>], size: usize, f: impl FnOnce(LimbsMut<i64>, Limbs<S>, usize)) -> Vec<Vec<i64>> {
        let n = a.first().map_or(1, Vec::len);
        let src: Vec<S> = a.iter().flatten().copied().collect();
        let mut dst = vec![0x5a5a_i64; size * n];
        f(
            LimbsMut {
                ptr: dst.as_mut_ptr(),
                stride: n,
                size,
            },
            Limbs {
                ptr: src.as_ptr(),
                stride: n,
                size: a.len(),
            },
            n,
        );
        (0..n).map(|i| (0..size).map(|j| dst[j * n + i]).collect()).collect()
    }

    /// The portable driver over the coefficients of the given limbs.
    fn run<S: NormalizeWord>(a: &[Vec<S>], ka: usize, kr: usize, k: usize, size: usize, offset: i64) -> Vec<Vec<i64>> {
        layout(a, size, |res, src, n| unsafe {
            normalize_portable::<S::Lanes, S::WideLanes>(res, kr, k, offset, src, ka, n)
        })
    }

    /// The driver against the forced split path, same base, offset a whole number of limbs.
    fn pin_whole_limbs<S: NormalizeWord>(a: &[Vec<S>], b: usize, k: usize, size: usize, offset: i64) {
        let Plan::Same(g) = plan(b, k, offset, a.len(), b) else {
            panic!("b={b} k={k} offset={offset}: not a same-base plan")
        };
        assert_eq!(g.whole(), (2..=62).contains(&b), "b={b} offset={offset}");
        let general = layout(a, size, |res, src, n| unsafe {
            same_base::<S::Lanes, PortableLanes<S, 1>, false, false>(&g, res, LimbsMut::none(), src, n)
        });
        assert_eq!(
            run(a, b, b, k, size, offset),
            general,
            "b={b} k={k} size={size} offset={offset}"
        );
    }

    /// `size` limbs of `n` coefficients: the `±2^62` input bounds and random words between.
    fn sample(size: usize, n: usize, state: &mut u64) -> Vec<Vec<i64>> {
        (0..size)
            .map(|_| {
                (0..n)
                    .map(|t| match t % 4 {
                        0 => -(1i64 << 62),
                        1 => 1i64 << 62,
                        _ => {
                            *state ^= *state << 13;
                            *state ^= *state >> 7;
                            *state ^= *state << 17;
                            *state as i64 >> 1
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn widen(limbs: &[Vec<i64>]) -> Vec<Vec<i128>> {
        limbs
            .iter()
            .map(|l| l.iter().map(|&x| ((x as i128) << 63) + x as i128).collect())
            .collect()
    }

    #[test]
    fn whole_limb_fast_path_matches_split_path() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for b in [1usize, 2, 62, 63] {
            let limbs = sample(3, 11, &mut state);
            let wide = widen(&limbs);
            for offset in [0, -(b as i64)] {
                for k in [3 * b, 3 * b - 1, b + 1] {
                    for size in [3, 4] {
                        pin_whole_limbs(&limbs, b, k, size, offset);
                        pin_whole_limbs(&wide, b, k, size, offset);
                    }
                }
            }
        }
    }

    /// Tiles, leftover blocks and the tail against the driver one coefficient at a time, and in place.
    #[test]
    fn tiled_walk_matches_single_coefficients() {
        fn single<S: NormalizeWord>(a: &[Vec<S>], size: usize, b: usize, k: usize, offset: i64) -> Vec<Vec<i64>> {
            layout(a, size, |res, src, n| {
                for i in 0..n {
                    let res = LimbsMut {
                        ptr: res.ptr.wrapping_add(i),
                        ..res
                    };
                    let src = Limbs {
                        ptr: src.ptr.wrapping_add(i),
                        ..src
                    };
                    unsafe { normalize_blocked_portable::<S::Lanes, PortableLanes<S, 1>>(res, b, k, offset, src, b, 1) };
                }
            })
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        // At least two tiles, three leftover blocks and a tail at every lane width.
        let n = 2 * TILE * 8 + 3 * 8 + 5;
        let size = 6;
        let limbs = sample(size, n, &mut state);
        let wide = widen(&limbs);
        for b in [17usize, 50, 62] {
            for k in [size * b, size * b - 5, 2 * b + 1] {
                for offset in [0, 1, b as i64, -(b as i64), -(b as i64) - 1] {
                    let want = single(&limbs, size, b, k, offset);
                    assert_eq!(run(&limbs, b, b, k, size, offset), want, "b={b} k={k} offset={offset}");
                    assert_eq!(
                        run(&wide, b, b, k, size, offset),
                        single(&wide, size, b, k, offset),
                        "wide b={b} k={k} offset={offset}"
                    );
                    // In place needs `offset < b`.
                    if offset >= b as i64 {
                        continue;
                    }
                    let mut buf = limbs.concat();
                    let ptr = buf.as_mut_ptr();
                    unsafe {
                        normalize_blocked_portable::<<i64 as NormalizeWord>::Lanes, PortableLanes<i64, 1>>(
                            LimbsMut { ptr, stride: n, size },
                            b,
                            k,
                            offset,
                            Limbs {
                                ptr: ptr.cast_const(),
                                stride: n,
                                size,
                            },
                            b,
                            n,
                        )
                    };
                    let in_place: Vec<Vec<i64>> = (0..n).map(|i| (0..size).map(|j| buf[j * n + i]).collect()).collect();
                    assert_eq!(in_place, want, "in place b={b} k={k} offset={offset}");
                }
            }
            // Fewer destination limbs than source limbs, still past the line threshold.
            let k = 4 * b;
            assert_eq!(
                run(&limbs, b, b, k, 4, b as i64),
                single(&limbs, 4, b, k, b as i64),
                "size 4 b={b}"
            );
        }
    }

    /// The scalar path, which no lane code shares, over the coefficients of the given limbs.
    fn exact<S: NormalizeWord>(a: &[Vec<S>], ka: usize, kr: usize, k: usize, size: usize, offset: i64) -> Vec<Vec<i64>> {
        let n = a.first().map_or(1, Vec::len);
        (0..n)
            .map(|i| {
                let mut res = vec![0x5a5a_i64; size];
                normalize_exact(
                    |j| a[j][i].to_i128(),
                    a.len(),
                    ka,
                    size,
                    kr,
                    k,
                    offset,
                    |j, digit| res[j] = digit,
                );
                res
            })
            .collect()
    }

    /// The output, the quotient on `m` limbs and the remainder on `r` limbs the carry driver writes.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn carry<S: NormalizeWord>(
        a: &[Vec<S>],
        ka: usize,
        kr: usize,
        k: usize,
        size: usize,
        offset: i64,
        m: usize,
        r: Option<usize>,
    ) -> (Vec<Vec<i64>>, Vec<Vec<i64>>, Option<Vec<Vec<i64>>>) {
        let n = a.first().map_or(1, Vec::len);
        let src: Vec<S> = a.iter().flatten().copied().collect();
        let (mut res, mut quotient) = (vec![0x5a5a_i64; size * n], vec![0x5a5a_i64; m * n]);
        let mut remainder = r.map(|r| vec![0x5a5a_i64; r * n]);
        let dst = |buf: &mut Vec<i64>, size: usize| LimbsMut {
            ptr: buf.as_mut_ptr(),
            stride: n,
            size,
        };
        unsafe {
            normalize_carry_portable::<S::Lanes, S::WideLanes>(
                dst(&mut res, size),
                kr,
                k,
                offset,
                Limbs {
                    ptr: src.as_ptr(),
                    stride: n,
                    size: a.len(),
                },
                ka,
                n,
                dst(&mut quotient, m),
                remainder.as_mut().zip(r).map(|(buf, r)| dst(buf, r)),
            )
        };
        let coeffs =
            |buf: &[i64], size: usize| -> Vec<Vec<i64>> { (0..n).map(|i| (0..size).map(|j| buf[j * n + i]).collect()).collect() };
        (
            coeffs(&res, size),
            coeffs(&quotient, m),
            remainder.as_deref().zip(r).map(|(buf, r)| coeffs(buf, r)),
        )
    }

    /// The remainder on `r` limbs from its definition, by the scalar path: the value of the limbs that weigh less
    /// than one, from the limb that holds `k` down, less its rounding at `k`, made canonical.
    fn remainder_of<S: NormalizeWord>(a: &[Vec<S>], ka: usize, k: usize, offset: i64, r: usize) -> Vec<Vec<i64>> {
        // The limbs of the source that weigh less than one, as for the quotient: the rounding is theirs.
        let integer = offset.div_euclid(ka as i64).clamp(0, a.len() as i64) as usize;
        let (n, a, offset) = (a[0].len(), &a[integer..], offset - (integer * ka) as i64);
        if a.is_empty() {
            return vec![vec![0i64; r]; n];
        }
        let kept = k.div_ceil(ka);
        let lift = offset + (ka * kept) as i64 - ka as i64;
        let below = exact(a, ka, ka, ka * r, r, lift);
        // The bits of that limb the precision keeps.
        let rounded = exact(a, ka, ka, ka - (kept * ka - k), 1, lift);
        let error: Vec<Vec<i128>> = (0..r)
            .map(|j| {
                below
                    .iter()
                    .zip(&rounded)
                    .map(|(x, y)| x[j] as i128 - if j == 0 { y[0] as i128 } else { 0 })
                    .collect()
            })
            .collect();
        exact(&error, ka, ka, ka * r, r, 0)
    }

    #[test]
    fn the_scalar_path_is_the_walk() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let limbs = sample(4, 3 * 8 + 5, &mut state);
        let wide = widen(&limbs);
        for (ka, kr) in [
            (1usize, 1usize),
            (2, 2),
            (17, 17),
            (62, 62),
            (63, 63),
            (17, 50),
            (50, 17),
            (63, 2),
            (3, 62),
        ] {
            for k in [0, 1, kr, 3 * kr - 1, 3 * kr] {
                for offset in [0, 1, -1, ka as i64, -(ka as i64) - 3, 2 * ka as i64 + 1] {
                    assert_eq!(
                        run(&limbs, ka, kr, k, 3, offset),
                        exact(&limbs, ka, kr, k, 3, offset),
                        "ka={ka} kr={kr} k={k} offset={offset}"
                    );
                    assert_eq!(
                        run(&wide, ka, kr, k, 3, offset),
                        exact(&wide, ka, kr, k, 3, offset),
                        "wide ka={ka} kr={kr} k={k} offset={offset}"
                    );
                }
            }
        }
    }

    /// The carry against its definition on the scalar path: the quotient is the limbs above the output of the
    /// same rounding with room above it, and the remainder the limbs below the precision less their rounding.
    fn pin_carry<S: NormalizeWord>(a: &[Vec<S>], ka: usize, kr: usize, k: usize, size: usize, offset: i64, m: usize) {
        let at = format!("ka={ka} kr={kr} k={k} size={size} offset={offset} m={m}");
        // The limbs of the source that weigh less than one: the quotient is what they carry out of the output.
        let integer = offset.div_euclid(ka as i64).clamp(0, a.len() as i64) as usize;
        let whole = match &a[integer..] {
            [] => vec![vec![0i64; m + size]; a[0].len()],
            below => exact(
                below,
                ka,
                kr,
                kr * m + k,
                m + size,
                offset - (integer * ka) as i64 - (kr * m) as i64,
            ),
        };
        let r = poulpy_hal::layouts::rounding_remainder_size(k, offset, a.len(), ka);
        // A remainder of its limbs, of one fewer and of two more, and none.
        for limbs in [Some(r.max(1)), r.checked_sub(1).filter(|r| *r > 0), Some(r + 2), None] {
            let (res, quotient, remainder) = carry(a, ka, kr, k, size, offset, m, limbs);
            assert_eq!(res, run(a, ka, kr, k, size, offset), "output {at}");
            let got: Vec<Vec<i64>> = quotient.iter().zip(&res).map(|(q, x)| [q.as_slice(), x].concat()).collect();
            assert_eq!(got, whole, "quotient {at}");
            let Some(limbs) = limbs else { continue };
            let want: Vec<Vec<i64>> = remainder_of(a, ka, k, offset, r.max(1))
                .into_iter()
                .map(|mut digits| {
                    digits.resize(limbs, 0);
                    digits
                })
                .collect();
            assert_eq!(remainder.unwrap(), want, "remainder on {limbs} of {r} limbs {at}");
        }
    }

    #[test]
    fn a_carry_is_the_limbs_above_the_output_and_those_below_the_precision() {
        let mut state = 0x0bad_cafe_dead_beefu64;
        let sweep = |size: usize, n: usize, radixes: &[(usize, usize)], state: &mut u64| {
            let limbs = sample(size, n, state);
            let wide = widen(&limbs);
            for &(ka, kr) in radixes {
                for k in [0, 1, kr, 2 * kr + 1, 3 * kr - 1, 3 * kr] {
                    for offset in [0, 1, -1, ka as i64, -(ka as i64) - 3, 2 * ka as i64 + 1] {
                        for m in [1, 3] {
                            pin_carry(&limbs, ka, kr, k, 3, offset, m);
                            pin_carry(&wide, ka, kr, k, 3, offset, m);
                        }
                    }
                }
            }
        };
        // Leftover blocks and a tail at every lane width, at every radix.
        let radixes = [
            (1usize, 1usize),
            (2, 2),
            (17, 17),
            (50, 50),
            (62, 62),
            (63, 63),
            (17, 50),
            (50, 17),
            (63, 2),
            (3, 62),
        ];
        for size in [1, 4] {
            sweep(size, 3 * 8 + 5, &radixes, &mut state);
        }
        // Past a chunk of the carry driver and the lines a walk tiles from.
        sweep(
            9,
            CARRY_CHUNK + 3 * 8 + 5,
            &[(17, 17), (62, 62), (63, 63), (50, 17)],
            &mut state,
        );
    }

    /// A source far below the precision: the remainder is the source, under limbs that are zero from a radix
    /// width of 2 on, and that are those of its sign at a radix width of 1, -1 above a positive value.
    #[test]
    fn a_remainder_far_above_its_source_is_its_sign_extension_there() {
        // A short remainder needs only its requested prefix, even at the smallest offset.
        #[cfg(target_pointer_width = "64")]
        for size in [0, 1] {
            let (_, _, rem) = carry(&[vec![1i64]], 1, 1, 1, 1, i64::MIN, 1, Some(size));
            assert_eq!(rem.unwrap(), [vec![-1; size]]);
        }
        let mut state = 0x7777_1234_4321_7777u64;
        let limbs = sample(2, 11, &mut state);
        for b in [1usize, 2, 3, 17, 62] {
            for k in [b, 0] {
                let offset = -(((MAX_EXTRA_LIMBS as usize + 9) * b) as i64) - 1;
                pin_carry(&limbs, b, b, k, 1, offset, 1);
                pin_carry(&widen(&limbs), b, b, k, 1, offset, 1);
            }
        }
    }

    /// Ties of both parities and of both signs, by hand at radix 16: `sum = out + quotient + error`.
    #[test]
    fn a_carry_tells_the_two_ends_of_a_tie_apart() {
        // (limbs of the sum, output, quotient, remainder) at precision 4 on one limb.
        let cases: [([i64; 2], i64, i64, [i64; 2]); 6] = [
            // 3.5 rounds to 4: the error is -1/2.
            ([3, 8], 4, 0, [0, -8]),
            // 2.5 rounds to 2: the error is +1/2.
            ([2, 8], 2, 0, [1, -8]),
            // -2.5 rounds to -2, and -3.5 to -4.
            ([-3, 8], -2, 0, [0, -8]),
            ([-4, 8], -4, 0, [1, -8]),
            // 9.25 is 9, which is -7 and a quotient of 1.
            ([9, 4], -7, 1, [0, 4]),
            // -8.75 is -9, which is 7 and a quotient of -1.
            ([-9, 4], 7, -1, [0, 4]),
        ];
        for (sum, out, quotient, remainder) in cases {
            let a: Vec<Vec<i64>> = sum.iter().map(|limb| vec![*limb]).collect();
            let got = carry(&a, 4, 4, 4, 1, 0, 1, Some(2));
            assert_eq!(
                got,
                (vec![vec![out]], vec![vec![quotient]], Some(vec![remainder.to_vec()])),
                "{sum:?}"
            );
            // sum = 16 * (out + 16 * quotient) + remainder, as integers of 8 bits below the point.
            let value = |limbs: &[i64]| limbs.iter().fold(0i64, |v, limb| 16 * v + limb);
            assert_eq!(value(&sum), 16 * (out + 16 * quotient) + value(&remainder), "{sum:?}");
        }
    }
}
