//! CKKS encoding on the device: slots to the coefficients of a plaintext as floats, and their quantization to limbs.
//!
//! The coefficients and the limbs are byte for byte those of the portable codec, by the integer arithmetic of
//! [`crate::float`]. The transform runs the stages of [`crate::ckks_decode`] backwards on the same twiddles.
//!
//! A value the plaintext cannot hold is refused before any write, so a quantization first launches a check, whose
//! verdict, one word, is all the host reads.

use cubecl::prelude::*;
use poulpy_ckks::{
    api::CKKSEncodingScalar,
    shaping::{ShapingProfile, conjugate_invariant},
};
use poulpy_hal::{
    GALOIS_GENERATOR_ROTATION,
    layouts::{Module, Ring},
};

use crate::{
    NTT4x30Gpu,
    ckks_decode::{Twiddles, floats, slot_position, turned_stages},
    ckks_round::{check_shaping, preimage, product, shaping_table},
    float::{FloatCell, Format, Soft, add, load, load_mut, mul, mul_add, negate, negate_if, power_of_two, store},
    runtime::{Binding, GpuBuf, GpuRef, GpuRuntime, Label, Word, access, download_binding, launch_floats, read_at, wipe_binding},
    znx::{Column, Columns, center, shift_right},
};

/// `|x| * 2^shift` rounded to an integer, ties away from zero, low word first, for a result of at most `2^127`.
#[cube]
fn magnitude<W: Word>(x: &Soft<W>, shift: i32, #[comptime] format: Format) -> (W, W) {
    if comptime!(format.wide()) {
        magnitude_wide(x, shift)
    } else {
        magnitude_narrow(x, shift)
    }
}

#[cube]
fn magnitude_wide<W: Word>(x: &Soft<W>, shift: i32) -> (W, W) {
    let down = 127i32 - x.exp - shift;
    let mut low = W::of(0u32);
    let mut high = W::of(0u32);
    let mut half = W::of(0u32);
    if down <= 0i32 {
        low = x.low;
        high = x.mant;
    } else if down < 64i32 {
        let by = u32::cast_from(down);
        low = W::right(x.low, by) | W::left(x.mant, 64u32 - by);
        high = W::right(x.mant, by);
        half = W::right(x.low, by - 1u32) & W::of(1u32);
    } else if down == 64i32 {
        low = x.mant;
        half = W::right(x.low, 63u32);
    } else if down < 128i32 {
        let by = u32::cast_from(down - 64i32);
        low = W::right(x.mant, by);
        half = W::right(x.mant, by - 1u32) & W::of(1u32);
    } else if down == 128i32 {
        half = W::right(x.mant, 63u32);
    }
    low += half;
    if low < half {
        high += W::of(1u32);
    }
    (low, high)
}

#[cube]
fn magnitude_narrow<W: Word>(x: &Soft<W>, shift: i32) -> (W, W) {
    let up = x.exp + shift - 63i32;
    let mut low = W::of(0u32);
    let mut high = W::of(0u32);
    if up >= 64i32 {
        high = x.mant;
    } else if up > 0i32 {
        let by = u32::cast_from(up);
        low = W::left(x.mant, by);
        high = W::right(x.mant, 64u32 - by);
    } else if up == 0i32 {
        low = x.mant;
    } else if up > -64i32 {
        let by = u32::cast_from(-up);
        low = W::right(x.mant, by) + (W::right(x.mant, by - 1u32) & W::of(1u32));
    } else if up == -64i32 {
        low = W::right(x.mant, 63u32);
    }
    (low, high)
}

/// `x * 2^shift` rounded as [`magnitude`], a 128-bit two's complement integer.
#[cube]
fn integer<W: Word>(x: &Soft<W>, shift: i32, #[comptime] format: Format) -> (W, W) {
    let (mut low, mut high) = magnitude(x, shift, format);
    if x.sign != 0u32 {
        let opposite = negate::<W>(low, high);
        low = opposite.0;
        high = opposite.1;
    }
    (low, high)
}

/// Raises `flag` when an integer `src[i] * 2^shift`, rounded, is above `positive` or below `-negative`, or when
/// `src[i]` is not finite.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn check_kernel<C: FloatCell, W: Word>(
    flag: &[Atomic<u32>],
    src: &[C],
    count: u32,
    base: u32,
    shift: i32,
    flag_base: u32,
    // The words of `positive`, then of `negative`, low first.
    positive0: u32,
    positive1: u32,
    positive2: u32,
    positive3: u32,
    negative0: u32,
    negative1: u32,
    negative2: u32,
    negative3: u32,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        let x = load::<C, W>(src, base, i, format);
        let (low, high) = magnitude(&x, shift, format);
        let positive = x.sign == 0u32;
        let most_low = W::pick(positive, W::join(positive0, positive1), W::join(negative0, negative1));
        let most_high = W::pick(positive, W::join(positive2, positive3), W::join(negative2, negative3));
        if x.exp + shift > 127i32 || high > most_high || (high == most_high && low > most_low) {
            flag[flag_base as usize].fetch_or(1u32);
        }
    }
}

/// Slot `i` at its place in the transform, where [`crate::ckks_decode`] reads it. With `real` the imaginary parts of
/// the slots are dropped.
#[cube(launch_unchecked)]
fn gather_kernel<C: FloatCell>(
    dst: &mut [C],
    src: &[C],
    log_m: u32,
    src_base: u32,
    dst_base: u32,
    generator: u32,
    #[comptime] real: bool,
    #[comptime] words: u32,
) {
    let i = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if i < m {
        let at = slot_position(i, log_m, generator);
        #[unroll]
        for word in 0..words {
            let (low, high) = C::parts(src[(src_base + words * i + word) as usize]);
            C::put(dst, (dst_base + words * at + word) as usize, low, high);
            if comptime!(real) {
                C::put(dst, (dst_base + words * (m + at) + word) as usize, 0u32, 0u32);
            } else {
                let (low, high) = C::parts(src[(src_base + words * (m + i) + word) as usize]);
                C::put(dst, (dst_base + words * (m + at) + word) as usize, low, high);
            }
        }
    }
}

/// `x`, or with `divide` `x * 2^-log_m`.
#[cube]
fn scaled<W: Word>(x: &Soft<W>, log_m: u32, #[comptime] divide: bool, #[comptime] format: Format) -> Soft<W> {
    if comptime!(divide) {
        mul(x, &power_of_two::<W>(0i32 - i32::cast_from(log_m)), format)
    } else {
        negate_if(x, 0u32)
    }
}

/// The butterflies that undo stage `stage` of transforms of `2^log_m` values, `units` in all, one per thread, on the
/// layout of [`crate::ckks_decode`]. The `last` stage divides by the count of values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn inverse_stage_kernel<C: FloatCell, W: Word>(
    data: &mut [C],
    twiddles: &[C],
    units: u32,
    log_m: u32,
    stage: u32,
    data_base: u32,
    twiddle_base: u32,
    turned: u32,
    #[comptime] last: bool,
    #[comptime] format: Format,
) {
    let m = 1u32 << log_m;
    if (ABSOLUTE_POS as u32) < units {
        let unit = ABSOLUTE_POS as u32 & ((m >> 1u32) - 1u32);
        let first = 4u32 * (ABSOLUTE_POS as u32 - unit);
        let log_half = log_m - 1u32 - stage;
        let block = unit >> log_half;
        let a = first + unit + (block << log_half);
        let b = a + (1u32 << log_half);
        let twiddle = 2u32 * ((1u32 << stage) + block);
        let flip = turned & block & 1u32;
        let x = negate_if(&load::<C, W>(twiddles, twiddle_base, twiddle, format), flip);
        let y = negate_if(&load::<C, W>(twiddles, twiddle_base, twiddle + 1u32, format), flip);
        let re_a = load_mut::<C, W>(data, data_base, a, format);
        let re_b = load_mut::<C, W>(data, data_base, b, format);
        let im_a = load_mut::<C, W>(data, data_base, m + a, format);
        let im_b = load_mut::<C, W>(data, data_base, m + b, format);
        let dr = add(&re_a, &negate_if(&re_b, 1u32), format);
        let di = add(&im_a, &negate_if(&im_b, 1u32), format);
        let sum_re = add(&re_a, &re_b, format);
        let sum_im = add(&im_a, &im_b, format);
        let turned_re = mul_add(&dr, &x, &negate_if(&mul(&di, &y, format), 1u32), format);
        let turned_im = mul_add(&di, &x, &mul(&dr, &y, format), format);
        store(data, data_base, a, &scaled(&sum_re, log_m, last, format), format);
        store(data, data_base, b, &scaled(&turned_re, log_m, last, format), format);
        store(data, data_base, m + a, &scaled(&sum_im, log_m, last, format), format);
        store(data, data_base, m + b, &scaled(&turned_im, log_m, last, format), format);
    }
}

/// Moves `count` words, the source left zeroed.
#[cube(launch_unchecked)]
fn move_kernel<C: FloatCell>(dst: &mut [C], src: &mut [C], count: u32, dst_base: u32, src_base: u32, #[comptime] erase: bool) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        let (low, high) = C::parts(src[(src_base + i) as usize]);
        C::put(dst, (dst_base + i) as usize, low, high);
        if comptime!(erase) {
            C::put(src, (src_base + i) as usize, 0u32, 0u32);
        }
    }
}

/// The balanced digits of the 128-bit integer `(low, high)` on `size` limbs of radix `base2k`, whose last one ends
/// `surplus` bits above its own end, then zeros up to `limbs`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn write_digits<W: Word>(dst: &mut [W], at: u32, stride: u32, size: u32, limbs: u32, base2k: u32, surplus: u32, low: W, high: W) {
    let mut low = low;
    let mut high = high;
    let mut carry = W::of(0u32);
    let mut left = limbs;
    while left != 0u32 {
        left -= 1u32;
        let mut word = W::of(0u32);
        if left < size {
            let up = select(left + 1u32 == size, surplus, 0u32);
            let bits = base2k - up;
            let unit = W::left(W::of(1u32), bits);
            let (digit, next) = center::<W>((low & (unit - W::of(1u32))) + carry, bits, W::right(unit, 1u32));
            word = W::left(digit, up);
            carry = next;
            let shifted = shift_right::<W>(low, high, bits, 64u32 - bits);
            low = shifted.0;
            high = shifted.1;
        }
        dst[(at + left * stride) as usize] = word;
    }
}

/// Every limb of the integers `src[i] * 2^shift`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn quantize_kernel<C: FloatCell, W: Word>(
    dst: &mut [W],
    src: &[C],
    n: u32,
    dst_base: u32,
    dst_stride: u32,
    size: u32,
    limbs: u32,
    base2k: u32,
    surplus: u32,
    src_base: u32,
    shift: i32,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let x = load::<C, W>(src, src_base, i, format);
        let (low, high) = integer(&x, shift, format);
        write_digits(dst, dst_base + i, dst_stride, size, limbs, base2k, surplus, low, high);
    }
}

/// The low word of the integers `src[i] * 2^shift`.
#[cube(launch_unchecked)]
fn low_kernel<C: FloatCell, W: Word>(
    dst: &mut [W],
    src: &[C],
    n: u32,
    dst_base: u32,
    src_base: u32,
    shift: i32,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let x = load::<C, W>(src, src_base, i, format);
        let (low, _) = integer(&x, shift, format);
        dst[(dst_base + i) as usize] = low;
    }
}

/// Every limb of `(q - g*h) / 2^lambda`, with `q` the integers `src[i] * 2^shift` and `h` their shaping preimage.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn shaped_kernel<C: FloatCell, W: Word>(
    dst: &mut [W],
    src: &[C],
    h: &[W],
    table: &[W],
    n: u32,
    dst_base: u32,
    dst_stride: u32,
    size: u32,
    limbs: u32,
    base2k: u32,
    surplus: u32,
    src_base: u32,
    shift: i32,
    h_base: u32,
    table_base: u32,
    terms: u32,
    lambda: u32,
    #[comptime] invariant: bool,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let x = load::<C, W>(src, src_base, i, format);
        let (low, high) = integer(&x, shift, format);
        let gh = product::<W>(h, table, i, n, h_base, table_base + terms, terms, invariant);
        let mut up = high - (W::of(0u32) - W::right(gh, 63u32));
        if low < gh {
            up -= W::of(1u32);
        }
        let (low, high) = shift_right::<W>(low - gh, up, lambda, 64u32 - lambda);
        write_digits(dst, dst_base + i, dst_stride, size, limbs, base2k, surplus, low, high);
    }
}

/// The limbs a quantization writes: `k` bits of radix `base2k` in `column`, whose further limbs are zeroed.
pub(crate) struct Limbs {
    pub(crate) column: Column,
    pub(crate) base2k: usize,
    pub(crate) k: usize,
}

/// How the values of a plaintext become integers.
pub(crate) struct Quantization<R: Ring> {
    /// The values are multiplied by `2^shift`.
    shift: usize,
    /// The largest integer held, and the magnitude of the smallest one.
    bounds: (u128, u128),
    /// The shaping of a replicated layout, with its depth.
    pub(crate) shaping: Option<(ShapingProfile<R>, usize)>,
}

impl<R: Ring> Quantization<R> {
    /// Quantization at scale `2^log_delta` of integers of `wide` or 64-bit words onto `size` limbs of radix `base2k`.
    pub(crate) fn plain(log_delta: usize, wide: bool, base2k: usize, size: usize) -> Self {
        let word: u128 = if wide { 1 << 127 } else { 1 << 63 };
        let half = 1u128 << (base2k - 1);
        // The extremes of `size` balanced digits, `half - 1` and `-half` in each.
        let extreme = |digit: u128| {
            (0..size)
                .try_fold(0u128, |sum, _| sum.checked_mul(2 * half)?.checked_add(digit))
                .unwrap_or(u128::MAX)
        };
        Self {
            shift: log_delta,
            bounds: (extreme(half - 1).min(word - 1), extreme(half).min(word)),
            shaping: None,
        }
    }

    /// Whether the integers of every encoding of slots of magnitude at most `bound` are held, the rounding errors of
    /// the transform included.
    pub(crate) fn admits(&self, bound: f64) -> bool {
        let most = bound * (self.shift as f64).exp2() * (1.0 + (-10f64).exp2()) + 1.0;
        most < self.bounds.0 as f64
    }

    /// Shaped quantization at scale `2^log_delta` through `lambda` more bits.
    pub(crate) fn shaped(log_delta: usize, profile: ShapingProfile<R>, lambda: usize) -> Self {
        Self {
            shift: log_delta + lambda,
            bounds: ((1 << 127) - 1, 1 << 127),
            shaping: Some((profile, lambda)),
        }
    }
}

/// A sum of `m` complex values gains at most `log2(m) + 1` bits over its parts.
pub(crate) fn transform_max_exponent(m: usize, format: Format) -> i32 {
    format.bias() - m.ilog2() as i32 - 3
}

/// The verdict of the checks of one encoding.
pub(crate) struct Verdict<RT: GpuRuntime>(Binding, std::marker::PhantomData<RT>);

impl<RT: GpuRuntime> Drop for Verdict<RT> {
    fn drop(&mut self) {
        wipe_binding::<RT>(&self.0);
    }
}

impl<RT: GpuRuntime> Verdict<RT> {
    pub(crate) fn new(flag: Binding) -> Self {
        wipe_binding::<RT>(&flag);
        Self(flag, std::marker::PhantomData)
    }

    fn check(&self, src: &Binding, count: usize, shift: i32, bounds: (u128, u128), format: Format) {
        let flag = &self.0;
        let (positive, negative) = bounds;
        let base = floats(src, count, format);
        let word = |bits: u128, at: u32| (bits >> (32 * at)) as u32;
        launch_floats!(
            RT, format, C, W, Label::CkksEncodeCheck, count * format.bytes(), check_kernel::<C, W>,
            (count, RT::GROUP, RT::GROUP);
            [*flag => u32, *src => C];
            [
                count as u32, base, shift, flag.base::<u32>(), word(positive, 0), word(positive, 1), word(positive, 2), word(positive, 3),
                word(negative, 0), word(negative, 1), word(negative, 2), word(negative, 3)
            ];
            [format]
        )
    }

    /// Checks the `m` slots at `slots` against the largest magnitude whose transform cannot overflow the format.
    pub(crate) fn check_transform<R: Ring>(&self, slots: &GpuRef<'_, RT>, m: usize, format: Format) {
        let count = if conjugate_invariant::<R>() { m } else { 2 * m };
        let most = transform_max_exponent(m, format);
        let slots = slots.binding().expect("encoding buffer storage");
        self.check(&slots, count, 127 - most, (u128::MAX, u128::MAX), format);
    }

    /// Checks the `count` coefficients at `coeffs` against the bounds of `quantization`.
    pub(crate) fn check_coeffs<R: Ring>(&self, coeffs: &Binding, count: usize, quantization: &Quantization<R>, format: Format) {
        self.check(coeffs, count, quantization.shift as i32, quantization.bounds, format);
    }

    pub(crate) async fn holds_async(&self) -> bool {
        download_binding::<RT>(&self.0).await == [0; size_of::<u32>()]
    }

    /// Whether every value passed. Waits for the checks.
    pub(crate) fn holds(&self) -> bool {
        let mut flag = [0; size_of::<u32>()];
        read_at::<RT>(&self.0, self.0.offset, &mut flag);
        u32::from_ne_bytes(flag) == 0
    }
}

/// Writes the `n` values at `coeffs`, checked against `quantization`, to `limbs`.
pub(crate) fn quantize<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    limbs: &Limbs,
    shaping: Option<&Binding>,
    coeffs: &Binding,
    quantization: &Quantization<R>,
    format: Format,
) {
    let (column, base2k, k) = (&limbs.column, limbs.base2k, limbs.k);
    let (n, size) = (column.n, k.div_ceil(base2k));
    assert!(
        k > 0 && (2..=62).contains(&base2k) && size <= column.size && column.words == 1,
        "invalid encoding precision or radix"
    );
    let surplus = size * base2k - k;
    let shift = quantization.shift as i32;
    let _access = access::shared();
    let base = floats(coeffs, n, format);
    let bytes = n * (column.size * 8 + format.bytes());
    let Some((profile, lambda)) = &quantization.shaping else {
        launch_floats!(
            RT, format, C, W, Label::CkksQuantize, bytes, quantize_kernel::<C, W>, (n, RT::GROUP, RT::GROUP);
            [column.binding => W, *coeffs => C];
            [
                n as u32, column.base, column.stride, size as u32, column.size as u32, base2k as u32, surplus as u32,
                base, shift
            ];
            [format]
        );
        return;
    };
    check_shaping(n, profile, *lambda);
    let table = shaping_table(module, profile);
    {
        let temp = shaping.expect("shaped quantization needs its workspace");
        let part = |index: usize| {
            let binding = temp.region(index * n * 8, n * 8);
            let first = Column {
                base: binding.base::<u64>(),
                binding,
                stride: 0,
                words: 1,
                n,
                size: 1,
            };
            Columns {
                first,
                count: 1,
                step: 0,
            }
        };
        let (low, h) = (part(0), part(1));
        launch_floats!(
            RT, format, C, W, Label::CkksQuantizeLow, n * (8 + format.bytes()), low_kernel::<C, W>,
            (n, RT::GROUP, RT::GROUP);
            [low.first.binding => W, *coeffs => C];
            [n as u32, low.first.base, base, shift];
            [format]
        );
        preimage::<RT, R>(&h, &low, &table, profile, *lambda);
        let terms = profile.period();
        launch_floats!(
            RT, format, C, W, Label::CkksQuantizeShaped, bytes + n * terms * 8, shaped_kernel::<C, W>, (n, RT::GROUP, RT::GROUP);
            [column.binding => W, *coeffs => C, h.first.binding => W, table => W];
            [
                n as u32, column.base, column.stride, size as u32, column.size as u32, base2k as u32, surplus as u32,
                base, shift, h.first.base, table.base::<u64>(), terms as u32, *lambda as u32
            ];
            [conjugate_invariant::<R>(), format]
        );
        wipe_binding::<RT>(temp);
    }
}

/// The inverse of `count` transforms of `2^log_m` values at the start of `data`, on the layout of
/// [`crate::ckks_decode`].
pub(crate) fn inverse_stages<RT: GpuRuntime, F: CKKSEncodingScalar>(
    twiddles: &Twiddles<RT>,
    data: &Binding,
    log_m: u32,
    count: usize,
    format: Format,
) {
    if log_m == 0 {
        return;
    }
    let table = twiddles.of::<F>(log_m);
    let turned = turned_stages(log_m);
    let units = count << (log_m - 1);
    let data_base = floats(data, 4 * units, format);
    let table_base = floats(&table, 2 << log_m, format);
    for stage in (0..log_m).rev() {
        launch_floats!(
            RT, format, C, W, Label::CkksEncodeStage, (8 * units + (2 << stage)) * format.bytes(),
            inverse_stage_kernel::<C, W>, (units, RT::GROUP, RT::GROUP);
            [*data => C, table => C];
            [units as u32, log_m, stage, data_base, table_base, turned >> stage & 1];
            [stage == 0, format]
        );
    }
}

/// Whether a launch between the floats at `values` and the words at `limbs` would bind their allocation under two word
/// types, which a device without 64-bit integers refuses.
pub(crate) fn conflict<RT: GpuRuntime>(values: &Binding, limbs: &Binding, format: Format) -> bool {
    values.id == limbs.id && format.bytes() == size_of::<u32>() && !RT::native_words()
}

/// `len` coefficients, in a temporary zeroed when it is released.
pub(crate) struct Coefficients<RT: GpuRuntime> {
    pub(crate) data: Binding,
    _owner: Option<GpuBuf<RT>>,
    len: usize,
    format: Format,
    /// Whether [`Self::store`] zeroed the temporary.
    stored: bool,
}

impl<RT: GpuRuntime> Coefficients<RT> {
    /// A temporary for `len` coefficients.
    pub(crate) fn uninit(len: usize, format: Format) -> Self {
        let buffer = GpuBuf::<RT>::uninit(len * format.bytes());
        Self {
            data: buffer.view().binding().expect("encoding temporary storage"),
            _owner: Some(buffer),
            len,
            format,
            stored: false,
        }
    }

    /// A copy of the `len` coefficients at `values`.
    pub(crate) fn copy_of(values: &Binding, len: usize, format: Format) -> Self {
        let _access = access::shared();
        let copy = Self::uninit(len, format);
        copy.transfer(values, &copy.data, false);
        copy
    }

    /// Moves the values at `src` to `dst`, erasing the former with `erase`.
    fn transfer(&self, src: &Binding, dst: &Binding, erase: bool) {
        let (len, format) = (self.len, self.format);
        let (src_base, dst_base) = (floats(src, len, format), floats(dst, len, format));
        let words = len * format.words();
        launch_floats!(
            RT, format, C, W, Label::CkksEncodeMove, 2 * len * format.bytes(), move_kernel::<C>,
            (words, RT::GROUP, RT::GROUP);
            [*dst => C, *src => C];
            [words as u32, dst_base, src_base];
            [erase]
        );
    }

    /// The coefficients of the `m` slots at `values`, real parts first, as `CKKSSlotEmbedding::slots_to_coeffs_assign`.
    /// The slots stay as they are.
    pub(crate) fn of<R: Ring, F: CKKSEncodingScalar>(
        twiddles: &Twiddles<RT>,
        values: &GpuRef<'_, RT>,
        data: &Binding,
        m: usize,
        format: Format,
    ) -> Self {
        assert!(m.is_power_of_two() && m <= 1 << 29, "slot count must be a power of two");
        let log_m = m.ilog2();
        let _access = access::shared();
        let values = values.binding().expect("encoding buffer storage");
        let base = floats(&values, 2 * m, format);
        let bytes = 2 * m * format.bytes();
        let coefficients = Self {
            data: data.clone(),
            _owner: None,
            len: 2 * m,
            format,
            stored: false,
        };
        let dst_base = floats(data, 2 * m, format);
        launch_floats!(
            RT, format, C, W, Label::CkksEncodeGather, 2 * bytes, gather_kernel::<C>, (m, RT::GROUP, RT::GROUP);
            [*data => C, values => C];
            [log_m, base, dst_base, GALOIS_GENERATOR_ROTATION as u32];
            [conjugate_invariant::<R>(), format.words() as u32]
        );
        inverse_stages::<RT, F>(twiddles, data, log_m, 1, format);
        coefficients
    }

    /// Writes the coefficients to `values`.
    pub(crate) fn store(mut self, values: &GpuRef<'_, RT>) {
        let _access = access::shared();
        let values = values.binding().expect("encoding buffer storage");
        self.transfer(&self.data, &values, true);
        self.stored = true;
    }
}

impl<RT: GpuRuntime> Drop for Coefficients<RT> {
    fn drop(&mut self) {
        if !self.stored {
            wipe_binding::<RT>(&self.data);
        }
    }
}
