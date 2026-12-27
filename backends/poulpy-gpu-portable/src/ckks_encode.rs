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
    ckks_decode::{Twiddles, slot_position, turned_stages},
    ckks_round::{check_shaping, preimage, product, shaping_table},
    float::{Format, Soft, add, load, load_mut, mul, mul_add, negate_if, power_of_two, store},
    hal_impl::assert_holds,
    runtime::{Binding, GpuRef, GpuRuntime, Label, access, launch, read_at, wipe_binding},
    znx::{Column, Columns, center, shift_right},
};

/// `|x| * 2^shift` rounded to an integer, ties away from zero, low word first, for a result of at most `2^127`.
#[cube]
fn magnitude(x: &Soft, shift: i32, #[comptime] format: Format) -> (u64, u64) {
    if comptime!(format.wide()) {
        magnitude_wide(x, shift)
    } else {
        magnitude_narrow(x, shift)
    }
}

#[cube]
fn magnitude_wide(x: &Soft, shift: i32) -> (u64, u64) {
    let down = 127i32 - x.exp - shift;
    let mut low = 0u64;
    let mut high = 0u64;
    let mut half = 0u64;
    if down <= 0i32 {
        low = x.low;
        high = x.mant;
    } else if down < 64i32 {
        let by = u64::cast_from(down);
        low = (x.low >> by) | (x.mant << (64u64 - by));
        high = x.mant >> by;
        half = (x.low >> (by - 1u64)) & 1u64;
    } else if down == 64i32 {
        low = x.mant;
        half = x.low >> 63u64;
    } else if down < 128i32 {
        let by = u64::cast_from(down - 64i32);
        low = x.mant >> by;
        half = (x.mant >> (by - 1u64)) & 1u64;
    } else if down == 128i32 {
        half = x.mant >> 63u64;
    }
    low += half;
    if low < half {
        high += 1u64;
    }
    (low, high)
}

#[cube]
fn magnitude_narrow(x: &Soft, shift: i32) -> (u64, u64) {
    let up = x.exp + shift - 63i32;
    let mut low = 0u64;
    let mut high = 0u64;
    if up >= 64i32 {
        high = x.mant;
    } else if up > 0i32 {
        let by = u64::cast_from(up);
        low = x.mant << by;
        high = x.mant >> (64u64 - by);
    } else if up == 0i32 {
        low = x.mant;
    } else if up > -64i32 {
        let by = u64::cast_from(-up);
        low = (x.mant >> by) + ((x.mant >> (by - 1u64)) & 1u64);
    } else if up == -64i32 {
        low = x.mant >> 63u64;
    }
    (low, high)
}

/// `x * 2^shift` rounded as [`magnitude`], a 128-bit two's complement integer.
#[cube]
fn integer(x: &Soft, shift: i32, #[comptime] format: Format) -> (u64, u64) {
    let (mut low, mut high) = magnitude(x, shift, format);
    if x.sign != 0u32 {
        low = 0u64 - low;
        high = !high;
        if low == 0u64 {
            high += 1u64;
        }
    }
    (low, high)
}

/// Raises `flag` when an integer `src[i] * 2^shift`, rounded, is above `positive` or below `-negative`, or when
/// `src[i]` is not finite.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn check_kernel<W: Int>(
    flag: &[Atomic<u32>],
    src: &[W],
    count: u32,
    base: u32,
    shift: i32,
    flag_base: u32,
    positive_low: u64,
    positive_high: u64,
    negative_low: u64,
    negative_high: u64,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        let x = load(src, base, i, format);
        let (low, high) = magnitude(&x, shift, format);
        let most_low = select(x.sign == 0u32, positive_low, negative_low);
        let most_high = select(x.sign == 0u32, positive_high, negative_high);
        if x.exp + shift > 127i32 || high > most_high || (high == most_high && low > most_low) {
            flag[flag_base as usize].fetch_or(1u32);
        }
    }
}

/// Slot `i` at its place in the transform, where [`crate::ckks_decode`] reads it. With `real` the imaginary parts of
/// the slots are dropped.
#[cube(launch_unchecked)]
fn gather_kernel<W: Int>(
    dst: &mut [W],
    src: &[W],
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
            dst[(dst_base + words * at + word) as usize] = src[(src_base + words * i + word) as usize];
            if comptime!(real) {
                dst[(dst_base + words * (m + at) + word) as usize] = W::from_int(0);
            } else {
                dst[(dst_base + words * (m + at) + word) as usize] = src[(src_base + words * (m + i) + word) as usize];
            }
        }
    }
}

/// `x`, or with `divide` `x * 2^-log_m`.
#[cube]
fn scaled(x: &Soft, log_m: u32, #[comptime] divide: bool, #[comptime] format: Format) -> Soft {
    if comptime!(divide) {
        mul(x, &power_of_two(0i32 - i32::cast_from(log_m)), format)
    } else {
        negate_if(x, 0u32)
    }
}

/// The butterflies that undo stage `stage` of transforms of `2^log_m` values, `units` in all, one per thread, on the
/// layout of [`crate::ckks_decode`]. The `last` stage divides by the count of values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn inverse_stage_kernel<W: Int>(
    data: &mut [W],
    twiddles: &[W],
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
        let x = negate_if(&load(twiddles, twiddle_base, twiddle, format), flip);
        let y = negate_if(&load(twiddles, twiddle_base, twiddle + 1u32, format), flip);
        let re_a = load_mut(data, data_base, a, format);
        let re_b = load_mut(data, data_base, b, format);
        let im_a = load_mut(data, data_base, m + a, format);
        let im_b = load_mut(data, data_base, m + b, format);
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
fn move_kernel<W: Int>(dst: &mut [W], src: &mut [W], count: u32, dst_base: u32, src_base: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        dst[(dst_base + i) as usize] = src[(src_base + i) as usize];
        src[(src_base + i) as usize] = W::from_int(0);
    }
}

/// The balanced digits of the 128-bit integer `(low, high)` on `size` limbs of radix `base2k`, whose last one ends
/// `surplus` bits above its own end, then zeros up to `limbs`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn write_digits(dst: &mut [u64], at: u32, stride: u32, size: u32, limbs: u32, base2k: u32, surplus: u32, low: u64, high: u64) {
    let mut low = low;
    let mut high = high;
    let mut carry = 0u64;
    let mut left = limbs;
    while left != 0u32 {
        left -= 1u32;
        let mut word = 0u64;
        if left < size {
            let up = u64::cast_from(select(left + 1u32 == size, surplus, 0u32));
            let bits = u64::cast_from(base2k) - up;
            let unit = 1u64 << bits;
            let (digit, next) = center::<u64>((low & (unit - 1u64)) + carry, bits as u32, unit >> 1u64);
            word = digit << up;
            carry = next;
            let shifted = shift_right::<u64>(low, high, bits as u32, 64u32 - bits as u32);
            low = shifted.0;
            high = shifted.1;
        }
        dst[(at + left * stride) as usize] = word;
    }
}

/// Every limb of the integers `src[i] * 2^shift`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn quantize_kernel<W: Int>(
    dst: &mut [u64],
    src: &[W],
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
        let x = load(src, src_base, i, format);
        let (low, high) = integer(&x, shift, format);
        write_digits(dst, dst_base + i, dst_stride, size, limbs, base2k, surplus, low, high);
    }
}

/// The low word of the integers `src[i] * 2^shift`.
#[cube(launch_unchecked)]
fn low_kernel<W: Int>(dst: &mut [u64], src: &[W], n: u32, dst_base: u32, src_base: u32, shift: i32, #[comptime] format: Format) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let x = load(src, src_base, i, format);
        let (low, _) = integer(&x, shift, format);
        dst[(dst_base + i) as usize] = low;
    }
}

/// Every limb of `(q - g*h) / 2^lambda`, with `q` the integers `src[i] * 2^shift` and `h` their shaping preimage.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn shaped_kernel<W: Int>(
    dst: &mut [u64],
    src: &[W],
    h: &[u64],
    table: &[u64],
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
        let x = load(src, src_base, i, format);
        let (low, high) = integer(&x, shift, format);
        let gh = product::<u64>(h, table, i, n, h_base, table_base + terms, terms, invariant);
        let mut up = high - (0u64 - (gh >> 63u64));
        if low < gh {
            up -= 1u64;
        }
        let by = u64::cast_from(lambda);
        let (low, high) = shift_right::<u64>(low - gh, up, by as u32, 64u32 - by as u32);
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
    shaping: Option<(ShapingProfile<R>, usize)>,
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
        macro_rules! run {
            ($word:ty) => {{
                assert_holds::<$word>(src, count * format.words());
                launch!(
                    RT, Label::CkksEncodeCheck, count * format.bytes(), check_kernel::<$word>,
                    (count, RT::GROUP, RT::GROUP);
                    [*flag => u32, *src => $word];
                    [
                        count as u32, src.base::<$word>(), shift, flag.base::<u32>(), positive as u64, (positive >> 64) as u64, negative as u64,
                        (negative >> 64) as u64
                    ];
                    [format]
                )
            }};
        }
        if format == Format::F32 { run!(u32) } else { run!(u64) }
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
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(coeffs, n * format.words());
            let base = coeffs.base::<$word>();
            let bytes = n * (column.size * 8 + format.bytes());
            let Some((profile, lambda)) = &quantization.shaping else {
                launch!(
                    RT, Label::CkksQuantize, bytes, quantize_kernel::<$word>, (n, RT::GROUP, RT::GROUP);
                    [column.binding => u64, *coeffs => $word];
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
                    Columns { first, count: 1, step: 0 }
                };
                let (low, h) = (part(0), part(1));
                launch!(
                    RT, Label::CkksQuantizeLow, n * (8 + format.bytes()), low_kernel::<$word>,
                    (n, RT::GROUP, RT::GROUP);
                    [low.first.binding => u64, *coeffs => $word];
                    [n as u32, low.first.base, base, shift];
                    [format]
                );
                preimage::<RT, R>(&h, &low, &table, profile, *lambda);
                let terms = profile.period();
                launch!(
                    RT, Label::CkksQuantizeShaped, bytes + n * terms * 8, shaped_kernel::<$word>, (n, RT::GROUP, RT::GROUP);
                    [column.binding => u64, *coeffs => $word, h.first.binding => u64, table => u64];
                    [
                        n as u32, column.base, column.stride, size as u32, column.size as u32, base2k as u32, surplus as u32,
                        base, shift, h.first.base, table.base::<u64>(), terms as u32, *lambda as u32
                    ];
                    [conjugate_invariant::<R>(), format]
                );
                wipe_binding::<RT>(temp);
            }
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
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
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(data, 4 * units * format.words());
            for stage in (0..log_m).rev() {
                launch!(
                    RT, Label::CkksEncodeStage, (8 * units + (2 << stage)) * format.bytes(),
                    inverse_stage_kernel::<$word>, (units, RT::GROUP, RT::GROUP);
                    [*data => $word, table => $word];
                    [units as u32, log_m, stage, data.base::<$word>(), table.base::<$word>(), turned >> stage & 1];
                    [stage == 0, format]
                );
            }
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
}

/// The `m` slots at `values`, real parts first, to `2m` coefficients in their place, as
/// `CKKSSlotEmbedding::slots_to_coeffs_assign`. `accept` receives the coefficients first: when it refuses them the
/// slots stay as they were. Returns its answer.
pub(crate) fn slots_to_coeffs<RT: GpuRuntime, R: Ring, F: CKKSEncodingScalar>(
    twiddles: &Twiddles<RT>,
    values: &GpuRef<'_, RT>,
    data: &Binding,
    m: usize,
    format: Format,
    accept: impl FnOnce(&Binding) -> bool,
) -> bool {
    assert!(m.is_power_of_two() && m <= 1 << 29, "slot count must be a power of two");
    let log_m = m.ilog2();
    let _access = access::shared();
    let values = values.binding().expect("encoding buffer storage");
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(&values, 2 * m * format.words());
            let base = values.base::<$word>();
            let bytes = 4 * m * format.bytes();
            {
                assert_holds::<$word>(data, 2 * m * format.words());
                launch!(
                    RT, Label::CkksEncodeGather, bytes, gather_kernel::<$word>, (m, RT::GROUP, RT::GROUP);
                    [*data => $word, values => $word];
                    [log_m, base, data.base::<$word>(), GALOIS_GENERATOR_ROTATION as u32];
                    [conjugate_invariant::<R>(), format.words() as u32]
                );
                inverse_stages::<RT, F>(twiddles, data, log_m, 1, format);
                let accepted = accept(data);
                if accepted {
                    launch!(
                        RT, Label::CkksEncodeMove, bytes, move_kernel::<$word>,
                        (2 * m * format.words(), RT::GROUP, RT::GROUP);
                        [values => $word, *data => $word];
                        [(2 * m * format.words()) as u32, base, data.base::<$word>()];
                        []
                    );
                } else {
                    wipe_binding::<RT>(data);
                }
                accepted
            }
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
}
