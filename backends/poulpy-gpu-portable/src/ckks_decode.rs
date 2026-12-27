//! CKKS decoding on the device: the coefficients of a plaintext as floats, and their transform to slots.
//!
//! The values are byte for byte those of the portable codec: the operations of its fused butterflies, in its order on
//! each value, with the integer arithmetic of [`crate::float`]. Each block of a stage takes one of its two
//! butterflies, which differ in the product they round first: [`turned_stages`] tells which.
//!
//! The transform moves the values to a device temporary, one launch per stage, and the last launch writes them back in
//! slot order. Launches of several stages were slower on an Apple M5 Pro (Metal).

use std::{any::TypeId, collections::HashMap, sync::Mutex};

use cubecl::prelude::*;
use poulpy_ckks::{Quad, api::CKKSEncodingScalar, shaping::conjugate_invariant};
use poulpy_hal::{GALOIS_GENERATOR_ROTATION, layouts::Ring};

use crate::{
    float::{Format, Soft, add, choose, load, mul, mul_add, negate_if, normalize_round, store, zero},
    hal_impl::assert_holds,
    module::GpuHandle,
    runtime::{Binding, GpuBuf, GpuMut, GpuRuntime, Label, access, launch},
    znx::{Column, add_word},
};

/// The format of `F` when the device decodes to it.
pub(crate) fn format_of<F: CKKSEncodingScalar>() -> Option<Format> {
    let scalar = TypeId::of::<F>();
    if scalar == TypeId::of::<f64>() {
        Some(Format::F64)
    } else if scalar == TypeId::of::<f32>() {
        Some(Format::F32)
    } else if scalar == TypeId::of::<Quad>() {
        Some(Format::F128)
    } else {
        None
    }
}

/// The integer the first `size` limbs of radix `base2k` hold at coefficient `at`, 128 bits of two's complement, low
/// word first. The last limb is rounded `surplus` bits above its end.
#[cube]
pub(crate) fn integer_of(src: &[u64], at: u32, stride: u32, size: u32, base2k: u32, surplus: u32) -> (u64, u64) {
    let mut low = 0u64;
    let mut high = 0u64;
    for limb in 0..size {
        let mut word = src[(at + limb * stride) as usize];
        let mut up = u64::cast_from(base2k);
        if surplus != 0u32 && limb + 1u32 == size {
            // Rounded to nearest, ties away from zero.
            let by = u64::cast_from(surplus);
            up -= by;
            let sign = 0u64 - (word >> 63u64);
            let magnitude = (word ^ sign) - sign;
            word = (((magnitude + ((1u64 << by) >> 1u64)) >> by) ^ sign) - sign;
        }
        if up == 64u64 {
            high = low;
            low = 0u64;
        } else {
            high = (high << up) | (low >> (64u64 - up));
            low <<= up;
        }
        let sum = add_word(low, high, word);
        low = sum.0;
        high = sum.1;
    }
    (low, high)
}

/// The value of the `k` bits of each coefficient, in 64 or 128 bits as the host codec holds them, times
/// `2^-log_delta`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dequantize_kernel<W: Int>(
    dst: &mut [W],
    src: &[u64],
    count: u32,
    dst_base: u32,
    src_base: u32,
    src_stride: u32,
    size: u32,
    base2k: u32,
    // The bits of the last limb below the precision.
    surplus: u32,
    log_delta: u32,
    #[comptime] wide: bool,
    #[comptime] format: Format,
) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        let (mut low, mut high) = integer_of(src, src_base + i, src_stride, size, base2k, surplus);
        if comptime!(!wide) {
            high = 0u64 - (low >> 63u64);
        }
        let sign = u32::cast_from(high >> 63u64);
        if sign != 0u32 {
            low = 0u64 - low;
            high = !high;
            if low == 0u64 {
                high += 1u64;
            }
        }
        let value = normalize_round(sign, 0u32, 127i32 - i32::cast_from(log_delta), high, low, format);
        store(dst, dst_base, i, &value, format);
    }
}

/// The butterflies of a stage of transforms of `m = 2^log_m` values, `units` in all, one per thread. Transform `t` holds
/// its real parts from word `2tm`, then its imaginary parts.
///
/// With `turned`, the odd blocks take the twiddle of the block before them, times `i`. With `unfold`, the source holds
/// the coefficients of the conjugate-invariant ring.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stage_kernel<W: Int>(
    dst: &mut [W],
    src: &[W],
    twiddles: &[W],
    units: u32,
    log_m: u32,
    stage: u32,
    dst_base: u32,
    src_base: u32,
    twiddle_base: u32,
    turned: u32,
    #[comptime] unfold: bool,
    #[comptime] format: Format,
) {
    let m = 1u32 << log_m;
    if (ABSOLUTE_POS as u32) < units {
        let unit = ABSOLUTE_POS as u32 & ((m >> 1u32) - 1u32);
        let first = 4u32 * (ABSOLUTE_POS as u32 - unit);
        let src_base = src_base + first * comptime!(format.words() as u32);
        let log_half = log_m - 1u32 - stage;
        let block = unit >> log_half;
        let a = unit + (block << log_half);
        let b = a + (1u32 << log_half);
        let twiddle = 2u32 * ((1u32 << stage) + block);
        let x = load(twiddles, twiddle_base, twiddle, format);
        let y = load(twiddles, twiddle_base, twiddle + 1u32, format);
        let re_a = load(src, src_base, a, format);
        let re_b = load(src, src_base, b, format);
        let im_a = imaginary(src, src_base, m, a, unfold, format);
        let im_b = imaginary(src, src_base, m, b, unfold, format);
        let dr = mul_add(&re_b, &x, &mul(&im_b, &y, format), format);
        let di = mul_add(&im_b, &x, &negate_if(&mul(&re_b, &y, format), 1u32), format);
        let plus = turned & block & 1u32;
        let minus = plus ^ 1u32;
        store(dst, dst_base, first + a, &add(&re_a, &negate_if(&dr, plus), format), format);
        store(dst, dst_base, first + b, &add(&re_a, &negate_if(&dr, minus), format), format);
        store(
            dst,
            dst_base,
            first + m + a,
            &add(&im_a, &negate_if(&di, plus), format),
            format,
        );
        store(
            dst,
            dst_base,
            first + m + b,
            &add(&im_a, &negate_if(&di, minus), format),
            format,
        );
    }
}

/// The imaginary part of value `at`. Over the conjugate-invariant ring, the coefficient `m + at` is minus the
/// coefficient `m - at`, and that of degree `m` is zero.
#[cube]
fn imaginary<W: Int>(src: &[W], base: u32, m: u32, at: u32, #[comptime] unfold: bool, #[comptime] format: Format) -> Soft {
    let mut index = m + at;
    let mut negate = 0u32;
    if comptime!(unfold) {
        index = select(at == 0u32, 0u32, m - at);
        negate = select(at == 0u32, 0u32, 1u32);
    }
    let value = load(src, base, index, format);
    if comptime!(unfold) {
        negate_if(&choose(at == 0u32, &zero(), &value), negate)
    } else {
        value
    }
}

/// The value of the transform of `m = 2^log_m` values that slot `i` is: `bitrev((g^i mod 4m - 1) / 2)`, with `g` the
/// generator of the rotations.
#[cube]
pub(crate) fn slot_position(i: u32, log_m: u32, generator: u32) -> u32 {
    let mut power = 1u32;
    let mut square = generator;
    let mut left = i;
    while left != 0u32 {
        if left & 1u32 != 0u32 {
            power *= square;
        }
        square *= square;
        left >>= 1u32;
    }
    let exponent = (power & ((4u32 << log_m) - 1u32)) >> 1u32;
    exponent.reverse_bits() >> (31u32 - log_m)
}

/// The slots in their order, the source left zeroed. With `real`, the imaginary parts of the slots are zero.
#[cube(launch_unchecked)]
fn slots_kernel<W: Int>(
    dst: &mut [W],
    src: &mut [W],
    log_m: u32,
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
            let re = (words * at + word) as usize;
            let im = (words * (m + at) + word) as usize;
            dst[(dst_base + words * i + word) as usize] = src[re];
            if comptime!(real) {
                dst[(dst_base + words * (m + i) + word) as usize] = W::from_int(0);
            } else {
                dst[(dst_base + words * (m + i) + word) as usize] = src[im];
            }
            src[re] = W::from_int(0);
            src[im] = W::from_int(0);
        }
    }
}

/// The stages of a transform of `2^log_m` values whose odd blocks take the second butterfly of the portable
/// transform, one bit each. That transform splits its blocks down to `2^11`, there takes a single stage when their
/// size is an odd power of two, pairs the stages down to blocks of 16, and unrolls those: the odd blocks of a stage
/// other than the first of its group use the twiddle of their sibling.
pub(crate) fn turned_stages(log_m: u32) -> u32 {
    let paired = log_m.min(11);
    (1..log_m)
        .filter(|stage| {
            let log_block = log_m - stage;
            log_block < 4 || (log_block < paired && log_block % 2 == 1)
        })
        .fold(0, |stages, stage| stages | 1 << stage)
}

/// Two words `(x, y)` per block, block `b` of stage `s` at `2^s + b`: the conjugate `x + i*y` of its twiddle, or, for
/// a block that takes the second butterfly, the twiddle `y + i*x` of its sibling.
fn twiddles<F: CKKSEncodingScalar>(log_m: u32) -> Vec<F> {
    let turned = turned_stages(log_m);
    let log_order = log_m + 2;
    let mut words = vec![F::zero(); 2 << log_m];
    // The phase of each block of the stage, in turns of `2^-log_order`: the roots of block `b` are the `2^(log_m - s)`-th
    // roots of `e^(2 i pi phase)`, and its twiddle is the square root of that number.
    let mut phases = vec![1u64 << log_m];
    for stage in 0..log_m {
        for (block, &phase) in phases.iter().enumerate() {
            let second = turned >> stage & 1 == 1 && block % 2 == 1;
            let twiddle = if second { phases[block - 1] } else { phase };
            let (re, im) = F::ckks_root_of_unity(twiddle / 2, log_order);
            let at = 2 * ((1 << stage) + block);
            (words[at], words[at + 1]) = if second { (im, re) } else { (re, -im) };
        }
        let half_turn = 1u64 << (log_order - 1);
        phases = phases.iter().flat_map(|&phase| [phase / 2, phase / 2 + half_turn]).collect();
    }
    words
}

/// The device twiddles of each slot count, by its logarithm, uploaded by the first transform that reads them.
pub(crate) struct Twiddles<RT: GpuRuntime>(Mutex<HashMap<u32, GpuBuf<RT>>>);

impl<RT: GpuRuntime> Twiddles<RT> {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(HashMap::new()))
    }

    pub(crate) fn of<F: CKKSEncodingScalar>(&self, log_m: u32) -> Binding {
        let mut tables = self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let table = tables
            .entry(log_m)
            .or_insert_with(|| GpuBuf::from_host(bytemuck::cast_slice(&twiddles::<F>(log_m))));
        table.view().binding().expect("encoding twiddle storage")
    }
}

/// The first `count` coefficients of `src`, `k` bits of radix `base2k` at scale `2^log_delta`, as values of `format`
/// at `dst`. With `wide` the integers are taken modulo `2^128` instead of `2^64`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize<RT: GpuRuntime>(
    dst: &Binding,
    src: &Column,
    count: usize,
    base2k: usize,
    k: usize,
    log_delta: usize,
    wide: bool,
    format: Format,
) {
    let size = k.div_ceil(base2k);
    assert!(
        k > 0 && (1..=64).contains(&base2k) && size <= src.size && count <= src.n && src.words == 1,
        "invalid decoding precision or degree"
    );
    let surplus = size * base2k - k;
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(dst, count * format.words());
            launch!(
                RT, Label::CkksDequantize, count * (size * 8 + format.bytes()), dequantize_kernel::<$word>,
                (count, RT::GROUP, RT::GROUP);
                [dst => $word, src.binding => u64];
                [
                    count as u32, dst.base::<$word>(), src.base, src.stride, size as u32, base2k as u32, surplus as u32,
                    log_delta as u32
                ];
                [wide, format]
            )
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
}

/// The stages of `count` transforms of `2^log_m >= 2` values, from the words at `src` to those at the start of `dst`. With
/// `unfold`, as [`stage_kernel`].
pub(crate) fn forward_stages<RT: GpuRuntime, F: CKKSEncodingScalar>(
    twiddles: &Twiddles<RT>,
    dst: &Binding,
    src: &Binding,
    log_m: u32,
    count: usize,
    unfold: bool,
    format: Format,
) {
    let table = twiddles.of::<F>(log_m);
    let turned = turned_stages(log_m);
    let units = count << (log_m - 1);
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(src, 4 * units * format.words());
            assert_holds::<$word>(dst, 4 * units * format.words());
            for stage in 0..log_m {
                let src = if stage == 0 { src } else { dst };
                launch!(
                    RT, Label::CkksDecodeStage, (8 * units + (2 << stage)) * format.bytes(), stage_kernel::<$word>,
                    (units, RT::GROUP, RT::GROUP);
                    [*dst => $word, *src => $word, table => $word];
                    [units as u32, log_m, stage, dst.base::<$word>(), src.base::<$word>(), table.base::<$word>(), turned >> stage & 1];
                    [unfold && stage == 0, format]
                );
            }
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
}

/// The `2m` coefficients at `values` to `m` slots, real parts first, as `CKKSSlotEmbedding::coeffs_to_slots_assign`.
pub(crate) fn coeffs_to_slots<RT: GpuRuntime, R: Ring, F: CKKSEncodingScalar>(
    twiddles: &Twiddles<RT>,
    values: &mut GpuMut<'_, RT>,
    m: usize,
    format: Format,
) {
    assert!(m.is_power_of_two() && m <= 1 << 29, "slot count must be a power of two");
    let real = conjugate_invariant::<R>();
    if m == 1 {
        // The transform is the identity.
        if real {
            values.region_mut(size_of::<F>(), size_of::<F>()).write_prefix(&[]);
        }
        return;
    }
    let log_m = m.ilog2();
    let _access = access::shared();
    let values = values.binding().expect("encoding buffer storage");
    macro_rules! run {
        ($word:ty) => {{
            assert_holds::<$word>(&values, 2 * m * format.words());
            let base = values.base::<$word>();
            let bytes = 4 * m * format.bytes();
            GpuHandle::<RT>::with_device_temp(bytes / 2, |temp| {
                let temp = temp.view().binding().expect("decoding temporary storage");
                forward_stages::<RT, F>(twiddles, &temp, &values, log_m, 1, real, format);
                launch!(
                    RT, Label::CkksDecodeSlots, bytes, slots_kernel::<$word>, (m, RT::GROUP, RT::GROUP);
                    [values => $word, temp => $word];
                    [log_m, base, GALOIS_GENERATOR_ROTATION as u32];
                    [real, format.words() as u32]
                );
            })
        }};
    }
    if format == Format::F32 { run!(u32) } else { run!(u64) }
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
    use poulpy_ckks::{
        CKKSLayout, GLWEPlaintextMeta, Scale, numerics::CKKSFloat, test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::{GLWELayout, GLWEToBackendRef};
    use poulpy_hal::layouts::{Module, Standard};

    use super::*;
    use crate::{NTT4x30Gpu, hal_impl::column_ref, tests::Runtime};

    /// Every coefficient of a uniform plaintext, against the host codec, at precisions that end inside a limb too.
    #[test]
    fn dequantization_matches_the_host_codec() {
        let n = 256;
        let module = Module::<NTT4x30Gpu<Runtime>>::new(n as u64);
        for (base2k, k, log_delta) in [
            (52usize, 7usize, 3usize),
            (52, 52, 40),
            (52, 60, 45),
            (19, 57, 0),
            (19, 63, 63),
            (12, 60, 30),
            (52, 100, 60),
            (52, 104, 90),
            (19, 127, 127),
            (45, 127, 100),
            (62, 124, 1),
        ] {
            let layout = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: k.into(),
                    rank: 0usize.into(),
                },
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(log_delta),
                    ..Default::default()
                },
            };
            let pt = fixture_plaintext::<_, Standard>(&module, &layout, 7);
            let host = pt.to_host_owned::<NTT4x30Gpu<Runtime>>();
            let wide = k > 63;
            let mut integers = vec![0i128; n];
            if wide {
                host.data().decode_vec_i128(base2k, 0, k, &mut integers);
            } else {
                let mut words = vec![0i64; n];
                host.data().decode_vec_i64(base2k, 0, k, &mut words);
                integers = words.iter().map(|&word| i128::from(word)).collect();
            }
            let device = GLWEToBackendRef::<NTT4x30Gpu<Runtime>, Standard>::to_backend_ref(&pt);
            let source = column_ref(device.data(), 0).unwrap();
            let decode = |format: Format, bytes: usize| {
                let out = GpuBuf::<Runtime>::uninit(bytes);
                let binding = out.view().binding().unwrap();
                dequantize::<Runtime>(&binding, &source, n, base2k, k, log_delta, wide, format);
                out.to_host()[..bytes].to_vec()
            };
            let expected: Vec<f64> = integers.iter().map(|&i| f64::ckks_dequantize(i, log_delta)).collect();
            assert!(
                decode(Format::F64, 8 * n) == bytemuck::cast_slice::<_, u8>(&expected),
                "f64 at {base2k}, {k}, {log_delta}"
            );
            let expected: Vec<Quad> = integers.iter().map(|&i| Quad::ckks_dequantize(i, log_delta)).collect();
            assert!(
                decode(Format::F128, 16 * n) == bytemuck::cast_slice::<_, u8>(&expected),
                "Quad at {base2k}, {k}, {log_delta}"
            );
            let expected: Vec<f32> = integers.iter().map(|&i| f32::ckks_dequantize(i, log_delta)).collect();
            assert!(
                decode(Format::F32, 4 * n) == bytemuck::cast_slice::<_, u8>(&expected),
                "f32 at {base2k}, {k}, {log_delta}"
            );
        }
    }
}
