//! The PaCo and SHIP coefficient encodings on the device: the phases of the coefficients of a public ciphertext, their
//! arrangement in slots, and the encoding of these slots by the kernels of [`crate::ckks_encode`].
//!
//! The device evaluates `f64` phases using the integer operations of the portable libm ([`crate::float`]).
//! For `Quad`, the portable scalar evaluates the phases of the public coefficient residues in one host batch.
//! Both paths pack, transform and quantize bounded slots on the device.

use cubecl::prelude::*;
use poulpy_ckks::{
    CKKSResult, GLWEPlaintextMeta, Quad, Scale, SlotLayout, SlotsKind,
    api::{CKKSEncodingScalar, CKKSPaCoScalar, CKKSShipScalar},
    encoding::paco_beta_plaintext,
    layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, PaCoPlan, PaCoSlotOrder, ShipCoeffEncodings, ShipPlan},
    numerics::coefficient_phase,
    oep::{validate_paco_encoding, with_encoding_plans},
};
use poulpy_core::layouts::{Base2K, GLWEBackendRef, GLWEInfos, LWEInfos};
use poulpy_hal::{
    GALOIS_GENERATOR_ROTATION,
    layouts::{Module, ScratchArena, Standard},
};

use crate::{
    NTT4x30Gpu,
    ckks_decode::{Twiddles, format_of, forward_stages, integer_of, slot_position},
    ckks_encode::{Quantization, inverse_stages},
    ckks_impl::{device_quantization, quantize_device},
    float::{FloatCell, Format, Soft, add, choose, decode, literal, load, mul, negate_if, normalize_round, pack, store, zero},
    hal_impl::{assert_holds, column_ref},
    runtime::{Binding, GpuBuf, GpuRuntime, Label, Word, access, launch_words, read_at, write_at},
    znx::Column,
};

const F64: Format = Format::F64;

/// Vectors of a SHIP support slot encoded by the same launches.
const SHIP_BATCH: usize = 32;

/// The `f64` of encoding `bits`.
#[cube]
fn constant<W: Word>(#[comptime] bits: u64) -> Soft<W> {
    Soft::<W> {
        sign: comptime!((bits >> 63) as u32).runtime(),
        exp: comptime!((bits >> 52 & 0x7FF) as i32 - 1023).runtime(),
        mant: literal::<W>(comptime!(1 << 63 | bits << 11)),
        low: W::of(0u32),
    }
}

#[cube]
fn sub<W: Word>(x: &Soft<W>, y: &Soft<W>) -> Soft<W> {
    add(x, &negate_if(y, 1u32), F64)
}

#[cube]
fn times<W: Word>(x: &Soft<W>, y: &Soft<W>) -> Soft<W> {
    mul(x, y, F64)
}

/// `x + y * z`, rounded twice.
#[cube]
fn add_times<W: Word>(x: &Soft<W>, y: &Soft<W>, z: &Soft<W>) -> Soft<W> {
    add(x, &times(y, z), F64)
}

/// `k_sin` of libm: the sine of `x + tail`, `reduced` telling that the tail counts.
#[cube]
fn kernel_sin<W: Word>(x: &Soft<W>, tail: &Soft<W>, reduced: bool) -> Soft<W> {
    let s1 = constant::<W>(0xBFC5_5555_5555_5549u64);
    let z = times(x, x);
    let w = times(&z, &z);
    let inner = add_times(
        &constant::<W>(0xBF2A_01A0_19C1_61D5u64),
        &z,
        &constant::<W>(0x3EC7_1DE3_57B1_FE7Du64),
    );
    let outer = add_times(
        &constant::<W>(0xBE5A_E5E6_8A2B_9CEBu64),
        &z,
        &constant::<W>(0x3DE5_D93A_5ACF_D57Cu64),
    );
    let r = add_times(
        &add_times(&constant::<W>(0x3F81_1111_1110_F8A6u64), &z, &inner),
        &times(&z, &w),
        &outer,
    );
    let v = times(&z, x);
    let whole = add_times(x, &v, &add_times(&s1, &z, &r));
    let bent = sub(&times(&constant::<W>(0x3FE0_0000_0000_0000u64), tail), &times(&v, &r));
    let split = sub(x, &sub(&sub(&times(&z, &bent), tail), &times(&v, &s1)));
    choose(reduced, &split, &whole)
}

/// `k_cos` of libm: the cosine of `x + tail`.
#[cube]
fn kernel_cos<W: Word>(x: &Soft<W>, tail: &Soft<W>) -> Soft<W> {
    let one = constant::<W>(0x3FF0_0000_0000_0000u64);
    let z = times(x, x);
    let w = times(&z, &z);
    let inner = add_times(
        &constant::<W>(0xBF56_C16C_16C1_5177u64),
        &z,
        &constant::<W>(0x3EFA_01A0_19CB_1590u64),
    );
    let outer = add_times(
        &constant::<W>(0x3E21_EE9E_BDB4_B1C4u64),
        &z,
        &constant::<W>(0xBDA8_FAE9_BE88_38D4u64),
    );
    let r = add_times(
        &times(&z, &add_times(&constant::<W>(0x3FA5_5555_5555_554Cu64), &z, &inner)),
        &times(&w, &w),
        &add_times(&constant::<W>(0xBE92_7E4F_809C_52ADu64), &z, &outer),
    );
    let half = times(&constant::<W>(0x3FE0_0000_0000_0000u64), &z);
    let top = sub(&one, &half);
    let rest = sub(&times(&z, &r), &times(x, tail));
    add(&top, &add(&sub(&sub(&one, &top), &half), &rest, F64), F64)
}

/// The encodings of the cosine and the sine of `x`, below `2^20 * pi / 2` in magnitude, as `cos` and `sin` of libm.
///
/// `rem_pio2` subtracts the nearest multiple `n * pi / 2` of the magnitude, in one step or, next to a multiple, in up
/// to three. Below `9 * pi / 4` it takes `n` from the high word.
#[cube]
fn cos_sin<W: Word>(x: &Soft<W>) -> (Soft<W>, Soft<W>) {
    let magnitude = Soft::<W> {
        sign: 0u32,
        exp: x.exp,
        mant: x.mant,
        low: W::of(0u32),
    };
    let high = W::high(pack(&magnitude, F64));
    let to_int = constant::<W>(0x4338_0000_0000_0000u64);
    let nearest = sub(
        &add_times(&to_int, &magnitude, &constant::<W>(0x3FE4_5F30_6DC9_C883u64)),
        &to_int,
    );
    let small = high <= 0x401C_463Bu32;
    let mut n = u32::cast_from(high > 0x3FE9_21FBu32)
        + u32::cast_from(high > 0x4002_D97Cu32)
        + u32::cast_from(high > 0x400F_6A7Au32)
        + u32::cast_from(high > 0x4015_FDBCu32);
    if !small {
        n = W::low(W::right(nearest.mant, u32::cast_from(63i32 - nearest.exp) & 63u32));
    }
    let multiple = normalize_round::<W>(0u32, 0u32, 63i32, W::of(n), W::of(0u32), F64);

    let r1 = sub(&magnitude, &times(&multiple, &constant::<W>(0x3FF9_21FB_5440_0000u64)));
    let w1 = times(&multiple, &constant::<W>(0x3DD0_B461_1A62_6331u64));
    let y1 = sub(&r1, &w1);
    let close = !small
        || (high <= 0x400F_6A7Au32 && (high & 0xF_FFFFu32) == 0x9_21FBu32)
        || high == 0x4012_D97Cu32
        || high == 0x4019_21FBu32;
    let second = close && magnitude.exp - y1.exp > 16i32;
    let shift2 = times(&multiple, &constant::<W>(0x3DD0_B461_1A60_0000u64));
    let r2 = sub(&r1, &shift2);
    let w2 = sub(
        &times(&multiple, &constant::<W>(0x3BA3_198A_2E03_7073u64)),
        &sub(&sub(&r1, &r2), &shift2),
    );
    let y2 = sub(&r2, &w2);
    let third = second && magnitude.exp - y2.exp > 49i32;
    let shift3 = times(&multiple, &constant::<W>(0x3BA3_198A_2E00_0000u64));
    let r3 = sub(&r2, &shift3);
    let w3 = sub(
        &times(&multiple, &constant::<W>(0x397B_839A_2520_49C1u64)),
        &sub(&sub(&r2, &r3), &shift3),
    );
    let r = choose(third, &r3, &choose(second, &r2, &r1));
    let w = choose(third, &w3, &choose(second, &w2, &w1));
    let y = sub(&r, &w);
    let tail = sub(&sub(&r, &y), &w);

    let sin = kernel_sin(&y, &tail, n != 0u32);
    let cos = kernel_cos(&y, &tail);
    let odd = n & 1u32;
    let half_turn = (n >> 1u32) & 1u32;
    (
        negate_if(&choose(odd == 0u32, &cos, &sin), odd ^ half_turn),
        negate_if(&choose(odd == 0u32, &sin, &cos), half_turn ^ x.sign),
    )
}

/// The cosine and sine for f64, or the exact Quad integer in the real component for the portable phase pass.
#[cube]
fn phase_or_residue<W: Word>(residue: W, log_q: u32, #[comptime] format: Format) -> (Soft<W>, Soft<W>) {
    let negative = W::high(residue) >> 31u32;
    let sign = W::of(0u32) - W::of(negative);
    let value = normalize_round::<W>(negative, 0u32, 63i32, (residue ^ sign) - sign, W::of(0u32), format);
    if comptime!(format.wide()) {
        (value, zero::<W>())
    } else {
        let turns = mul(&constant::<W>(0x4019_21FB_5444_2D18u64), &value, format);
        let angle = Soft::<W> {
            sign: turns.sign,
            exp: select(turns.mant == W::of(0u32), turns.exp, turns.exp - i32::cast_from(log_q)),
            mant: turns.mant,
            low: turns.low,
        };
        cos_sin(&angle)
    }
}

/// Completes the wide phases in place using the same scalar operation as both scheme encoders.
fn finish_phases_host<RT: GpuRuntime, F: CKKSEncodingScalar>(
    data: &Binding,
    count: usize,
    width: usize,
    active: usize,
    log_q: usize,
) {
    let modulus = F::from_u64(1u64 << log_q).expect("a phase modulus fits the scalar");
    let mut values = vec![F::zero(); count];
    read_at::<RT>(data, data.offset, bytemuck::cast_slice_mut(&mut values));
    for block in values.chunks_exact_mut(2 * width) {
        let (real, imag) = block.split_at_mut(width);
        for (residue, imaginary) in real[..active].iter_mut().zip(imag) {
            let (sin, cos) = coefficient_phase(*residue, modulus);
            *residue = cos;
            *imaginary = sin;
        }
    }
    write_at::<RT>(data, data.offset, bytemuck::cast_slice(&values));
}

/// The raw blocks of the four beta vectors: slot `j < c` of block `v` of chunk `r` of vector `t` is the phase of the
/// coefficient `4h (jk + r)` of the public polynomial `t h + v`, and the slots from `c` are zero. Each block of `2c`
/// slots holds its real parts, then its imaginary parts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn paco_raw_kernel<W: Word + FloatCell>(
    dst: &mut [W],
    src: &[W],
    n: u32,
    h: u32,
    c: u32,
    k: u32,
    log_q: u32,
    dst_base: u32,
    body_base: u32,
    mask_base: u32,
    stride: u32,
    size: u32,
    base2k: u32,
    surplus: u32,
    #[comptime] format: Format,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < 2u32 * n {
        let width = 2u32 * c;
        let block = unit / width;
        let j = unit % width;
        let at = 2u32 * block * width + j;
        if j < c {
            let in_vector = block % (k * h);
            let class = (block / (k * h)) * h + in_vector % h;
            let row = j * k + in_vector / h;
            let shifted = 4u32 * h * row;
            let wraps = class != 0u32 && row == 0u32;
            let index = select(wraps, n - class, shifted - select(wraps, 0u32, class));
            let mut residue = integer_of(src, mask_base + index, stride, size, base2k, surplus).0;
            if wraps {
                residue = W::of(0u32) - residue;
            }
            if class == 0u32 {
                residue += integer_of(src, body_base + index, stride, size, base2k, surplus).0;
            }
            let (cos, sin) = phase_or_residue::<W>(residue, log_q, format);
            store(dst, dst_base, at, &cos, format);
            store(dst, dst_base, at + width, &sin, format);
        } else {
            store(dst, dst_base, at, &zero::<W>(), format);
            store(dst, dst_base, at + width, &zero::<W>(), format);
        }
    }
}

/// The transformed blocks of [`paco_raw_kernel`] in the slot order of the plan, at the places the inverse transform
/// of the four vectors reads them.
#[cube(launch_unchecked)]
fn paco_pack_kernel<W: Word>(
    dst: &mut [W],
    src: &[W],
    log_m: u32,
    log_width: u32,
    log_low: u32,
    dst_base: u32,
    src_base: u32,
    generator: u32,
    #[comptime] words: u32,
) {
    let unit = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if unit < 4u32 * m {
        let width = 1u32 << log_width;
        let j = unit & (width - 1u32);
        let low = j & ((1u32 << log_low) - 1u32);
        // Two shifts: no bit is reversed when `log_low` is zero.
        let ordered = (j - low) | ((low.reverse_bits() >> (31u32 - log_low)) >> 1u32);
        let slot = ordered.reverse_bits() >> (32u32 - log_width);
        let from = 2u32 * (unit - j) + slot_position(slot, log_width, generator);
        let i = unit & (m - 1u32);
        let to = 2u32 * (unit - i) + slot_position(i, log_m, generator);
        #[unroll]
        for word in 0..words {
            dst[(dst_base + words * to + word) as usize] = src[(src_base + words * from + word) as usize];
            dst[(dst_base + words * (to + m) + word) as usize] = src[(src_base + words * (from + width) + word) as usize];
        }
    }
}

/// The cosine and the sine of the phase of every coefficient, of the body then of the mask.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ship_phases_kernel<W: Word + FloatCell>(
    dst: &mut [W],
    src: &[W],
    n: u32,
    phases_base: u32,
    body_base: u32,
    mask_base: u32,
    stride: u32,
    base2k: u32,
    #[comptime] format: Format,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < 2u32 * n {
        let at = select(unit < n, body_base + unit, mask_base + unit - n);
        let residue = integer_of(src, at, stride, 1u32, base2k, 0u32).0;
        let (cos, sin) = phase_or_residue::<W>(residue & (W::left(W::of(1u32), base2k) - W::of(1u32)), base2k, format);
        store(dst, phases_base, 2u32 * unit, &cos, format);
        store(dst, phases_base, 2u32 * unit + 1u32, &sin, format);
    }
}

/// The slots `gamma * (sin, -cos)` of the body phases, one vector of `m` per half, at the places the inverse
/// transform reads them.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ship_body_kernel<W: Word + FloatCell>(
    dst: &mut [W],
    phases: &[W],
    log_m: u32,
    vectors: u32,
    slots_base: u32,
    phases_base: u32,
    // The words of `gamma`, low first.
    gamma0: u32,
    gamma1: u32,
    gamma2: u32,
    gamma3: u32,
    generator: u32,
    #[comptime] format: Format,
) {
    let unit = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if unit < vectors * m {
        let i = unit & (m - 1u32);
        let to = 2u32 * (unit - i) + slot_position(i, log_m, generator);
        let gamma = decode::<W>(W::join(gamma0, gamma1), W::join(gamma2, gamma3), format);
        let cos = load::<W, W>(phases, phases_base, 2u32 * unit, format);
        let sin = load::<W, W>(phases, phases_base, 2u32 * unit + 1u32, format);
        store(dst, slots_base, to, &mul(&gamma, &sin, format), format);
        store(dst, slots_base, to + m, &mul(&negate_if(&gamma, 1u32), &cos, format), format);
    }
}

/// The vectors `first..first + vectors` of a support slot of mask rotation `rotation`: vector `4c + 2 half + conjugate`
/// is the half `half` of the mask phases, rotated by `rotation + c`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ship_mask_kernel<W: Word>(
    dst: &mut [W],
    phases: &[W],
    log_m: u32,
    vectors: u32,
    slots_base: u32,
    phases_base: u32,
    first: u32,
    rotation: u32,
    generator: u32,
    #[comptime] words: u32,
) {
    let unit = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if unit < vectors * m {
        let i = unit & (m - 1u32);
        let vector = first + (unit >> log_m);
        let rotated = (i - rotation - (vector >> 2u32)) & (m - 1u32);
        let from = 2u32 * (2u32 * m + ((vector >> 1u32) & 1u32) * m + rotated);
        let to = 2u32 * (unit - i) + slot_position(i, log_m, generator);
        #[unroll]
        for word in 0..words {
            let sign = W::join(0u32, (vector & u32::cast_from(word + 1u32 == words)) << 31u32);
            dst[(slots_base + words * to + word) as usize] = phases[(phases_base + words * from + word) as usize];
            dst[(slots_base + words * (to + m) + word) as usize] =
                phases[(phases_base + words * (from + 1u32) + word) as usize] ^ sign;
        }
    }
}

/// The body and the mask of a rank-one ciphertext of degree `n` and precision `k`, when the kernels read them.
fn residues<RT: GpuRuntime>(ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>, n: usize, k: usize) -> Option<(Column, Column)> {
    let data = ct.data();
    let base2k = ct.base2k().as_usize();
    let served = ct.n().as_usize() == n
        && ct.rank().as_usize() == 1
        && data.n() == n
        && data.cols() == 2
        && ct.k().as_usize() == k
        && (1..=63).contains(&k)
        && (1..=63).contains(&base2k)
        && k.div_ceil(base2k) <= data.size();
    if !served {
        return None;
    }
    let (body, mask) = (column_ref(data, 0)?, column_ref(data, 1)?);
    (body.stride == mask.stride).then_some((body, mask))
}

/// Calls `run` on the twiddles at precision `F` the module keeps.
fn with_twiddles<RT: GpuRuntime, F: CKKSEncodingScalar>(
    module: &Module<NTT4x30Gpu<RT>>,
    run: impl FnOnce(&Twiddles<RT>),
) -> CKKSResult<()> {
    with_encoding_plans::<NTT4x30Gpu<RT>, F, Standard, _>(module, |plans| {
        run(&plans.device);
        Ok(())
    })
}

/// Bytes for the four raw beta vectors and their four packed slot transforms.
pub(crate) fn paco_workspace_bytes<F: CKKSPaCoScalar>(plan: &PaCoPlan) -> CKKSResult<usize> {
    plan.n()
        .checked_mul(8 * size_of::<F>())
        .ok_or_else(|| anyhow::anyhow!("PaCo coefficient encoding scratch size overflow").into())
}

/// The quantization onto `pt` of slots of magnitude at most `bound`, when the device computes it and no value is
/// refused.
fn bounded<RT: GpuRuntime>(pt: &CKKSPlaintextOwned<NTT4x30Gpu<RT>>, n: usize, bound: f64) -> Option<Quantization<Standard>> {
    device_quantization::<RT, Standard, _>(pt, n).filter(|quantization| quantization.admits(bound))
}

/// The four beta plaintexts of the canonical ciphertext `ct`, as `ckks_paco_coeff_encodings_host`. `None` when the
/// device does not serve the scalar of `format` or the layout, which the host then encodes or refuses.
pub(crate) fn paco_coeff_encodings<RT: GpuRuntime>(
    module: &Module<NTT4x30Gpu<RT>>,
    format: Option<Format>,
    base2k: Base2K,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &PaCoPlan,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> CKKSResult<Option<[CKKSPlaintextOwned<NTT4x30Gpu<RT>>; 4]>> {
    match format {
        Some(Format::F64) => encode_paco::<RT, f64>(module, base2k, ct, plan, scratch),
        Some(Format::F128) => encode_paco::<RT, Quad>(module, base2k, ct, plan, scratch),
        _ => Ok(None),
    }
}

fn encode_paco<RT: GpuRuntime, F: CKKSPaCoScalar>(
    module: &Module<NTT4x30Gpu<RT>>,
    base2k: Base2K,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &PaCoPlan,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> CKKSResult<Option<[CKKSPlaintextOwned<NTT4x30Gpu<RT>>; 4]>> {
    validate_paco_encoding(module, plan, base2k)?;
    let (n, h, c, k) = (plan.n(), plan.h(), plan.c(), plan.k());
    let log_q = plan.log_q() as usize;
    let (Some(format), Some((body, mask))) = (format_of::<F>(), residues(ct, n, log_q)) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(4);
    for _ in 0..4 {
        let pt = paco_beta_plaintext(module, plan, base2k)?;
        // A slot is a sum of `c` roots of unity.
        let Some(quantization) = bounded(&pt, n, c as f64) else {
            return Ok(None);
        };
        out.push((pt, quantization));
    }

    let _access = access::shared();
    let radix = ct.base2k().as_usize();
    let size = log_q.div_ceil(radix);
    let (log_m, log_width) = (plan.half_n().ilog2(), (2 * c).ilog2());
    let log_low = match plan.slot_order() {
        PaCoSlotOrder::Natural => 0,
        PaCoSlotOrder::BitRevLow => plan.log_c() - 1,
    };
    // Values of a public ciphertext: the temporaries are not wiped.
    let total = paco_workspace_bytes::<F>(plan)?;
    let bytes = total / 2;
    let (work, _) = scratch.borrow().take_region(total);
    let blocks = work.region(0, bytes).binding().expect("PaCo block storage");
    let data = work.region(bytes, bytes);
    let packed = data.binding().expect("PaCo slot storage");
    assert_holds::<u64>(&blocks, bytes / size_of::<u64>());
    assert_holds::<u64>(&packed, bytes / size_of::<u64>());
    launch_words!(
        RT, W, Label::CkksPhases, bytes + n * size * 8, paco_raw_kernel::<W>, (2 * n, RT::GROUP, RT::GROUP);
        [blocks => W, body.binding => W];
        [
            n as u32, h as u32, c as u32, k as u32, log_q as u32, blocks.base::<u64>(), body.base, mask.base, body.stride, size as u32,
            radix as u32, (size * radix - log_q) as u32
        ];
        [format]
    );
    if format == Format::F128 {
        // Each raw PaCo block has c phases followed by c padding slots.
        finish_phases_host::<RT, F>(&blocks, 4 * n, 2 * c, c, log_q);
    }
    with_twiddles::<RT, F>(module, |twiddles| {
        forward_stages::<RT, F>(twiddles, &blocks, &blocks, log_width, n / c, false, format)
    })?;
    launch_words!(
        RT, W, Label::CkksPhaseSlots, 2 * bytes, paco_pack_kernel::<W>, (2 * n, RT::GROUP, RT::GROUP);
        [packed => W, blocks => W];
        [log_m, log_width, log_low as u32, packed.base::<u64>(), blocks.base::<u64>(), GALOIS_GENERATOR_ROTATION as u32];
        [format.words() as u32]
    );
    with_twiddles::<RT, F>(module, |twiddles| {
        inverse_stages::<RT, F>(twiddles, &packed, log_m, 4, format)
    })?;
    let out: Vec<_> = out
        .into_iter()
        .enumerate()
        .map(|(t, (mut pt, quantization))| {
            quantize_device::<RT, Standard, _>(
                module,
                &mut pt,
                &data
                    .region(t * n * format.bytes(), n * format.bytes())
                    .binding()
                    .expect("PaCo slot storage"),
                None,
                &quantization,
                format,
            );
            pt
        })
        .collect();
    Ok(out.try_into().ok())
}

/// Space for four phase scalars per coefficient and one batch of slot transforms.
pub(crate) fn ship_workspace_bytes<F: CKKSShipScalar>(plan: &ShipPlan) -> CKKSResult<usize> {
    let batch = 4 * plan.theta().min(SHIP_BATCH / 4);
    plan.n()
        .checked_mul(size_of::<F>())
        .and_then(|bytes| bytes.checked_mul(4 + batch))
        .ok_or_else(|| anyhow::anyhow!("SHIP coefficient encoding scratch size overflow").into())
}

/// The plaintext material of the bottom ciphertext `ct`, as `ckks_ship_coeff_encodings_host`. `None` when the device
/// does not serve the scalar of `format` or the layout, which the host then encodes or refuses.
pub(crate) fn ship_coeff_encodings<RT: GpuRuntime>(
    module: &Module<NTT4x30Gpu<RT>>,
    format: Option<Format>,
    base2k: Base2K,
    complex: bool,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &ShipPlan,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> CKKSResult<Option<ShipCoeffEncodings<GpuBuf<RT>, i64>>> {
    match format {
        Some(Format::F64) => encode_ship::<RT, f64>(module, base2k, complex, ct, plan, scratch),
        Some(Format::F128) => encode_ship::<RT, Quad>(module, base2k, complex, ct, plan, scratch),
        _ => Ok(None),
    }
}

fn encode_ship<RT: GpuRuntime, F: CKKSShipScalar>(
    module: &Module<NTT4x30Gpu<RT>>,
    base2k: Base2K,
    complex: bool,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &ShipPlan,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> CKKSResult<Option<ShipCoeffEncodings<GpuBuf<RT>, i64>>> {
    let (n, m, radix) = (plan.n(), plan.half_n(), base2k.as_usize());
    if ct.base2k() != base2k || !(1..63).contains(&radix) || radix >= F::MANTISSA_BITS as usize {
        return Ok(None);
    }
    let (Some(format), Some((body, mask))) = (format_of::<F>(), residues(ct, n, radix)) else {
        return Ok(None);
    };
    let scale = plan.log_delta_work();
    let gamma = plan.body_factor::<F>()?;
    let bound = gamma.to_f64().unwrap_or(f64::INFINITY);
    let gamma: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&gamma));
    let last = gamma.len() - 2;
    let alloc = |k: usize, bound: f64| -> CKKSResult<_> {
        let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(m, base2k, k.into());
        pt.set_meta_checked(GLWEPlaintextMeta {
            scale: Scale::Log(scale),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        })?;
        Ok(bounded(&pt, n, bound).map(|quantization| (pt, quantization)))
    };

    let _access = access::shared();
    let log_m = m.ilog2();
    let generator = GALOIS_GENERATOR_ROTATION as u32;
    let vectors = 4 * plan.theta();
    let bytes = ship_workspace_bytes::<F>(plan)?;
    let (work, _) = scratch.borrow().take_region(bytes);
    let phase_bytes = 4 * n * size_of::<F>();
    let phases = work.region(0, phase_bytes).binding().expect("phase storage");
    let data = work.region(phase_bytes, bytes - phase_bytes);
    let slots = data.binding().expect("slot storage");
    assert_holds::<u64>(&phases, phase_bytes / size_of::<u64>());
    assert_holds::<u64>(&slots, (bytes - phase_bytes) / size_of::<u64>());
    let encode = |targets: Vec<(CKKSPlaintextOwned<NTT4x30Gpu<RT>>, Quantization<Standard>)>| -> CKKSResult<Vec<_>> {
        with_twiddles::<RT, F>(module, |twiddles| {
            inverse_stages::<RT, F>(twiddles, &slots, log_m, targets.len(), format)
        })?;
        Ok(targets
            .into_iter()
            .enumerate()
            .map(|(index, (mut pt, quantization))| {
                quantize_device::<RT, Standard, _>(
                    module,
                    &mut pt,
                    &data
                        .region(index * n * format.bytes(), n * format.bytes())
                        .binding()
                        .expect("slot storage"),
                    None,
                    &quantization,
                    format,
                );
                pt
            })
            .collect())
    };

    let halves = 1 + usize::from(complex);
    let Some(targets) = (0..halves)
        .map(|_| alloc(plan.raised_k(radix), bound))
        .collect::<CKKSResult<Option<Vec<_>>>>()?
    else {
        return Ok(None);
    };
    launch_words!(
        RT, W, Label::CkksPhases, 2 * n * (8 + 2 * format.bytes()), ship_phases_kernel::<W>, (2 * n, RT::GROUP, RT::GROUP);
        [phases => W, body.binding => W];
        [n as u32, phases.base::<u64>(), body.base, mask.base, body.stride, radix as u32];
        [format]
    );
    if format == Format::F128 {
        // SHIP stores one adjacent cosine and sine per body or mask coefficient.
        finish_phases_host::<RT, F>(&phases, 4 * n, 1, 1, radix);
    }
    launch_words!(
        RT, W, Label::CkksPhaseSlots, 2 * halves * n * format.bytes(), ship_body_kernel::<W>, (halves * m, RT::GROUP, RT::GROUP);
        [slots => W, phases => W];
        [log_m, halves as u32, slots.base::<u64>(), phases.base::<u64>(), gamma[0], gamma[1], gamma[last], gamma[last + 1], generator];
        [format]
    );
    let mut body = encode(targets)?.into_iter();
    let (pt0, pt0_2) = (body.next().expect("one plaintext per half"), body.next());

    let mut pi = Vec::with_capacity(plan.sparse_hamming_weight());
    for slot in 0..plan.sparse_hamming_weight() {
        let mut encoded = Vec::with_capacity(vectors);
        for first in (0..vectors).step_by(SHIP_BATCH) {
            let count = SHIP_BATCH.min(vectors - first);
            let Some(targets) = (0..count)
                .map(|_| alloc(scale + radix, 1.0))
                .collect::<CKKSResult<Option<Vec<_>>>>()?
            else {
                return Ok(None);
            };
            launch_words!(
                RT, W, Label::CkksPhaseSlots, 2 * count * n * format.bytes(), ship_mask_kernel::<W>, (count * m, RT::GROUP, RT::GROUP);
                [slots => W, phases => W];
                [log_m, count as u32, slots.base::<u64>(), phases.base::<u64>(), first as u32, plan.mask_rotation(slot) as u32, generator];
                [format.words() as u32]
            );
            encoded.extend(encode(targets)?);
        }
        pi.push(encoded);
    }
    Ok(Some(ShipCoeffEncodings { pt0, pt0_2, pi }))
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
    use super::*;
    use crate::{
        runtime::{Pair, RuntimeDevice, launch},
        tests::Runtime,
    };
    use poulpy_ckks::numerics::CKKSFloat;

    #[cube(launch_unchecked)]
    fn cos_sin_kernel<W: Word + FloatCell>(out: &mut [W], input: &[W], count: u32, #[comptime] format: Format) {
        let i = ABSOLUTE_POS as u32;
        if i < count {
            let x = load::<W, W>(input, 0u32, i, format);
            let (cos, sin) = cos_sin(&x);
            store(out, 0u32, 2u32 * i, &cos, format);
            store(out, 0u32, 2u32 * i + 1u32, &sin, format);
        }
    }

    /// Random angles, the multiples of `pi / 4` with their neighbors, which take every number of reduction steps, and
    /// the bounds between the cases of the reduction.
    #[test]
    fn cosine_and_sine_match_libm() {
        let mut angles: Vec<f64> = (0..1u64 << 16)
            .map(|i| {
                let word = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32 % 64);
                (word >> 11) as f64 * (-53f64).exp2() * [0.8, 2.5, 7.2, 13.0, 1.0e6][i as usize % 5]
            })
            .collect();
        angles.extend((0..64).map(|e| std::f64::consts::TAU * (-(e as f64)).exp2()));
        for n in 0..4096 {
            let near = f64::from(n) * std::f64::consts::FRAC_PI_4;
            for ulps in -3i64..=3 {
                angles.push(f64::from_bits(near.to_bits().saturating_add_signed(ulps)));
            }
        }
        for high in [
            0x3FE9_21FBu64,
            0x3FF9_21FB,
            0x4002_D97C,
            0x4009_21FB,
            0x400F_6A7A,
            0x4012_D97C,
            0x4015_FDBC,
            0x4019_21FB,
            0x401C_463B,
        ] {
            for low in [0, 1, 0x5444_2D18, 0xFFFF_FFFF] {
                for step in [high - 1, high, high + 1] {
                    angles.push(f64::from_bits(step << 32 | low));
                }
            }
        }
        let negated: Vec<f64> = angles.iter().map(|x| -x).collect();
        angles.extend(negated);
        angles.retain(|x| x.is_finite());

        matches_the_host(&angles);
    }

    fn matches_the_host<F: CKKSFloat + CKKSEncodingScalar>(angles: &[F]) {
        matches_on::<F, Pair>(angles);
        if Runtime::native_words() {
            matches_on::<F, u64>(angles);
        }
    }

    fn matches_on<F: CKKSFloat + CKKSEncodingScalar, W: Word + FloatCell>(angles: &[F]) {
        let format = format_of::<F>().unwrap();
        let input = GpuBuf::<Runtime>::from_host(bytemuck::cast_slice(angles));
        let bytes = 2 * format.bytes() * angles.len();
        let out = GpuBuf::<Runtime>::uninit(bytes);
        let (input, output) = (input.view().binding().unwrap(), out.view().binding().unwrap());
        launch!(
            Runtime, Label::CkksPhases, bytes, cos_sin_kernel::<W>, (angles.len(), Runtime::GROUP, Runtime::GROUP);
            [output => W, input => W];
            [angles.len() as u32];
            [format]
        );
        let out = out.to_host();
        for (x, got) in angles.iter().zip(out[..bytes].chunks_exact(2 * format.bytes())) {
            let (sin, cos) = x.ckks_sin_cos();
            assert_eq!(got, bytemuck::cast_slice::<F, u8>(&[cos, sin]), "at {x:?}");
        }
    }
}
