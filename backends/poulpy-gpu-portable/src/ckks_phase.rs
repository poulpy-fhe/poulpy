//! The PaCo and SHIP coefficient encodings on the device: the phases of the coefficients of a public ciphertext, their
//! arrangement in slots, and the encoding of these slots by the kernels of [`crate::ckks_encode`].
//!
//! The plaintexts are byte for byte those of the host definitions. The sine and the cosine are those of the pure-Rust
//! libm, by the same operations computed on integers ([`crate::float`]). Only `f64` runs here: the other scalar of
//! these encodings is `Quad`. The slots are bounded by the plan, so no encoding reads a verdict back.

use cubecl::prelude::*;
use poulpy_ckks::{
    CKKSResult, GLWEPlaintextMeta, Scale, SlotLayout, SlotsKind,
    encoding::paco_beta_plaintext,
    layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, PaCoPlan, PaCoSlotOrder, ShipCoeffEncodings, ShipPlan},
    oep::{validate_paco_encoding, with_encoding_plans},
};
use poulpy_core::layouts::{Base2K, GLWEBackendRef, GLWEInfos, LWEInfos};
use poulpy_hal::{
    GALOIS_GENERATOR_ROTATION,
    layouts::{Module, Standard},
};

use crate::{
    NTT4x30Gpu,
    ckks_decode::{Twiddles, forward_stages, integer_of, slot_position},
    ckks_encode::{Quantization, inverse_stages},
    ckks_impl::{device_quantization, quantize_device},
    float::{Format, Soft, add, mul, negate_if, normalize_round, pack, unpack},
    hal_impl::column_ref,
    runtime::{Binding, GpuBuf, GpuRuntime, Label, access, launch},
    znx::Column,
};

const F64: Format = Format::F64;

/// Vectors of a SHIP support slot encoded by the same launches.
const SHIP_BATCH: usize = 32;

/// The `f64` of encoding `bits`.
#[cube]
fn constant(#[comptime] bits: u64) -> Soft {
    Soft {
        sign: comptime!((bits >> 63) as u32).runtime(),
        exp: comptime!((bits >> 52 & 0x7FF) as i32 - 1023).runtime(),
        mant: comptime!(1 << 63 | bits << 11).runtime(),
    }
}

#[cube]
fn sub(x: &Soft, y: &Soft) -> Soft {
    add(x, &negate_if(y, 1u32), F64)
}

#[cube]
fn times(x: &Soft, y: &Soft) -> Soft {
    mul(x, y, F64)
}

/// `x + y * z`, rounded twice.
#[cube]
fn add_times(x: &Soft, y: &Soft, z: &Soft) -> Soft {
    add(x, &times(y, z), F64)
}

#[cube]
fn choose(first: bool, x: &Soft, y: &Soft) -> Soft {
    Soft {
        sign: select(first, x.sign, y.sign),
        exp: select(first, x.exp, y.exp),
        mant: select(first, x.mant, y.mant),
    }
}

/// `k_sin` of libm: the sine of `x + tail`, `reduced` telling that the tail counts.
#[cube]
fn kernel_sin(x: &Soft, tail: &Soft, reduced: bool) -> Soft {
    let s1 = constant(0xBFC5_5555_5555_5549u64);
    let z = times(x, x);
    let w = times(&z, &z);
    let inner = add_times(&constant(0xBF2A_01A0_19C1_61D5u64), &z, &constant(0x3EC7_1DE3_57B1_FE7Du64));
    let outer = add_times(&constant(0xBE5A_E5E6_8A2B_9CEBu64), &z, &constant(0x3DE5_D93A_5ACF_D57Cu64));
    let r = add_times(
        &add_times(&constant(0x3F81_1111_1110_F8A6u64), &z, &inner),
        &times(&z, &w),
        &outer,
    );
    let v = times(&z, x);
    let whole = add_times(x, &v, &add_times(&s1, &z, &r));
    let bent = sub(&times(&constant(0x3FE0_0000_0000_0000u64), tail), &times(&v, &r));
    let split = sub(x, &sub(&sub(&times(&z, &bent), tail), &times(&v, &s1)));
    choose(reduced, &split, &whole)
}

/// `k_cos` of libm: the cosine of `x + tail`.
#[cube]
fn kernel_cos(x: &Soft, tail: &Soft) -> Soft {
    let one = constant(0x3FF0_0000_0000_0000u64);
    let z = times(x, x);
    let w = times(&z, &z);
    let inner = add_times(&constant(0xBF56_C16C_16C1_5177u64), &z, &constant(0x3EFA_01A0_19CB_1590u64));
    let outer = add_times(&constant(0x3E21_EE9E_BDB4_B1C4u64), &z, &constant(0xBDA8_FAE9_BE88_38D4u64));
    let r = add_times(
        &times(&z, &add_times(&constant(0x3FA5_5555_5555_554Cu64), &z, &inner)),
        &times(&w, &w),
        &add_times(&constant(0xBE92_7E4F_809C_52ADu64), &z, &outer),
    );
    let half = times(&constant(0x3FE0_0000_0000_0000u64), &z);
    let top = sub(&one, &half);
    let rest = sub(&times(&z, &r), &times(x, tail));
    add(&top, &add(&sub(&sub(&one, &top), &half), &rest, F64), F64)
}

/// The encodings of the cosine and the sine of `x`, below `2^20 * pi / 2` in magnitude, as `cos` and `sin` of libm.
///
/// `rem_pio2` subtracts the nearest multiple `n * pi / 2` of the magnitude, in one step or, next to a multiple, in up
/// to three. Below `9 * pi / 4` it takes `n` from the high word.
#[cube]
fn cos_sin(x: &Soft) -> (u64, u64) {
    let magnitude = Soft {
        sign: 0u32,
        exp: x.exp,
        mant: x.mant,
    };
    let high = u32::cast_from(pack(&magnitude, F64) >> 32u64);
    let to_int = constant(0x4338_0000_0000_0000u64);
    let nearest = sub(&add_times(&to_int, &magnitude, &constant(0x3FE4_5F30_6DC9_C883u64)), &to_int);
    let small = high <= 0x401C_463Bu32;
    let mut n = u32::cast_from(high > 0x3FE9_21FBu32)
        + u32::cast_from(high > 0x4002_D97Cu32)
        + u32::cast_from(high > 0x400F_6A7Au32)
        + u32::cast_from(high > 0x4015_FDBCu32);
    if !small {
        n = u32::cast_from(nearest.mant >> u64::cast_from(63i32 - nearest.exp));
    }
    let multiple = normalize_round(0u32, 0u32, 63i32, u64::cast_from(n), 0u64, F64);

    let r1 = sub(&magnitude, &times(&multiple, &constant(0x3FF9_21FB_5440_0000u64)));
    let w1 = times(&multiple, &constant(0x3DD0_B461_1A62_6331u64));
    let y1 = sub(&r1, &w1);
    let close = !small
        || (high <= 0x400F_6A7Au32 && (high & 0xF_FFFFu32) == 0x9_21FBu32)
        || high == 0x4012_D97Cu32
        || high == 0x4019_21FBu32;
    let second = close && magnitude.exp - y1.exp > 16i32;
    let shift2 = times(&multiple, &constant(0x3DD0_B461_1A60_0000u64));
    let r2 = sub(&r1, &shift2);
    let w2 = sub(
        &times(&multiple, &constant(0x3BA3_198A_2E03_7073u64)),
        &sub(&sub(&r1, &r2), &shift2),
    );
    let y2 = sub(&r2, &w2);
    let third = second && magnitude.exp - y2.exp > 49i32;
    let shift3 = times(&multiple, &constant(0x3BA3_198A_2E00_0000u64));
    let r3 = sub(&r2, &shift3);
    let w3 = sub(
        &times(&multiple, &constant(0x397B_839A_2520_49C1u64)),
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
        pack(&negate_if(&choose(odd == 0u32, &cos, &sin), odd ^ half_turn), F64),
        pack(&negate_if(&choose(odd == 0u32, &sin, &cos), half_turn ^ x.sign), F64),
    )
}

/// The cosine and the sine of the phase `2 pi residue / 2^log_q`, for the signed `residue`.
#[cube]
fn phase(residue: u64, log_q: u32) -> (u64, u64) {
    let sign = 0u64 - (residue >> 63u64);
    let value = normalize_round(
        u32::cast_from(residue >> 63u64),
        0u32,
        63i32,
        (residue ^ sign) - sign,
        0u64,
        F64,
    );
    let turns = times(&constant(0x4019_21FB_5444_2D18u64), &value);
    cos_sin(&Soft {
        sign: turns.sign,
        exp: select(turns.mant == 0u64, turns.exp, turns.exp - i32::cast_from(log_q)),
        mant: turns.mant,
    })
}

/// The raw blocks of the four beta vectors: slot `j < c` of block `v` of chunk `r` of vector `t` is the phase of the
/// coefficient `4h (jk + r)` of the public polynomial `t h + v`, and the slots from `c` are zero. Each block of `2c`
/// slots holds its real parts, then its imaginary parts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn paco_raw_kernel(
    dst: &mut [u64],
    src: &[u64],
    n: u32,
    h: u32,
    c: u32,
    k: u32,
    log_q: u32,
    body_base: u32,
    mask_base: u32,
    stride: u32,
    size: u32,
    base2k: u32,
    surplus: u32,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < 2u32 * n {
        let width = 2u32 * c;
        let block = unit / width;
        let j = unit % width;
        let mut cos = 0u64;
        let mut sin = 0u64;
        if j < c {
            let in_vector = block % (k * h);
            let class = (block / (k * h)) * h + in_vector % h;
            let row = j * k + in_vector / h;
            let at = 4u32 * h * row;
            let wraps = class != 0u32 && row == 0u32;
            let index = select(wraps, n - class, at - select(wraps, 0u32, class));
            let mut residue = integer_of(src, mask_base + index, stride, size, base2k, surplus).0;
            if wraps {
                residue = 0u64 - residue;
            }
            if class == 0u32 {
                residue += integer_of(src, body_base + index, stride, size, base2k, surplus).0;
            }
            let values = phase(residue, log_q);
            cos = values.0;
            sin = values.1;
        }
        let at = 2u32 * block * width + j;
        dst[at as usize] = cos;
        dst[(at + width) as usize] = sin;
    }
}

/// The transformed blocks of [`paco_raw_kernel`] in the slot order of the plan, at the places the inverse transform
/// of the four vectors reads them.
#[cube(launch_unchecked)]
fn paco_pack_kernel(dst: &mut [u64], src: &[u64], log_m: u32, log_width: u32, log_low: u32, generator: u32) {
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
        dst[to as usize] = src[from as usize];
        dst[(to + m) as usize] = src[(from + width) as usize];
    }
}

/// The cosine and the sine of the phase of every coefficient, of the body then of the mask.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ship_phases_kernel(dst: &mut [u64], src: &[u64], n: u32, body_base: u32, mask_base: u32, stride: u32, size: u32, base2k: u32) {
    let unit = ABSOLUTE_POS as u32;
    if unit < 2u32 * n {
        let at = select(unit < n, body_base + unit, mask_base + unit - n);
        let residue = integer_of(src, at, stride, size, base2k, 0u32).0;
        let (cos, sin) = phase(residue & ((1u64 << u64::cast_from(base2k)) - 1u64), base2k);
        dst[(2u32 * unit) as usize] = cos;
        dst[(2u32 * unit + 1u32) as usize] = sin;
    }
}

/// The slots `gamma * (sin, -cos)` of the body phases, one vector of `m` per half, at the places the inverse
/// transform reads them.
#[cube(launch_unchecked)]
fn ship_body_kernel(dst: &mut [u64], phases: &[u64], log_m: u32, vectors: u32, gamma: u64, generator: u32) {
    let unit = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if unit < vectors * m {
        let i = unit & (m - 1u32);
        let to = 2u32 * (unit - i) + slot_position(i, log_m, generator);
        let gamma = unpack(gamma, F64);
        let cos = unpack(phases[(2u32 * unit) as usize], F64);
        let sin = unpack(phases[(2u32 * unit + 1u32) as usize], F64);
        dst[to as usize] = pack(&times(&gamma, &sin), F64);
        dst[(to + m) as usize] = pack(&times(&negate_if(&gamma, 1u32), &cos), F64);
    }
}

/// The vectors `first..first + vectors` of a support slot of mask rotation `rotation`: vector `4c + 2 half + conjugate`
/// is the half `half` of the mask phases, rotated by `rotation + c`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ship_mask_kernel(dst: &mut [u64], phases: &[u64], log_m: u32, vectors: u32, first: u32, rotation: u32, generator: u32) {
    let unit = ABSOLUTE_POS as u32;
    let m = 1u32 << log_m;
    if unit < vectors * m {
        let i = unit & (m - 1u32);
        let vector = first + (unit >> log_m);
        let rotated = (i - rotation - (vector >> 2u32)) & (m - 1u32);
        let from = 2u32 * (2u32 * m + ((vector >> 1u32) & 1u32) * m + rotated);
        let to = 2u32 * (unit - i) + slot_position(i, log_m, generator);
        dst[to as usize] = phases[from as usize];
        dst[(to + m) as usize] = phases[(from + 1u32) as usize] ^ (u64::cast_from(vector & 1u32) << 63u64);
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

/// Calls `run` on the `f64` twiddles the module keeps.
fn with_twiddles<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, run: impl FnOnce(&Twiddles<RT>)) -> CKKSResult<()> {
    with_encoding_plans::<NTT4x30Gpu<RT>, f64, Standard, _>(module, |plans| {
        run(&plans.device);
        Ok(())
    })
}

/// The binding of the `index`-th transform of `n` words in `data`.
fn transform<RT: GpuRuntime>(data: &GpuBuf<RT>, index: usize, n: usize) -> Binding {
    data.region(index * n * 8, n * 8)
        .binding()
        .expect("encoding temporary storage")
}

/// The quantization onto `pt` of slots of magnitude at most `bound`, when the device computes it and no value is
/// refused.
fn bounded<RT: GpuRuntime>(pt: &CKKSPlaintextOwned<NTT4x30Gpu<RT>>, n: usize, bound: f64) -> Option<Quantization<Standard>> {
    device_quantization::<RT, Standard, _>(pt, n).filter(|quantization| quantization.admits(bound))
}

/// The four beta plaintexts of the canonical ciphertext `ct`, as `ckks_paco_coeff_encodings_host`. `None` when the
/// device does not serve the layout, which the host then encodes or refuses.
pub(crate) fn paco_coeff_encodings<RT: GpuRuntime>(
    module: &Module<NTT4x30Gpu<RT>>,
    base2k: Base2K,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &PaCoPlan,
) -> CKKSResult<Option<[CKKSPlaintextOwned<NTT4x30Gpu<RT>>; 4]>> {
    validate_paco_encoding(module, plan, base2k)?;
    let (n, h, c, k) = (plan.n(), plan.h(), plan.c(), plan.k());
    let log_q = plan.log_q() as usize;
    let Some((body, mask)) = residues(ct, n, log_q) else {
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
    let bytes = 4 * n * 8;
    let (blocks, data) = (GpuBuf::<RT>::uninit(bytes), GpuBuf::<RT>::uninit(bytes));
    let blocks = blocks.view().binding().expect("encoding temporary storage");
    let packed = data.view().binding().expect("encoding temporary storage");
    launch!(
        RT, Label::CkksPhases, bytes + n * size * 8, paco_raw_kernel, (2 * n, RT::GROUP, RT::GROUP);
        [blocks => u64, body.binding => u64];
        [
            n as u32, h as u32, c as u32, k as u32, log_q as u32, body.base, mask.base, body.stride, size as u32,
            radix as u32, (size * radix - log_q) as u32
        ];
        []
    );
    with_twiddles(module, |twiddles| {
        forward_stages::<RT, f64>(twiddles, &blocks, (&blocks, 0), log_width, n / c, false, F64)
    })?;
    launch!(
        RT, Label::CkksPhaseSlots, 2 * bytes, paco_pack_kernel, (2 * n, RT::GROUP, RT::GROUP);
        [packed => u64, blocks => u64];
        [log_m, log_width, log_low as u32, GALOIS_GENERATOR_ROTATION as u32];
        []
    );
    with_twiddles(module, |twiddles| inverse_stages::<RT, f64>(twiddles, &packed, log_m, 4, F64))?;
    let out: Vec<_> = out
        .into_iter()
        .enumerate()
        .map(|(t, (mut pt, quantization))| {
            quantize_device::<RT, Standard, _>(module, &mut pt, &transform(&data, t, n), &quantization, F64);
            pt
        })
        .collect();
    Ok(out.try_into().ok())
}

/// The plaintext material of the bottom ciphertext `ct`, as `ckks_ship_coeff_encodings_host`. `None` when the device
/// does not serve the layout, which the host then encodes or refuses.
pub(crate) fn ship_coeff_encodings<RT: GpuRuntime>(
    module: &Module<NTT4x30Gpu<RT>>,
    base2k: Base2K,
    complex: bool,
    ct: &GLWEBackendRef<'_, NTT4x30Gpu<RT>>,
    plan: &ShipPlan,
) -> CKKSResult<Option<ShipCoeffEncodings<GpuBuf<RT>, i64>>> {
    let (n, m, radix) = (plan.n(), plan.half_n(), base2k.as_usize());
    if ct.base2k() != base2k || radix >= f64::MANTISSA_DIGITS as usize {
        return Ok(None);
    }
    let Some((body, mask)) = residues(ct, n, radix) else {
        return Ok(None);
    };
    let scale = plan.log_delta_work();
    let gamma = (1i64 << plan.log_gamma()) as f64 / (std::f64::consts::PI * 4.0);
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
    // Values of a public ciphertext: the temporaries are not wiped.
    let phases = GpuBuf::<RT>::uninit(4 * n * 8);
    let phases = phases.view().binding().expect("encoding temporary storage");
    let vectors = 4 * plan.theta();
    let data = GpuBuf::<RT>::uninit(vectors.min(SHIP_BATCH) * n * 8);
    let slots = data.view().binding().expect("encoding temporary storage");
    let encode = |targets: Vec<(CKKSPlaintextOwned<NTT4x30Gpu<RT>>, Quantization<Standard>)>| -> CKKSResult<Vec<_>> {
        with_twiddles(module, |twiddles| {
            inverse_stages::<RT, f64>(twiddles, &slots, log_m, targets.len(), F64)
        })?;
        Ok(targets
            .into_iter()
            .enumerate()
            .map(|(index, (mut pt, quantization))| {
                quantize_device::<RT, Standard, _>(module, &mut pt, &transform(&data, index, n), &quantization, F64);
                pt
            })
            .collect())
    };

    let halves = 1 + usize::from(complex);
    let Some(targets) = (0..halves)
        .map(|_| alloc(plan.raised_k(radix), gamma))
        .collect::<CKKSResult<Option<Vec<_>>>>()?
    else {
        return Ok(None);
    };
    launch!(
        RT, Label::CkksPhases, 6 * n * 8, ship_phases_kernel, (2 * n, RT::GROUP, RT::GROUP);
        [phases => u64, body.binding => u64];
        [n as u32, body.base, mask.base, body.stride, 1u32, radix as u32];
        []
    );
    launch!(
        RT, Label::CkksPhaseSlots, 2 * halves * n * 8, ship_body_kernel, (halves * m, RT::GROUP, RT::GROUP);
        [slots => u64, phases => u64];
        [log_m, halves as u32, gamma.to_bits(), generator];
        []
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
            launch!(
                RT, Label::CkksPhaseSlots, 2 * count * n * 8, ship_mask_kernel, (count * m, RT::GROUP, RT::GROUP);
                [slots => u64, phases => u64];
                [log_m, count as u32, first as u32, plan.mask_rotation(slot) as u32, generator];
                []
            );
            encoded.extend(encode(targets)?);
        }
        pi.push(encoded);
    }
    Ok(Some(ShipCoeffEncodings { pt0, pt0_2, pi }))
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
    use poulpy_ckks::numerics::CKKSFloat;

    use super::*;
    use crate::{runtime::RuntimeDevice, tests::Runtime};

    #[cube(launch_unchecked)]
    fn cos_sin_kernel(out: &mut [u64], input: &[u64], count: u32) {
        let i = ABSOLUTE_POS;
        if i < count as usize {
            let (cos, sin) = cos_sin(&unpack(input[i], F64));
            out[2 * i] = cos;
            out[2 * i + 1] = sin;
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

        let input = GpuBuf::<Runtime>::from_host(bytemuck::cast_slice(&angles));
        let out = GpuBuf::<Runtime>::uninit(16 * angles.len());
        let (input, output) = (input.view().binding().unwrap(), out.view().binding().unwrap());
        launch!(
            Runtime, Label::CkksPhases, 24 * angles.len(), cos_sin_kernel, (angles.len(), Runtime::GROUP, Runtime::GROUP);
            [output => u64, input => u64];
            [angles.len() as u32];
            []
        );
        let bytes = out.to_host();
        let words: &[u64] = bytemuck::cast_slice(&bytes[..16 * angles.len()]);
        for (x, got) in angles.iter().zip(words.chunks_exact(2)) {
            let (sin, cos) = x.ckks_sin_cos();
            assert_eq!([got[0], got[1]], [cos.to_bits(), sin.to_bits()], "at {x:e}");
        }
    }
}
