//! Registration of the `poulpy-gbfv` extension points.
//!
//! The homomorphic families are the reference and derived bodies, on the
//! device. Encoding and grid rounding are exact big-integer work whose result
//! every backend reaches bit for bit. Grid rounding runs on the device for a
//! modulus below `2^62` and an output precision of at least 63 bits, the
//! bootstrapping's (`round_to_grid_kernel`), exact in 64-bit words; any other
//! rounding, and the encoding, are staged through the host and computed by the
//! portable kernels, [`GBFVEncodingPlans`] and [`GBFVGridPlan`].

use cubecl::prelude::*;
use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_cpu_portable::{gbfv_encoding::GBFVEncodingPlans, gbfv_grid::GBFVGridPlan};
use poulpy_gbfv::{
    layouts::{GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesInfos},
    oep::{GBFVEncodingImpl, GBFVGridImpl},
};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Module, ScratchArena, VecZnx, ZnxViewMut},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, column_ref},
    runtime::{GpuMut, GpuRef, GpuRuntime, Label, launch},
};

/// A zeroed dense host container of `n` coefficients, `cols` columns and `size` limbs.
fn host_zeroed(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
    VecZnx::from_data(
        AlignedBuf::from(vec![0u8; VecZnx::<AlignedBuf, i64>::bytes_of(n, cols, size)]),
        n,
        cols,
        size,
    )
}

/// A dense host copy of the device view `a`: one transfer when the view is
/// dense, one per limb of a column otherwise.
fn download<RT: GpuRuntime>(a: &VecZnx<GpuRef<'_, RT>, i64>) -> VecZnx<AlignedBuf, i64> {
    let shape = a.shape();
    let mut host = host_zeroed(shape.n(), shape.cols(), shape.size());
    if shape.is_dense() {
        let bytes = host.data().len().min(a.data().len());
        a.data().region(0, bytes).read_prefix(&mut host.data_mut()[..bytes]);
        return host;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for col in 0..shape.cols() {
        for limb in 0..shape.size() {
            let offset = shape.scalar_offset(col, limb) * size_of::<i64>();
            a.data()
                .region(offset, limb_bytes)
                .read_prefix(bytemuck::cast_slice_mut(host.at_mut(col, limb)));
        }
    }
    host
}

/// Writes the columns `cols` of the dense host container `host` into the device view `res`, of
/// the same degree and limb count: one transfer when the view is dense and every column is
/// written, one per limb of a column otherwise.
fn upload<RT: GpuRuntime>(res: &mut VecZnx<GpuMut<'_, RT>, i64>, host: &VecZnx<AlignedBuf, i64>, cols: std::ops::Range<usize>) {
    let shape = res.shape();
    assert!(
        shape.n() == host.n() && shape.size() == host.size() && shape.cols() == host.cols(),
        "staged container differs from the device view"
    );
    if shape.is_dense() && cols == (0..shape.cols()) {
        let bytes = host.data().len().min(res.data().len());
        res.data_mut().region_mut(0, bytes).write_prefix(&host.data()[..bytes]);
        return;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for col in cols {
        for limb in 0..shape.size() {
            let offset = shape.scalar_offset(col, limb) * size_of::<i64>();
            res.data_mut()
                .region_mut(offset, limb_bytes)
                .write_prefix(bytemuck::cast_slice(poulpy_hal::layouts::ZnxView::at(host, col, limb)));
        }
    }
}

unsafe impl<RT: GpuRuntime> GBFVEncodingImpl for NTT4x30Gpu<RT> {
    type Plans = GBFVEncodingPlans;

    fn gbfv_encoding_plans_create(_module: &Module<Self>, q: &UBig, roots: &[UBig]) -> Self::Plans {
        GBFVEncodingPlans::new(q, roots)
    }

    fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<Self>, _n: usize, _plans: &Self::Plans) -> usize {
        0
    }

    fn gbfv_encode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GBFVResiduesBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k: usize = LWEInfos::base2k(res).as_usize();
        let residues: Vec<u8> = a
            .data
            .region(0, GBFVResidues::<AlignedBuf>::bytes_of(a.n(), a.limbs()))
            .to_host();
        let data = res.data_mut();
        // The encoder writes every limb of column 0: nothing is read back first.
        let mut host = host_zeroed(data.n(), data.cols(), data.size());
        plans.encode_slots(&mut host, base2k, &residues);
        upload(data, &host, 0..1);
    }

    fn gbfv_decode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GBFVResiduesBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k: usize = LWEInfos::base2k(a).as_usize();
        let host_a = download(a.data());
        let bytes: usize = GBFVResidues::<AlignedBuf>::bytes_of(res.n(), res.limbs());
        let mut residues: Vec<u8> = vec![0u8; bytes];
        plans.decode_slots(&mut residues, &host_a, base2k);
        res.data.region_mut(0, bytes).write_prefix(&residues);
    }
}

/// Bits of the moduli the grid kernel takes, `m < 2^GRID_MODULUS_BITS`: its long division keeps
/// partial remainders below `4m`, which fit in a word.
const GRID_MODULUS_BITS: usize = 62;

/// Widest radix of the grid kernel, on both sides, that of the crate's other kernels
/// (`znx::normalize::KERNEL_RADIX`): a digit and its carries stay in two words, and the balanced
/// digits' `2^radix` in one.
const GRID_RADIX: usize = 62;

/// Lowest output precision of the grid kernel: the bits of the numerator `A 2^(k + 1) + m` below
/// bit `k` are those of `m` alone, which needs `k >= GRID_MODULUS_BITS`; the kernel takes one bit
/// more.
const GRID_MIN_RES_K: usize = GRID_MODULUS_BITS + 1;

/// High 64 bits of the unsigned product `x * y`.
#[cube]
fn mul_hi(x: u64, y: u64) -> u64 {
    let mask = 0xFFFF_FFFFu64;
    let x0 = x & mask;
    let x1 = x >> 32u64;
    let y0 = y & mask;
    let y1 = y >> 32u64;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let middle = (p00 >> 32u64) + (p01 & mask) + (p10 & mask);
    x1 * y1 + (p01 >> 32u64) + (p10 >> 32u64) + (middle >> 32u64)
}

/// The rounding of coefficient `i` of one column of `a` to the grid `(1 / m) Z`, into the same
/// coefficient of that column of `res`, as the contract of `gbfv_round_to_grid_with_plan`
/// defines it, exactly, in 64-bit words: for `m < 2^62`, `62 >= base2k >= 1` on both sides and
/// `63 <= res_k <= res_base2k * res_size`.
///
/// `y = round(m X / 2^W)`, `W = a_base2k * a_size`, is the carry of the product of `m` by the
/// digits of `X mod 2^W`, both streams read from the least significant limb: the digits are made
/// canonical (the input's need not be) as the product consumes them, and `2^(W - 1)` joins at
/// the top digit. Then `Y = round(y 2^k / m)` keeps its low `k` bits only (`res` holds `Y`
/// modulo `2^k` above `low_bits = W_r - k` zero bits), and those are the low `k` bits of
/// `floor((A 2^(k + 1) + m) / 2m)`, `A = y + m` in `[m / 2, 3m / 2)`: a long division emits them
/// from the top, bit `k` first, into raw `res_base2k`-bit chunks from the most significant limb,
/// which a second pass from the least significant limb turns into balanced digits.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn round_to_grid_kernel(
    res: &mut [u64],
    a: &[u64],
    n: u32,
    a_base: u32,
    a_stride: u32,
    a_size: u32,
    a_base2k: u32,
    res_base: u32,
    res_stride: u32,
    res_size: u32,
    res_base2k: u32,
    low_bits: u32,
    m: u64,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        // y = round(m X / 2^W) mod m.
        let ab = a_base2k as u64;
        let ab_up = 64u64 - ab;
        let a_mask = (1u64 << ab) - 1u64;
        let mut digit_carry = 0u64;
        let mut product_carry = 0u64;
        for t in 0..a_size {
            let x = a[(a_base + (a_size - 1u32 - t) * a_stride + i) as usize];
            // The signed sum `x + digit_carry` in 128 bits, its low `ab` bits the digit.
            let lo = x + digit_carry;
            let mut hi = (0u64 - (x >> 63u64)) + (0u64 - (digit_carry >> 63u64));
            if lo < x {
                hi += 1u64;
            }
            let digit = lo & a_mask;
            digit_carry = (lo >> ab) | (hi << ab_up);
            // The product `m * digit + product_carry`, and `2^(ab - 1)` at the top digit.
            let mut add = product_carry;
            if t == a_size - 1u32 {
                add += 1u64 << (ab - 1u64);
            }
            let p_lo = m * digit;
            let mut p_hi = mul_hi(m, digit);
            let sum = p_lo + add;
            if sum < p_lo {
                p_hi += 1u64;
            }
            product_carry = (sum >> ab) | (p_hi << ab_up);
        }
        let mut y = product_carry;
        if y >= m {
            y -= m;
        }
        // A = y + m for the centered y, in [m / 2, 3m / 2).
        let mut r = y;
        if 2u64 * y < m {
            r += m;
        }
        // The long division of `A 2^(k + 1) + m` by `d = 2m`: bit `k` of the quotient, dropped.
        let d = 2u64 * m;
        r *= 2u64;
        if r >= d {
            r -= d;
        }
        let rb = res_base2k as u64;
        for t in 0..res_size {
            let chunk_low = (res_size - 1u32 - t) * res_base2k;
            let mut chunk = 0u64;
            for b in 0..res_base2k {
                let p = chunk_low + res_base2k - 1u32 - b;
                let mut bit = 0u64;
                if p >= low_bits {
                    // Quotient bit `p - low_bits`, the numerator's bit being that of `m`.
                    let q = p - low_bits;
                    let mut m_bit = 0u64;
                    if q < 64u32 {
                        m_bit = (m >> (q as u64)) & 1u64;
                    }
                    r = 2u64 * r + m_bit;
                    if r >= d {
                        r -= d;
                        bit = 1u64;
                    }
                }
                chunk = (chunk << 1u64) | bit;
            }
            res[(res_base + t * res_stride + i) as usize] = chunk;
        }
        // Balanced digits, from the least significant limb, modulo 2^(W_r).
        let half = 1u64 << (rb - 1u64);
        let full = 1u64 << rb;
        let mut carry = 0u64;
        for t in 0..res_size {
            let index = (res_base + (res_size - 1u32 - t) * res_stride + i) as usize;
            let v = res[index] + carry;
            if v >= half {
                res[index] = v - full;
                carry = 1u64;
            } else {
                res[index] = v;
                carry = 0u64;
            }
        }
    }
}

/// The rounding of every column of `a` to the grid `(1 / m) Z` into `res`, at the precision
/// `res_k`, on the device ([`round_to_grid_kernel`]); `false`, writing nothing, outside its domain:
/// `m >= 2^62`, a radix of 0 or above 62, `res_k` below 63 or above `res`'s width, other degrees or
/// column counts, or a view without storage.
pub(crate) fn round_to_grid_device<RT: GpuRuntime>(
    m: u64,
    res: &mut VecZnx<GpuMut<'_, RT>, i64>,
    res_base2k: usize,
    res_k: usize,
    a: &VecZnx<GpuRef<'_, RT>, i64>,
    a_base2k: usize,
) -> bool {
    let res_width = res_base2k * res.size();
    let in_domain = m < 1 << GRID_MODULUS_BITS
        && (1..=GRID_RADIX).contains(&a_base2k)
        && (1..=GRID_RADIX).contains(&res_base2k)
        && (GRID_MIN_RES_K..=res_width).contains(&res_k)
        && a.size() > 0
        && res.n() == a.n()
        && res.cols() == a.cols();
    if !in_domain {
        return false;
    }
    if !(0..a.cols()).all(|col| column_mut(res, col).is_some() && column_ref(a, col).is_some()) {
        return false;
    }
    for col in 0..a.cols() {
        let r = column_mut(res, col).expect("checked above");
        let a = column_ref(a, col).expect("checked above");
        let units = r.n;
        launch!(
            RT, Label::GbfvGridRound, units * 8 * (a.size + 3 * r.size), round_to_grid_kernel, (units, RT::GROUP, RT::GROUP);
            [
                r.binding => u64,
                a.binding => u64,
            ];
            [
                r.n as u32,
                a.base,
                a.stride,
                a.size as u32,
                a_base2k as u32,
                r.base,
                r.stride,
                r.size as u32,
                res_base2k as u32,
                (res_width - res_k) as u32,
                m,
            ];
            []
        );
    }
    true
}

/// The plan of a grid `(1 / M) Z` on the device: the portable plan, which serves the roundings
/// outside the kernel's domain, and `M` in a word when it is below `2^62`.
pub struct GpuGridPlan {
    host: GBFVGridPlan,
    m: Option<u64>,
}

unsafe impl<RT: GpuRuntime> GBFVGridImpl for NTT4x30Gpu<RT> {
    type GridPlan = GpuGridPlan;

    fn gbfv_grid_plan_create(_module: &Module<Self>, m: &UBig) -> Self::GridPlan {
        GpuGridPlan {
            host: GBFVGridPlan::new(m),
            m: u64::try_from(m).ok().filter(|m| *m < 1 << GRID_MODULUS_BITS),
        }
    }

    fn gbfv_round_to_grid_with_plan_tmp_bytes(_module: &Module<Self>, _n: usize, _plan: &Self::GridPlan) -> usize {
        0
    }

    fn gbfv_round_to_grid_with_plan(
        _module: &Module<Self>,
        plan: &Self::GridPlan,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let res_base2k: usize = LWEInfos::base2k(res).as_usize();
        let res_k: usize = LWEInfos::k(res).as_usize();
        let a_base2k: usize = LWEInfos::base2k(a).as_usize();
        if let Some(m) = plan.m
            && round_to_grid_device(m, res.data_mut(), res_base2k, res_k, a.data(), a_base2k)
        {
            return;
        }
        let host_a = download(a.data());
        let data = res.data_mut();
        // The rounding writes every limb of every column: nothing is read back first.
        let mut host = host_zeroed(data.n(), data.cols(), data.size());
        plan.host.round_to_grid(&mut host, res_base2k, res_k, &host_a, a_base2k);
        let cols = 0..data.cols();
        upload(data, &host, cols);
    }
}

/// The reference and derived families, on the device.
macro_rules! impl_gbfv {
    ($be:ty) => {
        ::poulpy_gbfv::impl_gbfv_encryption_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_add_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mul_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_automorphism_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_linear_map_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_polynomial_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_keyswitch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_inner_product_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!($be);
    };
}

#[cfg(feature = "enable-cuda")]
impl_gbfv!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
impl_gbfv!(crate::NTT4x30Hip);
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
impl_gbfv!(crate::NTT4x30Wgpu);
