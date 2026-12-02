use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use cubecl::prelude::*;
use poulpy_ckks::shaping::{ShapingProfile, conjugate_invariant};
use poulpy_hal::{
    api::{VecZnxAdd, VecZnxNormalize},
    layouts::{Module, Ring, ScratchArena, VecZnxBackendMut, VecZnxBackendRef},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, column_ref},
    module::handle,
    runtime::{Binding, GpuBuf, GpuRuntime, Label, access, launch},
    znx::{Column, KERNEL_RADIX, geometry, normalize_limbs_unit},
};

/// Tables `inverse[..period] ++ U[..period]` keyed by the ring's wire tag and the shaping
/// coefficients: `period` is `2R` on the standard ring and `R` on the conjugate-invariant ring,
/// so a unit without a conjugate-invariant shift has one table per ring. A table depends on the
/// layout, so unlike the transform tables of `Module::new` it is uploaded on the first correction
/// that uses it: a `Replay` closure is called once before it is recorded.
type ShapingKey = (u8, Vec<i16>);
struct ShapingTables<RT: GpuRuntime>(Mutex<HashMap<ShapingKey, Arc<GpuBuf<RT>>>>);

#[cube]
#[allow(clippy::too_many_arguments)]
fn product(a: &[u64], p: &[u64], i: u32, n: u32, a_base: u32, p_base: u32, terms: u32, #[comptime] invariant: bool) -> u64 {
    let stride = n / terms;
    let mut sum = 0u64;
    for t in 0..terms {
        let coeff = p[(p_base + t) as usize];
        let shift = t * stride;
        if invariant {
            let mut index = shift - i;
            if i >= shift {
                index = i - shift;
            }
            sum += coeff * a[(a_base + index) as usize];
            if t != 0u32 {
                let other = i + shift;
                if other < n {
                    sum += coeff * a[(a_base + other) as usize];
                } else if other > n {
                    sum -= coeff * a[(a_base + 2u32 * n - other) as usize];
                }
            }
        } else if i >= shift {
            sum += coeff * a[(a_base + i - shift) as usize];
        } else {
            sum -= coeff * a[(a_base + n + i - shift) as usize];
        }
    }
    sum
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn preimage_kernel(
    h: &mut [u64],
    low: &[u64],
    table: &[u64],
    n: u32,
    h_base: u32,
    low_base: u32,
    table_base: u32,
    terms: u32,
    lambda: u32,
    #[comptime] invariant: bool,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let modulus = 1u64 << lambda as u64;
        let mask = modulus - 1u64;
        let mut value = product(low, table, i, n, low_base, table_base, terms, invariant) & mask;
        if value > mask >> 1u64 {
            value -= modulus;
        }
        h[(h_base + i) as usize] = value;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn correction_kernel(
    carry: &mut [u64],
    h: &[u64],
    low: &[u64],
    table: &[u64],
    n: u32,
    carry_base: u32,
    carry_stride: u32,
    h_base: u32,
    low_base: u32,
    table_base: u32,
    terms: u32,
    lambda: u32,
    #[comptime] invariant: bool,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let c = low[(low_base + i) as usize];
        let gh = product(h, table, i, n, h_base, table_base + terms, terms, invariant);
        let difference = c - gh;
        let sign = 0u64 - (difference >> 63u64);
        carry[(carry_base + i) as usize] = (difference >> lambda as u64) | (sign << (64u64 - lambda as u64));
        carry[(carry_base + carry_stride + i) as usize] = 0u64 - c;
    }
}

/// `sum_t p[p_base + t] * Y^t * x` at coefficient `i = r + u * n / terms` over the standard ring, with `x` at
/// coefficient `r + v * n / terms` in `values[v * orbits + o]` (low halves) and `values[group + v * orbits + o]`
/// (high halves), the orbit of `i` held by the workgroup.
#[cube]
#[allow(clippy::too_many_arguments)]
fn orbit_product(values: &[u32], p: &[u64], p_base: u32, u: u32, o: u32, orbits: u32, terms: u32, #[comptime] group: u32) -> u64 {
    let mut sum = 0u64;
    for t in 0..terms {
        let coeff = p[(p_base + t) as usize];
        let mut v = u + terms - t;
        if v >= terms {
            v -= terms;
        }
        let at = v * orbits + o;
        let x = u64::cast_from(values[at as usize]) | (u64::cast_from(values[(at + group) as usize]) << 32u64);
        // `Y^t` moves `x` past `X^n = -1` when `t > u`.
        if u >= t {
            sum += coeff * x;
        } else {
            sum -= coeff * x;
        }
    }
    sum
}

/// [`CKKSShapedRoundingImpl::ckks_shaped_round`](poulpy_ckks::oep::CKKSShapedRoundingImpl::ckks_shaped_round) over the
/// standard ring, every column in one launch. A workgroup holds `group / terms` whole orbits `r + v * n / terms` of the
/// shaping products: each unit rounds its coefficient of `a` to `c` at `res_k + lambda`, the workgroup forms
/// `h = centered(U^-1 * c mod 2^lambda)` and `g * h` in shared memory, and each unit writes the normalization of
/// `a - g * h * 2^-(res_k + lambda)` at `res_k`, which is the reference's output: `W = c + 2^lambda * M` for the
/// rounding `W` of `a * 2^(res_k + lambda)`, and both round `(W - g * h) / 2^lambda`, an integer, from within `1/4`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn round_kernel(
    res: &mut [u64],
    a: &[u64],
    table: &[u64],
    n: u32,
    cols: u32,
    res_base: u32,
    res_col: u32,
    res_stride: u32,
    res_size: u32,
    a_base: u32,
    a_col: u32,
    a_stride: u32,
    a_size: u32,
    a_base2k: u32,
    res_base2k: u32,
    table_base: u32,
    terms: u32,
    lambda: u32,
    // The single digit `c` at radix `lambda`, `res_k` below the top of `a`.
    low_drop: u32,
    low_insert: u32,
    // The output at `res_k`.
    active_size: u32,
    precision_padding: u32,
    drop: u32,
    insert: u32,
    // The limb of `a` that takes `-g * h * 2^extra_shift`.
    extra_limb: u32,
    extra_shift: u32,
    #[comptime] group: u32,
) {
    let mut values = Shared::<[u32]>::new_slice(comptime!(2usize * group as usize));
    let l = UNIT_POS;
    let orbits = group / terms;
    let u = l / orbits;
    let o = l - u * orbits;
    let blocks = n / group;
    let cube = CUBE_POS as u32;
    let col = cube / blocks;
    let i = (cube - col * blocks) * orbits + o + u * (n / terms);
    // Uniform over the workgroup, so every unit reaches every barrier.
    let active = col < cols;
    let a_at = a_base + col * a_col;
    let res_at = res_base + col * res_col;

    let mut c = 0u64;
    if active {
        c = normalize_limbs_unit(
            res, a, i, res_at, res_stride, res_size, a_at, a_stride, a_size, a_base2k, lambda, 1u32, 0u32, low_drop, low_insert,
            a_size, 0u64, 0u64, false,
        );
    }
    values[l as usize] = u32::cast_from(c);
    values[(l + group) as usize] = u32::cast_from(c >> 32u64);
    sync_cube();

    let modulus = 1u64 << lambda as u64;
    let mask = modulus - 1u64;
    let mut h = orbit_product(&values, table, table_base, u, o, orbits, terms, group) & mask;
    if h > mask >> 1u64 {
        h -= modulus;
    }
    sync_cube();
    values[l as usize] = u32::cast_from(h);
    values[(l + group) as usize] = u32::cast_from(h >> 32u64);
    sync_cube();
    let gh = orbit_product(&values, table, table_base + terms, u, o, orbits, terms, group);

    if active {
        // `-g * h * 2^extra_shift` as a 128-bit two's complement value.
        let negated = 0u64 - gh;
        let mut extra_lo = negated;
        let mut extra_hi = 0u64 - (negated >> 63u64);
        if extra_shift != 0u32 {
            extra_hi = (extra_hi << extra_shift as u64) | (negated >> (64u32 - extra_shift) as u64);
            extra_lo = negated << extra_shift as u64;
        }
        normalize_limbs_unit(
            res,
            a,
            i,
            res_at,
            res_stride,
            res_size,
            a_at,
            a_stride,
            a_size,
            a_base2k,
            res_base2k,
            active_size,
            precision_padding,
            drop,
            insert,
            extra_limb,
            extra_lo,
            extra_hi,
            true,
        );
    }
}

/// The device table `inverse[..period] ++ U[..period]` of `profile`.
fn shaping_table<RT: GpuRuntime, R: Ring>(module: &Module<NTT4x30Gpu<RT>>, profile: &ShapingProfile<R>) -> Binding {
    let table = handle(module)
        .plan_cache()
        .with_or_create::<ShapingTables<RT>, _, _>(
            || Ok(ShapingTables(Mutex::new(HashMap::new()))),
            |tables: &ShapingTables<RT>| {
                let mut tables = tables.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                tables
                    .entry((R::WIRE_TAG, profile.coefficients().to_vec()))
                    .or_insert_with(|| {
                        let mut words = profile.inverse()[..profile.period()].to_vec();
                        words.extend(profile.coefficients()[..profile.period()].iter().map(|&c| c as i64 as u64));
                        Arc::new(GpuBuf::from_host(bytemuck::cast_slice(&words)))
                    })
                    .clone()
            },
        )
        .expect("shaping table cache");
    table.view().binding().expect("shaping table storage")
}

/// The columns `0..cols` of an operand as `(first, step)` when they lie `step` words apart with one limb stride.
fn uniform_columns(columns: &[Column]) -> Option<(&Column, u32)> {
    let first = columns.first()?;
    let step = columns.get(1).map_or(Some(0), |second| second.base.checked_sub(first.base))?;
    columns
        .iter()
        .enumerate()
        .all(|(col, column)| {
            column.stride == first.stride
                && column.binding.id == first.binding.id
                && u32::try_from(col)
                    .ok()
                    .and_then(|col| col.checked_mul(step))
                    .and_then(|at| first.base.checked_add(at))
                    == Some(column.base)
        })
        .then_some((first, step))
}

unsafe impl<RT: GpuRuntime, R: Ring> poulpy_ckks::oep::CKKSShapedRoundingImpl<R> for NTT4x30Gpu<RT> {
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, R>,
        h: &mut VecZnxBackendMut<'_, Self, R>,
        low: &VecZnxBackendRef<'_, Self, R>,
        profile: &ShapingProfile<R>,
        lambda: usize,
    ) {
        assert!(low.n() == h.n() && low.n() == carry.n(), "shaping degrees differ");
        assert!(
            low.cols() == 1 && low.size() == 1 && h.cols() == 1 && h.size() == 1 && carry.cols() == 1 && carry.size() == 2,
            "invalid shaping buffers"
        );
        assert!(
            low.n().is_multiple_of(profile.period()) && lambda > 0 && lambda <= profile.max_pass_bits(),
            "invalid shaping depth or degree"
        );
        let _access = access::shared();
        let table = shaping_table(module, profile);
        let low = column_ref(low, 0).expect("shaping input storage");
        let h = column_mut(h, 0).expect("shaping preimage storage");
        let carry = column_mut(carry, 0).expect("shaping correction storage");
        let invariant = conjugate_invariant::<R>();
        let n = low.n;
        let terms = profile.period() as u32;
        launch!(
            RT, Label::ShapingPreimage, n * (profile.period() + 1) * 8, preimage_kernel, (n, RT::GROUP, RT::GROUP);
            [h.binding => u64, low.binding => u64, table => u64];
            [n as u32, h.base, low.base, table.base::<u64>(), terms, lambda as u32];
            [invariant]
        );
        launch!(
            RT, Label::ShapingCorrection, n * (profile.period() + 3) * 8, correction_kernel, (n, RT::GROUP, RT::GROUP);
            [carry.binding => u64, h.binding => u64, low.binding => u64, table => u64];
            [n as u32, carry.base, carry.stride, h.base, low.base, table.base::<u64>(), terms, lambda as u32];
            [invariant]
        );
    }

    fn ckks_shaped_round(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnxBackendRef<'_, Self, R>,
        a_base2k: usize,
        profile: &ShapingProfile<R>,
        lambda: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: VecZnxNormalize<Self, R> + VecZnxAdd<Self, R>,
    {
        let (n, cols, terms, group) = (a.n(), a.cols(), profile.period(), RT::GROUP as usize);
        let radix = 1..=KERNEL_RADIX;
        let shaped = !conjugate_invariant::<R>()
            && res.n() == n
            && res.cols() == cols
            && cols > 0
            && a.size() > 0
            && res.size() > 0
            && group.is_multiple_of(terms)
            && n.is_multiple_of(group)
            && radix.contains(&a_base2k)
            && radix.contains(&res_base2k)
            && radix.contains(&lambda)
            && lambda <= profile.max_pass_bits()
            && res_k <= res.size() * res_base2k
            && res_k + lambda <= a.size() * a_base2k;
        let sources: Vec<Column> = (0..cols)
            .map(|col| column_ref(a, col).expect("rounding input storage"))
            .collect();
        let targets: Vec<Column> = (0..cols)
            .map(|col| column_mut(res, col).expect("rounding output storage"))
            .collect();
        let (Some((source, a_col)), Some((target, res_col)), true) =
            (uniform_columns(&sources), uniform_columns(&targets), shaped)
        else {
            return poulpy_ckks::reference::round::shaped_round_reference(
                module, res, res_base2k, res_k, a, a_base2k, profile, lambda, scratch,
            );
        };
        let _access = access::shared();
        let table = shaping_table(module, profile);
        let source_bits = a.size() * a_base2k;
        let (_, _, low_drop, low_insert) = geometry(1, lambda, lambda, res_k as i64, source_bits);
        let (active_size, precision_padding, drop, insert) = geometry(res.size(), res_base2k, res_k, 0, source_bits);
        // `g * h * 2^-(res_k + lambda)` lands in limb `extra_limb`, shifted up by `extra_shift` bits.
        let position = res_k + lambda;
        let extra_limb = position.div_ceil(a_base2k) - 1;
        let extra_shift = a_base2k * (extra_limb + 1) - position;
        launch!(
            RT, Label::ShapingRound, cols * n * (2 * a.size() + res.size()) * 8 + 2 * terms * 8, round_kernel, (cols * n, RT::GROUP, RT::GROUP);
            [target.binding => u64, source.binding => u64, table => u64];
            [
                n as u32, cols as u32, target.base, res_col, target.stride, res.size() as u32, source.base, a_col, source.stride,
                a.size() as u32, a_base2k as u32, res_base2k as u32, table.base::<u64>(), terms as u32, lambda as u32, low_drop,
                low_insert, active_size, precision_padding, drop, insert, extra_limb as u32, extra_shift as u32
            ];
            [RT::GROUP]
        );
    }
}
