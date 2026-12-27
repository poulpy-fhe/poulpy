use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use cubecl::prelude::*;
use poulpy_ckks::{
    oep::{CKKSShapedRoundingImpl, CKKSShapedRoundingObserveImpl},
    shaping::{ShapingProfile, conjugate_invariant},
};
use poulpy_hal::{
    api::ScratchArenaTakeVecZnx,
    layouts::{
        Backend, Module, Ring, ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxToBackendMut, vec_znx_backend_ref_from_mut,
    },
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, columns_mut, columns_ref},
    module::handle,
    runtime::{Binding, GpuBuf, GpuRuntime, Label, access, launch},
    znx::{Columns, center, check_normalize, normalize_columns, shift_right},
};

/// Tables `inverse[..period] ++ U[..period]` keyed by the ring's wire tag and the shaping
/// coefficients: `period` is `2R` on the standard ring and `R` on the conjugate-invariant ring,
/// so a unit without a conjugate-invariant shift has one table per ring. A table depends on the
/// layout, so unlike the transform tables of `Module::new` it is uploaded on the first rounding
/// that uses it: a `Replay` closure is called once before it is recorded.
type ShapingKey = (u8, Vec<i16>);
struct ShapingTables<RT: GpuRuntime>(Mutex<HashMap<ShapingKey, Arc<GpuBuf<RT>>>>);

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn product(
    a: &[u64],
    p: &[u64],
    i: u32,
    n: u32,
    a_base: u32,
    p_base: u32,
    terms: u32,
    #[comptime] invariant: bool,
) -> u64 {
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

/// `word >> lambda` of a signed word, for `0 < lambda < 64`.
#[cube]
fn shift_signed(word: u64, lambda: u32) -> u64 {
    (word >> lambda as u64) | ((0u64 - (word >> 63u64)) << (64u64 - lambda as u64))
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn preimage_kernel(
    h: &mut [u64],
    low: &[u64],
    table: &[u64],
    n: u32,
    cols: u32,
    h_base: u32,
    h_step: u32,
    low_base: u32,
    low_step: u32,
    table_base: u32,
    terms: u32,
    lambda: u32,
    #[comptime] invariant: bool,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < n * cols {
        let col = unit / n;
        let i = unit - col * n;
        let modulus = 1u64 << lambda as u64;
        let mask = modulus - 1u64;
        let mut value = product(low, table, i, n, low_base + col * low_step, table_base, terms, invariant) & mask;
        if value > mask >> 1u64 {
            value -= modulus;
        }
        h[(h_base + col * h_step + i) as usize] = value;
    }
}

/// Every limb of every column of `a - g*h * 2^(shift - a_base2k * (limb + 1))` on `size` limbs: the product is
/// subtracted from limb `limb` up as centered digits, and its part past the first limb, an integer, is dropped.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sum_kernel(
    sum: &mut [u64],
    a: &[u64],
    h: &[u64],
    table: &[u64],
    n: u32,
    cols: u32,
    size: u32,
    sum_base: u32,
    sum_step: u32,
    sum_stride: u32,
    a_base: u32,
    a_step: u32,
    a_stride: u32,
    h_base: u32,
    h_step: u32,
    table_base: u32,
    terms: u32,
    a_base2k: u32,
    limb: u32,
    shift: u32,
    #[comptime] invariant: bool,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < n * cols {
        let col = unit / n;
        let i = unit - col * n;
        let sum_at = sum_base + col * sum_step + i;
        let a_at = a_base + col * a_step + i;
        let ab = a_base2k as u64;
        let ab_up = 64u64 - ab;
        let mask = (1u64 << ab) - 1u64;
        let half = (1u64 << ab) >> 1u64;
        let gh = product(h, table, i, n, h_base + col * h_step, table_base + terms, terms, invariant);
        // `g*h << shift` as a 128-bit two's complement value.
        let up = shift as u64;
        let mut lo = gh << up;
        let mut hi = ((0u64 - (gh >> 63u64)) << up) | ((gh >> 1u64) >> (63u64 - up));
        let mut carry = 0u64;
        let mut left = size;
        while left != 0u32 {
            left -= 1u32;
            let mut word = a[(a_at + left * a_stride) as usize];
            if left <= limb {
                let (digit, next) = center::<u64>((lo & mask) + carry, ab as u32, half);
                word -= digit;
                carry = next;
                let shifted = shift_right::<u64>(lo, hi, ab as u32, ab_up as u32);
                lo = shifted.0;
                hi = shifted.1;
            }
            sum[(sum_at + left * sum_stride) as usize] = word;
        }
    }
}

/// The product `g*h` in limb zero of `carry` and `-low` in limb one.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn multiple_kernel(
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
    #[comptime] invariant: bool,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        carry[(carry_base + i) as usize] = product(h, table, i, n, h_base, table_base + terms, terms, invariant);
        carry[(carry_base + carry_stride + i) as usize] = 0u64 - low[(low_base + i) as usize];
    }
}

/// `(low - g*h) / 2^lambda` in limb zero of `carry`, from the product [`multiple_kernel`] leaves there.
#[cube(launch_unchecked)]
fn difference_kernel(carry: &mut [u64], low: &[u64], n: u32, carry_base: u32, low_base: u32, lambda: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let at = (carry_base + i) as usize;
        // Signed shifts before subtraction are exact because the low bits agree.
        carry[at] = shift_signed(low[(low_base + i) as usize], lambda) - shift_signed(carry[at], lambda);
    }
}

/// The device table `inverse[..period] ++ U[..period]` of `profile`.
pub(crate) fn shaping_table<RT: GpuRuntime, R: Ring>(module: &Module<NTT4x30Gpu<RT>>, profile: &ShapingProfile<R>) -> Binding {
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

/// The preimage `h = centered(U^-1 * low mod 2^lambda)` of every column of `low`.
pub(crate) fn preimage<RT: GpuRuntime, R: Ring>(
    h: &Columns,
    low: &Columns,
    table: &Binding,
    profile: &ShapingProfile<R>,
    lambda: usize,
) {
    let (n, cols, terms) = (low.first.n, low.count, profile.period());
    launch!(
        RT, Label::ShapingPreimage, cols * n * (terms + 1) * 8, preimage_kernel, (cols * n, RT::GROUP, RT::GROUP);
        [h.first.binding => u64, low.first.binding => u64, *table => u64];
        [n as u32, cols as u32, h.first.base, h.step, low.first.base, low.step, table.base::<u64>(), terms as u32, lambda as u32];
        [conjugate_invariant::<R>()]
    );
}

/// The checks of a shaping step at depth `lambda` over degree `n`.
pub(crate) fn check_shaping<R: Ring>(n: usize, profile: &ShapingProfile<R>, lambda: usize) {
    assert!(
        n.is_multiple_of(profile.period()) && lambda > 0 && lambda <= profile.max_pass_bits(),
        "invalid shaping depth or degree"
    );
}

unsafe impl<RT: GpuRuntime, R: Ring> CKKSShapedRoundingImpl<R> for NTT4x30Gpu<RT> {
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, R>,
        h: &mut VecZnxBackendMut<'_, Self, R>,
        low: &VecZnxBackendRef<'_, Self, R>,
        profile: &ShapingProfile<R>,
        lambda: usize,
    ) {
        Self::ckks_shaped_round_observe(module, carry, h, low, profile, lambda, |_, _| {});
    }

    /// The low bits, the preimages and the corrected sum of every column.
    fn ckks_shaped_round_tmp_bytes(_module: &Module<Self>, n: usize, cols: usize, size: usize) -> usize {
        2 * Self::scratch_aligned(Self::vec_znx_bytes_of(n, cols, 1))
            + Self::scratch_aligned(Self::vec_znx_bytes_of(n, cols, size))
    }

    /// Every column in four launches: the low bits `c`, the preimages `h`, the sums `a - g*h * 2^-(res_k + lambda)`,
    /// which are the ones the reference reaches through its two correction limbs, and their normalization.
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
    ) {
        let (n, cols, size) = (a.n(), a.cols(), a.size());
        // `g*h` weighs `2^-position`.
        let position = res_k + lambda;
        assert!(res.n() == n && res.cols() == cols, "shaped rounding between different shapes");
        assert!(position <= size * a_base2k, "shaping depth below the source");
        check_shaping(n, profile, lambda);
        check_normalize(n, res.size(), res_base2k, res_k, n, a_base2k, false);
        let (mut low, scratch) = scratch.borrow().take_vec_znx_scratch::<R>(n, cols, 1);
        let (mut h, scratch) = scratch.take_vec_znx_scratch::<R>(n, cols, 1);
        let (mut sum, _) = scratch.take_vec_znx_scratch::<R>(n, cols, size);
        let Some(res) = columns_mut(res) else { return };
        let _access = access::shared();
        let table = shaping_table(module, profile);
        let a = columns_ref(a).expect("rounding input storage");
        let low = columns_mut(&low.to_backend_mut()).expect("shaping input storage");
        let h = columns_mut(&h.to_backend_mut()).expect("shaping preimage storage");
        let sum = columns_mut(&sum.to_backend_mut()).expect("shaping sum storage");

        normalize_columns::<RT>(&low, lambda, lambda, res_k as i64, &a, a_base2k);
        preimage::<RT, R>(&h, &low, &table, profile, lambda);
        let terms = profile.period();
        let limb = position.div_ceil(a_base2k) - 1;
        let shift = a_base2k * (limb + 1) - position;
        launch!(
            RT, Label::ShapingSum, cols * n * (terms + 2 * size) * 8, sum_kernel, (cols * n, RT::GROUP, RT::GROUP);
            [sum.first.binding => u64, a.first.binding => u64, h.first.binding => u64, table => u64];
            [
                n as u32, cols as u32, size as u32, sum.first.base, sum.step, sum.first.stride, a.first.base, a.step,
                a.first.stride, h.first.base, h.step, table.base::<u64>(), terms as u32, a_base2k as u32, limb as u32,
                shift as u32
            ];
            [conjugate_invariant::<R>()]
        );
        normalize_columns::<RT>(&res, res_base2k, res_k, 0, &sum, a_base2k);
    }
}

unsafe impl<RT: GpuRuntime, R: Ring> CKKSShapedRoundingObserveImpl<R> for NTT4x30Gpu<RT> {
    /// The correction in three launches, the observer reading the preimage and the product before the last.
    fn ckks_shaped_round_observe(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, R>,
        h: &mut VecZnxBackendMut<'_, Self, R>,
        low: &VecZnxBackendRef<'_, Self, R>,
        profile: &ShapingProfile<R>,
        lambda: usize,
        observe: impl FnOnce(VecZnxBackendRef<'_, Self, R>, VecZnxBackendRef<'_, Self, R>),
    ) {
        let n = low.n();
        assert!(n == h.n() && n == carry.n(), "shaping degrees differ");
        assert!(
            low.cols() == 1 && low.size() == 1 && h.cols() == 1 && h.size() == 1 && carry.cols() == 1 && carry.size() == 2,
            "invalid shaping buffers"
        );
        check_shaping(n, profile, lambda);
        let _access = access::shared();
        let table = shaping_table(module, profile);
        let low = columns_ref(low).expect("shaping input storage");
        let h_columns = columns_mut(h).expect("shaping preimage storage");
        let carry_column = column_mut(carry, 0).expect("shaping correction storage");
        preimage::<RT, R>(&h_columns, &low, &table, profile, lambda);
        let (low, h_column, terms) = (low.first, h_columns.first, profile.period());
        launch!(
            RT, Label::ShapingCorrection, n * (terms + 3) * 8, multiple_kernel, (n, RT::GROUP, RT::GROUP);
            [carry_column.binding => u64, h_column.binding => u64, low.binding => u64, table => u64];
            [n as u32, carry_column.base, carry_column.stride, h_column.base, low.base, table.base::<u64>(), terms as u32];
            [conjugate_invariant::<R>()]
        );
        observe(
            vec_znx_backend_ref_from_mut::<Self, R>(h),
            vec_znx_backend_ref_from_mut::<Self, R>(carry).window_limbs(0, 1, 1),
        );
        launch!(
            RT, Label::ShapingCorrection, n * 3 * 8, difference_kernel, (n, RT::GROUP, RT::GROUP);
            [carry_column.binding => u64, low.binding => u64];
            [n as u32, carry_column.base, low.base, lambda as u32];
            []
        );
    }
}
