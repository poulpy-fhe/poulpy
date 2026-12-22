use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use cubecl::prelude::*;
use poulpy_ckks::shaping::{ShapingProfile, conjugate_invariant};
use poulpy_hal::layouts::{Module, Ring, VecZnxBackendMut, VecZnxBackendRef, vec_znx_backend_ref_from_mut};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, column_ref},
    module::handle,
    runtime::{GpuBuf, GpuRuntime, Label, access, launch},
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
        // Signed shifts before subtraction are exact because the low bits agree.
        carry[(carry_base + i) as usize] = shift_signed(c, lambda) - shift_signed(gh, lambda);
        carry[(carry_base + carry_stride + i) as usize] = 0u64 - c;
    }
}

/// The first half of [`correction_kernel`]: the product `g*h` in limb zero of `carry` and `-low` in limb one.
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

/// The second half of [`correction_kernel`], from the product in limb zero of `carry`.
#[cube(launch_unchecked)]
fn difference_kernel(carry: &mut [u64], low: &[u64], n: u32, carry_base: u32, low_base: u32, lambda: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let at = (carry_base + i) as usize;
        carry[at] = shift_signed(low[(low_base + i) as usize], lambda) - shift_signed(carry[at], lambda);
    }
}

/// The correction of `low`, in two launches: the preimage, then the product and the difference. With an observer the
/// second is two launches, and `observe` reads the preimage and the product between them.
fn correction<RT: GpuRuntime, R: Ring, O>(
    module: &Module<NTT4x30Gpu<RT>>,
    carry: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    h: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    low: &VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>,
    profile: &ShapingProfile<R>,
    lambda: usize,
    observe: Option<O>,
) where
    O: FnOnce(VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>),
{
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
    let table = table.view().binding().expect("shaping table storage");
    let low = column_ref(low, 0).expect("shaping input storage");
    let h_column = column_mut(h, 0).expect("shaping preimage storage");
    let carry_column = column_mut(carry, 0).expect("shaping correction storage");
    let invariant = conjugate_invariant::<R>();
    let n = low.n;
    let terms = profile.period() as u32;
    launch!(
        RT, Label::ShapingPreimage, n * (profile.period() + 1) * 8, preimage_kernel, (n, RT::GROUP, RT::GROUP);
        [h_column.binding => u64, low.binding => u64, table => u64];
        [n as u32, h_column.base, low.base, table.base::<u64>(), terms, lambda as u32];
        [invariant]
    );
    let Some(observe) = observe else {
        launch!(
            RT, Label::ShapingCorrection, n * (profile.period() + 3) * 8, correction_kernel, (n, RT::GROUP, RT::GROUP);
            [carry_column.binding => u64, h_column.binding => u64, low.binding => u64, table => u64];
            [n as u32, carry_column.base, carry_column.stride, h_column.base, low.base, table.base::<u64>(), terms, lambda as u32];
            [invariant]
        );
        return;
    };
    launch!(
        RT, Label::ShapingCorrection, n * (profile.period() + 3) * 8, multiple_kernel, (n, RT::GROUP, RT::GROUP);
        [carry_column.binding => u64, h_column.binding => u64, low.binding => u64, table => u64];
        [n as u32, carry_column.base, carry_column.stride, h_column.base, low.base, table.base::<u64>(), terms];
        [invariant]
    );
    observe(
        vec_znx_backend_ref_from_mut::<NTT4x30Gpu<RT>, R>(h),
        vec_znx_backend_ref_from_mut::<NTT4x30Gpu<RT>, R>(carry).window_limbs(0, 1, 1),
    );
    launch!(
        RT, Label::ShapingCorrection, n * 3 * 8, difference_kernel, (n, RT::GROUP, RT::GROUP);
        [carry_column.binding => u64, low.binding => u64];
        [n as u32, carry_column.base, low.base, lambda as u32];
        []
    );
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
        type Unobserved<RT, R> = fn(VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>);
        correction::<RT, R, Unobserved<RT, R>>(module, carry, h, low, profile, lambda, None);
    }
}

unsafe impl<RT: GpuRuntime, R: Ring> poulpy_ckks::oep::CKKSShapedRoundingObserveImpl<R> for NTT4x30Gpu<RT> {
    fn ckks_shaped_round_observe(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, R>,
        h: &mut VecZnxBackendMut<'_, Self, R>,
        low: &VecZnxBackendRef<'_, Self, R>,
        profile: &ShapingProfile<R>,
        lambda: usize,
        observe: impl FnOnce(VecZnxBackendRef<'_, Self, R>, VecZnxBackendRef<'_, Self, R>),
    ) {
        correction(module, carry, h, low, profile, lambda, Some(observe));
    }
}
