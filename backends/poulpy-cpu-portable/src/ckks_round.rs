//! CPU coefficient correction for shaped CKKS rounding.

use poulpy_ckks::shaping::ShapingProfile;
use poulpy_hal::layouts::{Backend, HostDataMut, HostDataRef, Ring, VecZnxBackendMut, VecZnxBackendRef, ZnxView, ZnxViewMut};

/// Writes the two correction limbs and the centered shaping preimage.
pub fn shaped_round_correction<BE, Rg>(
    carry: &mut VecZnxBackendMut<'_, BE, Rg>,
    h: &mut VecZnxBackendMut<'_, BE, Rg>,
    low: &VecZnxBackendRef<'_, BE, Rg>,
    profile: &ShapingProfile<Rg>,
    lambda: usize,
) where
    BE: Backend<ZnxWord = i64>,
    Rg: Ring,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    observed::<BE, Rg>(carry, h, low, profile, lambda, |_, _| {});
}

/// Runs the correction with its two intermediate columns available to the observer.
pub fn observed<BE, Rg>(
    carry: &mut VecZnxBackendMut<'_, BE, Rg>,
    h: &mut VecZnxBackendMut<'_, BE, Rg>,
    low: &VecZnxBackendRef<'_, BE, Rg>,
    profile: &ShapingProfile<Rg>,
    lambda: usize,
    observe: impl FnOnce(VecZnxBackendRef<'_, BE, Rg>, VecZnxBackendRef<'_, BE, Rg>),
) where
    BE: Backend<ZnxWord = i64>,
    Rg: Ring,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    assert!(
        low.n() == h.n() && low.n() == carry.n(),
        "ckks_shaped_round_correction: degrees differ"
    );
    assert!(
        low.cols() == 1 && low.size() == 1 && h.cols() == 1 && h.size() == 1 && carry.cols() == 1 && carry.size() == 2,
        "ckks_shaped_round_correction: invalid buffers"
    );
    assert!(
        low.n().is_multiple_of(profile.period()) && lambda > 0 && lambda <= profile.max_pass_bits(),
        "ckks_shaped_round_correction: invalid shaping depth or degree"
    );
    let c = low.at(0, 0);
    for (neg, &cj) in carry.at_mut(0, 1).iter_mut().zip(c) {
        *neg = cj.checked_neg().expect("shaping input cannot be negated");
    }
    profile.shaped_multiple_host(lambda, c, h.at_mut(0, 0), carry.at_mut(0, 0));
    observe(
        poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(h),
        poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(carry).window_limbs(0, 1, 1),
    );
    for (kappa, &cj) in carry.at_mut(0, 0).iter_mut().zip(c) {
        // The low λ bits agree, so divide first to avoid a 65-bit difference.
        *kappa = (cj >> lambda) - (*kappa >> lambda);
    }
}

/// Selects the CPU shaping correction for a host-visible backend, on both rings
/// from `($be)` and on one from `($be, $ring)`.
#[macro_export]
macro_rules! impl_cpu_ckks_shaped_rounding {
    ($be:ty) => {
        $crate::impl_cpu_ckks_shaped_rounding!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_cpu_ckks_shaped_rounding!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_ckks::oep::CKKSShapedRoundingImpl<$ring> for $be {
            fn ckks_shaped_round_correction(
                _module: &::poulpy_hal::layouts::Module<Self>,
                carry: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
                h: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
                low: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
                profile: &::poulpy_ckks::shaping::ShapingProfile<$ring>,
                lambda: usize,
            ) {
                $crate::ckks_round::shaped_round_correction::<Self, $ring>(carry, h, low, profile, lambda);
            }
        }
        unsafe impl ::poulpy_ckks::oep::CKKSShapedRoundingObserveImpl<$ring> for $be {
            fn ckks_shaped_round_observe(
                _module: &::poulpy_hal::layouts::Module<Self>,
                carry: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
                h: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
                low: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
                profile: &::poulpy_ckks::shaping::ShapingProfile<$ring>,
                lambda: usize,
                observe: impl FnOnce(
                    ::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
                    ::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
                ),
            ) {
                $crate::ckks_round::observed::<Self, $ring>(carry, h, low, profile, lambda, observe);
            }
        }
    };
}

#[test]
fn ntt4x30_shaping_observer() {
    use poulpy_ckks::test_suite::round::test_shaping_observer;
    use poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
    let m = Module::<crate::NTT4x30Portable>::new(64);
    test_shaping_observer::<_, Standard>(&m);
    test_shaping_observer::<_, ConjugateInvariant>(&m);
}
