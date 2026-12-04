//! Optional FFT64 comparison adapter, on both rings, for controlled encryption parity.
//!
//! The generic parity suite and sample provider live in `poulpy-core`. The
//! adapter serves a tested backend whose draws are not those the sampling laws
//! fix; callers may select it, another adapter, or, for a backend that follows
//! the laws, a backend that follows them too.
use super::ControlledSamplingFFT64Portable;
use poulpy_core::test_suite::parity::controlled_sampling::{add_noise_samples, scalar_samples};
use poulpy_hal::{
    layouts::*,
    oep::HalSamplingImpl,
    prng::PRNG,
    sampling::{Distribution, Noise},
    source::PrivateSeed,
};

// Safety: these test comparison backends copy distribution-correct draws from
// the backend under test and mutate only the selected coefficient/limb column.
macro_rules! impl_controlled_sampling {
    ($($be:ty),+) => {$(
        unsafe impl<P: PRNG, Rg: Ring> HalSamplingImpl<P, Rg> for $be {
            fn scalar_znx_fill_distribution(
                _: &Module<Self>,
                res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
                col: usize,
                dist: Distribution,
                seed: &PrivateSeed,
            ) {
                let samples = scalar_samples(res.n(), dist, seed);
                res.at_mut(col, 0).copy_from_slice(&samples);
            }
            fn vec_znx_add_noise(
                _: &Module<Self>,
                base2k: usize,
                k: usize,
                res: &mut VecZnxBackendMut<'_, Self, Rg>,
                col: usize,
                noise: Noise,
                seed: &PrivateSeed,
            ) {
                add_noise_samples(res, base2k, k, col, noise, seed, false, |dst, digit| *dst = dst.wrapping_add(digit));
            }
            fn vec_znx_big_add_noise(
                _: &Module<Self>,
                base2k: usize,
                k: usize,
                res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
                col: usize,
                noise: Noise,
                seed: &PrivateSeed,
            ) {
                add_noise_samples(res, base2k, k, col, noise, seed, true, |dst, digit| *dst = dst.wrapping_add(digit));
            }
        }
    )+};
}

impl_controlled_sampling!(ControlledSamplingFFT64Portable);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FFT64Portable, hal_impl::delegating_backend::DifferentSamplingFFT64Portable};
    use poulpy_core::test_suite::parity::controlled_sampling::with_backend_samples;

    fn changed_seed(seed: &PrivateSeed) -> PrivateSeed {
        let mut bytes = *seed.as_bytes();
        bytes[0] ^= 0x5A;
        PrivateSeed::from(bytes)
    }
    // Safety: forwarding to the same correct samplers with a bijection on seeds
    // preserves their distribution, buffer bounds, and per-backend determinism.
    unsafe impl<P: PRNG, Rg: Ring> HalSamplingImpl<P, Rg> for DifferentSamplingFFT64Portable
    where
        FFT64Portable: HalSamplingImpl<P, Rg>,
    {
        fn scalar_znx_fill_distribution(
            module: &Module<Self>,
            res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
            col: usize,
            dist: Distribution,
            seed: &PrivateSeed,
        ) {
            <FFT64Portable as HalSamplingImpl<P, Rg>>::scalar_znx_fill_distribution(
                module.reinterpret(),
                res,
                col,
                dist,
                &changed_seed(seed),
            );
        }
        fn vec_znx_add_noise(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut VecZnxBackendMut<'_, Self, Rg>,
            col: usize,
            noise: Noise,
            seed: &PrivateSeed,
        ) {
            <FFT64Portable as HalSamplingImpl<P, Rg>>::vec_znx_add_noise(
                module.reinterpret(),
                base2k,
                k,
                res,
                col,
                noise,
                &changed_seed(seed),
            );
        }
        fn vec_znx_big_add_noise(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
            col: usize,
            noise: Noise,
            seed: &PrivateSeed,
        ) {
            <FFT64Portable as HalSamplingImpl<P, Rg>>::vec_znx_big_add_noise(
                module.reinterpret(),
                base2k,
                k,
                &mut res.reborrow_backend_mut().into_backend::<FFT64Portable>(),
                col,
                noise,
                &changed_seed(seed),
            );
        }
    }
    #[test]
    fn encryption_parity_accepts_different_backend_random_streams() {
        let original = with_backend_samples(Module::<FFT64Portable>::new(64), |_| {
            scalar_samples(64, Distribution::TernaryProb(0.5), &PrivateSeed::from([7; 32]))
        });
        let different = with_backend_samples(Module::<DifferentSamplingFFT64Portable>::new(64), |_| {
            scalar_samples(64, Distribution::TernaryProb(0.5), &PrivateSeed::from([7; 32]))
        });
        assert_ne!(original, different);
        with_backend_samples(Module::<DifferentSamplingFFT64Portable>::new(64), |tested| {
            let reference = Module::<ControlledSamplingFFT64Portable>::new(64);
            let params = poulpy_hal::test_suite::TestParams {
                size: 64,
                n: 64,
                base2k: 12,
            };
            let shapes = poulpy_core::test_suite::parity::ParityShapes {
                ranks: vec![1],
                dsizes: None,
                unaligned_digits: true,
            };
            poulpy_core::test_suite::parity::test_glwe_encryption_parity::<_, _, Standard>(&params, &shapes, &reference, tested);
            poulpy_core::test_suite::parity::test_lwe_encryption_parity::<_, _, Standard>(&params, &shapes, &reference, tested);
            poulpy_core::test_suite::parity::test_lwe_matrix_decrypt_parity(&params, &shapes, &reference, tested);
        });
    }
}
