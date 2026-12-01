use poulpy_hal::{
    layouts::{ConjugateInvariant, Module, Ring, Standard, VecZnxBackendMut, VecZnxBackendRef},
    oep::{
        HalCnvImpl, HalModuleImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVecZnxMonomialImpl,
        HalVmpImpl,
    },
};

use crate::{
    FFT64Portable,
    hal_defaults::{
        BigWordHadamardProduct, FFT64ConvolutionDefault, FFT64ModuleDefault, FFT64SvpDefault, FFT64VecZnxBigDefault,
        FFT64VecZnxDftDefault, FFT64VmpDefault, HalVecZnxDefault,
    },
    kernels::{
        fft64::{
            convolution::I64Ops,
            reim::{ReimArith, ReimFFTExecute, ReimFFTTable, ReimIFFTTable},
            reim4::{Reim4BlkMatVec, Reim4Convolution},
        },
        znx::{
            ZnxAdd, ZnxAddAssign, ZnxAutomorphism, ZnxAutomorphismRotate, ZnxCopy, ZnxMulAddPowerOfTwo, ZnxMulPowerOfTwo,
            ZnxMulPowerOfTwoAssign, ZnxNegate, ZnxNegateAssign, ZnxRotate, ZnxSub, ZnxSubAssign, ZnxSubNegateAssign,
            ZnxSwitchRing, ZnxZero,
        },
    },
};

// The two fixtures reuse the same independently implemented HAL surface. Core
// tests specialize the first marker; randomized parity injects samples into the
// second without modifying a production backend or sharing prepared storage.
macro_rules! impl_fft64_delegating_backend {
    ($be:ident, $from:ty) => {
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
        pub struct $be;

        impl poulpy_hal::execution::ScratchWorkers for $be {}

        poulpy_hal::impl_backend_from!($be, $from);

        impl poulpy_hal::layouts::MaxBase2k for $be {
            fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
                <$from as poulpy_hal::layouts::MaxBase2k>::max_base2k::<Rg>(n, products, failure_bits, squaring)
            }

            fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
                <$from as poulpy_hal::layouts::MaxBase2k>::max_base2k_squares::<Rg>(n, products, squares, failure_bits)
            }
        }

        impl ZnxAdd for $be {
            #[inline(always)]
            fn znx_add(res: &mut [i64], a: &[i64], b: &[i64]) {
                <$from as ZnxAdd>::znx_add(res, a, b)
            }
        }
        impl ZnxAddAssign for $be {
            #[inline(always)]
            fn znx_add_assign(res: &mut [i64], a: &[i64]) {
                <$from as ZnxAddAssign>::znx_add_assign(res, a)
            }
        }
        impl ZnxSub for $be {
            #[inline(always)]
            fn znx_sub(res: &mut [i64], a: &[i64], b: &[i64]) {
                <$from as ZnxSub>::znx_sub(res, a, b)
            }
        }
        impl ZnxSubAssign for $be {
            #[inline(always)]
            fn znx_sub_assign(res: &mut [i64], a: &[i64]) {
                <$from as ZnxSubAssign>::znx_sub_assign(res, a)
            }
        }
        impl ZnxSubNegateAssign for $be {
            #[inline(always)]
            fn znx_sub_negate_assign(res: &mut [i64], a: &[i64]) {
                <$from as ZnxSubNegateAssign>::znx_sub_negate_assign(res, a)
            }
        }
        impl ZnxMulAddPowerOfTwo for $be {
            #[inline(always)]
            fn znx_muladd_power_of_two(k: i64, res: &mut [i64], a: &[i64]) {
                <$from as ZnxMulAddPowerOfTwo>::znx_muladd_power_of_two(k, res, a)
            }
        }
        impl ZnxMulPowerOfTwo for $be {
            #[inline(always)]
            fn znx_mul_power_of_two(k: i64, res: &mut [i64], a: &[i64]) {
                <$from as ZnxMulPowerOfTwo>::znx_mul_power_of_two(k, res, a)
            }
        }
        impl ZnxMulPowerOfTwoAssign for $be {
            #[inline(always)]
            fn znx_mul_power_of_two_assign(k: i64, res: &mut [i64]) {
                <$from as ZnxMulPowerOfTwoAssign>::znx_mul_power_of_two_assign(k, res)
            }
        }
        impl<Rg: Ring> ZnxAutomorphism<Rg> for $be
        where
            $from: ZnxAutomorphism<Rg>,
        {
            #[inline(always)]
            fn znx_automorphism(p: i64, res: &mut [i64], a: &[i64]) {
                <$from as ZnxAutomorphism<Rg>>::znx_automorphism(p, res, a)
            }

            #[inline(always)]
            fn znx_automorphism_i128(p: i64, res: &mut [i128], a: &[i128]) {
                <$from as ZnxAutomorphism<Rg>>::znx_automorphism_i128(p, res, a)
            }
        }
        impl ZnxCopy for $be {
            #[inline(always)]
            fn znx_copy(res: &mut [i64], a: &[i64]) {
                <$from as ZnxCopy>::znx_copy(res, a)
            }
        }
        impl ZnxNegate for $be {
            #[inline(always)]
            fn znx_negate(res: &mut [i64], src: &[i64]) {
                <$from as ZnxNegate>::znx_negate(res, src)
            }
        }
        impl ZnxNegateAssign for $be {
            #[inline(always)]
            fn znx_negate_assign(res: &mut [i64]) {
                <$from as ZnxNegateAssign>::znx_negate_assign(res)
            }
        }
        impl ZnxRotate for $be {
            #[inline(always)]
            fn znx_rotate(p: i64, res: &mut [i64], src: &[i64]) {
                <$from as ZnxRotate>::znx_rotate(p, res, src)
            }
        }
        impl ZnxZero for $be {
            #[inline(always)]
            fn znx_zero(res: &mut [i64]) {
                <$from as ZnxZero>::znx_zero(res)
            }
        }
        impl ZnxSwitchRing for $be {
            #[inline(always)]
            fn znx_switch_ring(res: &mut [i64], a: &[i64]) {
                <$from as ZnxSwitchRing>::znx_switch_ring(res, a)
            }
        }

        impl crate::kernels::znx_normalize::ZnxNormalize for $be {}

        impl ReimFFTExecute<ReimFFTTable<f64>, f64> for $be {
            #[inline(always)]
            fn reim_dft_execute(table: &ReimFFTTable<f64>, data: &mut [f64]) {
                <$from as ReimFFTExecute<ReimFFTTable<f64>, f64>>::reim_dft_execute(table, data)
            }
        }

        impl ReimFFTExecute<ReimIFFTTable<f64>, f64> for $be {
            #[inline(always)]
            fn reim_dft_execute(table: &ReimIFFTTable<f64>, data: &mut [f64]) {
                <$from as ReimFFTExecute<ReimIFFTTable<f64>, f64>>::reim_dft_execute(table, data)
            }
        }

        impl ReimArith for $be {}
        impl Reim4BlkMatVec for $be {}
        impl Reim4Convolution for $be {}
        impl I64Ops for $be {}
        impl BigWordHadamardProduct for $be {
            #[inline(always)]
            fn big_word_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
                Self::i64_hadamard_product(res, a, b)
            }
        }

        impl crate::kernels::fft64::ring_arith::Fft64RingArith<Standard> for $be {
            crate::fft64_ring_arith_standard!();
        }

        impl crate::kernels::fft64::ring_arith::Fft64RingArith<ConjugateInvariant> for $be {
            crate::fft64_ring_arith_ci!();
        }

        unsafe impl<Rg: Ring> poulpy_hal::oep::HalScalarZnxImpl<Rg> for $be where Self: HalVecZnxImpl<Rg> {}
        unsafe impl<Rg: Ring> poulpy_hal::oep::HalMatZnxImpl<Rg> for $be where Self: HalVecZnxImpl<Rg> {}

        unsafe impl<Rg: Ring> HalVecZnxImpl<Rg> for $be
        where
            Self: crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_vec_znx!(Rg);
        }

        unsafe impl HalModuleImpl for $be {
            crate::hal_impl_module!(FFT64ModuleDefault);
        }

        unsafe impl<Rg: Ring> HalVmpImpl<Rg> for $be
        where
            Self: crate::kernels::fft64::ring_arith::Fft64RingArith<Rg> + crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_vmp!(FFT64VmpDefault, Rg);
        }

        unsafe impl<Rg: Ring> HalCnvImpl<Rg> for $be
        where
            Self: crate::kernels::fft64::ring_arith::Fft64RingArith<Rg> + crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_cnv!(FFT64ConvolutionDefault, Rg);
        }

        unsafe impl<Rg: Ring> HalVecZnxBigImpl<Rg> for $be
        where
            Self: crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_vec_znx_big!(FFT64VecZnxBigDefault, Rg);
        }

        unsafe impl<Rg: Ring> HalSvpImpl<Rg> for $be
        where
            Self: crate::kernels::fft64::ring_arith::Fft64RingArith<Rg> + crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_svp!(FFT64SvpDefault, Rg);
        }

        unsafe impl<Rg: Ring> HalVecZnxDftImpl<Rg> for $be
        where
            Self: crate::kernels::fft64::ring_arith::Fft64RingArith<Rg> + crate::kernels::znx::ZnxAutomorphism<Rg>,
        {
            crate::hal_impl_vec_znx_dft!(FFT64VecZnxDftDefault, Rg);
        }
    };
}

// The standard ring's rotation kernel, composed at each backend's invocation site.
macro_rules! impl_fft64_delegating_rotate {
    ($be:ident) => {
        impl ZnxAutomorphismRotate for $be {
            #[inline(always)]
            fn znx_automorphism_rotate(p: i64, k: i64, res: &mut [i64], a: &[i64]) {
                <FFT64Portable as ZnxAutomorphismRotate>::znx_automorphism_rotate(p, k, res, a)
            }
        }
    };
}

#[cfg(test)]
impl_fft64_delegating_backend!(DelegatingFFT64Portable, FFT64Portable);
#[cfg(test)]
impl_fft64_delegating_rotate!(DelegatingFFT64Portable);
#[cfg(test)]
unsafe impl HalVecZnxMonomialImpl for DelegatingFFT64Portable {
    crate::hal_impl_vec_znx_monomial!();
}
impl_fft64_delegating_backend!(ControlledSamplingFFT64Portable, FFT64Portable);
impl_fft64_delegating_rotate!(ControlledSamplingFFT64Portable);
unsafe impl HalVecZnxMonomialImpl for ControlledSamplingFFT64Portable {
    crate::hal_impl_vec_znx_monomial!();
}
unsafe impl poulpy_hal::oep::HalVecZnxCIImpl for ControlledSamplingFFT64Portable {
    crate::hal_impl_vec_znx_ci!();
}
unsafe impl poulpy_hal::oep::HalScalarZnxCIImpl for ControlledSamplingFFT64Portable {}

#[test]
fn test_znx_normalize_delegating_fft64_portable() {
    crate::test_suite::znx_normalize::test_znx_normalize::<DelegatingFFT64Portable>();
}

poulpy_core::impl_core_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_conversion_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_lwe_keyswitch_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_lwe_key_encryption_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_lwe_key_preparation_derived_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_lwe_key_decompression_derived_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_glwe_pack_derived_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_glwe_rotate_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_ggsw_rotate_derived_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(ControlledSamplingFFT64Portable);
poulpy_core::impl_glwe_ci_conversion_reference_full!(ControlledSamplingFFT64Portable);

#[cfg(test)]
impl_fft64_delegating_backend!(BatchedGiantStepsFFT64Portable, FFT64Portable);

#[cfg(test)]
impl_fft64_delegating_backend!(ProductStepsFFT64Portable, FFT64Portable);

#[cfg(test)]
impl_fft64_delegating_backend!(DifferentSamplingFFT64Portable, FFT64Portable);
#[cfg(test)]
impl_fft64_delegating_rotate!(DifferentSamplingFFT64Portable);
#[cfg(test)]
unsafe impl HalVecZnxMonomialImpl for DifferentSamplingFFT64Portable {
    crate::hal_impl_vec_znx_monomial!();
}
#[cfg(test)]
poulpy_core::impl_core_reference_full!(DifferentSamplingFFT64Portable, ConjugateInvariant);
// With CKKS, `tests::ckks_overrides::counted_trace` registers this ring around its counting trace.
#[cfg(all(test, not(feature = "enable-ckks")))]
poulpy_core::impl_core_reference_full!(DifferentSamplingFFT64Portable, Standard);
#[cfg(test)]
poulpy_core::impl_conversion_reference_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_lwe_keyswitch_reference_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_lwe_key_encryption_reference_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_lwe_key_preparation_derived_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_lwe_key_decompression_derived_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_glwe_pack_derived_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_glwe_rotate_reference_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_ggsw_rotate_derived_full!(DifferentSamplingFFT64Portable);
#[cfg(test)]
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(DifferentSamplingFFT64Portable);

#[cfg(all(test, feature = "enable-gbfv"))]
impl_fft64_delegating_backend!(GBFVHookProbeFFT64, FFT64Portable);
#[cfg(all(test, feature = "enable-gbfv"))]
impl_fft64_delegating_rotate!(GBFVHookProbeFFT64);
#[cfg(all(test, feature = "enable-gbfv"))]
unsafe impl HalVecZnxMonomialImpl for GBFVHookProbeFFT64 {
    crate::hal_impl_vec_znx_monomial!();
}
#[cfg(all(test, feature = "enable-gbfv"))]
unsafe impl poulpy_hal::oep::HalVecZnxCIImpl for GBFVHookProbeFFT64 {
    crate::hal_impl_vec_znx_ci!();
}
#[cfg(all(test, feature = "enable-gbfv"))]
unsafe impl poulpy_hal::oep::HalScalarZnxCIImpl for GBFVHookProbeFFT64 {}

#[cfg(all(test, feature = "enable-bin-fhe"))]
impl_fft64_delegating_backend!(BinFheOverrideFFT64, FFT64Portable);
#[cfg(all(test, feature = "enable-bin-fhe"))]
impl_fft64_delegating_rotate!(BinFheOverrideFFT64);
#[cfg(all(test, feature = "enable-bin-fhe"))]
unsafe impl HalVecZnxMonomialImpl for BinFheOverrideFFT64 {
    crate::hal_impl_vec_znx_monomial!();
}
