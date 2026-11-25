//! The GBFV backend suite on the AVX-512 backends, with parity against their bases and
//! encryption parity against the controlled-sampling oracle. GBFV's results are exact integers,
//! so the IFMA backend shares the portable NTT backend's encoding and grid kernels and the
//! oracle's encryption parity.

poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx512);
poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx512);
poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Avx512);
poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30Avx512);

#[cfg(feature = "enable-ifma")]
mod ifma {
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt3x42, backend = crate::NTT3x42Ifma);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt3x42_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT3x42Ifma);

    /// The calibration of the schedule presets of the parameter set of the NTT backends, which the
    /// backend suite, shared with the FFT64 backends, cannot run.
    #[test]
    #[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
    fn gbfv_bootstrapping_calibration_n14_ntt() {
        use poulpy_hal::layouts::Module;
        poulpy_gbfv::test_suite::test_gbfv_bootstrapping_calibration_n14_with(
            &Module::<crate::NTT3x42Ifma>::new(1 << 14),
            &poulpy_gbfv::test_suite::GBFVN14Params::NTT,
        );
    }
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt3x42_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT3x42Ifma);
}

#[cfg(feature = "enable-rayon")]
mod rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx512Rayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = crate::FFT64Avx512, backend_test = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT4x30Avx512Rayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30Avx512Rayon);
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
mod ifma_rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt3x42, backend = crate::NTT3x42IfmaRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt3x42_parity, backend_ref = crate::NTT3x42Ifma, backend_test = crate::NTT3x42IfmaRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt3x42_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT3x42IfmaRayon);
}
