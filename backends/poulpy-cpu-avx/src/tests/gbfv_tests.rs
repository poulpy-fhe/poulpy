//! The GBFV backend suite on the AVX2/FMA backends, with parity against their portable bases and
//! encryption parity against the controlled-sampling oracle.

poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx);
poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx);
poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Avx);
poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30Avx);

#[cfg(feature = "enable-rayon")]
mod rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30AvxRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = crate::FFT64Avx, backend_test = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = crate::NTT4x30Avx, backend_test = crate::NTT4x30AvxRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30AvxRayon);
}

/// The calibration of the schedule presets of the parameter set of the NTT backends, which the
/// backend suite, shared with the FFT64 backends, cannot run.
#[test]
#[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
fn gbfv_bootstrapping_calibration_n14_ntt() {
    use poulpy_hal::layouts::Module;
    poulpy_gbfv::test_suite::test_gbfv_bootstrapping_calibration_n14_with(
        &Module::<crate::NTT4x30Avx>::new(1 << 14),
        &poulpy_gbfv::test_suite::GBFVN14Params::NTT,
    );
}
