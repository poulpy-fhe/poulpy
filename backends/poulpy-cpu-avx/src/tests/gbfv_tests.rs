//! The GBFV backend suite on the AVX2/FMA backends, with parity against their portable bases and
//! encryption parity against the controlled-sampling oracle.

poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx);
poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Avx);
poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30Avx);

#[cfg(feature = "enable-rayon")]
mod rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30AvxRayon, ntt);
    poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = crate::FFT64Avx, backend_test = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = crate::NTT4x30Avx, backend_test = crate::NTT4x30AvxRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64AvxRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30AvxRayon);
}
