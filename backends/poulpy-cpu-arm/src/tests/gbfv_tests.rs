//! The GBFV backend suite on the NEON backends, with parity against their portable bases and
//! encryption parity against the portable controlled-sampling backend, a Rayon variant's against
//! its serial base.

poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Neon);
poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Neon, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Neon);
poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Neon);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::FFT64Neon);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::NTT4x30Neon);

#[cfg(feature = "enable-rayon")]
mod rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64NeonRayon);
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30NeonRayon, ntt);
    poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = crate::FFT64Neon, backend_test = crate::FFT64NeonRayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = crate::NTT4x30Neon, backend_test = crate::NTT4x30NeonRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = crate::FFT64Neon, backend_test = crate::FFT64NeonRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = crate::NTT4x30Neon, backend_test = crate::NTT4x30NeonRayon);
}
