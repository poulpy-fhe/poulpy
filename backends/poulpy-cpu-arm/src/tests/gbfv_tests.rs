//! The GBFV backend suite on the NEON backends, with parity against their portable bases and
//! encryption parity against the portable controlled-sampling backend, a Rayon variant's against
//! its serial base.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64neon, backend = crate::FFT64Neon);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64neon, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Neon);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64neon_encryption, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::FFT64Neon);

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30neon, backend = crate::NTT4x30Neon, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30neon, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Neon);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30neon_encryption, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::NTT4x30Neon);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64neonrayon, backend = crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64neonrayon, backend_ref = crate::FFT64Neon, backend_test = crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64neonrayon_encryption, backend_ref = crate::FFT64Neon, backend_test = crate::FFT64NeonRayon);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30neonrayon, backend = crate::NTT4x30NeonRayon, ntt);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30neonrayon, backend_ref = crate::NTT4x30Neon, backend_test = crate::NTT4x30NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30neonrayon_encryption, backend_ref = crate::NTT4x30Neon, backend_test = crate::NTT4x30NeonRayon);
