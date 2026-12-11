//! The GBFV backend suite on the AVX-512 backends, with parity and encryption parity against
//! their attested links: the AVX backends for the serial types, `NTT4x30Avx512` for
//! `NTT3x42Ifma`, and its serial base for a Rayon variant. GBFV's results are exact integers, so
//! the IFMA backend shares the portable NTT backend's encoding kernels.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64avx512, backend = crate::FFT64Avx512);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64avx512, backend_ref = poulpy_cpu_avx::FFT64Avx, backend_test = crate::FFT64Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64avx512_encryption, backend_ref = poulpy_cpu_avx::FFT64Avx, backend_test = crate::FFT64Avx512);

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30avx512, backend = crate::NTT4x30Avx512, base2k_47);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30avx512, backend_ref = poulpy_cpu_avx::NTT4x30Avx, backend_test = crate::NTT4x30Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30avx512_encryption, backend_ref = poulpy_cpu_avx::NTT4x30Avx, backend_test = crate::NTT4x30Avx512);

#[cfg(feature = "enable-ifma")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt3x42ifma, backend = crate::NTT3x42Ifma, base2k_47);
#[cfg(feature = "enable-ifma")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt3x42ifma, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT3x42Ifma);
#[cfg(feature = "enable-ifma")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt3x42ifma_encryption, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT3x42Ifma);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64avx512rayon, backend = crate::FFT64Avx512Rayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64avx512rayon, backend_ref = crate::FFT64Avx512, backend_test = crate::FFT64Avx512Rayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64avx512rayon_encryption, backend_ref = crate::FFT64Avx512, backend_test = crate::FFT64Avx512Rayon);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30avx512rayon, backend = crate::NTT4x30Avx512Rayon, base2k_47);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30avx512rayon, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT4x30Avx512Rayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30avx512rayon_encryption, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT4x30Avx512Rayon);

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt3x42ifmarayon, backend = crate::NTT3x42IfmaRayon, base2k_47);
#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt3x42ifmarayon, backend_ref = crate::NTT3x42Ifma, backend_test = crate::NTT3x42IfmaRayon);
#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt3x42ifmarayon_encryption, backend_ref = crate::NTT3x42Ifma, backend_test = crate::NTT3x42IfmaRayon);
