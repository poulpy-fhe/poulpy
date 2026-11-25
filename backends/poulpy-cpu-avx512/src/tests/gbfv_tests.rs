//! The GBFV backend suite on the AVX-512 backends, with parity and encryption parity against
//! their attested links: the AVX backends for the serial types, `NTT4x30Avx512` for
//! `NTT3x42Ifma`, and its serial base for a Rayon variant. GBFV's results are exact integers, so
//! the IFMA backend shares the portable NTT backend's encoding and grid kernels.

poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx512);
poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx512, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = poulpy_cpu_avx::FFT64Avx, backend_test = crate::FFT64Avx512);
poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = poulpy_cpu_avx::NTT4x30Avx, backend_test = crate::NTT4x30Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = poulpy_cpu_avx::FFT64Avx, backend_test = crate::FFT64Avx512);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = poulpy_cpu_avx::NTT4x30Avx, backend_test = crate::NTT4x30Avx512);

#[cfg(feature = "enable-ifma")]
mod ifma {
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt3x42, backend = crate::NTT3x42Ifma, ntt);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt3x42_parity, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT3x42Ifma);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt3x42_encryption_parity, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT3x42Ifma);
}

#[cfg(feature = "enable-rayon")]
mod rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod fft64, backend = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt4x30, backend = crate::NTT4x30Avx512Rayon, ntt);
    poulpy_gbfv::gbfv_parity_test_suite!(mod fft64_parity, backend_ref = crate::FFT64Avx512, backend_test = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt4x30_parity, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT4x30Avx512Rayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod fft64_encryption_parity, backend_ref = crate::FFT64Avx512, backend_test = crate::FFT64Avx512Rayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt4x30_encryption_parity, backend_ref = crate::NTT4x30Avx512, backend_test = crate::NTT4x30Avx512Rayon);
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
mod ifma_rayon {
    poulpy_gbfv::gbfv_backend_test_suite!(mod ntt3x42, backend = crate::NTT3x42IfmaRayon, ntt);
    poulpy_gbfv::gbfv_parity_test_suite!(mod ntt3x42_parity, backend_ref = crate::NTT3x42Ifma, backend_test = crate::NTT3x42IfmaRayon);
    poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod ntt3x42_encryption_parity, backend_ref = crate::NTT3x42Ifma, backend_test = crate::NTT3x42IfmaRayon);
}
