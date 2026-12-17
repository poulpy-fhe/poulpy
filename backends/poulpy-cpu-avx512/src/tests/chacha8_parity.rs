//! The sampling of each backend of the crate against the official ChaCha8.

poulpy_cpu_portable::cpu_chacha8_test_suite! {
    test_chacha8_parity_fft64: crate::FFT64Avx512;
    test_chacha8_parity_ntt4x30: crate::NTT4x30Avx512;
    #[cfg(feature = "enable-ifma")]
    test_chacha8_parity_ntt3x42_ifma: crate::NTT3x42Ifma;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_fft64_rayon: crate::FFT64Avx512Rayon;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_ntt4x30_rayon: crate::NTT4x30Avx512Rayon;
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    test_chacha8_parity_ntt3x42_ifma_rayon: crate::NTT3x42IfmaRayon;
}
