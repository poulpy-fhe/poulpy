//! The sampling of each backend of the crate against the official ChaCha8.

poulpy_cpu_portable::cpu_chacha8_test_suite! {
    test_chacha8_parity_fft64: crate::FFT64Avx;
    test_chacha8_parity_ntt4x30: crate::NTT4x30Avx;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_fft64_rayon: crate::FFT64AvxRayon;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_ntt4x30_rayon: crate::NTT4x30AvxRayon;
}
