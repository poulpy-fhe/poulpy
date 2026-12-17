//! The sampling of each backend of the crate against the official ChaCha8.

poulpy_cpu_portable::cpu_chacha8_test_suite! {
    test_chacha8_parity_fft64: crate::FFT64Neon;
    test_chacha8_parity_ntt4x30: crate::NTT4x30Neon;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_fft64_rayon: crate::FFT64NeonRayon;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_ntt4x30_rayon: crate::NTT4x30NeonRayon;
}
