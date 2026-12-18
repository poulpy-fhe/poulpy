//! The sampling of each backend of the crate under ChaCha8 and, when enabled, portable Poseidon2, against the oracle's.

poulpy_cpu_oracle::oracle_prng_test_suite! {
    #[cfg(feature = "enable-poseidon2")] samples poulpy_cpu_portable::Poseidon2;
    test_prng_parity_fft64: crate::FFT64Neon;
    test_prng_parity_ntt4x30: crate::NTT4x30Neon;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_fft64_rayon: crate::FFT64NeonRayon;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_ntt4x30_rayon: crate::NTT4x30NeonRayon;
}
