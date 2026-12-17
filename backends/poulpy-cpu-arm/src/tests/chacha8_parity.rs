//! The sampling of each backend of the crate against the oracle's ChaCha8, and its refusal of Poseidon2.

poulpy_cpu_oracle::oracle_prng_test_suite! {
    test_chacha8_parity_fft64: crate::FFT64Neon, refuses poulpy_cpu_oracle::Poseidon2;
    test_chacha8_parity_ntt4x30: crate::NTT4x30Neon, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_fft64_rayon: crate::FFT64NeonRayon, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_ntt4x30_rayon: crate::NTT4x30NeonRayon, refuses poulpy_cpu_oracle::Poseidon2;
}
