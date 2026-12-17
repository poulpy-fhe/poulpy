//! The sampling of each backend of the crate against the oracle's ChaCha8, and its refusal of Poseidon2.

poulpy_cpu_oracle::oracle_prng_test_suite! {
    test_chacha8_parity_fft64: crate::FFT64Avx512, refuses poulpy_cpu_oracle::Poseidon2;
    test_chacha8_parity_ntt4x30: crate::NTT4x30Avx512, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(feature = "enable-ifma")]
    test_chacha8_parity_ntt3x42_ifma: crate::NTT3x42Ifma, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_fft64_rayon: crate::FFT64Avx512Rayon, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_chacha8_parity_ntt4x30_rayon: crate::NTT4x30Avx512Rayon, refuses poulpy_cpu_oracle::Poseidon2;
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    test_chacha8_parity_ntt3x42_ifma_rayon: crate::NTT3x42IfmaRayon, refuses poulpy_cpu_oracle::Poseidon2;
}
