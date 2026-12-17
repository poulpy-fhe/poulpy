//! The sampling of each backend of the crate under ChaCha8 and under the portable Poseidon2, against the oracle's.

poulpy_cpu_oracle::oracle_prng_test_suite! {
    test_prng_parity_fft64: crate::FFT64Avx512, samples poulpy_cpu_portable::Poseidon2;
    test_prng_parity_ntt4x30: crate::NTT4x30Avx512, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(feature = "enable-ifma")]
    test_prng_parity_ntt3x42_ifma: crate::NTT3x42Ifma, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_fft64_rayon: crate::FFT64Avx512Rayon, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_ntt4x30_rayon: crate::NTT4x30Avx512Rayon, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    test_prng_parity_ntt3x42_ifma_rayon: crate::NTT3x42IfmaRayon, samples poulpy_cpu_portable::Poseidon2;
}
