//! The sampling of each backend of the crate under ChaCha8 and under the portable Poseidon2, against the oracle's.

poulpy_cpu_oracle::oracle_prng_test_suite! {
    test_prng_parity_fft64: crate::FFT64Neon, samples poulpy_cpu_portable::Poseidon2;
    test_prng_parity_ntt4x30: crate::NTT4x30Neon, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_fft64_rayon: crate::FFT64NeonRayon, samples poulpy_cpu_portable::Poseidon2;
    #[cfg(feature = "enable-rayon")]
    test_prng_parity_ntt4x30_rayon: crate::NTT4x30NeonRayon, samples poulpy_cpu_portable::Poseidon2;
}
