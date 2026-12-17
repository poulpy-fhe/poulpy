//! The capturing backend of each backend of the crate: its kernels that report, and the roundings that hand
//! over their sums or their carries. The parallel backends run at a degree their normalizations split at.

poulpy_cpu_portable::cpu_capture_test_suite! {
    test_capture_fft64: crate::FFT64Avx512, n = 64, base2k = 17;
    test_capture_ntt4x30: crate::NTT4x30Avx512, n = 64, base2k = 50;
    #[cfg(feature = "enable-ifma")]
    test_capture_ntt3x42_ifma: crate::NTT3x42Ifma, n = 64, base2k = 50;
    #[cfg(feature = "enable-rayon")]
    test_capture_fft64_rayon: crate::FFT64Avx512Rayon, n = 1 << 13, base2k = 17;
    #[cfg(feature = "enable-rayon")]
    test_capture_ntt4x30_rayon: crate::NTT4x30Avx512Rayon, n = 1 << 13, base2k = 50;
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    test_capture_ntt3x42_ifma_rayon: crate::NTT3x42IfmaRayon, n = 1 << 13, base2k = 50;
}
