//! The GBFV backend suite on the AVX2/FMA backends, with parity against their portable bases and
//! encryption parity against the portable controlled-sampling backend, a Rayon variant's against
//! its serial base.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64avx, backend = crate::FFT64Avx);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64avx, backend_ref = poulpy_cpu_portable::FFT64Portable, backend_test = crate::FFT64Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64avx_encryption, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::FFT64Avx);

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30avx, backend = crate::NTT4x30Avx, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30avx, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::NTT4x30Avx);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30avx_encryption, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::NTT4x30Avx);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64avxrayon, backend = crate::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64avxrayon, backend_ref = crate::FFT64Avx, backend_test = crate::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64avxrayon_encryption, backend_ref = crate::FFT64Avx, backend_test = crate::FFT64AvxRayon);

#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30avxrayon, backend = crate::NTT4x30AvxRayon, ntt);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30avxrayon, backend_ref = crate::NTT4x30Avx, backend_test = crate::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30avxrayon_encryption, backend_ref = crate::NTT4x30Avx, backend_test = crate::NTT4x30AvxRayon);

/// Keys and ciphertexts from a portable client: the transfers both ways between two backends, as
/// the CKKS suite's `small_s2c_preset_meets_precision_with_client`.
#[test]
fn gbfv_ntt4x30_bootstrapping_small_with_portable_client() {
    use poulpy_hal::layouts::Module;
    poulpy_gbfv::test_suite::noise::bootstrapping::test_gbfv_bootstrapping_small_with_client(
        &Module::<crate::NTT4x30Avx>::new(512),
        &Module::<poulpy_cpu_portable::NTT4x30Portable>::new(512),
    );
}
