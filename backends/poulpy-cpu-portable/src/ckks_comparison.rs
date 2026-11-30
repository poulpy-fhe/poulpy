#[cfg(any(test, feature = "enable-test-suite"))]
mod comparison {
    use crate::test_suite::ControlledSamplingFFT64Portable;

    poulpy_ckks::impl_ckks_reference_full!(ControlledSamplingFFT64Portable);
    // The standard-only families `CKKSImpl` bundles.
    poulpy_ckks::impl_ckks_imag_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_ckks::impl_ckks_conjugate_reference_full!(ControlledSamplingFFT64Portable);
    crate::impl_cpu_ckks_shaped_rounding!(ControlledSamplingFFT64Portable);
    poulpy_ckks::impl_ckks_round_reference_full!(ControlledSamplingFFT64Portable);
}
