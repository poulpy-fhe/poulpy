#[cfg(any(test, feature = "enable-test-suite"))]
mod comparison {
    use crate::test_suite::ControlledSamplingFFT64Portable;

    // The encryption-parity reference of the SIMD crates' GBFV suites: the families of
    // `FFT64Portable`, on its controlled-sampling twin.
    crate::impl_gbfv_encoding!(ControlledSamplingFFT64Portable);
    crate::impl_gbfv_grid!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_encryption_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_add_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_mul_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_automorphism_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_linear_map_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_polynomial_derived_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_inner_product_derived_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(ControlledSamplingFFT64Portable);
    poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(ControlledSamplingFFT64Portable);
}
