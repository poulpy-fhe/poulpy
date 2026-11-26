#[cfg(any(test, feature = "enable-test-suite"))]
mod comparison {
    use crate::test_suite::ControlledSamplingFFT64Portable;

    // The encryption-parity reference of the SIMD crates' GBFV suites: the families of
    // `FFT64Portable`, on its controlled-sampling twin.
    crate::impl_cpu_gbfv_defaults!(ControlledSamplingFFT64Portable);
}
