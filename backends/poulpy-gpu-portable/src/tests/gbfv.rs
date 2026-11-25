//! The upstream `poulpy-gbfv` suites, with `NTT4x30Portable` as the comparison backend and the
//! controlled-sampling oracle as the encryption reference: the device draws from its own
//! streams, so the reference takes its samples.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv, backend = crate::tests::Gpu);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::tests::Gpu);

/// The calibration of the schedule presets of the parameter set of the NTT backends, which the
/// backend suite, shared with the FFT64 backends, cannot run.
#[test]
#[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
fn gbfv_bootstrapping_calibration_n14_ntt() {
    use poulpy_hal::layouts::Module;
    poulpy_gbfv::test_suite::test_gbfv_bootstrapping_calibration_n14_with(
        &Module::<crate::tests::Gpu>::new(1 << 14),
        &poulpy_gbfv::test_suite::GBFVN14Params::NTT,
    );
}
