//! The GBFV backend suite on the portable backends, with parity against the oracle of their
//! family and encryption parity against the controlled-sampling oracle.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_fft64portable, backend = crate::FFT64Portable);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_fft64portable, backend_ref = poulpy_cpu_oracle::FFT64Oracle, backend_test = crate::FFT64Portable);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_fft64portable_encryption, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::FFT64Portable);

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv_ntt4x30portable, backend = crate::NTT4x30Portable, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity_ntt4x30portable, backend_ref = poulpy_cpu_oracle::NTT4x30Oracle, backend_test = crate::NTT4x30Portable);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_parity_ntt4x30portable_encryption, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::NTT4x30Portable);
