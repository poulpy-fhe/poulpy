//! Exercise capture on real arithmetic backends without a proof-system dependency.

use poulpy_vhe::vhe_capture_test_suite;

mod dispatch;

vhe_capture_test_suite!(mod fft, backend = crate::FFT64Portable, prng = crate::ChaCha8, n = 64, base2k = 12);
vhe_capture_test_suite!(mod ntt, backend = crate::NTT4x30Portable, prng = crate::ChaCha8, n = 64, base2k = 12);
