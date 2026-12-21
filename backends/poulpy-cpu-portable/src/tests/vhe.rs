//! Exercise capture on real arithmetic backends without a proof-system dependency.

#[cfg(feature = "enable-poseidon2")]
use crate::FFT64Portable;
#[cfg(feature = "enable-poseidon2")]
use poulpy_hal::{
    layouts::Module,
    prng::{PRNGId, SamplingPrngs},
};
#[cfg(feature = "enable-poseidon2")]
use poulpy_vhe::test_suite::derive::test_vhe_session_derive_mixed_prngs as derive_mixed_prngs;
use poulpy_vhe::vhe_capture_test_suite;

mod dispatch;

vhe_capture_test_suite!(mod fft, backend = crate::FFT64Portable, prng = crate::ChaCha8, n = 64, base2k = 12);
vhe_capture_test_suite!(mod ntt, backend = crate::NTT4x30Portable, prng = crate::ChaCha8, n = 64, base2k = 12);
// At width 8 the signed automorphism fixtures exercise carries from negating the minimum digit on both rings.
vhe_capture_test_suite!(mod fft_radix8, backend = crate::FFT64Portable, prng = crate::ChaCha8, n = 16, base2k = 8);

// The refusal needs a module drawing under two PRNGs, which only a backend with Poseidon2 builds.
#[cfg(feature = "enable-poseidon2")]
#[test]
fn test_vhe_session_derive_mixed_prngs() {
    let sampling = SamplingPrngs {
        noise: PRNGId::Poseidon2,
        ..SamplingPrngs::all(PRNGId::ChaCha8)
    };
    let module = Module::<FFT64Portable>::with_prngs(64, PRNGId::ChaCha8, sampling);
    derive_mixed_prngs(&module);
}
