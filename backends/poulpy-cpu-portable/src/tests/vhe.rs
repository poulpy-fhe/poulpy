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

poulpy_core::core_capture_test_suite! {
    captured_core_fft64: crate::FFT64Portable, n = 64, base2k = 12;
    captured_core_ntt4x30: crate::NTT4x30Portable, n = 64, base2k = 50;
}

#[test]
fn traced_keyswitch() {
    use poulpy_core::test_suite::vhe::test_glwe_keyswitch_traced;
    use poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};

    let fft = Module::<crate::FFT64Portable>::new(64);
    let ntt = Module::<crate::NTT4x30Portable>::new(64);
    test_glwe_keyswitch_traced::<_, Standard>(&fft, 12);
    test_glwe_keyswitch_traced::<_, ConjugateInvariant>(&fft, 12);
    test_glwe_keyswitch_traced::<_, Standard>(&ntt, 50);
    test_glwe_keyswitch_traced::<_, ConjugateInvariant>(&ntt, 50);
}

#[test]
fn captured_blind_rotation_mod_switch() {
    use poulpy_bin_fhe::test_suite::capture::test_blind_rotation_mod_switch_captured;
    use poulpy_hal::layouts::Module;

    test_blind_rotation_mod_switch_captured(&Module::<crate::FFT64Portable>::new(32));
    test_blind_rotation_mod_switch_captured(&Module::<crate::NTT4x30Portable>::new(32));
}
