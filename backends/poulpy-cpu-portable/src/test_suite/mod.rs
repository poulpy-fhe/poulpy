//! Kernel parity tests shared by CPU backend crates.

pub mod fused;
use poulpy_hal::test_suite::TestParams;

pub mod ntt;
pub mod reim_conversion;
pub mod znx_normalize;

pub mod conjugate_invariant;

/// Bounds only explicitly emulated CI runs. Native runs retain their original
/// degrees. Each module uses the same adjusted parameters.
/// Statistical sampling and explicitly named large-ring suites do not use this
/// helper. CI selects the latter separately instead of relabeling small tests.
pub fn bounded_emulation_params(mut params: TestParams, max_degree: usize) -> TestParams {
    if std::env::var_os("POULPY_TEST_EMULATED").is_some_and(|value| value == "1") {
        params.size = params.size.min(max_degree);
        params.n = params.n.min(params.size);
    }
    params
}

/// Register both rings of the capture suite for each CPU type. Keep a bounded
/// degree for emulators, where native parallel thresholds are out of scope.
#[macro_export]
macro_rules! cpu_capture_test_suite {
    ($($(#[$attr:meta])* $name:ident: $be:ty, n = $n:expr, base2k = $base2k:expr;)+) => {$(
        $(#[$attr])*
        #[test]
        fn $name() {
            use ::poulpy_hal::{
                layouts::{ConjugateInvariant, Module, Standard},
                test_suite::{TestParams, capture::test_capture},
            };
            let n: usize = $n;
            let params = $crate::test_suite::bounded_emulation_params(TestParams { size: n, base2k: $base2k, n }, 256);
            let module = Module::<$be>::new(params.size as u64);
            test_capture::<$be, Standard>(&params, &module);
            test_capture::<$be, ConjugateInvariant>(&params, &module);
        }
    )+};
}

/// Register both rings of each CPU type against the official ChaCha8 stream.
#[macro_export]
macro_rules! cpu_chacha8_test_suite {
    ($($(#[$attr:meta])* $name:ident: $be:ty;)+) => {$(
        $(#[$attr])*
        #[test]
        fn $name() {
            use ::poulpy_cpu_oracle::prng_parity::assert_chacha8_parity;
            use ::poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
            ::poulpy_cpu_oracle::prng_parity::assert_unsupported_prng::<$be>();
            let module = Module::<$be>::new(1024);
            assert_chacha8_parity::<$be, Standard>(&module);
            assert_chacha8_parity::<$be, ConjugateInvariant>(&module);
        }
    )+};
}
