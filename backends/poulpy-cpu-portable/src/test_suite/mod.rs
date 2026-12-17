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
