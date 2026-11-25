//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the portable
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of the NTT backends (`GBFVN14Params::NTT`), the FFT64
//! backends the Magma set, of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Params, bench_gbfv_bootstrapping, bench_gbfv_bootstrapping_with_params};
use poulpy_cpu_portable::{FFT64Portable, NTT4x30Portable};

/// `NTT4x30Portable` on the parameter set of the NTT backends.
fn ntt(c: &mut Criterion) {
    bench_gbfv_bootstrapping_with_params::<NTT4x30Portable>(c, GBFVN14Params::NTT);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Portable>, ntt
}
criterion_main!(benches);
