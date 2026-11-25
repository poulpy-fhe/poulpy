//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the portable
//! Rayon backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backend runs the parameter set of the NTT backends (`GBFVN14Params::NTT`), the FFT64
//! backend the Magma set, of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Params, bench_gbfv_bootstrapping, bench_gbfv_bootstrapping_with_params};
use poulpy_cpu_rayon::{FFT64PortableRayon, NTT4x30PortableRayon};

/// `NTT4x30PortableRayon` on the parameter set of the NTT backends.
fn ntt(c: &mut Criterion) {
    bench_gbfv_bootstrapping_with_params::<NTT4x30PortableRayon>(c, GBFVN14Params::NTT);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64PortableRayon>, ntt
}
criterion_main!(benches);
