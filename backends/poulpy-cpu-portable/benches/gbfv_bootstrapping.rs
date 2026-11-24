//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the portable
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
use criterion::{criterion_group, criterion_main};
use poulpy_bench::schemes::suites::bench_gbfv_bootstrapping;
use poulpy_cpu_portable::{FFT64Portable, NTT4x30Portable};

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Portable>, bench_gbfv_bootstrapping::<NTT4x30Portable>
}
criterion_main!(benches);
