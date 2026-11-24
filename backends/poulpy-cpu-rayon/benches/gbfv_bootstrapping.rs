//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the portable
//! Rayon backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
use criterion::{criterion_group, criterion_main};
use poulpy_bench::schemes::suites::bench_gbfv_bootstrapping;
use poulpy_cpu_rayon::{FFT64PortableRayon, NTT4x30PortableRayon};

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64PortableRayon>, bench_gbfv_bootstrapping::<NTT4x30PortableRayon>
}
criterion_main!(benches);
