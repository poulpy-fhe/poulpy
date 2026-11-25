//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the NEON
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::bench_gbfv_bootstrapping;
use poulpy_cpu_arm::{FFT64Neon, NTT4x30Neon};

/// The Rayon variants, with `enable-rayon`.
fn rayon(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_arm::FFT64NeonRayon>(_c);
        bench_gbfv_bootstrapping::<poulpy_cpu_arm::NTT4x30NeonRayon>(_c);
    }
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Neon>, bench_gbfv_bootstrapping::<NTT4x30Neon>, rayon
}
criterion_main!(benches);
