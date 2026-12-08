//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the NEON backends.
//! See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of 47-bit digits (`GBFVN14Base2K47Set`), the FFT64 backends
//! that of 17-bit digits (`GBFVN14Base2K17Set`), which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Base2K17Set, GBFVN14Base2K47Set, bench_gbfv_bootstrapping};
use poulpy_cpu_arm::{FFT64Neon, NTT4x30Neon};

/// The Rayon variants, with `enable-rayon`.
fn parallel(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_arm::FFT64NeonRayon, GBFVN14Base2K17Set>(_c);
        bench_gbfv_bootstrapping::<poulpy_cpu_arm::NTT4x30NeonRayon, GBFVN14Base2K47Set>(_c);
    }
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Neon, GBFVN14Base2K17Set>, bench_gbfv_bootstrapping::<NTT4x30Neon, GBFVN14Base2K47Set>, parallel
}
criterion_main!(benches);
