//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the AVX-512 backends.
//! See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of 47-bit digits (`GBFVN14Base2K47Set`), the FFT64 backends
//! that of 17-bit digits (`GBFVN14Base2K17Set`), which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Base2K17Set, GBFVN14Base2K47Set, bench_gbfv_bootstrapping};
use poulpy_cpu_avx512::{FFT64Avx512, NTT4x30Avx512};

/// `NTT3x42Ifma`, with `enable-ifma`.
fn ifma(_c: &mut Criterion) {
    #[cfg(feature = "enable-ifma")]
    bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT3x42Ifma, GBFVN14Base2K47Set>(_c);
}

/// The Rayon variants, with `enable-rayon` (and `enable-ifma` for `NTT3x42IfmaRayon`).
fn parallel(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_avx512::FFT64Avx512Rayon, GBFVN14Base2K17Set>(_c);
        bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT4x30Avx512Rayon, GBFVN14Base2K47Set>(_c);
    }
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT3x42IfmaRayon, GBFVN14Base2K47Set>(_c);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Avx512, GBFVN14Base2K17Set>, bench_gbfv_bootstrapping::<NTT4x30Avx512, GBFVN14Base2K47Set>, ifma, parallel
}
criterion_main!(benches);
