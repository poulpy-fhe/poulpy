//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the AVX2/FMA
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::bench_gbfv_bootstrapping;
use poulpy_cpu_avx::{FFT64Avx, NTT4x30Avx};

/// The Rayon variants, with `enable-rayon`.
fn rayon(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_avx::FFT64AvxRayon>(_c);
        bench_gbfv_bootstrapping::<poulpy_cpu_avx::NTT4x30AvxRayon>(_c);
    }
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Avx>, bench_gbfv_bootstrapping::<NTT4x30Avx>, rayon
}
criterion_main!(benches);
