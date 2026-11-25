//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the AVX-512 backends.
//! See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of the NTT backends (`GBFVNttSet`), the FFT64 backends run
//! the Magma set (`GBFVMagmaSet`), of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVMagmaSet, GBFVNttSet, bench_gbfv_bootstrapping};
use poulpy_cpu_avx512::{FFT64Avx512, NTT4x30Avx512};

/// `NTT3x42Ifma`, with `enable-ifma`.
fn ifma(_c: &mut Criterion) {
    #[cfg(feature = "enable-ifma")]
    bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT3x42Ifma, GBFVNttSet>(_c);
}

/// The Rayon variants, with `enable-rayon` (and `enable-ifma` for `NTT3x42IfmaRayon`).
fn parallel(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_avx512::FFT64Avx512Rayon, GBFVMagmaSet>(_c);
        bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT4x30Avx512Rayon, GBFVNttSet>(_c);
    }
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    bench_gbfv_bootstrapping::<poulpy_cpu_avx512::NTT3x42IfmaRayon, GBFVNttSet>(_c);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Avx512, GBFVMagmaSet>, bench_gbfv_bootstrapping::<NTT4x30Avx512, GBFVNttSet>, ifma, parallel
}
criterion_main!(benches);
