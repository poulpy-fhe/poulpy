//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the AVX-512
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of the NTT backends (`GBFVN14Params::NTT`), the FFT64
//! backends the Magma set, of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Params, bench_gbfv_bootstrapping, bench_gbfv_bootstrapping_with_params};
use poulpy_cpu_avx512::{FFT64Avx512, NTT4x30Avx512};

/// `NTT4x30Avx512` on the parameter set of the NTT backends.
fn ntt(c: &mut Criterion) {
    bench_gbfv_bootstrapping_with_params::<NTT4x30Avx512>(c, GBFVN14Params::NTT);
}

/// `NTT3x42Ifma`, with `enable-ifma`.
fn ifma(_c: &mut Criterion) {
    #[cfg(feature = "enable-ifma")]
    bench_gbfv_bootstrapping_with_params::<poulpy_cpu_avx512::NTT3x42Ifma>(_c, GBFVN14Params::NTT);
}

/// The Rayon variants, with `enable-rayon` (and `enable-ifma` for `NTT3x42IfmaRayon`).
fn rayon(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_avx512::FFT64Avx512Rayon>(_c);
        bench_gbfv_bootstrapping_with_params::<poulpy_cpu_avx512::NTT4x30Avx512Rayon>(_c, GBFVN14Params::NTT);
    }
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    bench_gbfv_bootstrapping_with_params::<poulpy_cpu_avx512::NTT3x42IfmaRayon>(_c, GBFVN14Params::NTT);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Avx512>, ntt, ifma, rayon
}
criterion_main!(benches);
