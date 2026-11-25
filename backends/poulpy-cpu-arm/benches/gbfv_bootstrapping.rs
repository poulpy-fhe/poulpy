//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the NEON
//! backends. See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of the NTT backends (`GBFVN14Params::NTT`), the FFT64
//! backends the Magma set, of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVN14Params, bench_gbfv_bootstrapping, bench_gbfv_bootstrapping_with_params};
use poulpy_cpu_arm::{FFT64Neon, NTT4x30Neon};

/// `NTT4x30Neon` on the parameter set of the NTT backends.
fn ntt(c: &mut Criterion) {
    bench_gbfv_bootstrapping_with_params::<NTT4x30Neon>(c, GBFVN14Params::NTT);
}

/// The Rayon variants, with `enable-rayon`.
fn rayon(_c: &mut Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_gbfv_bootstrapping::<poulpy_cpu_arm::FFT64NeonRayon>(_c);
        bench_gbfv_bootstrapping_with_params::<poulpy_cpu_arm::NTT4x30NeonRayon>(_c, GBFVN14Params::NTT);
    }
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64Neon>, ntt, rayon
}
criterion_main!(benches);
