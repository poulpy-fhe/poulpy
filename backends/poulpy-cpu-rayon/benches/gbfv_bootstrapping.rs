//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on the portable Rayon backends.
//! See `poulpy_bench::schemes::gbfv_bootstrapping`.
//! The NTT backends run the parameter set of the NTT backends (`GBFVNttSet`), the FFT64 backends run
//! the Magma set (`GBFVMagmaSet`), of 17-bit digits, which FFT64 takes at this degree (at most 19).
use criterion::{criterion_group, criterion_main};
use poulpy_bench::schemes::suites::{GBFVMagmaSet, GBFVNttSet, bench_gbfv_bootstrapping};
use poulpy_cpu_rayon::{FFT64PortableRayon, NTT4x30PortableRayon};

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = bench_gbfv_bootstrapping::<FFT64PortableRayon, GBFVMagmaSet>, bench_gbfv_bootstrapping::<NTT4x30PortableRayon, GBFVNttSet>
}
criterion_main!(benches);
