//! The cost of a trace: a key switch, and the same key switch on the capturing backend into a trace of each kind.
use criterion::{criterion_group, criterion_main};
use poulpy_bench::vhe::{bench_glwe_keyswitch_traced_narrow, bench_glwe_keyswitch_traced_wide};
use poulpy_cpu_portable::{FFT64Portable, NTT4x30Portable};

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = bench_glwe_keyswitch_traced_narrow::<FFT64Portable>,
        bench_glwe_keyswitch_traced_narrow::<NTT4x30Portable>,
        bench_glwe_keyswitch_traced_wide::<NTT4x30Portable>
}
criterion_main!(benches);
