use criterion::{criterion_group, criterion_main};
use poulpy_bench::schemes::fold_cmux::bench_fold_cmux;
use poulpy_cpu_avx512::FFT64Avx512;

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = bench_fold_cmux::<FFT64Avx512>
}
criterion_main!(benches);
