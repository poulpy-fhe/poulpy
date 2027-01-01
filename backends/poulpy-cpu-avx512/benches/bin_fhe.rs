use criterion::{criterion_group, criterion_main};
use poulpy_bench::schemes::bdd::bench_word_arithmetic;
use poulpy_cpu_avx512::FFT64Avx512;

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = bench_word_arithmetic::<FFT64Avx512>
}
criterion_main!(benches);
