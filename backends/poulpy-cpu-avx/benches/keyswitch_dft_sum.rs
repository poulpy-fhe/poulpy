//! Sixteen independent key switches into one transform-domain accumulator.
use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_bench::core::suites::bench_glwe_keyswitch_dft_sum;

fn bench_ntt(c: &mut Criterion) {
    bench_glwe_keyswitch_dft_sum::<poulpy_cpu_avx::NTT4x30Avx>(c);
    #[cfg(feature = "enable-rayon")]
    bench_glwe_keyswitch_dft_sum::<poulpy_cpu_avx::NTT4x30AvxRayon>(c);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = bench_ntt
}
criterion_main!(benches);
