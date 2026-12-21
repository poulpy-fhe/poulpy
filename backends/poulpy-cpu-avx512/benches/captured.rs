//! The cost of a trace: a key switch, and the same key switch on the capturing backend into a trace of each kind.
use criterion::{criterion_group, criterion_main};
use poulpy_bench::vhe::{bench_glwe_keyswitch_traced_narrow, bench_glwe_keyswitch_traced_wide};
use poulpy_cpu_avx512::{FFT64Avx512, NTT4x30Avx512};

fn parallel(_c: &mut criterion::Criterion) {
    #[cfg(feature = "enable-rayon")]
    {
        bench_glwe_keyswitch_traced_narrow::<poulpy_cpu_avx512::FFT64Avx512Rayon>(_c);
        bench_glwe_keyswitch_traced_narrow::<poulpy_cpu_avx512::NTT4x30Avx512Rayon>(_c);
        bench_glwe_keyswitch_traced_wide::<poulpy_cpu_avx512::NTT4x30Avx512Rayon>(_c);
    }
}

fn ifma(_c: &mut criterion::Criterion) {
    #[cfg(feature = "enable-ifma")]
    {
        bench_glwe_keyswitch_traced_narrow::<poulpy_cpu_avx512::NTT3x42Ifma>(_c);
        bench_glwe_keyswitch_traced_wide::<poulpy_cpu_avx512::NTT3x42Ifma>(_c);
        #[cfg(feature = "enable-rayon")]
        {
            bench_glwe_keyswitch_traced_narrow::<poulpy_cpu_avx512::NTT3x42IfmaRayon>(_c);
            bench_glwe_keyswitch_traced_wide::<poulpy_cpu_avx512::NTT3x42IfmaRayon>(_c);
        }
    }
}

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = bench_glwe_keyswitch_traced_narrow::<FFT64Avx512>,
        bench_glwe_keyswitch_traced_narrow::<NTT4x30Avx512>,
        bench_glwe_keyswitch_traced_wide::<NTT4x30Avx512>,
        parallel,
        ifma
}
criterion_main!(benches);
