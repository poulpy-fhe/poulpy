//! Unified noise sampling, including the encryption performance gate at N=2^14.
use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use poulpy_cpu_portable::FFT64Portable;
use poulpy_hal::{
    api::VecZnxAddNoise,
    layouts::{Module, VecZnxToBackendMut},
    sampling::Noise,
    source::Source,
};

fn noise(c: &mut Criterion) {
    let n = 1 << 14;
    let module = Module::<FFT64Portable>::new(n as u64);
    let mut destination = module.vec_znx_alloc(n, 1, 10);
    let mut source = Source::new([42; 32]);
    let mut group = c.benchmark_group("FFT64Portable/noise");
    group.throughput(Throughput::Elements(n as u64));
    for (name, noise) in [
        ("encryption", Noise::ENCRYPTION),
        ("gaussian_table_bound_19", Noise::Gaussian { sigma: 3.2 }),
        ("gaussian_table_bound_60", Noise::Gaussian { sigma: 10.0 }),
        ("gaussian_rejection_bound_66", Noise::Gaussian { sigma: 11.0 }),
        ("gaussian_2_pow_128", Noise::Gaussian { sigma: 2f64.powi(128) }),
        ("uniform_192_bits", Noise::Uniform { bits: 192 }),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                module.vec_znx_add_noise(
                    30,
                    300,
                    &mut VecZnxToBackendMut::<FFT64Portable>::to_backend_mut(&mut destination),
                    0,
                    noise,
                    &source.new_private_seed(),
                );
                black_box(&destination);
            })
        });
    }
    group.bench_function("encryption_carried_k273", |b| {
        b.iter(|| {
            module.vec_znx_add_noise(
                30,
                273,
                &mut VecZnxToBackendMut::<FFT64Portable>::to_backend_mut(&mut destination),
                0,
                Noise::ENCRYPTION,
                &source.new_private_seed(),
            );
            black_box(&destination);
        })
    });
    group.finish();
}

criterion_group!(benches, noise);
criterion_main!(benches);
