use criterion::{Criterion, criterion_group, criterion_main};

#[allow(unused_variables)]
fn runtimes(c: &mut Criterion) {
    #[cfg(feature = "enable-cuda")]
    poulpy_bench::schemes::bdd::bench_bdd::<poulpy_gpu_portable::NTT4x30Cuda>(c);
    #[cfg(feature = "enable-hip")]
    poulpy_bench::schemes::bdd::bench_bdd::<poulpy_gpu_portable::NTT4x30Hip>(c);
    #[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
    poulpy_bench::schemes::bdd::bench_bdd::<poulpy_gpu_portable::NTT4x30Wgpu>(c);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = runtimes
}
criterion_main!(benches);
