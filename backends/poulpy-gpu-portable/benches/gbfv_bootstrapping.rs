//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on every runtime
//! enabled by a feature: the portable client samples the secret, generates the keys and encrypts
//! on the host, the device backend prepares the keys and the setup and bootstraps. Only the device
//! work is timed, and every iteration ends with a device synchronization. See
//! `poulpy_bench::schemes::gbfv_bootstrapping`.

use criterion::{Criterion, criterion_group, criterion_main};

#[allow(unused_variables)]
fn runtimes(c: &mut Criterion) {
    #[allow(unused_imports)]
    use poulpy_bench::schemes::suites::bench_gbfv_bootstrapping_with_client;
    #[allow(unused_imports)]
    use poulpy_cpu_portable::NTT4x30Portable;

    #[cfg(feature = "enable-cuda")]
    bench_gbfv_bootstrapping_with_client::<poulpy_gpu_portable::NTT4x30Cuda, NTT4x30Portable>(c);
    #[cfg(feature = "enable-hip")]
    bench_gbfv_bootstrapping_with_client::<poulpy_gpu_portable::NTT4x30Hip, NTT4x30Portable>(c);
    #[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
    bench_gbfv_bootstrapping_with_client::<poulpy_gpu_portable::NTT4x30Wgpu, NTT4x30Portable>(c);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = runtimes
}
criterion_main!(benches);
