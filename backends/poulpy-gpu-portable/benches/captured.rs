//! The cost of a trace: a key switch, and the same key switch on the capturing backend into a trace of each kind,
//! on every runtime enabled by a feature. Every timed closure ends with a device synchronization.

use criterion::{Criterion, criterion_group, criterion_main};

#[allow(unused_macros)]
macro_rules! captured {
    ($c:expr, $backend:ty) => {{
        poulpy_bench::vhe::bench_glwe_keyswitch_traced_narrow::<$backend>($c);
        poulpy_bench::vhe::bench_glwe_keyswitch_traced_wide::<$backend>($c);
    }};
}

#[allow(unused_variables)]
fn runtimes(c: &mut Criterion) {
    #[cfg(feature = "enable-cuda")]
    captured!(c, poulpy_gpu_portable::NTT4x30Cuda);
    #[cfg(feature = "enable-hip")]
    captured!(c, poulpy_gpu_portable::NTT4x30Hip);
    #[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
    captured!(c, poulpy_gpu_portable::NTT4x30Wgpu);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets = runtimes
}
criterion_main!(benches);
