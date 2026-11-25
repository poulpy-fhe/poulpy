//! GBFV bootstrapping and its steps at the parameters of the `N = 2^14` tests, on every runtime
//! enabled by a feature: the portable client samples the secret, generates the keys and encrypts
//! on the host, the device backend prepares the keys and the setup and bootstraps. Only the device
//! work is timed, and every iteration ends with a device synchronization. The parameter set is
//! that of the NTT backends (`GBFVN14Params::NTT`). See
//! `poulpy_bench::schemes::gbfv_bootstrapping`.
//!
//! Besides the groups of `bench_gbfv_bootstrapping_with_client`, `gbfv_bootstrap_replayed` times
//! the replays of a ring or field bootstrapping recorded once with [`poulpy_gpu_portable::Replay`].

use criterion::{Criterion, criterion_group, criterion_main};

#[allow(unused_macros)]
macro_rules! bootstrapping {
    ($c:expr, $backend:ty, $runtime:ty) => {{
        use poulpy_bench::schemes::suites::{
            GBFVN14Params, bench_gbfv_bootstrapping_replayed_with_client, bench_gbfv_bootstrapping_with_client,
        };
        use poulpy_cpu_portable::NTT4x30Portable;

        bench_gbfv_bootstrapping_with_client::<$backend, NTT4x30Portable>($c, GBFVN14Params::NTT);
        bench_gbfv_bootstrapping_replayed_with_client::<$backend, NTT4x30Portable>(
            $c,
            GBFVN14Params::NTT,
            |backend, id, body| {
                let mut replay = poulpy_gpu_portable::Replay::<$runtime>::record(body);
                println!(
                    "REPLAY backend={backend} params={id} graph={} launches={} retained_bytes={}",
                    replay.is_graph(),
                    replay.launches(),
                    replay.retained_bytes()
                );
                Box::new(move || replay.replay())
            },
        );
    }};
}

#[allow(unused_variables)]
fn runtimes(c: &mut Criterion) {
    #[cfg(feature = "enable-cuda")]
    bootstrapping!(c, poulpy_gpu_portable::NTT4x30Cuda, poulpy_gpu_portable::Cuda);
    #[cfg(feature = "enable-hip")]
    bootstrapping!(c, poulpy_gpu_portable::NTT4x30Hip, poulpy_gpu_portable::Hip);
    #[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
    bootstrapping!(c, poulpy_gpu_portable::NTT4x30Wgpu, poulpy_gpu_portable::Wgpu);
}

criterion_group! {
    name = benches;
    config = poulpy_bench::gbfv_criterion_config();
    targets = runtimes
}
criterion_main!(benches);
