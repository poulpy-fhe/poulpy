//! The device setup and the transfers that do not block, in a process of their own: the setup comes before any other use
//! of the device.
#![cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]

use poulpy_gpu_portable::{NTT4x30Wgpu, Wgpu, handle};
use poulpy_hal::{
    api::{VecZnxAddAssign, VecZnxAlloc},
    layouts::{Backend, CopyFromHost, Module, Standard, VecZnx, VecZnxToBackendMut, VecZnxToBackendRef},
};

#[test]
fn a_client_never_blocks() {
    pollster::block_on(async {
        Wgpu::initialize().await.expect("no device");
        // The device is set up: nothing to do.
        Wgpu::initialize().await.expect("no device");
        let (n, cols, size) = (1usize << 12, 2, 3);
        let module = Module::<NTT4x30Wgpu>::new(n as u64);
        let mut a = VecZnxAlloc::<NTT4x30Wgpu>::vec_znx_alloc::<Standard>(&module, n, cols, size);
        let words: Vec<i64> = (0..(n * cols * size) as i64).map(|i| i - 1000).collect();
        a.data_mut().copy_from_host(bytemuck::cast_slice(&words));
        let mut sum = VecZnxAlloc::<NTT4x30Wgpu>::vec_znx_alloc::<Standard>(&module, n, cols, size);
        let add = |sum: &mut VecZnx<<NTT4x30Wgpu as Backend>::OwnedBuf, i64>, col| {
            module.vec_znx_add_assign(
                &mut VecZnxToBackendMut::<NTT4x30Wgpu>::to_backend_mut(sum),
                col,
                &VecZnxToBackendRef::<NTT4x30Wgpu>::to_backend_ref(&a),
                col,
            )
        };
        for col in 0..cols {
            for _ in 0..3 {
                add(&mut sum, col);
            }
        }
        let download = sum.data().download();
        // Work queued after the call does not reach it.
        add(&mut sum, 0);
        let expected: Vec<i64> = words.iter().map(|word| 3 * word).collect();
        assert!(download.await == bytemuck::cast_slice::<i64, u8>(&expected), "download");
        handle(&module).synchronized().await;
        assert!(
            sum.data().download().await == NTT4x30Wgpu::to_host_bytes(sum.data()),
            "download and transfer"
        );
        assert!(NTT4x30Wgpu::alloc_bytes(0).download().await.is_empty(), "empty buffer");
    });
}
