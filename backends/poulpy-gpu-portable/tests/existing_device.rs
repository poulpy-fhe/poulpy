//! A CubeCL user opens the device before Poulpy in this process.
#![cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]

use cubecl::Device;
#[cfg(target_arch = "wasm32")]
use cubecl::wgpu::{AutoGraphicsApi, RuntimeOptions, try_init_setup_async};
use poulpy_gpu_portable::{NTT4x30Wgpu, Wgpu, handle};
use poulpy_hal::layouts::Module;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn reuse_existing_device() {
    pollster::block_on(existing_device());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
async fn existing_device() {
    let device = Device::enumerate_all()
        .into_iter()
        .find(|d| matches!(d, Device::Wgpu(_)))
        .unwrap();
    #[cfg(target_arch = "wasm32")]
    if let Device::Wgpu(adapter) = &device {
        try_init_setup_async::<AutoGraphicsApi>(adapter, RuntimeOptions::try_default().unwrap())
            .await
            .unwrap();
    }
    let client = device.client();
    Wgpu::initialize().await.unwrap();
    handle(&Module::<NTT4x30Wgpu>::new(64)).synchronized().await;
    assert_eq!(device.client().service_id(), client.service_id());
}
