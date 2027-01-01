//! Device selection is process-wide, so this test runs in its own binary.
#![cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]

use poulpy_gpu_portable::{GpuRuntime, Wgpu};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn invalid_index_returns_an_error() {
    pollster::block_on(invalid_device());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
async fn invalid_device() {
    assert!(Wgpu::select_device(usize::MAX));
    for _ in 0..2 {
        assert!(matches!(
            Wgpu::initialize().await,
            Err(cubecl::wgpu::WgpuInitError::InvalidConfiguration { .. })
        ));
    }
}
