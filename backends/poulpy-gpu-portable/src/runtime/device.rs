//! One CubeCL client per backend type.
//!
//! `Module::new` and `Backend::alloc_bytes` take no device argument, so a
//! backend type owns exactly one device for the life of the process. Each
//! CubeCL runtime gets its own marker, which lets several of them run side by
//! side on the same card.

use cubecl::prelude::Client;
#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
use cubecl::{Device, RuntimeId};
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
use cubecl::{
    device_handle::DeviceHandle,
    wgpu::{AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuInitError, WgpuServer, try_init_setup_async},
};
#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
use cubecl_environment::stream::StreamId;
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
use tokio::sync::Mutex;

/// The stream of the backend clients (`"poulpy"` in ASCII).
#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
const STREAM: u64 = 0x706f_756c_7079;

/// How a runtime wants the launches and the workgroups of the transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NttGeometry {
    /// Most stages one launch runs: a tile has `2^stages` lanes. Up to four
    /// stages, a thread holds a whole tile in registers; beyond, the threads
    /// of a tile hand lanes over through shared memory at barriers.
    pub max_stages: u32,
    /// log2 of the threads a workgroup is filled up to, with whole tiles.
    pub log_threads: u32,
    /// log2 of the least number of tiles in a workgroup.
    pub log_tiles: u32,
    /// log2 of the least number of tiles in a workgroup of a launch on
    /// strided columns: its loads and stores are runs of that many adjacent
    /// words.
    pub log_strided_tiles: u32,
    /// log2 of the most lanes, 32-bit words, a workgroup holds in shared memory.
    pub log_shared_lanes: u32,
    /// log2 of the most threads a workgroup has.
    pub log_max_threads: u32,
}

impl NttGeometry {
    /// A GPU: up to twelve stages per launch, workgroups of 128 threads and 8 tiles at least.
    ///
    /// Twelve stages and `2^12` lanes in shared memory: a tile of `2^12` lanes
    /// fills the 16 KiB of workgroup memory WebGPU guarantees.
    ///
    /// Measured on an Apple M5 Pro (Metal through wgpu, CubeCL 0.11.3) with
    /// `vec_znx_dft_apply` and `vec_znx_idft_apply` of the standard bench at
    /// degrees `2^13` to `2^15`: no neighbour (64 or 256 threads, 4 or 16 tiles)
    /// is faster beyond the 3% between two baseline runs; 64 threads are up to
    /// 20% slower, 4 or 16 tiles up to 8%.
    pub const GPU: Self = Self {
        max_stages: 12,
        log_threads: 7,
        log_tiles: 3,
        log_strided_tiles: 3,
        log_shared_lanes: 12,
        log_max_threads: 10,
    };

    /// [`Self::GPU`] with 16 tiles at least on strided columns.
    ///
    /// Measured on an RTX 5090 (CUDA, CubeCL 0.11.3) with the replayed bootstrap
    /// of the former CI preset with power-of-two keys at degree `2^16`: 28.2 ms, against
    /// 28.7 ms with 8 tiles; 32 tiles take 1.5 ms more.
    pub const CUDA: Self = Self {
        log_strided_tiles: 4,
        ..Self::GPU
    };
}

/// Workgroup size of every runtime: the default `maxComputeInvocationsPerWorkgroup`
/// of WebGPU, so the largest workgroup every target accepts without a raised
/// limit, and a whole number of 32-thread warps and SIMD-groups and of
/// 64-thread wavefronts.
#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
const GPU_GROUP: u32 = 256;

/// A CubeCL runtime a backend type is bound to: one of the markers of this
/// crate. The trait cannot be implemented outside it.
pub trait GpuRuntime: RuntimeDevice {
    /// Name used in logs and benchmark identifiers.
    const NAME: &'static str;

    /// Selects the device of this runtime by its index among the devices
    /// CubeCL enumerates for it; the first one is used otherwise. `false`
    /// when the device is already in use: the choice is made once, before
    /// the first module or buffer of a backend type on this runtime.
    fn select_device(index: usize) -> bool;
}

/// What the kernels and the buffers need of a runtime.
pub trait RuntimeDevice: Send + Sync + 'static {
    /// Threads per workgroup of the kernels whose threads are independent.
    const GROUP: u32;

    /// The launches and workgroups of the transform, on a device that allows them.
    const NTT: NttGeometry;

    /// The client of this runtime's device, created on first use.
    fn client() -> &'static Client;

    /// Whether the kernels of this runtime's device have 64-bit integers.
    fn native_words() -> bool;

    /// [`Self::NTT`] within the threads this runtime's device allows in a workgroup.
    fn ntt() -> NttGeometry {
        let allowed = Self::client().properties().hardware.max_units_per_cube.ilog2();
        NttGeometry {
            log_max_threads: Self::NTT.log_max_threads.min(allowed),
            ..Self::NTT
        }
    }
}

/// Runs `task` with the client's stream as the current one of the thread,
/// for the client calls that act on the current stream and not on the
/// client's.
#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
pub(crate) fn on_stream<T>(task: impl FnOnce() -> T) -> T {
    StreamId { value: STREAM }.executes(task)
}

#[cfg(not(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
)))]
pub(crate) fn on_stream<T>(task: impl FnOnce() -> T) -> T {
    task()
}

#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
fn has_native_words(client: &Client) -> bool {
    use cubecl::ir::{ElemType, UIntKind};
    client.properties().supports_type(ElemType::UInt(UIntKind::U64))
}

/// An adapter with the features a browser can report, so no 64-bit integers, and the limits it grants by default,
/// and its device.
#[cfg(all(
    test,
    not(target_family = "wasm"),
    feature = "enable-wgpu",
    not(any(feature = "enable-metal", feature = "enable-vulkan"))
))]
fn browser_device() -> Device {
    use cubecl::wgpu::{WgpuSetup, init_device, wgpu};
    use wgpu::hal::Instance as _;
    #[cfg(target_vendor = "apple")]
    type Api = wgpu::hal::api::Metal;
    #[cfg(not(target_vendor = "apple"))]
    type Api = wgpu::hal::api::Vulkan;
    let instance = wgpu::Instance::default();
    // SAFETY: the adapter comes from this instance and is handed to it once.
    let adapter = unsafe {
        let hal = instance.as_hal::<Api>().expect("no wgpu instance");
        let mut exposed = hal.enumerate_adapters(None).into_iter().next().expect("no wgpu adapter");
        exposed.features &= wgpu::Features::all_webgpu_mask();
        exposed.capabilities.limits = wgpu::Limits::default();
        instance.create_adapter_from_hal::<Api>(exposed)
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("no wgpu device");
    let backend = adapter.get_info().backend;
    Device::Wgpu(init_device(
        WgpuSetup {
            instance,
            adapter,
            device,
            queue,
            backend,
        },
        RuntimeOptions::default(),
    ))
}

#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
fn device_client(name: &str, index: usize, accept: impl Fn(RuntimeId) -> bool) -> Client {
    let devices: Vec<Device> = Device::enumerate_all()
        .into_iter()
        .filter(|device| accept(device.runtime()))
        .collect();
    #[cfg(all(
        test,
        not(target_family = "wasm"),
        feature = "enable-wgpu",
        not(any(feature = "enable-metal", feature = "enable-vulkan"))
    ))]
    let devices = if std::env::var_os("POULPY_TEST_BROWSER").is_some() {
        vec![browser_device()]
    } else {
        devices
    };
    let device = devices
        .get(index)
        .unwrap_or_else(|| panic!("no {name} device at index {index} ({} found)", devices.len()));
    pinned_client(device)
}

#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
fn pinned_client(device: &Device) -> Client {
    let mut client = device.client();
    // Every thread reaches the device through this one client. Pinned to its
    // own stream, the launches, the host transfers and the replays of
    // recorded graphs are ordered against each other whichever thread issues them.
    // SAFETY: the client is not shared yet, and the stream is used by nothing else.
    unsafe { client.set_stream(StreamId { value: STREAM }) };
    client
}

#[cfg(any(
    feature = "enable-cuda",
    feature = "enable-hip",
    feature = "enable-metal",
    feature = "enable-vulkan",
    feature = "enable-wgpu"
))]
macro_rules! gpu_runtime {
    ($(#[$attr:meta])* $marker:ident, $name:literal, $group:expr, $ntt:expr, $accept:expr) => {
        $(#[$attr])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $marker;

        impl GpuRuntime for $marker {
            const NAME: &'static str = $name;

            fn select_device(index: usize) -> bool {
                let mut selected = false;
                Self::state().0.get_or_init(|| {
                    selected = true;
                    index
                });
                selected && Self::state().1.get().is_none()
            }
        }

        impl RuntimeDevice for $marker {
            const GROUP: u32 = $group;
            const NTT: NttGeometry = $ntt;

            fn client() -> &'static Client {
                let (index, client) = Self::state();
                client.get_or_init(|| device_client($name, *index.get_or_init(|| 0), $accept))
            }

            fn native_words() -> bool {
                static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *NATIVE.get_or_init(|| has_native_words(Self::client()))
            }
        }

        impl $marker {
            /// The selected device index and its client, each set once.
            fn state() -> &'static (std::sync::OnceLock<usize>, std::sync::OnceLock<Client>) {
                static STATE: (std::sync::OnceLock<usize>, std::sync::OnceLock<Client>) =
                    (std::sync::OnceLock::new(), std::sync::OnceLock::new());
                &STATE
            }
        }
    };
}

#[cfg(feature = "enable-cuda")]
gpu_runtime!(
    /// CubeCL's CUDA runtime.
    Cuda,
    "cuda",
    GPU_GROUP,
    NttGeometry::CUDA,
    |id| matches!(id, RuntimeId::Cuda)
);

#[cfg(feature = "enable-hip")]
gpu_runtime!(
    /// CubeCL's HIP runtime.
    Hip,
    "hip",
    GPU_GROUP,
    NttGeometry::GPU,
    |id| matches!(id, RuntimeId::Hip)
);

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
gpu_runtime!(
    /// CubeCL's wgpu runtime: Metal, Vulkan and the other wgpu targets.
    Wgpu,
    "wgpu",
    GPU_GROUP,
    NttGeometry::GPU,
    |id| matches!(id, RuntimeId::Wgpu)
);

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
impl Wgpu {
    /// Initializes the selected WebGPU device without blocking. In a browser, await this before
    /// creating any [`NTT4x30Wgpu`](crate::NTT4x30Wgpu) module or buffer. Concurrent calls share
    /// one device setup. An existing CubeCL service is reused. A failed initialization can be retried.
    ///
    /// # Errors
    /// Returns an error if the selected device is unavailable or CubeCL cannot initialize it.
    pub async fn initialize() -> Result<(), WgpuInitError> {
        static SETUP: Mutex<()> = Mutex::const_new(());
        let (index, client) = Self::state();
        let guard = SETUP.lock().await;
        if client.get().is_some() {
            return Ok(());
        }
        construct();
        let index = *index.get_or_init(|| 0);
        let device = Device::enumerate_all()
            .into_iter()
            .filter_map(|device| match device {
                Device::Wgpu(device) => Some(device),
                _ => None,
            })
            .nth(index)
            .ok_or_else(|| WgpuInitError::InvalidConfiguration {
                message: format!("no wgpu device at index {index}"),
            })?;
        let setup = async move {
            let _guard = guard;
            let id = RuntimeId::strip(Device::Wgpu(device.clone()).to_id());
            let registered = || DeviceHandle::<WgpuServer<AutoCompiler>>::try_get(id).is_some();
            if !registered() {
                match try_init_setup_async::<AutoGraphicsApi>(&device, RuntimeOptions::try_default()?).await {
                    Ok(_) => {}
                    // Another CubeCL user may have registered the adapter during setup.
                    Err(WgpuInitError::Registration { .. }) if registered() => {}
                    Err(error) => return Err(error),
                }
            }
            client.get_or_init(|| pinned_client(&Device::Wgpu(device)));
            Ok(())
        };
        #[cfg(not(target_family = "wasm"))]
        {
            setup.await
        }
        #[cfg(target_family = "wasm")]
        {
            // The browser must keep driving setup even if the first caller stops polling.
            let (send, receive) = tokio::sync::oneshot::channel();
            wasm_bindgen_futures::spawn_local(async move {
                let _ = send.send(setup.await);
            });
            receive.await.expect("WebGPU setup task stopped")
        }
    }
}

/// Runs the constructors linked into a WebAssembly module, which register the operations of the CubeCL compiler, once.
///
/// The linker otherwise runs all of them at each call into the module, several times per launch. It stops when the module calls
/// them itself.
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
fn construct() {
    #[cfg(target_family = "wasm")]
    {
        unsafe extern "C" {
            fn __wasm_call_ctors();
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: the linker defines this function, which takes no argument and runs each constructor of the module.
        ONCE.call_once(|| unsafe { __wasm_call_ctors() });
    }
}
