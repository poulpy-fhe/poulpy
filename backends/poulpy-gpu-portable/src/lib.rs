//! GPU backends for `poulpy-hal`, on CubeCL.
//!
//! One arithmetic subfamily, NTT4x30, with the prime set of the CPU backends:
//! results are bit-identical to `NTT4x30Portable`. The implementation is
//! written once on [`NTT4x30Gpu`]; each CubeCL runtime gets its own backend
//! type, so several runtimes can run side by side in one process.
//!
//! # Features
//!
//! - `enable-cuda`: [`NTT4x30Cuda`], on CubeCL's CUDA runtime.
//! - `enable-hip`: [`NTT4x30Hip`], on CubeCL's HIP runtime.
//! - `enable-metal`, `enable-vulkan`, `enable-wgpu`: [`NTT4x30Wgpu`], on CubeCL's wgpu runtime with
//!   the Metal, Vulkan or WebGPU shader compiler.
//! - `test-utils` exposes per-thread counters for launch and allocation checks.
//! - `enable-core`, `enable-ckks`: the `poulpy-core` and `poulpy-ckks` families on every backend type.
//! - `enable-blas`: the `poulpy-blas` reference compositions on every backend type, on both rings.
//! - `enable-gbfv`: the `poulpy-gbfv` families on every backend type.
//! - `enable-bin-fhe`: the `poulpy-bin-fhe` families on every backend type.
//! - `enable-mhe`: the `poulpy-mhe` protocols on every backend type.
//!
//! # Fused steps
//!
//! Scheme operations are the reference bodies of `poulpy-core`,
//! `poulpy-ckks`, `poulpy-gbfv` and `poulpy-bin-fhe`. With `enable-core`, the backend implements
//! their step hooks with fused launches. The gadget product adds, rotates
//! and accumulates as it stores, or runs the first launch of its inverse
//! transform. Products of several sources against one key share a launch
//! that reads the key once. Every launch takes every column of the
//! ciphertext, and that of a gadget ciphertext copy every output column of an
//! entry. The launch that normalizes an automorphism added to its operand
//! also applies the automorphism and the addition. A square reads one prepared
//! operand. Each launch writes a batch of giant-step products of a linear
//! transformation, and the gadget operands of the batch share their launches.
//! The normalization of a baby step applies its rotation.
//! For sums of products by constants, the kernel rotates and adds the terms as
//! it normalizes each column. Long columns take multiple launches.
//! A blind rotation under a block-binary key multiplies the accumulator by the
//! keys of a block, and by their monomials, in one launch. The preparation of
//! an integer shares the launches of every step between up to 32 bits. The
//! encryption of a blind-rotation key shares those of up to 32 of its elements,
//! but the one that writes each element.
//!
//! # Tuning
//!
//! A module's [`GpuHandle`], reached with [`handle`], carries the tuning of its
//! kernels the device decides: [`GpuHandle::set_convolution_capacity_step`].

mod backend;
#[cfg(feature = "enable-bin-fhe")]
mod bin_fhe_impl;
#[cfg(feature = "enable-blas")]
mod blas_impl;
#[cfg(feature = "enable-bin-fhe")]
mod blind_rotation_key;
#[cfg(feature = "enable-bin-fhe")]
mod circuit_bootstrap;
#[cfg(feature = "enable-ckks")]
mod ckks_add_sub;
#[cfg(feature = "enable-ckks")]
mod ckks_decode;
#[cfg(feature = "enable-ckks")]
mod ckks_encode;
#[cfg(feature = "enable-ckks")]
mod ckks_impl;
#[cfg(feature = "enable-ckks")]
mod ckks_phase;
#[cfg(feature = "enable-ckks")]
mod ckks_round;
#[cfg(feature = "enable-core")]
mod core_automorphism;
#[cfg(feature = "enable-core")]
mod core_conversion;
#[cfg(feature = "enable-core")]
mod core_impl;
#[cfg(feature = "enable-core")]
mod core_linear_transformation;
#[cfg(feature = "enable-core")]
mod core_operations;
#[cfg(feature = "enable-ckks")]
mod float;
#[cfg(feature = "enable-gbfv")]
mod gbfv_codec;
#[cfg(feature = "enable-gbfv")]
mod gbfv_impl;
mod hal_impl;
#[cfg(feature = "enable-mhe")]
mod mhe_impl;
mod module;
mod ntt4x30;
mod replay;
mod runtime;
mod znx;

// Native suites use blocking transfers. Browser tests run as separate wasm-bindgen binaries.
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

pub use backend::NTT4x30Gpu;
#[cfg(feature = "enable-ckks")]
pub use ckks_impl::{ckks_decode_slots, ckks_encode_coeffs, ckks_encode_slots};
pub use module::{GpuHandle, MAX_CAPACITY_STEP, handle};
pub use ntt4x30::AutomorphismPlan;
pub use replay::Replay;
#[cfg(feature = "enable-cuda")]
pub use runtime::Cuda;
#[cfg(feature = "enable-hip")]
pub use runtime::Hip;
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
pub use runtime::Wgpu;
pub use runtime::{GpuRuntime, HostEvents};
#[cfg(any(test, feature = "test-utils"))]
pub use runtime::{LaunchCounters, launch_counters};
#[cfg(test)]
#[allow(unused_imports, reason = "read by the tests of an enabled runtime")]
pub(crate) use runtime::{launch_breakdown, reset_launch_counters};

/// NTT4x30 on CubeCL's CUDA runtime.
#[cfg(feature = "enable-cuda")]
pub type NTT4x30Cuda = NTT4x30Gpu<runtime::Cuda>;

/// NTT4x30 on CubeCL's HIP runtime.
#[cfg(feature = "enable-hip")]
pub type NTT4x30Hip = NTT4x30Gpu<runtime::Hip>;

/// NTT4x30 on CubeCL's wgpu runtime: Metal, Vulkan and the other wgpu targets.
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
pub type NTT4x30Wgpu = NTT4x30Gpu<runtime::Wgpu>;
