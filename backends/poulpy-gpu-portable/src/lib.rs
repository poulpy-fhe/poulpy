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
//! - `enable-core`, `enable-ckks`: the `poulpy-core` and `poulpy-ckks` families on every backend type,
//!   with the CKKS encodings (and the PaCo and SHIP coefficient encodings) of the portable encoder
//!   staged through the host.
//! - `enable-blas`: the `poulpy-blas` reference compositions on every backend type, on both rings.
//! - `enable-gbfv`: the `poulpy-gbfv` families on every backend type: grid rounding on the device
//!   for a modulus below `2^62` and an output precision of at least 63 bits, the encoding and
//!   other roundings computed by the kernels of `poulpy-cpu-portable`, staged through the host.
//!
//! # Fused steps
//!
//! Scheme operations are the reference bodies of `poulpy-core`,
//! `poulpy-ckks` and `poulpy-gbfv`; with `enable-core`, the backend implements their step
//! hooks with fused launches: the gadget product adds, rotates and
//! accumulates as it stores, or runs the first launch of its inverse
//! transform, the products of several sources against one key share a launch
//! that reads the key once, a square reads one prepared operand, the
//! giant-step products of a linear transformation are written a batch per
//! launch, and the terms of a constant combination are summed in one launch.
//!
//! # Tuning
//!
//! A module's [`GpuHandle`], reached with [`handle`], carries the tuning of its
//! kernels the device decides: [`GpuHandle::set_convolution_capacity_step`].

mod backend;
#[cfg(feature = "enable-blas")]
mod blas_impl;
#[cfg(feature = "enable-ckks")]
mod ckks_add_sub;
#[cfg(feature = "enable-ckks")]
mod ckks_impl;
#[cfg(feature = "enable-ckks")]
mod ckks_round;
#[cfg(feature = "enable-core")]
mod core_impl;
#[cfg(feature = "enable-core")]
mod core_linear_transformation;
#[cfg(feature = "enable-gbfv")]
mod gbfv_impl;
mod hal_impl;
mod module;
mod ntt4x30;
mod replay;
mod runtime;
mod znx;

#[cfg(test)]
mod tests;

pub use backend::NTT4x30Gpu;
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
#[cfg(test)]
#[allow(unused_imports, reason = "read by the tests of an enabled runtime")]
pub(crate) use runtime::{launch_breakdown, launch_counters, reset_launch_counters};

/// NTT4x30 on CubeCL's CUDA runtime.
#[cfg(feature = "enable-cuda")]
pub type NTT4x30Cuda = NTT4x30Gpu<runtime::Cuda>;

/// NTT4x30 on CubeCL's HIP runtime.
#[cfg(feature = "enable-hip")]
pub type NTT4x30Hip = NTT4x30Gpu<runtime::Hip>;

/// NTT4x30 on CubeCL's wgpu runtime: Metal, Vulkan and the other wgpu targets.
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
pub type NTT4x30Wgpu = NTT4x30Gpu<runtime::Wgpu>;
