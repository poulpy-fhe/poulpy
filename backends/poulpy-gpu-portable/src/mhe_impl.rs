//! Registration of the `poulpy-mhe` extension points: every protocol is its reference body, on the device.

#[cfg(feature = "enable-cuda")]
::poulpy_mhe::impl_mhe_reference_full!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
::poulpy_mhe::impl_mhe_reference_full!(crate::NTT4x30Hip);
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
::poulpy_mhe::impl_mhe_reference_full!(crate::NTT4x30Wgpu);
