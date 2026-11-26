//! `poulpy-gbfv` extension points of the NEON backends: the portable encoding and grid
//! kernels, and the reference and derived families, as on `poulpy-cpu-portable`.

poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64Neon);
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30NeonRayon);
