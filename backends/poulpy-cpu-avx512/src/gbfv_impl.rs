//! `poulpy-gbfv` extension points of the AVX-512 backends: the portable encoding and grid
//! kernels, and the reference and derived families, as on `poulpy-cpu-portable`.

poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64Avx512);
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30Avx512);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64Avx512Rayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30Avx512Rayon);
#[cfg(feature = "enable-ifma")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT3x42Ifma);
#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT3x42IfmaRayon);
