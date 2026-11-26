//! `poulpy-gbfv` extension points of the AVX2/FMA backends: the portable encoding and grid
//! kernels, and the reference and derived families, as on `poulpy-cpu-portable`.

poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64Avx);
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(crate::NTT4x30AvxRayon);
