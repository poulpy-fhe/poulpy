//! `poulpy-gbfv` extension points of the portable Rayon backends: the portable encoding
//! kernels, and the reference families, as on their serial bases.

poulpy_cpu_portable::impl_cpu_gbfv_defaults!(super::FFT64PortableRayon);
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(super::NTT4x30PortableRayon);
