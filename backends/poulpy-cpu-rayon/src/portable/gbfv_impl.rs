//! `poulpy-gbfv` extension points of the portable Rayon backends: the portable encoding and
//! grid kernels, and the reference and derived families, as on their serial bases.

poulpy_cpu_portable::impl_cpu_gbfv_defaults!(super::FFT64PortableRayon);
poulpy_cpu_portable::impl_cpu_gbfv_defaults!(super::NTT4x30PortableRayon);
