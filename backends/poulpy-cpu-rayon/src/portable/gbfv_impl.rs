//! `poulpy-gbfv` extension points of the portable Rayon backends: the portable encoding and
//! grid kernels, and the reference and derived families, as on their serial bases.

poulpy_cpu_portable::impl_gbfv_encoding!(super::FFT64PortableRayon);
poulpy_cpu_portable::impl_gbfv_encoding!(super::NTT4x30PortableRayon);
poulpy_cpu_portable::impl_gbfv_grid!(super::FFT64PortableRayon);
poulpy_cpu_portable::impl_gbfv_grid!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_add_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_add_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_mul_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_mul_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(super::NTT4x30PortableRayon);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(super::FFT64PortableRayon);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(super::NTT4x30PortableRayon);
