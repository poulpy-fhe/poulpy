//! `poulpy-gbfv` extension points of the NEON backends: the portable encoding and grid
//! kernels, and the reference and derived families, as on `poulpy-cpu-portable`.

poulpy_cpu_portable::impl_gbfv_encoding!(crate::FFT64Neon);
poulpy_cpu_portable::impl_gbfv_encoding!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_gbfv_encoding!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_gbfv_encoding!(crate::NTT4x30NeonRayon);
poulpy_cpu_portable::impl_gbfv_grid!(crate::FFT64Neon);
poulpy_cpu_portable::impl_gbfv_grid!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_gbfv_grid!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_gbfv_grid!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_mod_switch_reference_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::NTT4x30NeonRayon);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::FFT64Neon);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::NTT4x30Neon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::FFT64NeonRayon);
#[cfg(feature = "enable-rayon")]
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::NTT4x30NeonRayon);
