//! GBFV registrations of the portable backends.

crate::impl_gbfv_encoding!(crate::FFT64Portable);
crate::impl_gbfv_encoding!(crate::NTT4x30Portable);
crate::impl_gbfv_grid!(crate::FFT64Portable);
crate::impl_gbfv_grid!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_encryption_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_add_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_mul_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_automorphism_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_linear_map_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_polynomial_derived_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_keyswitch_reference_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_inner_product_derived_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!(crate::NTT4x30Portable);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::FFT64Portable);
poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!(crate::NTT4x30Portable);
