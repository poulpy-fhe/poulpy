use super::{FFT64Avx, NTT4x30Avx};
#[cfg(feature = "enable-rayon")]
use super::{FFT64AvxRayon, NTT4x30AvxRayon};
use poulpy_core::{
    impl_gglwe_product_digits_strided_reference_full, impl_glwe_tensoring_reference_full, oep::GGLWEProductDigitsStridedImpl,
};
use poulpy_cpu_portable::{
    impl_ntt4x30_gadget_product,
    kernels::{
        ntt4x30::{
            NttDFTExecute,
            ntt::{NttTable, NttTableInv},
            primes::Primes30,
        },
        znx::ZnxAutomorphism,
    },
};
use poulpy_hal::{execution::SerialTaskExecutor, layouts::Ring};

impl_glwe_tensoring_reference_full!(FFT64Avx);
impl_glwe_tensoring_reference_full!(
    NTT4x30Avx,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns
);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(
    NTT4x30AvxRayon,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns
);
impl_gglwe_product_digits_strided_reference_full!(FFT64Avx);
#[cfg(feature = "enable-rayon")]
impl_gglwe_product_digits_strided_reference_full!(FFT64AvxRayon);

// SAFETY: the shared drivers reproduce the reference product and its scratch checks,
// and the packed NTT kernels validate their operand spans before writing.
unsafe impl<Rg: Ring> GGLWEProductDigitsStridedImpl<Rg> for NTT4x30Avx
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    impl_ntt4x30_gadget_product!(Rg, NTT4x30Avx, SerialTaskExecutor, 1);
}

poulpy_cpu_portable::impl_cpu_core_defaults!(super::FFT64Avx);
::poulpy_core::impl_conversion_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_pack_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_rotate_reference_full!(super::FFT64Avx);
::poulpy_core::impl_ggsw_rotate_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::FFT64Avx);
poulpy_cpu_portable::impl_cpu_core_defaults!(super::NTT4x30Avx);
::poulpy_core::impl_conversion_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_pack_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_rotate_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_ggsw_rotate_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_core_defaults!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_conversion_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_pack_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_rotate_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_ggsw_rotate_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_core_defaults!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_conversion_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_pack_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_rotate_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_ggsw_rotate_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::NTT4x30AvxRayon);
