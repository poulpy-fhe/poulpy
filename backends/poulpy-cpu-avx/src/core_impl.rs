use super::{FFT64Avx, NTT4x30Avx};
#[cfg(feature = "enable-rayon")]
use super::{FFT64AvxRayon, NTT4x30AvxRayon};
use poulpy_core::{impl_gglwe_product_digits_strided_reference_full, impl_glwe_tensoring_reference_full};
use poulpy_cpu_portable::kernels::{
    ntt4x30::{
        NttDFTExecute,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
    },
    znx::ZnxAutomorphism,
};
use poulpy_hal::layouts::{Module, Ring, ScratchArena, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef};

impl_glwe_tensoring_reference_full!(FFT64Avx);
impl_glwe_tensoring_reference_full!(NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(NTT4x30AvxRayon);
impl_gglwe_product_digits_strided_reference_full!(FFT64Avx);
#[cfg(feature = "enable-rayon")]
impl_gglwe_product_digits_strided_reference_full!(FFT64AvxRayon);

unsafe impl<Rg: Ring> poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg> for NTT4x30Avx
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    fn gglwe_product_digits_strided_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        a_cols: usize,
        a_size: usize,
        dsize: usize,
        pmat_rows: usize,
        pmat_cols_in: usize,
        _pmat_cols_out: usize,
        _pmat_size: usize,
    ) -> usize {
        super::ntt4x30::vmp::vmp_apply_digits_strided_tmp_bytes_avx(a_cols, a_size, dsize, pmat_rows, pmat_cols_in, 1)
    }

    fn gglwe_product_digits_strided(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if super::ntt4x30::center::try_gadget_product::<poulpy_hal::execution::SerialTaskExecutor, Rg, Self>(
            res,
            a,
            dsize,
            product_limbs,
            pmat,
        ) {
            return;
        }
        let bytes = Self::gglwe_product_digits_strided_tmp_bytes(
            module,
            res.size(),
            a.cols(),
            a.size(),
            dsize,
            pmat.rows(),
            pmat.cols_in(),
            pmat.cols_out(),
            pmat.size(),
        );
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / std::mem::size_of::<u64>());
        super::ntt4x30::vmp::vmp_apply_dft_to_dft_digits_strided_avx::<_, poulpy_hal::execution::SerialTaskExecutor>(
            module,
            res,
            a,
            dsize,
            product_limbs,
            pmat,
            tmp,
        );
    }

    ::poulpy_core::impl_gglwe_product_digits_strided_reference!(Rg);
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
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::NTT4x30AvxRayon);
