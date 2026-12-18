use super::{FFT64Avx, NTT4x30Avx};
#[cfg(feature = "enable-rayon")]
use super::{FFT64AvxRayon, NTT4x30AvxRayon};
use poulpy_core::{
    impl_gglwe_product_digits_strided_reference_full, impl_glwe_tensoring_reference_full,
    layouts::{GGLWEInfos, prepared::GGLWEPreparedBackendRef},
    reference::keyswitching::GGLWEProductDigitsStridedReference,
};
use poulpy_cpu_portable::kernels::{
    ntt4x30::{
        NttDFTExecute,
        fused::{
            Fold, gadget_product, gadget_product_tmp_bytes, gglwe_product_fused, gglwe_products_batch_size, gglwe_products_sum,
            gglwe_products_sum_tmp_bytes,
        },
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
    },
    znx::ZnxAutomorphism,
};
use poulpy_hal::{
    execution::SerialTaskExecutor,
    layouts::{Module, Ring, ScratchArena, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef},
    oep::HalVecZnxDftImpl,
};
use std::mem::size_of;

use crate::hal_impl::take_host_typed;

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
        _pmat_rows: usize,
        _pmat_cols_in: usize,
        _pmat_cols_out: usize,
        _pmat_size: usize,
    ) -> usize {
        gadget_product_tmp_bytes(a_cols, a_size, dsize, 1)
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
        let _ = module;
        let words = gadget_product_tmp_bytes(a.cols(), a.size(), dsize, 1) / size_of::<u64>();
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), words);
        let size = res.size();
        gadget_product::<NTT4x30Avx, SerialTaskExecutor, Rg, Self>(res, size, a, dsize, product_limbs, pmat, &Fold::NONE, tmp);
    }

    fn gglwe_product_fused_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        module.gglwe_product_fused_tmp_bytes_reference(res_size, product_size, a_size, key_infos)
    }

    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>],
        automorphism: Option<&<Self as HalVecZnxDftImpl<Rg>>::AutomorphismPlan>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        gglwe_product_fused::<NTT4x30Avx, SerialTaskExecutor, Rg, Self>(
            module,
            res,
            product_size,
            a,
            key,
            term_count,
            addends,
            automorphism,
            accumulate,
            scratch,
            1,
        );
    }

    fn gglwe_products_batch_size<K: GGLWEInfos>(key_infos: &K) -> usize {
        gglwe_products_batch_size(key_infos)
    }

    fn gglwe_products_sum_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        gglwe_products_sum_tmp_bytes::<Rg, Self, K>(module, res_size, product_size, a_size, key_infos)
    }

    fn gglwe_products_sum(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        product_size: usize,
        a: &[&VecZnxDftBackendRef<'_, Self, Rg>],
        keys: &[&GGLWEPreparedBackendRef<'_, Self, Rg>],
        term_count: usize,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        gglwe_products_sum::<NTT4x30Avx, SerialTaskExecutor, Rg, Self>(
            module,
            res,
            product_size,
            a,
            keys,
            term_count,
            accumulate,
            scratch,
            1,
        );
    }

    ::poulpy_core::impl_gglwe_product_digits_strided_reference!(Rg, without_fused);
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
