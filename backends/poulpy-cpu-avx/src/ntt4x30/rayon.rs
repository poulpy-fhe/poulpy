//! Rayon-scheduled wrapper for the AVX2 NTT4x30 backend.

use std::mem::size_of;

use poulpy_cpu_portable::kernels::ntt4x30::fused;
use poulpy_cpu_rayon::{NTT4x30PortableRayon, RayonTaskExecutor};
use poulpy_hal::{
    execution::ScratchWorkers,
    layouts::{ConjugateInvariant, Module, ScratchArena, Standard, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef},
};

use super::{NTT4x30Avx, NTT4x30AvxRayon, convolution, vec_znx_dft, vmp};
use crate::hal_impl::take_host_typed;

poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, Standard, drivers, cnv_apply_dft_sum);
poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, ConjugateInvariant, drivers, cnv_apply_dft_sum);

/// The drivers bound by [`poulpy_cpu_rayon::impl_packed_ntt4x30_base!`], under the names and arguments of `PackedNtt4x30Base`.
#[allow(clippy::too_many_arguments)]
mod drivers {
    use poulpy_cpu_portable::kernels::ntt4x30::{
        NttDFTExecute, fused,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
    };
    use poulpy_cpu_rayon::ntt4x30::PackedWord;
    use poulpy_hal::{
        execution::TaskExecutor,
        layouts::{
            CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, HostDataMut,
            HostDataRef, Module, Ring, VecZnxBackendRef, VecZnxDftBackendMut,
        },
    };

    use super::super::split_tables;
    use super::{NTT4x30Avx, convolution, vec_znx_dft};

    pub(super) use super::convolution::cnv_pvec_prepare_tmp_bytes;
    pub(super) use super::vec_znx_dft::{
        vec_znx_dft_add, vec_znx_dft_add_assign, vec_znx_dft_automorphism_add, vec_znx_dft_copy, vec_znx_dft_sub,
        vec_znx_dft_sub_assign, vec_znx_dft_sub_negate_assign,
    };
    pub(super) use super::vmp::{
        vmp_apply_dft_to_dft_add_avx as vmp_apply_dft_to_dft_add, vmp_apply_dft_to_dft_avx as vmp_apply_dft_to_dft,
        vmp_apply_tmp_bytes_avx as vmp_apply_tmp_bytes,
    };

    /// A limb takes four `u64` per coefficient while it is transformed.
    pub(super) fn idft_tmp_words(n: usize) -> usize {
        4 * n
    }

    /// The convolution applies take no staging scratch.
    pub(super) fn cnv_apply_tmp_words(_res_size: usize) -> usize {
        0
    }

    // `E` is part of the binding contract: the interleaved limb is transformed as one task.
    #[allow(clippy::extra_unused_type_parameters)]
    pub(super) fn dft_limb<R: Ring, E: TaskExecutor>(module: &Module<NTT4x30Avx>, n: usize, dst: &mut [u32], src: Option<&[i64]>)
    where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
    {
        vec_znx_dft::dft_limb::<R>(module, n, dst, src)
    }

    // `E` is part of the binding contract: the interleaved limb is transformed as one task.
    #[allow(clippy::extra_unused_type_parameters)]
    pub(super) fn idft_limb<R: Ring, E: TaskExecutor>(
        module: &Module<NTT4x30Avx>,
        n: usize,
        dst: &mut [i128],
        src: &[u32],
        tmp: &mut [u64],
    ) where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
    {
        fused::idft_limb::<NTT4x30Avx, R>(split_tables(module), n, dst, src, tmp)
    }

    // `E` is part of the binding contract: the interleaved limb is transformed as one task.
    #[allow(clippy::extra_unused_type_parameters)]
    pub(super) fn idft_limb_compact<R: Ring, E: TaskExecutor>(
        module: &Module<NTT4x30Avx>,
        n: usize,
        slot: &mut [u32],
        tmp: &mut [u64],
    ) where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
    {
        fused::idft_limb_compact::<NTT4x30Avx, R>(split_tables(module), n, slot, tmp)
    }

    pub(super) fn cnv_pvec_left_prepare<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        res: &mut CnvPVecLBackendMut<'_, BE, R>,
        a: &VecZnxBackendRef<'_, BE, R>,
        tmp: &mut [u64],
    ) where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        convolution::cnv_pvec_left_prepare::<BE, E, R>(base, module, res, a, tmp)
    }

    pub(super) fn cnv_pvec_right_prepare<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        res: &mut CnvPVecRBackendMut<'_, BE, R>,
        a: &VecZnxBackendRef<'_, BE, R>,
        tmp: &mut [u64],
    ) where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        convolution::cnv_pvec_right_prepare::<BE, E, R>(base, module, res, a, tmp)
    }

    pub(super) fn cnv_pvec_self_prepare<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        left: &mut CnvPVecLBackendMut<'_, BE, R>,
        right: &mut CnvPVecRBackendMut<'_, BE, R>,
        a: &VecZnxBackendRef<'_, BE, R>,
        tmp: &mut [u64],
    ) where
        NTT4x30Avx: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        convolution::cnv_pvec_self_prepare::<BE, E, R>(base, module, left, right, a, tmp)
    }

    /// The fused sum of convolutions, which takes every sum.
    pub(super) fn cnv_apply_dft_sum<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, R>,
        res_col: usize,
        terms: &[CnvDftAccTerm<'_, BE, R>],
        _tmp: &mut [u32],
    ) where
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let _ = base;
        fused::cnv_apply_dft_sum::<NTT4x30Avx, R, BE, E>(module, cnv_offset, res, res_col, terms);
    }

    pub(super) fn cnv_apply_dft<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, R>,
        b_col: usize,
        b_galois: i64,
        _tmp: &mut [u32],
    ) where
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let _ = base;
        fused::convolve::<NTT4x30Avx, R, BE, E, false, false>(
            module, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois,
        );
    }

    pub(super) fn cnv_apply_dft_add<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, R>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, R>,
        b_col: usize,
        b_galois: i64,
        _tmp: &mut [u32],
    ) where
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let _ = base;
        fused::convolve::<NTT4x30Avx, R, BE, E, false, true>(
            module, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois,
        );
    }

    pub(super) fn cnv_pairwise_apply_dft<R: Ring, BE: PackedWord, E: TaskExecutor>(
        base: &Module<NTT4x30Avx>,
        module: &Module<BE>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, R>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, R>,
        b: &CnvPVecRBackendRef<'_, BE, R>,
        i: usize,
        j: usize,
        _tmp: &mut [u32],
    ) where
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let _ = base;
        if i != j {
            fused::convolve::<NTT4x30Avx, R, BE, E, true, false>(module, cnv_offset, res, res_col, a, i, j, b, i, j, 1)
        } else {
            fused::convolve::<NTT4x30Avx, R, BE, E, false, false>(module, cnv_offset, res, res_col, a, i, i, b, i, i, 1)
        }
    }
}

mod backend {
    use poulpy_cpu_portable::kernels::znx::ZnxAutomorphismRotate;
    use poulpy_hal::layouts::Standard;

    use super::{NTT4x30Avx, NTT4x30AvxRayon};

    poulpy_cpu_rayon::impl_ntt4x30_rayon_backend!(NTT4x30AvxRayon, NTT4x30Avx);

    unsafe impl poulpy_hal::oep::HalVecZnxMonomialImpl for NTT4x30AvxRayon {
        poulpy_cpu_portable::hal_impl_vec_znx_monomial!();
    }

    unsafe impl poulpy_hal::oep::HalVecZnxCIImpl for NTT4x30AvxRayon {
        poulpy_cpu_portable::hal_impl_vec_znx_ci!();
    }

    unsafe impl poulpy_hal::oep::HalScalarZnxCIImpl for NTT4x30AvxRayon {}

    impl ZnxAutomorphismRotate<Standard> for NTT4x30AvxRayon {
        #[inline(always)]
        fn znx_automorphism_rotate(p: i64, k: i64, res: &mut [i64], a: &[i64]) {
            <NTT4x30Avx as ZnxAutomorphismRotate<Standard>>::znx_automorphism_rotate(p, k, res, a)
        }
    }
}

/// Interleaved-digit product of the Rayon backend over one ring, on per-worker scratch.
macro_rules! impl_digits_strided {
    ($ring:ty) => {
        unsafe impl poulpy_core::oep::GGLWEProductDigitsStridedImpl<$ring> for NTT4x30AvxRayon {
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
                fused::gadget_product_tmp_bytes(
                    a_cols,
                    a_size,
                    dsize,
                    poulpy_cpu_rayon::workers(<Self as ScratchWorkers>::VMP),
                )
            }

            fn gglwe_product_digits_strided(
                module: &Module<Self>,
                res: &mut VecZnxDftBackendMut<'_, Self, $ring>,
                a: &VecZnxDftBackendRef<'_, Self, $ring>,
                dsize: usize,
                product_limbs: usize,
                pmat: &VmpPMatBackendRef<'_, Self, $ring>,
                scratch: &mut ScratchArena<'_, Self>,
            ) {
                let _ = module;
                let digits = fused::gadget_product_tmp_bytes(a.cols(), a.size(), dsize, 0);
                let per_worker = fused::gadget_product_tmp_bytes(a.cols(), a.size(), dsize, 1) - digits;
                let workers = poulpy_cpu_rayon::workers_within(
                    <Self as ScratchWorkers>::VMP,
                    per_worker,
                    scratch.available().saturating_sub(digits),
                );
                let words = fused::gadget_product_tmp_bytes(a.cols(), a.size(), dsize, workers) / size_of::<u64>();
                let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), words);
                let size = res.size();
                fused::gadget_product::<NTT4x30Avx, RayonTaskExecutor, $ring, Self>(
                    res,
                    size,
                    a,
                    dsize,
                    product_limbs,
                    pmat,
                    &fused::Fold::NONE,
                    tmp,
                );
            }

            fn gglwe_product_fused_tmp_bytes<K>(
                module: &Module<Self>,
                res_size: usize,
                product_size: usize,
                a_size: usize,
                key_infos: &K,
            ) -> usize
            where
                K: poulpy_core::layouts::GGLWEInfos,
            {
                <Module<Self> as poulpy_core::reference::keyswitching::GGLWEProductDigitsStridedReference<Self, $ring>>::gglwe_product_fused_tmp_bytes_reference(
                    module,
                    res_size,
                    product_size,
                    a_size,
                    key_infos,
                )
            }

            fn gglwe_product_fused(
                module: &Module<Self>,
                res: &mut VecZnxDftBackendMut<'_, Self, $ring>,
                product_size: usize,
                a: &VecZnxDftBackendRef<'_, Self, $ring>,
                key: &poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
                term_count: usize,
                addends: &[Option<(&VecZnxDftBackendRef<'_, Self, $ring>, usize)>],
                automorphism: Option<&<Self as poulpy_hal::oep::HalVecZnxDftImpl<$ring>>::AutomorphismPlan>,
                accumulate: bool,
                scratch: &mut ScratchArena<'_, Self>,
            ) {
                fused::gglwe_product_fused::<NTT4x30Avx, RayonTaskExecutor, $ring, Self>(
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
                    <Self as ScratchWorkers>::VMP,
                );
            }

            fn gglwe_products_batch_size<K: poulpy_core::layouts::GGLWEInfos>(key_infos: &K) -> usize {
                fused::gglwe_products_batch_size(key_infos)
            }

            fn gglwe_products_sum_tmp_bytes<K>(
                module: &Module<Self>,
                res_size: usize,
                product_size: usize,
                a_size: usize,
                key_infos: &K,
            ) -> usize
            where
                K: poulpy_core::layouts::GGLWEInfos,
            {
                fused::gglwe_products_sum_tmp_bytes::<$ring, Self, K>(module, res_size, product_size, a_size, key_infos)
            }

            fn gglwe_products_sum(
                module: &Module<Self>,
                res: &mut VecZnxDftBackendMut<'_, Self, $ring>,
                product_size: usize,
                a: &[&VecZnxDftBackendRef<'_, Self, $ring>],
                keys: &[&poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>],
                term_count: usize,
                accumulate: bool,
                scratch: &mut ScratchArena<'_, Self>,
            ) {
                fused::gglwe_products_sum::<NTT4x30Avx, RayonTaskExecutor, $ring, Self>(
                    module,
                    res,
                    product_size,
                    a,
                    keys,
                    term_count,
                    accumulate,
                    scratch,
                    <Self as ScratchWorkers>::VMP,
                );
            }

            ::poulpy_core::impl_gglwe_product_digits_strided_reference!($ring, without_fused);
        }
    };
}

impl_digits_strided!(Standard);
impl_digits_strided!(ConjugateInvariant);

/// The caps of [`NTT4x30PortableRayon`], so that the pool sets the workers at run time as it does there.
impl ScratchWorkers for NTT4x30AvxRayon {
    const PREPARE: usize = <NTT4x30PortableRayon as ScratchWorkers>::PREPARE;
    const APPLY: usize = <NTT4x30PortableRayon as ScratchWorkers>::APPLY;
    const VMP: usize = <NTT4x30PortableRayon as ScratchWorkers>::VMP;
    const IDFT: usize = <NTT4x30PortableRayon as ScratchWorkers>::IDFT;
}

impl poulpy_cpu_rayon::RayonTuning for NTT4x30AvxRayon {
    const COEFF_MIN_LEN: usize = 1 << 15;
    const COEFF_MIN_TASK: usize = 1 << 13;
    const NORMALIZE_MIN_TASK: usize = 1 << 12;
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        layouts::{Module, Standard},
        test_suite::convolution::test_convolution_by_const,
    };

    use super::NTT4x30AvxRayon;

    #[test]
    fn convolution_by_const() {
        test_convolution_by_const::<_, _, Standard>(&Module::<NTT4x30AvxRayon>::new(1 << 8), 1 << 8, 50);
    }
}
