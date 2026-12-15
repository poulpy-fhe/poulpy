//! Rayon-scheduled wrapper for the AVX2 NTT4x30 backend.

use poulpy_cpu_rayon::RayonTaskExecutor;
use poulpy_hal::layouts::{
    ConjugateInvariant, Module, ScratchArena, Standard, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMatBackendRef,
};

use super::{NTT4x30Avx, NTT4x30AvxRayon, convolution, vec_znx_dft, vmp};

poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, Standard, drivers, cnv_apply_dft_sum);
poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, ConjugateInvariant, drivers, cnv_apply_dft_sum);

/// The drivers bound by [`poulpy_cpu_rayon::impl_packed_ntt4x30_base!`], under the names and arguments of `PackedNtt4x30Base`.
#[allow(clippy::too_many_arguments)]
mod drivers {
    use poulpy_cpu_portable::kernels::ntt4x30::{
        NttDFTExecute,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
    };
    use poulpy_cpu_rayon::ntt4x30::PackedWord;
    use poulpy_hal::{
        execution::TaskExecutor,
        layouts::{
            CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, HostDataMut, HostDataRef, Module,
            Ring, VecZnxBackendRef, VecZnxDftBackendMut,
        },
    };

    /// The fused dot product takes every sum.
    pub(super) fn cnv_apply_dft_sum<R: Ring, BE: PackedWord, E: TaskExecutor>(
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, R>,
        col: usize,
        terms: &[poulpy_hal::layouts::CnvDftAccTerm<'_, BE, R>],
    ) -> bool
    where
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        dot::cnv_apply_dft_sum::<R, BE, E>(offset, res, col, terms);
        true
    }
    use super::super::{dot, split};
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
        let _ = module;
        vec_znx_dft::dft_limb::<R>(n, dst, src)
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
        let _ = module;
        split::idft_limb::<R>(n, dst, src, tmp)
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
        let _ = module;
        split::idft_limb_compact::<R>(n, slot, tmp)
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
        let _ = base;
        convolution::cnv_pvec_left_prepare::<BE, E, R>(module, res, a, tmp)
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
        let _ = base;
        convolution::cnv_pvec_right_prepare::<BE, E, R>(module, res, a, tmp)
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
        let _ = base;
        convolution::cnv_pvec_self_prepare::<BE, E, R>(module, left, right, a, tmp)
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
        dot::convolve::<R, BE, E, false, false>(module, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois);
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
        dot::convolve::<R, BE, E, false, true>(module, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois);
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
            dot::convolve::<R, BE, E, true, false>(module, cnv_offset, res, res_col, a, i, j, b, i, j, 1)
        } else {
            dot::convolve::<R, BE, E, false, false>(module, cnv_offset, res, res_col, a, i, i, b, i, i, 1)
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
                pmat_rows: usize,
                pmat_cols_in: usize,
                _pmat_cols_out: usize,
                _pmat_size: usize,
            ) -> usize {
                vmp::vmp_apply_digits_strided_tmp_bytes_avx(
                    a_cols,
                    a_size,
                    dsize,
                    pmat_rows,
                    pmat_cols_in,
                    poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::VMP),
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
                let _ = (module, scratch);
                super::center::gadget_product::<RayonTaskExecutor, $ring, Self>(res, a, dsize, product_limbs, pmat);
            }

            ::poulpy_core::impl_gglwe_product_digits_strided_reference!($ring);
        }
    };
}

impl_digits_strided!(Standard);
impl_digits_strided!(ConjugateInvariant);

impl poulpy_hal::execution::ScratchWorkers for NTT4x30AvxRayon {
    const PREPARE: usize = 6;
    const APPLY: usize = 8;
    const VMP: usize = 8;
    const IDFT: usize = 8;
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
