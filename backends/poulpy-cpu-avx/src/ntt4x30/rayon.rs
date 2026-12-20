//! Rayon-scheduled wrapper for the AVX2 NTT4x30 backend.

use poulpy_core::oep::GGLWEProductDigitsStridedImpl;
use poulpy_cpu_portable::impl_ntt4x30_gadget_product;
use poulpy_cpu_rayon::{NTT4x30PortableRayon, RayonTaskExecutor};
use poulpy_hal::{
    execution::ScratchWorkers,
    layouts::{ConjugateInvariant, Standard},
};

use super::{NTT4x30Avx, NTT4x30AvxRayon, convolution, vec_znx_dft, vmp};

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

// SAFETY: the serial kernels and shared checks run over disjoint blocks of coefficients
// and worker scratch, joined by RayonTaskExecutor before the call returns.
unsafe impl GGLWEProductDigitsStridedImpl<Standard> for NTT4x30AvxRayon {
    impl_ntt4x30_gadget_product!(Standard, NTT4x30Avx, RayonTaskExecutor, <Self as ScratchWorkers>::VMP);
}

// SAFETY: the same partition applies to packed residues of the conjugate-invariant ring.
unsafe impl GGLWEProductDigitsStridedImpl<ConjugateInvariant> for NTT4x30AvxRayon {
    impl_ntt4x30_gadget_product!(
        ConjugateInvariant,
        NTT4x30Avx,
        RayonTaskExecutor,
        <Self as ScratchWorkers>::VMP
    );
}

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
