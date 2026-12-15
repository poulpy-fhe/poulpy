//! Rayon-scheduled wrapper for the AVX2 NTT4x30 backend.

use std::mem::size_of;

use poulpy_cpu_rayon::RayonTaskExecutor;
use poulpy_hal::layouts::{
    ConjugateInvariant, DataView, DataViewMut, Module, ScratchArena, Standard, VecZnxDft, VecZnxDftBackendMut,
    VecZnxDftBackendRef, VmpPMat, VmpPMatBackendRef,
};

use super::{NTT4x30Avx, NTT4x30AvxRayon, convolution, vec_znx_dft, vmp};

poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, Standard, drivers, diagonal);
poulpy_cpu_rayon::impl_packed_ntt4x30_base!(NTT4x30Avx, ConjugateInvariant, drivers, diagonal);

/// The drivers bound by [`poulpy_cpu_rayon::impl_packed_ntt4x30_base!`], under the names and arguments of `PackedNtt4x30Base`.
#[allow(clippy::too_many_arguments)]
mod drivers {
    use poulpy_cpu_portable::kernels::ntt4x30::{
        NttDFTExecute,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
        vec_znx_dft::NttMetaHandle,
    };
    use poulpy_cpu_rayon::ntt4x30::PackedWord;
    use poulpy_hal::{
        execution::TaskExecutor,
        layouts::{
            CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, HostDataMut, HostDataRef, Module,
            Ring, VecZnxBackendRef, VecZnxDftBackendMut,
        },
    };

    use super::{NTT4x30Avx, convolution, vec_znx_dft};
    use super::super::{dot,split};
    pub(super) use super::super::dot::diagonal;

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
        if matches!(n,65536|131072) && let Some(s)=src {
            assert_eq!(s.len(),n);
            assert!(dst.len()>=4*n);
            return poulpy_cpu_portable::kernels::with_thread_buffer(4*n,|tmp|{
                split::forward_ring::<R>(s,tmp);
                // SAFETY: exactly 4*n words, stride one.
                unsafe {split::pack(dst.as_mut_ptr(),tmp,n,1)};
            });
        }
        vec_znx_dft::dft_limb(module, n, dst, src)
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
        if matches!(n,65536|131072) {
            assert_eq!(src.len(),4*n);
            split::inverse_ring::<R>(src,tmp);
            return split::reconstruct::<true>(tmp,&mut dst[..n]);
        }
        vec_znx_dft::idft_limb(module, n, dst, src, tmp)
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
        if matches!(n,65536|131072) {
            assert_eq!(slot.len(),4*n);
            split::inverse_ring::<R>(slot,tmp);
            return split::reconstruct::<true>(tmp,bytemuck::cast_slice_mut(slot));
        }
        vec_znx_dft::idft_compact_limb(module, n, slot, tmp)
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
        convolution::cnv_pvec_left_prepare::<BE, E, R>(module, res, a, tmp, |n, dst, src| {
            vec_znx_dft::dft_limb_wide(base, n, dst, src)
        })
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
        convolution::cnv_pvec_right_prepare::<BE, E, R>(module, res, a, tmp, |n, dst, src| {
            vec_znx_dft::dft_limb_wide(base, n, dst, src)
        })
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
        convolution::cnv_pvec_self_prepare::<BE, E, R>(module, left, right, a, tmp, |n, dst, src| {
            vec_znx_dft::dft_limb_wide(base, n, dst, src)
        })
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
        if b_galois==1 && dot::try_dense::<R,BE,E,false>(module,cnv_offset,res,res_col,a,a_col,a_col,b,b_col,b_col) {return;}
        unsafe {
            convolution::cnv_apply_dft::<BE, E, R>(
                module,
                base.get_bbc_meta(),
                cnv_offset,
                res,
                res_col,
                a,
                a_col,
                b,
                b_col,
                b_galois,
            )
        }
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
        unsafe {
            convolution::cnv_apply_dft_add::<BE, E, R>(
                module,
                base.get_bbc_meta(),
                cnv_offset,
                res,
                res_col,
                a,
                a_col,
                b,
                b_col,
                b_galois,
            )
        }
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
        if i!=j && dot::try_dense::<R,BE,E,true>(module,cnv_offset,res,res_col,a,i,j,b,i,j) {return;}
        unsafe {
            convolution::cnv_pairwise_apply_dft::<BE, E, R>(module, base.get_bbc_meta(), cnv_offset, res, res_col, a, b, i, j)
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
                if matches!(res.n(),65536|131072) && a.n()==res.n() && pmat.n()==res.n()
                    && res.cols()==2 && pmat.cols_out()==2 && pmat.cols_in()==1 && a.cols()==1 {
                    macro_rules! product {
                        ($tile:expr)=>{super::center::apply::<RayonTaskExecutor,$tile>(
                            res.n(),pmat.rows(),dsize,a.size(),pmat.size(),res.size(),product_limbs,
                            bytemuck::cast_slice(a.data()),bytemuck::cast_slice(pmat.data()),bytemuck::cast_slice_mut(res.data_mut())
                        )}
                    }
                    if match pmat.rows(){7=>product!(6),5=>product!(4),_=>product!(2)} {return;}
                }
                let metadata_bytes = 4 * dsize * size_of::<u64>();
                let per_worker =
                    vmp::vmp_apply_digits_strided_tmp_bytes_avx(a.cols(), a.size(), dsize, pmat.rows(), pmat.cols_in(), 1)
                        - metadata_bytes;
                let workers = poulpy_cpu_rayon::workers_within(
                    <Self as poulpy_hal::execution::ScratchWorkers>::VMP,
                    per_worker,
                    scratch.available().saturating_sub(metadata_bytes),
                );
                let bytes = metadata_bytes + workers * per_worker;
                let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
                let res_shape = res.shape();
                vmp::vmp_apply_dft_to_dft_digits_strided_avx::<$ring, RayonTaskExecutor>(
                    module.reinterpret(),
                    &mut VecZnxDft::from_shape(&mut **res.data_mut(), res_shape),
                    &VecZnxDft::from_shape(&**a.data(), a.shape()),
                    dsize,
                    product_limbs,
                    &VmpPMat::from_data(
                        &**pmat.data(),
                        pmat.n(),
                        pmat.rows(),
                        pmat.cols_in(),
                        pmat.cols_out(),
                        pmat.size(),
                        pmat.hint(),
                    ),
                    tmp,
                );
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
