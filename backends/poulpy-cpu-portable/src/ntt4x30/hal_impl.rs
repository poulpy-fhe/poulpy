//! HAL extension points of [`NTT4x30Portable`] on the packed transform domain.

use std::mem::size_of;

use poulpy_hal::{
    execution::SerialTaskExecutor,
    layouts::{
        DataView, DataViewMut, MatZnxBackendRef, Module, Ring, RoundingWitness, ScalarZnxBackendRef, ScratchArena,
        SvpPPolBackendMut, SvpPPolBackendRef, VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
        VmpPMatBackendMut, VmpPMatBackendRef,
    },
    oep::{HalCnvImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVmpImpl, check_idft_normalize},
};

use super::NTT4x30Portable;
use crate::kernels::{
    ntt4x30::{
        NttDFTExecute,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
    },
    znx::ZnxAutomorphism,
};

pub(super) use crate::hal_defaults::take_host_typed;

unsafe impl<Rg: Ring> HalVmpImpl<Rg> for NTT4x30Portable
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, _rows: usize, _cols_in: usize, _cols_out: usize, _size: usize) -> usize {
        super::vmp::vmp_pmat_prepare_tmp_bytes(module.n())
    }

    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::vmp::vmp_pmat_prepare_tmp_bytes(res.n());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::vmp::vmp_pmat_prepare(module, res, a, tmp);
    }

    fn vmp_apply_dft_to_dft_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        _b_cols_out: usize,
        _b_size: usize,
    ) -> usize {
        super::vmp::vmp_apply_tmp_bytes(a_size, b_rows, b_cols_in)
    }

    fn vmp_apply_dft_to_dft(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::vmp::vmp_apply_tmp_bytes(a.size(), b.rows(), b.cols_in());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::vmp::vmp_apply_dft_to_dft::<Rg, SerialTaskExecutor>(res, a, b, limb_offset, tmp);
    }

    fn vmp_apply_dft_to_dft_add_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        _b_cols_out: usize,
        _b_size: usize,
    ) -> usize {
        super::vmp::vmp_apply_tmp_bytes(a_size, b_rows, b_cols_in)
    }

    fn vmp_apply_dft_to_dft_add(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::vmp::vmp_apply_tmp_bytes(a.size(), b.rows(), b.cols_in());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::vmp::vmp_apply_dft_to_dft_add::<Rg, SerialTaskExecutor>(res, a, b, limb_offset, tmp);
    }

    fn vmp_extract_selected_rows(
        _module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    ) {
        super::vmp::vmp_extract_selected_rows(res, a, first_row, row_step)
    }

    fn vmp_zero(_module: &Module<Self>, res: &mut VmpPMatBackendMut<'_, Self, Rg>) {
        res.data_mut().fill(Default::default());
    }
}

unsafe impl<Rg: Ring> HalCnvImpl<Rg> for NTT4x30Portable
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        super::convolution::cnv_pvec_prepare_tmp_bytes(module.n())
    }

    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut poulpy_hal::layouts::CnvPVecLBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::convolution::cnv_pvec_prepare_tmp_bytes(res.n());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::convolution::cnv_pvec_left_prepare::<_, SerialTaskExecutor, Rg>(module, res, a, tmp, |n, dst, src, prepared| {
            super::vec_znx_dft::dft_limb_scaled::<Rg, poulpy_hal::execution::SerialTaskExecutor>(module, n, dst, src, prepared)
        });
    }

    fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        super::convolution::cnv_pvec_prepare_tmp_bytes(module.n())
    }

    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut poulpy_hal::layouts::CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::convolution::cnv_pvec_prepare_tmp_bytes(res.n());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::convolution::cnv_pvec_right_prepare::<_, SerialTaskExecutor, Rg>(module, res, a, tmp, |n, dst, src, prepared| {
            super::vec_znx_dft::dft_limb_scaled::<Rg, poulpy_hal::execution::SerialTaskExecutor>(module, n, dst, src, prepared)
        });
    }

    fn cnv_apply_dft_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        super::convolution::cnv_apply_dft_tmp_bytes(res_size)
    }

    fn cnv_by_const_apply_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        _res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        let _ = (module, cnv_offset);
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let _ = (module, scratch);
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            crate::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_portable::<Self, SerialTaskExecutor, Rg>(
                cnv_offset,
                res,
                res_col,
                a,
                a_col,
                b,
                b_col,
                &mut [],
            );
        });
    }

    fn cnv_by_const_apply_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        Self::cnv_by_const_apply_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let _ = (module, scratch);
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            crate::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_add_portable::<Self, SerialTaskExecutor, Rg>(
                cnv_offset,
                res,
                res_col,
                a,
                a_col,
                b,
                b_col,
                &mut [],
            );
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_cnv_column(
            cols,
            (res_col, res.cols()),
            (a_col, a.cols()),
            (b_col, b_step, b.cols()),
            |[res_col, a_col, b_col]| {
                let (tmp, _) = take_host_typed::<Self, u32>(scratch.borrow(), super::convolution::apply_tmp_words(res.size()));
                super::convolution::cnv_apply_dft::<_, SerialTaskExecutor, Rg>(
                    module, cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, tmp,
                );
            },
        );
    }

    fn cnv_apply_dft_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        Self::cnv_apply_dft_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_cnv_column(
            cols,
            (res_col, res.cols()),
            (a_col, a.cols()),
            (b_col, b_step, b.cols()),
            |[res_col, a_col, b_col]| {
                let (tmp, _) = take_host_typed::<Self, u32>(scratch.borrow(), super::convolution::apply_tmp_words(res.size()));
                super::convolution::cnv_apply_dft_add::<_, SerialTaskExecutor, Rg>(
                    module, cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, tmp,
                );
            },
        );
    }

    fn cnv_apply_dft_sum_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        super::convolution::cnv_apply_dft_tmp_bytes(res_size)
    }

    fn cnv_apply_dft_sum(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        terms: &mut [poulpy_hal::layouts::CnvDftAccTerm<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::cnv_apply_dft_sum_each(cols, res, res_col, terms, scratch, |res, res_col, terms, scratch| {
            let (tmp, _) = take_host_typed::<Self, u32>(scratch.borrow(), super::convolution::apply_tmp_words(res.size()));
            super::convolution::cnv_apply_dft_sum::<_, SerialTaskExecutor, Rg>(module, cnv_offset, res, res_col, terms, tmp);
        });
    }

    fn cnv_pairwise_apply_dft_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        res_size: usize,
        _a_size: usize,
        _b_size: usize,
    ) -> usize {
        super::convolution::cnv_apply_dft_tmp_bytes(res_size)
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_pairwise_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let (tmp, _) = take_host_typed::<Self, u32>(scratch.borrow(), super::convolution::apply_tmp_words(res.size()));
        super::convolution::cnv_pairwise_apply_dft::<_, SerialTaskExecutor, Rg>(
            module, cnv_offset, res, res_col, a, b, i, j, tmp,
        );
    }

    fn cnv_pvec_self_prepare_tmp_bytes(module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        super::convolution::cnv_pvec_prepare_tmp_bytes(module.n())
    }

    fn cnv_pvec_self_prepare(
        module: &Module<Self>,
        left: &mut poulpy_hal::layouts::CnvPVecLBackendMut<'_, Self, Rg>,
        right: &mut poulpy_hal::layouts::CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let bytes = super::convolution::cnv_pvec_prepare_tmp_bytes(left.n());
        let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::convolution::cnv_pvec_self_prepare::<_, SerialTaskExecutor, Rg>(
            module,
            left,
            right,
            a,
            tmp,
            |n, dst, src, prepared| {
                super::vec_znx_dft::dft_limb_scaled::<Rg, poulpy_hal::execution::SerialTaskExecutor>(
                    module, n, dst, src, prepared,
                )
            },
        );
    }
}

unsafe impl<Rg: Ring> HalSvpImpl<Rg> for NTT4x30Portable
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    fn svp_ppol_prepare(
        module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::svp::svp_ppol_prepare(module, res, res_col, a, a_col);
        });
    }

    fn svp_ppol_copy(
        _module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::svp::svp_ppol_copy(res, res_col, a, a_col);
        });
    }

    fn svp_apply_dft_tmp_bytes(_module: &Module<Self>, _b_size: usize) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let _ = scratch;
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                super::svp::svp_apply_dft(module, res, res_col, a, a_col, b, b_col);
            },
        );
    }

    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, a_step, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                super::svp::svp_apply_dft_to_dft(module, res, res_col, a, a_col, b, b_col);
            },
        );
    }

    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, a_step, a.cols())],
            |[res_col, a_col]| {
                super::svp::svp_apply_dft_to_dft_assign(module, res, res_col, a, a_col);
            },
        );
    }
}

unsafe impl<Rg: Ring> HalVecZnxDftImpl<Rg> for NTT4x30Portable
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    fn vec_znx_idft_normalize_tmp_bytes(module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        super::vec_znx_dft::idft_tmp_words(module.n()) * size_of::<u64>()
    }

    // The transform's scratch is free again when the carrying normalization runs.
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module, res_size, a_size).max(
            <Self as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(
                module,
                res_size,
                quotient_size,
                remainder_size,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, Rg>, std::ops::Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::vec_znx_idft_normalize_each(
            module,
            cols,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_col,
            a_base2k,
            addend,
            witnesses,
            scratch,
            |res, res_col, a, a_col, addend, witness, scratch| {
                check_idft_normalize::<Self, Rg>(
                    module,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    a,
                    a_col,
                    a_base2k,
                    addend,
                    witness.as_ref(),
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes,
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_carry_tmp_bytes,
                    scratch,
                );
                let n = a.n();
                let arena = scratch.borrow();
                let (tmp, _) = take_host_typed::<Self, u64>(arena, super::vec_znx_dft::idft_tmp_words(n));
                super::vec_znx_dft::idft_compact_in_place(module, a, a_col, tmp);
                let a_shape = a.shape();
                if let Some((add, add_col)) = addend {
                    let mut big: poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, Rg> =
                        poulpy_hal::layouts::VecZnxBig::from_shape(&mut **a.data_mut(), a_shape);
                    let mut big_ref = &mut big;
                    crate::kernels::ntt4x30::vec_znx_big::ntt4x30_vec_znx_big_add_small_assign_portable::<_, _, Self, Rg>(
                        &mut big_ref,
                        a_col,
                        &add,
                        add_col,
                    );
                }
                let big_ref: poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, Rg> =
                    poulpy_hal::layouts::VecZnxBig::from_shape(&**a.data(), a_shape);
                if let Some(witness) = witness {
                    return Self::vec_znx_big_normalize(
                        module,
                        1,
                        res,
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &big_ref,
                        a_base2k,
                        a_col,
                        &mut [witness],
                        scratch,
                    );
                }
                crate::kernels::vec_znx_big_normalize::vec_znx_big_normalize_portable::<Self, Rg>(
                    res, res_base2k, res_k, res_offset, res_col, &big_ref, a_base2k, a_col,
                );
            },
        );
    }

    fn vec_znx_dft_apply(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_apply(module, step, offset, res, res_col, a, a_col)
        });
    }

    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize {
        super::vec_znx_dft::vec_znx_idft_apply_tmp_bytes(module.n())
    }

    fn vec_znx_idft_apply(
        module: &Module<Self>,
        cols: usize,
        res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let bytes = super::vec_znx_dft::vec_znx_idft_apply_tmp_bytes(res.n());
            let (tmp, _) = take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
            super::vec_znx_dft::vec_znx_idft_apply(module, res, res_col, a, a_col, tmp);
        });
    }

    fn vec_znx_dft_add(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                super::vec_znx_dft::vec_znx_dft_add::<Rg, SerialTaskExecutor>(res, res_col, a, a_col, b, b_col)
            },
        );
    }

    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_add_assign::<Rg, SerialTaskExecutor>(res, res_col, a, a_col)
        });
    }

    fn vec_znx_dft_sub(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                super::vec_znx_dft::vec_znx_dft_sub::<Rg, SerialTaskExecutor>(res, res_col, a, a_col, b, b_col)
            },
        );
    }

    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_sub_assign::<Rg, SerialTaskExecutor>(res, res_col, a, a_col)
        });
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_sub_negate_assign::<Rg, SerialTaskExecutor>(res, res_col, a, a_col)
        });
    }

    fn vec_znx_dft_copy(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_copy::<Rg, SerialTaskExecutor>(step, offset, res, res_col, a, a_col)
        });
    }

    fn vec_znx_dft_zero(module: &Module<Self>, cols: usize, res: &mut VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
            super::vec_znx_dft::vec_znx_dft_zero(res, res_col)
        });
    }

    type AutomorphismPlan = crate::kernels::ntt4x30::vec_znx_dft::NttAutomorphismPlan<Rg>;

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan {
        let _ = module;
        <Self as NttDFTExecute<NttTable<Primes30, Rg>>>::ntt_automorphism_plan(n, p)
    }

    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_automorphism(plan, res, res_col, a, a_col)
        });
    }

    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_add_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let _ = scratch;
        let _ = module;
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            super::vec_znx_dft::vec_znx_dft_automorphism_add::<Rg, SerialTaskExecutor>(plan, res, res_col, a, a_col)
        });
    }
}
