#[macro_export]
macro_rules! hal_impl_cnv {
    ($defaults:ident, $ring:ty) => {
        fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
            <Self as $defaults<$ring>>::cnv_pvec_left_prepare_tmp_bytes_default(module, res_size, a_size)
        }

        fn cnv_pvec_left_prepare(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::CnvPVecLBackendMut<'_, Self, $ring>,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $defaults<$ring>>::cnv_pvec_left_prepare_default(module, res, a, &mut scratch);
        }

        fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
            <Self as $defaults<$ring>>::cnv_pvec_right_prepare_tmp_bytes_default(module, res_size, a_size)
        }

        fn cnv_pvec_right_prepare(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::CnvPVecRBackendMut<'_, Self, $ring>,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $defaults<$ring>>::cnv_pvec_right_prepare_default(module, res, a, &mut scratch);
        }

        fn cnv_apply_dft_tmp_bytes(
            module: &Module<Self>,
            cnv_offset: usize,
            res_size: usize,
            a_size: usize,
            b_size: usize,
        ) -> usize {
            <Self as $defaults<$ring>>::cnv_apply_dft_tmp_bytes_default(module, cnv_offset, res_size, a_size, b_size)
        }

        fn cnv_by_const_apply_tmp_bytes(
            module: &Module<Self>,
            cnv_offset: usize,
            res_size: usize,
            a_size: usize,
            b_size: usize,
        ) -> usize {
            <Self as $defaults<$ring>>::cnv_by_const_apply_tmp_bytes_default(module, cnv_offset, res_size, a_size, b_size)
        }

        #[allow(clippy::too_many_arguments)]
        fn cnv_by_const_apply(
            module: &Module<Self>,
            cols: usize,
            cnv_offset: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    let mut scratch = scratch.borrow();
                    <Self as $defaults<$ring>>::cnv_by_const_apply_default(
                        module,
                        cnv_offset,
                        &mut res,
                        res_col,
                        a,
                        a_col,
                        b,
                        b_col,
                        &mut scratch,
                    );
                },
            );
        }

        fn cnv_by_const_apply_add_tmp_bytes(
            module: &Module<Self>,
            cnv_offset: usize,
            res_size: usize,
            a_size: usize,
            b_size: usize,
        ) -> usize {
            <Self as $defaults<$ring>>::cnv_by_const_apply_tmp_bytes_default(module, cnv_offset, res_size, a_size, b_size)
        }

        #[allow(clippy::too_many_arguments)]
        fn cnv_by_const_apply_add(
            module: &Module<Self>,
            cols: usize,
            cnv_offset: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    let mut scratch = scratch.borrow();
                    <Self as $defaults<$ring>>::cnv_by_const_apply_add_default(
                        module,
                        cnv_offset,
                        &mut res,
                        res_col,
                        a,
                        a_col,
                        b,
                        b_col,
                        &mut scratch,
                    );
                },
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn cnv_apply_dft(
            module: &Module<Self>,
            cols: usize,
            cnv_offset: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, $ring>,
            b_col: usize,
            b_step: usize,
            b_galois: i64,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::for_each_cnv_column(
                cols,
                (res_col, res.cols()),
                (a_col, a.cols()),
                (b_col, b_step, b.cols()),
                |[res_col, a_col, b_col]| {
                    let mut scratch = scratch.borrow();
                    <Self as $defaults<$ring>>::cnv_apply_dft_default(
                        module,
                        cnv_offset,
                        &mut res,
                        res_col,
                        a,
                        a_col,
                        b,
                        b_col,
                        b_galois,
                        &mut scratch,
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
            <Self as $defaults<$ring>>::cnv_apply_dft_tmp_bytes_default(module, cnv_offset, res_size, a_size, b_size)
        }

        #[allow(clippy::too_many_arguments)]
        fn cnv_apply_dft_add(
            module: &Module<Self>,
            cols: usize,
            cnv_offset: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, $ring>,
            b_col: usize,
            b_step: usize,
            b_galois: i64,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::for_each_cnv_column(
                cols,
                (res_col, res.cols()),
                (a_col, a.cols()),
                (b_col, b_step, b.cols()),
                |[res_col, a_col, b_col]| {
                    let mut scratch = scratch.borrow();
                    <Self as $defaults<$ring>>::cnv_apply_dft_add_default(
                        module,
                        cnv_offset,
                        &mut res,
                        res_col,
                        a,
                        a_col,
                        b,
                        b_col,
                        b_galois,
                        &mut scratch,
                    );
                },
            );
        }

        fn cnv_pairwise_apply_dft_tmp_bytes(
            module: &Module<Self>,
            cnv_offset: usize,
            res_size: usize,
            a_size: usize,
            b_size: usize,
        ) -> usize {
            <Self as $defaults<$ring>>::cnv_pairwise_apply_dft_tmp_bytes_default(module, cnv_offset, res_size, a_size, b_size)
        }

        #[allow(clippy::too_many_arguments)]
        fn cnv_pairwise_apply_dft(
            module: &Module<Self>,
            cnv_offset: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::CnvPVecLBackendRef<'_, Self, $ring>,
            b: &poulpy_hal::layouts::CnvPVecRBackendRef<'_, Self, $ring>,
            i: usize,
            j: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $defaults<$ring>>::cnv_pairwise_apply_dft_default(
                module,
                cnv_offset,
                &mut res,
                res_col,
                a,
                b,
                i,
                j,
                &mut scratch,
            );
        }

        fn cnv_pvec_self_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
            <Self as $defaults<$ring>>::cnv_pvec_self_prepare_tmp_bytes_default(module, res_size, a_size)
        }

        fn cnv_pvec_self_prepare(
            module: &Module<Self>,
            left: &mut poulpy_hal::layouts::CnvPVecLBackendMut<'_, Self, $ring>,
            right: &mut poulpy_hal::layouts::CnvPVecRBackendMut<'_, Self, $ring>,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $defaults<$ring>>::cnv_pvec_self_prepare_default(module, left, right, a, &mut scratch);
        }
    };
}
