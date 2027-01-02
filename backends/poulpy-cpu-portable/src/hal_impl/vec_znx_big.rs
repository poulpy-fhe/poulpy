/// HAL `VecZnxBig` methods other than full-width normalization.
/// Requires the [sampling implementations](crate::hal_impl_scalar_znx) for each enabled PRNG.
#[macro_export]
macro_rules! hal_impl_vec_znx_big_without_normalize {
    ($defaults:ident, $ring:ty) => {
        fn vec_znx_big_from_small(
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| <Self as $defaults<$ring>>::vec_znx_big_from_small_default(&mut res, res_col, a, a_col),
            );
        }

        fn vec_znx_big_add(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_add_default(module, &mut res, res_col, &a, a_col, &b, b_col)
                },
            );
        }

        fn vec_znx_big_add_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_add_assign_default(module, &mut res, res_col, &a, a_col)
                },
            );
        }

        fn vec_znx_big_add_small(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_add_small_default(module, &mut res, res_col, &a, a_col, b, b_col)
                },
            );
        }

        fn vec_znx_big_add_small_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_add_small_assign_default(module, &mut res, res_col, a, a_col)
                },
            );
        }

        fn vec_znx_big_sub(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_default(module, &mut res, res_col, &a, a_col, &b, b_col)
                },
            );
        }

        fn vec_znx_big_sub_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_assign_default(module, &mut res, res_col, &a, a_col)
                },
            );
        }

        fn vec_znx_big_sub_negate_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_negate_assign_default(module, &mut res, res_col, &a, a_col)
                },
            );
        }

        fn vec_znx_big_sub_small_a(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_small_a_default(module, &mut res, res_col, a, a_col, &b, b_col)
                },
            );
        }

        fn vec_znx_big_sub_small_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_small_assign_default(module, &mut res, res_col, a, a_col)
                },
            );
        }

        fn vec_znx_big_sub_small_b(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_small_b_default(module, &mut res, res_col, &a, a_col, b, b_col)
                },
            );
        }

        fn vec_znx_big_sub_small_negate_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_sub_small_negate_assign_default(module, &mut res, res_col, a, a_col)
                },
            );
        }

        fn vec_znx_big_inner_sum(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            res_coeff: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_inner_sum_default(module, &mut res, res_col, res_coeff, &a, a_col)
                },
            );
        }

        fn vec_znx_big_scalar_product(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::ScalarZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
                |[res_col, a_col, b_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_scalar_product_default(module, &mut res, res_col, a, a_col, b, b_col)
                },
            );
        }

        fn vec_znx_big_col_weighted_sum(
            module: &Module<Self>,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            weights: &poulpy_hal::layouts::ScalarZnxBackendRef<'_, Self, $ring>,
            weights_col: usize,
            cols: usize,
            coeffs: usize,
        ) {
            <Self as $defaults<$ring>>::vec_znx_big_col_weighted_sum_default(
                module,
                &mut res,
                res_col,
                a,
                weights,
                weights_col,
                cols,
                coeffs,
            )
        }

        fn vec_znx_big_negate(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| <Self as $defaults<$ring>>::vec_znx_big_negate_default(module, &mut res, res_col, &a, a_col),
            );
        }

        fn vec_znx_big_negate_assign(
            module: &Module<Self>,
            cols: usize,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
                <Self as $defaults<$ring>>::vec_znx_big_negate_assign_default(module, &mut res, res_col)
            });
        }

        fn vec_znx_big_normalize_tmp_bytes(module: &Module<Self>) -> usize {
            <Self as $defaults<$ring>>::vec_znx_big_normalize_tmp_bytes_default(module)
        }

        fn vec_znx_big_automorphism(
            module: &Module<Self>,
            cols: usize,
            k: i64,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            ::poulpy_hal::oep::for_each_column(
                cols,
                [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
                |[res_col, a_col]| {
                    <Self as $defaults<$ring>>::vec_znx_big_automorphism_default(module, k, &mut res, res_col, &a, a_col)
                },
            );
        }

        fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
            <Self as $defaults<$ring>>::vec_znx_big_automorphism_assign_tmp_bytes_default(module)
        }

        fn vec_znx_big_automorphism_assign(
            module: &Module<Self>,
            cols: usize,
            k: i64,
            mut res: &mut poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
                let mut scratch = scratch.borrow();
                <Self as $defaults<$ring>>::vec_znx_big_automorphism_assign_default(module, k, &mut res, res_col, &mut scratch);
            });
        }

        $crate::hal_impl_vec_znx_big_add_noise!($ring);
    };
}

/// HAL `vec_znx_big_add_noise`, dispatched on the module's noise PRNG.
/// Requires the [sampling implementations](crate::hal_impl_scalar_znx) for each enabled PRNG.
#[macro_export]
macro_rules! hal_impl_vec_znx_big_add_noise {
    ($ring:ty) => {
        fn vec_znx_big_add_noise(
            module: &::poulpy_hal::layouts::Module<Self>,
            cols: usize,
            base2k: usize,
            k: usize,
            res: &mut ::poulpy_hal::layouts::VecZnxBigBackendMut<'_, Self, $ring>,
            res_col: usize,
            noise: ::poulpy_hal::sampling::Noise,
            source: &mut ::poulpy_hal::source::Source,
        ) {
            noise.check_add(module.n(), cols, base2k, k, res, res_col);
            ::poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
                let seed = &source.new_private_seed();
                $crate::impl_sampling_host!(@dispatch $ring, noise, vec_znx_big_add_noise(module, base2k, k, res, res_col, noise, seed))
            });
        }
    };
}

/// Full-width HAL `VecZnxBig` normalization with a native carry kernel and its scratch query.
#[macro_export]
macro_rules! hal_impl_vec_znx_big_normalize {
    ($defaults:ident, $ring:ty) => {
        fn vec_znx_big_normalize_carry_tmp_bytes(
            module: &Module<Self>,
            _res_size: usize,
            _quotient_size: usize,
            _remainder_size: usize,
        ) -> usize {
            <Self as $defaults<$ring>>::vec_znx_big_normalize_tmp_bytes_default(module)
        }

        fn vec_znx_big_normalize(
            module: &Module<Self>,
            cols: usize,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_base2k: usize,
            res_k: usize,
            res_offset: i64,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBigBackendRef<'_, Self, $ring>,
            a_base2k: usize,
            a_col: usize,
            witnesses: &mut [poulpy_hal::layouts::RoundingWitness<'_, Self, $ring>],
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            ::poulpy_hal::oep::vec_znx_big_normalize_each(
                module,
                cols,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                a,
                a_base2k,
                a_col,
                witnesses,
                scratch,
                |mut res, res_col, a_col, witness, scratch| {
                    // One shared check, with or without a witness, so that every backend refuses an invalid call alike before any write.
                    poulpy_hal::oep::check_big_normalize::<Self, $ring>(
                        module,
                        res,
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        a,
                        a_base2k,
                        a_col,
                        witness.as_ref(),
                        <Self as poulpy_hal::oep::HalVecZnxBigImpl<$ring>>::vec_znx_big_normalize_carry_tmp_bytes,
                        scratch,
                    );
                    let mut scratch = scratch.borrow();
                    match witness {
                        Some(poulpy_hal::layouts::RoundingWitness::Carry(carry)) => {
                            return <Self as $defaults<$ring>>::vec_znx_big_normalize_carry_default(
                                module,
                                &mut res,
                                res_base2k,
                                res_k,
                                res_offset,
                                res_col,
                                carry,
                                &a,
                                a_base2k,
                                a_col,
                                &mut scratch,
                            );
                        }
                        // The sum is the source.
                        Some(poulpy_hal::layouts::RoundingWitness::Sum(mut sum, sum_col)) => {
                            poulpy_hal::oep::vec_znx_big_sum_witness_derived::<Self, $ring>(module, &mut sum, sum_col, a, a_col)
                        }
                        None => {}
                    }
                    <Self as $defaults<$ring>>::vec_znx_big_normalize_default(
                        module,
                        &mut res,
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &a,
                        a_base2k,
                        a_col,
                        &mut scratch,
                    );
                },
            );
        }
    };
}

/// HAL `VecZnxBig` methods. Requires the [sampling implementations](crate::hal_impl_scalar_znx) for each enabled PRNG.
#[macro_export]
macro_rules! hal_impl_vec_znx_big {
    ($defaults:ident, $ring:ty) => {
        $crate::hal_impl_vec_znx_big_without_normalize!($defaults, $ring);
        $crate::hal_impl_vec_znx_big_normalize!($defaults, $ring);
    };
}
