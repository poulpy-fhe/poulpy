/// HAL `VecZnx` methods excluding normalization.
/// Requires the [sampling implementations](crate::hal_impl_scalar_znx) for both PRNGs.
#[macro_export]
macro_rules! hal_impl_vec_znx_without_normalize {
    ($ring:ty) => {
        $crate::hal_impl_vec_znx_gadget_decompose!($ring);
        $crate::hal_impl_vec_znx_without_normalize_or_decompose!($ring);
    };
}

/// HAL `VecZnx` gadget digit layout, through the portable kernel.
#[macro_export]
macro_rules! hal_impl_vec_znx_gadget_decompose {
    ($ring:ty) => {
        fn vec_znx_gadget_decompose_tmp_bytes(module: &Module<Self>) -> usize {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_gadget_decompose_tmp_bytes_default(module)
        }

        #[allow(clippy::too_many_arguments)]
        fn vec_znx_gadget_decompose(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            base2k: usize,
            k_digit: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_gadget_decompose_default(
                module, res, res_col, a, a_col, base2k, k_digit, scratch,
            )
        }
    };
}

/// HAL `VecZnx` methods excluding normalization and the gadget digit layout,
/// for a backend that provides both.
/// Requires the [sampling implementations](crate::hal_impl_scalar_znx) for both PRNGs.
#[macro_export]
macro_rules! hal_impl_vec_znx_without_normalize_or_decompose {
    ($ring:ty) => {
        fn vec_znx_zero(module: &Module<Self>, res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>, res_col: usize) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_zero_default(module, res, res_col)
        }

        fn vec_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_normalize_tmp_bytes_default(module)
        }

        fn vec_znx_add(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_add_default(module, res, res_col, a, a_col, b, b_col)
        }

        fn vec_znx_add_assign(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_add_assign_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_sub(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
            b: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            b_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_sub_default(module, res, res_col, a, a_col, b, b_col)
        }

        fn vec_znx_sub_assign(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_sub_assign_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_sub_negate_assign(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_sub_negate_assign_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_negate(
            module: &Module<Self>,
            res: &mut VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_negate_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_negate_assign(module: &Module<Self>, a: &mut VecZnxBackendMut<'_, Self, $ring>, a_col: usize) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_negate_assign_default(module, a, a_col)
        }

        fn vec_znx_lsh_assign(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            a: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            a_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as HalVecZnxDefault<$ring>>::vec_znx_lsh_assign_default(module, base2k, k, a, a_col, &mut scratch);
        }

        fn vec_znx_automorphism(
            module: &Module<Self>,
            k: i64,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_automorphism_default(module, k, res, res_col, a, a_col)
        }

        fn vec_znx_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_automorphism_assign_tmp_bytes_default(module)
        }

        fn vec_znx_automorphism_assign(
            module: &Module<Self>,
            k: i64,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as HalVecZnxDefault<$ring>>::vec_znx_automorphism_assign_default(module, k, res, res_col, &mut scratch);
        }

        fn vec_znx_switch_ring(
            module: &Module<Self>,
            res: &mut VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_switch_ring_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_copy(
            module: &Module<Self>,
            res: &mut VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            a: &VecZnxBackendRef<'_, Self, $ring>,
            a_col: usize,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_copy_default(module, res, res_col, a, a_col)
        }

        fn vec_znx_fill_uniform_source(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            source: &mut $crate::source::Source,
        ) {
            <Self as HalVecZnxDefault<$ring>>::vec_znx_fill_uniform_source_default(module, base2k, k, res, res_col, source)
        }

        fn vec_znx_add_noise(
            module: &::poulpy_hal::layouts::Module<Self>,
            base2k: usize,
            k: usize,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            noise: ::poulpy_hal::sampling::Noise,
            seed: &::poulpy_hal::source::PrivateSeed,
        ) {
            match module.prng() {
                ::poulpy_hal::prng::PRNGId::ChaCha8 => <Self as ::poulpy_hal::oep::HalSamplingImpl<
                    ::poulpy_hal::prng::ChaCha8,
                    $ring,
                >>::vec_znx_add_noise(module, base2k, k, res, res_col, noise, seed),
                ::poulpy_hal::prng::PRNGId::Poseidon2 => {
                    <Self as ::poulpy_hal::oep::HalSamplingImpl<$crate::Poseidon2, $ring>>::vec_znx_add_noise(
                        module, base2k, k, res, res_col, noise, seed,
                    )
                }
            }
        }
    };
}

/// HAL `ScalarZnx` methods.
///
/// The scalar, narrow and wide sampling macros compile both arms of the PRNG dispatch. Each ring
/// needs [`HalSamplingImpl<P, Rg>`](poulpy_hal::oep::HalSamplingImpl) for [`ChaCha8`](poulpy_hal::prng::ChaCha8)
/// and [`Poseidon2`](crate::Poseidon2). [`impl_sampling_host!`](crate::impl_sampling_host) supplies both.
/// A backend supporting only ChaCha8 can implement its own dispatch and refuse Poseidon2.
#[macro_export]
macro_rules! hal_impl_scalar_znx {
    ($ring:ty) => {
        fn scalar_znx_fill_distribution(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::ScalarZnxBackendMut<'_, Self, $ring>,
            res_col: usize,
            dist: ::poulpy_hal::sampling::Distribution,
            seed: &::poulpy_hal::source::PrivateSeed,
        ) {
            match module.prng() {
                ::poulpy_hal::prng::PRNGId::ChaCha8 => <Self as ::poulpy_hal::oep::HalSamplingImpl<
                    ::poulpy_hal::prng::ChaCha8,
                    $ring,
                >>::scalar_znx_fill_distribution(module, res, res_col, dist, seed),
                ::poulpy_hal::prng::PRNGId::Poseidon2 => {
                    <Self as ::poulpy_hal::oep::HalSamplingImpl<$crate::Poseidon2, $ring>>::scalar_znx_fill_distribution(
                        module, res, res_col, dist, seed,
                    )
                }
            }
        }
    };
}

/// HAL `VecZnx` maps between the conjugate-invariant and standard rings.
#[macro_export]
macro_rules! hal_impl_vec_znx_ci {
    () => {
        fn vec_znx_ci_embed(
            _module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self>,
            res_col: usize,
            a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, ::poulpy_hal::layouts::ConjugateInvariant>,
            a_col: usize,
        ) {
            $crate::kernels::vec_znx::vec_znx_ci_embed_portable::<Self>(res, res_col, a, a_col)
        }

        fn vec_znx_ci_trace(
            _module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, ::poulpy_hal::layouts::ConjugateInvariant>,
            res_col: usize,
            a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self>,
            a_col: usize,
        ) {
            $crate::kernels::vec_znx::vec_znx_ci_trace_portable::<Self>(res, res_col, a, a_col)
        }
    };
}

/// HAL `VecZnx` monomial methods (`X^k`).
#[macro_export]
macro_rules! hal_impl_vec_znx_monomial {
    () => {
        fn vec_znx_rotate(
            module: &::poulpy_hal::layouts::Module<Self>,
            k: i64,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self>,
            res_col: usize,
            a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self>,
            a_col: usize,
        ) {
            <Self as $crate::hal_defaults::HalVecZnxMonomialDefault>::vec_znx_rotate_default(module, k, res, res_col, a, a_col)
        }

        fn vec_znx_rotate_assign_tmp_bytes(module: &::poulpy_hal::layouts::Module<Self>) -> usize {
            <Self as $crate::hal_defaults::HalVecZnxMonomialDefault>::vec_znx_rotate_assign_tmp_bytes_default(module)
        }

        fn vec_znx_rotate_assign(
            module: &::poulpy_hal::layouts::Module<Self>,
            k: i64,
            a: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self>,
            a_col: usize,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $crate::hal_defaults::HalVecZnxMonomialDefault>::vec_znx_rotate_assign_default(
                module,
                k,
                a,
                a_col,
                &mut scratch,
            );
        }

        fn vec_znx_mul_xp_minus_one_assign_tmp_bytes(module: &::poulpy_hal::layouts::Module<Self>, _size: usize) -> usize {
            <Self as $crate::hal_defaults::HalVecZnxMonomialDefault>::vec_znx_mul_xp_minus_one_assign_tmp_bytes_default(module)
        }

        fn vec_znx_mul_xp_minus_one_assign(
            module: &::poulpy_hal::layouts::Module<Self>,
            k: i64,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self>,
            res_col: usize,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as $crate::hal_defaults::HalVecZnxMonomialDefault>::vec_znx_mul_xp_minus_one_assign_default(
                module,
                k,
                res,
                res_col,
                &mut scratch,
            );
        }
    };
}

/// HAL `VecZnx` normalization methods.
#[macro_export]
macro_rules! hal_impl_vec_znx_normalize {
    ($ring:ty) => {
        fn vec_znx_normalize(
            module: &Module<Self>,
            res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_base2k: usize,
            res_k: usize,
            res_offset: i64,
            res_col: usize,
            a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>,
            a_base2k: usize,
            a_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as HalVecZnxDefault<$ring>>::vec_znx_normalize_default(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                a,
                a_base2k,
                a_col,
                &mut scratch,
            );
        }

        fn vec_znx_normalize_assign(
            module: &Module<Self>,
            base2k: usize,
            k: usize,
            a_offset: i64,
            a: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            a_col: usize,
            scratch: &mut poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            let mut scratch = scratch.borrow();
            <Self as HalVecZnxDefault<$ring>>::vec_znx_normalize_assign_default(
                module,
                base2k,
                k,
                a_offset,
                a,
                a_col,
                &mut scratch,
            );
        }
    };
}

/// HAL `VecZnx` methods. Requires the [sampling implementations](crate::hal_impl_scalar_znx) for both PRNGs.
#[macro_export]
macro_rules! hal_impl_vec_znx {
    ($ring:ty) => {
        $crate::hal_impl_vec_znx_without_normalize!($ring);
        $crate::hal_impl_vec_znx_normalize!($ring);
    };
}
