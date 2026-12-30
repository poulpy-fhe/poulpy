//! Selection, exchange and rotation by encrypted bits.
mod ggsw_blind_rotation;
mod glwe_blind_retrieval;
mod glwe_blind_rotation;
mod glwe_blind_selection;
mod glwe_cmux;
mod glwe_cswap;

pub use ggsw_blind_rotation::*;
pub use glwe_blind_retrieval::*;
pub use glwe_blind_rotation::*;
pub use glwe_blind_selection::*;
pub use glwe_cmux::*;
pub use glwe_cswap::*;

bin_family! {
    /// Selects the reference implementation of [`GLWECswapImpl`].
    impl_glwe_cswap_reference_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        const _: () = {
            use ::poulpy_hal::layouts::*;
            use ::poulpy_core::layouts::*;
            unsafe impl $(<$($bounds)+>)? $crate::oep::GLWECswapImpl for $be
            where
                ::poulpy_hal::layouts::Module<$be>: $crate::reference::selection::GLWECswapReference<$be>
            {
                #[allow(clippy::too_many_arguments)]
                fn glwe_cswap_assign_tmp_bytes<R, A, S>(
                    module: &Module<$be>,
                    res_a_infos: &R,
                    res_b_infos: &A,
                    s_infos: &S,
                ) -> usize
                where
                    R: GLWEInfos,
                    A: GLWEInfos,
                    S: GGSWInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECswapReference<$be>>::glwe_cswap_assign_tmp_bytes_reference(
                        module,
                        res_a_infos,
                        res_b_infos,
                        s_infos,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_cswap_assign<A, B>(
                    module: &Module<$be>,
                    res_a: &mut A,
                    res_b: &mut B,
                    s: &GGSWPreparedBackendRef<'_, $be>,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    A: GLWEToBackendMut<$be> + GLWEToBackendRef<$be> + GLWEInfos,
                    B: GLWEToBackendMut<$be> + GLWEToBackendRef<$be> + GLWEInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECswapReference<$be>>::glwe_cswap_assign_reference(module, res_a, res_b, s, scratch)
                }
            }
        };
    };
}

bin_family! {
    /// Selects the reference implementation of [`GLWECmuxImpl`].
    impl_glwe_cmux_reference_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        const _: () = {
            use ::poulpy_hal::layouts::*;
            use ::poulpy_core::layouts::*;
            unsafe impl $(<$($bounds)+>)? $crate::oep::GLWECmuxImpl for $be
            where
                ::poulpy_hal::layouts::Module<$be>: $crate::reference::selection::GLWECmuxReference<$be>
            {
                #[allow(clippy::too_many_arguments)]
                fn glwe_cmux_tmp_bytes<R, A, B>(module: &Module<$be>, res_infos: &R, a_infos: &A, selector_infos: &B) -> usize
                where
                    R: GLWEInfos,
                    A: GLWEInfos,
                    B: GGSWInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECmuxReference<$be>>::glwe_cmux_tmp_bytes_reference(
                        module,
                        res_infos,
                        a_infos,
                        selector_infos,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_cmux<R, T, F>(
                    module: &Module<$be>,
                    res: &mut R,
                    t: &T,
                    f: &F,
                    s: &GGSWPreparedBackendRef<'_, $be>,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    T: GLWEToBackendRef<$be>,
                    F: GLWEToBackendRef<$be>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECmuxReference<$be>>::glwe_cmux_reference(module, res, t, f, s, scratch)
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_cmux_neg_assign<R, A>(
                    module: &Module<$be>,
                    res: &mut R,
                    a: &A,
                    s: &GGSWPreparedBackendRef<'_, $be>,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    A: GLWEToBackendRef<$be>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECmuxReference<$be>>::glwe_cmux_neg_assign_reference(module, res, a, s, scratch)
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_cmux_assign<R, A>(
                    module: &Module<$be>,
                    res: &mut R,
                    a: &A,
                    s: &GGSWPreparedBackendRef<'_, $be>,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    A: GLWEToBackendRef<$be>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWECmuxReference<$be>>::glwe_cmux_assign_reference(module, res, a, s, scratch)
                }
            }
        };
    };
}

bin_family! {
    /// Selects the reference implementation of [`GGSWBlindRotationImpl`].
    impl_ggsw_blind_rotation_reference_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        const _: () = {
            use ::poulpy_hal::layouts::*;
            use ::poulpy_core::layouts::*;
            use $crate::layouts::GetGGSWBit;
            use $crate::encoding::UnsignedInteger;
            unsafe impl<$($($bounds)+,)? T: UnsignedInteger> $crate::oep::GGSWBlindRotationImpl<T> for $be
            where
                ::poulpy_hal::layouts::Module<$be>: $crate::reference::selection::GGSWBlindRotationReference<T, $be>,
                $be: $crate::oep::GLWEBlindRotationImpl
            {
                #[allow(clippy::too_many_arguments)]
                fn ggsw_blind_rotation_from_scalar_tmp_bytes<R, K>(module: &Module<$be>, res_infos: &R, k_infos: &K) -> usize
                where
                    R: GLWEInfos,
                    K: GGSWInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GGSWBlindRotationReference<T, $be>>::ggsw_blind_rotation_from_scalar_tmp_bytes_reference(
                        module, res_infos, k_infos,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn ggsw_blind_rotation_from_scalar<R, A, K>(
                    module: &Module<$be>,
                    sign: bool,
                    bit_rsh: usize,
                    bit_mask: usize,
                    bit_lsh: usize,
                    res: &mut R,
                    test_vector: &A,
                    fhe_uint: &K,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GGSWToBackendMut<$be> + GGSWAtViewMut<$be> + GGSWInfos,
                    A: ScalarZnxToBackendRef<$be>,
                    K: GetGGSWBit<$be>,
                    $be: Backend<ZnxWord = i64>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GGSWBlindRotationReference<T, $be>>::ggsw_blind_rotation_from_scalar_reference(
                        module,
                        sign,
                        bit_rsh,
                        bit_mask,
                        bit_lsh,
                        res,
                        test_vector,
                        fhe_uint,
                        scratch,
                    )
                }
            }
        };
    };
}

bin_family! {
    /// Selects the reference implementation of [`GLWEBlindRotationImpl`].
    impl_glwe_blind_rotation_reference_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        const _: () = {
            use ::poulpy_hal::layouts::*;
            use ::poulpy_core::layouts::*;
            use $crate::layouts::GetGGSWBit;
            unsafe impl $(<$($bounds)+>)? $crate::oep::GLWEBlindRotationImpl for $be
            where
                ::poulpy_hal::layouts::Module<$be>: $crate::reference::selection::GLWEBlindRotationReference<$be>
            {
                #[allow(clippy::too_many_arguments)]
                fn glwe_blind_rotation_tmp_bytes<R, A, K>(module: &Module<$be>, res_infos: &R, a_infos: &A, k_infos: &K) -> usize
                where
                    R: GLWEInfos,
                    A: GLWEInfos,
                    K: GGSWInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWEBlindRotationReference<$be>>::glwe_blind_rotation_tmp_bytes_reference(
                        module, res_infos, a_infos, k_infos,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_blind_rotation_assign<R, K>(
                    module: &Module<$be>,
                    sign: bool,
                    bit_rsh: usize,
                    bit_mask: usize,
                    bit_lsh: usize,
                    res: &mut R,
                    value: &K,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    K: GetGGSWBit<$be>,
                    $be: Backend<ZnxWord = i64>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWEBlindRotationReference<$be>>::glwe_blind_rotation_assign_reference(
                        module, sign, bit_rsh, bit_mask, bit_lsh, res, value, scratch,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_blind_rotation<R, A, K>(
                    module: &Module<$be>,
                    sign: bool,
                    bit_rsh: usize,
                    bit_mask: usize,
                    bit_lsh: usize,
                    res: &mut R,
                    a: &A,
                    fhe_uint: &K,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    A: GLWEToBackendRef<$be>,
                    K: GetGGSWBit<$be>,
                    $be: Backend<ZnxWord = i64>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWEBlindRotationReference<$be>>::glwe_blind_rotation_reference(
                        module, sign, bit_rsh, bit_mask, bit_lsh, res, a, fhe_uint, scratch,
                    )
                }
            }
        };
    };
}

bin_family! {
    /// Selects the reference implementation of [`GLWEBlindSelectionImpl`].
    impl_glwe_blind_selection_reference_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        const _: () = {
            use ::poulpy_hal::layouts::*;
            use ::poulpy_core::layouts::*;
            use $crate::layouts::GetGGSWBit;
            use $crate::encoding::UnsignedInteger;
            unsafe impl<$($($bounds)+,)? T: UnsignedInteger> $crate::oep::GLWEBlindSelectionImpl<T> for $be
            where
                ::poulpy_hal::layouts::Module<$be>: $crate::reference::selection::GLWEBlindSelectionReference<T, $be>
            {
                #[allow(clippy::too_many_arguments)]
                fn glwe_blind_selection_tmp_bytes<R, A, K>(
                    module: &Module<$be>,
                    res_infos: &R,
                    input_infos: &[A],
                    k_infos: &K,
                ) -> usize
                where
                    R: GLWEInfos,
                    A: GLWEInfos,
                    K: GGSWInfos,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWEBlindSelectionReference<T, $be>>::glwe_blind_selection_tmp_bytes_reference(
                        module,
                        res_infos,
                        input_infos,
                        k_infos,
                    )
                }
                #[allow(clippy::too_many_arguments)]
                fn glwe_blind_selection<R, A, K>(
                    module: &Module<$be>,
                    bit_rsh: usize,
                    bit_mask: usize,
                    res: &mut R,
                    a: ::std::collections::HashMap<usize, &mut A>,
                    fhe_uint: &K,
                    scratch: &mut ScratchArena<'_, $be>,
                ) where
                    R: GLWEToBackendMut<$be> + GLWEInfos,
                    A: GLWEToBackendMut<$be> + GLWEToBackendRef<$be> + GLWEInfos,
                    K: GetGGSWBit<$be>,
                {
                    <::poulpy_hal::layouts::Module<$be> as $crate::reference::selection::GLWEBlindSelectionReference<T, $be>>::glwe_blind_selection_reference(
                        module, bit_rsh, bit_mask, res, a, fhe_uint, scratch,
                    )
                }
            }
        };
    };
}

bin_family! {
    /// Selects the same-layer derived defaults for [`GLWEBlindRetrievalImpl`].
    impl_glwe_blind_retrieval_derived_full
    ($be:ty $(, [$($bounds:tt)+])?) => {
        unsafe impl $(<$($bounds)+>)? $crate::oep::GLWEBlindRetrievalImpl for $be
            where
                $be: $crate::oep::GLWECswapImpl
            {}
    };
}
