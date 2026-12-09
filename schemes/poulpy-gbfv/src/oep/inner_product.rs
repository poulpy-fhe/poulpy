use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, TorusPrecision, prepared::GGLWEPreparedBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared};

/// Backend contract of [`GBFVInnerProductOps`](crate::api::GBFVInnerProductOps).
///
/// The reference composes the core key switch and the mod raise of the selected backend;
/// [`impl_gbfv_inner_product_reference_full!`](crate::impl_gbfv_inner_product_reference_full)
/// selects it.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report in
/// [`Self::gbfv_inner_product_tmp_bytes`] a bound that covers the body, and refuse as the
/// reference does. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVInnerProductImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_inner_product`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
        module: &Module<Self>,
        sparse_k: TorusPrecision,
        res_infos: &R,
        a_infos: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
        dense_to_sparse_infos: &K1,
        sparse_to_dense_infos: &K2,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K1: GGLWEInfos,
        K2: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_inner_product_reference`](crate::reference::inner_product::GBFVInnerProductReference::gbfv_inner_product_reference)
    /// bit for bit, within [`Self::gbfv_inner_product_tmp_bytes`].
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product<D, A>(
        module: &Module<Self>,
        sparse_k: TorusPrecision,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, Self>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVInnerProductImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_inner_product_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVInnerProductImpl for $be {
            fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
                module: &::poulpy_hal::layouts::Module<Self>,
                sparse_k: ::poulpy_core::layouts::TorusPrecision,
                res_infos: &R,
                a_infos: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
                dense_to_sparse_infos: &K1,
                sparse_to_dense_infos: &K2,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K1: ::poulpy_core::layouts::GGLWEInfos,
                K2: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::inner_product::GBFVInnerProductReference::gbfv_inner_product_tmp_bytes_reference(
                    module,
                    sparse_k,
                    res_infos,
                    a_infos,
                    mod_raise,
                    dense_to_sparse_infos,
                    sparse_to_dense_infos,
                )
            }

            fn gbfv_inner_product<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                sparse_k: ::poulpy_core::layouts::TorusPrecision,
                res: &mut D,
                a: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
                dense_to_sparse: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self>,
                sparse_to_dense: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::inner_product::GBFVInnerProductReference::gbfv_inner_product_reference(
                    module,
                    sparse_k,
                    res,
                    a,
                    mod_raise,
                    dense_to_sparse,
                    sparse_to_dense,
                    scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_inner_product_reference_full;
