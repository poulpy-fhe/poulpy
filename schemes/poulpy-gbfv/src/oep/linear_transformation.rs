use anyhow::Result;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEInfos, GetAutomorphismKey, GetTensorKey};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
};

/// Backend contract of [`GBFVLinearTransformationOps`](crate::api::GBFVLinearTransformationOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVLinearTransformationImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_linear_transformation_prepare_host`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_linear_transformation_prepare_host_tmp_bytes(
        module: &Module<Self>,
        map: &GBFVLinearTransformation,
        base2k: Base2K,
    ) -> usize;

    /// Reproduces
    /// [`gbfv_linear_transformation_prepare_host_reference`](crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_prepare_host_reference)
    /// bit for bit, within [`Self::gbfv_linear_transformation_prepare_host_tmp_bytes`].
    fn gbfv_linear_transformation_prepare_host(
        module: &Module<Self>,
        res: &mut GBFVLinearTransformationPrepared<Self>,
        map: &GBFVLinearTransformation,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>;

    /// Scratch bound of [`Self::gbfv_linear_transformation_eval`]; may report less than the
    /// reference, never less than the body takes.
    fn gbfv_linear_transformation_eval_tmp_bytes<R, A, K>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearTransformationPrepared<Self>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`gbfv_linear_transformation_eval_reference`](crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_eval_reference)
    /// bit for bit, within [`Self::gbfv_linear_transformation_eval_tmp_bytes`].
    fn gbfv_linear_transformation_eval<D, A, H>(
        module: &Module<Self>,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearTransformationPrepared<Self>,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        H: GetAutomorphismKey<Self> + GetTensorKey<Self>;
}

/// Selects the reference implementation of `GBFVLinearTransformationImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_linear_transformation_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVLinearTransformationImpl for $be {
            fn gbfv_linear_transformation_prepare_host_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                map: &$crate::layouts::GBFVLinearTransformation,
                base2k: ::poulpy_core::layouts::Base2K,
            ) -> usize {
                $crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_prepare_host_tmp_bytes_reference(
                    module, map, base2k,
                )
            }

            fn gbfv_linear_transformation_prepare_host(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut $crate::layouts::GBFVLinearTransformationPrepared<Self>,
                map: &$crate::layouts::GBFVLinearTransformation,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()> {
                $crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_prepare_host_reference(
                    module, res, map, scratch,
                )
            }

            fn gbfv_linear_transformation_eval_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                map: &$crate::layouts::GBFVLinearTransformationPrepared<Self>,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_eval_tmp_bytes_reference(
                    module, res_infos, a_infos, map, key_infos,
                )
            }

            fn gbfv_linear_transformation_eval<D, A, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                a: &A,
                map: &$crate::layouts::GBFVLinearTransformationPrepared<Self>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self> + ::poulpy_core::layouts::GetTensorKey<Self>,
            {
                $crate::reference::linear_transformation::GBFVLinearTransformationReference::gbfv_linear_transformation_eval_reference(
                    module, dst, a, map, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_linear_transformation_reference_full;
