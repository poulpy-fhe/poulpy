//! The expansions of a GLWE ciphertext into LWE ciphertexts: one launch writes every mask column, where the reference
//! bodies launch once per column and coefficient. An override takes every call its reference accepts, and hands the
//! others to the reference, with nothing written, which refuses them.

use poulpy_core::{
    layouts::{GLWEInfos, GLWEToBackendRef, LWEInfos, LWEMatrixInfos, LWEMatrixToBackendMut, LWEToBackendMut},
    reference::conversion::ConversionReference,
};
use poulpy_hal::layouts::{Module, ScratchArena, VecZnxBackendMut, VecZnxBackendRef};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, column_range, column_ref, columns_mut, empty_like},
    runtime::GpuRuntime,
    znx::{Column, Columns, Map, Term, lincomb, permute, unroll},
};

type BE<RT> = NTT4x30Gpu<RT>;

/// The body of every LWE ciphertext of `res`: the coefficients of column 0 of `a` from `first` on, zero past its limbs.
fn bodies<RT: GpuRuntime>(res: &VecZnxBackendMut<'_, BE<RT>>, a: &VecZnxBackendRef<'_, BE<RT>>, first: usize) {
    let Some(res) = column_mut(res, 0) else { return };
    let a = column_ref(a, 0).map_or_else(
        || empty_like(&res),
        |a| Column {
            base: a.base + first as u32,
            n: res.n,
            ..a
        },
    );
    lincomb::<RT>(&res, res.size, Term::plus(&a), Term::zero(&a));
}

/// `glwe_expand_lwe_reference`, without scratch: one launch writes the mask of a ciphertext.
pub(crate) fn expand_lwe<RT: GpuRuntime, R, A>(
    module: &Module<BE<RT>>,
    res: &mut [R],
    a: &A,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    R: LWEToBackendMut<BE<RT>> + LWEInfos,
    A: GLWEToBackendRef<BE<RT>> + GLWEInfos,
    Module<BE<RT>>: ConversionReference<BE<RT>>,
{
    let view = a.to_backend_ref();
    let (n, rank) = (view.n().as_usize(), view.rank().as_usize());
    let accepted = n <= module.n()
        && res.len() <= n
        && res
            .iter()
            .all(|lwe| lwe.n().as_usize() == n * rank && lwe.base2k() == view.base2k() && lwe.size() == view.size());
    if !accepted {
        return module.glwe_expand_lwe_reference(res, a, scratch);
    }
    let masks = column_range(view.data(), 1, rank);
    for (i, lwe) in res.iter_mut().enumerate() {
        let mut lwe = lwe.to_backend_mut();
        bodies::<RT>(lwe.body_mut(), view.data(), i);
        if let (Some(mask), Some(masks)) = (column_mut(lwe.mask_mut(), 0), &masks) {
            // The rotations of the mask columns follow each other in every limb.
            let mask = Columns {
                first: Column { n, ..mask },
                count: rank,
                step: n as u32,
            };
            permute::<RT>(&mask, masks, Map::Rotation { p: -(i as i64) });
        }
    }
}

/// `glwe_expand_lwe_matrix_reference`, without scratch: one launch writes the masks of every row.
pub(crate) fn expand_lwe_matrix<RT: GpuRuntime, R, A>(
    module: &Module<BE<RT>>,
    res: &mut R,
    a: &A,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    R: LWEMatrixToBackendMut<BE<RT>> + LWEMatrixInfos,
    A: GLWEToBackendRef<BE<RT>> + GLWEInfos,
    Module<BE<RT>>: ConversionReference<BE<RT>>,
{
    let view = a.to_backend_ref();
    let (n, rank) = (view.n().as_usize(), view.rank().as_usize());
    let accepted = n <= module.n() && res.rows() <= n && res.n().as_usize() == n * rank && LWEInfos::base2k(res) == view.base2k();
    if !accepted {
        return module.glwe_expand_lwe_matrix_reference(res, a, scratch);
    }
    let mut res = res.to_backend_mut();
    bodies::<RT>(res.body_mut(), view.data(), 0);
    if let Some(masks) = columns_mut(res.mask_mut()) {
        let a = column_range(view.data(), 1, rank).unwrap_or_else(|| Columns {
            first: Column {
                n,
                ..empty_like(&masks.first)
            },
            count: rank,
            step: 0,
        });
        unroll::<RT>(&masks, &a);
    }
}

/// The conversions between GLWE and LWE ciphertexts, for one runtime: their family extends the key switches, registered
/// per runtime.
macro_rules! impl_conversion {
    ($be:ty) => {
        unsafe impl ::poulpy_core::oep::ConversionImpl for $be {
            fn lwe_sample_extract<R, A>(module: &::poulpy_hal::layouts::Module<$be>, res: &mut R, a: &A)
            where
                R: ::poulpy_core::layouts::LWEToBackendMut<$be> + ::poulpy_core::layouts::LWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_core::layouts::GLWEInfos,
            {
                ::poulpy_core::reference::conversion::ConversionReference::lwe_sample_extract_reference(module, res, a)
            }

            fn glwe_from_lwe_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                glwe_infos: &R,
                lwe_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::LWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                ::poulpy_core::reference::conversion::ConversionReference::glwe_from_lwe_tmp_bytes_reference(
                    module, glwe_infos, lwe_infos, key_infos,
                )
            }

            fn glwe_from_lwe<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                lwe: &A,
                ksk: &::poulpy_core::layouts::prepared::GGLWEPreparedBackendRef<'_, $be>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::LWEToBackendRef<$be> + ::poulpy_core::layouts::LWEInfos,
            {
                ::poulpy_core::reference::conversion::ConversionReference::glwe_from_lwe_reference(module, res, lwe, ksk, scratch)
            }

            fn glwe_expand_lwe_tmp_bytes<R, A>(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _lwe_infos: &R,
                _a_infos: &A,
            ) -> usize
            where
                R: ::poulpy_core::layouts::LWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                0
            }

            fn glwe_expand_lwe<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut [R],
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::LWEToBackendMut<$be> + ::poulpy_core::layouts::LWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::core_conversion::expand_lwe(module, res, a, scratch)
            }

            fn glwe_expand_lwe_matrix_tmp_bytes<R, A>(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _res_infos: &R,
                _a_infos: &A,
            ) -> usize
            where
                R: ::poulpy_core::layouts::LWEMatrixInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                0
            }

            fn glwe_expand_lwe_matrix<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::LWEMatrixToBackendMut<$be> + ::poulpy_core::layouts::LWEMatrixInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::core_conversion::expand_lwe_matrix(module, res, a, scratch)
            }
        }
    };
}
pub(crate) use impl_conversion;
