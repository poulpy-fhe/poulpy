//! The automorphism-add of a GLWE in one key switch and one normalizing launch.
//!
//! [`glwe_automorphism_add_assign_reference`] inverts the key-switched columns into big vectors, adds the normalized
//! input, applies the automorphism, adds the input again and normalizes each column, a launch or more per step. Here
//! the columns are inverted in place in one transform, and one launch reads every output coefficient through the
//! automorphism, reconstructs it from the residues, adds both terms of the input and normalizes it.

use cubecl::prelude::*;
use poulpy_core::{
    GLWENormalize, ScratchArenaTakeGLWE,
    gadget::gglwe_product_output_size,
    layouts::{
        GGLWEPreparedToBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetGaloisElement, LWEInfos, assert_key_covers,
        prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
    reference::{automorphism::GLWEAutomorphismReference, keyswitching::glwe::GLWEKeyswitchInternal},
};
use poulpy_hal::{
    api::ScratchArenaTakeVecZnxDft,
    layouts::{Module, Ring, ScratchArena, VecZnxDftToBackendMut},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, column_ref, dft_column_mut},
    module::handle,
    ntt4x30::{Consts, DftColumn, inverse},
    runtime::{GpuRuntime, Label, access, launch},
    znx::{Column, KERNEL_RADIX, UNIT_AUTOMORPHISM, geometry, inverse_odd, normalize_unit, uniform_columns},
};

/// Column `col` of `res` from coefficient `i` of every column: the normalization of `sign * (crt(dft) + [col = 0] a_0)
/// + a_col` gathered through the automorphism of `mul = p^-1` ([`normalize_unit`] over [`UNIT_AUTOMORPHISM`]).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn automorphism_add_kernel(
    res: &mut [u64],
    a: &[u64],
    dft: &[u32],
    n: u32,
    cols: u32,
    res_base: u32,
    res_col: u32,
    res_stride: u32,
    res_size: u32,
    a_base: u32,
    a_col: u32,
    a_stride: u32,
    a_size: u32,
    dft_base: u32,
    dft_col: u32,
    dft_stride: u32,
    size: u32,
    a_base2k: u32,
    res_base2k: u32,
    active_size: u32,
    precision_padding: u32,
    drop: u32,
    insert: u32,
    mul: u32,
    #[comptime] c: Consts,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < cols * n {
        let col = pos / n;
        let i = pos - col * n;
        normalize_unit(
            res,
            a,
            dft,
            i,
            res_base + col * res_col,
            res_stride,
            res_size,
            a_base + col * a_col,
            a_stride,
            a_size,
            size,
            a_base2k,
            res_base2k,
            active_size,
            precision_padding,
            drop,
            insert,
            0u32,
            0u64,
            0u64,
            n,
            mul,
            dft_base + col * dft_col,
            dft_stride,
            a_base,
            col == 0u32,
            c,
            UNIT_AUTOMORPHISM,
            true,
        );
    }
}

/// [`AutomorphismImpl::glwe_automorphism_add_assign`](poulpy_core::oep::AutomorphismImpl::glwe_automorphism_add_assign):
/// the reference's normalized input and key switch, then the inverse of every column in one transform and the rest in
/// one launch, over the standard ring at radices up to [`KERNEL_RADIX`]; the reference elsewhere.
pub(crate) fn glwe_automorphism_add_assign<RT, R, Res>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut Res,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, NTT4x30Gpu<RT>, R>,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) where
    RT: GpuRuntime,
    R: Ring,
    Res: GLWEToBackendMut<NTT4x30Gpu<RT>, R> + GLWEInfos,
    Module<NTT4x30Gpu<RT>>: GLWEAutomorphismReference<NTT4x30Gpu<RT>, R>
        + GLWENormalize<NTT4x30Gpu<RT>, R>
        + GLWEKeyswitchInternal<NTT4x30Gpu<RT>, R>,
{
    let tables = handle(module).tables::<R>();
    let (key_base2k, res_base2k) = (key.base2k().as_usize(), res.base2k().as_usize());
    if tables.invariant() || key_base2k > KERNEL_RADIX || res_base2k > KERNEL_RADIX {
        return module.glwe_automorphism_add_assign_reference(res, key, scratch);
    }
    let p = key.p();
    let key = key.to_backend_ref();
    assert_key_covers("glwe_automorphism_add_assign", res.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, res, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, res, &key)
    );

    let res_k = res.k().as_usize();
    let n = res.n().as_usize();
    let cols = res.rank().as_usize() + 1;
    let mut res_layout = res.glwe_layout();
    res_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &res_layout, &key);
    let (mut res_dft, scratch_1) = scratch.borrow().take_vec_znx_dft_scratch(n, cols, output_size);
    let (mut res_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&res_layout);
    module.glwe_normalize(&mut res_conv, res, &mut scratch_2);
    module.glwe_keyswitch_internal(&mut res_dft, &res_conv, &key, &mut scratch_2);

    res.set_canonical(true);
    let res = res.to_backend_mut();
    let res_conv = res_conv.to_backend_ref();
    let res_dft = res_dft.to_backend_mut();
    let Some(dft) = dft_column_mut(&res_dft, 0) else { return };
    let block = 4 * n;
    assert!(
        dft.stride as usize == cols * block,
        "a key-switched GLWE is dense in the transform domain"
    );
    let _access = access::shared();
    if output_size != 0 {
        // Limb `j` of column `col` is block `j * cols + col`: one transform inverts every column.
        let all = DftColumn {
            binding: dft.binding.clone(),
            base: dft.base,
            stride: block as u32,
            n,
            size: output_size * cols,
        };
        inverse::<RT>(tables, &all, &all, all.size);
    }
    let targets: Vec<Column> = (0..cols)
        .map(|col| column_mut(res.data(), col).expect("automorphism output storage"))
        .collect();
    let sources: Vec<Column> = (0..cols)
        .map(|col| column_ref(res_conv.data(), col).expect("automorphism input storage"))
        .collect();
    let (active_size, precision_padding, drop, insert) =
        geometry(targets[0].size, res_base2k, res_k, 0, output_size * key_base2k);
    let mul = inverse_odd(p, 2 * n as u64);
    let (target, res_col) = uniform_columns(&targets).expect("the columns of a GLWE lie at one spacing");
    let (source, a_col) = uniform_columns(&sources).expect("the columns of a GLWE lie at one spacing");
    launch!(
        RT, Label::AutomorphismAdd, cols * n * (output_size * 16 + 2 * source.size * 8 + target.size * 8), automorphism_add_kernel, (cols * n, RT::GROUP, RT::GROUP);
        [target.binding => u64, source.binding => u64, dft.binding => u32];
        [
            n as u32, cols as u32, target.base, res_col, target.stride, target.size as u32, source.base, a_col, source.stride,
            source.size.min(output_size) as u32, dft.base, block as u32, dft.stride, output_size as u32, key_base2k as u32,
            res_base2k as u32, active_size, precision_padding, drop, insert, mul
        ];
        [Consts::get()]
    );
}

/// `AutomorphismImpl` with [`glwe_automorphism_add_assign`]; every other method of the family, queries included, takes
/// its reference.
macro_rules! impl_automorphism {
    ($be:ty) => {
        $crate::core_automorphism::impl_automorphism!($be, ::poulpy_hal::layouts::Standard);
        $crate::core_automorphism::impl_automorphism!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_core::oep::AutomorphismImpl<$ring> for $be {
            fn glwe_automorphism_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn glwe_automorphism<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_reference(module, res, a, key, scratch)
            }

            fn glwe_automorphism_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_assign_reference(module, res, key, scratch)
            }

            fn glwe_automorphism_add<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_add_reference(
                    module, res, a, key, scratch,
                )
            }

            fn glwe_automorphism_add_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::core_automorphism::glwe_automorphism_add_assign(module, res, key, scratch)
            }

            fn glwe_automorphism_sub<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_sub_reference(
                    module, res, a, key, scratch,
                )
            }

            fn glwe_automorphism_sub_negate<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_sub_negate_reference(
                    module, res, a, key, scratch,
                )
            }

            fn glwe_automorphism_sub_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_sub_assign_reference(
                    module, res, key, scratch,
                )
            }

            fn glwe_automorphism_sub_negate_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_sub_negate_assign_reference(
                    module, res, key, scratch,
                )
            }

            fn glwe_automorphism_many_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_many_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn glwe_automorphism_many<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut [&mut R],
                a: &A,
                keys: &[&::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>],
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_many_reference(
                    module, res, a, keys, scratch,
                )
            }

            fn glwe_automorphism_key_automorphism_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GGLWEInfos,
                A: ::poulpy_core::layouts::GGLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismKeyAutomorphismReference<$be, $ring>>::glwe_automorphism_key_automorphism_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn glwe_automorphism_key_automorphism<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GGLWEToBackendMut<$be, $ring>
                    + ::poulpy_core::layouts::SetGaloisElement
                    + ::poulpy_core::layouts::GGLWEInfos,
                A: ::poulpy_core::layouts::GGLWEToBackendRef<$be, $ring>
                    + ::poulpy_core::layouts::GetGaloisElement
                    + ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismKeyAutomorphismReference<$be, $ring>>::glwe_automorphism_key_automorphism_reference(
                    module, res, a, key, scratch,
                )
            }

            fn glwe_automorphism_key_automorphism_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GGLWEToBackendMut<$be, $ring>
                    + ::poulpy_core::layouts::SetGaloisElement
                    + ::poulpy_core::layouts::GetGaloisElement
                    + ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismKeyAutomorphismReference<$be, $ring>>::glwe_automorphism_key_automorphism_assign_reference(
                    module, res, key, scratch,
                )
            }
        }
    };
}
pub(crate) use impl_automorphism;
