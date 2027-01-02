//! `AutomorphismImpl`: the accumulating automorphism, fused, the plain one, permuted over every column at once, and the
//! reference bodies for the rest.

use poulpy_core::{
    GLWEKeyswitch, GLWENormalize, ScratchArenaTakeGLWE,
    gadget::{gglwe_gadget_dft_apply, gglwe_gadget_input_size, gglwe_product_output_size, precision_limbs},
    layouts::{
        GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetGaloisElement, LWEInfos,
        assert_gglwe_product, assert_key_covers, assert_no_row_offset,
        prepared::{GGLWEPreparedBackendRef, GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPreparedBackendRef},
    },
    reference::automorphism::GLWEAutomorphismReference,
};
use poulpy_hal::{
    api::ScratchArenaTakeVecZnxDft,
    layouts::{Module, Ring, ScratchArena, VecZnxDftBackendMut, VecZnxDftToBackendRef, assert_dense},
    oep::check_rounding_parameters,
};

use crate::{
    NTT4x30Gpu,
    core_impl::{product_with_inverse_head, runs_inverse_head},
    hal_impl::{
        automorphism_map, columns_mut, columns_ref, copy_columns, idft_normalize_columns_after_inverse, idft_tail, permute_assign,
    },
    runtime::GpuRuntime,
    znx::{Addend, KERNEL_RADIX},
};

type BE<RT> = NTT4x30Gpu<RT>;

/// The sizes of an accumulating automorphism that the fused launches take: `layout` is the operand at the radix of the
/// key, `output` the limbs of the product and `operand` those of its gadget operand.
struct Fused {
    layout: GLWELayout,
    output: usize,
    operand: usize,
}

/// The sizes of `res + sigma(a)` under `key`, or `None` for the operands left to the reference: the conjugate-invariant
/// ring, a radix past the kernel's, and the shapes whose product does not run the first launch of its inverse transform.
fn fused<RT: GpuRuntime, R, A, K, Rg: Ring>(res: &R, a: &A, key: &K) -> Option<Fused>
where
    R: GLWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let layout = GLWELayout {
        base2k: key.base2k(),
        ..a.glwe_layout()
    };
    let output = gglwe_product_output_size(res, &layout, key);
    let operand = gglwe_gadget_input_size(key.base2k(), key.k_digit(), key.dnum(), a.k(), layout.size());
    (Rg::CYCLOTOMIC_ORDER_FACTOR == 2
        && res.base2k().as_usize() <= KERNEL_RADIX
        && key.base2k().as_usize() <= KERNEL_RADIX
        && a.rank() == key.rank_in()
        && res.rank() == key.rank_out()
        && runs_inverse_head::<RT, _>(res.n().as_usize(), res.rank().as_usize() + 1, output, operand, key))
    .then_some(Fused { layout, output, operand })
}

/// The checks of the references every automorphism starts with, in their words.
fn check_operands<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<BE<RT>>,
    op: &str,
    res: &R,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &ScratchArena<'_, BE<RT>>,
) where
    R: GLWEInfos,
    A: GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg>,
{
    assert_key_covers(op, a.k(), key);
    let bytes = module.glwe_automorphism_tmp_bytes_reference(res, a, key);
    assert!(
        scratch.available() >= bytes,
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {bytes}",
        scratch.available(),
    );
}

/// `phi_p` of every column of `res`, in place.
fn permute_columns<RT: GpuRuntime, R, Rg: Ring>(module: &Module<BE<RT>>, res: &mut R, p: i64)
where
    R: GLWEToBackendMut<BE<RT>, Rg>,
{
    let res = res.to_backend_mut();
    assert_dense(res.data(), "vec_znx_automorphism_assign");
    let map = automorphism_map::<Rg>(p);
    if let Some(columns) = columns_mut(res.data()) {
        permute_assign(module, &columns, map, false);
    }
}

/// `glwe_automorphism_reference`, its last step over every column at once.
pub(crate) fn automorphism<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    R: GLWEToBackendMut<BE<RT>, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE<RT>, Rg> + GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg> + GLWEKeyswitch<BE<RT>, Rg>,
{
    let (p, key) = (key.p(), key.to_backend_ref());
    check_operands(module, "glwe_automorphism", res, a, &key, scratch);
    module.glwe_keyswitch(res, a, &key, scratch);
    permute_columns(module, res, p);
}

/// `glwe_automorphism_assign_reference`, as [`automorphism`].
pub(crate) fn automorphism_assign<RT: GpuRuntime, R, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    R: GLWEToBackendMut<BE<RT>, Rg> + GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg> + GLWEKeyswitch<BE<RT>, Rg>,
{
    let (p, key) = (key.p(), key.to_backend_ref());
    check_operands(module, "glwe_automorphism_assign", res, res, &key, scratch);
    module.glwe_keyswitch_assign(res, &key, scratch);
    permute_columns(module, res, p);
}

/// The checks of the references the fused launches stand for, in their words.
fn check<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<BE<RT>>,
    op: &str,
    res: &R,
    a: &A,
    p: i64,
    key: &GGLWEPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &ScratchArena<'_, BE<RT>>,
) where
    R: GLWEInfos,
    A: GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg>,
{
    check_operands(module, op, res, a, key, scratch);
    assert_no_row_offset(op, key);
    assert!(p & 1 == 1, "p must be odd");
    check_rounding_parameters::<BE<RT>>(
        res.size(),
        res.base2k().as_usize(),
        res.k().as_usize(),
        key.base2k().as_usize(),
        false,
    );
}

/// The gadget product of `a`, canonical at the radix of `key`, into `res_dft`, inverse transform included.
fn product<RT: GpuRuntime, Rg: Ring>(
    module: &Module<BE<RT>>,
    op: &str,
    res_dft: &mut VecZnxDftBackendMut<'_, BE<RT>, Rg>,
    a: &GLWEBackendRef<'_, BE<RT>, Rg>,
    operand: usize,
    key: &GGLWEPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) {
    let (mut a_dft, mut scratch) = scratch
        .borrow()
        .take_vec_znx_dft_scratch::<Rg>(res_dft.n(), a.rank().as_usize(), operand);
    gglwe_gadget_dft_apply(
        module,
        a.rank().as_usize(),
        &mut a_dft,
        0,
        a.data(),
        1,
        key.base2k(),
        key.k_digit(),
        key.dnum(),
        a.k(),
        &mut scratch,
    );
    let a_dft = a_dft.to_backend_ref();
    assert_gglwe_product(op, res_dft, res_dft.size(), &a_dft, key, &[]);
    assert!(
        product_with_inverse_head(module, res_dft, &a_dft, key, 1, &[]),
        "the product runs the inverse head of the shapes it accepts"
    );
    idft_tail(module, res_dft);
}

/// `glwe_automorphism_add_reference` where [`fused`] takes the operands: the launch that normalizes the key switch reads
/// it through the automorphism and adds `a`. Returns `false`, having done nothing, for the others.
pub(crate) fn automorphism_add<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) -> bool
where
    R: GLWEToBackendMut<BE<RT>, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE<RT>, Rg> + GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg> + GLWENormalize<BE<RT>, Rg>,
{
    let (p, key) = (key.p(), key.to_backend_ref());
    let Some(sizes) = fused::<RT, _, _, _, Rg>(res, a, &key) else {
        return false;
    };
    check(module, "glwe_automorphism_add", res, a, p, &key, scratch);
    let (mut res_dft, scratch) =
        scratch
            .borrow()
            .take_vec_znx_dft_scratch::<Rg>(res.n().as_usize(), res.rank().as_usize() + 1, sizes.output);
    let (mut converted, mut scratch) = scratch.take_glwe_scratch(&sizes.layout);
    let a = if a.is_canonical() && a.base2k() == key.base2k() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(&mut converted, a, &mut scratch);
        converted.to_backend_ref()
    };
    product(
        module,
        "glwe_automorphism_add",
        &mut res_dft,
        &a,
        sizes.operand,
        &key,
        &mut scratch,
    );
    accumulate(module, res, &mut res_dft, &a, p);
    true
}

/// `glwe_automorphism_add_assign_reference`, as [`automorphism_add`]: the launch that writes `res` reads its operand at
/// other coefficients, so the limbs it adds are copied first unless a normalization has moved them.
pub(crate) fn automorphism_add_assign<RT: GpuRuntime, R, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE<RT>, Rg>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) -> bool
where
    R: GLWEToBackendMut<BE<RT>, Rg> + GLWEInfos,
    Module<BE<RT>>: GLWEAutomorphismReference<BE<RT>, Rg> + GLWENormalize<BE<RT>, Rg>,
{
    let (p, key) = (key.p(), key.to_backend_ref());
    let Some(sizes) = fused::<RT, _, _, _, Rg>(res, res, &key) else {
        return false;
    };
    check(module, "glwe_automorphism_add_assign", res, res, p, &key, scratch);
    let (mut res_dft, scratch) =
        scratch
            .borrow()
            .take_vec_znx_dft_scratch::<Rg>(res.n().as_usize(), res.rank().as_usize() + 1, sizes.output);
    let (mut a, mut scratch) = scratch.take_glwe_scratch(&sizes.layout);
    if res.is_canonical() && res.base2k() == key.base2k() {
        let source = GLWEToBackendRef::<BE<RT>, Rg>::to_backend_ref(res);
        if let Some(live) = precision_limbs::<BE<RT>, Rg>(source.data(), source.base2k(), source.k()) {
            copy_columns(a.data_mut(), &live);
        }
    } else {
        module.glwe_normalize(&mut a, res, &mut scratch);
    }
    let a = a.to_backend_ref();
    product(
        module,
        "glwe_automorphism_add_assign",
        &mut res_dft,
        &a,
        sizes.operand,
        &key,
        &mut scratch,
    );
    accumulate(module, res, &mut res_dft, &a, p);
    true
}

/// `sigma_p(x + (a_0, 0)) + a` into `res`, `x` the key-switched columns `res_dft` holds, normalized in one launch.
fn accumulate<RT: GpuRuntime, R, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    res_dft: &mut VecZnxDftBackendMut<'_, BE<RT>, Rg>,
    a: &GLWEBackendRef<'_, BE<RT>, Rg>,
    p: i64,
) where
    R: GLWEToBackendMut<BE<RT>, Rg> + GLWEInfos,
{
    let (res_base2k, res_k) = (res.base2k().as_usize(), res.k().as_usize());
    let live = precision_limbs::<BE<RT>, Rg>(a.data(), a.base2k(), a.k());
    res.set_canonical(true);
    idft_normalize_columns_after_inverse(
        module,
        res.to_backend_mut().data_mut(),
        res_base2k,
        res_k,
        0,
        res_dft,
        a.base2k().as_usize(),
        Some(Addend::Mapped {
            a: live.as_ref().and_then(columns_ref),
            bodies: 1,
            p,
        }),
        None,
    );
}

/// `AutomorphismImpl` as `poulpy_core::impl_automorphism_reference_full!` registers it, every method forwarding to its
/// reference body, except the plain [`automorphism`] and [`automorphism_assign`], and the additions [`automorphism_add`]
/// and [`automorphism_add_assign`] fuse where they can.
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
                $crate::core_automorphism::automorphism(module, res, a, key, scratch)
            }

            fn glwe_automorphism_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::core_automorphism::automorphism_assign(module, res, key, scratch)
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
                if !$crate::core_automorphism::automorphism_add(module, res, a, key, scratch) {
                    <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_add_reference(
                        module, res, a, key, scratch,
                    )
                }
            }

            fn glwe_automorphism_add_assign<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                if !$crate::core_automorphism::automorphism_add_assign(module, res, key, scratch) {
                    <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::automorphism::GLWEAutomorphismReference<$be, $ring>>::glwe_automorphism_add_assign_reference(
                        module, res, key, scratch,
                    )
                }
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
