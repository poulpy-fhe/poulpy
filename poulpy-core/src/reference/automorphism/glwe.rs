//! Portable algorithms expressed with HAL operations.
//! Inter-family core operations dispatch through the selected backend hooks.

#![allow(private_bounds)]
use crate::api::{GLWEAutomorphism, GLWEKeyswitch, GLWENormalize};

use crate::api::GLWEBytesOf;
use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, VecZnxAutomorphismAssign,
        VecZnxAutomorphismAssignTmpBytes, VecZnxBigAddSmallAssign, VecZnxBigAutomorphismAssign,
        VecZnxBigAutomorphismAssignTmpBytes, VecZnxBigBytesOf, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes,
        VecZnxBigSubSmallAssign, VecZnxBigSubSmallNegateAssign, VecZnxDftBytesOf, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes,
    },
    layouts::{Backend, Module, Ring, ScratchArena, VecZnxBigToBackendRef, VecZnxDftToBackendRef},
};

use crate::layouts::operand_degree;
use crate::{
    ScratchArenaTakeGLWE,
    gadget::{gglwe_gadget_dft_apply_tmp_bytes, gglwe_gadget_input_size, gglwe_product_output_size, precision_limbs},
    layouts::{
        Dnum, GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetGaloisElement, LWEInfos, TorusPrecision,
        digits_aligned,
        prepared::{GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPreparedBackendRef},
    },
    oep::GGLWEProductDigitsStridedImpl,
    reference::{
        automorphism::GLWEAutomorphismReference,
        keyswitching::{
            GLWEKeyswitchInternal,
            glwe::{glwe_canonical_at_radix, glwe_keyswitch_from_operand, glwe_keyswitch_operand, glwe_keyswitch_operand_size},
        },
    },
};

pub fn glwe_automorphism_tmp_bytes_reference<BE, M, R, A, K, Rg: Ring>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + ModuleN
        + GLWEKeyswitch<BE, Rg>
        + VecZnxAutomorphismAssignTmpBytes
        + VecZnxBigAutomorphismAssignTmpBytes
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    operand_degree(module.n(), &[res_infos.n(), a_infos.n(), key_infos.n()]);

    // The plain and assign variants call the dispatched keyswitch, then rotate the
    // destination in place; the two stages do not overlap.
    let lvl_plain: usize = module
        .glwe_keyswitch_tmp_bytes(res_infos, a_infos, key_infos)
        .max(module.vec_znx_automorphism_assign_tmp_bytes());

    // The accumulating variants never call glwe_keyswitch: they normalize an operand not
    // canonical at the key radix into a conv buffer at that radix and drive glwe_keyswitch_internal themselves, so
    // their scratch is sized here rather than read off any keyswitch implementation.
    // Layout: res_dft | a_conv | max(normalize, ks_internal, res_big + compute).
    let cols: usize = res_infos.rank().as_usize() + 1;
    let mask_cols: usize = a_infos.rank().as_usize();
    let a_conv_infos: GLWELayout = GLWELayout {
        n: a_infos.n(),
        base2k: key_infos.base2k(),
        k: a_infos.k(),
        rank: a_infos.rank(),
    };
    let output_size: usize = gglwe_product_output_size(res_infos, &a_conv_infos, key_infos);
    let a_dft_size: usize = a_conv_infos.size();

    let lvl_dft: usize = module.vec_znx_dft_bytes_of(module.n(), cols, output_size);
    let lvl_conv: usize = module.glwe_bytes_of_from_infos(&a_conv_infos);
    let lvl_big: usize = module.vec_znx_big_bytes_of(module.n(), cols, output_size)
        + module
            .vec_znx_idft_apply_tmp_bytes()
            .max(module.vec_znx_big_automorphism_assign_tmp_bytes())
            .max(module.vec_znx_big_normalize_tmp_bytes());
    let lvl_accumulate: usize = lvl_dft
        + lvl_conv
        + module
            .glwe_normalize_tmp_bytes()
            .max(module.glwe_keyswitch_internal_from_sizes_tmp_bytes(mask_cols, output_size, a_dft_size, key_infos))
            .max(lvl_big);

    lvl_plain.max(lvl_accumulate)
}

pub fn glwe_automorphism_reference<BE, M, R, A, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEAutomorphismReference<BE, Rg> + GLWEKeyswitch<BE, Rg> + VecZnxAutomorphismAssign<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism", a.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, a, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, a, &key)
    );

    module.glwe_keyswitch(res, a, &key, scratch);
    let cols = res.rank().as_usize() + 1;
    let mut res_ref = res.to_backend_mut();
    for i in 0..cols {
        module.vec_znx_automorphism_assign(p, &mut res_ref.data, i, &mut scratch.borrow());
    }
}

pub fn glwe_automorphism_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEAutomorphismReference<BE, Rg> + GLWEKeyswitch<BE, Rg> + VecZnxAutomorphismAssign<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_assign", res.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, res, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, res, &key)
    );

    module.glwe_keyswitch_assign(res, &key, scratch);

    let cols = res.rank().as_usize() + 1;
    let mut res_ref = res.to_backend_mut();
    for i in 0..cols {
        module.vec_znx_automorphism_assign(p, &mut res_ref.data, i, &mut scratch.borrow());
    }
}

pub fn glwe_automorphism_add_reference<BE, M, R, A, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_add", a.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, a, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, a, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut a_layout = a.glwe_layout();
    a_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &a_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut a_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&a_layout);
    let a_norm = glwe_canonical_at_radix(module, &mut a_conv, a, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&a_norm.data, a_norm.base2k(), a_norm.k());

    {
        let mut scratch = scratch_2;
        module.glwe_keyswitch_internal(&mut res_dft, &&a_norm, &key, &mut scratch);
        let (mut res_big, mut scratch) = scratch
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }
        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }

        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_add_small_assign(&mut res_big, i, live, i);
            }
        }

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

pub fn glwe_automorphism_add_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_add_assign", res.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, res, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, res, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut res_layout = res.glwe_layout();
    res_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &res_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut res_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&res_layout);
    let res_norm = glwe_canonical_at_radix(module, &mut res_conv, res, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&res_norm.data, res_norm.base2k(), res_norm.k());
    module.glwe_keyswitch_internal(&mut res_dft, &&res_norm, &key, &mut scratch_2);

    {
        let (mut res_big, mut scratch) = scratch_2
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }
        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }

        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_add_small_assign(&mut res_big, i, live, i);
            }
        }
        drop(live);
        drop(res_norm);

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

pub fn glwe_automorphism_sub_reference<BE, M, R, A, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_sub", a.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, a, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, a, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut a_layout = a.glwe_layout();
    a_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &a_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut a_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&a_layout);
    let a_norm = glwe_canonical_at_radix(module, &mut a_conv, a, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&a_norm.data, a_norm.base2k(), a_norm.k());

    {
        let mut scratch = scratch_2;
        module.glwe_keyswitch_internal(&mut res_dft, &&a_norm, &key, &mut scratch);
        let (mut res_big, mut scratch) = scratch
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }

        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_sub_small_assign(&mut res_big, i, live, i);
            }
        }

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

pub fn glwe_automorphism_sub_negate_reference<BE, M, R, A, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigSubSmallNegateAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_sub_negate", a.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, a, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, a, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut a_layout = a.glwe_layout();
    a_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &a_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut a_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&a_layout);
    let a_norm = glwe_canonical_at_radix(module, &mut a_conv, a, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&a_norm.data, a_norm.base2k(), a_norm.k());

    {
        let mut scratch = scratch_2;
        module.glwe_keyswitch_internal(&mut res_dft, &&a_norm, &key, &mut scratch);
        let (mut res_big, mut scratch) = scratch
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }

        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_sub_small_negate_assign(&mut res_big, i, live, i);
            }
        }

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

pub fn glwe_automorphism_sub_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_sub_assign", res.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, res, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, res, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut res_layout = res.glwe_layout();
    res_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &res_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut res_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&res_layout);
    let res_norm = glwe_canonical_at_radix(module, &mut res_conv, res, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&res_norm.data, res_norm.base2k(), res_norm.k());
    module.glwe_keyswitch_internal(&mut res_dft, &&res_norm, &key, &mut scratch_2);

    {
        let (mut res_big, mut scratch) = scratch_2
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }

        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_sub_small_assign(&mut res_big, i, live, i);
            }
        }
        drop(live);
        drop(res_norm);

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

pub fn glwe_automorphism_sub_negate_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEAutomorphismReference<BE, Rg>
        + GLWEKeyswitch<BE, Rg>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigSubSmallNegateAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    let p = key.p();
    let key = key.to_backend_ref();
    crate::layouts::assert_key_covers("glwe_automorphism_sub_negate_assign", res.k(), &key);
    assert!(
        scratch.available() >= module.glwe_automorphism_tmp_bytes_reference(res, res, &key),
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_tmp_bytes: {}",
        scratch.available(),
        module.glwe_automorphism_tmp_bytes_reference(res, res, &key)
    );

    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let mut res_layout = res.glwe_layout();
    res_layout.base2k = key.base2k();
    let output_size = gglwe_product_output_size(res, &res_layout, &key);
    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);
    let (mut res_conv, mut scratch_2) = scratch_1.take_glwe_scratch(&res_layout);
    let res_norm = glwe_canonical_at_radix(module, &mut res_conv, res, &mut scratch_2);
    let live = precision_limbs::<BE, Rg>(&res_norm.data, res_norm.base2k(), res_norm.k());
    module.glwe_keyswitch_internal(&mut res_dft, &&res_norm, &key, &mut scratch_2);

    {
        let (mut res_big, mut scratch) = scratch_2
            .borrow()
            .take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, scratch));
        }

        if let Some(live) = &live {
            module.vec_znx_big_add_small_assign(&mut res_big, 0, live, 0);
        }
        for i in 0..cols {
            scratch = scratch.apply_mut(|scratch| module.vec_znx_big_automorphism_assign(p, &mut res_big, i, scratch));
            if let Some(live) = &live {
                module.vec_znx_big_sub_small_negate_assign(&mut res_big, i, live, i);
            }
        }
        drop(live);
        drop(res_norm);

        let res_big_ref = res_big.to_backend_ref();
        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            module.vec_znx_big_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &res_big_ref,
                key_base2k,
                i,
                None,
                &mut scratch.borrow(),
            );
        }
    }
}

/// Whether [`glwe_automorphism_many_reference`] switches `a` by `key` from a shared gadget operand: the key switch's
/// operand path, a key at the radix of `a` and without row offset.
fn hoists<A: GLWEInfos, K: GGLWEInfos>(a: &A, key: &K) -> bool {
    a.base2k() == key.base2k() && key.k_offset().0 == 0
}

/// The gadget operand a hoisted key reads: the input limbs for whole-limb digits, its digit grid otherwise.
fn operand_class<K: GGLWEInfos>(key: &K) -> Option<(TorusPrecision, Dnum)> {
    (!digits_aligned(key.base2k(), key.k_digit())).then(|| (key.k_digit(), key.dnum()))
}

pub fn glwe_automorphism_many_tmp_bytes_reference<BE, R, A, K, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEAutomorphism<BE, Rg>
        + GLWEBytesOf<BE>
        + GLWENormalize<BE, Rg>
        + ModuleN
        + VecZnxAutomorphismAssignTmpBytes
        + VecZnxDftBytesOf
        + VecZnxGadgetDecomposeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let n = operand_degree(module.n(), &[res_infos.n(), a_infos.n(), key_infos.n()]);
    let single = module.glwe_automorphism_tmp_bytes(res_infos, a_infos, key_infos);
    if !hoists(a_infos, key_infos) {
        return single;
    }
    let (base2k, k_digit, dnum) = (key_infos.base2k(), key_infos.k_digit(), key_infos.dnum());
    let operand_size = gglwe_gadget_input_size(base2k, k_digit, dnum, a_infos.k(), a_infos.size());
    let product_size = gglwe_product_output_size(res_infos, a_infos, key_infos);
    let switch = BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, res_infos.rank().as_usize() + 1, product_size))
        + BE::gglwe_product_idft_normalize_tmp_bytes(module, res_infos.size(), product_size, operand_size, key_infos)
            .max(module.vec_znx_automorphism_assign_tmp_bytes());
    let operand = BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, a_infos.rank().as_usize(), operand_size))
        + gglwe_gadget_dft_apply_tmp_bytes::<BE, _>(module, base2k, k_digit, dnum, a_infos.k(), a_infos.size()).max(switch);
    let hoisted = BE::scratch_aligned(module.glwe_bytes_of_from_infos(a_infos)) + module.glwe_normalize_tmp_bytes().max(operand);
    single.max(hoisted)
}

/// `res[t] = sigma(a)` by `keys[t]` for every `t`, each output [`glwe_automorphism_reference`] of `a` by its key bit
/// for bit. The keys at the radix of `a` without row offset share one gadget operand per digit layout, taken from `a`
/// normalized once; the others run [`GLWEAutomorphism::glwe_automorphism`].
pub fn glwe_automorphism_many_reference<BE, R, A, Rg: Ring>(
    module: &Module<BE>,
    res: &mut [&mut R],
    a: &A,
    keys: &[&GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEAutomorphism<BE, Rg>
        + GLWEBytesOf<BE>
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + ModuleN
        + VecZnxAutomorphismAssign<BE, Rg>
        + VecZnxAutomorphismAssignTmpBytes
        + VecZnxDftBytesOf
        + VecZnxGadgetDecomposeTmpBytes,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert!(
        res.len() == keys.len(),
        "glwe_automorphism_many: res and keys differ in length"
    );
    for (res, key) in res.iter().zip(keys) {
        let key = key.to_backend_ref();
        operand_degree(module.n(), &[res.n(), a.n(), key.n()]);
        assert_eq!(
            a.rank(),
            key.rank_in(),
            "a.rank(): {} != key.rank_in(): {}",
            a.rank(),
            key.rank_in()
        );
        assert_eq!(
            res.rank(),
            key.rank_out(),
            "res.rank(): {} != key.rank_out(): {}",
            res.rank(),
            key.rank_out()
        );
        crate::layouts::assert_key_covers("glwe_automorphism_many", a.k(), &key);
    }
    let bytes = res
        .iter()
        .zip(keys)
        .map(|(res, key)| glwe_automorphism_many_tmp_bytes_reference(module, &**res, a, &key.to_backend_ref()))
        .max()
        .unwrap_or(0);
    assert!(
        scratch.available() >= bytes,
        "scratch.available(): {} < GLWEAutomorphism::glwe_automorphism_many_tmp_bytes: {}",
        scratch.available(),
        bytes
    );

    for (res, key) in res.iter_mut().zip(keys) {
        if !hoists(a, &key.to_backend_ref()) {
            module.glwe_automorphism(&mut **res, a, key, &mut scratch.borrow());
        }
    }

    let (mut a_tmp, mut scratch_1) = scratch.borrow().take_glwe_scratch(a);
    let a = if a.is_canonical() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(&mut a_tmp, a, &mut scratch_1.borrow());
        a_tmp.to_backend_ref()
    };
    let class_of = |t: usize| {
        let key = keys[t].to_backend_ref();
        hoists(&a, &key).then(|| operand_class(&key))
    };
    for first in 0..keys.len() {
        let class = class_of(first);
        if class.is_none() || (0..first).any(|t| class_of(t) == class) {
            continue;
        }
        let first_key = keys[first].to_backend_ref();
        let (mut a_dft, mut scratch_2) = scratch_1.borrow().take_vec_znx_dft_scratch(
            a.n().as_usize(),
            a.rank().as_usize(),
            glwe_keyswitch_operand_size(&a, &first_key),
        );
        glwe_keyswitch_operand(module, &mut a_dft, &&a, &first_key, &mut scratch_2);
        let a_dft = a_dft.to_backend_ref();
        for t in first..keys.len() {
            if class_of(t) != class {
                continue;
            }
            let p = keys[t].p();
            let key = keys[t].to_backend_ref();
            let res = &mut *res[t];
            let cols = res.rank().as_usize() + 1;
            let (mut res_dft, mut scratch_3) =
                scratch_2
                    .borrow()
                    .take_vec_znx_dft_scratch(res.n().as_usize(), cols, gglwe_product_output_size(res, &a, &key));
            glwe_keyswitch_from_operand(module, res, &mut res_dft, &a, &a_dft, &key, &mut scratch_3);
            let mut res_ref = res.to_backend_mut();
            for i in 0..cols {
                module.vec_znx_automorphism_assign(p, &mut res_ref.data, i, &mut scratch_3.borrow());
            }
        }
    }
}
