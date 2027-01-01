//! Slot rotations use a direct key when available, otherwise a sequence of power-of-two rotations.
use poulpy_core::{
    CoreError,
    layouts::{
        GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos,
        prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
};
use poulpy_hal::layouts::{Module, Ring, ScratchArena};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSLayout, CKKSResult as Result, GLWEPlaintextInfos, SetCKKSInfos,
    api::CKKSCopyOps,
    ckks_ensure_operand, ckks_offset_unary,
    layouts::validation::{ensure_admissible_rotation, ensure_one_base2k, ensure_scratch},
    oep::CKKSRotateImpl,
    operand_rotation_galois_element,
    shaping::automorphism_input_k,
};

pub(crate) fn ckks_rotate_tmp_bytes_derived<BE: CKKSRotateImpl<Rg>, C: CKKSCtBounds, K: GGLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    ct_infos: &C,
    key_infos: &K,
) -> usize {
    BE::ckks_rotate_with_key_tmp_bytes(module, ct_infos, key_infos).max(module.ckks_copy_tmp_bytes(ct_infos, ct_infos))
}

pub(crate) fn ckks_rotate_into_tmp_bytes_derived<BE: CKKSRotateImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    dst: &impl CKKSCtBounds,
    src: &impl CKKSCtBounds,
    key: &impl GGLWEInfos,
) -> usize {
    BE::ckks_rotate_with_key_into_tmp_bytes(module, dst, src, key).max(module.ckks_copy_tmp_bytes(dst, src))
}

pub(crate) fn ckks_rotate_into_derived<BE, Dst, Src, H, Rg: Ring>(
    module: &Module<BE>,
    k: i64,
    dst: &mut Dst,
    src: &Src,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSRotateImpl<Rg>,
    H: GetAutomorphismKey<BE, Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    ensure_admissible_rotation("ckks_rotate_into", src.slot_layout(), k)?;
    let p = operand_rotation_galois_element::<_, Rg>("ckks_rotate_into", module, src.n().as_usize(), k)?;
    if ckks_offset_unary(dst, src) != 0 {
        ensure_one_base2k("ckks_rotate_into", src, dst)?;
    }
    if p == 1 {
        module.ckks_copy(dst, src, scratch)?;
        dst.set_noise(None);
        return Ok(());
    }
    rotate(module, k, p, dst, Some(src), keys, scratch)
}

pub(crate) fn ckks_rotate_assign_derived<BE, Dst, H, Rg: Ring>(
    module: &Module<BE>,
    k: i64,
    dst: &mut Dst,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSRotateImpl<Rg>,
    H: GetAutomorphismKey<BE, Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
{
    ensure_admissible_rotation("ckks_rotate_assign", dst.slot_layout(), k)?;
    let p = operand_rotation_galois_element::<_, Rg>("ckks_rotate_assign", module, dst.n().as_usize(), k)?;
    if p == 1 {
        dst.set_noise(None);
        return Ok(());
    }
    rotate(module, k, p, dst, None::<&Dst>, keys, scratch)
}

fn rotation_output(dst: &impl CKKSCtBounds, src: Option<&impl CKKSCtBounds>) -> Result<CKKSLayout> {
    let mut glwe_layout = dst.glwe_layout();
    let meta = if let Some(a) = src {
        ckks_ensure_operand!(
            "ckks_rotate_into",
            a.n() == dst.n() && a.rank() == dst.rank(),
            "rotation operands must share degree and rank"
        );
        glwe_layout.k = a.k().min(dst.k());
        a.meta()
    } else {
        dst.meta()
    };
    Ok(CKKSLayout { glwe_layout, meta })
}

fn rotation_step_bytes<BE: CKKSRotateImpl<Rg>, Rg: Ring>(
    op: &'static str,
    module: &Module<BE>,
    out: &impl CKKSCtBounds,
    src: Option<&impl CKKSCtBounds>,
    key: &GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>,
) -> Result<usize> {
    ckks_ensure_operand!(
        op,
        key.n() == out.n() && key.rank_in() == out.rank() && key.rank_out() == out.rank() && key.k_offset().as_usize() == 0,
        "incompatible rotation key layout"
    );
    Ok(if let Some(a) = src {
        BE::ckks_rotate_with_key_into_tmp_bytes(module, out, a, key)
    } else {
        BE::ckks_rotate_with_key_tmp_bytes(module, out, key)
    })
}

fn rotate<BE, Dst, Src, H, Rg: Ring>(
    module: &Module<BE>,
    k: i64,
    p: i64,
    dst: &mut Dst,
    mut src: Option<&Src>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSRotateImpl<Rg>,
    H: GetAutomorphismKey<BE, Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    let (op, first_k) = if let Some(a) = src {
        ("ckks_rotate_into", automorphism_input_k(dst, a))
    } else {
        ("ckks_rotate_assign", dst.k())
    };
    let next_k = src.map_or(dst.k(), |a| a.k().min(dst.k()));
    let n = src.map_or(dst.n(), |a| a.n());
    let chain = keys.rotation_keys(p, n, first_k, next_k).map_err(|error| match error {
        CoreError::RotationKeyLookup { step, k: width, source } => {
            CKKSCompositionError::automorphism_key_lookup(op, step.unwrap_or(k), width, *source)
        }
        source => CKKSCompositionError::automorphism_key_lookup(op, k, first_k.into(), source),
    })?;
    if chain.len() > 1 || src.is_some_and(|a| a.base2k() != dst.base2k()) {
        let out = rotation_output(dst, src)?;
        let mut input = src;
        let mut bytes = 0;
        for key in &chain {
            let step_bytes = if let Some(a) = input.take() {
                rotation_step_bytes(op, module, dst, Some(a), key)?
            } else {
                rotation_step_bytes(op, module, &out, None::<&Dst>, key)?
            };
            bytes = bytes.max(step_bytes);
        }
        ensure_scratch(op, scratch, bytes)?;
    }
    for key in &chain {
        if let Some(a) = src.take() {
            BE::ckks_rotate_with_key_into(module, dst, a, key, scratch)?;
        } else {
            BE::ckks_rotate_with_key_assign(module, dst, key, scratch)?;
        }
    }
    Ok(())
}
