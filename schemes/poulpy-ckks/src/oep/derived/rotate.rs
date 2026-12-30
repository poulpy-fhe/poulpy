//! Slot rotations use a direct key when available, otherwise a sequence of power-of-two rotations.
use arrayvec::ArrayVec;
use poulpy_core::{
    CoreError,
    layouts::{
        GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos,
        prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
};
use poulpy_hal::layouts::{MAX_RING_DEGREE, Module, Ring, ScratchArena};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSLayout, CKKSResult as Result, GLWEPlaintextInfos, SetCKKSInfos,
    api::CKKSCopyOps,
    ckks_ensure_operand, ckks_offset_unary,
    layouts::validation::{ensure_admissible_rotation, ensure_one_base2k, ensure_scratch},
    oep::CKKSRotateImpl,
    operand_rotation_galois_element,
    shaping::automorphism_input_k,
    slots_of_degree,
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
    let switch_k = automorphism_input_k(dst, src);
    match keys.get_automorphism_key(p, switch_k) {
        Ok(key) => {
            if src.base2k() != dst.base2k() {
                rotation_output(dst, Some(src))?;
                let bytes = rotation_step_bytes("ckks_rotate_into", module, dst, Some(src), &key)?;
                ensure_scratch("ckks_rotate_into", scratch, bytes)?;
            }
            BE::ckks_rotate_with_key_into(module, dst, src, &key, scratch)
        }
        Err(source) => rotate_binary(module, k, dst, Some(src), keys, source, scratch),
    }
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
    match keys.get_automorphism_key(p, dst.k()) {
        Ok(key) => BE::ckks_rotate_with_key_assign(module, dst, &key, scratch),
        Err(source) => rotate_binary(module, k, dst, None::<&Dst>, keys, source, scratch),
    }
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

fn rotate_binary<BE, Dst, Src, H, Rg: Ring>(
    module: &Module<BE>,
    k: i64,
    dst: &mut Dst,
    mut src: Option<&Src>,
    keys: &H,
    source: CoreError,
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
    if !matches!(source, CoreError::MissingAutomorphismKey { .. }) {
        return Err(CKKSCompositionError::automorphism_key_lookup(op, k, first_k.into(), source).into());
    }
    let out = rotation_output(dst, src)?;
    let slots = slots_of_degree::<Rg>(out.n().as_usize()) as i64;
    let forward = k.rem_euclid(slots);
    let backward = forward - slots;
    let mut candidates = [forward, backward];
    if backward.unsigned_abs().count_ones() < forward.count_ones() {
        candidates.swap(0, 1);
    }

    // Keep the checked views so a key source is never queried again after the first write.
    let mut chain = ArrayVec::<_, { MAX_RING_DEGREE.ilog2() as usize }>::new();
    'candidate: for shift in candidates {
        let mut bits = shift.unsigned_abs();
        if bits.is_power_of_two() {
            continue;
        }
        chain.clear();
        let mut bytes = 0;
        let mut input = src;
        while bits != 0 {
            let step = shift.signum() * (1i64 << bits.trailing_zeros());
            bits &= bits - 1;
            let p = operand_rotation_galois_element::<_, Rg>(op, module, out.n().as_usize(), step)?;
            // Only the first switch can narrow a replicated source under its shaping scale.
            let step_k = if chain.is_empty() { first_k } else { out.k() };
            let key = match keys.get_automorphism_key(p, step_k) {
                Ok(key) => key,
                Err(CoreError::MissingAutomorphismKey { .. }) => continue 'candidate,
                Err(source) => {
                    return Err(CKKSCompositionError::automorphism_key_lookup(op, step, step_k.into(), source).into());
                }
            };
            let step_bytes = if let Some(a) = input.take() {
                rotation_step_bytes(op, module, dst, Some(a), &key)?
            } else {
                rotation_step_bytes(op, module, &out, None::<&Dst>, &key)?
            };
            bytes = bytes.max(step_bytes);
            chain.push(key);
        }
        ensure_scratch(op, scratch, bytes)?;
        for key in &chain {
            if let Some(a) = src.take() {
                BE::ckks_rotate_with_key_into(module, dst, a, key, scratch)?;
            } else {
                BE::ckks_rotate_with_key_assign(module, dst, key, scratch)?;
            }
        }
        return Ok(());
    }
    Err(CKKSCompositionError::automorphism_key_lookup(op, k, first_k.into(), source).into())
}
