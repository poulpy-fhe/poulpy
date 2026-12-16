//! The PaCo slot fold `Pr_{a→b}` (by multiplication); the fold by addition `Tr_{a→b}` is `ckks_inner_sum_assign`.

use crate::{CKKSResult as Result, ckks_ensure, operand_cyclotomic_order};
use poulpy_core::{
    GLWEBytesOf,
    layouts::{
        GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LWEInfos, TorusPrecision,
        prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
};
use poulpy_hal::layouts::{CyclotomicOrder, Module, ScratchArena, Standard, galois_element};

use crate::{
    CKKSCompositionError, CKKSCtBounds, SetCKKSInfos,
    api::{CKKSMulOps, CKKSRotateOps},
    layouts::ScratchArenaTakeCKKSCiphertext,
    layouts::slots::fold_rotations,
    mul_ct_params_raw,
    oep::{CKKSMulImpl, CKKSRotateImpl},
};

pub(super) fn ckks_slot_product_assign_tmp_bytes<BE, C, K, T>(
    module: &Module<BE>,
    ct_infos: &C,
    key_infos: &K,
    tsk_infos: &T,
) -> usize
where
    BE: CKKSRotateImpl + CKKSMulImpl,
    C: CKKSCtBounds,
    K: GGLWEInfos,
    T: GGLWEInfos,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(ct_infos))
        .checked_add(
            module
                .ckks_rotate_tmp_bytes(ct_infos, key_infos)
                .max(module.ckks_mul_tmp_bytes(ct_infos, ct_infos, ct_infos, tsk_infos)),
        )
        .expect("ckks_slot_product_assign_tmp_bytes: the byte count overflows usize")
}

pub(super) fn ckks_slot_product_assign<BE, Dst, H, TH>(
    module: &Module<BE>,
    ct: &mut Dst,
    a: usize,
    b: usize,
    keys: &H,
    tsk: &TH,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: CKKSRotateImpl + CKKSMulImpl,
    Dst: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    H: GetAutomorphismKey<BE>,
    TH: GetTensorKey<BE>,
{
    const OP: &str = "ckks_slot_product_assign";
    let n = ct.n().as_usize();
    let rotations = checked_fold_rotations(OP, n, a, b)?;
    if rotations.is_empty() {
        return Ok(());
    }
    // Step `i` rotates and multiplies at the width the `i` products before it leave `ct` at.
    let log_delta = ct.log_delta();
    let mut k = ct.k().as_usize();
    let mut bytes = 0;
    for &rotation in &rotations {
        let width = TorusPrecision(u32::try_from(k).expect("a ciphertext width fits u32"));
        let key = rotation_key(OP, module, n, keys, rotation, width)?;
        let tensor_key = tsk
            .get_tensor_key(width)
            .map_err(|source| CKKSCompositionError::tensor_key_lookup(OP, width.into(), source))?;
        bytes = bytes.max(ckks_slot_product_assign_tmp_bytes(module, &*ct, &key, &tensor_key));
        let (log_budget, product_log_delta, _) = mul_ct_params_raw(OP, k, log_delta, k, log_delta, k)?;
        k = log_budget + product_log_delta;
    }
    ckks_ensure!(scratch.available() >= bytes, "{OP}: scratch below its query");
    scratch.scope(|scratch_local| {
        let (mut tmp, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(ct);
        for k in rotations {
            module.ckks_rotate_into(k, &mut tmp, ct, keys, &mut scratch_local.borrow())?;
            module.ckks_mul_assign(ct, &tmp, tsk, &mut scratch_local.borrow())?;
        }
        Ok(())
    })
}

/// The automorphism key of a fold rotation of a ciphertext of degree `n` at `k`.
fn rotation_key<'k, BE, M, H>(
    op: &'static str,
    module: &M,
    n: usize,
    keys: &'k H,
    rotation: i64,
    k: TorusPrecision,
) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'k, BE>>
where
    BE: poulpy_hal::layouts::Backend,
    M: CyclotomicOrder,
    H: GetAutomorphismKey<BE>,
{
    let order = operand_cyclotomic_order::<_, Standard>(op, module, n)?;
    keys.get_automorphism_key(galois_element(rotation, order), k)
        .map_err(|source| CKKSCompositionError::automorphism_key_lookup(op, rotation, k.into(), source).into())
}

/// Validates the fold bounds against the slot count of a ciphertext of degree `n` and returns the
/// rotation schedule.
fn checked_fold_rotations(op: &'static str, n: usize, a: usize, b: usize) -> Result<Vec<i64>> {
    if !(a.is_power_of_two() && b.is_power_of_two() && b <= a && a <= n / 2) {
        return Err(CKKSCompositionError::InvalidOperand {
            op,
            reason: "the fold bounds are not powers of two with b <= a and a at most the slot count".into(),
        }
        .into());
    }
    Ok(fold_rotations(a, b))
}
