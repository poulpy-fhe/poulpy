//! Encryption scales the plaintext by `1/t` and runs the core encryption; decryption runs
//! the core decryption, scales by `t` and flattens. Both validate their operands first.

#![allow(clippy::too_many_arguments)]

use anyhow::Result;
use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk, ScratchArenaTakeGLWEPlaintext,
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    layouts::{Module, ScratchArena},
    source::Source,
};

use crate::{
    layouts::{
        GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SetGBFVInfos,
        validation::{check_decryption_operands, check_encryption_operands, check_encryption_scratch},
    },
    oep::GBFVEncryptionImpl,
};

/// A torus plaintext of the layout of `ct_infos` beside `nested`.
fn with_phase<BE, A>(module: &Module<BE>, ct_infos: &A, nested: usize) -> usize
where
    BE: GBFVEncryptionImpl,
    A: GLWEInfos,
    Module<BE>: GLWEPlaintextBytesOf<BE>,
{
    BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(ct_infos))
        .checked_add(nested)
        .expect("gbfv encryption: scratch size overflows usize")
}

pub(crate) fn gbfv_encrypt_sk_tmp_bytes_derived<BE, A>(
    module: &Module<BE>,
    ct_infos: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> usize
where
    BE: GBFVEncryptionImpl,
    A: GLWEInfos,
    Module<BE>: GLWEEncryptSk<BE> + GLWEPlaintextBytesOf<BE>,
{
    let hook: usize = BE::gbfv_ptxt_mod_with_plan_tmp_bytes(module, ct_infos.n().as_usize(), ptxt_mod.plans());
    with_phase(module, ct_infos, module.glwe_encrypt_sk_tmp_bytes(ct_infos).max(hook))
}

pub(crate) fn gbfv_encrypt_sk_derived<BE, C, P, S>(
    module: &Module<BE>,
    ct: &mut C,
    pt: &P,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &S,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncryptionImpl,
    C: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    P: GBFVPlaintextToBackendRef<BE>,
    S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    Module<BE>: GLWEEncryptSk<BE> + GLWEPlaintextBytesOf<BE>,
{
    check_encryption_operands(module, &*ct, sk, pt.n().as_usize(), ptxt_mod.ptxt_mod().n())?;
    check_encryption_scratch(BE::gbfv_encrypt_sk_tmp_bytes(module, &*ct, ptxt_mod), scratch.available())?;
    let (mut scaled, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&*ct);
    {
        let a = GLWEToBackendRef::<BE>::to_backend_ref(pt);
        let mut res = GLWEToBackendMut::<BE>::to_backend_mut(&mut scaled);
        BE::gbfv_scale_by_ptxt_mod_inverse_with_plan(module, ptxt_mod.plans(), &mut res, &a, &mut rest);
    }
    module.glwe_encrypt_sk(ct, &scaled, sk, source_xe, source_xa, &mut rest);
    ct.set_ptxt_mod(ptxt_mod.ptxt_mod().clone());
    Ok(())
}

pub(crate) fn gbfv_decrypt_tmp_bytes_derived<BE, A>(
    module: &Module<BE>,
    ct_infos: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> usize
where
    BE: GBFVEncryptionImpl,
    A: GLWEInfos,
    Module<BE>: GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>,
{
    let hook: usize = BE::gbfv_ptxt_mod_with_plan_tmp_bytes(module, ct_infos.n().as_usize(), ptxt_mod.plans());
    with_phase(module, ct_infos, module.glwe_decrypt_tmp_bytes(ct_infos).max(hook))
}

pub(crate) fn gbfv_decrypt_derived<BE, P, C, S>(
    module: &Module<BE>,
    pt: &mut P,
    ct: &C,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &S,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncryptionImpl,
    P: GBFVPlaintextToBackendMut<BE>,
    C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    Module<BE>: GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>,
{
    check_decryption_operands(module, &*pt, ct, sk, ptxt_mod)?;
    let tmp_bytes: usize = BE::gbfv_decrypt_tmp_bytes(module, ct, ptxt_mod);
    check_encryption_scratch(tmp_bytes, scratch.available())?;
    {
        let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(ct);
        module.glwe_decrypt(ct, &mut phase, sk, &mut rest);
        let a = GLWEToBackendRef::<BE>::to_backend_ref(&phase);
        let mut res = GLWEToBackendMut::<BE>::to_backend_mut(pt);
        BE::gbfv_scale_by_ptxt_mod_and_flatten_with_plan(module, ptxt_mod.plans(), &mut res, &a, &mut rest);
    }
    scratch.wipe(tmp_bytes);
    Ok(())
}
