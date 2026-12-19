//! PaCo branch encoding composes the selected copy, rotation and coefficient encoder.
use anyhow::Context;
use poulpy_core::{GLWEBytesOf, GLWERotate, layouts::GLWEToBackendRef, oep::GLWERotateImpl};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    CKKSCtBounds, CKKSLayout, CKKSResult as Result,
    api::{CKKSCopyOps, CKKSPaCoScalar},
    ckks_ensure, ckks_ensure_operand, invalid_operand,
    layouts::{
        PaCoContext, ScratchArenaTakeCKKSCiphertext,
        validation::{paco_branch_schedule, validate_paco_input, validate_storage_capacity},
    },
    oep::{CKKSCopyImpl, CKKSEncodingImpl, CKKSPaCoCoeffEncodingImpl},
};

/// The workspace of [`with_paco_branch`] with the selected coefficient encoder.
pub fn with_paco_branch_tmp_bytes<BE, F, Src>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shifted: bool,
) -> Result<usize>
where
    BE: CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + CKKSCopyImpl + GLWERotateImpl,
    Src: CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    validate_storage_capacity("PaCo input", input)
        .map_err(|e| invalid_operand("ckks_paco_branch_coeff_encodings_tmp_bytes", e))?;
    if !shifted {
        return BE::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module, context, input);
    }
    // The rotated copy is carved at the active width, even on a wider input allocation.
    let rotated = CKKSLayout {
        glwe_layout: input.glwe_layout(),
        meta: input.meta(),
    };
    Ok(BE::scratch_aligned(module.glwe_bytes_of_from_infos(&rotated))
        .checked_add(
            BE::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module, context, &rotated)?
                .max(module.ckks_copy_tmp_bytes(&rotated, input))
                .max(module.glwe_rotate_tmp_bytes()),
        )
        .context("PaCo encoding scratch size overflows usize")?)
}

/// Runs a backend encoder after the scheduled branch rotation, using the original view at shift zero.
pub fn with_paco_branch<BE, F, Src, T>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shift: i64,
    scratch: &mut ScratchArena<'_, BE>,
    encode: impl FnOnce(&crate::layouts::CKKSCiphertextViewRef<'_, BE>, &mut ScratchArena<'_, BE>) -> Result<T>,
) -> Result<T>
where
    BE: CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + CKKSCopyImpl + GLWERotateImpl,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    use crate::layouts::CKKSCiphertextViewRef;
    const OP: &str = "ckks_paco_branch_coeff_encodings";
    validate_paco_input(OP, module, context.plan(), input)?;
    let (count, stride) = paco_branch_schedule(OP, context.plan(), input.log_sparsity())?;
    ckks_ensure_operand!(
        OP,
        usize::try_from(shift).is_ok_and(|s| s.is_multiple_of(stride) && s / stride < count),
        "PaCo shift is outside the branch schedule"
    );
    ckks_ensure!(
        scratch.available() >= BE::ckks_paco_branch_coeff_encodings_tmp_bytes(module, input, context, shift != 0)?,
        "PaCo branch encoding: scratch below its query"
    );
    if shift == 0 {
        return encode(&CKKSCiphertextViewRef::of(&input.to_backend_ref()), scratch);
    }
    let (mut rotated, mut rest) = scratch.borrow().take_ckks_ciphertext_like_scratch(input);
    module.ckks_copy(&mut rotated, input, &mut rest.borrow())?;
    module.glwe_rotate_assign(-shift, &mut rotated, &mut rest.borrow());
    encode(&CKKSCiphertextViewRef::of(&rotated.to_backend_ref()), &mut rest)
}
