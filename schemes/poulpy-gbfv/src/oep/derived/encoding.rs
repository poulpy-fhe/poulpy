//! Encodings validate their operands, then run the selected hook under the encoder's plans.

use anyhow::Result;
use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef, LWEInfos};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, GBFVResiduesToBackendMut,
        GBFVResiduesToBackendRef,
        validation::{check_operands, check_plaintext_width, check_scratch},
    },
    oep::GBFVEncodingImpl,
};

pub(crate) fn gbfv_encoding_tmp_bytes_derived<BE: GBFVEncodingImpl>(
    module: &Module<BE>,
    n: usize,
    encoder: &GBFVBatchEncoder<BE>,
) -> usize {
    BE::gbfv_encoding_with_plan_tmp_bytes(module, n, encoder.plans())
}

pub(crate) fn gbfv_encode_slots_derived<BE, R, A>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    encoder: &GBFVBatchEncoder<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncodingImpl,
    R: GBFVPlaintextToBackendMut<BE>,
    A: GBFVResiduesToBackendRef<BE>,
{
    check_operands(module, encoder, res.n().as_usize(), a)?;
    check_plaintext_width(encoder, res)?;
    check_scratch(
        "batch encoder",
        BE::gbfv_encoding_tmp_bytes(module, a.n(), encoder),
        scratch.available(),
    )?;
    let a = a.to_backend_ref();
    let mut res = GLWEToBackendMut::<BE>::to_backend_mut(res);
    BE::gbfv_encode_slots_with_plan(module, encoder.plans(), &mut res, &a, scratch);
    Ok(())
}

pub(crate) fn gbfv_decode_slots_derived<BE, R, A>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    encoder: &GBFVBatchEncoder<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncodingImpl,
    R: GBFVResiduesToBackendMut<BE>,
    A: GBFVPlaintextToBackendRef<BE>,
{
    check_operands(module, encoder, a.n().as_usize(), res)?;
    check_scratch(
        "batch encoder",
        BE::gbfv_encoding_tmp_bytes(module, res.n(), encoder),
        scratch.available(),
    )?;
    let a = GLWEToBackendRef::<BE>::to_backend_ref(a);
    let mut res = res.to_backend_mut();
    BE::gbfv_decode_slots_with_plan(module, encoder.plans(), &mut res, &a, scratch);
    Ok(())
}
