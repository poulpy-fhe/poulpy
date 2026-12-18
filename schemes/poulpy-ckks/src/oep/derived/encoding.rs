//! Encodings validate their operands, then compose the selected slot transforms and coefficient codecs.
use poulpy_core::layouts::IntPolyInfos;
use poulpy_hal::layouts::{Module, Ring};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult as Result, SetCKKSInfos,
    api::{CKKSEncodingScalar, CKKSModuleInfos},
    layouts::{
        CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef, encoding_buffer_prefix,
        validation::{validate_coefficients, validate_slot_encoding, validate_transform},
    },
    oep::CKKSEncodingImpl,
};

/// Plan-cache key of the encoding plans at precision `F` on ring `Rg`.
struct CKKSEncodingPlanKey<F, Rg>(std::marker::PhantomData<fn() -> (F, Rg)>);

pub(crate) fn ckks_encode_slots_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &mut P, slots: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let count = validate_slot_encoding::<Rg>("ckks_encode_slots_into", module.max_n(), pt, slots.len())?;
    BE::ckks_encoding_buffer_slots_to_coeffs_assign(module, slots)?;
    BE::ckks_encode_coeffs_into(module, pt, &encoding_buffer_prefix(&mut slots.to_backend_mut(), count))
}

pub(crate) fn ckks_decode_slots_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &P, slots: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let count = validate_slot_encoding::<Rg>("ckks_decode_slots_into", module.max_n(), pt, slots.len())?;
    BE::ckks_decode_coeffs_into(module, pt, &mut encoding_buffer_prefix(&mut slots.to_backend_mut(), count))?;
    BE::ckks_encoding_buffer_coeffs_to_slots_assign(module, slots)
}

pub(crate) fn ckks_encode_coeffs_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &mut P, coeffs: &C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendRef<BE, F>,
{
    validate_coefficients("ckks_encode_coeffs_into", module.max_n(), pt, coeffs.len())?;
    BE::ckks_quantize_coeffs_into(module, pt, &coeffs.to_backend_ref())
}

pub(crate) fn ckks_decode_coeffs_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &P, coeffs: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    validate_coefficients("ckks_decode_coeffs_into", module.max_n(), pt, coeffs.len())?;
    BE::ckks_dequantize_coeffs_into(module, pt, &mut coeffs.to_backend_mut())
}

pub(crate) fn ckks_encoding_buffer_slots_to_coeffs_assign_derived<BE, F, C, Rg: Ring>(
    module: &Module<BE>,
    values: &mut C,
) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    validate_transform(
        "ckks_encoding_buffer_slots_to_coeffs_assign",
        2 * module.ckks_max_slots::<Rg>(),
        values.len(),
    )?;
    let mut values = values.to_backend_mut();
    BE::ckks_encoding_plan_cache(module).with_or_create::<CKKSEncodingPlanKey<F, Rg>, _, _>(
        || BE::ckks_encoding_plans_create(module).map_err(::anyhow::Error::from),
        |plans| BE::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(module, plans, &mut values),
    )?
}

pub(crate) fn ckks_encoding_buffer_coeffs_to_slots_assign_derived<BE, F, C, Rg: Ring>(
    module: &Module<BE>,
    values: &mut C,
) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    validate_transform(
        "ckks_encoding_buffer_coeffs_to_slots_assign",
        2 * module.ckks_max_slots::<Rg>(),
        values.len(),
    )?;
    let mut values = values.to_backend_mut();
    BE::ckks_encoding_plan_cache(module).with_or_create::<CKKSEncodingPlanKey<F, Rg>, _, _>(
        || BE::ckks_encoding_plans_create(module).map_err(::anyhow::Error::from),
        |plans| BE::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(module, plans, &mut values),
    )?
}
