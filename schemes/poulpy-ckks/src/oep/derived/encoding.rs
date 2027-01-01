//! Encodings validate their operands, then compose the selected slot transforms and coefficient codecs.
use poulpy_core::layouts::{GLWEInfos, IntPolyInfos};
use poulpy_hal::layouts::{Backend, Module, Ring};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult as Result, SetCKKSInfos,
    api::{CKKSEncodingScalar, CKKSModuleInfos},
    ckks_ensure_operand,
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef, encoding_buffer_prefix,
        slot_coeff_count,
    },
    oep::CKKSEncodingImpl,
    slots_of_degree,
};

/// Plan-cache key of the encoding plans at precision `F` on ring `Rg`.
struct CKKSEncodingPlanKey<F, Rg>(std::marker::PhantomData<fn() -> (F, Rg)>);

/// Uses the module's selected transform plans, including from fused device encoders.
pub fn with_encoding_plans<BE, F, Rg, T>(module: &Module<BE>, apply: impl FnOnce(&BE::Plans) -> Result<T>) -> Result<T>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    Rg: Ring,
{
    BE::ckks_encoding_plan_cache(module).with_or_create::<CKKSEncodingPlanKey<F, Rg>, _, _>(
        || BE::ckks_encoding_plans_create(module).map_err(::anyhow::Error::from),
        apply,
    )?
}

/// Checks a coefficient encoder destination before materialization.
pub fn validate_coefficients<P: GLWEInfos>(op: &'static str, max_n: usize, pt: &P, coeff_count: usize) -> Result<()> {
    let n = pt.n().as_usize();
    ckks_ensure_operand!(op, pt.rank().as_usize() == 0, "CKKS plaintext encoding expects rank zero");
    ckks_ensure_operand!(op, n <= max_n, "plaintext degree {n} exceeds module capacity {max_n}");
    ckks_ensure_operand!(
        op,
        coeff_count == n,
        "coefficient count {coeff_count} must equal plaintext degree {n}"
    );
    Ok(())
}

fn validate_transform(op: &'static str, max_n: usize, len: usize) -> Result<()> {
    ckks_ensure_operand!(
        op,
        len >= 2 && len.is_power_of_two(),
        "encoding buffer length must be a power of two >= 2, got {len}"
    );
    ckks_ensure_operand!(
        op,
        len <= max_n,
        "encoding buffer length {len} exceeds module capacity {max_n}"
    );
    Ok(())
}

/// Checks a slot encoder destination and returns its coefficient count.
pub fn validate_slots<BE: Backend, Rg: Ring>(module: &Module<BE>, pt: &impl GLWEInfos, len: usize) -> Result<usize> {
    validate_slot_encoding::<Rg>("ckks_encode_slots_into", module.max_n(), pt, len)
}

/// Checks a slot decoder source and returns its coefficient count.
pub fn validate_decode_slots<BE: Backend, Rg: Ring>(module: &Module<BE>, pt: &impl GLWEInfos, len: usize) -> Result<usize> {
    validate_slot_encoding::<Rg>("ckks_decode_slots_into", module.max_n(), pt, len)
}

/// The independent coefficients in a slot transform that exactly fills `pt`.
pub(crate) fn validate_slot_encoding<Rg: Ring>(op: &'static str, max_n: usize, pt: &impl GLWEInfos, len: usize) -> Result<usize> {
    validate_transform(op, 2 * slots_of_degree::<Rg>(max_n), len)?;
    let count = slot_coeff_count::<Rg>(len);
    validate_coefficients(op, max_n, pt, count)?;
    Ok(count)
}

pub(crate) fn ckks_encode_slots_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &mut P, slots: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let count = validate_slots::<BE, Rg>(module, pt, slots.len())?;
    let mut saved = slots.take_saved_slots();
    if let Some(bytes) = &mut saved {
        bytes.resize(CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(slots.len()), 0);
        BE::copy_view_to_host(&slots.to_backend_ref().data, bytes);
    }
    let result = BE::ckks_encoding_buffer_slots_to_coeffs_assign(module, slots).and_then(|()| {
        BE::ckks_materialize_coeffs_into(module, pt, &encoding_buffer_prefix(&mut slots.to_backend_mut(), count))
            .map_err(|e| e.at_operand_call("ckks_encode_coeffs_into", "ckks_encode_slots_into"))
    });
    if let Some(mut bytes) = saved {
        if result.is_err() {
            BE::copy_host_to_view(&mut slots.to_backend_mut().data, &bytes);
        }
        // Retain capacity, never expose a previous input through the buffer.
        bytes.clear();
        slots.put_saved_slots(bytes);
    }
    result
}

pub(crate) fn ckks_decode_slots_into_derived<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &P, slots: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    decode_slot_coefficients(module, pt, slots)?;
    BE::ckks_encoding_buffer_coeffs_to_slots_assign(module, slots)
}

/// Validates a slot decode and writes the independent coefficients into the prefix of its transform buffer.
pub fn decode_slot_coefficients<BE, F, P, C, Rg: Ring>(module: &Module<BE>, pt: &P, slots: &mut C) -> Result<()>
where
    BE: CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let count = validate_decode_slots::<BE, Rg>(module, pt, slots.len())?;
    BE::ckks_decode_coeffs_into(module, pt, &mut encoding_buffer_prefix(&mut slots.to_backend_mut(), count))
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
        .map_err(|e| e.at_operand_call("ckks_quantize_coeffs_into", "ckks_encode_coeffs_into"))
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
    with_encoding_plans::<BE, F, Rg, _>(module, |plans| {
        BE::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(module, plans, &mut values)
    })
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
    with_encoding_plans::<BE, F, Rg, _>(module, |plans| {
        BE::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(module, plans, &mut values)
    })
}
